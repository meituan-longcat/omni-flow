#!/usr/bin/env python3
"""Send one request to a native Lance image or video graph endpoint."""

from __future__ import annotations

import argparse
import base64
import json
import math
import mimetypes
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any

try:
    from omni_flow.compute_flow.entry.stream_protocol import (
        StreamProtocolError,
        parse_frame,
        validate_frames,
    )
except ModuleNotFoundError:
    repository_root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(repository_root))
    from omni_flow.compute_flow.entry.stream_protocol import (  # type: ignore[no-redef]
        StreamProtocolError,
        parse_frame,
        validate_frames,
    )


TASK_GRAPHS = {
    "text2img": "generate_image",
    "img2img": "generate_image",
    "img2text": "understand",
    "text2video": "generate_video",
    "image2video": "generate_video",
    "video2video": "generate_video",
    "video2text": "understand",
}
IMAGE_TASKS = {"img2img", "img2text", "image2video"}
VIDEO_TASKS = {"video2video", "video2text"}
GENERATION_MEDIA = {
    "text2img": "image",
    "img2img": "image",
    "text2video": "video",
    "image2video": "video",
    "video2video": "video",
}


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _find_media_path(value: Any, kind: str) -> str | None:
    preferred = (
        ("response_json", "image_b64", "image_file", "image_path", "path")
        if kind == "image"
        else ("response_json", "video_file", "video_path", "path")
    )
    if isinstance(value, dict):
        for key in preferred:
            candidate = value.get(key)
            if isinstance(candidate, str) and candidate.strip():
                return candidate
        for candidate in value.values():
            selected = _find_media_path(candidate, kind)
            if selected:
                return selected
    elif isinstance(value, list):
        for candidate in value:
            selected = _find_media_path(candidate, kind)
            if selected:
                return selected
    elif isinstance(value, str):
        suffixes = (
            {".png", ".jpg", ".jpeg", ".webp"}
            if kind == "image"
            else {".mp4", ".mov", ".webm", ".mkv"}
        )
        if Path(value).suffix.lower() in suffixes:
            return value
    return None


def _finite_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def _scaled_duration(value: Any, time_base: Any) -> float | None:
    if value is None or time_base is None:
        return None
    try:
        seconds = _finite_float(value * time_base)
    except (TypeError, ValueError, OverflowError):
        return None
    return seconds if seconds is not None and seconds > 0 else None


def _validate_video(path: Path, size: int) -> dict[str, Any]:
    """Decode every frame and derive a strictly positive video duration."""

    try:
        import av
    except ImportError:
        return _validate_video_with_ffmpeg(path, size)

    try:
        with av.open(str(path)) as container:
            if not container.streams.video:
                raise ValueError("container has no video stream")
            stream = container.streams.video[0]

            # Container/stream metadata can be absent for otherwise valid
            # muxers. Preserve this ordering so the most specific clock wins.
            duration_s = _scaled_duration(stream.duration, stream.time_base)
            duration_source = "stream"
            if duration_s is None:
                container_duration = getattr(container, "duration", None)
                duration_s = (
                    _finite_float(container_duration / av.time_base)
                    if container_duration is not None
                    else None
                )
                if duration_s is not None and duration_s > 0:
                    duration_source = "container"
                else:
                    duration_s = None

            frame_count = 0
            width = height = 0
            first_timestamp: float | None = None
            last_timestamp: float | None = None
            last_positive_delta: float | None = None
            latest_frame_end: float | None = None
            for frame in container.decode(stream):
                frame_width = int(getattr(frame, "width", 0) or 0)
                frame_height = int(getattr(frame, "height", 0) or 0)
                if frame_width <= 0 or frame_height <= 0:
                    raise ValueError(
                        "decoded frame has invalid dimensions: "
                        f"{frame_width}x{frame_height}"
                    )
                if frame_count == 0:
                    width, height = frame_width, frame_height
                frame_count += 1

                timestamp = _finite_float(getattr(frame, "time", None))
                if timestamp is None:
                    pts = getattr(frame, "pts", None)
                    time_base = getattr(frame, "time_base", None)
                    if pts is not None and time_base is not None:
                        timestamp = _finite_float(pts * time_base)
                if timestamp is None:
                    continue
                if first_timestamp is None or timestamp < first_timestamp:
                    first_timestamp = timestamp
                if last_timestamp is not None and timestamp > last_timestamp:
                    last_positive_delta = timestamp - last_timestamp
                if last_timestamp is None or timestamp > last_timestamp:
                    last_timestamp = timestamp
                frame_duration = _scaled_duration(
                    getattr(frame, "duration", None),
                    getattr(frame, "time_base", None),
                )
                if frame_duration is not None:
                    frame_end = timestamp + frame_duration
                    if latest_frame_end is None or frame_end > latest_frame_end:
                        latest_frame_end = frame_end

            if frame_count < 1:
                raise ValueError("video has no decodable frames")

            if duration_s is None and first_timestamp is not None:
                decoded_end = latest_frame_end
                if last_timestamp is not None and last_positive_delta is not None:
                    inferred_end = last_timestamp + last_positive_delta
                    decoded_end = (
                        inferred_end
                        if decoded_end is None
                        else max(decoded_end, inferred_end)
                    )
                if decoded_end is not None:
                    duration_s = decoded_end - first_timestamp
                if duration_s is not None and duration_s > 0:
                    duration_source = "decoded_timestamps"
                else:
                    duration_s = None

            if duration_s is None:
                average_rate = _finite_float(getattr(stream, "average_rate", None))
                if average_rate is not None and average_rate > 0:
                    duration_s = frame_count / average_rate
                    duration_source = "decoded_frames"

            if duration_s is None or not math.isfinite(duration_s) or duration_s <= 0:
                raise ValueError("video duration is missing or non-positive")
    except Exception as error:
        raise ValueError(f"Lance video is not valid: {path}: {error}") from error

    return {
        "media_bytes": size,
        "width": width,
        "height": height,
        "frames": frame_count,
        "duration_s": duration_s,
        "duration_source": duration_source,
    }


def _validate_video_with_ffmpeg(path: Path, size: int) -> dict[str, Any]:
    """Portable validation fallback for benchmark hosts without PyAV."""

    try:
        subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(path), "-f", "null", "-"],
            check=True,
            capture_output=True,
            text=True,
        )
        probe = subprocess.run(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-count_frames",
                "-show_entries",
                "stream=width,height,duration,r_frame_rate,nb_read_frames",
                "-of", "json", str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        metadata = json.loads(probe.stdout)["streams"][0]
        width = int(metadata["width"])
        height = int(metadata["height"])
        frame_count = int(metadata["nb_read_frames"])
        if width <= 0 or height <= 0:
            raise ValueError(f"video has invalid dimensions: {width}x{height}")
        if frame_count < 1:
            raise ValueError("video has no decodable frames")
        duration_s = _finite_float(metadata.get("duration"))
        duration_source = "stream"
        if duration_s is None or duration_s <= 0:
            numerator, denominator = metadata["r_frame_rate"].split("/", 1)
            frame_rate = float(numerator) / float(denominator)
            duration_s = frame_count / frame_rate
            duration_source = "decoded_frames"
        if not math.isfinite(duration_s) or duration_s <= 0:
            raise ValueError("video duration is missing or non-positive")
    except Exception as error:
        raise ValueError(f"Lance video is not valid: {path}: {error}") from error

    return {
        "media_bytes": size,
        "width": width,
        "height": height,
        "frames": frame_count,
        "duration_s": duration_s,
        "duration_source": duration_source,
    }


def validate_media(path: Path, kind: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Lance {kind} output is missing: {path}")
    size = path.stat().st_size
    if size <= 0:
        raise ValueError(f"Lance {kind} output is empty: {path}")
    if kind == "image":
        from PIL import Image

        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            width, height = image.size
        if width <= 0 or height <= 0:
            raise ValueError(f"Lance image has invalid dimensions: {width}x{height}")
        return {"media_bytes": size, "width": width, "height": height}
    if kind == "video":
        return _validate_video(path, size)
    raise ValueError(f"unsupported media kind: {kind}")


def send_request(
    *,
    server: str,
    payload: dict[str, Any],
    expected_media: str | None = None,
    output_media: Path | None = None,
    output_stream=None,
) -> dict[str, Any]:
    """Send one request, preserve raw NDJSON, and validate generated media."""

    output_stream = output_stream or sys.stdout
    request = urllib.request.Request(
        server.rstrip("/") + "/request",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    frames: list[dict[str, Any]] = []
    first_wait_ms: float | None = None
    with urllib.request.urlopen(request) as response:
        for raw in response:
            line = raw.decode("utf-8").rstrip("\r\n")
            print(line, file=output_stream, flush=True)
            if not line.strip():
                continue
            try:
                value = parse_frame(line, line_number=len(frames) + 1)
            except StreamProtocolError as error:
                # Preserve the request helper's public input-error type while
                # delegating the actual wire contract to the common parser.
                raise ValueError(str(error)) from error
            if value["kind"] == "wait" and first_wait_ms is None:
                first_wait_ms = (time.perf_counter() - started) * 1000
            frames.append(value)

    elapsed_ms = (time.perf_counter() - started) * 1000
    validate_frames(frames)
    finishes = [frame for frame in frames if frame["kind"] == "finish"]

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "passed": True,
        "frame_count": len(frames),
        "e2e_ms": elapsed_ms,
        "ttft_ms": first_wait_ms if first_wait_ms is not None else elapsed_ms,
    }
    if expected_media:
        raw_path = _find_media_path(finishes[0].get("data"), expected_media)
        if not raw_path:
            raise RuntimeError(
                f"Lance {expected_media} generation finished without a media path"
            )
        source = Path(raw_path).expanduser().resolve(strict=True)
        destination = output_media.expanduser().absolute() if output_media else source
        if destination != source:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
        report.update(validate_media(destination, expected_media))
        report.update({
            "media_kind": expected_media,
            "source_media": str(source),
            "output_media": str(destination),
        })
    return report


def media_part(path: str, kind: str) -> dict[str, Any]:
    source = Path(path).expanduser().resolve(strict=True)
    fallback = "image/png" if kind == "image" else "video/mp4"
    mime = mimetypes.guess_type(source.name)[0] or fallback
    encoded = base64.b64encode(source.read_bytes()).decode("ascii")
    return {
        "type": f"{kind}_url",
        f"{kind}_url": {"url": f"data:{mime};base64,{encoded}"},
    }


def build_payload(
    *,
    task: str,
    prompt: str,
    image: str | None = None,
    video: str | None = None,
    steps: int = 30,
    seed: int = 42,
    height: int | None = None,
    width: int | None = None,
    resolution: str | None = None,
    num_frames: int | None = None,
    timestep_shift: float | None = None,
    cfg_text_scale: float | None = None,
    cfg_vit_scale: float | None = None,
    timeout: int = 3600,
) -> dict[str, Any]:
    if task not in TASK_GRAPHS:
        raise ValueError(f"unsupported Lance task: {task}")
    if task in IMAGE_TASKS and not image:
        raise ValueError(f"Lance task {task} requires --image")
    if task in VIDEO_TASKS and not video:
        raise ValueError(f"Lance task {task} requires --video")
    if timeout <= 0:
        raise ValueError("Lance request timeout must be positive")

    is_video_generation = TASK_GRAPHS[task] == "generate_video"
    if height is None:
        height = 480 if is_video_generation else 768
    if width is None:
        width = 848 if is_video_generation else 768
    if num_frames is None and is_video_generation:
        num_frames = 61

    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    if image:
        content.append(media_part(image, "image"))
    if video:
        content.append(media_part(video, "video"))
    input_request: dict[str, Any] = {
        # Lance's common understanding path infers image versus video from the
        # media part; generation keeps the public task name for normalization.
        "task": "understand" if task.endswith("2text") else task,
        "mode": task,
        "messages": [{"role": "user", "content": content}],
        "num_inference_steps": steps,
        "seed": seed,
    }
    optional_controls = {
        "height": height,
        "width": width,
        "resolution": resolution,
        "num_frames": num_frames,
        "timestep_shift": timestep_shift,
        "cfg_text_scale": cfg_text_scale,
        "cfg_vit_scale": cfg_vit_scale,
    }
    input_request.update(
        {key: value for key, value in optional_controls.items() if value is not None}
    )
    return {
        "name": TASK_GRAPHS[task],
        "meta": {"session_id": f"lance-{uuid.uuid4().hex}"},
        "input_params": {"input_request": input_request},
        "timeout": timeout,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--server",
        default=os.environ.get(
            "OMNI_CI_SERVICE_BASE_URL", "http://127.0.0.1:8181"
        ),
    )
    parser.add_argument("--task", choices=TASK_GRAPHS, default="text2img")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--image")
    parser.add_argument("--video")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--height", type=int)
    parser.add_argument("--width", type=int)
    parser.add_argument("--resolution")
    parser.add_argument("--num-frames", type=int)
    parser.add_argument("--timestep-shift", type=float)
    parser.add_argument("--cfg-text-scale", type=float)
    parser.add_argument("--cfg-vit-scale", type=float)
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument(
        "--output-media", type=Path,
        help="copy a generated image/video into this run-owned artifact path",
    )
    parser.add_argument(
        "--result-json", type=Path,
        help="write an atomic structured success/failure report",
    )
    args = parser.parse_args()

    payload = build_payload(
        task=args.task,
        prompt=args.prompt,
        image=args.image,
        video=args.video,
        steps=args.steps,
        seed=args.seed,
        height=args.height,
        width=args.width,
        resolution=args.resolution,
        num_frames=args.num_frames,
        timestep_shift=args.timestep_shift,
        cfg_text_scale=args.cfg_text_scale,
        cfg_vit_scale=args.cfg_vit_scale,
        timeout=args.timeout,
    )
    expected_media = GENERATION_MEDIA.get(args.task)
    if args.output_media is not None and expected_media is None:
        parser.error("--output-media is only valid for Lance generation/edit tasks")
    try:
        report = send_request(
            server=args.server,
            payload=payload,
            expected_media=expected_media,
            output_media=args.output_media,
        )
    except Exception as error:
        report = {
            "schema_version": "1.0",
            "passed": False,
            "task": args.task,
            "error": f"{type(error).__name__}: {error}",
        }
        if args.result_json:
            atomic_write_json(args.result_json, report)
        print(report["error"], file=sys.stderr)
        return 1
    report["task"] = args.task
    if args.result_json:
        atomic_write_json(args.result_json, report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
