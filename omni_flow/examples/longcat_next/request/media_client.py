#!/usr/bin/env python3
"""Strict LongCat-Next image/TTS request client and metrics reporter."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import urllib.request
import wave
from pathlib import Path
from typing import Any

try:
    from omni_flow.compute_flow.entry.stream_protocol import (
        TimedTokenAccumulator,
        canonical_output_token_ids,
        output_token_delta_count,
        parse_frame,
        validate_frames,
    )
except ModuleNotFoundError:
    repository_root = Path(__file__).resolve().parents[4]
    sys.path.insert(0, str(repository_root))
    from omni_flow.compute_flow.entry.stream_protocol import (  # type: ignore[no-redef]
        TimedTokenAccumulator,
        canonical_output_token_ids,
        output_token_delta_count,
        parse_frame,
        validate_frames,
    )


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def find_media_path(value: Any, kind: str) -> str | None:
    keys = (
        ("image_file", "image_path", "image_b64", "path")
        if kind == "image"
        else ("audio_file", "audio_path", "path")
    )
    if isinstance(value, dict):
        for key in keys:
            candidate = value.get(key)
            if isinstance(candidate, str) and candidate.strip():
                return candidate
        for candidate in value.values():
            selected = find_media_path(candidate, kind)
            if selected:
                return selected
    elif isinstance(value, list):
        for candidate in value:
            selected = find_media_path(candidate, kind)
            if selected:
                return selected
    elif isinstance(value, str):
        suffixes = (
            {".png", ".jpg", ".jpeg", ".webp"}
            if kind == "image"
            else {".wav", ".flac", ".mp3", ".ogg"}
        )
        if Path(value).suffix.lower() in suffixes:
            return value
    return None


def validate_media(path: Path, kind: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"LongCat-Next {kind} output is missing: {path}")
    size = path.stat().st_size
    if size <= 0:
        raise ValueError(f"LongCat-Next {kind} output is empty: {path}")
    if kind == "image":
        from PIL import Image

        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            width, height = image.size
        if width <= 0 or height <= 0:
            raise ValueError(f"LongCat-Next image has invalid size: {width}x{height}")
        return {"media_bytes": size, "width": width, "height": height}
    if kind == "audio":
        try:
            with wave.open(str(path), "rb") as audio:
                frames = audio.getnframes()
                sample_rate = audio.getframerate()
                channels = audio.getnchannels()
        except (wave.Error, EOFError):
            import soundfile as soundfile

            info = soundfile.info(str(path))
            frames = int(info.frames)
            sample_rate = int(info.samplerate)
            channels = int(info.channels)
        if frames <= 0 or sample_rate <= 0 or channels <= 0:
            raise ValueError(f"LongCat-Next audio has invalid stream metadata: {path}")
        return {
            "media_bytes": size,
            "audio_duration_s": frames / sample_rate,
            "sample_rate_hz": sample_rate,
            "channels": channels,
        }
    raise ValueError(f"unsupported media kind: {kind}")


def send(
    *,
    url: str,
    payload: dict[str, Any],
    media_kind: str,
    output_media: Path | None,
) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    frames: list[dict[str, Any]] = []
    first_wait_ms: float | None = None
    timed_tokens = TimedTokenAccumulator()
    with urllib.request.urlopen(request) as response:
        for line_number, raw in enumerate(response, start=1):
            line = raw.decode("utf-8", errors="strict").rstrip("\r\n")
            print(line, flush=True)
            if not line.strip():
                continue
            value = parse_frame(line, line_number=line_number)
            frames.append(value)
            if value["kind"] == "wait":
                arrived = time.perf_counter()
                if first_wait_ms is None:
                    first_wait_ms = (arrived - started) * 1000
                timed_tokens.record(
                    output_token_delta_count(value["data"]), arrived
                )

    elapsed_ms = (time.perf_counter() - started) * 1000
    validate_frames(frames)
    finishes = [frame for frame in frames if frame["kind"] == "finish"]
    raw_path = find_media_path(finishes[0].get("data"), media_kind)
    if not raw_path:
        raise RuntimeError(f"generation finished without a {media_kind} path")
    source = Path(raw_path).expanduser().resolve(strict=True)
    destination = output_media.expanduser().absolute() if output_media else source
    if destination != source:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)

    media = validate_media(destination, media_kind)
    output_tokens = len(canonical_output_token_ids(frames))
    ttft_ms = first_wait_ms if first_wait_ms is not None else elapsed_ms
    report: dict[str, Any] = {
        "schema_version": "1.0",
        "passed": True,
        "media_kind": media_kind,
        "source_media": str(source),
        "output_media": str(destination),
        "frame_count": len(frames),
        "e2e_ms": elapsed_ms,
        "ttft_ms": ttft_ms,
        "output_tokens": output_tokens,
        **media,
    }
    if timed_tokens.tpot_ms is not None:
        report["tpot_ms"] = timed_tokens.tpot_ms
        report["output_throughput_tokens_s"] = (
            timed_tokens.decode_throughput_tokens_s
        )
    if media_kind == "audio":
        duration = float(report["audio_duration_s"])
        report["audio_rtf"] = elapsed_ms / 1000 / duration
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8181/request")
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--media-kind", choices=("image", "audio"), required=True)
    parser.add_argument("--output-media", type=Path)
    parser.add_argument("--result-json", type=Path)
    args = parser.parse_args(argv)
    try:
        payload = json.loads(args.payload.read_text(encoding="utf-8"))
        report = send(
            url=args.url,
            payload=payload,
            media_kind=args.media_kind,
            output_media=args.output_media,
        )
    except Exception as error:
        report = {
            "schema_version": "1.0",
            "passed": False,
            "media_kind": args.media_kind,
            "error": f"{type(error).__name__}: {error}",
        }
        if args.result_json:
            atomic_write_json(args.result_json, report)
        print(report["error"], file=sys.stderr)
        return 1
    if args.result_json:
        atomic_write_json(args.result_json, report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
