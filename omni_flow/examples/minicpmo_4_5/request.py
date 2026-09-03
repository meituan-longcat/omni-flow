"""Small client for the Omni Flow MiniCPM-o graph NDJSON endpoint."""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import sys
import time
import uuid
import wave
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

try:
    from omni_flow.compute_flow.entry.stream_protocol import (
        StreamProtocolError,
        parse_frame,
        validate_frames,
    )
    from omni_flow.examples.benchmark.prompt_catalog import (
        select_prompt,
        select_reference,
        write_prompt_record,
        write_reference_record,
    )
except ModuleNotFoundError:
    repository_root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(repository_root))
    from omni_flow.compute_flow.entry.stream_protocol import (  # type: ignore[no-redef]
        StreamProtocolError,
        parse_frame,
        validate_frames,
    )
    from omni_flow.examples.benchmark.prompt_catalog import (  # type: ignore[no-redef]
        select_prompt,
        select_reference,
        write_prompt_record,
        write_reference_record,
    )


def data_url(path: str) -> str:
    file = Path(path).expanduser().resolve(strict=True)
    mime = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
    return f"data:{mime};base64,{base64.b64encode(file.read_bytes()).decode()}"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8183/request")
    parser.add_argument("--text", default="请描述你看到和听到的内容。")
    parser.add_argument("--text-catalog")
    parser.add_argument("--reference-catalog")
    parser.add_argument("--image")
    parser.add_argument("--video")
    parser.add_argument("--audio")
    parser.add_argument("--reference-audio")
    parser.add_argument("--output-audio", help="Write streamed decoder PCM to WAV")
    parser.add_argument(
        "--result-json",
        help="Atomically write client-observed text/audio metrics",
    )
    parser.add_argument(
        "--min-audio-duration-s",
        type=float,
        default=0.0,
        help="fail if requested decoder audio is shorter than this duration",
    )
    parser.add_argument("--text-only", action="store_true")
    parser.add_argument(
        "--require-text",
        action="store_true",
        help="exit non-zero if a successful stream contains no generated text",
    )
    parser.add_argument("--session-id")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument(
        "--played-step",
        type=int,
        help="Last session-global playback_step completely played by the client",
    )
    args = parser.parse_args(argv)
    if args.text_catalog:
        if args.text != "请描述你看到和听到的内容。":
            parser.error("--text and --text-catalog cannot be used together")
        try:
            args.text = select_prompt(args.text_catalog)
        except ValueError as error:
            parser.error(str(error))
    if args.reference_catalog:
        if not args.text_catalog:
            parser.error("--reference-catalog requires --text-catalog")
        try:
            args.reference = select_reference(args.reference_catalog)
        except ValueError as error:
            parser.error(str(error))
    else:
        args.reference = None
    return args


def _write_result(path: str | None, value: dict) -> None:
    if not path:
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, target)


def build_request(args: argparse.Namespace) -> dict:
    """Build the graph request without contacting the service."""

    messages = []
    if args.reference_audio:
        messages.append(
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": "模仿输入音频中的声音特征。"},
                    {
                        "type": "audio_url",
                        "audio_url": {"url": data_url(args.reference_audio)},
                    },
                    {
                        "type": "text",
                        "text": (
                            "你的任务是用这种声音模式来当一个助手。请认真、高质量地回复用户的问题。"
                            "请用高自然度的方式和用户聊天。你是由面壁智能开发的人工智能助手：面壁小钢炮。"
                        ),
                    },
                ],
            }
        )
    content = []
    if args.image:
        content.append({"type": "image_url", "image_url": {"url": data_url(args.image)}})
    if args.video:
        content.append({"type": "video_url", "video_url": {"url": data_url(args.video)}})
    if args.audio:
        content.append({"type": "audio_url", "audio_url": {"url": data_url(args.audio)}})
    content.append({"type": "text", "text": args.text})
    messages.append({"role": "user", "content": content})
    body: dict = {
        "name": "send_request",
        "meta": {
            "session_id": args.session_id or f"minicpmo-{uuid.uuid4().hex}"
        },
        "input_params": {
            "input_request": {
                "model": "MiniCPM-o-4_5",
                "messages": messages,
                "modalities": ["text"] if args.text_only else ["text", "audio"],
                "sampling_params": {
                    "max_new_tokens": args.max_new_tokens,
                    "temperature": 0.0,
                },
            }
        },
    }
    if args.played_step is not None:
        body["input_params"]["input_request"]["played_step"] = args.played_step
    return body


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.min_audio_duration_s < 0:
        raise SystemExit("--min-audio-duration-s must be non-negative")
    started = time.monotonic()
    body = build_request(args)
    request = Request(
        args.url,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Accept": "application/x-ndjson",
        },
        method="POST",
    )
    pcm_chunks: list[bytes] = []
    audio_format: tuple[int, int, int] | None = None
    text_parts: list[str] = []
    final_text = ""
    events: list[dict] = []
    try:
        with urlopen(request, timeout=3600) as response:
            for raw_line in response:
                if raw_line.strip():
                    event = parse_frame(raw_line, line_number=len(events) + 1)
                    events.append(event)
                    kind = event.get("kind")
                    data = event.get("data")
                    if kind == "error":
                        print(json.dumps(event, ensure_ascii=False), flush=True)
                        continue
                    assert isinstance(data, dict)
                    if kind == "finish":
                        final_text = str(data.get("full_output_text") or "")
                    if kind == "wait":
                        text = str(data.get("output_text") or "")
                        if text:
                            text_parts.append(text)
                    audio = data.get("audio") or {}
                    encoded = audio.get("data")
                    if encoded:
                        if audio.get("format") != "pcm_s16le":
                            raise RuntimeError(
                                f"unsupported decoder audio format: {audio.get('format')!r}"
                            )
                        current_format = (
                            int(audio.get("sample_rate", 24000)),
                            int(audio.get("channels", 1)),
                            int(audio.get("bit_depth", 16)),
                        )
                        if audio_format is None:
                            audio_format = current_format
                        elif audio_format != current_format:
                            raise RuntimeError(
                                f"decoder audio format changed: {audio_format} -> {current_format}"
                            )
                        pcm_chunks.append(base64.b64decode(encoded, validate=True))
                    print(json.dumps(event, ensure_ascii=False), flush=True)
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise SystemExit(f"HTTP {exc.code}: {detail}") from exc
    except URLError as exc:
        raise SystemExit(f"request failed: {exc.reason}") from exc
    try:
        validate_frames(events)
    except StreamProtocolError as error:
        # Preserve this CLI's established distinction: an early EOF is a
        # command failure, while malformed/error/post-finish frames are
        # protocol exceptions useful to Python callers.
        if (
            not any(event.get("kind") == "finish" for event in events)
            and not any(event.get("kind") == "error" for event in events)
        ):
            raise SystemExit(str(error)) from error
        raise
    if args.require_text and not (final_text or "".join(text_parts)).strip():
        raise SystemExit("response completed without generated text")
    audio_report: dict | None = None
    if args.output_audio:
        if not pcm_chunks or audio_format is None:
            raise SystemExit("response completed without decoder audio")
        sample_rate, channels, bit_depth = audio_format
        if bit_depth != 16:
            raise RuntimeError(f"unsupported decoder bit depth: {bit_depth}")
        pcm = b"".join(pcm_chunks)
        frame_width = channels * (bit_depth // 8)
        if not pcm:
            raise SystemExit("response completed with empty decoder PCM")
        if len(pcm) % frame_width:
            raise SystemExit(
                "decoder PCM byte count is not aligned to the declared "
                f"frame width: bytes={len(pcm)} frame_width={frame_width}"
            )
        frames = len(pcm) // frame_width
        if frames <= 0:
            raise SystemExit("response completed with zero decoder audio frames")
        duration_s = frames / sample_rate
        if duration_s < args.min_audio_duration_s:
            raise SystemExit(
                "decoder audio is shorter than the required duration: "
                f"actual={duration_s:.6f}s minimum={args.min_audio_duration_s:.6f}s"
            )
        output = Path(args.output_audio)
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_name(f".{output.name}.tmp.{os.getpid()}")
        with wave.open(str(temporary), "wb") as destination:
            destination.setnchannels(channels)
            destination.setsampwidth(bit_depth // 8)
            destination.setframerate(sample_rate)
            destination.writeframes(pcm)
        os.replace(temporary, output)
        if args.text_catalog:
            write_prompt_record(output, args.text)
        if args.reference:
            write_reference_record(output, args.reference)
        audio_report = {
            "audio_file": str(output),
            "sample_rate": sample_rate,
            "channels": channels,
            "pcm_bytes": len(pcm),
            "frames": frames,
            "duration_s": duration_s,
        }
        print(
            json.dumps({"client_output": audio_report}, ensure_ascii=False),
            file=sys.stderr,
            flush=True,
        )
    text = final_text or "".join(text_parts)
    _write_result(args.result_json, {
        "schema_version": "1.0",
        "passed": True,
        "text": text,
        "text_length_chars": len(text),
        "e2e_ms": (time.monotonic() - started) * 1000.0,
        "audio": audio_report,
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
