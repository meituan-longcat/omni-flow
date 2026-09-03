#!/usr/bin/env python3
"""Strict one-shot OpenAI multimodal client for functional and load CI cases."""

from __future__ import annotations

import argparse
import base64
import io
import json
import mimetypes
import uuid
import wave
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

try:
    from omni_flow.examples.benchmark.prompt_catalog import (
        select_prompt,
        select_reference,
        write_prompt_record,
        write_reference_record,
    )
except ModuleNotFoundError:
    import sys

    repository_root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(repository_root))
    from omni_flow.examples.benchmark.prompt_catalog import (  # type: ignore[no-redef]
        select_prompt,
        select_reference,
        write_prompt_record,
        write_reference_record,
    )


def data_url(configured: str) -> str:
    path = Path(configured).expanduser().resolve(strict=True)
    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def build_content(
    prompt: str,
    *,
    image: str | None = None,
    audio: str | None = None,
    video: str | None = None,
) -> list[dict]:
    content: list[dict] = []
    for kind, configured in (("image", image), ("audio", audio), ("video", video)):
        if configured:
            content.append({
                "type": f"{kind}_url",
                f"{kind}_url": {"url": data_url(configured)},
            })
    content.append({"type": "text", "text": prompt})
    return content


def validate_wav(encoded: str, output: Path) -> dict:
    raw = base64.b64decode(encoded, validate=True)
    if not raw.startswith(b"RIFF") or raw[8:12] != b"WAVE":
        raise ValueError("response audio is not a RIFF/WAVE payload")
    with wave.open(io.BytesIO(raw), "rb") as source:
        frames = source.getnframes()
        rate = source.getframerate()
        channels = source.getnchannels()
    if frames <= 0 or rate <= 0:
        raise ValueError("response WAV is empty")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(raw)
    return {
        "path": str(output),
        "bytes": len(raw),
        "frames": frames,
        "sample_rate": rate,
        "channels": channels,
        "duration_s": frames / rate,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8184/v1/chat/completions")
    parser.add_argument("--model", default="Qwen/Qwen3-Omni-30B-A3B-Instruct")
    prompt_source = parser.add_mutually_exclusive_group(required=True)
    prompt_source.add_argument("--prompt")
    prompt_source.add_argument("--prompt-catalog")
    parser.add_argument("--reference-catalog")
    parser.add_argument("--image")
    parser.add_argument("--audio")
    parser.add_argument("--video")
    parser.add_argument("--output-audio", type=Path)
    parser.add_argument("--session-id")
    parser.add_argument("--voice", default="Ethan")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--timeout", type=float, default=660)
    args = parser.parse_args(argv)
    prompt = (
        select_prompt(args.prompt_catalog)
        if args.prompt_catalog
        else str(args.prompt)
    )
    if args.reference_catalog and not args.prompt_catalog:
        parser.error("--reference-catalog requires --prompt-catalog")
    reference = (
        select_reference(args.reference_catalog) if args.reference_catalog else None
    )
    payload = {
        "model": args.model,
        "session_id": args.session_id or f"omni-ci-{uuid.uuid4().hex}",
        "messages": [{
            "role": "user",
            "content": build_content(
                prompt, image=args.image, audio=args.audio, video=args.video
            ),
        }],
        "modalities": ["text", "audio"] if args.output_audio else ["text"],
        "voice": args.voice,
        "stream": False,
        "max_tokens": args.max_tokens,
        "temperature": 0.0,
        "timeout": args.timeout,
    }
    request = Request(
        args.url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=args.timeout) as response:
            if not 200 <= response.status < 300:
                raise RuntimeError(f"unexpected HTTP status {response.status}")
            value = json.load(response)
    except HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise SystemExit(f"HTTP {error.code}: {detail}") from error
    except URLError as error:
        raise SystemExit(f"request failed: {error.reason}") from error
    try:
        message = value["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as error:
        raise SystemExit("response has no choices[0].message") from error
    text = message.get("content")
    if not isinstance(text, str) or not text.strip():
        raise SystemExit("response contains no generated text")
    report = {"text": text.strip(), "audio": None}
    if args.output_audio:
        encoded = (message.get("audio") or {}).get("data")
        if not isinstance(encoded, str) or not encoded:
            raise SystemExit("response contains no generated audio")
        report["audio"] = validate_wav(encoded, args.output_audio)
        if args.prompt_catalog:
            write_prompt_record(args.output_audio, prompt)
        if reference:
            write_reference_record(args.output_audio, reference)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
