#!/usr/bin/env python3
"""Send one image/video-understanding request to the Qwen3-VL service."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import urllib.error
import urllib.request
import uuid

try:
    from omni_flow.compute_flow.entry.stream_protocol import (
        parse_frame,
        validate_frames,
    )
except ModuleNotFoundError:
    repository_root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(repository_root))
    from omni_flow.compute_flow.entry.stream_protocol import (  # type: ignore[no-redef]
        parse_frame,
        validate_frames,
    )


def normalize_media_location(value: str, *, modality: str) -> str:
    """Validate media while preserving formats accepted by each processor.

    The shared image loader understands ``file://`` URIs.  Transformers' video
    loader is more consistently portable with an absolute filesystem path, so
    local MP4 inputs intentionally remain paths instead of being rewritten to
    file URIs.
    """

    location = value.strip()
    if not location:
        raise ValueError(f"{modality} location cannot be empty")
    if location.startswith(("file://", "http://", "https://", "data:")):
        return location
    path = Path(location).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{modality} file not found: {path}")
    return path.as_uri() if modality == "image" else str(path)


def normalize_image_location(value: str) -> str:
    """Backward-compatible image-path normalizer used by existing callers."""

    return normalize_media_location(value, modality="image")


def build_request(
    *, image: str | None = None, video: str | None = None,
    prompt: str, session_id: str, timeout: float,
    max_new_tokens: int, temperature: float, top_p: float, top_k: int,
) -> dict:
    """Build the graph-call envelope consumed by the Qwen3-VL entry role."""

    configured = [("image", image), ("video", video)]
    selected = [(kind, value) for kind, value in configured if value]
    if len(selected) != 1:
        raise ValueError("exactly one of image or video is required")
    kind, location = selected[0]

    return {
        "name": "send_request",
        "meta": {"session_id": session_id},
        "timeout": timeout,
        "input_params": {
            "input_request": {
                "messages": [{
                    "role": "user",
                    "content": [
                        {
                            "type": f"{kind}_url",
                            f"{kind}_url": {"url": location},
                        },
                        {"type": "text", "text": prompt},
                    ],
                }],
                "sampling_params": {
                    "max_new_tokens": max_new_tokens,
                    "temperature": temperature,
                    "top_p": top_p,
                    "top_k": top_k,
                },
                "input_extra_infos": {},
            }
        },
    }


def post_stream(
    url: str,
    payload: dict,
    *,
    timeout: float,
    raw: bool,
    require_output: bool = False,
) -> str:
    """POST the request, print streaming text, and return the final text."""

    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Accept": "application/x-ndjson",
        },
        method="POST",
    )
    pieces: list[str] = []
    final_text = ""
    frames: list[dict] = []
    try:
        with urllib.request.urlopen(request, timeout=timeout + 30) as response:
            for raw_line in response:
                if not raw_line.strip():
                    continue
                chunk = parse_frame(raw_line, line_number=len(frames) + 1)
                frames.append(chunk)
                if raw:
                    print(json.dumps(chunk, ensure_ascii=False), flush=True)
                kind = chunk.get("kind")
                data = chunk.get("data")
                if kind == "wait" and isinstance(data, dict) and not raw:
                    text = str(data.get("output_text") or "")
                    if text:
                        pieces.append(text)
                        print(text, end="", flush=True)
                elif kind == "finish" and isinstance(data, dict):
                    final_text = str(data.get("full_output_text") or "")
        validate_frames(frames)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"request failed: {exc.reason}") from exc

    incremental = "".join(pieces)
    if not raw:
        if not incremental and final_text:
            print(final_text, end="", flush=True)
        print()
    result = final_text or incremental
    if require_output and not result.strip():
        raise RuntimeError(
            "request finished without generated text; inspect omni_flow.log "
            "for an upstream vision/join/generate error"
        )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    media = parser.add_mutually_exclusive_group(required=True)
    media.add_argument(
        "--image",
        help="local path, file:// URI, HTTP(S) URL, or base64 data URI",
    )
    media.add_argument(
        "--video",
        help="local path, file:// URI, HTTP(S) URL, or base64 data URI",
    )
    parser.add_argument("--prompt", default="请详细描述这张图片。")
    parser.add_argument("--url", default="http://127.0.0.1:8181/request")
    parser.add_argument("--session-id", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument(
        "--raw", action="store_true", help="print raw NDJSON response events"
    )
    parser.add_argument(
        "--require-output",
        action="store_true",
        help="exit non-zero when the request finishes without generated text",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        image = (
            normalize_media_location(args.image, modality="image")
            if args.image else None
        )
        video = (
            normalize_media_location(args.video, modality="video")
            if args.video else None
        )
        session_id = args.session_id or f"qwen3-vl-{uuid.uuid4().hex}"
        payload = build_request(
            image=image,
            video=video,
            prompt=args.prompt,
            session_id=session_id,
            timeout=args.timeout,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
        )
        post_stream(
            args.url,
            payload,
            timeout=args.timeout,
            raw=args.raw,
            require_output=args.require_output,
        )
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
