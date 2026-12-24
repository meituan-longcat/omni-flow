#!/usr/bin/env python3
"""Send one OpenAI Chat Completions request to the Qwen3-VL service."""

from __future__ import annotations


import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import argparse
import json
import os
import uuid


from omni_flow.utils.client.sync_http import open_response


def normalize_media_location(value: str, *, modality: str) -> str:
    """Validate media while preserving formats accepted by each processor."""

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
    return normalize_media_location(value, modality="image")


def build_request(
    *,
    image: str | None = None,
    video: str | None = None,
    prompt: str,
    session_id: str,
    timeout: float,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    stream: bool = False,
) -> dict:
    """Build a standard OpenAI multimodal Chat Completions request."""

    selected = [
        (kind, value)
        for kind, value in (("image", image), ("video", video))
        if value
    ]
    if len(selected) != 1:
        raise ValueError("exactly one of image or video is required")
    kind, location = selected[0]
    return {
        "model": "qwen3-vl",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": f"{kind}_url",
                        f"{kind}_url": {"url": location},
                    },
                    {"type": "text", "text": prompt},
                ],
            }
        ],
        "max_tokens": max_new_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stream": stream,
        "metadata": {"session_id": session_id},
        "extra_body": {"top_k": top_k, "timeout": timeout},
    }


def _read_sse(response, *, raw: bool) -> str:
    pieces: list[str] = []
    finished = False
    for raw_line in response:
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line:
            continue
        if raw:
            print(line, flush=True)
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            finished = True
            break
        chunk = json.loads(data)
        if "error" in chunk:
            raise RuntimeError(str(chunk["error"]))
        choices = chunk.get("choices") or []
        if not choices:
            continue
        content = (choices[0].get("delta") or {}).get("content")
        if isinstance(content, str) and content:
            pieces.append(content)
            if not raw:
                print(content, end="", flush=True)
    if not finished:
        raise RuntimeError("OpenAI stream ended without data: [DONE]")
    if not raw:
        print()
    return "".join(pieces)


def post_completion(
    url: str,
    payload: dict,
    *,
    timeout: float,
    raw: bool,
    require_output: bool = False,
) -> str:
    """POST one Chat Completions request and return its generated text."""

    request = (url, payload)
    with open_response(*request, timeout=timeout + 30) as response:
        if payload.get("stream"):
            result = _read_sse(response, raw=raw)
        else:
            body = json.load(response)
            if raw:
                print(json.dumps(body, ensure_ascii=False))
            if "error" in body:
                raise RuntimeError(str(body["error"]))
            try:
                result = body["choices"][0]["message"]["content"]
            except (KeyError, IndexError, TypeError) as exc:
                raise RuntimeError(
                    "response has no choices[0].message.content"
                ) from exc
            if not isinstance(result, str):
                raise RuntimeError("response message content must be text")
            if not raw:
                print(result)

    if require_output and not result.strip():
        raise RuntimeError("request finished without generated text")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    media = parser.add_mutually_exclusive_group(required=True)
    media.add_argument(
        "--image", help="local path, file:// URI, HTTP(S) URL, or data URI"
    )
    media.add_argument(
        "--video", help="local path, file:// URI, HTTP(S) URL, or data URI"
    )
    parser.add_argument("--prompt", default="请详细描述这张图片。")
    parser.add_argument(
        "--url", default="http://127.0.0.1:8181/v1/chat/completions"
    )
    parser.add_argument("--session-id", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument(
        "--stream", action="store_true", help="use OpenAI SSE streaming"
    )
    parser.add_argument(
        "--raw", action="store_true", help="print the raw OpenAI response"
    )
    parser.add_argument("--require-output", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        image = (
            normalize_media_location(args.image, modality="image")
            if args.image
            else None
        )
        video = (
            normalize_media_location(args.video, modality="video")
            if args.video
            else None
        )
        payload = build_request(
            image=image,
            video=video,
            prompt=args.prompt,
            session_id=args.session_id or f"qwen3-vl-{uuid.uuid4().hex}",
            timeout=args.timeout,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            stream=args.stream,
        )
        export_path = os.environ.get("OMNI_FLOW_EXPORT_REQUEST")
        if export_path:
            from omni_flow.ci.benchmark.command_stress import atomic_write_json
            payload["model"] = os.environ.get("OMNI_FLOW_EXPORT_MODEL", payload["model"])
            atomic_write_json(Path(export_path), dict(
                export_contract="wire-request-v1", url=args.url, payload=payload,
                framing="sse" if payload.get("stream") else "json"))
            return
        post_completion(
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
