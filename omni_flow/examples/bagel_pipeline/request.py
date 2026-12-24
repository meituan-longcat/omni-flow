#!/usr/bin/env python3
"""Send one request to the native BAGEL graph endpoint."""

from __future__ import annotations


import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import argparse
import base64
import json
import mimetypes
import os
import uuid
from typing import Any

try:
    from omni_flow.compute_flow.entry.stream_protocol import (
        StreamProtocolError,
        SYSTEM_FINISH,
        parse_frame,
        validate_frames,
    )
    from omni_flow.examples.tools.openai_chat_client import (
        graph_envelope_to_chat,
        iter_native_frames,
    )
except ModuleNotFoundError:
    repository_root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(repository_root))
    from omni_flow.compute_flow.entry.stream_protocol import (  # type: ignore[no-redef]
        StreamProtocolError,
        SYSTEM_FINISH,
        parse_frame,
        validate_frames,
    )
    from omni_flow.examples.tools.openai_chat_client import (  # type: ignore[no-redef]
        graph_envelope_to_chat,
        iter_native_frames,
    )


TASK_GRAPHS = {
    "text2img": "send_request",
    "img2img": "send_request",
    "img2text": "understand",
    "text2text": "understand",
}


from omni_flow.utils.client.sync_http import open_response


def _print_frame(value: str) -> None:
    print(value, flush=True)


def forward_validated_stream(response, emit=_print_frame) -> None:
    """Forward a strict OmniFlow NDJSON stream without hiding bad frames."""

    frames: list[dict[str, Any]] = []
    for line_number, raw in enumerate(response, start=1):
        text = raw.decode("utf-8", errors="strict").strip()
        if not text:
            continue
        frame = parse_frame(text, line_number=line_number)
        if frames and SYSTEM_FINISH in (frames[-1].get("data") or {}):
            raise StreamProtocolError("physical finish frame must terminate the stream")
        if frame["kind"] == "error":
            raise StreamProtocolError(
                f"server error frame {line_number}: "
                f"{frame.get('data') or 'backend failed'}"
            )
        frames.append(frame)
        emit(text)
    validate_frames(frames)


def media_part(path: str) -> dict[str, Any]:
    source = Path(path).expanduser().resolve(strict=True)
    mime = mimetypes.guess_type(source.name)[0] or "image/png"
    encoded = base64.b64encode(source.read_bytes()).decode("ascii")
    return {
        "type": "image_url",
        "image_url": {"url": f"data:{mime};base64,{encoded}"},
    }


def build_payload(
    *,
    task: str,
    prompt: str,
    image: str | None = None,
    steps: int = 50,
    seed: int = 42,
    height: int = 1024,
    width: int = 1024,
    cfg_text_scale: float = 4.0,
    cfg_img_scale: float | None = None,
) -> dict[str, Any]:
    if task not in TASK_GRAPHS:
        raise ValueError(f"unsupported BAGEL task: {task}")
    if task in {"img2img", "img2text"} and not image:
        raise ValueError(f"BAGEL task {task} requires --image")
    if cfg_img_scale is None:
        cfg_img_scale = 2.0 if task == "img2img" else 1.5
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    if image:
        content.append(media_part(image))
    input_request = {
        "task": task,
        "mode": task,
        "messages": [{"role": "user", "content": content}],
        "height": height,
        "width": width,
        "num_inference_steps": steps,
        "seed": seed,
        "cfg_text_scale": cfg_text_scale,
        "cfg_img_scale": cfg_img_scale,
    }
    if task == "img2img":
        input_request.update({
            "cfg_interval": [0.0, 1.0],
            "cfg_renorm_type": "text_channel",
        })
    return {
        "name": TASK_GRAPHS[task],
        "meta": {"session_id": f"bagel-{uuid.uuid4().hex}"},
        "input_params": {"input_request": input_request},
        "timeout": 1800,
    }


def main() -> None:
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
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--cfg-text-scale", type=float, default=4.0)
    parser.add_argument("--cfg-img-scale", type=float)
    args = parser.parse_args()

    payload = build_payload(
        task=args.task,
        prompt=args.prompt,
        image=args.image,
        steps=args.steps,
        seed=args.seed,
        height=args.height,
        width=args.width,
        cfg_text_scale=args.cfg_text_scale,
        cfg_img_scale=args.cfg_img_scale,
    )
    endpoint = args.server.rstrip("/") + "/v1/chat/completions"
    request = (endpoint, graph_envelope_to_chat(payload, endpoint))
    with open_response(*request) as response:
        for raw in iter_native_frames(response):
            _print_frame(raw.decode("utf-8", errors="strict").rstrip("\r\n"))


if __name__ == "__main__":
    main()
