#!/usr/bin/env python3
"""Submit a MiniMax-H3 T2VA, FL2VA, or Ref2VA graph request."""

from __future__ import annotations


import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import argparse
import json
import os
import uuid

from omni_flow.examples.tools.openai_chat_client import graph_envelope_to_chat, iter_native_frames


from omni_flow.utils.client.sync_http import open_response


def build_payload(
    *,
    task: str,
    prompt: str,
    images: list[str] | tuple[str, ...] = (),
    videos: list[str] | tuple[str, ...] = (),
    audios: list[str] | tuple[str, ...] = (),
    references: list[tuple[str, str]] | tuple[tuple[str, str], ...] = (),
    duration: float = 4.0,
    height: int = 768,
    width: int = 1344,
    steps: int = 50,
    seed: int = 0,
    output_path: str | None = None,
    session_id: str | None = None,
    max_chunks: int | None = None,
) -> dict[str, object]:
    """Build the internal graph fixture used to form a Chat request."""

    if task not in {"t2va", "fl2va", "ref2va"}:
        raise ValueError("task must be t2va, fl2va, or ref2va")
    if task == "t2va" and (images or videos or audios or references):
        raise ValueError("references are only valid for fl2va or ref2va")
    if task == "fl2va" and not 1 <= len(images) <= 2:
        raise ValueError("fl2va requires one or two images")
    if task == "fl2va" and (videos or audios or references):
        raise ValueError("fl2va accepts image keyframes only")
    if max_chunks is not None:
        if (
            isinstance(max_chunks, bool)
            or not isinstance(max_chunks, int)
            or max_chunks <= 0
        ):
            raise ValueError("max_chunks must be a positive integer")
        if max_chunks > max(1, int(duration // 4.0)):
            raise ValueError("each H3 semantic chunk must cover at least four seconds")
    conditions = []
    if references and (images or videos or audios):
        raise ValueError("ordered references cannot be mixed with grouped media lists")
    ordered = list(references)
    if not ordered:
        ordered = [("image", value) for value in images]
        ordered += [("video", value) for value in videos]
        ordered += [("audio", value) for value in audios]
    image_index = 0
    for kind, value in ordered:
        if kind not in {"image", "video", "audio"}:
            raise ValueError(f"unknown reference kind: {kind}")
        uri = value if "://" in value else str(Path(value).expanduser().resolve())
        condition = {"type": kind, "uri": uri}
        if task == "fl2va":
            condition["frame_index"] = 0 if image_index == 0 else -1
            image_index += 1
        conditions.append(condition)
    if task == "ref2va" and not any(
        item["type"] in {"image", "video"} for item in conditions
    ):
        raise ValueError("ref2va requires at least one image or video")
    input_request: dict[str, object] = {
        "task": task,
        "prompt": prompt,
        "conditions": conditions,
        "target": {
            "duration_seconds": duration,
            "height": height,
            "width": width,
        },
        "num_inference_steps": steps,
        "seed": seed,
    }
    if output_path is not None:
        input_request["output_path"] = str(Path(output_path).expanduser().resolve())
    if max_chunks is not None:
        input_request["stream"] = {
            "mode": "chunk",
            "max_chunks": max_chunks,
            "semantic_chunk_profile_ref": "minimax_h3.causal_latent.v1",
        }
    return {
        "name": "generate_video",
        "meta": {"session_id": session_id or f"h3-{uuid.uuid4().hex}"},
        "input_params": {"input_request": input_request},
        "timeout": 24 * 3600,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=os.environ.get(
        "OMNI_CI_SERVICE_ENDPOINT", "http://127.0.0.1:8181/v1/chat/completions"
    ))
    parser.add_argument("--task", choices=("t2va", "fl2va", "ref2va"), default="t2va")
    prompt_group = parser.add_mutually_exclusive_group(required=True)
    prompt_group.add_argument("--prompt")
    prompt_group.add_argument(
        "--prompt-file",
        type=Path,
        help="UTF-8 prompt file; recommended for full Ref2VA Context-IR",
    )
    parser.add_argument(
        "--image",
        action="append",
        default=[],
        help="FL2VA keyframe path/URL; repeat once for the last frame",
    )
    parser.add_argument("--video", action="append", default=[])
    parser.add_argument("--audio", action="append", default=[])
    parser.add_argument(
        "--reference",
        action="append",
        default=[],
        metavar="TYPE=URI",
        help="ordered Ref2VA reference; TYPE is image, video, or audio",
    )
    parser.add_argument("--duration", type=float, default=4.0)
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--width", type=int, default=1344)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--max-chunks",
        type=int,
        help="emit causal semantic chunks; every H3 chunk is at least four seconds",
    )
    parser.add_argument(
        "--session-id",
        help="stable request identity used by abort.py; generated when omitted",
    )
    parser.add_argument(
        "--output-path",
        help="write the final MP4 to this path instead of the service default",
    )
    args = parser.parse_args()
    if args.task == "t2va" and (
        args.image or args.video or args.audio or args.reference
    ):
        parser.error("t2va does not accept references")
    if args.task == "fl2va" and not 1 <= len(args.image) <= 2:
        parser.error("--task fl2va requires one or two --image values")
    ordered_references = []
    for value in args.reference:
        if "=" not in value:
            parser.error("--reference must use TYPE=URI")
        kind, uri = value.split("=", 1)
        if kind not in {"image", "video", "audio"} or not uri:
            parser.error("--reference TYPE must be image, video, or audio")
        ordered_references.append((kind, uri))
    prompt = (
        args.prompt_file.expanduser().read_text(encoding="utf-8")
        if args.prompt_file is not None
        else args.prompt
    )
    payload = build_payload(
        task=args.task,
        prompt=prompt,
        images=args.image,
        videos=args.video,
        audios=args.audio,
        references=ordered_references,
        duration=args.duration,
        height=args.height,
        width=args.width,
        steps=args.steps,
        seed=args.seed,
        output_path=args.output_path,
        session_id=args.session_id,
        max_chunks=args.max_chunks,
    )
    request = (args.url, graph_envelope_to_chat(payload, args.url))
    with open_response(*request, timeout=24 * 3600) as response:
        for line in iter_native_frames(response):
            print(line.decode().rstrip())


if __name__ == "__main__":
    main()
