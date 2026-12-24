#!/usr/bin/env python3
"""Run one BAGEL generation request and retain its media and metrics."""

from __future__ import annotations


import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import argparse
import json
import os
import shutil

try:
    from omni_flow.compute_flow.entry.stream_protocol import parse_frame
    from omni_flow.examples.bagel_pipeline.request import build_payload
    from omni_flow.examples.tools.openai_chat_client import graph_envelope_to_chat, iter_native_frames
except ModuleNotFoundError:
    repository_root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(repository_root))
    from omni_flow.compute_flow.entry.stream_protocol import (  # type: ignore[no-redef]
        parse_frame,
    )
    from omni_flow.examples.bagel_pipeline.request import (  # type: ignore[no-redef]
        build_payload,
    )
    from omni_flow.examples.tools.openai_chat_client import (  # type: ignore[no-redef]
        graph_envelope_to_chat, iter_native_frames,
    )


from omni_flow.utils.client.sync_http import open_response


def _media_path(frames: list[dict]) -> Path:
    for frame in reversed(frames):
        data = frame.get("data") or {}
        for key in ("response_json", "image_response"):
            value = data.get(key)
            if isinstance(value, str) and value:
                return Path(value.removeprefix("file://")).resolve(strict=True)
    raise RuntimeError("BAGEL response did not contain generated media")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--server",
        default=os.environ.get(
            "OMNI_CI_SERVICE_BASE_URL", "http://127.0.0.1:8181"
        ),
    )
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--output-media", type=Path, required=True)
    parser.add_argument("--result-json", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.steps < 1 or (args.warmup_steps is not None and args.warmup_steps < 1):
        parser.error("--steps and --warmup-steps must be positive")
    return args


def prepare_native(options, requests, warmup, *, directory):
    from omni_flow.utils.client import batch as native_client
    from omni_flow.ci.benchmark.native_benchmark import Prepared, rebase_artifact_path, template_row_id
    from omni_flow.ci.benchmark.native_command import input_cases
    bound, specs, models = {}, {"requests": [], "warmup": []}, {}
    for identity, path, argv in input_cases(options, requests, warmup, directory):
        args = parse_args(argv)
        phase = "warmup" if identity.startswith("warmup-") else "measured"
        steps = args.warmup_steps if phase == "warmup" and args.warmup_steps is not None else args.steps
        envelope = build_payload(task="text2img", prompt=args.prompt, steps=steps, seed=args.seed,
                                 height=args.height, width=args.width)
        endpoint = args.server.rstrip("/") + "/v1/chat/completions"
        if endpoint not in models:
            models[endpoint] = native_client.discover_model(endpoint)
        payload = graph_envelope_to_chat(envelope, endpoint, model=models[endpoint])
        specs["warmup" if phase == "warmup" else "requests"].append(native_client.http_spec(endpoint, payload))
        bound[identity] = args, phase, steps
    def evaluate(row, path):
        args, phase, steps = bound[template_row_id(row)]
        frames = native_client.native_frames(row, path)
        source = _media_path(frames)
        output_media = rebase_artifact_path(args.output_media, directory, row, path)
        result_json = rebase_artifact_path(args.result_json, directory, row, path)
        output_media.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, output_media)
        report = dict(schema_version="1.0", passed=True, e2e_ms=(row["drained_ns"]-row["start_ns"])/1e6,
            media_bytes=output_media.stat().st_size, source_media=str(source.resolve()),
            output_media=str(output_media.resolve()),
            seed=args.seed, steps=steps, phase=phase, height=args.height, width=args.width)
        result_json.write_text(json.dumps(report, indent=2)+"\n")
        return dict(report, ok=True, error="")
    return Prepared(specs["requests"], specs["warmup"], evaluate)


def main() -> int:
    args = parse_args()
    phase = os.environ.get("OMNI_STRESS_PHASE", "measured")
    steps = (
        args.warmup_steps
        if phase == "warmup" and args.warmup_steps is not None
        else args.steps
    )
    payload = build_payload(
        task="text2img",
        prompt=args.prompt,
        steps=steps,
        seed=args.seed,
        height=args.height,
        width=args.width,
    )
    endpoint = args.server.rstrip("/") + "/v1/chat/completions"
    request = (endpoint, graph_envelope_to_chat(payload, endpoint))
    frames = []
    with open_response(*request, timeout=3600) as response:
        for line_number, raw in enumerate(iter_native_frames(response), start=1):
            text = raw.decode("utf-8", errors="strict").strip()
            if not text:
                continue
            frame = parse_frame(text, line_number=line_number)
            if frame["kind"] == "error":
                raise RuntimeError(f"BAGEL error frame: {frame.get('data')}")
            frames.append(frame)
            print(text, flush=True)
    elapsed_ms = response.elapsed_ms
    source = _media_path(frames)
    args.output_media.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, args.output_media)
    report = {
        "schema_version": "1.0",
        "passed": True,
        "e2e_ms": elapsed_ms,
        "media_bytes": args.output_media.stat().st_size,
        "source_media": str(source.resolve()),
        "output_media": str(args.output_media.resolve()),
        "seed": args.seed,
        "steps": steps,
        "phase": phase,
        "height": args.height,
        "width": args.width,
    }
    args.result_json.parent.mkdir(parents=True, exist_ok=True)
    args.result_json.write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
