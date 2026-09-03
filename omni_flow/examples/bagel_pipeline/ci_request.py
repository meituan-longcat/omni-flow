#!/usr/bin/env python3
"""Run one BAGEL generation request and retain its media and metrics."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time
import urllib.request

try:
    from omni_flow.compute_flow.entry.stream_protocol import parse_frame, validate_frames
    from omni_flow.examples.bagel_pipeline.request import build_payload
except ModuleNotFoundError:
    repository_root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(repository_root))
    from omni_flow.compute_flow.entry.stream_protocol import (  # type: ignore[no-redef]
        parse_frame,
        validate_frames,
    )
    from omni_flow.examples.bagel_pipeline.request import (  # type: ignore[no-redef]
        build_payload,
    )


def _media_path(frames: list[dict]) -> Path:
    for frame in reversed(frames):
        data = frame.get("data") or {}
        for key in ("response_json", "image_response"):
            value = data.get(key)
            if isinstance(value, str) and value:
                return Path(value.removeprefix("file://")).resolve(strict=True)
    raise RuntimeError("BAGEL response did not contain generated media")


def main() -> int:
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
    args = parser.parse_args()
    if args.steps < 1 or (args.warmup_steps is not None and args.warmup_steps < 1):
        parser.error("--steps and --warmup-steps must be positive")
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
    request = urllib.request.Request(
        args.server.rstrip("/") + "/request",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    frames = []
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=3600) as response:
        for line_number, raw in enumerate(response, start=1):
            text = raw.decode("utf-8", errors="strict").strip()
            if not text:
                continue
            frame = parse_frame(text, line_number=line_number)
            if frame["kind"] == "error":
                raise RuntimeError(f"BAGEL error frame: {frame.get('data')}")
            frames.append(frame)
            print(text, flush=True)
    validate_frames(frames)
    elapsed_ms = (time.perf_counter() - started) * 1000
    source = _media_path(frames)
    args.output_media.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, args.output_media)
    report = {
        "schema_version": "1.0",
        "passed": True,
        "e2e_ms": elapsed_ms,
        "media_bytes": args.output_media.stat().st_size,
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
