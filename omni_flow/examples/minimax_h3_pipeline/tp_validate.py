#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Load the real H3 DiT with TP ranks and run one deterministic smoke request."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from omni_flow.examples.minimax_h3_pipeline.role_impl.minimax_h3.runtime import (
    H3GenerateSpec,
    H3TextCondition,
)
from omni_flow.examples.minimax_h3_pipeline.role_impl.minimax_h3.tp_runtime import (
    H3DistributedRuntime,
)


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--tp-size", type=int, default=2)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=448)
    parser.add_argument("--duration", type=float, default=4.0)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--text-rows", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1101)
    parser.add_argument("--startup-timeout", type=float, default=1800)
    parser.add_argument("--request-timeout", type=float, default=1800)
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    component = Path(args.model_path).expanduser().resolve(strict=True) / "transformer"
    if not component.is_dir():
        raise SystemExit(f"FL2VA transformer component is missing: {component}")
    if args.text_rows <= 0:
        raise SystemExit("--text-rows must be positive")
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    text = H3TextCondition(
        torch.randn(
            args.text_rows,
            5120,
            generator=generator,
            dtype=torch.float32,
        ),
        torch.ones(args.text_rows, dtype=torch.long),
    )
    spec = H3GenerateSpec(
        "t2va",
        args.duration,
        args.height,
        args.width,
        args.steps,
        args.seed,
        output_id="tp-smoke",
    )
    started = perf_counter()
    runtime = H3DistributedRuntime(
        component,
        tensor_parallel_size=args.tp_size,
        shared_weights=False,
        device_kind="cuda",
        startup_timeout_seconds=args.startup_timeout,
        request_timeout_seconds=args.request_timeout,
    )
    load_seconds = perf_counter() - started
    try:
        generate_started = perf_counter()
        result = runtime.generate_latents(spec, text)
        generate_seconds = perf_counter() - generate_started
        if not torch.isfinite(result.video_latent).all():
            raise RuntimeError("TP video latent contains non-finite values")
        if not torch.isfinite(result.audio_latent).all():
            raise RuntimeError("TP audio latent contains non-finite values")
        metrics = runtime.last_metrics
        print(
            json.dumps(
                {
                    "schema_version": "1.0",
                    "checkpoint": str(component),
                    "tensor_parallel_size": args.tp_size,
                    "load_seconds": load_seconds,
                    "generate_seconds": generate_seconds,
                    "step_seconds": [item.elapsed_ns / 1e9 for item in result.metrics],
                    "condition_refine_seconds": result.condition_refine_ns / 1e9,
                    "current_tokens": result.layout.used_length,
                    "local_weight_bytes_by_rank": list(
                        metrics.local_weight_bytes_by_rank
                    ),
                    "baseline_allocated_bytes_by_rank": list(
                        metrics.baseline_allocated_by_rank
                    ),
                    "peak_allocated_bytes_by_rank": list(
                        metrics.peak_allocated_by_rank
                    ),
                    "video_shape": list(result.video_latent.shape),
                    "audio_shape": list(result.audio_latent.shape),
                    "video_checksum": float(result.video_latent.double().sum()),
                    "audio_checksum": float(result.audio_latent.double().sum()),
                    "finite": True,
                },
                indent=2,
                sort_keys=True,
            )
        )
    finally:
        runtime.close()


if __name__ == "__main__":
    main()
