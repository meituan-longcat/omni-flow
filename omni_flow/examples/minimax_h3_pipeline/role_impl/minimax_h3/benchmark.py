# SPDX-License-Identifier: Apache-2.0
"""Control-plane and checkpoint-I/O microbenchmarks for MiniMax H3.

This benchmark intentionally does not label itself an inference benchmark.
The denoiser/decoder numbers are added only after the native leaf executor is
available, so metadata and filesystem throughput cannot be confused with model
latency.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from omni_flow.compute_flow.diffusion.program.validator import ProgramValidator
from .adapter import MiniMaxH3Adapter, build_h3_program
from .math import (
    H3ShapePlan,
    build_dual_schedule,
    dual_euler_step,
    patchify_video_latent,
    unpatchify_video_tokens,
)
from .weights import audit_h3_transformer


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int((len(ordered) - 1) * fraction)))
    return ordered[index]


def _timings(iterations: int, function: object) -> dict[str, float]:
    if not callable(function):
        raise TypeError("benchmark target must be callable")
    samples: list[float] = []
    for _ in range(iterations):
        started = time.perf_counter()
        function()
        samples.append((time.perf_counter() - started) * 1000)
    return {
        "iterations": iterations,
        "median_ms": statistics.median(samples),
        "p95_ms": _percentile(samples, 0.95),
        "min_ms": min(samples),
        "max_ms": max(samples),
    }


def _read_component(
    adapter: MiniMaxH3Adapter,
    component_id: str,
    byte_limit: int,
) -> dict[str, float | int | str]:
    component = adapter.inventory.component(component_id)
    remaining = byte_limit
    consumed = 0
    started = time.perf_counter()
    for shard in component.shards:
        path = Path(adapter.inventory.model_root) / shard.relative_path
        with path.open("rb", buffering=0) as stream:
            while remaining > 0:
                block = stream.read(min(16 * 1024 * 1024, remaining))
                if not block:
                    break
                consumed += len(block)
                remaining -= len(block)
        if remaining == 0:
            break
    elapsed = time.perf_counter() - started
    gib = consumed / (1024**3)
    return {
        "component_id": component_id,
        "bytes_read": consumed,
        "elapsed_seconds": elapsed,
        "gib_per_second": 0.0 if elapsed == 0 else gib / elapsed,
        "requested_bytes": byte_limit,
    }


def _gpu_primitives(
    *,
    device_index: int,
    iterations: int,
    duration_seconds: float,
    height: int,
    width: int,
) -> dict[str, object]:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - deployment dependency
        raise RuntimeError("GPU primitive benchmark requires PyTorch") from exc
    from omni_flow.compute_flow.utils.device import (
        DeviceAdapter,
        has_available_accelerator,
        resolve_actor_device,
    )

    if not has_available_accelerator():
        raise RuntimeError("accelerator primitive benchmark requires a registered accelerator")
    if iterations < 1:
        raise ValueError("GPU iterations must be positive")
    base_device = resolve_actor_device()
    device = torch.device(base_device.type, device_index)
    device_adapter = DeviceAdapter(device)
    shape = H3ShapePlan.build(duration_seconds, height, width)
    device_adapter.activate()
    device_adapter.empty_cache()
    device_adapter.reset_peak_memory_stats()
    video = torch.randn(
        (
            1,
            24,
            shape.video_latent_t,
            shape.video_latent_h,
            shape.video_latent_w,
        ),
        device=device,
        dtype=torch.bfloat16,
    )
    audio = torch.randn(
        (1, 2, shape.audio_latent_t, 32),
        device=device,
        dtype=torch.bfloat16,
    )
    video_prediction = torch.randn_like(video)
    audio_prediction = torch.randn_like(audio)
    schedule = build_dual_schedule(50)

    for _ in range(5):
        tokens = patchify_video_latent(video)
        unpatchify_video_tokens(
            tokens,
            frames=shape.video_latent_t,
            height=shape.video_latent_h,
            width=shape.video_latent_w,
        )
        dual_euler_step(
            video,
            audio,
            video_prediction,
            audio_prediction,
            schedule,
            0,
        )
    device_adapter.synchronize()

    def time_cuda(function: object) -> float:
        if not callable(function):
            raise TypeError("accelerator benchmark target must be callable")
        start = device_adapter.create_timing_event()
        end = device_adapter.create_timing_event()
        if start is None or end is None:
            device_adapter.synchronize()
            started = time.perf_counter()
            for _ in range(iterations):
                function()
            device_adapter.synchronize()
            return ((time.perf_counter() - started) * 1000.0) / iterations
        start.record()
        for _ in range(iterations):
            function()
        end.record()
        end.synchronize()
        return start.elapsed_time(end) / iterations

    tokens = patchify_video_latent(video)
    patchify_ms = time_cuda(lambda: patchify_video_latent(video))
    unpatchify_ms = time_cuda(
        lambda: unpatchify_video_tokens(
            tokens,
            frames=shape.video_latent_t,
            height=shape.video_latent_h,
            width=shape.video_latent_w,
        )
    )
    dual_euler_ms = time_cuda(
        lambda: dual_euler_step(
            video,
            audio,
            video_prediction,
            audio_prediction,
            schedule,
            0,
        )
    )
    device_adapter.synchronize()
    return {
        "device": str(device),
        "device_name": device_adapter.device_name(),
        "iterations": iterations,
        "shape": {
            "duration_seconds": duration_seconds,
            "height": height,
            "width": width,
            "frames": shape.frames,
            "video_latent": [
                1,
                24,
                shape.video_latent_t,
                shape.video_latent_h,
                shape.video_latent_w,
            ],
            "audio_latent": [1, 2, shape.audio_latent_t, 32],
            "video_tokens": shape.video_tokens,
            "audio_tokens": shape.audio_tokens,
        },
        "patchify_ms": patchify_ms,
        "unpatchify_ms": unpatchify_ms,
        "dual_euler_ms": dual_euler_ms,
        "peak_allocated_bytes": device_adapter.max_memory_allocated(),
        "peak_reserved_bytes": device_adapter.max_memory_reserved(),
    }


def _real_transformer_smoke(
    adapter: MiniMaxH3Adapter,
    *,
    variant: str,
    device_index: int,
    iterations: int,
    production_shape: tuple[float, int, int] | None = None,
) -> dict[str, object]:
    """Load all real DiT weights and time a minimal packed sequence.

    Three rows exercise every parameter in all 50 blocks while deliberately
    avoiding any claim about production video-token throughput.
    """

    try:
        import torch
    except ImportError as exc:  # pragma: no cover - deployment dependency
        raise RuntimeError("real H3 smoke benchmark requires PyTorch") from exc
    from .loading import load_native_h3_transformer

    if variant not in {"fl2va", "ref2va"}:
        raise ValueError("real transformer variant must be fl2va or ref2va")
    if iterations < 1:
        raise ValueError("real transformer iterations must be positive")
    component_id = f"h3.dit.{variant}"
    component = adapter.inventory.component(component_id)
    component_path = Path(adapter.inventory.model_root) / component.source_partition
    from omni_flow.compute_flow.utils.device import DeviceAdapter, resolve_actor_device

    base_device = resolve_actor_device()
    device = torch.device(base_device.type, device_index)
    device_adapter = DeviceAdapter(device)
    model, load_stats = load_native_h3_transformer(component_path, device=device)
    video = torch.randn((1, 1, 96), device=device, dtype=torch.float32)
    audio = torch.randn((1, 1, 32), device=device, dtype=torch.float32)
    text = torch.randn((1, 1, 5120), device=device, dtype=torch.bfloat16)
    timestep = torch.tensor((1.0, 0.0, 1.0), device=device)
    timestep_indices = torch.tensor((0, 1, 2), device=device)
    token_tags = torch.tensor((0, 1, 2), device=device)
    position_ids = torch.zeros((3, 3), dtype=torch.long, device=device)
    video_indices = torch.tensor((0,), device=device)
    text_indices = torch.tensor((1,), device=device)
    audio_indices = torch.tensor((2,), device=device)
    samples: list[float] = []
    output = None
    with torch.inference_mode():
        for _ in range(iterations + 1):
            device_adapter.synchronize()
            started = time.perf_counter()
            output = model(
                video,
                audio,
                text,
                timestep,
                timestep_indices,
                token_tags,
                position_ids,
                video_indices,
                audio_indices,
                text_indices,
            )
            device_adapter.synchronize()
            samples.append((time.perf_counter() - started) * 1000)
    assert output is not None
    warm = samples[1:]
    result: dict[str, object] = {
        "scope": "full_33b_dit_minimal_3_row_correctness_leaf",
        "production_shape_measured": False,
        "variant": variant,
        "device": str(device),
        "load": load_stats.to_dict(),
        "cold_forward_ms": samples[0],
        "warm_forward": {
            "iterations": iterations,
            "median_ms": statistics.median(warm),
            "p95_ms": _percentile(warm, 0.95),
            "min_ms": min(warm),
            "max_ms": max(warm),
        },
        "video_finite": bool(torch.isfinite(output.video).all()),
        "audio_finite": bool(torch.isfinite(output.audio).all()),
        "allocated_bytes": device_adapter.memory_allocated(),
        "reserved_bytes": device_adapter.memory_reserved(),
    }
    if production_shape is not None:
        from .runtime import (
            H3GenerateSpec,
            H3GenerationRuntime,
            H3NativeModelDenoiser,
            H3TextCondition,
        )

        duration_seconds, height, width = production_shape
        text = H3TextCondition(
            torch.zeros((16, 5120), dtype=torch.bfloat16),
            torch.ones(16, dtype=torch.long),
        )
        spec = H3GenerateSpec(
            "t2va", duration_seconds, height, width, 2, 20260822
        )
        device_adapter.reset_peak_memory_stats()
        device_adapter.synchronize()
        started = time.perf_counter()
        shape_output = H3GenerationRuntime(
            H3NativeModelDenoiser(model), device=device
        ).generate_latents(spec, text)
        device_adapter.synchronize()
        result["production_shape_one_step"] = {
            "duration_seconds": duration_seconds,
            "height": height,
            "width": width,
            "frames": shape_output.shape.frames,
            "packed_used_rows": shape_output.layout.used_length,
            "packed_aligned_rows": shape_output.layout.sequence_length,
            "elapsed_seconds": time.perf_counter() - started,
            "peak_allocated_bytes": device_adapter.max_memory_allocated(),
            "peak_reserved_bytes": device_adapter.max_memory_reserved(),
            "video_finite": bool(torch.isfinite(shape_output.video_latent).all()),
            "audio_finite": bool(torch.isfinite(shape_output.audio_latent).all()),
        }
        result["production_shape_measured"] = True
    return result


def run_benchmark(
    model_path: str,
    *,
    iterations: int = 20,
    read_component: str | None = None,
    read_bytes: int = 0,
    gpu_device: int | None = None,
    gpu_iterations: int = 100,
    duration_seconds: float = 4.0,
    height: int = 768,
    width: int = 1344,
    audit_tp_size: int | None = None,
    real_transformer: str | None = None,
    real_transformer_device: int = 0,
    real_transformer_iterations: int = 2,
    real_transformer_shape: bool = False,
) -> dict[str, object]:
    if iterations < 1:
        raise ValueError("iterations must be positive")
    model_root = str(Path(model_path).expanduser().resolve(strict=True))
    discovery = _timings(iterations, lambda: MiniMaxH3Adapter(model_root))
    adapter = MiniMaxH3Adapter(model_root)
    validator = ProgramValidator()

    def build_validate() -> None:
        for variant in ("fl2va", "ref2va"):
            validator.validate(
                build_h3_program(variant),
                require_terminal=False,
                allow_system_ops=False,
            )

    result: dict[str, object] = {
        "benchmark": "minimax_h3_control_plane_v1",
        "model_path": model_root,
        "inventory_digest": adapter.inventory.digest,
        "logical_weight_bytes": adapter.inventory.logical_weight_bytes,
        "variant_logical_weight_bytes": {
            variant: adapter.inventory.variant_logical_weight_bytes(variant)
            for variant in ("fl2va", "ref2va")
        },
        "metadata_discovery": discovery,
        "program_build_validate": _timings(iterations, build_validate),
        "inference_measured": False,
        "inference_status": "real transformer smoke benchmark was not requested",
    }
    if read_component is not None:
        if read_bytes <= 0:
            raise ValueError("read_bytes must be positive with read_component")
        result["checkpoint_sequential_read"] = _read_component(
            adapter, read_component, read_bytes
        )
    if gpu_device is not None:
        result["gpu_primitives"] = _gpu_primitives(
            device_index=gpu_device,
            iterations=gpu_iterations,
            duration_seconds=duration_seconds,
            height=height,
            width=width,
        )
    if audit_tp_size is not None:
        started = time.perf_counter()
        audits = tuple(
            audit_h3_transformer(
                adapter.inventory,
                variant,
                tensor_parallel_size=audit_tp_size,
            )
            for variant in ("fl2va", "ref2va")
        )
        result["transformer_schema_audit"] = {
            "elapsed_seconds": time.perf_counter() - started,
            "variants": [item.to_dict() for item in audits],
        }
    if real_transformer is not None:
        result["real_transformer_smoke"] = _real_transformer_smoke(
            adapter,
            variant=real_transformer,
            device_index=real_transformer_device,
            iterations=real_transformer_iterations,
            production_shape=(duration_seconds, height, width)
            if real_transformer_shape
            else None,
        )
        result["inference_measured"] = True
        result["inference_status"] = (
            "full real denoiser weights executed at the requested packed shape"
            if real_transformer_shape
            else "full real denoiser weights executed at 3 packed rows; "
            "production video-token and end-to-end performance not measured"
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--read-component")
    parser.add_argument("--read-gib", type=float, default=0.0)
    parser.add_argument("--gpu-device", type=int)
    parser.add_argument("--gpu-iterations", type=int, default=100)
    parser.add_argument("--duration-seconds", type=float, default=4.0)
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--width", type=int, default=1344)
    parser.add_argument("--audit-tp-size", type=int)
    parser.add_argument("--real-transformer", choices=("fl2va", "ref2va"))
    parser.add_argument("--real-transformer-device", type=int, default=0)
    parser.add_argument("--real-transformer-iterations", type=int, default=2)
    parser.add_argument(
        "--real-transformer-shape",
        action="store_true",
        help="run one real packed denoise step at --duration/--height/--width",
    )
    args = parser.parse_args()
    result = run_benchmark(
        args.model_path,
        iterations=args.iterations,
        read_component=args.read_component,
        read_bytes=round(args.read_gib * 1024**3),
        gpu_device=args.gpu_device,
        gpu_iterations=args.gpu_iterations,
        duration_seconds=args.duration_seconds,
        height=args.height,
        width=args.width,
        audit_tp_size=args.audit_tp_size,
        real_transformer=args.real_transformer,
        real_transformer_device=args.real_transformer_device,
        real_transformer_iterations=args.real_transformer_iterations,
        real_transformer_shape=args.real_transformer_shape,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
