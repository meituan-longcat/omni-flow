#!/usr/bin/env python3
"""Benchmark a local LeRobot SmolVLA checkpoint with deterministic inputs.

This deliberately bypasses dataset processors so that the measured region matches
the policy/model path used by the OmniFlow SmolVLA service.  Input images are in
[0, 1], state is already normalized, and actions are returned in model space.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from omni_flow.compute_flow.utils.modeling.gpt2_tokenizer import GPT2BPETokenizer
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.smolvla import smolvlm_with_expert
from lerobot.utils.constants import (
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
    OBS_STATE,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--vlm", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--task", default="pick up the object")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--runs", type=int, default=7)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--compile-mode", default="reduce-overhead")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument(
        "--output-json",
        type=Path,
        help="optionally persist the reference action tensor for parity checks",
    )
    return parser.parse_args()


def load_image(path: Path, device: torch.device) -> torch.Tensor:
    image = Image.open(path).convert("RGB")
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(device)


def make_batch(
    config: SmolVLAConfig,
    tokenizer: GPT2BPETokenizer,
    image: torch.Tensor,
    task: str,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    text = task.rstrip() + "\n"
    tokens = tokenizer(
        text,
        max_length=config.tokenizer_max_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    batch = {
        key: image for key in config.image_features
    }
    batch[OBS_STATE] = torch.zeros((1, config.input_features[OBS_STATE].shape[0]), device=device)
    batch[OBS_LANGUAGE_TOKENS] = tokens["input_ids"].to(device)
    batch[OBS_LANGUAGE_ATTENTION_MASK] = tokens["attention_mask"].to(device, dtype=torch.bool)
    return batch


class CudaPhaseProfiler:
    def __init__(self, policy: SmolVLAPolicy) -> None:
        self.policy = policy
        self.events: dict[str, list[tuple[torch.cuda.Event, torch.cuda.Event]]] = defaultdict(list)

    def _wrap(self, owner: object, name: str, phase: str) -> None:
        original = getattr(owner, name)

        def measured(*args, **kwargs):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            result = original(*args, **kwargs)
            end.record()
            self.events[phase].append((start, end))
            return result

        setattr(owner, name, measured)

    def install(self) -> None:
        self._wrap(self.policy, "prepare_images", "prepare_images")
        self._wrap(self.policy, "prepare_state", "prepare_state")
        self._wrap(self.policy.model, "embed_prefix", "embed_prefix")
        self._wrap(self.policy.model, "denoise_step", "denoise_step")
        vlm = self.policy.model.vlm_with_expert
        original = vlm.forward

        def measured_forward(*args, **kwargs):
            inputs_embeds = kwargs.get("inputs_embeds")
            has_prefix = (
                isinstance(inputs_embeds, (list, tuple))
                and bool(inputs_embeds)
                and inputs_embeds[0] is not None
            )
            phase = "prefix_kv_forward" if has_prefix else "suffix_forward"
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            result = original(*args, **kwargs)
            end.record()
            self.events[phase].append((start, end))
            return result

        vlm.forward = measured_forward

    def reset(self) -> None:
        self.events.clear()

    def summary(self) -> dict[str, dict[str, float | int]]:
        torch.cuda.synchronize()
        result = {}
        for phase, pairs in self.events.items():
            values = [start.elapsed_time(end) for start, end in pairs]
            result[phase] = {
                "calls": len(values),
                "total_ms": round(sum(values), 4),
                "mean_ms": round(statistics.fmean(values), 4),
            }
        return result


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    torch.cuda.set_device(device)

    config = SmolVLAConfig.from_pretrained(args.model, local_files_only=True)
    config.device = str(device)
    config.vlm_model_name = str(args.vlm)
    # The policy checkpoint already contains the complete VLM.  The persistent
    # dependency directory intentionally only carries config/tokenizer assets.
    config.load_vlm_weights = False
    config.num_steps = args.steps
    config.compile_model = args.compile
    config.compile_mode = args.compile_mode

    load_started = time.perf_counter()
    # The processor is retained by LeRobot but is not used by the tensor-level
    # policy API benchmarked here.  Avoid requiring unrelated Hub metadata.
    processor_stub = SimpleNamespace(
        tokenizer=SimpleNamespace(
            fake_image_token_id=49189,
            global_image_token_id=49152,
        )
    )
    smolvlm_with_expert.AutoProcessor = SimpleNamespace(
        from_pretrained=lambda *_args, **_kwargs: processor_stub
    )
    policy = SmolVLAPolicy.from_pretrained(
        args.model,
        config=config,
        local_files_only=True,
    )
    tokenizer = GPT2BPETokenizer(args.vlm, pad_token_id=2)
    image = load_image(args.image, device)
    batch = make_batch(config, tokenizer, image, args.task, device)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    noise = torch.randn(
        (1, config.chunk_size, config.max_action_dim),
        generator=generator,
        device=device,
        dtype=torch.float32,
    )
    torch.cuda.synchronize()
    print(json.dumps({
        "event": "loaded",
        "seconds": round(time.perf_counter() - load_started, 4),
        "parameter_dtype": str(next(policy.parameters()).dtype),
        "device": str(device),
        "compile": args.compile,
    }))

    profiler = CudaPhaseProfiler(policy) if args.profile else None
    if profiler is not None:
        profiler.install()

    timings = []
    output = None
    total = args.warmup + args.runs
    with torch.inference_mode():
        for index in range(total):
            if profiler is not None:
                profiler.reset()
            torch.cuda.synchronize()
            started = time.perf_counter()
            output = policy.predict_action_chunk(dict(batch), noise=noise.clone())
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            record = {
                "event": "iteration",
                "index": index,
                "warmup": index < args.warmup,
                "seconds": round(elapsed, 6),
            }
            if profiler is not None:
                record["phases"] = profiler.summary()
            print(json.dumps(record, sort_keys=True))
            if index >= args.warmup:
                timings.append(elapsed)

    assert output is not None
    output_bytes = output.detach().float().cpu().numpy().tobytes()
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(
                {
                    "actions": output.detach().float().cpu().tolist()[0],
                    "seed": args.seed,
                    "steps": args.steps,
                    "task": args.task,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
    print(json.dumps({
        "event": "summary",
        "runs": len(timings),
        "median_seconds": round(statistics.median(timings), 6),
        "mean_seconds": round(statistics.fmean(timings), 6),
        "min_seconds": round(min(timings), 6),
        "max_seconds": round(max(timings), 6),
        "actions_sha256": hashlib.sha256(output_bytes).hexdigest(),
        "actions_shape": list(output.shape),
        "actions_finite": bool(torch.isfinite(output).all()),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
