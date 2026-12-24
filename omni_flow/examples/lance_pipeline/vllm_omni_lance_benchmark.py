#!/usr/bin/env python3
"""Measured vLLM-Omni Lance generation with one reused engine."""

from __future__ import annotations

import argparse
import hashlib
import io
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", default="A cute cat, studio lighting, 4k")
    parser.add_argument("--modality", choices=("text2img", "text2video"), default="text2img")
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--num-frames", type=int, default=25)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--output-dir", type=Path, default=Path("/tmp/vllm-omni-lance"))
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--tensor-parallel-size", type=int, default=2)
    parser.add_argument("--devices", default="0,1")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.repeat < 1:
        raise ValueError("--repeat must be positive")

    from vllm_omni.diffusion.models.lance.prompts import render_lance_prompt
    from vllm_omni.entrypoints.omni import Omni

    engine = Omni(
        model=args.model,
        pipeline="lance",
        tensor_parallel_size=args.tensor_parallel_size,
        devices=args.devices,
        max_num_batched_tokens=32768,
        max_num_seqs=1,
        enforce_eager=True,
        trust_remote_code=True,
        enable_prefix_caching=False,
        async_chunk=False,
    )
    sampling_params_list = engine.default_sampling_params_list
    sampling = sampling_params_list[0]
    sampling.num_inference_steps = args.steps
    sampling.seed = args.seed
    extra = getattr(sampling, "extra_args", {}) or {}
    extra.update({"cfg_text_scale": 4.0, "timestep_shift": 3.5})
    sampling.extra_args = extra
    if args.modality == "text2video":
        prompts = [{
            "prompt": render_lance_prompt("t2v", args.prompt),
            "modalities": ["video"],
            "extra_args": {
                "num_frames": args.num_frames,
                "video_height": args.height,
                "video_width": args.width,
            },
        }]
    else:
        sampling.height = args.height
        sampling.width = args.width
        prompts = [{
            "prompt": render_lance_prompt("t2i", args.prompt),
            "modalities": ["image"],
        }]

    args.output_dir.mkdir(parents=True, exist_ok=True)

    for repeat_index in range(args.repeat):
        started = time.perf_counter()
        outputs = list(
            engine.generate(
                prompts=prompts,
                sampling_params_list=sampling_params_list,
            )
        )
        elapsed = time.perf_counter() - started
        images = [image for output in outputs for image in (output.images or [])]
        if not images:
            raise RuntimeError(f"vLLM-Omni Lance returned no {args.modality} frames")
        encode_started = time.perf_counter()
        if args.modality == "text2video":
            import imageio.v3 as iio
            import numpy as np

            path = args.output_dir / f"lance-video-{repeat_index}.mp4"
            frames = np.stack([np.asarray(frame) for frame in images], axis=0)
            iio.imwrite(path, frames, fps=args.fps, codec="libx264", quality=8)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            artifact = f"frames={len(images)} mp4_sha256={digest} output={path}"
        else:
            encoded = io.BytesIO()
            images[0].save(encoded, format="PNG", compress_level=1)
            path = args.output_dir / f"lance-image-{repeat_index}.png"
            path.write_bytes(encoded.getvalue())
            artifact = f"png_sha256={hashlib.sha256(encoded.getvalue()).hexdigest()} output={path}"
        encode_elapsed = time.perf_counter() - encode_started
        print(
            f"repeat={repeat_index} generation_s={elapsed:.6f} "
            f"encode_s={encode_elapsed:.6f} e2e_s={elapsed + encode_elapsed:.6f} {artifact}"
        )


if __name__ == "__main__":
    main()
