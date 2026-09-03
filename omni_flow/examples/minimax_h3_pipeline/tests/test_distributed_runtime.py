from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from omni_flow.examples.minimax_h3_pipeline.role_impl.minimax_h3.native import (
    H3NativeConfig,
    MiniMaxH3NativeTransformer,
)
from omni_flow.examples.minimax_h3_pipeline.role_impl.minimax_h3.runtime import (
    H3GenerateSpec,
    H3TextCondition,
)
from omni_flow.examples.minimax_h3_pipeline.role_impl.minimax_h3.tp_runtime import (
    H3DistributedRuntime,
    H3DistributedError,
    _request_denoiser,
)


def test_request_denoiser_keeps_singleton_on_exact_path() -> None:
    exact = object()
    batched = object()

    assert _request_denoiser(1, exact=exact, batched=batched) is exact
    assert _request_denoiser(2, exact=exact, batched=batched) is batched


def test_request_denoiser_rejects_empty_request_batch() -> None:
    try:
        _request_denoiser(0, exact=object(), batched=object())
    except H3DistributedError as exc:
        assert "must contain a request" in str(exc)
    else:
        raise AssertionError("expected an empty request batch to be rejected")


def _component(root: Path) -> Path:
    config = H3NativeConfig(
        num_attention_heads=2,
        attention_head_dim=12,
        hidden_size=8,
        num_layers=1,
        num_refiner_layers=1,
        ffn_dim=16,
        in_channels=24,
        audio_in_channels=32,
        text_dim=5120,
        freq_dim=4,
        time_embed_hidden_dim=8,
        time_embed_dim=4,
        rope_freq_dim=2,
    )
    torch.manual_seed(17)
    model = MiniMaxH3NativeTransformer(config).eval()
    component = root / "transformer"
    component.mkdir()
    (component / "config.json").write_text(
        json.dumps(
            {
                "_class_name": "MiniMaxH3Transformer3DModel",
                **{
                    name: list(value) if name == "patch_size" else value
                    for name, value in asdict(config).items()
                },
            }
        ),
        encoding="utf-8",
    )
    save_file(
        {
            name: value.detach().contiguous()
            for name, value in model.state_dict().items()
        },
        component / "diffusion_pytorch_model.safetensors",
    )
    return component


def test_tp2_worker_runtime_fuses_two_variable_layout_requests(tmp_path: Path) -> None:
    runtime = H3DistributedRuntime(
        _component(tmp_path),
        tensor_parallel_size=2,
        shared_weights=False,
        device_kind="cpu",
        startup_timeout_seconds=120,
        request_timeout_seconds=120,
        max_batch_rows=2,
        max_batch_total_tokens=10_000,
        batch_wait_ms=100,
    )
    text = H3TextCondition(
        torch.zeros(1, 5120),
        torch.ones(1, dtype=torch.long),
    )

    def generate(width: int, output_id: str):
        return runtime.generate_latents(
            H3GenerateSpec("t2va", 4.0, 256, width, 2, 9, output_id), text
        )

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(generate, 256, "a")
            second = pool.submit(generate, 288, "b")
            outputs = (first.result(timeout=120), second.result(timeout=120))
    finally:
        runtime.close()
    assert outputs[0].video_latent.shape[-1] == 16
    assert outputs[1].video_latent.shape[-1] == 18
    assert runtime.last_metrics.step_batches_by_rank == (1, 1)
    assert runtime.last_metrics.step_rows_by_rank == (2, 2)
