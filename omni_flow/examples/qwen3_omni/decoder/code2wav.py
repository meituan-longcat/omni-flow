"""Decoder-only Qwen3-Omni Code2Wav model and checkpoint callbacks."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import torch
from torch import nn

from omni_flow.compute_flow.utils.modeling import (
    ModuleLoadReport,
    load_module_from_safetensors,
)

from .fused_code2wav import Qwen3OmniFusedCode2Wav
from .kernels import run_fused_snake_beta

logger = logging.getLogger(__name__)


def _install_fused_snake_beta(model: nn.Module) -> int:
    if isinstance(model, Qwen3OmniFusedCode2Wav):
        return model.install_fused_snake_beta()
    count = 0
    for module in model.modules():
        if type(module).__name__ not in ("Qwen3OmniMoeSnakeBeta", "SnakeBeta"):
            continue
        alpha_exp = (
            torch.exp(module.alpha.detach().float()).to(module.alpha.dtype).contiguous()
        )
        beta_exp = torch.exp(module.beta.detach().float())
        inv_beta = (
            (1.0 / (beta_exp + float(module.no_div_by_zero)))
            .to(module.beta.dtype)
            .contiguous()
        )
        module.register_buffer("_cached_alpha_exp", alpha_exp, persistent=False)
        module.register_buffer("_cached_inv_beta", inv_beta, persistent=False)

        def _make_forward(mod):
            def _forward(hidden_states: torch.Tensor) -> torch.Tensor:
                return run_fused_snake_beta(
                    hidden_states, mod._cached_alpha_exp, mod._cached_inv_beta
                )

            return _forward

        module.forward = _make_forward(module)
        count += 1
    return count


def load_code2wav_config(model_path: str):
    from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (
        Qwen3OmniMoeCode2WavConfig,
    )

    with (Path(model_path) / "config.json").open(encoding="utf-8") as stream:
        raw = json.load(stream)
    config = raw.get("code2wav_config")
    if not isinstance(config, dict):
        raise ValueError(f"Qwen3-Omni config has no code2wav_config: {model_path}")
    return Qwen3OmniMoeCode2WavConfig(**config)


def load_code2wav_max_positions(model_path: str, default: int = 65536) -> int:
    try:
        with (Path(model_path) / "config.json").open(encoding="utf-8") as stream:
            raw = json.load(stream)
        talker_max = (
            raw.get("talker_config", {})
            .get("text_config", {})
            .get("max_position_embeddings")
        )
        c2w_max = raw.get("code2wav_config", {}).get("max_position_embeddings")
        value = int(talker_max or c2w_max or default)
        return max(value, 8000)
    except Exception:
        return default


def build_code2wav_model(
    config, *, device: torch.device, dtype: torch.dtype
) -> nn.Module:
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        with torch.device(device):
            return Qwen3OmniFusedCode2Wav(config)
    finally:
        torch.set_default_dtype(previous_dtype)


def load_code2wav_weights(model: nn.Module, model_path: str) -> ModuleLoadReport:
    return load_module_from_safetensors(
        model,
        model_path,
        prefix="code2wav.",
        strict=True,
        device="cpu",
    )


def prepare_code2wav_model(
    model: nn.Module,
    *,
    enable_channels_last: bool = True,
    enable_fused_transformer: bool = True,
    max_positions: int = 65536,
) -> None:
    model.requires_grad_(False).eval()
    fused_snake = _install_fused_snake_beta(model)
    if fused_snake:
        logger.info("Installed fused SnakeBeta on %d Code2Wav activations", fused_snake)
    if isinstance(model, Qwen3OmniFusedCode2Wav):
        param = next(model.parameters(), None)
        on_cuda = param is not None and param.device.type == "cuda"
        if enable_channels_last and on_cuda:
            model.use_channels_last()
            logger.info("Enabled channels-last convolutions on Code2Wav")
        if enable_fused_transformer and on_cuda:
            model.use_fused_transformer(max_positions=max_positions)
            logger.info(
                "Enabled FusedCode2WavTransformer (max_positions=%d)", max_positions
            )


__all__ = [
    "build_code2wav_model",
    "load_code2wav_config",
    "load_code2wav_max_positions",
    "load_code2wav_weights",
    "prepare_code2wav_model",
]
