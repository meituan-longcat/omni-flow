"""Decoder-only Qwen3-Omni Code2Wav model and checkpoint callbacks."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

from omni_flow.compute_flow.utils.modeling import (
    ModuleLoadReport,
    load_module_from_safetensors,
)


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


def build_code2wav_model(config, *, device: torch.device, dtype: torch.dtype) -> nn.Module:
    from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
        Qwen3OmniMoeCode2Wav,
    )

    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        with torch.device(device):
            return Qwen3OmniMoeCode2Wav(config)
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


def prepare_code2wav_model(model: nn.Module) -> None:
    model.requires_grad_(False).eval()


__all__ = [
    "build_code2wav_model",
    "load_code2wav_config",
    "load_code2wav_weights",
    "prepare_code2wav_model",
]
