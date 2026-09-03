"""Compact BAGEL model configuration and VAE loaders."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch


_VAE_CONFIG = {
    "resolution": 256,
    "in_channels": 3,
    "downsample": 8,
    "ch": 128,
    "out_ch": 3,
    "ch_mult": [1, 2, 4, 4],
    "num_res_blocks": 2,
    "z_channels": 16,
    "scale_factor": 0.3611,
    "shift_factor": 0.1159,
}


def bagel_configs(model_path: str, config: dict[str, Any] | None = None):
    del config
    from transformers.models.qwen2.configuration_qwen2 import Qwen2Config

    from .bagel_vae import AutoEncoderParams
    from .bagel_vision import SiglipVisionConfig

    llm_config = Qwen2Config.from_json_file(str(Path(model_path, "llm_config.json")))
    llm_config.qk_norm = True
    llm_config.tie_word_embeddings = False
    llm_config.layer_module = "Qwen2MoTDecoderLayer"
    # BAGEL was authored against Transformers 4.x where absent common config
    # fields remained readable as ``None``.  Transformers 5 removes that
    # fallback, so make the two fields consumed by the native model explicit.
    if not hasattr(llm_config, "pad_token_id"):
        llm_config.pad_token_id = None
    if not hasattr(llm_config, "attention_bias"):
        llm_config.attention_bias = True
    vit_config = SiglipVisionConfig.from_json_file(
        str(Path(model_path, "vit_config.json"))
    )
    vit_config.rope = False
    vit_config.num_hidden_layers -= 1
    # Encoder actors only need the shape/scaling contract here. Constructing
    # an empty convolutional autoencoder just to retrieve this dataclass costs
    # hundreds of MB and was repeated by every vision actor.
    vae_config = AutoEncoderParams(**_VAE_CONFIG)
    bagel_config = SimpleNamespace(
        visual_gen=True,
        visual_und=True,
        llm_config=llm_config,
        vit_config=vit_config,
        vae_config=vae_config,
        vit_max_num_patch_per_side=70,
        connector_act="gelu_pytorch_tanh",
        latent_patch_size=2,
        max_latent_size=64,
    )
    return llm_config, vit_config, vae_config, bagel_config


def bagel_vae_config():
    from .bagel_vae import AutoEncoderParams

    return AutoEncoderParams(**_VAE_CONFIG)


def build_bagel_vae(*, dtype: torch.dtype | None = None):
    from .bagel_vae import build_ae

    model = build_ae(bagel_vae_config())
    return model if dtype is None else model.to(dtype=dtype)


def load_bagel_vae_weights(model, model_path: str) -> None:
    from .bagel_vae import load_ae_weights

    load_ae_weights(model, str(Path(model_path, "ae.safetensors")))


def prepare_bagel_vae(model, *, device: torch.device, dtype: torch.dtype) -> None:
    model.to(device=device, dtype=dtype).eval().requires_grad_(False)


__all__ = [
    "bagel_configs",
    "bagel_vae_config",
    "build_bagel_vae",
    "load_bagel_vae_weights",
    "prepare_bagel_vae",
]
