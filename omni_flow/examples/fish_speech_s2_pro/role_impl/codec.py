"""Fish Speech codec model definitions and managed weight-loading callbacks."""

from __future__ import annotations

import math
import os
from typing import Any

import torch
from torch import nn

from omni_flow.compute_flow.utils.modeling import (
    ModuleLoadReport,
    load_module_from_torch_checkpoint,
)


class FishCodecDecoder(nn.Module):
    """Decoder-only view of the Fish DAC checkpoint.

    The original DAC class constructs an audio encoder that is unused by the
    streaming decoder role. This view owns only the residual quantizer and
    waveform decoder required by ``from_indices`` while retaining the public
    attributes consumed by the common audio-decoder hook.
    """

    def __init__(
        self,
        *,
        quantizer: nn.Module,
        decoder: nn.Module,
        sample_rate: int,
        frame_length: int,
    ) -> None:
        super().__init__()
        self.quantizer = quantizer
        self.decoder = decoder
        self.sample_rate = int(sample_rate)
        self.frame_length = int(frame_length)

    def from_indices(self, indices: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.quantizer.decode(indices))


def _codec_config_path() -> str:
    return os.path.join(
        os.path.dirname(__file__),
        "..",
        "runtime",
        "fish_speech",
        "configs",
        "modded_dac_vq.yaml",
    )


def build_fish_codec(*, decoder_only: bool) -> nn.Module:
    """Construct a Fish DAC model without reading checkpoint weights."""

    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    from omni_flow.examples.fish_speech_s2_pro.runtime.fish_speech.models.dac.modded_dac import (
        Decoder,
    )

    OmegaConf.register_new_resolver("eval", eval, replace=True)
    config = OmegaConf.load(os.path.abspath(_codec_config_path()))
    if not decoder_only:
        return instantiate(config)

    encoder_rates = tuple(int(rate) for rate in config.encoder_rates)
    latent_dim = int(config.encoder_dim) * (2 ** len(encoder_rates))
    transformer_config = instantiate(config.transformer_general_config)
    decoder = Decoder(
        latent_dim,
        int(config.decoder_dim),
        tuple(int(rate) for rate in config.decoder_rates),
        causal=True,
        n_transformer_layers=tuple(
            int(layers) for layers in config.decoder_transformer_layers
        ),
        transformer_general_config=transformer_config,
    )
    return FishCodecDecoder(
        quantizer=instantiate(config.quantizer),
        decoder=decoder,
        sample_rate=int(config.sample_rate),
        frame_length=math.prod(encoder_rates) * 4,
    )


def load_fish_codec_weights(
    codec: nn.Module,
    checkpoint_dir: str,
    *,
    decoder_only: bool,
) -> ModuleLoadReport:
    """Populate a full or decoder-only Fish codec from ``codec.pth``."""

    predicate = None
    if decoder_only:
        predicate = lambda name: name.startswith(
            ("quantizer.", "decoder.")
        ) and not name.endswith((".causal_mask", ".freqs_cis"))
    return load_module_from_torch_checkpoint(
        codec,
        os.path.join(checkpoint_dir, "codec.pth"),
        predicate=predicate,
        strict=decoder_only,
        map_location="cpu",
        mmap=True,
        weights_only=True,
    )


def prepare_fish_codec(codec: nn.Module, device: torch.device | str) -> None:
    """Finalize codec placement while preserving checkpoint precision."""

    codec.eval().to(device)


def fish_codec_weight_root(checkpoint_dir: str) -> str:
    return os.path.join(checkpoint_dir, "codec.pth")


__all__ = [
    "FishCodecDecoder",
    "build_fish_codec",
    "fish_codec_weight_root",
    "load_fish_codec_weights",
    "prepare_fish_codec",
]
