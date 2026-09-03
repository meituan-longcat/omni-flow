"""Compute Flow vision hook for OpenVLA-OFT's fused DINOv2/SigLIP tower."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch

from omni_flow.compute_flow.encoder.vision_encoder.base import (
    VisionEncoderBatch,
    VisionEncoderHook,
    VisionEncoderResult,
)
from omni_flow.compute_flow.encoder.vision_encoder.image_io import load_image
from omni_flow.compute_flow.encoder.vision_encoder.registry import register_vision_encoder_hook
from omni_flow.compute_flow.encoder.output import declare_output

from .runtime import OpenVLAOFTVisionRuntime, preprocess_image


@dataclass
class _PreparedImage:
    pixels: torch.Tensor


@register_vision_encoder_hook("openvla-oft", "openvla_oft")
class OpenVLAOFTVisionEncoderHook(VisionEncoderHook):
    model_family = "openvla-oft"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.runtime = OpenVLAOFTVisionRuntime(
            self.model_path,
            assets_path=self.config.get("assets_path"),
            device=self.device,
            dtype=self.dtype,
            model_loader=self.load_managed_model,
        )
        self.center_crop = bool(self.config.get("center_crop", True))

    def prepare(self, payload: Any, options: Mapping[str, Any]) -> _PreparedImage:
        del options
        return _PreparedImage(
            preprocess_image(
                load_image(payload),
                center_crop=self.center_crop,
                oft_normalization=True,
            )
        )

    def collate(self, prepared: Sequence[_PreparedImage]) -> VisionEncoderBatch:
        if not prepared:
            raise ValueError("OpenVLA-OFT vision batch cannot be empty")
        pixels = torch.stack([item.pixels for item in prepared]).to(
            device=self.device, dtype=self.dtype, non_blocking=True
        )
        return VisionEncoderBatch(
            tensors={"pixels": pixels},
            token_lengths=torch.full((len(prepared),), 256, dtype=torch.int32),
        )

    def forward(self, batch: VisionEncoderBatch) -> torch.Tensor:
        return self.runtime.encode(batch.tensors["pixels"])

    def split(self, output: torch.Tensor, batch: VisionEncoderBatch):
        if output.ndim != 3 or int(output.shape[0]) != batch.size:
            raise ValueError(
                "OpenVLA-OFT vision output must be [B,T,H], got "
                f"{tuple(output.shape)}"
            )
        return [
            VisionEncoderResult(
                embedding=declare_output(value, device=self.device),
                token_count=int(value.shape[0]),
            )
            for value in output.unbind(0)
        ]


__all__ = ["OpenVLAOFTVisionEncoderHook"]
