"""Vision hook for vanilla OpenVLA's fused DINOv2/SigLIP backbone."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TVF

from omni_flow.compute_flow.encoder.vision_encoder.base import (
    VisionEncoderBatch,
    VisionEncoderHook,
    VisionEncoderResult,
)
from omni_flow.compute_flow.encoder.vision_encoder.image_io import (
    load_image_rgb_array,
)
from omni_flow.compute_flow.encoder.vision_encoder.registry import register_vision_encoder_hook
from omni_flow.compute_flow.encoder.output import declare_output

from .vanilla_runtime import OpenVLAVisionRuntime

_VANILLA_MEAN1 = (0.484375, 0.455078125, 0.40625)
_VANILLA_STD1 = (0.228515625, 0.2236328125, 0.224609375)


@dataclass
class _PreparedImage:
    rgb_u8: torch.Tensor


@register_vision_encoder_hook("openvla")
class OpenVLAVisionEncoderHook(VisionEncoderHook):
    model_family = "openvla"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.runtime = OpenVLAVisionRuntime(
            self.model_path,
            assets_path=self.config.get("assets_path"),
            device=self.device,
            dtype=self.dtype,
            model_loader=self.load_managed_model,
        )
        self._mean1 = torch.tensor(_VANILLA_MEAN1, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self._inv_std1 = torch.tensor([1.0 / s for s in _VANILLA_STD1], dtype=torch.float32, device=self.device).view(1, 3, 1, 1)

    def prepare(self, payload: Any, options: Mapping[str, Any]) -> _PreparedImage:
        del options
        rgb = load_image_rgb_array(payload)
        height, width = int(rgb.shape[0]), int(rgb.shape[1])
        if height == 224 and width == 224:
            chw = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).contiguous()
        else:
            resized = TVF.resize(
                Image.fromarray(rgb, mode="RGB"),
                [224, 224],
                interpolation=InterpolationMode.BICUBIC,
                antialias=True,
            )
            chw = TVF.pil_to_tensor(resized).contiguous()
        return _PreparedImage(chw)

    def collate(self, prepared: Sequence[_PreparedImage]) -> VisionEncoderBatch:
        if not prepared:
            raise ValueError("OpenVLA vision batch cannot be empty")
        stacked_u8 = torch.stack([item.rgb_u8 for item in prepared]).to(device=self.device)
        value = stacked_u8.to(dtype=torch.float32).div_(255.0)
        first = (value - self._mean1).mul_(self._inv_std1)
        second = value.sub(0.5).mul_(2.0)
        pixels = torch.cat((first, second), dim=1).to(dtype=self.dtype).contiguous()
        return VisionEncoderBatch(
            {"pixels": pixels},
            torch.full((len(prepared),), 256, dtype=torch.int32),
        )

    def forward(self, batch: VisionEncoderBatch) -> torch.Tensor:
        return self.runtime.encode(batch.tensors["pixels"])

    def split(self, output: torch.Tensor, batch: VisionEncoderBatch):
        if output.ndim != 3 or int(output.shape[0]) != batch.size:
            raise ValueError(f"OpenVLA vision output must be [B,T,H], got {tuple(output.shape)}")
        return [
            VisionEncoderResult(
                embedding=declare_output(value, device=self.device),
                token_count=int(value.shape[0]),
            )
            for value in output.unbind(0)
        ]


__all__ = ["OpenVLAVisionEncoderHook"]
