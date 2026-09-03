"""Vanilla OpenVLA vision runtime."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import torch

from omni_flow.examples.openvla.role_impl.runtime import (
    _load_vision_component,
    preprocess_image,
)


class OpenVLAVisionRuntime:
    def __init__(
        self,
        model_path: str,
        *,
        assets_path: str | None,
        device,
        dtype,
        model_loader: Callable[..., torch.nn.Module] | None = None,
    ) -> None:
        root = Path(model_path).expanduser().resolve()
        del assets_path
        self.model = _load_vision_component(
            root,
            device=torch.device(device),
            dtype=dtype,
            model_loader=model_loader,
        )

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        return self.model(pixels)


__all__ = ["OpenVLAVisionRuntime", "preprocess_image"]
