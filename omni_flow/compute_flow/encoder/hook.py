"""Common model-hook lifecycle and accelerator extension points."""

from __future__ import annotations

from collections.abc import Hashable
from typing import Any, Mapping

import torch

from omni_flow.compute_flow.utils.device import DeviceBoundMixin
from omni_flow.compute_flow.utils.modeling import ModelLoadMixin


class EncoderHookBase(DeviceBoundMixin, ModelLoadMixin):
    """Base state shared by audio, vision, text and VAE hooks."""

    model_family = "unknown"

    def __init__(
        self,
        model_path: str,
        *,
        device: torch.device,
        dtype: torch.dtype,
        config: Mapping[str, Any] | None = None,
        weight_manager=None,
    ) -> None:
        self.model_path = model_path
        self.initialize_device(device)
        self.dtype = dtype
        self.config = dict(config or {})
        self.initialize_model_loader(weight_manager)

    def close(self) -> None:
        """Optional model-specific teardown hook."""

        return None

    def batch_key(self, prepared: Any) -> Hashable | None:
        """Return an optional compatibility key for one prepared request.

        Stateless encoders use the default key and retain one full device
        batch. Stateful hooks can separate requests whose private runtime
        cursors cannot safely share one model forward.
        """

        del prepared
        return None


__all__ = ["EncoderHookBase"]
