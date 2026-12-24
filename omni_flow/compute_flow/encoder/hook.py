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
    # Reference-aware decoders consume the localized request capability.
    # Bytes-only decoders request native async materialization before their
    # synchronous CPU/GPU prepare function enters the business worker.
    media_payload_type = "reference"

    def __init__(
        self,
        model_path: str,
        *,
        device: torch.device,
        dtype: torch.dtype,
        config: Mapping[str, Any] | None = None,
        weight_manager=None,
        tp_group=None,
        parallel_binding=None,
    ) -> None:
        self.model_path = model_path
        self.initialize_device(device)
        self.dtype = dtype
        self.config = dict(config or {})
        self.initialize_model_loader(weight_manager, tp_group=tp_group,
                                     parallel_binding=parallel_binding)

    def close(self) -> None:
        """Optional synchronous numerical teardown, on the compute worker.

        The native Role close owner first drains accepted async work and the
        original executors, then fences this hook's configured device. This
        method must finish numerical/device cleanup before returning and must
        not return an awaitable or perform synchronous MM IO. Async business
        cleanup uses the Role's explicit async shutdown interface; migrating
        all legacy encoder hooks to that interface remains separate work.
        """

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
