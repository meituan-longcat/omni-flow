# SPDX-License-Identifier: Apache-2.0
"""H3 adapters for diffusion-v2 common execution optimizations."""

from __future__ import annotations

from typing import Any, Mapping

import torch

from omni_flow.compute_flow.diffusion.config import (
    CompileConfig,
    OffloadConfig,
    OffloadMode,
    QuantizationConfig,
)
from omni_flow.compute_flow.utils.compile import CUDAGraphBucketRunner
from omni_flow.compute_flow.diffusion.runtime.offload import (
    LayerOffloadController,
    ModuleOffloadController,
    OffloadReport,
)
from omni_flow.compute_flow.diffusion.runtime.quantization import (
    QuantizationReport,
    quantize_linear_modules,
)

from .native import (
    H3NativeOutput,
    H3PackedForwardInput,
    MiniMaxH3NativeTransformer,
)


class H3CUDAGraphDenoiser:
    """Map H3's typed payload to the common tensor-only graph ABI."""

    def __init__(self, denoiser: Any, config: CompileConfig) -> None:
        if not callable(denoiser):
            raise TypeError("H3 CUDA Graph denoiser must be callable")
        from omni_flow.compute_flow.utils.modeling.storage_policy import require_static_storage
        require_static_storage(denoiser)
        self.denoiser = denoiser
        self.runner = CUDAGraphBucketRunner(config)
        self._storage_signature = None

    @property
    def num_layers(self) -> int:
        return int(getattr(self.denoiser, "num_layers", 0))

    def prepare_text(self, value: torch.Tensor) -> torch.Tensor:
        return self.denoiser.prepare_text(value)

    def prepare_rotary(self, value: torch.Tensor):
        return self.denoiser.prepare_rotary(value)

    def prepare_media_conditions(self, video: torch.Tensor, audio: torch.Tensor):
        return self.denoiser.prepare_media_conditions(video, audio)

    def begin_request(self) -> None:
        method = getattr(self.denoiser, "begin_request", None)
        if callable(method):
            method()

    def end_request(self) -> None:
        method = getattr(self.denoiser, "end_request", None)
        if callable(method):
            method()

    def __call__(self, packed: H3PackedForwardInput) -> H3NativeOutput:
        # Cache-DiT mutates request-local Python state and therefore remains an
        # eager region. It can still be combined with regional compilation.
        if packed.cache_state is not None:
            return self.denoiser(packed)
        tensors = {
            name: value
            for name in (
                "video",
                "audio",
                "text",
                "timestep",
                "timestep_indices",
                "token_tags",
                "position_ids",
                "video_indices",
                "audio_indices",
                "text_indices",
                "attention_mask",
                "encoded_text",
                "encoded_video_condition",
                "encoded_audio_condition",
            )
            if (value := getattr(packed, name)) is not None
        }
        if packed.rotary is not None:
            tensors["rotary_cos"], tensors["rotary_sin"] = packed.rotary
        optional = tuple(
            name
            for name in (
                "attention_mask",
                "encoded_text",
                "encoded_video_condition",
                "encoded_audio_condition",
                "rotary_cos",
                "rotary_sin",
            )
            if name in tensors
        )
        metadata = tuple(
            (name, tuple(value.shape), tuple(value.stride()), str(value.dtype))
            for name, value in sorted(tensors.items())
        )
        key = (
            "h3-denoise-v1",
            packed.sequence_lengths,
            optional,
            metadata,
            packed.metadata_prevalidated,
        )

        def forward(values: Mapping[str, torch.Tensor]):
            rotary = (
                (values["rotary_cos"], values["rotary_sin"])
                if "rotary_cos" in values
                else None
            )
            output = self.denoiser(
                H3PackedForwardInput(
                    video=values["video"],
                    audio=values["audio"],
                    text=values["text"],
                    timestep=values["timestep"],
                    timestep_indices=values["timestep_indices"],
                    token_tags=values["token_tags"],
                    position_ids=values["position_ids"],
                    video_indices=values["video_indices"],
                    audio_indices=values["audio_indices"],
                    text_indices=values["text_indices"],
                    attention_mask=values.get("attention_mask"),
                    encoded_text=values.get("encoded_text"),
                    rotary=rotary,
                    encoded_video_condition=values.get("encoded_video_condition"),
                    encoded_audio_condition=values.get("encoded_audio_condition"),
                    step_index=packed.step_index,
                    force_cache_refresh=packed.force_cache_refresh,
                    metadata_prevalidated=packed.metadata_prevalidated,
                    sequence_lengths=packed.sequence_lengths,
                )
            )
            return output.video, output.audio

        from omni_flow.compute_flow.utils.modeling.regions import _storage_signature
        from omni_flow.compute_flow.utils.modeling.storage_policy import require_static_storage
        require_static_storage(self.denoiser)
        signature = _storage_signature(self.denoiser)
        if self._storage_signature is not None and signature != self._storage_signature:
            self.runner.clear()
        self._storage_signature = signature
        video, audio = self.runner.run(key, tensors, forward)
        return H3NativeOutput(video, audio)


def configure_h3_quantization(
    model: MiniMaxH3NativeTransformer,
    config: QuantizationConfig,
) -> QuantizationReport:
    """Quantize model and TP linear shards through the common executor."""

    return quantize_linear_modules(
        model,
        config,
        # Output projections are small and numerically sensitive; keeping them
        # in checkpoint dtype also avoids quantized non-multiple tail shapes.
        exclude=("proj_out", "audio_proj_out"),
    )


def configure_h3_offload(
    model: MiniMaxH3NativeTransformer,
    config: OffloadConfig,
    *,
    device: torch.device | str,
) -> OffloadReport:
    if config.mode is OffloadMode.NONE:
        return OffloadReport(config.mode, 0, 0, 0)
    if config.mode is OffloadMode.MODULE:
        controller = ModuleOffloadController(model, device, config)
        model.module_offload_controller = controller
        return controller.report
    names = tuple(
        f"transformer_blocks.{index}" for index in range(len(model.transformer_blocks))
    )
    controller = LayerOffloadController(
        model.transformer_blocks,
        names,
        device,
        config,
    )
    model.layer_offload_controller = controller
    return controller.report


__all__ = (
    "H3CUDAGraphDenoiser",
    "configure_h3_offload",
    "configure_h3_quantization",
)
