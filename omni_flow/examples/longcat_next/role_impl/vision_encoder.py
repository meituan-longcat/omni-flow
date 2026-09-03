"""LongcatNext specialization for the common vision-encoder runtime."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch

from omni_flow.compute_flow.encoder.vision_encoder.base import (
    VisionEncoderBatch,
    VisionEncoderHook,
    VisionEncoderResult,
    split_by_lengths,
)
from omni_flow.compute_flow.encoder.vision_encoder.registry import (
    register_vision_encoder_hook,
)
from omni_flow.compute_flow.encoder.vision_encoder.image_io import load_image
from omni_flow.compute_flow.encoder.output import declare_output
from omni_flow.compute_flow.utils.modeling import (
    TensorParallelContext,
    load_parameter,
    load_safetensor_state_dict,
)
from omni_flow.utils.logging import getLogger

logger = getLogger(__name__)


@dataclass(frozen=True)
class _PreparedImage:
    pixels: torch.Tensor
    patch_count: int
    grid: list


def _load_parallel_module(module, state: Mapping[str, torch.Tensor]) -> None:
    # Shared codebooks intentionally expose the same Parameter under several
    # checkpoint keys, so retain aliases while resolving the state dict.
    parameters = dict(module.named_parameters(remove_duplicate=False))
    buffers = dict(module.named_buffers(remove_duplicate=False))
    loaded: set[str] = set()
    for name, value in state.items():
        target = parameters.get(name)
        if target is not None:
            load_parameter(target, value)
            loaded.add(name)
            continue
        buffer = buffers.get(name)
        if buffer is None:
            raise KeyError(f"unexpected Longcat vision weight {name!r}")
        if tuple(buffer.shape) != tuple(value.shape):
            raise ValueError(
                f"Longcat buffer shape mismatch for {name}: "
                f"{tuple(value.shape)} != {tuple(buffer.shape)}"
            )
        buffer.copy_(value.to(device=buffer.device, dtype=buffer.dtype))
        loaded.add(name)
    expected = set(module.state_dict())
    missing = sorted(expected - loaded)
    if missing:
        raise KeyError(f"Longcat vision checkpoint is missing weights: {missing}")


@register_vision_encoder_hook("longcat_next", "longcat-next")
class LongcatNextVisionEncoderHook(VisionEncoderHook):
    """Longcat visual tokenizer/bridge; actor mechanics stay in compute_flow."""

    model_family = "longcat_next"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        # Keep model-only dependencies inside the actor process. The driver
        # imports this module merely to resolve the hook class.
        from omni_flow.examples.longcat_next.encoder.configuration_omni import (
            OmniConfig,
        )
        from omni_flow.examples.longcat_next.encoder.processor_omni import (
            OmniImageProcessor,
        )
        from omni_flow.examples.longcat_next.encoder.visual_modeling_omni import (
            DiscreteQwenVitEncoder,
            VisualEmbeddingBridge,
        )

        image_model_path = str(self.config.get("image_model_path") or self.model_path)
        config_path = str(
            self.config.get("config_path") or os.path.join(self.model_path, "nmm_infer")
        )
        if not os.path.isfile(os.path.join(config_path, "config.json")):
            config_path = self.model_path
        hf_config = OmniConfig.from_pretrained(config_path)
        tp_context = TensorParallelContext.from_torch_distributed()
        attention_backend = str(self.config.get("attention_backend", "sdpa"))

        def prepare(model):
            model.to(device=self.device, dtype=self.dtype).eval()

        def load_visual_weights(model):
            _load_parallel_module(
                model.visual_model,
                load_safetensor_state_dict(
                    image_model_path,
                    prefix="model.visual_tokenizer.visual_model.",
                ),
            )
            _load_parallel_module(
                model.visual_bridge_model,
                load_safetensor_state_dict(
                    image_model_path,
                    prefix="model.visual_tokenizer.visual_bridge_model.",
                ),
            )

        self.visual_model = self.load_managed_model(
            build_model=lambda: DiscreteQwenVitEncoder(
                hf_config,
                context=tp_context,
                attention_backend=attention_backend,
            ),
            load_weights=load_visual_weights,
            postprocess=prepare,
            weight_root=image_model_path,
            target_device=self.device,
        )

        def load_bridge_weights(model):
            embed_state = load_safetensor_state_dict(
                self.model_path, prefix="model.embed_tokens."
            )
            embed_layers = {}
            offset = hf_config.visual_offset
            for index, code_dim in enumerate(
                hf_config.visual_quantizer_config.codebook_sizes
            ):
                embed_layers[f"{index}.weight"] = embed_state["weight"][
                    offset : offset + code_dim
                ]
                offset += code_dim
            model.embedding_layers.load_state_dict(embed_layers, strict=True)
            _load_parallel_module(
                model.transformer_block,
                load_safetensor_state_dict(
                    self.model_path,
                    prefix=(
                        "model.visual_tokenizer.visual_embedding_layer.pre_buffer."
                    ),
                ),
            )

        self.visual_bridge_model = self.load_managed_model(
            build_model=lambda: VisualEmbeddingBridge(hf_config, context=tp_context),
            load_weights=load_bridge_weights,
            postprocess=prepare,
            weight_root=self.model_path,
            target_device=self.device,
        )
        self.image_processor = OmniImageProcessor(hf_config.visual_config)

        logger.info(
            "[LongcatNextVisionEncoderHook] initialized model=%s image_model=%s "
            "config=%s device=%s dtype=%s",
            self.model_path,
            image_model_path,
            config_path,
            self.device,
            self.dtype,
        )

    def prepare(self, payload: Any, options: Mapping[str, Any]) -> _PreparedImage:
        del options
        from omni_flow.examples.longcat_next.encoder.visual_encoder_helper import (
            preprocess_image,
        )

        pixels, patch_count, grid = preprocess_image(
            load_image(payload), self.image_processor
        )
        return _PreparedImage(pixels.contiguous(), int(patch_count), list(grid))

    def collate(self, prepared: Sequence[_PreparedImage]) -> VisionEncoderBatch:
        if not prepared:
            raise ValueError("LongcatNext vision batch cannot be empty")
        pixels = torch.cat([item.pixels for item in prepared], dim=0)
        lengths = torch.tensor(
            [item.patch_count for item in prepared], dtype=torch.long
        )
        grids = [grid for item in prepared for grid in item.grid]
        return VisionEncoderBatch(
            # The legacy NumPy normalizer may produce float64. Cast at the
            # model boundary so inputs always match the configured encoder
            # precision instead of relying on implicit autocast behavior.
            tensors={
                "image_pixels": pixels.to(
                    device=self.device, dtype=self.dtype, non_blocking=True
                )
            },
            token_lengths=lengths,
            metadata={"image_grid": grids},
        )

    def forward(self, batch: VisionEncoderBatch) -> torch.Tensor:
        from omni_flow.examples.longcat_next.encoder.visual_encoder_helper import (
            compute_image_emb,
        )

        return compute_image_emb(
            batch.tensors["image_pixels"],
            batch.token_lengths,
            batch.metadata["image_grid"],
            self.visual_model,
            self.visual_bridge_model,
            self.device,
        )

    def split(
        self, output: torch.Tensor, batch: VisionEncoderBatch
    ) -> list[VisionEncoderResult]:
        lengths = [int(value) for value in batch.token_lengths.tolist()]
        chunks = split_by_lengths(output, lengths)
        return [
            VisionEncoderResult(
                embedding=declare_output(chunk, device=self.device),
                token_count=length,
            )
            for chunk, length in zip(chunks, lengths)
        ]


__all__ = ["LongcatNextVisionEncoderHook"]
