"""DeepSeek-V4.1-Flash VisionEncoderHook for EPD E-role serving."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Sequence

import torch

from omni_flow.compute_flow.encoder.output import declare_output
from omni_flow.compute_flow.encoder.vision_encoder.base import (
    VisionEncoderBatch,
    VisionEncoderHook,
    VisionEncoderResult,
    split_by_lengths,
)
from omni_flow.compute_flow.encoder.vision_encoder.image_io import load_image
from omni_flow.compute_flow.encoder.vision_encoder.registry import (
    register_vision_encoder_hook,
)
from omni_flow.examples.deepseek_v41_flash.role_impl.vision_model import (
    DeepseekV41VisionParams,
    DeepseekV41VisionTower,
    load_deepseek_v41_vision_weights,
    patchify_image,
)


@dataclass
class _PreparedImage:
    patches: torch.Tensor
    vit_grid: tuple[int, int]
    llm_grid: tuple[int, int]
    types: torch.Tensor


@register_vision_encoder_hook("deepseek_v41", "deepseek-v4.1-flash")
class DeepseekV41VisionEncoderHook(VisionEncoderHook):
    """Encode images into LLM-aligned embedding spans for SGLang P/D."""

    model_family = "deepseek_v41"
    media_payload_type = "bytes"
    supported_processor_accelerators = ("cuda", "cpu")

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        from transformers import AutoConfig

        model_path = self.model_path
        hf_config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        self.params = DeepseekV41VisionParams.from_hf_config(hf_config)
        self.tower = self.load_managed_model(
            build_model=lambda: DeepseekV41VisionTower(self.params).to(
                device=self.device, dtype=self.dtype
            ),
            load_weights=lambda tower: load_deepseek_v41_vision_weights(tower, model_path),
            postprocess=lambda tower: tower.eval(),
            weight_root=model_path,
            target_device=self.device,
        )

    def prepare(self, payload: Any, options: Mapping[str, Any]) -> _PreparedImage:
        modality = str(options.get("modality", "image"))
        if modality != "image":
            raise ValueError(f"DeepSeek-V4.1-Flash vision encoder only supports image, got {modality}")
        image = load_image(payload)
        patches, vit_grid, llm_grid, types = patchify_image(image, self.params, dtype=self.dtype)
        return _PreparedImage(patches=patches, vit_grid=vit_grid, llm_grid=llm_grid, types=types)

    def prepared_token_count(self, prepared_item: _PreparedImage) -> int:
        return int(prepared_item.types.shape[0])

    def collate(self, prepared: Sequence[_PreparedImage]) -> VisionEncoderBatch:
        if not prepared:
            raise ValueError("DeepSeek-V4.1 vision collate requires at least one item")
        lengths = torch.tensor(
            [int(item.types.shape[0]) for item in prepared],
            dtype=torch.int64,
        )
        return VisionEncoderBatch(
            tensors={},
            token_lengths=lengths,
            metadata={"items": list(prepared)},
        )

    def forward(self, batch: VisionEncoderBatch) -> torch.Tensor:
        items: Sequence[_PreparedImage] = batch.metadata["items"]
        spans: List[torch.Tensor] = []
        non_blocking = self.device.type != "cpu"
        for item in items:
            patches = item.patches.to(
                device=self.device, dtype=self.dtype, non_blocking=non_blocking
            )
            span = self.tower.forward_one(
                patches, item.vit_grid[0], item.vit_grid[1], item.types
            )
            spans.append(span)
        return (
            torch.cat(spans, dim=0)
            if spans
            else torch.empty(
                (0, self.params.llm_hidden_size),
                device=self.device,
                dtype=self.dtype,
            )
        )

    def split(
        self, output: torch.Tensor, batch: VisionEncoderBatch
    ) -> List[VisionEncoderResult]:
        lengths = [int(value) for value in batch.token_lengths.tolist()]
        embeddings = split_by_lengths(output, lengths)
        if len(embeddings) != len(lengths):
            raise RuntimeError("DeepSeek-V4.1 vision split count mismatch")
        return [
            VisionEncoderResult(
                embedding=declare_output(emb.to(self.device), device=self.device),
                token_count=length,
                metadata={"modality": "image"},
            )
            for emb, length in zip(embeddings, lengths)
        ]
