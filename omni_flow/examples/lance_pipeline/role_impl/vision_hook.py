"""Lance Qwen2.5-VL encoder specialization for Compute Flow."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch

from omni_flow.compute_flow.encoder.vision_encoder.base import (
    VisionEncoderBatch,
    VisionEncoderHook,
    VisionEncoderResult,
    split_by_lengths,
)
from omni_flow.compute_flow.encoder.vision_encoder.registry import register_vision_encoder_hook
from omni_flow.compute_flow.encoder.output import declare_output

from .source import build_request_batch, load_tokenizer, load_vit, request_payload


@dataclass(frozen=True)
class _PreparedVision:
    patches: torch.Tensor
    grid: torch.Tensor


@register_vision_encoder_hook("lance")
class LanceVisionEncoderHook(VisionEncoderHook):
    model_family = "lance"
    media_payload_type = "bytes"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.tokenizer, self.new_token_ids, _ = load_tokenizer(self.model_path, self.config)
        self.model = load_vit(
            self.model_path,
            device=self.device,
            dtype=self.dtype,
            config=self.config,
            model_loader=self.load_managed_model,
        )

    def prepare(self, payload: Any, options: Mapping[str, Any]) -> _PreparedVision:
        count = options.get("vision_count", 1)
        if isinstance(count, list):
            count = count[-1] if count else 0
        if int(count or 0) == 0:
            return _PreparedVision(torch.empty((0, 1176)), torch.empty((0, 3), dtype=torch.long))
        batch, _model_args, _inference_args = build_request_batch(
            self.model_path,
            request_payload(options, payload),
            self.tokenizer,
            self.new_token_ids,
            self.config,
        )
        patches = torch.cat(batch["packed_vit_tokens"], dim=0)
        return _PreparedVision(patches, batch["vit_video_grid_thw"])

    def collate(self, prepared: Sequence[_PreparedVision]) -> VisionEncoderBatch:
        active = [item for item in prepared if item.patches.numel()]
        raw_lengths = [int(item.patches.shape[0]) for item in prepared]
        merged_lengths = [
            int(item.grid.prod(dim=-1).sum().item() // 4) if item.grid.numel() else 0
            for item in prepared
        ]
        patches = (
            torch.cat([item.patches for item in active], dim=0).to(self.device, self.dtype)
            if active
            else torch.empty((0, 1176), device=self.device, dtype=self.dtype)
        )
        grid = (
            torch.cat([item.grid for item in active], dim=0).to(self.device)
            if active
            else torch.empty((0, 3), device=self.device, dtype=torch.long)
        )
        return VisionEncoderBatch(
            tensors={"patches": patches, "grid": grid},
            token_lengths=torch.tensor(merged_lengths, device=self.device, dtype=torch.int32),
            metadata={"raw_lengths": raw_lengths, "grids": [item.grid for item in prepared]},
        )

    def forward(self, batch: VisionEncoderBatch):
        if batch.tensors["patches"].numel() == 0:
            return torch.empty((0, 2048), device=self.device, dtype=self.dtype)
        return self.model(
            hidden_states=batch.tensors["patches"], grid_thw=batch.tensors["grid"]
        )

    def split(self, output: Any, batch: VisionEncoderBatch):
        lengths = batch.token_lengths.cpu().tolist()
        embeddings = split_by_lengths(output, lengths)
        results = []
        for embedding, length, grid in zip(embeddings, lengths, batch.metadata["grids"]):
            # Lance's vision role is on GPU 0 while the consuming LLM is on
            # GPU 1.  The resource profile intentionally exposes only the
            # shared CPU tmp pool, so both parts of this request-local bundle
            # must be materialized there before publication.  Leaving the
            # embedding on CUDA and the grid on CPU creates an invalid mixed-
            # device bundle and cannot be consumed cross-role.
            results.append(
                VisionEncoderResult(
                    embedding=declare_output(embedding.cpu(), device="cpu"),
                    token_count=int(length),
                    auxiliary={
                        "vit_grid_thw": declare_output(
                            grid.to(device="cpu", dtype=torch.int32),
                            device="cpu",
                        )
                    },
                )
            )
        return results


__all__ = ["LanceVisionEncoderHook"]
