"""DeepSeek-V4.1-Flash language-only wrapper consuming external E-role image embeddings.

Inherits `MultimodalEmbeddingOverlayMixin` so RequestCache replaces `<｜deepseek_image｜>`
positions with `input_embs` produced by `vision_encoder` without loading
the ViT/aligner weights inside the P/D LLM roles.
"""
from __future__ import annotations

from typing import Any, Iterable, Tuple

import torch

from omni_flow.compute_flow.llm.modeling_base import MultimodalEmbeddingOverlayMixin

try:
    from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM as _SglangDeepseekV4Base
except Exception:
    _SglangDeepseekV4Base = object  # type: ignore[assignment,misc]


class OmniDeepseekV41SplitForCausalLM(
    MultimodalEmbeddingOverlayMixin, _SglangDeepseekV4Base
):
    """SGLang DeepSeek-V4.1-Flash P/D decoder consuming external `image_emb`."""

    multimodal_pad_token_config_names = ("image_token_id",)

    def __init__(self, config: Any, quant_config: Any = None, prefix: str = "") -> None:
        if _SglangDeepseekV4Base is object:
            raise RuntimeError("SGLang DeepseekV4ForCausalLM is unavailable in this environment")
        self._omni_model_config = config
        super().__init__(config=config, quant_config=quant_config, prefix=prefix)
        # Vision weights live exclusively in the E (`vision_encoder`) role.
        for attr in ("vision", "aligner", "image_start", "image_end", "image_newline"):
            if hasattr(self, attr):
                delattr(self, attr)

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> Any:
        filtered = (
            (name, tensor)
            for name, tensor in weights
            if not name.startswith(
                (
                    "vision.",
                    "model.vision.",
                    "aligner.",
                    "model.aligner.",
                    "image_start",
                    "image_end",
                    "image_newline",
                    "model.image_start",
                    "model.image_end",
                    "model.image_newline",
                )
            )
        )
        return super().load_weights(filtered)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: Any,
        input_embeds: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> Any:
        if input_embeds is None and hasattr(self, "model") and hasattr(self.model, "embed_tokens"):
            native_embeds = self.model.embed_tokens(input_ids)
            merged = self.merge_request_cache_embeddings(native_embeds, forward_batch)
            if merged is not native_embeds:
                input_embeds = merged
        return super().forward(
            input_ids=input_ids,
            positions=positions,
            forward_batch=forward_batch,
            input_embeds=input_embeds,
            **kwargs,
        )


EntryClass = [OmniDeepseekV41SplitForCausalLM]
