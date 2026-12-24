# SPDX-License-Identifier: Apache-2.0
"""SGLang-native language model adapter for vanilla OpenVLA.

The vision tower runs in the encoder role and ``join_input`` publishes its
projected patch rows through Compute Flow's RequestCache input buffers.  This
adapter keeps the actual decoder, paged KV cache, sampling, and weight loading
inside SGLang; it only overlays those encoder rows at the image placeholders.
"""

from __future__ import annotations

from typing import Any, Iterable, Optional

import torch
from torch import nn

from omni_flow.compute_flow.llm.modeling_base import (
    MultimodalEmbeddingOverlayMixin,
)
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.models.llama import LlamaForCausalLM
from sglang.srt.layers.utils.common import add_prefix


class OpenVLAForCausalLM(MultimodalEmbeddingOverlayMixin, nn.Module):
    """OpenVLA's Llama-2 decoder expressed with SGLang primitives."""

    fall_back_to_pt_during_load = False
    multimodal_pad_token_ids = (32000,)

    def __init__(
        self,
        config: Any,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = getattr(config, "text_config", config)
        self._omni_model_config = self.config
        self.language_model = LlamaForCausalLM(
            self.config,
            quant_config=quant_config,
            prefix=add_prefix("language_model", prefix),
        )

    @property
    def start_layer(self):
        return self.language_model.start_layer

    @property
    def end_layer(self):
        return self.language_model.end_layer

    def get_input_embeddings(self):
        return self.language_model.get_input_embeddings()

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        get_embedding: bool = False,
        **kwargs,
    ):
        if input_embeds is None and not forward_batch.forward_mode.is_decode():
            input_embeds = self.resolve_prefill_embeddings(
                input_ids,
                forward_batch,
                native_embed_fn=self.language_model.model.embed_tokens,
            )
        return self.language_model(
            input_ids,
            positions,
            forward_batch,
            input_embeds=input_embeds,
            get_embedding=get_embedding,
            **kwargs,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        """Load only the checkpoint's ``language_model`` namespace."""

        prefix = "language_model."
        return self.language_model.load_weights(
            (name[len(prefix) :], value)
            for name, value in weights
            if name.startswith(prefix)
        )


EntryClass = [OpenVLAForCausalLM]

__all__ = ["OpenVLAForCausalLM"]
