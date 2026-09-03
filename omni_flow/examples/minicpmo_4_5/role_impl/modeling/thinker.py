"""SGLang text backbone for the split-tower MiniCPM-o 4.5 Thinker."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Tuple

import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardBatch
from sglang.srt.models.qwen2 import Qwen2ForCausalLM
from sglang.srt.models.qwen3 import Qwen3ForCausalLM

from omni_flow.compute_flow.llm.modeling_base import (
    MULTIMODAL_FILL_MASK_KEY,
    MultimodalEmbeddingOverlayMixin,
)
from omni_flow.compute_flow.utils.gen_page_ids import (
    HISTORY_INPUT_EMBS_KEY,
    HISTORY_INPUT_HASH_IDS_KEY,
)


THINKER_HIDDEN_STATES_KEY = "thinker_hidden_states"


class _MiniCPMThinkerMixin(MultimodalEmbeddingOverlayMixin):
    """Add RequestCache embedding overlay and Talker hidden-state export."""

    multimodal_pad_token_ids = (128244,)

    def _initialize_minicpmo(self, config) -> None:
        self.minicpmo_config = config
        self._omni_model_config = config
        self.multimodal_pad_token_ids = (int(getattr(config, "unk_token_id", 128244)),)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
    ):
        inputs = getattr(forward_batch, "request_cache_input", {}) or {}
        cached = inputs.get(HISTORY_INPUT_EMBS_KEY)
        fill_mask = inputs.get(MULTIMODAL_FILL_MASK_KEY)
        forward_batch.capture_hidden_mode = CaptureHiddenMode.LAST
        safe_ids = input_ids.clamp(min=0, max=self.config.vocab_size - 1)
        if cached is None:
            hidden_states = self.model(safe_ids, positions, forward_batch)
        elif fill_mask is None:
            hidden_states = self.model(safe_ids, positions, forward_batch, cached)
        else:
            native = self.model.embed_tokens(safe_ids)
            embeddings = self.merge_request_cache_embeddings(native, forward_batch)
            hidden_states = self.model(safe_ids, positions, forward_batch, embeddings)
        if isinstance(hidden_states, tuple):
            hidden_states = hidden_states[0]
        return self.logits_processor(
            safe_ids, hidden_states, self.lm_head, forward_batch
        )

    def embedding_lookup(self, input_ids_list, device, kwargs):
        del kwargs
        ids = [token for row in input_ids_list for token in row]
        return self.model.embed_tokens(
            torch.tensor(ids, dtype=torch.long, device=device)
        )

    def sample(
        self,
        forward_batch: ForwardBatch,
        sample_func: Callable,
        text_logits_output: LogitsProcessorOutput,
    ):
        sampled = sample_func(text_logits_output, forward_batch)
        output_ids = sampled[0] if isinstance(sampled, tuple) else sampled
        hidden = text_logits_output.hidden_states
        if hidden is None:
            raise RuntimeError(
                "MiniCPM-o Talker handoff requires captured Thinker hidden states"
            )
        hidden = hidden.reshape(output_ids.numel(), -1)
        return output_ids, {
            HISTORY_INPUT_EMBS_KEY: self.model.embed_tokens(output_ids),
            HISTORY_INPUT_HASH_IDS_KEY: output_ids,
            THINKER_HIDDEN_STATES_KEY: hidden,
        }

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        def mapped():
            for name, weight in weights:
                if name.startswith(
                    ("vpm.", "resampler.", "apm.", "audio_projection_layer.", "tts.")
                ):
                    continue
                if name.startswith("llm."):
                    name = name[len("llm.") :]
                yield name, weight

        return super().load_weights(mapped())


class MiniCPMO45SplitQwen3Thinker(_MiniCPMThinkerMixin, Qwen3ForCausalLM):
    """MiniCPM-o 4.5 checkpoints whose text backbone uses Qwen3."""

    def __init__(
        self, config, quant_config: QuantizationConfig | None = None, prefix: str = ""
    ) -> None:
        from transformers import Qwen3Config

        text_config = Qwen3Config.from_dict(config.to_dict())
        super().__init__(text_config, quant_config=quant_config, prefix=prefix)
        self._initialize_minicpmo(config)


class MiniCPMO45SplitQwen2Thinker(_MiniCPMThinkerMixin, Qwen2ForCausalLM):
    """Compatibility class for older MiniCPM-o text checkpoints."""

    def __init__(
        self, config, quant_config: QuantizationConfig | None = None, prefix: str = ""
    ) -> None:
        from transformers import Qwen2Config

        text_config = Qwen2Config.from_dict(config.to_dict())
        super().__init__(text_config, quant_config=quant_config, prefix=prefix)
        self._initialize_minicpmo(config)


EntryClass = [MiniCPMO45SplitQwen3Thinker, MiniCPMO45SplitQwen2Thinker]


__all__ = [
    "MiniCPMO45SplitQwen2Thinker",
    "MiniCPMO45SplitQwen3Thinker",
    "THINKER_HIDDEN_STATES_KEY",
]
