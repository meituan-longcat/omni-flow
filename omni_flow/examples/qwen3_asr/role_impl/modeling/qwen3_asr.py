"""Split-tower Qwen3-ASR model for OmniFlow's SGLang backend."""

from __future__ import annotations

from typing import Callable, Iterable, Tuple

import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardBatch
from sglang.srt.models.qwen3 import Qwen3ForCausalLM

from omni_flow.compute_flow.llm.modeling_base import (
    MULTIMODAL_FILL_MASK_KEY,
    MultimodalEmbeddingOverlayMixin,
)
from omni_flow.compute_flow.utils.gen_page_ids import (
    HISTORY_INPUT_EMBS_KEY,
    HISTORY_INPUT_HASH_IDS_KEY,
)


class Qwen3ASRSplitForConditionalGeneration(
    MultimodalEmbeddingOverlayMixin, Qwen3ForCausalLM
):
    """Qwen3 text decoder with audio embeddings supplied by another role."""

    multimodal_pad_token_ids = (151676,)  # <|audio_pad|>

    def __init__(
        self, config, quant_config: QuantizationConfig | None = None, prefix: str = ""
    ) -> None:
        self.asr_config = config
        thinker = getattr(config, "thinker_config", config)
        text_config = getattr(thinker, "text_config", thinker)
        super().__init__(text_config, quant_config=quant_config, prefix=prefix)
        self._omni_model_config = thinker
        audio_token_id = getattr(thinker, "audio_token_id", None)
        if audio_token_id is not None:
            self.multimodal_pad_token_ids = (int(audio_token_id),)

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        """Load only thinker text weights; the audio tower owns its checkpoint."""

        def mapped():
            for name, weight in weights:
                if "talker" in name or "code2wav" in name or "audio_tower" in name:
                    continue
                if name.startswith("thinker.model."):
                    name = name.replace("thinker.model.", "model.", 1)
                elif name.startswith("thinker.lm_head."):
                    name = name.replace("thinker.lm_head.", "lm_head.", 1)
                elif name.startswith("language_model."):
                    name = name.replace("language_model.", "", 1)
                yield name, weight

        return super().load_weights(mapped())

    @torch.no_grad()
    def forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor,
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
        return self.logits_processor(safe_ids, hidden_states, self.lm_head, forward_batch)

    def embedding_lookup(self, input_ids_list, device, kwargs):
        del kwargs
        ids = [token for row in input_ids_list for token in row]
        return self.model.embed_tokens(torch.tensor(ids, dtype=torch.long, device=device))

    def sample(
        self, forward_batch: ForwardBatch, sample_func: Callable,
        text_logits_output: LogitsProcessorOutput,
    ):
        sampled = sample_func(text_logits_output, forward_batch)
        output_ids = sampled[0] if isinstance(sampled, tuple) else sampled
        return output_ids, {
            HISTORY_INPUT_EMBS_KEY: self.model.embed_tokens(output_ids),
            HISTORY_INPUT_HASH_IDS_KEY: output_ids,
        }


EntryClass = [Qwen3ASRSplitForConditionalGeneration]
