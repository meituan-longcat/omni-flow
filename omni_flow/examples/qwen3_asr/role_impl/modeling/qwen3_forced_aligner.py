"""Qwen3 time-slot classification using the same SGLang backbone as ASR."""

from __future__ import annotations

import torch
from torch import nn
from sglang.srt.runtime_context import get_parallel
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.models.qwen3 import Qwen3ForCausalLM, Qwen3Model


class Qwen3ForcedAlignerForClassification(Qwen3ForCausalLM):
    """A causal Qwen3 forward, followed by the checkpoint's time-class head.

    Reuse SGLang's fused QKV/gate-up weight loader, but deliberately bypass
    its generation logits processor, which selects next-token positions.
    The external-forward runtime transports time IDs via ``hidden_states``.
    """

    def __init__(self, config, quant_config=None, prefix=""):
        nn.Module.__init__(self)
        self.pp_group = get_parallel().pp_group
        if self.pp_group.world_size != 1:
            raise ValueError("Qwen3 forced alignment requires pipeline_parallel_size=1")
        thinker = config.thinker_config
        self.config = thinker.text_config
        if self.config.tie_word_embeddings:
            raise ValueError("ForcedAligner's time head cannot share vocabulary embeddings")
        self.quant_config = quant_config
        self.timestamp_token_id = int(config.timestamp_token_id)
        self.audio_token_id = int(thinker.audio_token_id)
        self.model = Qwen3Model(
            self.config, quant_config=quant_config,
            prefix=f"{prefix}.model" if prefix else "model",
        )
        # Replicated time head: small, and argmax must see all time classes.
        self.lm_head = nn.Linear(self.config.hidden_size, int(thinker.classify_num), bias=False)
        self.capture_aux_hidden_states = False

    def load_weights(self, weights):
        loaded_head = False

        def mapped():
            nonlocal loaded_head
            for name, value in weights:
                if name.startswith("thinker.model."):
                    yield name.removeprefix("thinker."), value
                elif name == "thinker.lm_head.weight":
                    loaded_head = True
                    yield "lm_head.weight", value

        super().load_weights(mapped())
        if not loaded_head:
            raise ValueError("ForcedAligner checkpoint has no thinker.lm_head.weight")

    @torch.no_grad()
    def forward(self, input_ids, positions, forward_batch, input_embeds=None, **kwargs):
        extras = getattr(forward_batch, "extra", {}) or {}
        if "alignment_audio_embeds" not in extras:
            # SRT may run a synthetic startup forward before external requests.
            embeddings = input_embeds
        else:
            embeddings = self.model.embed_tokens(input_ids)
            audio = extras["alignment_audio_embeds"].to(embeddings)
            mask = input_ids == self.audio_token_id
            if int(mask.sum()) != audio.shape[0]:
                raise ValueError("audio placeholder count does not match aligner audio tower")
            embeddings[mask] = audio
        hidden = self.model(input_ids, positions, forward_batch, embeddings)
        if isinstance(hidden, tuple):
            hidden = hidden[0]
        # Same-position classification; no next-token shift and no generation.
        slots = hidden[input_ids == self.timestamp_token_id]
        classes = self.lm_head(slots).argmax(dim=-1).reshape(-1, 1)
        return LogitsProcessorOutput(next_token_logits=None, hidden_states=classes)


EntryClass = [Qwen3ForcedAlignerForClassification]
