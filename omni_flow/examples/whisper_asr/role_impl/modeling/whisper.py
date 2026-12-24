"""Decoder-only Whisper model that consumes precomputed encoder states."""

from __future__ import annotations

from array import array
from typing import Any

import torch
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.models.whisper import (
    WhisperForConditionalGeneration as NativeWhisperForConditionalGeneration,
    WhisperDecoder,
)


class WhisperForConditionalGeneration(NativeWhisperForConditionalGeneration):
    """SGLang Whisper decoder with the audio tower owned by another role.

    The inherited decoder keeps SGLang's causal self-attention and
    cross-attention cache implementation. During prefill we pass the external
    encoder states to every decoder layer, which materializes cross K/V in the
    native KV pool. During decode ``encoder_hidden_states`` stays ``None`` and
    cross-attention reads those cached K/V tensors.
    """

    def __init__(self, config, quant_config=None):
        # Construct only the TP-aware native decoder. The inherited
        # ``load_weights`` method naturally ignores checkpoint names absent from
        # ``named_parameters()``, so encoder weights are never materialized in
        # this actor (and there is no transient encoder allocation either).
        torch.nn.Module.__init__(self)
        self.decoder = WhisperDecoder(config, quant_config)
        self.proj_out = ParallelLMHead(
            config.vocab_size, config.d_model, quant_config=quant_config
        )
        self.logits_processor = LogitsProcessor(config)
        self.config = config

    def pad_input_ids(self, input_ids, mm_inputs):
        if not mm_inputs or not mm_inputs.mm_items:
            raise ValueError("split Whisper requires precomputed encoder states")
        item = mm_inputs.mm_items[0]
        states = item.feature
        if states is None:
            states = item.precomputed_embeddings
        if states is None or getattr(states, "ndim", 0) not in (2, 3):
            raise ValueError("Whisper encoder states must have shape [T,D] or [1,T,D]")
        encoder_len = int(states.shape[-2])
        if encoder_len != int(self.config.max_source_positions):
            raise ValueError(
                "Whisper encoder output length must equal max_source_positions: "
                f"got {encoder_len}, expected {self.config.max_source_positions}"
            )
        # SGLang's encoder-decoder scheduler uses this field for encoder_lens
        # and cross-attention cache locations (the historical name is shared
        # with vision encoder-decoder models).
        mm_inputs.num_image_tokens = encoder_len
        # SGLang computes this value from the precomputed encoder feature. It
        # gives native RadixCache a content-aware identity without replacing
        # the real decoder token IDs or requiring OmniFlow global KV slots for
        # the separately sized encoder sequence.
        item.set_pad_value()
        if bool(getattr(item, "kv_layout_expanded", False)):
            if len(input_ids) < encoder_len:
                raise ValueError(
                    "expanded Whisper KV layout is shorter than its encoder range"
                )
            return array("q", input_ids)
        return array("q", [int(item.pad_value)]) * encoder_len + array("q", input_ids)

    @staticmethod
    def _item_encoder_states(item: Any) -> torch.Tensor:
        states = item.feature
        if states is None:
            states = item.precomputed_embeddings
        if states is None:
            raise ValueError("Whisper multimodal item contains no encoder states")
        if not isinstance(states, torch.Tensor):
            states = torch.as_tensor(states)
        if states.ndim == 3:
            if states.shape[0] != 1:
                raise ValueError(
                    "one Whisper request must contain exactly one encoder sequence"
                )
            states = states.squeeze(0)
        if states.ndim != 2:
            raise ValueError(
                f"Whisper encoder states must be rank 2, got {states.ndim}"
            )
        return states

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        **kwargs: Any,
    ):
        del kwargs
        encoder_hidden_states = None
        if not forward_batch.forward_mode.is_decode():
            mm_inputs = forward_batch.mm_inputs or []
            cached = forward_batch.encoder_cached or [False] * len(mm_inputs)
            pending = []
            for mm_input, is_cached in zip(mm_inputs, cached):
                if is_cached or mm_input is None or not mm_input.mm_items:
                    continue
                states = self._item_encoder_states(mm_input.mm_items[0])
                if states.shape[0] != int(self.config.max_source_positions):
                    raise ValueError(
                        "invalid Whisper encoder sequence length in model forward: "
                        f"{states.shape[0]}"
                    )
                pending.append(
                    states.to(
                        device=input_ids.device,
                        dtype=self.decoder.embed_tokens.weight.dtype,
                        non_blocking=True,
                    )
                )
            if pending:
                encoder_hidden_states = torch.cat(pending, dim=0)

        decoder_outputs = self.decoder(
            input_ids, encoder_hidden_states, forward_batch, positions
        )
        return self.logits_processor(
            input_ids=input_ids,
            lm_head=self.proj_out,
            hidden_states=decoder_outputs,
            logits_metadata=forward_batch,
        )


EntryClass = [WhisperForConditionalGeneration]
