"""SGLang-native Qwen3-Omni Talker with Omni Flow RequestCache."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, Callable

import torch
from torch import nn
from transformers.activations import ACT2FN
from transformers.models.auto.configuration_auto import AutoConfig

from omni_flow.compute_flow.decoder import (
    DepthTransformerBucket,
    DepthTransformerGraphRunner,
)
from omni_flow.compute_flow.llm.tts.modeling import (
    combine_decode_feedback_embeddings,
    hash_audio_code_rows,
    resolve_decode_feedback_embeddings,
)
from omni_flow.data_flow.client.sequence.identity import (
    SEQUENCE_INPUT_EMBS_KEY,
    SEQUENCE_INPUT_HASH_IDS_KEY,
)
from omni_flow.examples.qwen3_omni.role_impl.layout import (
    TALKER_CODEC_TOKEN_IDS_KEY,
    TALKER_INPUT_FEEDBACK,
    TALKER_INPUT_HIDDEN,
    TALKER_INPUT_MODE_KEY,
    TALKER_INPUT_TEXT,
    TALKER_INPUT_TEXT_CODEC,
    TALKER_MROPE_DECODE_BASE_KEY,
    TALKER_MROPE_POSITIONS_KEY,
    TALKER_THINKER_HIDDEN_KEY,
    TALKER_THINKER_TOKEN_IDS_KEY,
)
from omni_flow.examples.qwen3_omni.role_impl.talker_inputs import (
    TalkerRequestInputs, _LiveTextFeedbackState, _ResizeMLP, _ThinkerEmbeddingRows,
)
from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode
from sglang.srt.models.qwen3_moe import (
    Qwen3MoeAttention,
    Qwen3MoeDecoderLayer,
    Qwen3MoeModel,
    Qwen3MoeForCausalLM,
    Qwen3MoeMLP,
    Qwen3MoeSparseMoeBlock,
)
from sglang.srt.runtime_context import get_model, get_exec, get_schedule, get_parallel
from sglang.srt.layers.utils.common import add_prefix








class _ContiguousMropeAttention(Qwen3MoeAttention):
    """Keep mRoPE Q/K/V compatible with OmniFlow's paged KV writer.

    CUDA-graph capture selects SGLang's in-place QK norm.  With mRoPE that
    leaves Q/K (and the sibling V split) as strided views of the packed QKV
    projection.  OmniFlow's external KV writer stores flattened rows, so make
    the three views explicit contiguous tensors before attention.
    """

    def apply_qk_norm_rope(self, qkv, positions, forward_batch):
        q, k, v = super().apply_qk_norm_rope(qkv, positions, forward_batch)
        return q.contiguous(), k.contiguous(), v.contiguous()


class _TalkerSparseMoeBlock(Qwen3MoeSparseMoeBlock):
    """Qwen3 routed experts plus the Talker's checkpointed shared expert.

    The generic Qwen3-MoE SGLang block intentionally has no shared expert,
    while every Qwen3-Omni Talker layer adds a gated 768-wide shared MLP.  We
    retain the optimized routed-expert implementation and restore only this
    missing branch, using the same parameter names understood by the existing
    Qwen3 weight loader.
    """

    def __init__(self, layer_id: int, config: Any, prefix: str, quant_config=None) -> None:
        super().__init__(
            layer_id=layer_id, config=config, quant_config=quant_config, prefix=prefix
        )
        shared_size = int(getattr(config, "shared_expert_intermediate_size", 0))
        if shared_size <= 0:
            raise ValueError("Qwen3-Omni Talker requires a shared expert")
        self.shared_expert = Qwen3MoeMLP(
            hidden_size=int(config.hidden_size),
            intermediate_size=shared_size,
            hidden_act=str(config.hidden_act),
            # SGLang's FFN boundary completes the routed and shared TP sums
            # together. Return the shared shard here to avoid reducing twice.
            reduce_results=False,
            quant_config=quant_config,
            prefix=add_prefix("shared_expert", prefix),
        )
        self.shared_expert_gate = nn.Linear(
            int(config.hidden_size), 1, bias=False
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: Any = None,
    ) -> torch.Tensor:
        # Compute the shared branch first from the pristine normalized layer
        # input.  Fused routed-expert kernels are allowed to reuse/mutate their
        # input storage; evaluating the shared MLP afterwards can therefore
        # feed it routed-expert scratch values instead of the common input.
        shared = self.shared_expert(hidden_states)
        shared = torch.sigmoid(self.shared_expert_gate(hidden_states)) * shared
        routed = super().forward(hidden_states, forward_batch)
        return routed + shared


class _TalkerDecoderLayer(Qwen3MoeDecoderLayer):
    """Select the shared-expert block while preserving stage declarations."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, sparse_moe_block_cls=_TalkerSparseMoeBlock, **kwargs)


class OmniQwen3OmniTalkerForCausalLM(TalkerRequestInputs, Qwen3MoeForCausalLM):
    """Pure-text Qwen3-MoE Talker using SGLang's paged main-model KV."""

    def __init__(self, config: Any, *args, **kwargs) -> None:
        # ``config`` is the role-local pure Talker text config used by SGLang
        # for attention/KV geometry.  Load the composite config separately for
        # fixed bridge token IDs and the auxiliary projection/predictor shapes.
        root_config = AutoConfig.from_pretrained(
            get_model().model_path, trust_remote_code=True
        )
        talker = root_config.talker_config
        text_config = talker.text_config
        # Transformers calls this Qwen3-Omni layout ``interleaved`` while
        # SGLang's MRotaryEmbedding factory consumes ``mrope_interleaved``.
        # This model constructs itself from the composite checkpoint config,
        # so map the spelling on that actual config before attention layers
        # are created.  Otherwise the Talker emits legal but unintelligible
        # RVQ codes which Code2Wav faithfully decodes as noise.
        rope_scaling = dict(getattr(text_config, "rope_scaling", None) or {})
        if "mrope_interleaved" not in rope_scaling:
            rope_scaling["mrope_interleaved"] = bool(
                rope_scaling.get("interleaved", False)
            )
        text_config.rope_scaling = rope_scaling
        expected_geometry = (
            int(config.hidden_size),
            int(config.num_attention_heads),
            int(config.num_key_value_heads),
            int(config.head_dim),
        )
        native_geometry = (
            int(text_config.hidden_size),
            int(text_config.num_attention_heads),
            int(text_config.num_key_value_heads),
            int(text_config.head_dim),
        )
        if expected_geometry != native_geometry:
            raise ValueError(
                "Talker runtime/native attention geometry mismatch: "
                f"{expected_geometry} != {native_geometry}"
            )
        super().__init__(
            text_config, *args,
            language_model_cls=partial(
                Qwen3MoeModel,
                decoder_layer_type=_TalkerDecoderLayer,
            ),
            **kwargs,
        )
        for layer in self.model.layers:
            layer.self_attn.__class__ = _ContiguousMropeAttention
        self.root_config = root_config
        self.talker_config = talker
        self.config = text_config
        self.text_projection = _ResizeMLP(talker)
        self.hidden_projection = _ResizeMLP(talker)

        # The 15 residual codebooks form a short, request-local micro-decoder.
        # Only the main semantic Talker owns cross-turn paged KV.
        from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
            Qwen3OmniMoeTalkerCodePredictorModelForConditionalGeneration,
        )

        self.code_predictor = (
            Qwen3OmniMoeTalkerCodePredictorModelForConditionalGeneration(
                talker.code_predictor_config
            )
        )
        self.num_codebooks = int(talker.num_code_groups)
        self.codec_eos_token_id = int(talker.codec_eos_token_id)
        self._thinker_embeddings = _ThinkerEmbeddingRows(
            get_model().model_path
        )
        self._tts_special_cache: tuple[torch.Tensor, ...] | None = None
        self._depth_graph_runner: DepthTransformerGraphRunner | None = None
        self._predictor_graph_enabled: bool | None = None
        self._projected_thinker_embeddings: torch.Tensor | None = None
        self._fast_code_predictor: Any = None















    def prepare_prefill_graph_body_inputs(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: Any,
    ):
        inputs = getattr(forward_batch, "request_cache_input", {}) or {}
        packed = inputs.get(TALKER_MROPE_POSITIONS_KEY)
        if packed is not None and packed.ndim == 2 and packed.shape[1] == 3:
            positions = packed.transpose(0, 1).contiguous()
        input_embeds = self._history_input_embeddings(input_ids, forward_batch, None)
        return {"positions": positions, "input_embeds": input_embeds}

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: Any,
        input_embeds: torch.Tensor | None = None,
        **_: Any,
    ):
        inputs = getattr(forward_batch, "request_cache_input", {}) or {}
        packed = inputs.get(TALKER_MROPE_POSITIONS_KEY)
        if packed is None or packed.ndim != 2 or packed.shape[1] != 3:
            raise RuntimeError("Qwen3-Omni Talker is missing packed mRoPE")
        positions = packed.transpose(0, 1).contiguous()
        input_embeds = self._history_input_embeddings(
            input_ids, forward_batch, input_embeds
        )
        safe_ids = input_ids.clamp(min=0, max=int(self.config.vocab_size) - 1)
        hidden = self.model(
            safe_ids,
            positions,
            forward_batch,
            input_embeds,
        )
        # The residual-code predictor consumes one state per active request,
        # not every row of an extended prompt. Capture locally for sample();
        # requesting hidden states in the response would also copy and resend
        # an accumulating CPU list that the Talker backend never consumes.
        forward_batch.capture_hidden_mode = CaptureHiddenMode.LAST
        return self.logits_processor(
            safe_ids, hidden, self.lm_head, forward_batch
        )




    def _predictor_graph_batches(self):
        from omni_flow.compute_flow.llm.backends.sglang.initialization import decode_graph_batch_sizes
        return decode_graph_batch_sizes(get_exec().graph) or ()

    def _resolve_predictor_graph_enabled(self) -> bool:
        from sglang.srt.model_executor.cuda_graph_config import Backend, Phase, check_cuda_graph_backend
        return (
            not check_cuda_graph_backend(Phase.DECODE, Backend.DISABLED)
            and int(get_parallel().tp_size) == 1
        )



EntryClass = [OmniQwen3OmniTalkerForCausalLM]

__all__ = ["EntryClass", "OmniQwen3OmniTalkerForCausalLM"]
