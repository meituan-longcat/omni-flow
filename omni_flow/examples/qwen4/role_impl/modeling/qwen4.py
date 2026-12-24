"""SGLang text-only Qwen4 model consuming externally encoded vision tokens.

Keeps the Vision Encoder outside the LLM role (``language_model_only=True``)
and stores the PLE/OE n-gram table in pinned host CPU memory when
``ple_offload_embedding=True`` is enabled in backend configuration.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from sglang.srt.layers.logits_processor import LogitsProcessor, LogitsProcessorOutput
from sglang.srt.layers.pooler import Pooler, PoolingType
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.utils import PPMissingLayer
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardBatch
from sglang.srt.models.qwen4_exp import (
    Qwen4ExpForConditionalGeneration,
    Qwen4ExpVLModel,
)
from sglang.srt.runtime_context import get_parallel

from omni_flow.compute_flow.llm.backends.sglang.speculative_feedback import (
    TokenLocalFeedback,
)
from omni_flow.compute_flow.llm.modeling_base import MULTIMODAL_FILL_MASK_KEY
from omni_flow.data_flow.client.sequence.identity import SEQUENCE_INPUT_EMBS_KEY
from omni_flow.examples.qwen3_vl.role_impl.config import promote_text_config_fields
from omni_flow.examples.qwen3_vl.role_impl.request_inputs import (
    MROPE_POSITIONS_KEY,
    Qwen3VLRequestInputs,
)


class OmniQwen4SplitForConditionalGeneration(
    Qwen3VLRequestInputs, Qwen4ExpForConditionalGeneration
):
    """Qwen4 hybrid GDN + QSA + CPU-PLE text decoder for split EPD serving."""

    def __init__(
        self,
        config,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        nn.Module.__init__(self)
        config = promote_text_config_fields(config)
        self.pp_group = get_parallel().pp_group
        self.quant_config = quant_config
        self.config = config
        self.config.language_model_only = True
        self.config.language_only = True
        self.config.encoder_only = False
        self.language_model_only = True
        self.visual = None

        text_config = getattr(config, "text_config", config)
        self.model = Qwen4ExpVLModel(
            config=text_config,
            quant_config=quant_config,
            prefix=add_prefix("model.language_model", prefix),
        )

        if self.pp_group.is_last_rank:
            if self.pp_group.world_size == 1 and config.tie_word_embeddings:
                self.lm_head = self.model.embed_tokens
            else:
                self.lm_head = ParallelLMHead(
                    config.vocab_size,
                    config.hidden_size,
                    quant_config=quant_config,
                    use_attn_tp_group=get_parallel().enable_dp_lm_head,
                    prefix=add_prefix("lm_head", prefix),
                )
        else:
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(config)
        self.pooler = Pooler(pooling_type=PoolingType.LAST, normalize=True)

        vision_cfg = getattr(config, "vision_config", None)
        self.deepstack_visual_indexes = (
            list(getattr(vision_cfg, "deepstack_visual_indexes", None) or [])
            if vision_cfg is not None
            else []
        )
        self.num_deepstack_embeddings = len(self.deepstack_visual_indexes)
        self.multimodal_pad_token_ids = tuple(
            int(value)
            for value in (
                getattr(config, "image_token_id", None),
                getattr(config, "video_token_id", None),
            )
            if value is not None
        )
        rope_cfg = getattr(text_config, "rope_parameters", None) or getattr(
            text_config, "rope_scaling", {}
        )
        self.is_mrope_enabled = "mrope_section" in (rope_cfg or {})
        self._omni_model_config = config
        self.speculative_feedback_contract = TokenLocalFeedback(
            self._candidate_inputs,
            self._accepted_outputs,
        )

    def _candidate_inputs(self, tokens: torch.Tensor, positions: torch.Tensor) -> dict:
        safe_ids = tokens.clamp(min=0, max=self.config.vocab_size - 1)
        return {
            SEQUENCE_INPUT_EMBS_KEY: self.model.embed_tokens(safe_ids),
            MROPE_POSITIONS_KEY: positions.to(torch.int64).unsqueeze(1).expand(-1, 3).contiguous(),
        }

    def _accepted_outputs(self, tokens: torch.Tensor, positions: torch.Tensor) -> dict:
        del tokens, positions
        return {}

    def sample(
        self,
        forward_batch: ForwardBatch,
        sample_func,
        text_logits_output: LogitsProcessorOutput,
    ):
        sampled = sample_func(text_logits_output, forward_batch)
        output_ids = sampled[0] if isinstance(sampled, tuple) else sampled
        from omni_flow.data_flow.client.sequence.identity import (
            SEQUENCE_INPUT_HASH_IDS_KEY,
        )

        outputs = {
            SEQUENCE_INPUT_EMBS_KEY: self.model.embed_tokens(output_ids),
            SEQUENCE_INPUT_HASH_IDS_KEY: output_ids.to(torch.int32).reshape(-1, 1),
        }
        return output_ids, outputs

    @staticmethod
    def _capture_mode_for_forward(
        requested: CaptureHiddenMode | None,
    ) -> CaptureHiddenMode:
        return max(requested or CaptureHiddenMode.NULL, CaptureHiddenMode.LAST)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        get_embedding: bool = False,
        pp_proxy_tensors=None,
    ):
        inputs = getattr(forward_batch, "request_cache_input", {}) or {}
        self._validate_forward_inputs(input_ids, inputs)
        cached = inputs.get(SEQUENCE_INPUT_EMBS_KEY)
        packed_mrope = inputs.get(MROPE_POSITIONS_KEY)
        if packed_mrope is not None:
            positions = self._unpack_mrope_positions(packed_mrope)
            forward_batch.mrope_positions = positions
        elif getattr(forward_batch, "mrope_positions", None) is not None:
            positions = forward_batch.mrope_positions

        safe_ids = input_ids.clamp(min=0, max=self.config.vocab_size - 1)
        input_embeds = None
        if cached is not None:
            fill_mask = inputs.get(MULTIMODAL_FILL_MASK_KEY)
            if fill_mask is None:
                input_embeds = cached
            else:
                native = self.model.embed_tokens(safe_ids)
                input_embeds = self.merge_request_cache_embeddings(native, forward_batch)
        if (
            input_embeds is not None
            and forward_batch.forward_mode.is_extend()
            and not forward_batch.forward_mode.is_target_verify()
            and not forward_batch.forward_mode.is_draft_extend_v2()
        ):
            forward_batch.mm_input_embeds = input_embeds

        forward_batch.capture_hidden_mode = self._capture_mode_for_forward(
            forward_batch.capture_hidden_mode
        )
        hidden_states = self.model(
            safe_ids,
            positions,
            forward_batch,
            input_embeds=input_embeds,
            pp_proxy_tensors=pp_proxy_tensors,
        )
        if isinstance(hidden_states, tuple):
            hidden_states = hidden_states[0]
        if not self.pp_group.is_last_rank:
            return hidden_states
        if get_embedding:
            return self.pooler(hidden_states, forward_batch)
        output = self.logits_processor(
            safe_ids, hidden_states, self.lm_head, forward_batch
        )
        hc_hidden_states = self.model.last_hc_hidden_states
        if hc_hidden_states is not None and isinstance(output, LogitsProcessorOutput):
            output.hidden_states = hc_hidden_states
        return output


EntryClass = [OmniQwen4SplitForConditionalGeneration]
