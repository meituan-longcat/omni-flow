"""SGLang text-only Qwen3-VL model consuming externally encoded vision tokens."""

from __future__ import annotations

from typing import Callable, Iterable, Tuple

import torch
import torch.nn as nn

from sglang.srt.layers.logits_processor import LogitsProcessor, LogitsProcessorOutput
from sglang.srt.layers.pooler import Pooler, PoolingType
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.utils import PPMissingLayer
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardBatch
from sglang.srt.models.qwen3_vl import Qwen3LLMModel, Qwen3VLForConditionalGeneration
from sglang.srt.runtime_context import get_parallel
from sglang.srt.layers.utils.common import add_prefix

from omni_flow.compute_flow.llm.modeling_base import (
    MULTIMODAL_FILL_MASK_KEY,
    MultimodalEmbeddingOverlayMixin,
)
from omni_flow.data_flow.client.sequence.identity import (
    SEQUENCE_INPUT_EMBS_KEY,
    SEQUENCE_INPUT_HASH_IDS_KEY,
)
from omni_flow.utils import logging
from omni_flow.examples.qwen3_vl.role_impl.config import promote_text_config_fields
from omni_flow.examples.qwen3_vl.role_impl.vision_encoder import (
    DEEPSTACK_EMBEDS_KEY,
)

from omni_flow.examples.qwen3_vl.role_impl.request_inputs import (
    Qwen3VLRequestInputs, MROPE_POSITIONS_KEY, MROPE_DECODE_BASE_KEY,
)
logger = logging.getLogger(__name__)


class OmniQwen3VLSplitForConditionalGeneration(
    Qwen3VLRequestInputs, Qwen3VLForConditionalGeneration
):
    """Qwen3 text decoder with vision/deepstack supplied by another Role.

    This intentionally does not construct ``Qwen3VLMoeVisionModel``. The
    inherited weight loader skips visual tensors under ``language_only`` and
    maps the checkpoint's ``model.language_model.*`` namespace onto this text
    decoder.
    """

    def __init__(
        self, config, quant_config: QuantizationConfig | None = None, prefix: str = ""
    ) -> None:
        nn.Module.__init__(self)
        config = promote_text_config_fields(config)
        self.pp_group = get_parallel().pp_group
        self.quant_config = quant_config
        self.config = config
        self.config.language_only = True
        self.config.encoder_only = False
        self.model = Qwen3LLMModel(
            config=config,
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
        self.deepstack_visual_indexes = config.vision_config.deepstack_visual_indexes
        self.num_deepstack_embeddings = len(self.deepstack_visual_indexes or [])
        self.multimodal_pad_token_ids = tuple(
            int(value)
            for value in (config.image_token_id, config.video_token_id)
            if value is not None
        )
        self._omni_model_config = config







    @staticmethod
    def _capture_mode_for_forward(
        requested: CaptureHiddenMode | None,
    ) -> CaptureHiddenMode:
        """Keep the request's strongest capture contract, with LAST as floor."""

        return max(requested or CaptureHiddenMode.NULL, CaptureHiddenMode.LAST)



    @torch.no_grad()
    def forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor,
        forward_batch: ForwardBatch, get_embedding: bool = False,
        pp_proxy_tensors=None,
    ):
        inputs = getattr(forward_batch, "request_cache_input", {}) or {}
        self._validate_forward_inputs(input_ids, inputs)
        cached = inputs.get(SEQUENCE_INPUT_EMBS_KEY)
        deepstack = self.select_token_features(
            inputs.get(DEEPSTACK_EMBEDS_KEY), input_ids, self.multimodal_pad_token_ids)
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
        # Request-cache decode needs at least the final row, but callers such
        # as OmniFlow's compact bridge can explicitly request FULL prefill
        # states.  Do not downgrade that stronger per-request contract to
        # LAST: overlap output processing otherwise receives one row for an
        # entire prompt and cannot reconstruct the missing token states.
        forward_batch.capture_hidden_mode = self._capture_mode_for_forward(
            forward_batch.capture_hidden_mode
        )
        hidden_states = self.model(
            safe_ids,
            positions,
            forward_batch,
            input_embeds=input_embeds,
            pp_proxy_tensors=pp_proxy_tensors,
            input_deepstack_embeds=deepstack,
        )
        if isinstance(hidden_states, tuple):
            hidden_states = hidden_states[0]
        if not self.pp_group.is_last_rank:
            return hidden_states
        if get_embedding:
            return self.pooler(hidden_states, forward_batch)
        return self.logits_processor(safe_ids, hidden_states, self.lm_head, forward_batch)




EntryClass = [OmniQwen3VLSplitForConditionalGeneration]
