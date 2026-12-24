# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

# Adapted from:
# https://github.com/vllm-project/vllm/blob/fb6af8bc086328ca6659e72d11ffd4309ce4de22/vllm/model_executor/models/deepseek_v2.py
"""Inference-only DeepseekV2 model."""
import os
from typing import Optional, Callable

import torch
from transformers import PretrainedConfig

from sglang.srt.layers.logits_processor import LogitsProcessor, LogitsProcessorOutput

from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.model_executor.forward_batch_info import ForwardBatch

from omni_flow.utils import logging

from sglang.srt.models.deepseek_v2 import (
    DeepseekV2Model, DeepseekV2ForCausalLM
)

# from mllminfer.src.llm.utils.utils import append_full_output_infos_to_req

from omni_flow.data_flow.client.sequence.identity import SEQUENCE_INPUT_IDS_KEY, SEQUENCE_INPUT_HASH_IDS_KEY, SEQUENCE_INPUT_EMBS_KEY

logger = logging.getLogger(__name__)

if os.environ.get("OMNI_FLOW_USE_FLUENTLLM", "0") == "1":
    from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor = None,
    ) -> torch.Tensor:
        if input_embeds is None:
            hidden_states = self.embed_tokens(input_ids)
        else:
            hidden_states = input_embeds
        tp_num_tokens = hidden_states.shape[0]
        forward_batch.tp_num_tokens = tp_num_tokens
        residual = None
        for i in range(len(self.layers)):
            with get_global_expert_distribution_recorder().with_current_layer(i):
                layer = self.layers[i]
                hidden_states, residual = layer(
                    positions, hidden_states, forward_batch, residual, tp_num_tokens=tp_num_tokens
                )
        if not forward_batch.forward_mode.is_idle():
            hidden_states, _ = self.norm(hidden_states, residual)
            hidden_states, _ = layer.decoder_comm_manager.post_final_norm_comm(hidden_states, residual, tp_num_tokens)
        return hidden_states

    DeepseekV2Model.forward = forward


class DeepseekV2OmniTestForCausalLM(DeepseekV2ForCausalLM):

    def __init__(
        self,
        config: PretrainedConfig,
        # model: Optional[DeepseekV2Model] = None,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__(config, quant_config=quant_config, prefix=prefix) #model=model, 
    
    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        pp_proxy_tensors=None,
    ) -> torch.Tensor:
        input_tensor_dict = getattr(forward_batch, "request_cache_input", {}) or {}
        # Legacy history graphs provide a complete embedding sequence.  The
        # default simple graph binds only kv_cache, so no RequestCache
        # embedding exists and DeepseekV2Model performs its native lookup from
        # the complete input_ids tensor.
        input_embeds = input_tensor_dict.get(SEQUENCE_INPUT_EMBS_KEY)
        # logger.info(f"input_ids: {input_ids} input_embeds: {input_embeds}")
        hidden_states = self.model(
            input_ids, positions, forward_batch,
            input_embeds=input_embeds, pp_proxy_tensors=pp_proxy_tensors,
        )
        if not self.model.pp_group.is_last_rank:
            return hidden_states
        # model 返回值可能是 (hidden_states, aux_hidden_states) tuple，取第一个
        if isinstance(hidden_states, tuple):
            hidden_states = hidden_states[0]
        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch
        )
    
    def embedding_lookup(
        self,
        input_ids_list, device, kwargs
    ):
        input_ids_flat = []
        for input_ids in input_ids_list:
            input_ids_flat.extend(input_ids)
        input_ids = torch.tensor(input_ids_flat, dtype=torch.int64, device=device)
        embs = self.model.embed_tokens(input_ids)
        # logger.debug(f"input_ids: {input_ids} {embs}")
        return embs

    def get_logits_output(self,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch
        )

    def sample(
        self,
        forward_batch: ForwardBatch,
        sample_func: Callable,
        text_logits_output: LogitsProcessorOutput,
    ):
        # sglang's `sample_inner` returns a single tensor (next_token_ids);
        # fluentllm's older `sample_func` returned (next_token_ids, None).
        # Accept both shapes.
        sampled = sample_func(text_logits_output, forward_batch)
        output_text_ids = sampled[0] if isinstance(sampled, tuple) else sampled
        # for req in forward_batch.reqs:
        #     append_full_output_infos_to_req(req, len(req.output_ids), {"gen_state": "TEXT"})
        audio_ids = output_text_ids.view(output_text_ids.shape[0], 1).repeat(1, 4) + 10000
        output_tensors = {
            "audio_tokens": audio_ids.to(torch.int64),
            SEQUENCE_INPUT_HASH_IDS_KEY: output_text_ids,
        }
        # Only the legacy history graph needs generated-token embeddings for
        # the next RequestCache step.  The default KV-only graph has no such
        # input buffer and must not perform this redundant embedding lookup.
        request_cache_input = (
            getattr(forward_batch, "request_cache_input", {}) or {}
        )
        if SEQUENCE_INPUT_EMBS_KEY in request_cache_input:
            output_tensors[SEQUENCE_INPUT_EMBS_KEY] = self.model.embed_tokens(
                output_text_ids
            )
        return output_text_ids, output_tensors


EntryClass = [DeepseekV2OmniTestForCausalLM]
