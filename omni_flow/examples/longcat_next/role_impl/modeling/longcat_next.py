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
"""longcat_next 多模适配类。

实现来源
--------
参考 ``nmm_infer/modules/nmm_flash.py``：把 sample / embedding_lookup
等多模逻辑全部委托给 ``NmmSample``（input_processor + output_processor + context）。
对应实现已搬到 ``examples/longcat_next/longcat_next_modules/`` 下。

外部接口
--------
对 omni_flow 上层（sglang_backend / request_cache / generate flow）保持原签名：
  - ``forward(input_ids, positions, forward_batch) -> LogitsProcessorOutput``
  - ``embedding_lookup(input_ids_list, device, kwargs) -> Tensor[sum_T, D]``
  - ``sample(forward_batch, sample_func, text_logits_output)
        -> (output_text_ids, {"multi_tokens", HISTORY_INPUT_HASH_IDS_KEY,
                              HISTORY_INPUT_EMBS_KEY})``
  - ``EntryClass = [LongcatNextForCausalLM]``
"""

from typing import Iterable, Optional, Tuple, Callable

import torch
from transformers import PretrainedConfig

from sglang.srt.layers.logits_processor import LogitsProcessor, LogitsProcessorOutput
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, CaptureHiddenMode
import logging
from sglang.srt.models.longcat_flash import (
    LongcatFlashForCausalLM,
    LongcatFlashConfig,
)

from omni_flow.compute_flow.utils.gen_page_ids import (
    HISTORY_INPUT_IDS_KEY,
    HISTORY_INPUT_HASH_IDS_KEY,
    HISTORY_INPUT_EMBS_KEY,
)
from omni_flow.examples.longcat_next.longcat_next_modules.nmm_sample import NmmSample

logger = logging.getLogger(__name__)


class LongcatNextForCausalLM(LongcatFlashForCausalLM):
    """longcat_next 入口模型类。

    与基类 ``FLASHForCausalLM.__init__(config, quant_config)`` 兼容；多模采样 / embedding
    通过 ``self.sampler`` (NmmSample) 完成。
    """

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",   # 兼容 dsllm 调用签名；FLASHForCausalLM 内部不使用
    ) -> None:
        super().__init__(config, quant_config=quant_config)
        self.sampler = NmmSample(config=config, language_model=self)

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        """过滤掉 audio_output_layer / audio_embed / visual_head 等已在 sampler
        子模块里 load 过的权重，避免被父类 load_weights 重复处理。

        与原 dsllm 模板逻辑一致；同步参考自 nmm_infer/modules/nmm_flash.py。
        """
        skip_prefixes = [
            "audio_head.",
            "model.audio_tokenizer.",
            "visual_head.",
            "model.visual_tokenizer.",
            "model.audio_embed_layers.",
        ]
        filtered_weights = []
        for name, weight in weights:
            if any(name.startswith(prefix) for prefix in skip_prefixes):
                continue
            if name in ("model.embed_tokens.weight", "lm_head.weight"):
                # HACK[zhaoxiaoyu17]: 当前词表需要HACK
                print(f"\033[33m[{name=}, {weight.shape=}]\033[0m")
                weight = weight[:131125]
            filtered_weights.append((name, weight))

        super().load_weights(iter(filtered_weights))

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        # 与正式链路一致：从 request_cache 取上一轮塞进来的 hidden states 作 input_embeds。
        # 注意 key：omni_flow 链路里写入的 key 是 "history_input_embs"（与 yaml 的
        # request_cache_input_names 对应）。nmm_infer 那边用的是 "input_embedding"。
        input_tensor_dict = getattr(forward_batch, "request_cache_input")
        input_embeds = input_tensor_dict["history_input_embs"]

        forward_batch.capture_hidden_mode = CaptureHiddenMode.LAST
        hidden_states = self.model(
            input_ids,
            positions,
            forward_batch,
            input_embeds=input_embeds,
        )

        # FLASHModel 在 capture_aux_hidden_states 模式下会返回 (hidden, aux)
        aux_hidden_states = None
        if isinstance(hidden_states, tuple):
            hidden_states, aux_hidden_states = hidden_states

        return self.logits_processor(
            input_ids,
            hidden_states,
            self.lm_head,
            forward_batch,
            aux_hidden_states,
        )

    def embedding_lookup(self, input_ids_list, device, kwargs):
        """委托给 sampler.embedding_lookup（→ input_processor.get_emb）。

        sampler 返回 [B, L_max, D] 的 3D tensor；外层（request_cache）期望
        每个序列扁平化后拼起来的 [sum_T, D]，与 dsllm 的实现一致。
        """
        embs = self.sampler.embedding_lookup(input_ids_list, device, kwargs)
        if isinstance(embs, torch.Tensor) and embs.dim() == 3:
            # 单 batch 情况（最常见）：[1, T, D] → [T, D]
            if embs.shape[0] == 1:
                return embs.squeeze(0)
            # 多 batch：按每条 input_ids 的实际长度切回去再拼成 [sum_T, D]
            chunks = []
            for i, ids in enumerate(input_ids_list):
                chunks.append(embs[i, : len(ids)])
            return torch.cat(chunks, dim=0)
        return embs

    def get_logits_output(
        self,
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
        """委托给 sampler.sample，并把 key 映射成 omni_flow 期望的格式。

        sampler 返回 ``(output_text_ids, {"output_multi_ids", "input_embedding"})``，
        omni_flow 这边 yaml 的 request_cache_output_names 写的是
        ``["multi_tokens", "history_input_embs"]``，所以这里做一次 key 映射；
        同时附上 ``HISTORY_INPUT_HASH_IDS_KEY`` （文本模态下取 text id 即可）。
        """
        output_text_ids, sampler_extra = self.sampler.sample(
            forward_batch, sample_func, text_logits_output
        )

        multi_tokens = sampler_extra["output_multi_ids"]
        hidden_states = sampler_extra["input_embedding"]

        return output_text_ids, {
            "multi_tokens": multi_tokens.to(torch.int64),
            HISTORY_INPUT_HASH_IDS_KEY: output_text_ids,
            HISTORY_INPUT_EMBS_KEY: hidden_states,
        }

    def capture_one_decode(
        self,
        forward_batch: ForwardBatch,
        model_runner,
    ):
        # cuda graph 捕获也走 sampler，与 nmm_infer/modules/nmm_flash.py 一致。
        self.sampler.capture_one_decode(forward_batch, model_runner)


EntryClass = [LongcatNextForCausalLM]
