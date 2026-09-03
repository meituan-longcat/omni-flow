# Copyright 2023-2024 SGLang Team / Meituan
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# ==============================================================================
"""LlamaMoE-ASR for sglang on NPU, adapted for omni-flow.

迁移来源
--------
- ``mllm-infer-asr/mllminfer/src/llm/models/llama_moe_asr.py``
  (commit 72acdc529 "moe asr llama based")

适配差异
--------
1. **request_cache key**: mllm-infer-asr 用 ``"input_embedding"``,
   omni-flow 链路约定 ``"history_input_embs"`` (见 ``config_sglang.yaml`` 的
   ``request_cache_config.request_cache_input_names``); 对齐到 omni-flow 命名。
2. **sample() 返回格式**: omni-flow 期望 sample 返回
   ``(output_text_ids, {"history_input_embs", HISTORY_INPUT_HASH_IDS_KEY, ...})``
   (参考 ``deepseek_v2_omni_test.py`` / ``longcat_next.py``).
3. **embedding_lookup**: 补一个 ``embedding_lookup`` 方法供 ``llm.embedding_lookup``
   graph 节点使用 —— 纯文本前缀走这条路径; 音频 emb 由 audio_encoder 直接产出。
4. **NPU**: 代码本身不带 cuda 硬编码; tensor device 完全由 sglang ModelRunner
   决定 (NPU 上由 ``sglang.srt.hardware_backend.npu`` 与 ``torch_npu`` 接管)。

外部接口 (与 omni-flow ``SglangBackend`` 对齐)
--------------------------------------------
- ``forward(input_ids, positions, forward_batch) -> LogitsProcessorOutput``
- ``embedding_lookup(input_ids_list, device, kwargs) -> Tensor[sum_T, D]``
- ``sample(forward_batch, sample_func, text_logits_output)
        -> (output_text_ids, {"history_input_embs", HISTORY_INPUT_HASH_IDS_KEY, ...})``
- ``EntryClass = [LlamaMoEASRForCausalLM]``
"""

from typing import Any, Callable, Iterable, Optional, Tuple

import torch

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.model_executor.forward_batch_info import (
    CaptureHiddenMode,
    ForwardBatch,
)
from sglang.srt.models.qwen2_moe import Qwen2MoeForCausalLM

from omni_flow.compute_flow.llm.modeling_base import (
    MULTIMODAL_FILL_MASK_KEY,
    MultimodalEmbeddingOverlayMixin,
)
from omni_flow.compute_flow.utils.gen_page_ids import (
    HISTORY_INPUT_EMBS_KEY,
    HISTORY_INPUT_HASH_IDS_KEY,
)
from omni_flow.utils import logging

logger = logging.getLogger(__name__)


def _patch_llama_moe_config(config: Any) -> Any:
    """LlamaMoE checkpoint config → Qwen2MoeForCausalLM 期望字段。

    LlamaMoE config.json 字段         → Qwen2Moe 期望字段
    -------------------------------------------------------
    expert_interval                   → decoder_sparse_step
    intermediate_size                 → moe_intermediate_size
    (无 shared_expert)                → shared_expert_intermediate_size = 0
    (无 norm_topk_prob)               → norm_topk_prob = False
    """
    if not hasattr(config, "decoder_sparse_step"):
        config.decoder_sparse_step = getattr(config, "expert_interval", 1)

    if not hasattr(config, "moe_intermediate_size"):
        config.moe_intermediate_size = config.intermediate_size

    if not hasattr(config, "shared_expert_intermediate_size"):
        config.shared_expert_intermediate_size = 0

    if not hasattr(config, "norm_topk_prob"):
        config.norm_topk_prob = False

    if not hasattr(config, "mlp_only_layers"):
        config.mlp_only_layers = []

    return config


class LlamaMoEASRForCausalLM(
    MultimodalEmbeddingOverlayMixin, Qwen2MoeForCausalLM
):
    """LlamaMoE-ASR LLM, 子类化 ``Qwen2MoeForCausalLM``。

    职责
    ----
    - ``__init__``         : patch LlamaMoE config 字段后调父类构造。
    - ``load_weights``     : 过滤 audio_* 前缀的权重(audio 塔权重由 audio_encoder
                             role 单独加载); router → gate 权重名重映射。
    - ``forward``          : 从 ``request_cache_input["history_input_embs"]``
                             取预计算 audio+text 拼接 embedding 作 input_embeds。
    - ``embedding_lookup`` : 纯文本前缀的 embed_tokens 查表 (与 deepseek_v2 一致)。
    - ``sample``           : 采样后将 next-token embedding 写回 request_cache,
                             供下一步 decode 用; 返回 dict 用 omni-flow 约定 key。
    """

    multimodal_pad_token_ids = (134,)

    def __init__(
        self,
        config: Any,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",  # 兼容 sglang ModelRunner 调用签名(基类不使用)
    ) -> None:
        config = _patch_llama_moe_config(config)
        super().__init__(config, quant_config=quant_config)
        self._omni_model_config = config

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        """跳过 audio_* 权重 + LlamaMoE router → Qwen2Moe gate 名映射。

        - audio_encoder / audio_projector / audio_head / model.audio_embed_layers 权重
          单独由 audio_encoder role 加载, 不进 LLM safetensors loader。
        - LlamaMoE: model.layers.{i}.mlp.router.classifier.weight
          Qwen2Moe : model.layers.{i}.mlp.gate.weight
        """
        skip_prefixes = (
            "audio_encoder.",
            "audio_projector.",
            "audio_head.",
            "model.audio_embed_layers.",
        )
        filtered = []
        for name, weight in weights:
            if any(name.startswith(p) for p in skip_prefixes):
                continue
            name = name.replace("mlp.router.classifier.", "mlp.gate.")
            filtered.append((name, weight))
        super().load_weights(iter(filtered))

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        """从 request_cache 取 input_embeds (key=history_input_embs)。

        Prefill: input_embeds 来自 audio_encoder + embedding_lookup 拼接结果
                 (由 SglangBackend.prefix_matching 写入 request_cache)。
        Decode : input_embeds 来自上一步 sample 写回的 next-token embedding。

        scheduler 和模型始终使用真实 token ids；音频内容 hash 只交给 graph
        绑定的 global kv_cache 做前缀匹配。
        """
        input_tensor_dict = getattr(forward_batch, "request_cache_input", {}) or {}
        cached_embeds = input_tensor_dict.get(HISTORY_INPUT_EMBS_KEY)
        if cached_embeds is None:
            cached_embeds = input_tensor_dict.get("input_embedding")
        fill_mask = input_tensor_dict.get(MULTIMODAL_FILL_MASK_KEY)
        forward_batch.capture_hidden_mode = CaptureHiddenMode.LAST
        if cached_embeds is None:
            hidden_states = self.model(input_ids, positions, forward_batch)
        elif fill_mask is None or not self.get_multimodal_pad_token_ids():
            # Legacy complete-embedding contract.
            safe_input_ids = input_ids.clamp(
                min=0, max=self.config.vocab_size - 1
            )
            hidden_states = self.model(
                safe_input_ids, positions, forward_batch, cached_embeds
            )
            input_ids = safe_input_ids
        else:
            # Text/decode rows use the model's native embedding lookup; only
            # audio placeholder rows selected by the fixed-shape mask are
            # overwritten by join_input embeddings.
            safe_input_ids = input_ids.clamp(
                min=0, max=self.config.vocab_size - 1
            )
            native_embeds = self.model.embed_tokens(safe_input_ids)
            input_embeds = self.merge_request_cache_embeddings(
                native_embeds, forward_batch
            )
            hidden_states = self.model(
                safe_input_ids, positions, forward_batch, input_embeds
            )
            input_ids = safe_input_ids
        # 兼容部分 sglang 模型返回 (hidden, aux) 的形式
        if isinstance(hidden_states, tuple):
            hidden_states = hidden_states[0]
        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch
        )

    def embedding_lookup(self, input_ids_list, device, kwargs):
        """纯文本前缀 embedding 查表 (与 deepseek_v2_omni_test 对齐)。

        Args:
            input_ids_list: List[List[int]] (跨请求 batched dynamic-batching 形式)
        Returns:
            Tensor[sum_T, D]
        """
        input_ids_flat = []
        for input_ids in input_ids_list:
            input_ids_flat.extend(input_ids)
        ids = torch.tensor(input_ids_flat, dtype=torch.int64, device=device)
        return self.model.embed_tokens(ids)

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
        text_logits_output: "LogitsProcessorOutput",
    ):
        """采样并把 next-token embedding 写回 ``history_input_embs`` request cache。

        - sglang 新版 ``sample_func`` 返回 ``next_token_ids`` (单 tensor),
          旧版返回 ``(next_token_ids, _)`` —— 两种都兼容。
        - omni-flow 链路约定的 sample 返回字典 key:
          ``"history_input_embs"`` (下一步 forward 的 input_embeds),
          ``HISTORY_INPUT_HASH_IDS_KEY`` (用于 history_info / KV page 标识)。
        """
        sampled = sample_func(text_logits_output, forward_batch)
        output_text_ids = sampled[0] if isinstance(sampled, tuple) else sampled

        next_token_embedding = self.model.embed_tokens(output_text_ids)
        return output_text_ids, {
            HISTORY_INPUT_EMBS_KEY: next_token_embedding,
            HISTORY_INPUT_HASH_IDS_KEY: output_text_ids,
        }


EntryClass = [LlamaMoEASRForCausalLM]
