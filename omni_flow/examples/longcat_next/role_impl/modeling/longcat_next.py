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
参考 ``nmm_infer/modules/nmm_flash.py``：把多模采样逻辑委托给
``NmmSample``（input_processor + output_processor + context）。
对应实现已搬到 ``examples/longcat_next/longcat_next_modules/`` 下。

外部接口
--------
对 omni_flow 上层（sglang_backend / request_cache / generate flow）保持原签名：
  - ``forward(input_ids, positions, forward_batch) -> LogitsProcessorOutput``
  - ``sample(forward_batch, sample_func, text_logits_output)
        -> (output_text_ids, {"multi_tokens", SEQUENCE_INPUT_HASH_IDS_KEY,
                              SEQUENCE_INPUT_EMBS_KEY})``
  - ``EntryClass = [LongcatNextForCausalLM]``
"""

from typing import Iterable, Optional, Tuple, Callable

import torch
from transformers import PretrainedConfig

from sglang.srt.layers.logits_processor import LogitsProcessor, LogitsProcessorOutput
from sglang.kernels.ops.embeddings.ngram_embedding import update_token_table
from sglang.srt.layers.n_gram_embedding import (
    NgramEmbedding,
    compact_token_id_ranges,
    parse_ignore_token_ids,
)
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, CaptureHiddenMode
import logging
from sglang.srt.models.longcat_flash import (
    LongcatFlashForCausalLM,
    LongcatFlashConfig,
)

from omni_flow.data_flow.client.sequence.identity import (
    SEQUENCE_INPUT_IDS_KEY,
    SEQUENCE_INPUT_HASH_IDS_KEY,
    SEQUENCE_INPUT_EMBS_KEY,
)
from omni_flow.compute_flow.llm.modeling_base import (
    MultimodalEmbeddingOverlayMixin,
)
from omni_flow.compute_flow.llm.tts.modeling import hash_audio_code_rows
from omni_flow.examples.longcat_next.longcat_next_modules.nmm_sample import NmmSample

logger = logging.getLogger(__name__)


class LongcatNextForCausalLM(
    MultimodalEmbeddingOverlayMixin, LongcatFlashForCausalLM
):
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
        # LongCat-Next has two configs: SGLang constructs the language model
        # from the checkpoint root config, while NMM loads nmm_infer/config.json
        # separately.  ignored_token_ids lives in the latter, alongside the
        # legacy multimodal_special_token_list; it is absent from ``config``.
        nmm_config = self.sampler.context.config
        root_ignored_ids = parse_ignore_token_ids(
            getattr(config, "ignored_token_ids", None)
        )
        nmm_ignored_ids = parse_ignore_token_ids(
            getattr(nmm_config, "ignored_token_ids", None)
        )
        legacy_special_ids = sorted(
            self.sampler.input_processor.special_tokens_set
        )
        self._ignored_token_ids = nmm_ignored_ids or legacy_special_ids
        self._ignored_token_ids_by_device = {}
        # The NMM list is needed by model-side joined prefill, but deliberately
        # do not publish it back to the root config: doing so changes SGLang's
        # long-lived scheduler token-table writes. LongCat-Next's sample/decode
        # path owns that table and expects the original positive special IDs.
        if isinstance(self.model.embed_tokens, NgramEmbedding):
            self.model.embed_tokens.ignored_token_id_ranges = (
                compact_token_id_ranges(self._ignored_token_ids)
            )
        logger.info(
            "[LongcatNext] ngram ignored IDs: root=%d nmm=%d legacy_special=%d "
            "nmm_matches_legacy=%s",
            len(root_ignored_ids), len(nmm_ignored_ids), len(legacy_special_ids),
            nmm_ignored_ids == legacy_special_ids,
        )
        if root_ignored_ids and root_ignored_ids != self._ignored_token_ids:
            logger.warning(
                "LongCat-Next root and nmm_infer ignored_token_ids differ; "
                "using nmm_infer values to match the legacy input processor"
            )

    multimodal_pad_token_ids = (131105, 131108)

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        """统一加载主模型和自管子模块（image_head / audio_head /
        visual_bridge_model / audio_embed_layers）的权重。

        迭代器只遍历一遍，按前缀分流：
          - 自管模块前缀 → sampler_weights，由 sampler.load_weights 内部再分发
          - "model.embed_tokens.weight" / "lm_head.weight" → 词表 HACK 截断后送主模型；
            完整 embed_tokens.weight 同时传给 sampler.load_weights 切片 embedding 层
          - 其余 → 送主模型父类 load_weights
        """
        SAMPLER_PREFIXES = (
            "model.visual_tokenizer.visual_embedding_layer.pre_buffer.",
            "model.audio_embed_layers.",
            "visual_head.",
            "audio_head.",
        )
        # 丢弃：主模型 params_dict 里没有，sampler 也不需要
        SKIP_PREFIXES = ("model.audio_tokenizer.", "model.visual_tokenizer.")

        sampler_weights: list = []
        main_weights: list = []
        embed_tokens_weight: Optional[torch.Tensor] = None

        for name, weight in weights:
            if any(name.startswith(p) for p in SAMPLER_PREFIXES):
                sampler_weights.append((name, weight))
            elif any(name.startswith(p) for p in SKIP_PREFIXES):
                pass  # 丢弃
            else:
                if name in ("model.embed_tokens.weight", "lm_head.weight"):
                    # HACK[zhaoxiaoyu17]: 当前词表需要截断
                    print(f"\033[33m[{name=}, {weight.shape=}]\033[0m")
                    if name == "model.embed_tokens.weight":
                        embed_tokens_weight = weight  # 保留完整 tensor 供 embedding 切片
                    weight = weight[:131125]
                main_weights.append((name, weight))

        # 1. 自管子模块：物化 + 填充权重（内部分发给 context / output_processor）
        self.sampler.load_weights(iter(sampler_weights), embed_tokens_weight=embed_tokens_weight)

        # 2. 主模型走标准父类 load_weights
        super().load_weights(iter(main_weights))

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        cache_inputs = getattr(forward_batch, "request_cache_input", {}) or {}
        if forward_batch.forward_mode.is_decode():
            # sample() has already converted the sampled text + multi-codebook
            # IDs into the exact embedding for the next decode step. Image and
            # audio generation cannot reconstruct this from input_ids alone.
            input_embeds = cache_inputs[SEQUENCE_INPUT_EMBS_KEY]
        else:
            # For joined prefill, compute native text OE only after KV matching
            # and overlay the encoder-authored modality rows from history. The
            # temporary ignored-token write is restored immediately so this
            # optimization does not alter Next's model-owned decode state.
            input_embeds = self._joined_prefill_embeddings(
                input_ids, forward_batch
            )
            input_embeds = self.merge_request_cache_embeddings(
                input_embeds, forward_batch
            )
            input_embeds = self._apply_replay_segments(
                input_ids, input_embeds, forward_batch
            )

        forward_batch.capture_hidden_mode = CaptureHiddenMode.LAST
        hidden_states = self.model(
            input_ids, positions, forward_batch,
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

    def _joined_prefill_embeddings(
        self, input_ids: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        ngram = self.model.embed_tokens
        ngram_info = getattr(forward_batch, "ngram_embedding_info", None)
        if (
            not isinstance(ngram, NgramEmbedding)
            or ngram_info is None
            or not self._ignored_token_ids
        ):
            return ngram(input_ids, forward_batch)

        device_key = str(input_ids.device)
        ignore_tokens = self._ignored_token_ids_by_device.get(device_key)
        if ignore_tokens is None:
            ignore_tokens = torch.tensor(
                self._ignored_token_ids,
                dtype=torch.int32,
                device=input_ids.device,
            )
            self._ignored_token_ids_by_device[device_key] = ignore_tokens

        # ModelRunner has already populated this extend span with positive IDs.
        # Mark only this forward's rows as ignored for native OE calculation.
        # Restore them on the same CUDA stream after embedding kernels are
        # queued, retaining the legacy positive-ID table seen by sample().
        update_token_table(
            ne_token_table=ngram_info.token_table,
            tokens=input_ids.to(torch.int32),
            row_indices=forward_batch.req_pool_indices,
            column_starts=ngram_info.column_starts,
            req_lens=ngram_info.req_lens,
            ignore_tokens=ignore_tokens,
        )
        input_embeds = ngram(input_ids, forward_batch)
        update_token_table(
            ne_token_table=ngram_info.token_table,
            tokens=input_ids.to(torch.int32),
            row_indices=forward_batch.req_pool_indices,
            column_starts=ngram_info.column_starts,
            req_lens=ngram_info.req_lens,
            ignore_tokens=None,
        )
        return input_embeds

    def _apply_replay_segments(
        self,
        input_ids: torch.Tensor,
        input_embeds: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        """Reconstruct exact visual/audio embeddings only for KV-missed replay rows.

        When KV cache hits the full replay segment (`seg_end <= extend_start`),
        this skips it in O(1) with zero GPU work. On KV eviction / cold recompute,
        it runs the exact deterministic codebook lookup + bridge/audio projection
        over the rows falling inside the current extend window.
        """
        reqs = getattr(forward_batch, "reqs", None)
        if not reqs:
            return input_embeds
        extend_lens = getattr(forward_batch, "extend_seq_lens_cpu", None)
        prefix_lens = getattr(forward_batch, "extend_prefix_lens_cpu", None)
        if extend_lens is None:
            t = getattr(forward_batch, "extend_seq_lens", None)
            extend_lens = t.tolist() if t is not None else [int(input_ids.numel())]
        if prefix_lens is None:
            t = getattr(forward_batch, "extend_prefix_lens", None)
            prefix_lens = t.tolist() if t is not None else [0] * len(reqs)

        token_offset = 0
        updated = None
        device = input_embeds.device
        processor = self.sampler.input_processor
        for req, raw_prefix, raw_extend in zip(reqs, prefix_lens, extend_lens):
            extend_start = int(raw_prefix)
            extend_len = int(raw_extend)
            extend_end = extend_start + extend_len
            req_extra = getattr(req, "input_extra_infos", None) or {}
            if isinstance(req_extra, str):
                import json as _json
                req_extra = _json.loads(req_extra)
            segments = req_extra.get("longcat_replay_segments") if isinstance(req_extra, dict) else None
            if segments and extend_len > 0:
                for positioned in segments:
                    seg = positioned["segment"]
                    prefix_ids = seg.get("prefix_token_ids") or ()
                    gen_start = int(positioned["offset"]) + len(prefix_ids)
                    gen_tokens = seg["token_ids"]
                    gen_end = gen_start + len(gen_tokens)
                    # Hot KV hit: entire replay segment already resides in KV prefix.
                    if gen_end <= extend_start or gen_start >= extend_end:
                        continue
                    codebook_rows = seg.get("codebook_rows") or ()
                    if not codebook_rows:
                        continue
                    control_rows = seg.get("control_rows") or ()
                    win_start = max(gen_start, extend_start)
                    win_end = min(gen_end, extend_end)
                    local_start = win_start - gen_start
                    local_end = win_end - gen_start
                    batch_start = token_offset + (win_start - extend_start)
                    batch_end = token_offset + (win_end - extend_start)
                    if updated is None:
                        updated = input_embeds.clone()
                    slice_ids = input_ids[batch_start:batch_end]
                    slice_embeds = updated[batch_start:batch_end]
                    multi_ids = torch.tensor(
                        codebook_rows[local_start:local_end],
                        dtype=torch.int64,
                        device=device,
                    )
                    modality = seg.get("modality", "")
                    if control_rows:
                        modes = [int(row[0]) for row in control_rows[local_start:local_end]]
                        ext_vals = [int(row[1]) for row in control_rows[local_start:local_end]]
                    else:
                        default_mode = 1 if modality == "image" else (2 if modality == "audio" else 0)
                        modes = [default_mode] * (local_end - local_start)
                        ext_vals = [0] * (local_end - local_start)

                    img_idx = [i for i, m in enumerate(modes) if m == 1]
                    aud_idx = [i for i, m in enumerate(modes) if m == 2]
                    if img_idx:
                        idx_t = torch.tensor(img_idx, dtype=torch.long, device=device)
                        rebuilt = processor.get_visual_embed_given_tokens(
                            slice_ids[idx_t],
                            slice_embeds[idx_t],
                            multi_ids[idx_t],
                        )
                        slice_embeds[idx_t] = rebuilt.to(slice_embeds.dtype)
                    if aud_idx:
                        idx_t = torch.tensor(aud_idx, dtype=torch.long, device=device)
                        ext_t = torch.tensor(
                            [ext_vals[i] for i in aud_idx],
                            dtype=torch.long,
                            device=device,
                        )
                        rebuilt = processor.get_audio_embeddings(
                            slice_ids[idx_t],
                            multi_ids[idx_t],
                            slice_embeds[idx_t],
                            ext_t,
                        )
                        slice_embeds[idx_t] = rebuilt.reshape(len(aud_idx), -1).to(slice_embeds.dtype)
                    updated[batch_start:batch_end] = slice_embeds
            token_offset += extend_len
        return input_embeds if updated is None else updated

    def fill_input_buffer_decode(self, **kwargs):
        """Preserve the model-owned embedding emitted by ``sample``.

        ``MultimodalEmbeddingOverlayMixin`` defaults to clearing cached decode
        embeddings because its users normally recompute ordinary text rows.
        LongCat-Next's feedback also carries image/audio codebook semantics, so
        RequestCache must retain the copied ``input_embs`` tensor.
        """
        del kwargs
        return {}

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
        ``["multi_tokens", "input_embs"]``，所以这里做一次 key 映射；
        同时附上 ``SEQUENCE_INPUT_HASH_IDS_KEY`` （文本模态下取 text id 即可）。
        """
        output_text_ids, sampler_extra = self.sampler.sample(
            forward_batch, sample_func, text_logits_output
        )

        multi_tokens = sampler_extra["output_multi_ids"]
        hidden_states = sampler_extra["input_embedding"]
        embedding_controls = sampler_extra["embedding_controls"].to(torch.int64)
        feedback_hash_ids = hash_audio_code_rows(output_text_ids, torch.cat(
            (multi_tokens, embedding_controls.to(multi_tokens)), dim=-1))

        return output_text_ids, {
            "multi_tokens": multi_tokens.to(torch.int64),
            "embedding_controls": embedding_controls,
            SEQUENCE_INPUT_HASH_IDS_KEY: feedback_hash_ids,
            SEQUENCE_INPUT_EMBS_KEY: hidden_states,
        }

    def capture_one_decode(
        self,
        forward_batch: ForwardBatch,
        model_runner,
    ):
        # cuda graph 捕获也走 sampler，与 nmm_infer/modules/nmm_flash.py 一致。
        self.sampler.capture_one_decode(forward_batch, model_runner)


EntryClass = [LongcatNextForCausalLM]
