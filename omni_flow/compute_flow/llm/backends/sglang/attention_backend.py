# SPDX-License-Identifier: Apache-2.0
"""Out-of-tree SGLang AttentionBackend backed by OmniFlow's ``ops.attention`` library.

Inherits SGLang's standard ``TritonAttnBackend`` for pure causal / decode /
speculative paths and intercepts only extend batches that declare an external
custom or compact attention mask (``CompactAttentionMask`` or dense mask),
routing them through OmniFlow's FA3 full/segmented kernels, prefix KV cache,
and standalone compact Triton fallback without modifying SGLang's core kernels.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

import torch

logger = logging.getLogger(__name__)

from omni_flow.compute_flow.ops.attention import (
    ExternalExtendPlan,
    PrefixKVCache,
    build_external_extend_plan,
    run_external_extend_attention,
)
from omni_flow.compute_flow.utils import attention_masks as _attention_masks
from omni_flow.compute_flow.utils.attention_masks import CompactAttentionMask
from omni_flow.compute_flow.llm.backends.sglang.adapter import ExtendCustomMaskCtx
from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.model_runner import ModelRunner


def _resolve_external_mask(
    backend: "OmniExtendAttentionBackend",
    forward_batch: ForwardBatch,
    qo_indptr: torch.Tensor,
    bs: int,
):
    """Resolve a model-registered extend mask via OmniFlow's shared registry."""
    rc_input = getattr(forward_batch, "request_cache_input", None) or {}
    required = bool(rc_input.get("custom_mask_required", False))
    ctx = ExtendCustomMaskCtx(
        device=backend.device,
        mask_indptr_buf=backend.mask_indptr,
        enable_deterministic=getattr(backend, "enable_deterministic", False),
    )
    result = _attention_masks.dispatch_custom_mask(forward_batch, qo_indptr, bs, ctx)
    if isinstance(result, CompactAttentionMask):
        total_extend = int(forward_batch.extend_num_tokens)

        def _pack(value, dtype: torch.dtype, name: str):
            if value is None:
                return None
            packed = value.reshape(-1).to(device=backend.device, dtype=dtype)
            if packed.numel() != total_extend:
                raise RuntimeError(
                    f"compact attention {name} has {packed.numel()} rows; "
                    f"expected {total_extend}"
                )
            return packed.contiguous()

        compact = CompactAttentionMask(
            block_ids=_pack(result.block_ids, torch.int64, "block_ids"),
            route_mask=_pack(result.route_mask, torch.bool, "route_mask"),
            noise_block_ids=_pack(result.noise_block_ids, torch.int64, "noise_block_ids"),
            pad_mask=_pack(result.pad_mask, torch.bool, "pad_mask"),
            full_attention=result.full_attention,
        )
        if not compact.full_attention and not any(v is not None for v in compact.tensors()):
            raise RuntimeError("compact attention metadata is empty")
        return None, None, compact

    mask, mask_indptr = result
    if required and (mask is None or mask_indptr is None):
        raise RuntimeError("required extend custom mask was not built")
    return mask, mask_indptr, None


class OmniExtendAttentionBackend(TritonAttnBackend):
    """SGLang attention backend with OmniFlow-owned FA3/compact extend execution."""

    supports_external_extend_mask = True

    def __init__(self, model_runner: "ModelRunner", *args, **kwargs):
        super().__init__(model_runner, *args, **kwargs)
        self._prefix_kv_cache = PrefixKVCache()
        self._external_extend_plan: Optional[ExternalExtendPlan] = None

    def clear_ephemeral_kv_cache(self) -> None:
        """Drop cached varlen prefix+extend KV buffers immediately."""
        self._external_extend_plan = None
        self._prefix_kv_cache.clear()

    def clear_fa3_prefix_kv_cache(self) -> None:
        self._prefix_kv_cache.clear()

    def invalidate_fa3_prefix_kv_cache(self) -> None:
        self._prefix_kv_cache.notify_kv_write()

    def notify_req_to_token_updated(self) -> None:
        self._prefix_kv_cache.notify_req_to_token_updated()

    def _set_kv_buffer(
        self,
        forward_batch: ForwardBatch,
        layer: "RadixAttention",
        loc_info: KVWriteLoc,
        k: torch.Tensor,
        v: torch.Tensor,
        k_scale=None,
        v_scale=None,
    ) -> None:
        self._prefix_kv_cache.notify_kv_write()
        super()._set_kv_buffer(
            forward_batch,
            layer,
            loc_info,
            k,
            v,
            k_scale=k_scale,
            v_scale=v_scale,
        )

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        self._external_extend_plan = None
        super().init_forward_metadata(forward_batch)
        if (
            forward_batch.forward_mode.is_decode_or_idle()
            or forward_batch.forward_mode.is_target_verify()
            or forward_batch.forward_mode.is_draft_extend_v2()
            or forward_batch.forward_mode.is_dllm_extend()
        ):
            self._prefix_kv_cache.prepare_key(None)
            return

        metadata = self.forward_metadata
        if metadata is None or metadata.qo_indptr is None:
            self._prefix_kv_cache.prepare_key(None)
            return

        bs = forward_batch.batch_size
        dense_mask, dense_indptr, compact_mask = _resolve_external_mask(
            self, forward_batch, metadata.qo_indptr, bs
        )
        if dense_mask is not None:
            metadata.custom_mask = dense_mask
            metadata.mask_indptr = dense_indptr
            self._prefix_kv_cache.prepare_key(None)
            return
        if compact_mask is None:
            self._prefix_kv_cache.prepare_key(None)
            return

        plan = build_external_extend_plan(
            compact_mask=compact_mask,
            forward_batch=forward_batch,
            bs=bs,
            device=self.device,
            dcp_size=self.dcp_size,
            enable_deterministic=self.enable_deterministic,
            prefix_kv_cache=self._prefix_kv_cache,
            req_to_token_ptr=int(self.req_to_token.data_ptr()),
        )
        self._external_extend_plan = plan
        self._prefix_kv_cache.prepare_key(plan.fa3_prefix_cache_key)
        # Bind the plan on forward_metadata as well so clearing forward_metadata
        # automatically releases any tensor aliases on compact_mask.
        metadata.omni_extend_plan = plan

    def _can_use_dense_fp8_chunked_prefill(self, forward_batch, q, k, v, layer, causal) -> bool:
        metadata = self.forward_metadata
        if (metadata is not None and getattr(metadata, "omni_extend_plan", None) is not None) or self._external_extend_plan is not None:
            return False
        return super()._can_use_dense_fp8_chunked_prefill(
            forward_batch, q, k, v, layer, causal
        )

    def forward_extend(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        layer: "RadixAttention",
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        sinks: Optional[torch.Tensor] = None,
        score_mod=None,
        aux_tensors=None,
    ):
        metadata = self.forward_metadata
        plan = getattr(metadata, "omni_extend_plan", None) if metadata is not None else self._external_extend_plan
        if plan is None or self.dllm_attention is not None:
            return super().forward_extend(
                q,
                k,
                v,
                layer,
                forward_batch,
                save_kv_cache=save_kv_cache,
                sinks=sinks,
                score_mod=score_mod,
                aux_tensors=aux_tensors,
            )

        if self.dcp_size > 1:
            raise NotImplementedError("DCP Triton extend does not support custom masks")
        if (
            forward_batch.mha_one_shot
            and not forward_batch.attn_attend_prefix_cache
            and k is not None
            and k.shape[0] != q.shape[0]
        ):
            raise NotImplementedError("Dense one-shot prefill cannot apply custom masks")

        attn_out = getattr(forward_batch, "_attn_output", None)
        if attn_out is not None:
            o = attn_out
        elif layer.qk_head_dim != layer.v_head_dim:
            o = q.new_empty((q.shape[0], layer.tp_q_head_num * layer.v_head_dim))
        else:
            o = torch.empty_like(q)

        if k is None and v is None:
            pool = self.token_to_kv_pool
            cache_loc = forward_batch.out_cache_loc
            sub_pool = self.kv_layers.route(layer.layer_id).sub_pool
            window_locs = self._window_write_locs()
            if window_locs is not None and sub_pool in window_locs:
                cache_loc = window_locs[sub_pool]
            k_buffer, v_buffer = pool.get_kv_buffer(layer.layer_id)
            k = k_buffer[cache_loc]
            v = v_buffer[cache_loc]
        elif k is None or v is None:
            raise ValueError("Both k and v should be None or not None")
        elif save_kv_cache and not plan.skip_kv_write:
            loc_info = KVWriteLoc.for_batch(
                forward_batch,
                window_locs=self._window_write_locs(),
            )
            if layer.k_scale is None:
                self._set_kv_buffer(forward_batch, layer, loc_info, k, v)
            elif self.use_mla:
                k_scaled = k.clone().div_(layer.k_scale)
                self._set_kv_buffer(forward_batch, layer, loc_info, k_scaled, v)
            else:
                self._set_kv_buffer(
                    forward_batch,
                    layer,
                    loc_info,
                    k.clone(),
                    v.clone(),
                    layer.k_scale,
                    layer.v_scale,
                )

        if layer.sliding_window_size is not None and layer.sliding_window_size > -1:
            bidirectional = layer.attn_type == AttentionType.DECODER_BIDIRECTIONAL
            sliding_window_size = -1 if bidirectional else layer.sliding_window_size
            kv_indptr, kv_indices, _ = self._window_kv_buffers(layer)
        else:
            sliding_window_size = -1
            kv_indptr = self.forward_metadata.kv_indptr
            kv_indices = self.forward_metadata.kv_indices

        k_buf, v_buf = self.token_to_kv_pool.get_kv_buffer(layer.layer_id)
        effective_sinks = sinks if sinks is not None else getattr(layer, "sinks", None)
        return run_external_extend_attention(
            plan=plan,
            q=q,
            k=k,
            v=v,
            o=o,
            k_buffer=k_buf,
            v_buffer=v_buf,
            qo_indptr=self.forward_metadata.qo_indptr,
            kv_indptr=kv_indptr,
            kv_indices=kv_indices,
            max_len_extend=self.forward_metadata.max_extend_len,
            scaling=layer.scaling,
            layer_id=layer.layer_id,
            tp_q_head_num=layer.tp_q_head_num,
            tp_k_head_num=layer.tp_k_head_num,
            tp_v_head_num=layer.tp_v_head_num,
            qk_head_dim=layer.qk_head_dim,
            v_head_dim=layer.v_head_dim,
            logit_cap=layer.logit_cap,
            sliding_window_size=sliding_window_size,
            sinks=effective_sinks,
            xai_temperature_len=layer.xai_temperature_len,
            k_scale=layer.k_scale,
            v_scale=layer.v_scale,
            score_mod=score_mod,
            aux_tensors=aux_tensors,
            prefix_kv_cache=self._prefix_kv_cache,
        )


def create_omni_extend_ascend_backend(model_runner: "ModelRunner"):
    """Build an AscendAttnBackend subclass supporting OmniFlow external extend masks."""
    from sglang.srt.hardware_backend.npu.attention.ascend_backend import (
        AscendAttnBackend,
    )

    class OmniExtendAscendAttentionBackend(AscendAttnBackend):
        supports_external_extend_mask = True

        def __init__(self, runner: "ModelRunner", *args, **kwargs):
            super().__init__(runner, *args, **kwargs)
            self.mask_indptr = None
            self.enable_deterministic = bool(
                getattr(
                    getattr(runner, "server_args", None),
                    "enable_deterministic_inference",
                    False,
                )
            )
            self._prefix_kv_cache = PrefixKVCache()
            self._external_extend_plan: Optional[ExternalExtendPlan] = None
            self._omni_qo_indptr: Optional[torch.Tensor] = None
            self._omni_kv_indptr: Optional[torch.Tensor] = None
            self._omni_kv_indices: Optional[torch.Tensor] = None
            self._omni_max_extend_len: int = 0

        def clear_ephemeral_kv_cache(self) -> None:
            self._external_extend_plan = None
            self._omni_qo_indptr = None
            self._omni_kv_indptr = None
            self._omni_kv_indices = None
            self._omni_max_extend_len = 0
            self._prefix_kv_cache.clear()

        def clear_fa3_prefix_kv_cache(self) -> None:
            self._prefix_kv_cache.clear()

        def invalidate_fa3_prefix_kv_cache(self) -> None:
            self._prefix_kv_cache.notify_kv_write()

        def notify_req_to_token_updated(self) -> None:
            self._prefix_kv_cache.notify_req_to_token_updated()

        def init_forward_metadata(self, forward_batch: ForwardBatch):
            self._external_extend_plan = None
            self._omni_qo_indptr = None
            self._omni_kv_indptr = None
            self._omni_kv_indices = None
            self._omni_max_extend_len = 0
            super().init_forward_metadata(forward_batch)
            block_tables = getattr(self.forward_metadata, "block_tables", None)
            if (
                block_tables is not None
                and block_tables.ndim == 2
                and block_tables.shape[0] > 0
            ):
                seq_cpu = getattr(forward_batch, "seq_lens_cpu", None)
                seq_dev = getattr(forward_batch, "seq_lens", None)
                max_cpu = int(seq_cpu.max().item()) if seq_cpu is not None and seq_cpu.numel() > 0 else 0
                if seq_cpu is not None and seq_cpu.numel() > 0:
                    effective_max = max_cpu
                elif seq_dev is not None and seq_dev.numel() > 0:
                    effective_max = int(seq_dev.cpu().max().item())
                else:
                    effective_max = 0
                need_blocks = max(1, (effective_max + self.page_size - 1) // self.page_size)
                if block_tables.shape[1] < need_blocks:
                    slice_len = min(
                        max(effective_max, 1),
                        int(self.req_to_token_pool.req_to_token.shape[1]),
                    )
                    self.forward_metadata.block_tables = (
                        self.req_to_token_pool.req_to_token[
                            forward_batch.req_pool_indices, :slice_len
                        ][:, :: self.page_size]
                        // self.page_size
                    )
            if (
                forward_batch.forward_mode.is_decode_or_idle()
                or forward_batch.forward_mode.is_target_verify()
                or forward_batch.forward_mode.is_draft_extend_v2()
                or forward_batch.forward_mode.is_dllm_extend()
            ):
                self._prefix_kv_cache.prepare_key(None)
                return

            bs = int(forward_batch.batch_size)
            if bs <= 0 or forward_batch.extend_seq_lens is None:
                self._prefix_kv_cache.prepare_key(None)
                return
            ext_lens = forward_batch.extend_seq_lens.to(device=self.device, dtype=torch.int32)
            qo_indptr = torch.zeros((bs + 1,), dtype=torch.int32, device=self.device)
            qo_indptr[1:] = torch.cumsum(ext_lens, dim=0)
            _dense_mask, _dense_indptr, compact_mask = _resolve_external_mask(
                self, forward_batch, qo_indptr, bs
            )
            if compact_mask is None:
                self._prefix_kv_cache.prepare_key(None)
                return

            if forward_batch.extend_prefix_lens is not None:
                prefix_lens = forward_batch.extend_prefix_lens.to(
                    device=self.device, dtype=torch.int32
                )
            else:
                prefix_lens = torch.zeros((bs,), dtype=torch.int32, device=self.device)
            kv_indptr = torch.zeros((bs + 1,), dtype=torch.int32, device=self.device)
            kv_indptr[1:] = torch.cumsum(prefix_lens, dim=0)

            prefix_lens_cpu = prefix_lens.tolist()
            req_indices_cpu = forward_batch.req_pool_indices.tolist()
            slices = [
                self.req_to_token[int(req_idx), : int(p_len)]
                for req_idx, p_len in zip(req_indices_cpu, prefix_lens_cpu, strict=True)
                if int(p_len) > 0
            ]
            kv_indices = (
                torch.cat(slices, dim=0)
                if slices
                else torch.empty((0,), dtype=torch.int32, device=self.device)
            )

            plan = build_external_extend_plan(
                compact_mask=compact_mask,
                forward_batch=forward_batch,
                bs=bs,
                device=self.device,
                dcp_size=self.dcp_size,
                enable_deterministic=self.enable_deterministic,
                prefix_kv_cache=self._prefix_kv_cache,
                req_to_token_ptr=int(self.req_to_token.data_ptr()),
            )
            self._external_extend_plan = plan
            self._omni_qo_indptr = qo_indptr
            self._omni_kv_indptr = kv_indptr
            self._omni_kv_indices = kv_indices
            self._omni_max_extend_len = int(ext_lens.max().item())
            self._prefix_kv_cache.prepare_key(plan.fa3_prefix_cache_key)

        def forward_extend(
            self,
            q,
            k,
            v,
            layer: "RadixAttention",
            forward_batch: ForwardBatch,
            save_kv_cache: bool = True,
            sinks: Optional[torch.Tensor] = None,
            score_mod=None,
            aux_tensors=None,
            **kwargs,
        ):
            plan = self._external_extend_plan
            if plan is None:
                return super().forward_extend(
                    q,
                    k,
                    v,
                    layer,
                    forward_batch,
                    save_kv_cache=save_kv_cache,
                    sinks=sinks,
                    **kwargs,
                )
            attn_out = getattr(forward_batch, "_attn_output", None)
            if attn_out is not None:
                o = attn_out
            elif layer.qk_head_dim != layer.v_head_dim:
                o = q.new_empty((q.shape[0], layer.tp_q_head_num * layer.v_head_dim))
            else:
                o = torch.empty_like(q)

            if k is None and v is None:
                k_buffer, v_buffer = self.token_to_kv_pool.get_kv_buffer(layer.layer_id)
                k_flat = k_buffer.reshape(-1, k_buffer.shape[-2], k_buffer.shape[-1])
                v_flat = v_buffer.reshape(-1, v_buffer.shape[-2], v_buffer.shape[-1])
                cache_loc = forward_batch.out_cache_loc.to(torch.long)
                k = k_flat.index_select(0, cache_loc)
                v = v_flat.index_select(0, cache_loc)
            elif k is None or v is None:
                raise ValueError("Both k and v should be None or not None")
            elif save_kv_cache and not plan.skip_kv_write:
                self._prefix_kv_cache.notify_kv_write()
                self.token_to_kv_pool.set_kv_buffer(
                    layer, forward_batch.out_cache_loc, k, v
                )

            k_buf, v_buf = self.token_to_kv_pool.get_kv_buffer(layer.layer_id)
            effective_sinks = sinks if sinks is not None else getattr(layer, "sinks", None)
            return run_external_extend_attention(
                plan=plan,
                q=q,
                k=k,
                v=v,
                o=o,
                k_buffer=k_buf,
                v_buffer=v_buf,
                qo_indptr=self._omni_qo_indptr,
                kv_indptr=self._omni_kv_indptr,
                kv_indices=self._omni_kv_indices,
                max_len_extend=self._omni_max_extend_len,
                scaling=layer.scaling,
                layer_id=layer.layer_id,
                tp_q_head_num=layer.tp_q_head_num,
                tp_k_head_num=layer.tp_k_head_num,
                tp_v_head_num=layer.tp_v_head_num,
                qk_head_dim=layer.qk_head_dim,
                v_head_dim=layer.v_head_dim,
                logit_cap=layer.logit_cap,
                sliding_window_size=-1,
                sinks=effective_sinks,
                xai_temperature_len=layer.xai_temperature_len,
                k_scale=layer.k_scale,
                v_scale=layer.v_scale,
                score_mod=score_mod,
                aux_tensors=aux_tensors,
                prefix_kv_cache=self._prefix_kv_cache,
            )

    return OmniExtendAscendAttentionBackend(model_runner)


def create_sglang_extend_attention_backend(model_runner: "ModelRunner", *, device_type: str | None = None):
    """Resolve the device-appropriate OmniFlow external-extend attention backend."""
    from omni_flow.compute_flow.utils.device import (
        default_accelerator_type,
        get_device_backend,
    )

    resolved = str(
        device_type or getattr(model_runner, "device", "") or default_accelerator_type() or "cuda"
    ).split(":", 1)[0].strip().lower()
    if get_device_backend(resolved).default_llm_attention_backend("sglang") == "ascend":
        return create_omni_extend_ascend_backend(model_runner)
    return OmniExtendAttentionBackend(model_runner)


def resolve_sglang_mha_kv_pool_cls(device_type: str | None = None):
    """Resolve the device-appropriate SGLang MHA KV pool class."""
    from omni_flow.compute_flow.utils.device import (
        default_accelerator_type,
        get_device_backend,
    )

    resolved = str(device_type or default_accelerator_type() or "cuda").split(":", 1)[0].strip().lower()
    if get_device_backend(resolved).default_llm_attention_backend("sglang") == "ascend":
        from sglang.srt.hardware_backend.npu.memory_pool_npu import NPUMHATokenToKVPool
        return NPUMHATokenToKVPool
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
    return MHATokenToKVPool


__all__ = (
    "OmniExtendAttentionBackend",
    "create_omni_extend_ascend_backend",
    "create_sglang_extend_attention_backend",
    "resolve_sglang_mha_kv_pool_cls",
)
