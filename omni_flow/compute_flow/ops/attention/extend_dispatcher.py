# SPDX-License-Identifier: Apache-2.0
"""Unified external extend-attention dispatcher (FA3 full/segmented + compact Triton fallback)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import torch

from .compact_triton import compact_extend_attention_fwd
from .segment_plan import (
    EXTEND_BLOCK_SPANS_CPU_KEY,
    FA3SegmentSpec,
    PrefixKVCache,
    build_fa3_spans_from_block_ids,
    build_fa3_spans_from_cpu_metadata,
    build_fa3_spans_from_route_mask,
    fa3_prefix_kv_cache_enabled,
    pack_fa3_segment_spec,
)
from .varlen_kv_pack import pack_varlen_prefix_extend_kv

_FA3_VARLEN_FUNC = None
_FA3_SUPPORTED = False
if torch.cuda.is_available() and torch.version.hip is None:
    try:
        try:
            from sglang.kernels.ops.attention.flash_attention import (
                flash_attn_varlen_func as _sgl_fa3_varlen_func,
            )
            from sglang.kernels.ops.attention.flash_attention_v3 import (
                _is_fa3_supported as _sgl_is_fa3_supported,
            )
        except ImportError:
            from sgl_kernel.flash_attn import (
                flash_attn_varlen_func as _sgl_fa3_varlen_func,
                is_fa3_supported as _sgl_is_fa3_supported,
            )
        if _sgl_is_fa3_supported():
            _FA3_VARLEN_FUNC = _sgl_fa3_varlen_func
            _FA3_SUPPORTED = True
    except Exception:
        pass


def is_fa3_extend_supported() -> bool:
    return bool(_FA3_SUPPORTED and _FA3_VARLEN_FUNC is not None)


@dataclass(frozen=True, slots=True)
class ExternalExtendPlan:
    """Precomputed per-batch execution plan for custom/compact extend attention."""

    compact_mask: Any
    mode: str  # "fa3_full" | "fa3_segmented" | "compact_triton"
    skip_kv_write: bool = False
    deterministic: bool = False
    fa3_cu_seqlens_q: Optional[torch.Tensor] = None
    fa3_cu_seqlens_k: Optional[torch.Tensor] = None
    fa3_max_seqlen_q: int = 0
    fa3_max_seqlen_k: int = 0
    fa3_total_prefix: int = 0
    fa3_total_k: int = 0
    fa3_full_spec: Optional[FA3SegmentSpec] = None
    fa3_causal_spec: Optional[FA3SegmentSpec] = None
    fa3_prefix_cache_key: Optional[tuple] = None


def build_external_extend_plan(
    *,
    compact_mask: Any,
    forward_batch: Any,
    bs: int,
    device: torch.device | str,
    dcp_size: int = 1,
    enable_deterministic: bool = False,
    prefix_kv_cache: Optional[PrefixKVCache] = None,
    req_to_token_ptr: int = 0,
    min_segmented_seq_len: int = 512,
) -> ExternalExtendPlan:
    """Build the fastest mathematically equivalent extend execution plan for ``compact_mask``."""
    rc_input = getattr(forward_batch, "request_cache_input", None) or {}
    skip_kv_write = bool(rc_input.get("skip_kv_cache_write", False))

    q_lens_raw = getattr(forward_batch, "extend_seq_lens_cpu", None)
    p_lens_raw = getattr(forward_batch, "extend_prefix_lens_cpu", None)
    can_try_fa3 = (
        is_fa3_extend_supported()
        and dcp_size == 1
        and not enable_deterministic
        and q_lens_raw is not None
        and p_lens_raw is not None
        and bs > 0
    )

    if can_try_fa3:
        q_lens_cpu = [int(x) for x in q_lens_raw]
        p_lens_cpu = [int(x) for x in p_lens_raw]
        if len(q_lens_cpu) == bs and len(p_lens_cpu) == bs:
            if getattr(compact_mask, "full_attention", False):
                cu_q = [0]
                cu_k = [0]
                max_q = 0
                max_k = 0
                for p_len, q_len in zip(p_lens_cpu, q_lens_cpu, strict=True):
                    k_len = p_len + q_len
                    cu_q.append(cu_q[-1] + q_len)
                    cu_k.append(cu_k[-1] + k_len)
                    if q_len > max_q:
                        max_q = q_len
                    if k_len > max_k:
                        max_k = k_len
                total_prefix = sum(p_lens_cpu)
                total_k = cu_k[-1]
                prefix_cache_key = None
                prefix_cache_id = rc_input.get("fa3_prefix_cache_id")
                req_pool_cpu = getattr(forward_batch, "req_pool_indices_cpu", None)
                if (
                    skip_kv_write
                    and total_prefix > 0
                    and isinstance(prefix_cache_id, str)
                    and prefix_cache_id
                    and req_pool_cpu is not None
                    and prefix_kv_cache is not None
                    and fa3_prefix_kv_cache_enabled()
                ):
                    req_pool_key = tuple(
                        int(x)
                        for x in (
                            req_pool_cpu.tolist()
                            if hasattr(req_pool_cpu, "tolist")
                            else req_pool_cpu
                        )
                    )
                    if len(req_pool_key) == bs:
                        prefix_cache_key = (
                            prefix_cache_id,
                            req_pool_key,
                            tuple(p_lens_cpu),
                            tuple(q_lens_cpu),
                            int(total_k),
                            int(prefix_kv_cache.kv_write_epoch),
                            int(prefix_kv_cache.req_to_token_epoch),
                            int(req_to_token_ptr),
                        )
                return ExternalExtendPlan(
                    compact_mask=compact_mask,
                    mode="fa3_full",
                    skip_kv_write=skip_kv_write,
                    fa3_cu_seqlens_q=torch.tensor(cu_q, dtype=torch.int32, device=device),
                    fa3_cu_seqlens_k=torch.tensor(cu_k, dtype=torch.int32, device=device),
                    fa3_max_seqlen_q=max_q,
                    fa3_max_seqlen_k=max_k,
                    fa3_total_prefix=total_prefix,
                    fa3_total_k=total_k,
                    fa3_prefix_cache_key=prefix_cache_key,
                )

            # Segmented FA3 split: valid for block_ids-only or single-run route_mask-only masks
            # without noise_block_ids / pad_mask restrictions.
            has_block_ids = getattr(compact_mask, "block_ids", None) is not None
            has_route_mask = getattr(compact_mask, "route_mask", None) is not None
            has_noise = getattr(compact_mask, "noise_block_ids", None) is not None
            has_pad = getattr(compact_mask, "pad_mask", None) is not None
            if (not has_noise) and (not has_pad) and max(q_lens_cpu) >= min_segmented_seq_len:
                parsed = None
                if has_block_ids and not has_route_mask:
                    block_ids = compact_mask.block_ids
                    parsed = build_fa3_spans_from_cpu_metadata(
                        rc_input.get(EXTEND_BLOCK_SPANS_CPU_KEY),
                        q_lens_cpu,
                        p_lens_cpu,
                        int(block_ids.data_ptr()),
                    )
                    if parsed is None:
                        parsed = build_fa3_spans_from_block_ids(block_ids, q_lens_cpu, p_lens_cpu)
                elif has_route_mask and not has_block_ids:
                    parsed = build_fa3_spans_from_route_mask(
                        compact_mask.route_mask, q_lens_cpu, p_lens_cpu
                    )
                if parsed is not None:
                    full_spans, causal_spans, cu_q_all, cu_k_all, max_k_all = parsed
                    if (len(full_spans) + len(causal_spans)) <= 64:
                        return ExternalExtendPlan(
                            compact_mask=compact_mask,
                            mode="fa3_segmented",
                            skip_kv_write=skip_kv_write,
                            fa3_cu_seqlens_q=torch.tensor(cu_q_all, dtype=torch.int32, device=device),
                            fa3_cu_seqlens_k=torch.tensor(cu_k_all, dtype=torch.int32, device=device),
                            fa3_max_seqlen_q=max(q_lens_cpu),
                            fa3_max_seqlen_k=max_k_all,
                            fa3_total_prefix=sum(p_lens_cpu),
                            fa3_total_k=cu_k_all[-1],
                            fa3_full_spec=pack_fa3_segment_spec(full_spans, device),
                            fa3_causal_spec=pack_fa3_segment_spec(causal_spans, device),
                        )

    return ExternalExtendPlan(
        compact_mask=compact_mask,
        mode="compact_triton",
        skip_kv_write=skip_kv_write,
        deterministic=enable_deterministic,
    )


def _fa3_layer_eligible(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    qk_head_dim: int,
    v_head_dim: int,
    logit_cap: float,
    sliding_window_size: Optional[int],
    sinks: Any,
    xai_temperature_len: Optional[int],
    k_scale: Any,
    v_scale: Any,
    score_mod: Any,
    aux_tensors: Any,
) -> bool:
    return (
        _FA3_VARLEN_FUNC is not None
        and score_mod is None
        and aux_tensors is None
        and q.dtype in (torch.bfloat16, torch.float16)
        and k.dtype == q.dtype
        and v.dtype == q.dtype
        and qk_head_dim == v_head_dim
        and logit_cap <= 0
        and (sliding_window_size is None or sliding_window_size <= 0)
        and sinks is None
        and (xai_temperature_len is None or xai_temperature_len <= 0)
        and k_scale is None
        and v_scale is None
    )


def run_external_extend_attention(
    *,
    plan: ExternalExtendPlan,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o: torch.Tensor,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    max_len_extend: int,
    scaling: float,
    layer_id: int,
    tp_q_head_num: int,
    tp_k_head_num: int,
    tp_v_head_num: int,
    qk_head_dim: int,
    v_head_dim: int,
    logit_cap: float = 0.0,
    sliding_window_size: Optional[int] = None,
    sinks: Any = None,
    xai_temperature_len: Optional[int] = None,
    k_scale: Any = None,
    v_scale: Any = None,
    score_mod: Any = None,
    aux_tensors: Any = None,
    prefix_kv_cache: Optional[PrefixKVCache] = None,
) -> torch.Tensor:
    """Execute the precomputed external extend-attention plan into ``o``."""
    q_3d = q.view(-1, tp_q_head_num, qk_head_dim)
    k_3d = k.view(-1, tp_k_head_num, qk_head_dim)
    v_3d = v.view(-1, tp_v_head_num, v_head_dim)
    o_3d = o.view(-1, tp_q_head_num, v_head_dim)

    fa3_ok = plan.mode in ("fa3_full", "fa3_segmented") and _fa3_layer_eligible(
        q_3d,
        k_3d,
        v_3d,
        qk_head_dim=qk_head_dim,
        v_head_dim=v_head_dim,
        logit_cap=logit_cap,
        sliding_window_size=sliding_window_size,
        sinks=sinks,
        xai_temperature_len=xai_temperature_len,
        k_scale=k_scale,
        v_scale=v_scale,
        score_mod=score_mod,
        aux_tensors=aux_tensors,
    )

    if fa3_ok and plan.mode == "fa3_full":
        if plan.fa3_total_prefix > 0:
            if plan.skip_kv_write and plan.fa3_prefix_cache_key is not None and prefix_kv_cache is not None:
                k_varlen, v_varlen = prefix_kv_cache.get_or_pack(
                    layer_id=layer_id,
                    cache_key=plan.fa3_prefix_cache_key,
                    k_buf=k_buffer,
                    v_buf=v_buffer,
                    k_3d=k_3d,
                    v_3d=v_3d,
                    kv_indices=kv_indices,
                    kv_indptr=kv_indptr,
                    cu_seqlens_q=plan.fa3_cu_seqlens_q,
                    cu_seqlens_k=plan.fa3_cu_seqlens_k,
                    total_k=plan.fa3_total_k,
                    max_seqlen_q=plan.fa3_max_seqlen_q,
                    max_seqlen_k=plan.fa3_max_seqlen_k,
                )
            else:
                k_varlen, v_varlen = pack_varlen_prefix_extend_kv(
                    k_buffer,
                    v_buffer,
                    k_3d,
                    v_3d,
                    kv_indices,
                    plan.fa3_cu_seqlens_q,
                    kv_indptr,
                    plan.fa3_cu_seqlens_k,
                    plan.fa3_total_k,
                    plan.fa3_max_seqlen_k,
                )
        else:
            k_varlen = k_3d if k_3d.stride(-1) == 1 else k_3d.contiguous()
            v_varlen = v_3d if v_3d.stride(-1) == 1 else v_3d.contiguous()
        _FA3_VARLEN_FUNC(
            q_3d if q_3d.stride(-1) == 1 else q_3d.contiguous(),
            k_varlen,
            v_varlen,
            plan.fa3_cu_seqlens_q,
            plan.fa3_cu_seqlens_k,
            plan.fa3_max_seqlen_q,
            plan.fa3_max_seqlen_k,
            softmax_scale=scaling,
            causal=False,
            ver=3,
            out=o_3d,
        )
        return o

    if fa3_ok and plan.mode == "fa3_segmented":
        if plan.fa3_total_prefix > 0:
            k_varlen, v_varlen = pack_varlen_prefix_extend_kv(
                k_buffer,
                v_buffer,
                k_3d,
                v_3d,
                kv_indices,
                plan.fa3_cu_seqlens_q,
                kv_indptr,
                plan.fa3_cu_seqlens_k,
                plan.fa3_total_k,
                plan.fa3_max_seqlen_k,
            )
        else:
            k_varlen = k_3d if k_3d.stride(-1) == 1 else k_3d.contiguous()
            v_varlen = v_3d if v_3d.stride(-1) == 1 else v_3d.contiguous()
        q_contig = q_3d if q_3d.stride(-1) == 1 else q_3d.contiguous()
        for spec, is_causal_seg in ((plan.fa3_full_spec, False), (plan.fa3_causal_spec, True)):
            if spec is None:
                continue
            q_sub = (
                q_contig[spec.q_slice[0] : spec.q_slice[1]]
                if spec.q_slice is not None
                else q_contig.index_select(0, spec.q_idx)
            )
            k_sub = (
                k_varlen[spec.k_slice[0] : spec.k_slice[1]]
                if spec.k_slice is not None
                else k_varlen.index_select(0, spec.k_idx)
            )
            v_sub = (
                v_varlen[spec.k_slice[0] : spec.k_slice[1]]
                if spec.k_slice is not None
                else v_varlen.index_select(0, spec.k_idx)
            )
            if spec.q_slice is not None:
                _FA3_VARLEN_FUNC(
                    q_sub,
                    k_sub,
                    v_sub,
                    spec.cu_seqlens_q,
                    spec.cu_seqlens_k,
                    spec.max_seqlen_q,
                    spec.max_seqlen_k,
                    softmax_scale=scaling,
                    causal=is_causal_seg,
                    ver=3,
                    out=o_3d[spec.q_slice[0] : spec.q_slice[1]],
                )
            else:
                o_sub = _FA3_VARLEN_FUNC(
                    q_sub,
                    k_sub,
                    v_sub,
                    spec.cu_seqlens_q,
                    spec.cu_seqlens_k,
                    spec.max_seqlen_q,
                    spec.max_seqlen_k,
                    softmax_scale=scaling,
                    causal=is_causal_seg,
                    ver=3,
                )
                o_3d.index_copy_(0, spec.q_idx, o_sub)
        return o

    if score_mod is not None or aux_tensors is not None or sinks is not None:
        raise NotImplementedError(
            "compact extend attention fallback does not support score_mod/aux_tensors/sinks"
        )
    if sliding_window_size is not None and sliding_window_size > 0:
        raise NotImplementedError(
            "compact extend attention fallback does not support sliding_window_size > 0"
        )
    compact_extend_attention_fwd(
        q_3d,
        k_3d,
        v_3d,
        o_3d,
        k_buffer,
        v_buffer,
        qo_indptr,
        kv_indptr,
        kv_indices,
        plan.compact_mask,
        max_len_extend=max_len_extend,
        sm_scale=scaling,
        logit_cap=logit_cap,
        deterministic=plan.deterministic,
    )
    return o


__all__ = (
    "ExternalExtendPlan",
    "build_external_extend_plan",
    "is_fa3_extend_supported",
    "run_external_extend_attention",
)
