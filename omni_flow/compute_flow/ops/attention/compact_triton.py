# SPDX-License-Identifier: Apache-2.0
"""Standalone O(E) compact-mask extend attention Triton fallback owned by OmniFlow.

Used only when an extend batch carries restrictive compact metadata
(``noise_block_ids`` / ``pad_mask`` / non-splittable masks), deterministic
inference is requested, or the GPU lacks Hopper FA3 support. Keeping this
kernel inside ``omni_flow.compute_flow.ops`` removes all ``USE_COMPACT_MASK``
intrusions from SGLang's ``extend_attention.py``.
"""

from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

from omni_flow.compute_flow.ops.registry import (
    register_op_backend,
    resolve_op_backend,
)

_triton_jit = triton.jit if triton is not None else (lambda fn: None)

@_triton_jit
def _tanh(x):
    return 2.0 * tl.sigmoid(2.0 * x) - 1.0


@_triton_jit
def _compact_extend_attention_kernel(
    Q_Extend,
    K_Extend,
    V_Extend,
    O_Extend,
    K_Buffer,
    V_Buffer,
    qo_indptr,
    kv_indptr,
    kv_indices,
    block_ids_ptr,
    route_mask_ptr,
    noise_block_ids_ptr,
    pad_mask_ptr,
    sm_scale,
    stride_qbs,
    stride_qh,
    stride_kbs,
    stride_kh,
    stride_vbs,
    stride_vh,
    stride_obs,
    stride_oh,
    stride_buf_kbs,
    stride_buf_kh,
    stride_buf_vbs,
    stride_buf_vh,
    kv_group_num: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    Lq: tl.constexpr,
    Lv: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    FULL_ATTENTION: tl.constexpr,
    HAS_BLOCK_IDS: tl.constexpr,
    HAS_ROUTE_MASK: tl.constexpr,
    HAS_NOISE_BLOCK_IDS: tl.constexpr,
    HAS_PAD_MASK: tl.constexpr,
    HAS_LOGIT_CAP: tl.constexpr,
    LOGIT_CAP: tl.constexpr,
    USE_EXP2: tl.constexpr,
):
    seq_id = tl.program_id(0)
    head_id = tl.program_id(1)
    block_m_id = tl.program_id(2)
    kv_head_id = head_id // kv_group_num

    q_start = tl.load(qo_indptr + seq_id)
    q_end = tl.load(qo_indptr + seq_id + 1)
    extend_len = q_end - q_start

    p_start = tl.load(kv_indptr + seq_id)
    p_end = tl.load(kv_indptr + seq_id + 1)
    prefix_len = p_end - p_start

    offs_m = block_m_id * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < extend_len
    if block_m_id * BLOCK_M >= extend_len:
        return

    offs_dq = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    mask_dq = offs_dq < Lq
    mask_dv = offs_dv < Lv

    q_rows = (q_start + offs_m).to(tl.int64)
    q = tl.load(
        Q_Extend + q_rows[:, None] * stride_qbs + head_id * stride_qh + offs_dq[None, :],
        mask=mask_m[:, None] & mask_dq[None, :],
        other=0.0,
    )

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_DV], dtype=tl.float32)

    log2e = 1.4426950408889634
    qk_scale = sm_scale * log2e if USE_EXP2 else sm_scale
    offs_n = tl.arange(0, BLOCK_N)

    # Stage 1: paged prefix KV (always visible to all extend queries)
    for start_n in range(0, prefix_len, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        cur_n = start_n + offs_n
        mask_n = cur_n < prefix_len
        slots = tl.load(kv_indices + p_start + cur_n, mask=mask_n, other=0).to(tl.int64)
        k = tl.load(
            K_Buffer + slots[:, None] * stride_buf_kbs + kv_head_id * stride_buf_kh + offs_dq[None, :],
            mask=mask_n[:, None] & mask_dq[None, :],
            other=0.0,
        )
        v = tl.load(
            V_Buffer + slots[:, None] * stride_buf_vbs + kv_head_id * stride_buf_vh + offs_dv[None, :],
            mask=mask_n[:, None] & mask_dv[None, :],
            other=0.0,
        )
        qk = tl.dot(q, tl.trans(k))
        if HAS_LOGIT_CAP:
            qk = LOGIT_CAP * _tanh((qk * sm_scale) / LOGIT_CAP)
            if USE_EXP2:
                qk = qk * log2e
        else:
            qk = qk * qk_scale
        qk = tl.where(mask_m[:, None] & mask_n[None, :], qk, float("-inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        if USE_EXP2:
            p = tl.math.exp2(qk - m_ij[:, None])
            alpha = tl.math.exp2(m_i - m_ij)
        else:
            p = tl.exp(qk - m_ij[:, None])
            alpha = tl.exp(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_ij

    # Stage 2: extend KV with O(E) compact predicates (or full attention)
    q_meta = q_rows[:, None]
    if not FULL_ATTENTION:
        if HAS_BLOCK_IDS:
            q_block = tl.load(block_ids_ptr + q_meta, mask=mask_m[:, None], other=-1)
        if HAS_ROUTE_MASK:
            q_route = tl.load(route_mask_ptr + q_meta, mask=mask_m[:, None], other=0) != 0
        if HAS_NOISE_BLOCK_IDS:
            q_noise = tl.load(noise_block_ids_ptr + q_meta, mask=mask_m[:, None], other=-1)
        if HAS_PAD_MASK:
            q_valid = tl.load(pad_mask_ptr + q_meta, mask=mask_m[:, None], other=0) != 0

    for start_n in range(0, extend_len, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        cur_n = start_n + offs_n
        mask_n = cur_n < extend_len
        final_mask = mask_m[:, None] & mask_n[None, :]
        if not FULL_ATTENTION:
            allowed = offs_m[:, None] >= cur_n[None, :]
            k_meta = (q_start + cur_n)[None, :].to(tl.int64)
            if HAS_BLOCK_IDS:
                k_block = tl.load(block_ids_ptr + k_meta, mask=mask_n[None, :], other=-2)
                allowed |= (q_block == k_block) & (q_block >= 0)
            if HAS_ROUTE_MASK:
                k_route = tl.load(route_mask_ptr + k_meta, mask=mask_n[None, :], other=0) != 0
                allowed |= q_route & k_route
            if HAS_NOISE_BLOCK_IDS:
                k_noise = tl.load(noise_block_ids_ptr + k_meta, mask=mask_n[None, :], other=-1)
                allowed &= (k_noise < 0) | (q_noise == k_noise)
            if HAS_PAD_MASK:
                k_valid = tl.load(pad_mask_ptr + k_meta, mask=mask_n[None, :], other=0) != 0
                allowed &= q_valid & k_valid
            final_mask &= allowed

        skip_tile = tl.max(tl.max(final_mask.to(tl.int32), axis=1), axis=0) == 0
        if not skip_tile:
            k_rows = (q_start + cur_n).to(tl.int64)
            k = tl.load(
                K_Extend + k_rows[:, None] * stride_kbs + kv_head_id * stride_kh + offs_dq[None, :],
                mask=mask_n[:, None] & mask_dq[None, :],
                other=0.0,
            )
            v = tl.load(
                V_Extend + k_rows[:, None] * stride_vbs + kv_head_id * stride_vh + offs_dv[None, :],
                mask=mask_n[:, None] & mask_dv[None, :],
                other=0.0,
            )
            qk = tl.dot(q, tl.trans(k))
            if HAS_LOGIT_CAP:
                qk = LOGIT_CAP * _tanh((qk * sm_scale) / LOGIT_CAP)
                if USE_EXP2:
                    qk = qk * log2e
            else:
                qk = qk * qk_scale
            qk = tl.where(final_mask, qk, float("-inf"))

            tile_max = tl.max(qk, axis=1)
            m_ij = tl.maximum(m_i, tile_max)
            # Guard all-masked query rows (e.g. pad_mask == False and prefix_len == 0)
            # so (-inf) - (-inf) never produces NaN.
            safe_m_ij = tl.where(m_ij == float("-inf"), 0.0, m_ij)
            safe_m_i = tl.where(m_i == float("-inf"), 0.0, m_i)
            has_prev = m_i != float("-inf")
            if USE_EXP2:
                p = tl.where(final_mask, tl.math.exp2(qk - safe_m_ij[:, None]), 0.0)
                alpha = tl.where(has_prev, tl.math.exp2(safe_m_i - safe_m_ij), 0.0)
            else:
                p = tl.where(final_mask, tl.exp(qk - safe_m_ij[:, None]), 0.0)
                alpha = tl.where(has_prev, tl.exp(safe_m_i - safe_m_ij), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_ij

    safe_l = tl.where(l_i > 0.0, l_i, 1.0)
    out = acc / safe_l[:, None]
    tl.store(
        O_Extend + q_rows[:, None] * stride_obs + head_id * stride_oh + offs_dv[None, :],
        out.to(O_Extend.dtype.element_ty),
        mask=mask_m[:, None] & mask_dv[None, :],
    )


@_triton_jit
def _compact_extend_attention_unified_kernel(
    Q_Extend,
    K_Extend,
    V_Extend,
    O_Extend,
    K_Buffer,
    V_Buffer,
    qo_indptr,
    kv_indptr,
    kv_indices,
    block_ids_ptr,
    route_mask_ptr,
    noise_block_ids_ptr,
    pad_mask_ptr,
    sm_scale,
    stride_qbs,
    stride_qh,
    stride_kbs,
    stride_kh,
    stride_vbs,
    stride_vh,
    stride_obs,
    stride_oh,
    stride_buf_kbs,
    stride_buf_kh,
    stride_buf_vbs,
    stride_buf_vh,
    kv_group_num: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    Lq: tl.constexpr,
    Lv: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    FULL_ATTENTION: tl.constexpr,
    HAS_BLOCK_IDS: tl.constexpr,
    HAS_ROUTE_MASK: tl.constexpr,
    HAS_NOISE_BLOCK_IDS: tl.constexpr,
    HAS_PAD_MASK: tl.constexpr,
    HAS_LOGIT_CAP: tl.constexpr,
    LOGIT_CAP: tl.constexpr,
    USE_EXP2: tl.constexpr,
):
    seq_id = tl.program_id(0)
    head_id = tl.program_id(1)
    block_m_id = tl.program_id(2)
    kv_head_id = head_id // kv_group_num

    q_start = tl.load(qo_indptr + seq_id)
    q_end = tl.load(qo_indptr + seq_id + 1)
    extend_len = q_end - q_start

    p_start = tl.load(kv_indptr + seq_id)
    p_end = tl.load(kv_indptr + seq_id + 1)
    prefix_len = p_end - p_start
    total_len = prefix_len + extend_len

    offs_m = block_m_id * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < extend_len
    if block_m_id * BLOCK_M >= extend_len:
        return

    offs_dq = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    mask_dq = offs_dq < Lq
    mask_dv = offs_dv < Lv

    q_rows = (q_start + offs_m).to(tl.int64)
    q = tl.load(
        Q_Extend + q_rows[:, None] * stride_qbs + head_id * stride_qh + offs_dq[None, :],
        mask=mask_m[:, None] & mask_dq[None, :],
        other=0.0,
    )

    q_meta = q_rows[:, None]
    if not FULL_ATTENTION:
        if HAS_BLOCK_IDS:
            q_block = tl.load(block_ids_ptr + q_meta, mask=mask_m[:, None], other=-1)
        if HAS_ROUTE_MASK:
            q_route = tl.load(route_mask_ptr + q_meta, mask=mask_m[:, None], other=0) != 0
        if HAS_NOISE_BLOCK_IDS:
            q_noise = tl.load(noise_block_ids_ptr + q_meta, mask=mask_m[:, None], other=-1)
        if HAS_PAD_MASK:
            q_valid = tl.load(pad_mask_ptr + q_meta, mask=mask_m[:, None], other=0) != 0

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_DV], dtype=tl.float32)

    log2e = 1.4426950408889634
    qk_scale = sm_scale * log2e if USE_EXP2 else sm_scale
    offs_n = tl.arange(0, BLOCK_N)

    for start_n in range(0, total_len, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        cur_n = start_n + offs_n
        mask_n = cur_n < total_len
        is_prefix = cur_n < prefix_len
        is_extend = (cur_n >= prefix_len) & mask_n
        ext_n = tl.where(is_extend, cur_n - prefix_len, 0)

        if FULL_ATTENTION:
            final_mask = mask_m[:, None] & mask_n[None, :]
        else:
            ext_allowed = offs_m[:, None] >= ext_n[None, :]
            k_meta = (q_start + ext_n)[None, :].to(tl.int64)
            if HAS_BLOCK_IDS:
                k_block = tl.load(block_ids_ptr + k_meta, mask=is_extend[None, :], other=-2)
                ext_allowed |= (q_block == k_block) & (q_block >= 0)
            if HAS_ROUTE_MASK:
                k_route = tl.load(route_mask_ptr + k_meta, mask=is_extend[None, :], other=0) != 0
                ext_allowed |= q_route & k_route
            if HAS_NOISE_BLOCK_IDS:
                k_noise = tl.load(noise_block_ids_ptr + k_meta, mask=is_extend[None, :], other=-1)
                ext_allowed &= (k_noise < 0) | (q_noise == k_noise)
            if HAS_PAD_MASK:
                k_valid = tl.load(pad_mask_ptr + k_meta, mask=is_extend[None, :], other=0) != 0
                ext_allowed &= q_valid & k_valid
            final_mask = mask_m[:, None] & (is_prefix[None, :] | (is_extend[None, :] & ext_allowed))

        skip_tile = tl.max(tl.max(final_mask.to(tl.int32), axis=1), axis=0) == 0
        if not skip_tile:
            if start_n + BLOCK_N <= prefix_len:
                slots = tl.load(kv_indices + p_start + cur_n, mask=is_prefix, other=0).to(tl.int64)
                k = tl.load(
                    K_Buffer + slots[:, None] * stride_buf_kbs + kv_head_id * stride_buf_kh + offs_dq[None, :],
                    mask=is_prefix[:, None] & mask_dq[None, :],
                    other=0.0,
                )
                v = tl.load(
                    V_Buffer + slots[:, None] * stride_buf_vbs + kv_head_id * stride_buf_vh + offs_dv[None, :],
                    mask=is_prefix[:, None] & mask_dv[None, :],
                    other=0.0,
                )
            elif start_n >= prefix_len:
                k_rows = (q_start + ext_n).to(tl.int64)
                k = tl.load(
                    K_Extend + k_rows[:, None] * stride_kbs + kv_head_id * stride_kh + offs_dq[None, :],
                    mask=is_extend[:, None] & mask_dq[None, :],
                    other=0.0,
                )
                v = tl.load(
                    V_Extend + k_rows[:, None] * stride_vbs + kv_head_id * stride_vh + offs_dv[None, :],
                    mask=is_extend[:, None] & mask_dv[None, :],
                    other=0.0,
                )
            else:
                slots = tl.load(kv_indices + p_start + cur_n, mask=is_prefix, other=0).to(tl.int64)
                k_pref = tl.load(
                    K_Buffer + slots[:, None] * stride_buf_kbs + kv_head_id * stride_buf_kh + offs_dq[None, :],
                    mask=is_prefix[:, None] & mask_dq[None, :],
                    other=0.0,
                )
                v_pref = tl.load(
                    V_Buffer + slots[:, None] * stride_buf_vbs + kv_head_id * stride_buf_vh + offs_dv[None, :],
                    mask=is_prefix[:, None] & mask_dv[None, :],
                    other=0.0,
                )
                k_rows = (q_start + ext_n).to(tl.int64)
                k_ext = tl.load(
                    K_Extend + k_rows[:, None] * stride_kbs + kv_head_id * stride_kh + offs_dq[None, :],
                    mask=is_extend[:, None] & mask_dq[None, :],
                    other=0.0,
                )
                v_ext = tl.load(
                    V_Extend + k_rows[:, None] * stride_vbs + kv_head_id * stride_vh + offs_dv[None, :],
                    mask=is_extend[:, None] & mask_dv[None, :],
                    other=0.0,
                )
                k = tl.where(is_prefix[:, None], k_pref, k_ext)
                v = tl.where(is_prefix[:, None], v_pref, v_ext)

            qk = tl.dot(q, tl.trans(k))
            if HAS_LOGIT_CAP:
                qk = LOGIT_CAP * _tanh((qk * sm_scale) / LOGIT_CAP)
                if USE_EXP2:
                    qk = qk * log2e
            else:
                qk = qk * qk_scale
            qk = tl.where(final_mask, qk, float("-inf"))

            tile_max = tl.max(qk, axis=1)
            m_ij = tl.maximum(m_i, tile_max)
            safe_m_ij = tl.where(m_ij == float("-inf"), 0.0, m_ij)
            safe_m_i = tl.where(m_i == float("-inf"), 0.0, m_i)
            has_prev = m_i != float("-inf")
            if USE_EXP2:
                p = tl.where(final_mask, tl.math.exp2(qk - safe_m_ij[:, None]), 0.0)
                alpha = tl.where(has_prev, tl.math.exp2(safe_m_i - safe_m_ij), 0.0)
            else:
                p = tl.where(final_mask, tl.exp(qk - safe_m_ij[:, None]), 0.0)
                alpha = tl.where(has_prev, tl.exp(safe_m_i - safe_m_ij), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_ij

    safe_l = tl.where(l_i > 0.0, l_i, 1.0)
    out = acc / safe_l[:, None]
    tl.store(
        O_Extend + q_rows[:, None] * stride_obs + head_id * stride_oh + offs_dv[None, :],
        out.to(O_Extend.dtype.element_ty),
        mask=mask_m[:, None] & mask_dv[None, :],
    )


def _compact_extend_attention_sdpa(
    q_extend: torch.Tensor,
    k_extend: torch.Tensor,
    v_extend: torch.Tensor,
    o_extend: torch.Tensor,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    compact_mask: Any,
    sm_scale: float,
    logit_cap: float = 0.0,
) -> torch.Tensor:
    """Exact PyTorch SDPA implementation of CompactAttentionMask extend attention for NPU."""
    batch_size = int(qo_indptr.shape[0]) - 1
    num_heads = int(q_extend.shape[1])
    kv_heads = int(k_extend.shape[1])
    kv_group_num = num_heads // kv_heads
    k_flat = k_buffer.reshape(-1, k_buffer.shape[-2], k_buffer.shape[-1])
    v_flat = v_buffer.reshape(-1, v_buffer.shape[-2], v_buffer.shape[-1])

    full_attention = bool(getattr(compact_mask, "full_attention", False))
    block_ids = None if full_attention else getattr(compact_mask, "block_ids", None)
    route_mask = None if full_attention else getattr(compact_mask, "route_mask", None)
    noise_block_ids = None if full_attention else getattr(compact_mask, "noise_block_ids", None)
    pad_mask = None if full_attention else getattr(compact_mask, "pad_mask", None)

    qo_cpu = qo_indptr.tolist()
    kv_cpu = kv_indptr.tolist()
    for seq_id in range(batch_size):
        q_start, q_end = int(qo_cpu[seq_id]), int(qo_cpu[seq_id + 1])
        extend_len = q_end - q_start
        if extend_len <= 0:
            continue
        p_start, p_end = int(kv_cpu[seq_id]), int(kv_cpu[seq_id + 1])
        prefix_len = p_end - p_start

        q_seq = q_extend[q_start:q_end]
        k_ext = k_extend[q_start:q_end]
        v_ext = v_extend[q_start:q_end]
        if prefix_len > 0:
            slots = kv_indices[p_start:p_end].to(torch.long)
            k_seq = torch.cat([k_flat.index_select(0, slots), k_ext], dim=0)
            v_seq = torch.cat([v_flat.index_select(0, slots), v_ext], dim=0)
        else:
            k_seq = k_ext
            v_seq = v_ext

        if kv_group_num > 1:
            k_seq = k_seq.repeat_interleave(kv_group_num, dim=1)
            v_seq = v_seq.repeat_interleave(kv_group_num, dim=1)

        q_b = q_seq.transpose(0, 1).unsqueeze(0).contiguous()
        k_b = k_seq.transpose(0, 1).unsqueeze(0).contiguous()
        v_b = v_seq.transpose(0, 1).unsqueeze(0).contiguous()
        total_k = prefix_len + extend_len

        attn_mask = None
        zero_rows = None
        if not full_attention:
            ext_mask = torch.tril(
                torch.ones((extend_len, extend_len), dtype=torch.bool, device=q_extend.device)
            )
            if block_ids is not None:
                seq_blocks = block_ids[q_start:q_end]
                ext_mask = ext_mask | (
                    (seq_blocks[:, None] == seq_blocks[None, :]) & (seq_blocks[:, None] >= 0)
                )
            if route_mask is not None:
                seq_route = route_mask[q_start:q_end].bool()
                ext_mask = ext_mask | (seq_route[:, None] & seq_route[None, :])
            if noise_block_ids is not None:
                seq_noise = noise_block_ids[q_start:q_end]
                ext_mask = ext_mask & (
                    (seq_noise[None, :] < 0) | (seq_noise[:, None] == seq_noise[None, :])
                )
            if pad_mask is not None:
                seq_valid = pad_mask[q_start:q_end].bool()
                ext_mask = ext_mask & (seq_valid[:, None] & seq_valid[None, :])
            if prefix_len > 0:
                prefix_vis = torch.ones(
                    (extend_len, prefix_len), dtype=torch.bool, device=q_extend.device
                )
                full_mask = torch.cat([prefix_vis, ext_mask], dim=1)
            else:
                full_mask = ext_mask
            zero_rows = ~full_mask.any(dim=1)
            safe_col0 = full_mask[:, :1] | zero_rows[:, None]
            full_mask = torch.cat([safe_col0, full_mask[:, 1:]], dim=1)
            attn_mask = full_mask.unsqueeze(0).unsqueeze(0)

        if logit_cap > 0.0:
            scores = torch.matmul(q_b.float(), k_b.float().transpose(-2, -1)) * sm_scale
            scores = logit_cap * torch.tanh(scores / logit_cap)
            if attn_mask is not None:
                scores = scores.masked_fill(~attn_mask, float("-inf"))
            probs = torch.softmax(scores, dim=-1).to(v_b.dtype)
            out_b = torch.matmul(probs, v_b)
        else:
            out_b = F.scaled_dot_product_attention(
                q_b, k_b, v_b, attn_mask=attn_mask, is_causal=False, scale=sm_scale
            )
        out_seq = out_b.squeeze(0).transpose(0, 1).to(o_extend.dtype)
        if zero_rows is not None:
            out_seq = torch.where(
                zero_rows[:, None, None], torch.zeros_like(out_seq), out_seq
            )
        o_extend[q_start:q_end].copy_(out_seq)
    return o_extend


register_op_backend("compact_extend_attention", "npu", _compact_extend_attention_sdpa)
register_op_backend("compact_extend_attention", "cpu", _compact_extend_attention_sdpa)


@torch.compiler.disable
def compact_extend_attention_fwd(
    q_extend: torch.Tensor,
    k_extend: torch.Tensor,
    v_extend: torch.Tensor,
    o_extend: torch.Tensor,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    compact_mask: Any,
    max_len_extend: int,
    sm_scale: float,
    logit_cap: float = 0.0,
    deterministic: bool = False,
) -> torch.Tensor:
    """Evaluate prefix+extend attention with O(E) CompactAttentionMask entirely in OmniFlow."""
    if max_len_extend <= 0 or q_extend.shape[0] == 0:
        return o_extend
    registered = resolve_op_backend("compact_extend_attention", q_extend.device)
    if registered is not None:
        return registered(
            q_extend,
            k_extend,
            v_extend,
            o_extend,
            k_buffer,
            v_buffer,
            qo_indptr,
            kv_indptr,
            kv_indices,
            compact_mask,
            sm_scale=sm_scale,
            logit_cap=logit_cap,
        )
    if triton is None or _compact_extend_attention_kernel is None:
        return _compact_extend_attention_sdpa(
            q_extend,
            k_extend,
            v_extend,
            o_extend,
            k_buffer,
            v_buffer,
            qo_indptr,
            kv_indptr,
            kv_indices,
            compact_mask,
            sm_scale=sm_scale,
            logit_cap=logit_cap,
        )
    if q_extend.stride(-1) != 1:
        q_extend = q_extend.contiguous()
    if k_extend.stride(-1) != 1:
        k_extend = k_extend.contiguous()
    if v_extend.stride(-1) != 1:
        v_extend = v_extend.contiguous()

    batch_size = int(qo_indptr.shape[0]) - 1
    num_heads = int(q_extend.shape[1])
    kv_heads = int(k_extend.shape[1])
    kv_group_num = num_heads // kv_heads
    lq = int(q_extend.shape[2])
    lv = int(v_extend.shape[2])
    block_dq = max(16, triton.next_power_of_2(lq))
    block_dv = max(16, triton.next_power_of_2(lv))

    is_sm90 = q_extend.is_cuda and torch.cuda.get_device_capability(q_extend.device)[0] >= 9
    block_m = 64 if max(block_dq, block_dv) <= 128 else 32
    block_n = 64 if max(block_dq, block_dv) <= 128 else 32
    num_warps = 4 if max(block_dq, block_dv) <= 128 else 8
    num_stages = 2 if (is_sm90 and lq == 128 and lv == 128 and not getattr(compact_mask, "full_attention", False)) else 1

    full_attention = bool(getattr(compact_mask, "full_attention", False))
    block_ids = None if full_attention else getattr(compact_mask, "block_ids", None)
    route_mask = None if full_attention else getattr(compact_mask, "route_mask", None)
    noise_block_ids = None if full_attention else getattr(compact_mask, "noise_block_ids", None)
    pad_mask = None if full_attention else getattr(compact_mask, "pad_mask", None)
    use_exp2 = bool(q_extend.is_cuda and logit_cap <= 0.0)

    grid = (batch_size, num_heads, triton.cdiv(max_len_extend, block_m))
    kernel = (
        _compact_extend_attention_unified_kernel
        if deterministic
        else _compact_extend_attention_kernel
    )
    with torch.cuda.device(q_extend.device):
        kernel[grid](
            q_extend,
            k_extend,
            v_extend,
            o_extend,
            k_buffer,
            v_buffer,
            qo_indptr,
            kv_indptr,
            kv_indices,
            block_ids,
            route_mask,
            noise_block_ids,
            pad_mask,
            sm_scale,
            q_extend.stride(0),
            q_extend.stride(1),
            k_extend.stride(0),
            k_extend.stride(1),
            v_extend.stride(0),
            v_extend.stride(1),
            o_extend.stride(0),
            o_extend.stride(1),
            k_buffer.stride(0),
            k_buffer.stride(1),
            v_buffer.stride(0),
            v_buffer.stride(1),
            kv_group_num=kv_group_num,
            BLOCK_DMODEL=block_dq,
            BLOCK_DV=block_dv,
            Lq=lq,
            Lv=lv,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            FULL_ATTENTION=full_attention,
            HAS_BLOCK_IDS=block_ids is not None,
            HAS_ROUTE_MASK=route_mask is not None,
            HAS_NOISE_BLOCK_IDS=noise_block_ids is not None,
            HAS_PAD_MASK=pad_mask is not None,
            HAS_LOGIT_CAP=logit_cap > 0.0,
            LOGIT_CAP=float(logit_cap),
            USE_EXP2=use_exp2,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return o_extend


__all__ = ("compact_extend_attention_fwd",)
