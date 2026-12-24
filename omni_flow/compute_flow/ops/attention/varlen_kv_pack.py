# SPDX-License-Identifier: Apache-2.0
"""Triton kernels packing paged prefix KV + contiguous extend KV into FA3 varlen layout."""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _pack_varlen_kv_kernel(
    K_Buf,
    V_Buf,
    K_Ext,
    V_Ext,
    K_Out,
    V_Out,
    kv_indices,
    cu_seqlens_q,
    kv_indptr,
    cu_seqlens_k,
    stride_kb_s,
    stride_kb_h,
    stride_vb_s,
    stride_vb_h,
    stride_ke_s,
    stride_ke_h,
    stride_ve_s,
    stride_ve_h,
    stride_ko_s,
    stride_ko_h,
    stride_vo_s,
    stride_vo_h,
    head_dim: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    seq_id = tl.program_id(0)
    tile_id = tl.program_id(1)
    head_id = tl.program_id(2).to(tl.int64)

    p_start = tl.load(kv_indptr + seq_id)
    p_len = tl.load(kv_indptr + seq_id + 1) - p_start
    q_start = tl.load(cu_seqlens_q + seq_id)
    e_len = tl.load(cu_seqlens_q + seq_id + 1) - q_start
    k_out_start = tl.load(cu_seqlens_k + seq_id)
    total_len = p_len + e_len

    offs_t = tile_id * BLOCK_T + tl.arange(0, BLOCK_T)
    offs_d = tl.arange(0, BLOCK_D)
    mask_t = offs_t < total_len
    mask_d = offs_d < head_dim
    is_prefix = offs_t < p_len

    p_slots = tl.load(kv_indices + p_start + offs_t, mask=mask_t & is_prefix, other=0).to(tl.int64)
    e_rows = (q_start + (offs_t - p_len)).to(tl.int64)

    k_val_p = tl.load(
        K_Buf + p_slots[:, None] * stride_kb_s + head_id * stride_kb_h + offs_d[None, :],
        mask=(mask_t & is_prefix)[:, None] & mask_d[None, :],
        other=0.0,
    )
    k_val_e = tl.load(
        K_Ext + e_rows[:, None] * stride_ke_s + head_id * stride_ke_h + offs_d[None, :],
        mask=(mask_t & (~is_prefix))[:, None] & mask_d[None, :],
        other=0.0,
    )
    k_val = tl.where(is_prefix[:, None], k_val_p, k_val_e)

    v_val_p = tl.load(
        V_Buf + p_slots[:, None] * stride_vb_s + head_id * stride_vb_h + offs_d[None, :],
        mask=(mask_t & is_prefix)[:, None] & mask_d[None, :],
        other=0.0,
    )
    v_val_e = tl.load(
        V_Ext + e_rows[:, None] * stride_ve_s + head_id * stride_ve_h + offs_d[None, :],
        mask=(mask_t & (~is_prefix))[:, None] & mask_d[None, :],
        other=0.0,
    )
    v_val = tl.where(is_prefix[:, None], v_val_p, v_val_e)

    dst_rows = (k_out_start + offs_t).to(tl.int64)
    tl.store(
        K_Out + dst_rows[:, None] * stride_ko_s + head_id * stride_ko_h + offs_d[None, :],
        k_val,
        mask=mask_t[:, None] & mask_d[None, :],
    )
    tl.store(
        V_Out + dst_rows[:, None] * stride_vo_s + head_id * stride_vo_h + offs_d[None, :],
        v_val,
        mask=mask_t[:, None] & mask_d[None, :],
    )


@triton.jit
def _pack_varlen_extend_only_kv_kernel(
    K_Ext,
    V_Ext,
    K_Out,
    V_Out,
    cu_seqlens_q,
    kv_indptr,
    cu_seqlens_k,
    stride_ke_s,
    stride_ke_h,
    stride_ve_s,
    stride_ve_h,
    stride_ko_s,
    stride_ko_h,
    stride_vo_s,
    stride_vo_h,
    head_dim: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    seq_id = tl.program_id(0)
    tile_id = tl.program_id(1)
    head_id = tl.program_id(2).to(tl.int64)

    p_start = tl.load(kv_indptr + seq_id)
    p_len = tl.load(kv_indptr + seq_id + 1) - p_start
    q_start = tl.load(cu_seqlens_q + seq_id)
    e_len = tl.load(cu_seqlens_q + seq_id + 1) - q_start
    k_out_start = tl.load(cu_seqlens_k + seq_id)

    offs_e = tile_id * BLOCK_T + tl.arange(0, BLOCK_T)
    offs_d = tl.arange(0, BLOCK_D)
    mask_e = offs_e < e_len
    mask_d = offs_d < head_dim

    src_rows = (q_start + offs_e).to(tl.int64)
    dst_rows = (k_out_start + p_len + offs_e).to(tl.int64)

    k_val = tl.load(
        K_Ext + src_rows[:, None] * stride_ke_s + head_id * stride_ke_h + offs_d[None, :],
        mask=mask_e[:, None] & mask_d[None, :],
        other=0.0,
    )
    v_val = tl.load(
        V_Ext + src_rows[:, None] * stride_ve_s + head_id * stride_ve_h + offs_d[None, :],
        mask=mask_e[:, None] & mask_d[None, :],
        other=0.0,
    )
    tl.store(
        K_Out + dst_rows[:, None] * stride_ko_s + head_id * stride_ko_h + offs_d[None, :],
        k_val,
        mask=mask_e[:, None] & mask_d[None, :],
    )
    tl.store(
        V_Out + dst_rows[:, None] * stride_vo_s + head_id * stride_vo_h + offs_d[None, :],
        v_val,
        mask=mask_e[:, None] & mask_d[None, :],
    )


@torch.compiler.disable
def pack_varlen_prefix_extend_kv(
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    k_extend: torch.Tensor,
    v_extend: torch.Tensor,
    kv_indices: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    kv_indptr: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    total_k: int,
    max_seqlen_k: int,
    k_out: Optional[torch.Tensor] = None,
    v_out: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Assemble contiguous varlen K/V from paged prefix slots and current extend K/V."""
    if k_extend.stride(-1) != 1:
        k_extend = k_extend.contiguous()
    if v_extend.stride(-1) != 1:
        v_extend = v_extend.contiguous()
    n_kv = int(k_extend.shape[1])
    head_dim = int(k_extend.shape[2])
    if k_out is None:
        k_out = torch.empty((total_k, n_kv, head_dim), dtype=k_extend.dtype, device=k_extend.device)
    if v_out is None:
        v_out = torch.empty((total_k, n_kv, head_dim), dtype=v_extend.dtype, device=v_extend.device)
    if total_k == 0 or max_seqlen_k == 0:
        return k_out, v_out
    bs = int(cu_seqlens_q.shape[0]) - 1
    block_t = 32
    grid = (bs, triton.cdiv(max_seqlen_k, block_t), n_kv)
    with torch.cuda.device(k_extend.device):
        _pack_varlen_kv_kernel[grid](
            k_buffer,
            v_buffer,
            k_extend,
            v_extend,
            k_out,
            v_out,
            kv_indices,
            cu_seqlens_q,
            kv_indptr,
            cu_seqlens_k,
            k_buffer.stride(0),
            k_buffer.stride(1),
            v_buffer.stride(0),
            v_buffer.stride(1),
            k_extend.stride(0),
            k_extend.stride(1),
            v_extend.stride(0),
            v_extend.stride(1),
            k_out.stride(0),
            k_out.stride(1),
            v_out.stride(0),
            v_out.stride(1),
            head_dim=head_dim,
            BLOCK_D=triton.next_power_of_2(head_dim),
            BLOCK_T=block_t,
            num_warps=4,
        )
    return k_out, v_out


@torch.compiler.disable
def pack_varlen_extend_only_kv(
    k_extend: torch.Tensor,
    v_extend: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    kv_indptr: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Overwrite only [prefix_len : prefix_len + extend_len] in cached varlen K/V buffers."""
    if k_extend.stride(-1) != 1:
        k_extend = k_extend.contiguous()
    if v_extend.stride(-1) != 1:
        v_extend = v_extend.contiguous()
    bs = int(cu_seqlens_q.shape[0]) - 1
    if bs <= 0 or max_seqlen_q <= 0:
        return k_out, v_out
    n_kv = int(k_extend.shape[1])
    head_dim = int(k_extend.shape[2])
    block_t = 32
    grid = (bs, triton.cdiv(max_seqlen_q, block_t), n_kv)
    with torch.cuda.device(k_extend.device):
        _pack_varlen_extend_only_kv_kernel[grid](
            k_extend,
            v_extend,
            k_out,
            v_out,
            cu_seqlens_q,
            kv_indptr,
            cu_seqlens_k,
            k_extend.stride(0),
            k_extend.stride(1),
            v_extend.stride(0),
            v_extend.stride(1),
            k_out.stride(0),
            k_out.stride(1),
            v_out.stride(0),
            v_out.stride(1),
            head_dim=head_dim,
            BLOCK_D=triton.next_power_of_2(head_dim),
            BLOCK_T=block_t,
            num_warps=4,
        )
    return k_out, v_out


__all__ = (
    "pack_varlen_extend_only_kv",
    "pack_varlen_prefix_extend_kv",
)
