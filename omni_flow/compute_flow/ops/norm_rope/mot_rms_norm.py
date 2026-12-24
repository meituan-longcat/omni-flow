# SPDX-License-Identifier: Apache-2.0
"""Indexed RMSNorm for dual-route (ordinary / generation) token rows."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _mot_rms_norm_single_pass_kernel(
    input_ptr,
    ordinary_weight_ptr,
    generation_weight_ptr,
    ordinary_indices_ptr,
    generation_indices_ptr,
    ordinary_rows,
    output_ptr,
    input_row_stride,
    output_row_stride,
    n_cols,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    if pid < ordinary_rows:
        row_idx = tl.load(ordinary_indices_ptr + pid)
        weight_ptr = ordinary_weight_ptr
    else:
        generation_pid = pid - ordinary_rows
        row_idx = tl.load(generation_indices_ptr + generation_pid)
        weight_ptr = generation_weight_ptr

    row_start_ptr = input_ptr + row_idx * input_row_stride
    output_row_start_ptr = output_ptr + row_idx * output_row_stride
    col_idx = tl.arange(0, BLOCK_SIZE)
    mask = col_idx < n_cols

    vals = tl.load(row_start_ptr + col_idx, mask=mask, other=0.0)
    weight = tl.load(weight_ptr + col_idx, mask=mask, other=1.0)
    vals_f32 = vals.to(tl.float32)
    sq_vals = vals_f32 * vals_f32
    sum_sq = tl.sum(tl.where(mask, sq_vals, 0.0))
    inv_rms = 1.0 / tl.sqrt(sum_sq / n_cols + eps)
    output_f32 = vals_f32 * inv_rms * weight.to(tl.float32)
    tl.store(output_row_start_ptr + col_idx, output_f32.to(vals.dtype), mask=mask)


@triton.jit
def _mot_rms_norm_kernel(
    input_ptr,
    ordinary_weight_ptr,
    generation_weight_ptr,
    ordinary_indices_ptr,
    generation_indices_ptr,
    ordinary_rows,
    output_ptr,
    input_row_stride,
    output_row_stride,
    n_cols,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    if pid < ordinary_rows:
        row_idx = tl.load(ordinary_indices_ptr + pid)
        weight_ptr = ordinary_weight_ptr
    else:
        generation_pid = pid - ordinary_rows
        row_idx = tl.load(generation_indices_ptr + generation_pid)
        weight_ptr = generation_weight_ptr

    row_start_ptr = input_ptr + row_idx * input_row_stride
    output_row_start_ptr = output_ptr + row_idx * output_row_stride

    sum_sq = tl.zeros([1], dtype=tl.float32)
    for col_offset in range(0, n_cols, BLOCK_SIZE):
        col_idx = col_offset + tl.arange(0, BLOCK_SIZE)
        mask = col_idx < n_cols
        vals = tl.load(row_start_ptr + col_idx, mask=mask, other=0.0)
        vals_f32 = vals.to(tl.float32)
        sum_sq += tl.sum(tl.where(mask, vals_f32 * vals_f32, 0.0))

    inv_rms = 1.0 / tl.sqrt(sum_sq / n_cols + eps)
    for col_offset in range(0, n_cols, BLOCK_SIZE):
        col_idx = col_offset + tl.arange(0, BLOCK_SIZE)
        mask = col_idx < n_cols
        vals = tl.load(row_start_ptr + col_idx, mask=mask, other=0.0)
        weight = tl.load(weight_ptr + col_idx, mask=mask, other=1.0)
        output_f32 = vals.to(tl.float32) * inv_rms * weight.to(tl.float32)
        tl.store(output_row_start_ptr + col_idx, output_f32.to(vals.dtype), mask=mask)


@triton.jit
def _mot_rms_norm_qk_kernel(
    input_ptr,
    ordinary_weight_ptr,
    generation_weight_ptr,
    ordinary_indices_ptr,
    generation_indices_ptr,
    ordinary_rows,
    output_ptr,
    stride_tok,
    stride_head,
    out_stride_tok,
    out_stride_head,
    num_heads,
    head_dim,
    eps,
    BLOCK_DIM: tl.constexpr,
    SHARED_WEIGHT: tl.constexpr,
):
    pid_tok = tl.program_id(0).to(tl.int64)
    if pid_tok < ordinary_rows:
        row_idx = tl.load(ordinary_indices_ptr + pid_tok)
        weight_ptr = ordinary_weight_ptr
    else:
        generation_pid = pid_tok - ordinary_rows
        row_idx = tl.load(generation_indices_ptr + generation_pid)
        weight_ptr = generation_weight_ptr

    dim_offsets = tl.arange(0, BLOCK_DIM)
    mask = dim_offsets < head_dim
    tok_in_ptr = input_ptr + row_idx * stride_tok
    tok_out_ptr = output_ptr + row_idx * out_stride_tok

    if SHARED_WEIGHT:
        weight = tl.load(weight_ptr + dim_offsets, mask=mask, other=1.0)
        weight_f32 = weight.to(tl.float32)

    for head_idx in range(num_heads):
        head_in_ptr = tok_in_ptr + head_idx * stride_head
        head_out_ptr = tok_out_ptr + head_idx * out_stride_head
        if not SHARED_WEIGHT:
            weight = tl.load(
                weight_ptr + head_idx * head_dim + dim_offsets,
                mask=mask,
                other=1.0,
            )
            weight_f32 = weight.to(tl.float32)
        vals = tl.load(head_in_ptr + dim_offsets, mask=mask, other=0.0)
        vals_f32 = vals.to(tl.float32)
        sum_sq = tl.sum(tl.where(mask, vals_f32 * vals_f32, 0.0))
        inv_rms = 1.0 / tl.sqrt(sum_sq / head_dim + eps)
        output_f32 = vals_f32 * inv_rms * weight_f32
        tl.store(head_out_ptr + dim_offsets, output_f32.to(vals.dtype), mask=mask)


def routed_rms_norm(
    value: torch.Tensor,
    ordinary_weight: torch.Tensor,
    generation_weight: torch.Tensor,
    ordinary_rows: torch.Tensor,
    generation_rows: torch.Tensor,
    *,
    eps: float,
) -> torch.Tensor:
    """Normalize the last dimension with the weight selected by each row's route."""
    from omni_flow.compute_flow.ops.registry import resolve_op_backend

    custom_backend = resolve_op_backend("routed_rms_norm", value.device)
    if custom_backend is not None:
        return custom_backend(
            value,
            ordinary_weight,
            generation_weight,
            ordinary_rows,
            generation_rows,
            eps=eps,
        )
    if not value.is_cuda or torch.version.hip or value.dtype != torch.bfloat16:
        raise ValueError("routed RMSNorm requires a BF16 tensor on NVIDIA CUDA")
    if value.ndim not in (2, 3) or value.stride(-1) != 1 or value.shape[-1] == 0:
        raise ValueError("expected 2D or 3D activations with unit last stride")
    row_count, width = value.shape[0], value.shape[-1]
    valid_weights = [(width,)]
    if value.ndim == 3:
        valid_weights.append(tuple(value.shape[-2:]))
    if (
        ordinary_weight.shape != generation_weight.shape
        or ordinary_weight.shape not in valid_weights
    ):
        raise ValueError("routed RMSNorm weights must match the normalization dimensions")
    for weight in (ordinary_weight, generation_weight):
        if (
            weight.device != value.device
            or weight.dtype != value.dtype
            or not weight.is_contiguous()
        ):
            raise ValueError("expected contiguous weights on the activation device and dtype")
    if ordinary_rows.numel() + generation_rows.numel() != row_count:
        raise ValueError("routed RMSNorm requires one route index per input row")
    for rows in (ordinary_rows, generation_rows):
        if (
            rows.device != value.device
            or rows.ndim != 1
            or rows.dtype != torch.int64
            or not rows.is_contiguous()
        ):
            raise ValueError("expected contiguous int64 route indices on the activation device")

    output = torch.empty(value.shape, device=value.device, dtype=value.dtype)
    if value.numel() == 0:
        return output
    ordinary_count = ordinary_rows.numel()
    with torch.cuda.device(value.device):
        if value.ndim == 2:
            block_size = min(triton.next_power_of_2(width), 4096)
            if block_size >= 2048:
                num_warps = 8
            elif block_size >= 1024:
                num_warps = 4
            else:
                num_warps = 2
            kernel = (
                _mot_rms_norm_single_pass_kernel
                if width <= block_size
                else _mot_rms_norm_kernel
            )
            kernel[(row_count,)](
                value,
                ordinary_weight,
                generation_weight,
                ordinary_rows,
                generation_rows,
                ordinary_count,
                output,
                value.stride(0),
                output.stride(0),
                width,
                eps,
                BLOCK_SIZE=block_size,
                num_warps=num_warps,
            )
        else:
            head_block = triton.next_power_of_2(width)
            _mot_rms_norm_qk_kernel[(row_count,)](
                value,
                ordinary_weight,
                generation_weight,
                ordinary_rows,
                generation_rows,
                ordinary_count,
                output,
                value.stride(0),
                value.stride(1),
                output.stride(0),
                output.stride(1),
                value.shape[1],
                width,
                eps,
                BLOCK_DIM=head_block,
                SHARED_WEIGHT=ordinary_weight.ndim == 1,
                num_warps=4 if head_block > 128 else 2,
                num_stages=3,
            )
    return output
