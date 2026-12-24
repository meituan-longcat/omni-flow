# SPDX-License-Identifier: Apache-2.0
"""BF16 linear projection with per-row weight selection (dual-route MoT)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _routed_linear_kernel(
    x,
    ordinary_weight,
    generation_weight,
    out,
    ordinary_indices,
    generation_indices,
    ordinary_bias,
    generation_bias,
    ordinary_rows,
    generation_rows,
    cols: tl.constexpr,
    depth: tl.constexpr,
    row_stride: tl.constexpr,
    depth_stride: tl.constexpr,
    ordinary_col_stride: tl.constexpr,
    ordinary_depth_stride: tl.constexpr,
    generation_col_stride: tl.constexpr,
    generation_depth_stride: tl.constexpr,
    HAS_ORDINARY_BIAS: tl.constexpr,
    HAS_GENERATION_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    WIDE_OFFSETS: tl.constexpr,
):
    pid = tl.program_id(0)
    col_tiles = tl.cdiv(cols, BLOCK_N)
    ordinary_programs = tl.cdiv(ordinary_rows, BLOCK_M) * col_tiles
    is_ordinary = pid < ordinary_programs
    if is_ordinary:
        indices = ordinary_indices
        rows = ordinary_rows
        weight = ordinary_weight
        weight_col_stride = ordinary_col_stride
        weight_depth_stride = ordinary_depth_stride
        local_pid = pid
    else:
        indices = generation_indices
        rows = generation_rows
        weight = generation_weight
        weight_col_stride = generation_col_stride
        weight_depth_stride = generation_depth_stride
        local_pid = pid - ordinary_programs

    programs_per_group = GROUP_M * col_tiles
    group_start = (local_pid // programs_per_group) * GROUP_M
    group_rows = tl.minimum(tl.cdiv(rows, BLOCK_M) - group_start, GROUP_M)
    row_tile = group_start + local_pid % group_rows
    col_tile = (local_pid % programs_per_group) // group_rows
    if WIDE_OFFSETS:
        row_tile = row_tile.to(tl.int64)
        col_tile = col_tile.to(tl.int64)
        weight_depth_stride = tl.cast(weight_depth_stride, tl.int64)
        weight_col_stride = tl.cast(weight_col_stride, tl.int64)
    row_slots = row_tile * BLOCK_M + tl.arange(0, BLOCK_M)
    active = row_slots < rows
    row_ids = tl.load(indices + row_slots, mask=active, other=0).to(tl.int64)
    columns = col_tile * BLOCK_N + tl.arange(0, BLOCK_N)
    k_offs = tl.arange(0, BLOCK_K)
    if WIDE_OFFSETS:
        k_offs = k_offs.to(tl.int64)
    x_ptrs = x + row_ids[:, None] * row_stride + k_offs[None, :] * depth_stride
    w_ptrs = weight + k_offs[:, None] * weight_depth_stride + columns[None, :] * weight_col_stride

    acc = tl.full((BLOCK_M, BLOCK_N), 0.0, tl.float32)
    for ki in range(tl.cdiv(depth, BLOCK_K)):
        if depth % BLOCK_K == 0:
            a_tile = tl.load(x_ptrs, mask=active[:, None], other=0.0)
            if cols % BLOCK_N == 0:
                b_tile = tl.load(w_ptrs)
            else:
                b_tile = tl.load(w_ptrs, mask=columns[None, :] < cols, other=0.0)
        else:
            valid_k = ki * BLOCK_K + k_offs < depth
            a_tile = tl.load(x_ptrs, mask=active[:, None] & valid_k[None, :], other=0.0)
            b_tile = tl.load(w_ptrs, mask=valid_k[:, None] & (columns[None, :] < cols), other=0.0)
        acc = tl.dot(a_tile, b_tile, acc, out_dtype=tl.float32)
        x_ptrs += BLOCK_K * depth_stride
        w_ptrs += BLOCK_K * weight_depth_stride

    if HAS_ORDINARY_BIAS or HAS_GENERATION_BIAS:
        if is_ordinary:
            if HAS_ORDINARY_BIAS:
                acc += tl.load(ordinary_bias + columns, mask=columns < cols, other=0.0)[None, :]
        else:
            if HAS_GENERATION_BIAS:
                acc += tl.load(generation_bias + columns, mask=columns < cols, other=0.0)[None, :]
    tl.store(
        out + row_ids[:, None] * cols + columns[None, :],
        acc.to(tl.bfloat16),
        mask=active[:, None] & (columns[None, :] < cols),
    )


def routed_linear(
    value: torch.Tensor,
    ordinary_weight: torch.Tensor,
    generation_weight: torch.Tensor,
    ordinary_indices: torch.Tensor,
    generation_indices: torch.Tensor,
    ordinary_bias: torch.Tensor | None = None,
    generation_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply two unquantized linear projections to a validated row partition."""
    if value.ndim != 2 or ordinary_weight.ndim != 2 or ordinary_weight.shape != generation_weight.shape:
        raise ValueError("routed_linear requires a matrix input and equally shaped matrix weights")
    rows, depth = value.shape
    cols, weight_depth = ordinary_weight.shape
    if depth != weight_depth or ordinary_indices.numel() + generation_indices.numel() != rows:
        raise ValueError("incompatible routed_linear input, weight or partition sizes")
    from omni_flow.compute_flow.ops.registry import resolve_op_backend

    custom_backend = resolve_op_backend("routed_linear", value.device)
    if custom_backend is not None:
        return custom_backend(
            value,
            ordinary_weight,
            generation_weight,
            ordinary_indices,
            generation_indices,
            ordinary_bias=ordinary_bias,
            generation_bias=generation_bias,
        )
    if not value.is_cuda or torch.version.hip is not None or value.dtype != torch.bfloat16:
        raise ValueError("routed_linear requires NVIDIA CUDA BF16 input")
    for weight in (ordinary_weight, generation_weight):
        if weight.dtype != value.dtype or weight.device != value.device:
            raise ValueError("routed_linear weights must match input device and dtype")
    for index in (ordinary_indices, generation_indices):
        if (
            index.ndim != 1
            or index.dtype not in (torch.int32, torch.int64)
            or index.device != value.device
            or not index.is_contiguous()
        ):
            raise ValueError("routed_linear requires contiguous integer row indices on the input device")
    if ordinary_indices.dtype != generation_indices.dtype:
        raise ValueError("both routed_linear index vectors must have the same dtype")
    for bias in (ordinary_bias, generation_bias):
        if bias is not None and (
            bias.shape != (cols,)
            or bias.dtype != value.dtype
            or bias.device != value.device
            or not bias.is_contiguous()
        ):
            raise ValueError("routed_linear requires contiguous per-output bias on the input device")
    output = value.new_empty((rows, cols))
    if rows == 0 or cols == 0:
        return output

    is_sm90_plus = torch.cuda.get_device_capability(value.device)[0] >= 9
    if is_sm90_plus and rows >= 1024 and cols >= 1024 and depth >= 1024:
        block_m, block_n, block_k = 128, 128, 64
        num_warps, num_stages = 8, 3
    else:
        if rows <= 16:
            block_m = 16
        elif rows <= 64:
            block_m = 32
        else:
            block_m = 64
        block_n, block_k = 64, 32
        num_warps, num_stages = 4, 2
    ordinary_rows = ordinary_indices.numel()
    generation_rows = generation_indices.numel()
    row_tiles = triton.cdiv(ordinary_rows, block_m) + triton.cdiv(generation_rows, block_m)
    grid = (row_tiles * triton.cdiv(cols, block_n),)
    max_column_stride = max(ordinary_weight.stride(0), generation_weight.stride(0))
    max_depth_stride = max(value.stride(1), ordinary_weight.stride(1), generation_weight.stride(1))
    wide_offsets = max(rows, cols * max_column_stride, max(depth, block_k) * max_depth_stride) >= 2**31

    with torch.cuda.device(value.device):
        _routed_linear_kernel[grid](
            value,
            ordinary_weight,
            generation_weight,
            output,
            ordinary_indices,
            generation_indices,
            ordinary_bias,
            generation_bias,
            ordinary_rows,
            generation_rows,
            cols,
            depth,
            *value.stride(),
            *ordinary_weight.stride(),
            *generation_weight.stride(),
            ordinary_bias is not None,
            generation_bias is not None,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            GROUP_M=8,
            WIDE_OFFSETS=wide_offsets,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return output
