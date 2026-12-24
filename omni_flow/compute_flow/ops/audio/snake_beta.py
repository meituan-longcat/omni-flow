# SPDX-License-Identifier: Apache-2.0
"""Fused SnakeBeta activation supporting contiguous NCHW and channels-last NHWC."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    libdevice = None
    HAS_TRITON = False


from omni_flow.compute_flow.defaults import (
    SNAKE_BETA_VECTOR_BYTES as _VECTOR_BYTES,
    SNAKE_BETA_VECTORS_PER_PROGRAM as _VECTORS_PER_PROGRAM,
)


class SnakeBetaParameters(Protocol):
    alpha: torch.Tensor
    beta: torch.Tensor
    no_div_by_zero: float


@dataclass(frozen=True, kw_only=True)
class SnakeBetaCoefficients:
    """Precomputed exp(alpha) and 1 / (exp(beta) + eps) per channel."""

    alpha_scale: torch.Tensor
    inverse_beta: torch.Tensor

    @classmethod
    @torch.no_grad()
    def from_activation(cls, activation: SnakeBetaParameters) -> SnakeBetaCoefficients:
        return cls(
            alpha_scale=torch.exp(activation.alpha).contiguous(),
            inverse_beta=(
                1.0 / (torch.exp(activation.beta) + activation.no_div_by_zero)
            ).contiguous(),
        )


if HAS_TRITON:

    @triton.jit
    def _snake_beta_nchw_kernel(
        x_ptr,
        y_ptr,
        alpha_exp_ptr,
        inv_beta_ptr,
        channels,
        steps,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        channel_idx = row % channels
        alpha_val = tl.load(alpha_exp_ptr + channel_idx).to(tl.float32)
        inv_beta_val = tl.load(inv_beta_ptr + channel_idx).to(tl.float32)
        offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < steps
        ptrs = row * steps + offs
        x_val = tl.load(x_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
        sin_val = tl.sin(x_val * alpha_val)
        y_val = x_val + inv_beta_val * (sin_val * sin_val)
        tl.store(y_ptr + ptrs, y_val.to(x_ptr.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=["row_vectors", "channel_vectors"])
    def _bias_snake_beta_channels_last_kernel(
        conv_ptr,
        conv_batch_stride,
        bias_ptr,
        residual_ptr,
        sum_ptr,
        out_ptr,
        out_batch_stride,
        alpha_scale_ptr,
        inverse_beta_ptr,
        row_vectors,
        channel_vectors,
        HAS_RESIDUAL: tl.constexpr,
        WRITE_SUM: tl.constexpr,
        SHOULD_ROUND_LIKE_EAGER: tl.constexpr,
        VECTORS_PER_PROGRAM: tl.constexpr,
        VECTOR_ELEMENTS: tl.constexpr,
    ):
        out_dtype = out_ptr.dtype.element_ty
        batch = tl.program_id(1).to(tl.int64)
        vector = tl.program_id(0) * VECTORS_PER_PROGRAM + tl.arange(
            0, VECTORS_PER_PROGRAM
        )
        element = tl.arange(0, VECTOR_ELEMENTS)
        mask = (vector < row_vectors)[:, None]
        offsets = vector[:, None] * VECTOR_ELEMENTS + element[None, :]
        channel = (vector % channel_vectors)[:, None] * VECTOR_ELEMENTS + element[
            None, :
        ]
        contiguous_base = batch * row_vectors * VECTOR_ELEMENTS
        alpha_scale = tl.load(alpha_scale_ptr + channel, mask=mask, other=0).to(
            tl.float32
        )
        inverse_beta = tl.load(inverse_beta_ptr + channel, mask=mask, other=0).to(
            tl.float32
        )
        bias = tl.load(bias_ptr + channel, mask=mask, other=0).to(tl.float32)
        conv_values = tl.load(
            conv_ptr + batch * conv_batch_stride + offsets, mask=mask, other=0
        ).to(tl.float32)
        if SHOULD_ROUND_LIKE_EAGER:
            total = (conv_values + bias).to(out_dtype).to(tl.float32)
        else:
            total = conv_values + bias
        if HAS_RESIDUAL:
            residual = tl.load(
                residual_ptr + contiguous_base + offsets, mask=mask, other=0
            )
            total = total + residual.to(tl.float32)
            if SHOULD_ROUND_LIKE_EAGER:
                total = total.to(out_dtype).to(tl.float32)
        if WRITE_SUM:
            tl.store(sum_ptr + contiguous_base + offsets, total.to(out_dtype), mask=mask)
        if SHOULD_ROUND_LIKE_EAGER:
            phase = (total * alpha_scale).to(out_dtype).to(tl.float32)
            sine = libdevice.sin(phase).to(out_dtype).to(tl.float32)
            sine_squared = (sine * sine).to(out_dtype).to(tl.float32)
            scaled = (inverse_beta * sine_squared).to(out_dtype).to(tl.float32)
        else:
            sine = libdevice.sin(total * alpha_scale)
            scaled = inverse_beta * (sine * sine)
        tl.store(
            out_ptr + batch * out_batch_stride + offsets,
            (total + scaled).to(out_dtype),
            mask=mask,
        )

    @triton.jit
    def _snake_beta_nhwc_kernel(
        x_ptr,
        y_ptr,
        alpha_exp_ptr,
        inv_beta_ptr,
        channels,
        positions,
        BLOCK_POSITIONS: tl.constexpr,
        BLOCK_CHANNELS: tl.constexpr,
    ):
        rows = tl.program_id(0).to(tl.int64) * BLOCK_POSITIONS + tl.arange(
            0, BLOCK_POSITIONS
        )
        channel_offs = tl.program_id(1) * BLOCK_CHANNELS + tl.arange(0, BLOCK_CHANNELS)
        c_mask = channel_offs < channels
        alpha_val = tl.load(alpha_exp_ptr + channel_offs, mask=c_mask, other=0.0).to(
            tl.float32
        )
        inv_beta_val = tl.load(inv_beta_ptr + channel_offs, mask=c_mask, other=0.0).to(
            tl.float32
        )
        mask = (rows < positions)[:, None] & c_mask[None, :]
        ptrs = rows[:, None] * channels + channel_offs[None, :]
        x_val = tl.load(x_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
        sin_val = tl.sin(x_val * alpha_val[None, :])
        y_val = x_val + inv_beta_val[None, :] * (sin_val * sin_val)
        tl.store(y_ptr + ptrs, y_val.to(x_ptr.dtype.element_ty), mask=mask)


def fused_bias_snake_beta(
    conv_output: torch.Tensor,
    bias: torch.Tensor,
    coefficients: SnakeBetaCoefficients,
    out: torch.Tensor,
    *,
    residual: torch.Tensor | None = None,
    sum_out: torch.Tensor | None = None,
    should_round_like_eager: bool = True,
) -> None:
    """Fused (conv_output + bias [+ residual]) -> SnakeBeta in channels-last [B, L, C]."""
    batch_size, length, channels = conv_output.shape
    vector_elements = _VECTOR_BYTES // out.element_size()
    row_strides = (channels, 1)
    can_triton = (
        HAS_TRITON
        and conv_output.is_cuda
        and channels % vector_elements == 0
        and conv_output.stride()[1:] == row_strides
        and out.stride()[1:] == row_strides
        and all(t is None or t.is_contiguous() for t in (residual, sum_out))
    )
    if can_triton:
        row_vectors = length * channels // vector_elements
        grid = (triton.cdiv(row_vectors, _VECTORS_PER_PROGRAM), batch_size)
        _bias_snake_beta_channels_last_kernel[grid](
            conv_output,
            conv_output.stride(0),
            bias,
            conv_output if residual is None else residual,
            out if sum_out is None else sum_out,
            out,
            out.stride(0),
            coefficients.alpha_scale,
            coefficients.inverse_beta,
            row_vectors,
            channels // vector_elements,
            HAS_RESIDUAL=residual is not None,
            WRITE_SUM=sum_out is not None,
            SHOULD_ROUND_LIKE_EAGER=should_round_like_eager,
            VECTORS_PER_PROGRAM=_VECTORS_PER_PROGRAM,
            VECTOR_ELEMENTS=vector_elements,
            num_warps=_VECTORS_PER_PROGRAM // 32,
            enable_fp_fusion=False,
            enable_reflect_ftz=False,
        )
        return
    total = conv_output + bias
    if residual is not None:
        total = total + residual
    if sum_out is not None:
        sum_out.copy_(total)
    sine = torch.sin(total * coefficients.alpha_scale)
    out.copy_(total + coefficients.inverse_beta * (sine * sine))


def run_fused_snake_beta(
    hidden_states: torch.Tensor,
    alpha_exp: torch.Tensor,
    inv_beta: torch.Tensor,
) -> torch.Tensor:
    """Evaluate x + inv_beta * sin(x * alpha_exp)^2 on contiguous or channels-last [B, C, T]."""
    from omni_flow.compute_flow.ops.registry import resolve_op_backend

    custom_backend = resolve_op_backend("snake_beta", hidden_states.device)
    if custom_backend is not None:
        return custom_backend(hidden_states, alpha_exp, inv_beta)
    if HAS_TRITON and hidden_states.is_cuda and hidden_states.ndim == 3:
        batch, channels, steps = hidden_states.shape
        with torch.cuda.device(hidden_states.device):
            if hidden_states.is_contiguous():
                out = torch.empty_like(hidden_states)
                block = 1024 if steps >= 512 else 256
                grid = (batch * channels, (steps + block - 1) // block)
                _snake_beta_nchw_kernel[grid](
                    hidden_states,
                    out,
                    alpha_exp,
                    inv_beta,
                    channels,
                    steps,
                    BLOCK=block,
                )
                return out
            if hidden_states.transpose(1, 2).is_contiguous():
                nhwc = hidden_states.transpose(1, 2)
                out_nhwc = torch.empty_like(nhwc)
                positions = batch * steps
                block_pos = 16
                block_ch = 64
                grid = (
                    triton.cdiv(positions, block_pos),
                    triton.cdiv(channels, block_ch),
                )
                _snake_beta_nhwc_kernel[grid](
                    nhwc,
                    out_nhwc,
                    alpha_exp,
                    inv_beta,
                    channels,
                    positions,
                    BLOCK_POSITIONS=block_pos,
                    BLOCK_CHANNELS=block_ch,
                    num_warps=4,
                )
                return out_nhwc.transpose(1, 2)
    alpha_view = alpha_exp.view(1, -1, 1)
    inv_beta_view = inv_beta.view(1, -1, 1)
    sine = torch.sin(hidden_states * alpha_view)
    return hidden_states + inv_beta_view * (sine * sine)


__all__ = (
    "HAS_TRITON",
    "SnakeBetaCoefficients",
    "SnakeBetaParameters",
    "fused_bias_snake_beta",
    "run_fused_snake_beta",
)
