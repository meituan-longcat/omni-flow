# SPDX-License-Identifier: Apache-2.0
"""Shared fused QK-Norm+RoPE resolver and 2D vision RoPE Triton kernel."""

from __future__ import annotations

from functools import lru_cache
from typing import Callable

import torch

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _fused_vision_rope_qk_kernel(
        q_ptr,
        k_ptr,
        cos_ptr,
        sin_ptr,
        stride_qn,
        stride_qh,
        stride_kn,
        stride_kh,
        stride_cn,
        stride_sn,
        num_q_heads: tl.constexpr,
        num_k_heads: tl.constexpr,
        HALF_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        tok_idx = tl.program_id(0)
        head_idx = tl.program_id(1)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < HALF_DIM

        cos_first = tl.load(cos_ptr + tok_idx * stride_cn + offs, mask=mask, other=0.0).to(tl.float32)
        sin_first = tl.load(sin_ptr + tok_idx * stride_sn + offs, mask=mask, other=0.0).to(tl.float32)
        cos_second = tl.load(cos_ptr + tok_idx * stride_cn + HALF_DIM + offs, mask=mask, other=0.0).to(tl.float32)
        sin_second = tl.load(sin_ptr + tok_idx * stride_sn + HALF_DIM + offs, mask=mask, other=0.0).to(tl.float32)

        if head_idx < num_q_heads:
            base = q_ptr + tok_idx * stride_qn + head_idx * stride_qh
            first = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
            second = tl.load(base + HALF_DIM + offs, mask=mask, other=0.0).to(tl.float32)
            tl.store(base + offs, first * cos_first - second * sin_first, mask=mask)
            tl.store(base + HALF_DIM + offs, second * cos_second + first * sin_second, mask=mask)
        else:
            k_head = head_idx - num_q_heads
            if k_head < num_k_heads:
                base = k_ptr + tok_idx * stride_kn + k_head * stride_kh
                first = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
                second = tl.load(base + HALF_DIM + offs, mask=mask, other=0.0).to(tl.float32)
                tl.store(base + offs, first * cos_first - second * sin_first, mask=mask)
                tl.store(base + HALF_DIM + offs, second * cos_second + first * sin_second, mask=mask)

    _TRITON_VISION_ROPE_AVAILABLE = True
except Exception:  # pragma: no cover
    triton = None
    _fused_vision_rope_qk_kernel = None
    _TRITON_VISION_ROPE_AVAILABLE = False


@lru_cache(maxsize=1)
def resolve_fused_qk_norm_rope() -> Callable | None:
    """Resolve a fused QK-Norm+RoPE kernel from JIT or sgl_kernel if installed."""
    for module_name, attr_name in (
        ("sglang.kernels.ops.rope.fused_qk_norm_rope", "fused_qk_norm_rope"),
        ("sgl_kernel", "fused_qk_norm_rope"),
    ):
        try:
            module = __import__(module_name, fromlist=[attr_name])
            fn = getattr(module, attr_name, None)
            if callable(fn):
                return fn
        except Exception:
            continue
    return None


def apply_fused_qk_norm_rope(
    qkv: torch.Tensor,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    rope_theta: float,
    is_neox: bool,
    positions: torch.Tensor,
    rotary_dim: int | None = None,
    kernel: Callable | None = None,
) -> bool:
    """Run in-place fused QK-Norm+RoPE on packed QKV; returns False if unavailable."""
    fused_fn = kernel if kernel is not None else resolve_fused_qk_norm_rope()
    if fused_fn is None:
        return False
    flat_pos = positions.reshape(-1)
    pos32 = flat_pos if flat_pos.dtype == torch.int32 else flat_pos.to(torch.int32)
    if pos32.device != qkv.device:
        pos32 = pos32.to(qkv.device)
    if not pos32.is_contiguous():
        pos32 = pos32.contiguous()
    fused_fn(
        qkv,
        num_heads,
        num_kv_heads,
        num_kv_heads,
        head_dim,
        eps,
        q_weight,
        k_weight,
        rope_theta,
        is_neox,
        pos32,
        1.0,
        1.0,
        1.0,
        1.0,
        head_dim if rotary_dim is None else rotary_dim,
    )
    return True


def _rotate_half(value: torch.Tensor) -> torch.Tensor:
    first, second = value.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def apply_vision_rope_qk(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    in_place: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply 2D vision RoPE to packed [N, H, D] Q/K with fused FP32-math Triton kernel."""
    from omni_flow.compute_flow.ops.registry import resolve_op_backend

    custom_backend = resolve_op_backend("vision_rope_qk", query.device)
    if custom_backend is not None:
        return custom_backend(query, key, cos, sin, in_place=in_place)
    if (
        _TRITON_VISION_ROPE_AVAILABLE
        and query.is_cuda
        and key.is_cuda
        and cos.is_cuda
        and sin.is_cuda
        and query.ndim == 3
        and key.ndim == 3
        and cos.ndim == 2
        and sin.ndim == 2
        and query.shape[0] == key.shape[0] == cos.shape[0] == sin.shape[0]
        and query.shape[2] == key.shape[2] == cos.shape[1] == sin.shape[1]
        and (query.shape[2] % 2 == 0)
        and query.stride(-1) == 1
        and key.stride(-1) == 1
        and cos.stride(-1) == 1
        and sin.stride(-1) == 1
    ):
        q_out = query if in_place else query.clone()
        k_out = key if in_place else key.clone()
        num_tokens, num_q_heads, head_dim = q_out.shape
        num_k_heads = int(k_out.shape[1])
        half_dim = head_dim // 2
        if num_tokens > 0:
            with torch.cuda.device(q_out.device):
                _fused_vision_rope_qk_kernel[(num_tokens, num_q_heads + num_k_heads)](
                    q_out,
                    k_out,
                    cos,
                    sin,
                    q_out.stride(0),
                    q_out.stride(1),
                    k_out.stride(0),
                    k_out.stride(1),
                    cos.stride(0),
                    sin.stride(0),
                    num_q_heads=num_q_heads,
                    num_k_heads=num_k_heads,
                    HALF_DIM=half_dim,
                    BLOCK_D=triton.next_power_of_2(half_dim),
                )
        return q_out, k_out

    q_dtype, k_dtype = query.dtype, key.dtype
    cos_f = cos.unsqueeze(-2).float()
    sin_f = sin.unsqueeze(-2).float()
    q_f, k_f = query.float(), key.float()
    return (
        (q_f * cos_f + _rotate_half(q_f) * sin_f).to(q_dtype),
        (k_f * cos_f + _rotate_half(k_f) * sin_f).to(k_dtype),
    )


def is_vision_rope_triton_available() -> bool:
    """Return True when the Triton fused 2D vision RoPE kernel is available."""
    return bool(_TRITON_VISION_ROPE_AVAILABLE)


__all__ = (
    "apply_fused_qk_norm_rope",
    "apply_vision_rope_qk",
    "is_vision_rope_triton_available",
    "resolve_fused_qk_norm_rope",
)
