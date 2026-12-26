"""Reusable fused Triton and FP8 linear primitives for packed encoder towers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    _HAS_TRITON = False

try:
    import sgl_kernel as _sgl_kernel
except Exception:  # pragma: no cover
    _sgl_kernel = None

try:
    from sglang.kernels.ops.quantization.fp8_kernel import (
        sglang_per_token_quant_fp8 as _sglang_per_token_quant_fp8,
        sglang_per_token_group_quant_fp8 as _sglang_per_token_group_quant_fp8,
    )
except Exception:  # pragma: no cover
    _sglang_per_token_quant_fp8 = None
    _sglang_per_token_group_quant_fp8 = None

try:
    from sglang.srt.layers import deep_gemm_wrapper as _deep_gemm_wrapper
except Exception:  # pragma: no cover
    _deep_gemm_wrapper = None


def has_fused_triton_ops() -> bool:
    return bool(_HAS_TRITON and torch.cuda.is_available())


def has_fp8_scaled_mm() -> bool:
    return bool(
        _sgl_kernel is not None
        and hasattr(_sgl_kernel, "fp8_scaled_mm")
        and _sglang_per_token_quant_fp8 is not None
        and torch.cuda.is_available()
    )


def has_deep_gemm_fp8() -> bool:
    return bool(
        _deep_gemm_wrapper is not None
        and getattr(_deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", False)
        and _sglang_per_token_group_quant_fp8 is not None
        and torch.cuda.is_available()
    )


@dataclass(frozen=True)
class Fp8LinearWeight:
    """Per-output-channel FP8 weight ready for ``sgl_kernel.fp8_scaled_mm``."""

    weight_t: torch.Tensor
    scale_t: torch.Tensor
    bias: Optional[torch.Tensor]


@dataclass(frozen=True)
class BlockFp8LinearWeight:
    """Blockwise ``[128, 128]`` FP8 weight ready for Hopper DeepGEMM."""

    weight_q: torch.Tensor
    scale_inv: torch.Tensor
    bias: Optional[torch.Tensor]
    out_features: int


def quantize_linear_weight_fp8(
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> Fp8LinearWeight:
    """Quantize a 2D ``[out_features, in_features]`` linear weight to E4M3."""
    scale = weight.abs().amax(dim=1, keepdim=True).float().clamp(min=1e-6) / 448.0
    quantized = (weight.float() / scale).to(torch.float8_e4m3fn)
    return Fp8LinearWeight(
        weight_t=quantized.t(),
        scale_t=scale.t().contiguous(),
        bias=bias.contiguous() if bias is not None else None,
    )


def fp8_scaled_linear_from_quantized(
    x_fp8: torch.Tensor,
    x_scale: torch.Tensor,
    weight: Fp8LinearWeight,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    return _sgl_kernel.fp8_scaled_mm(
        x_fp8,
        weight.weight_t,
        x_scale,
        weight.scale_t,
        out_dtype,
        weight.bias,
    )


def fp8_scaled_linear(
    x: torch.Tensor,
    weight: Fp8LinearWeight,
) -> torch.Tensor:
    x_fp8, x_scale = _sglang_per_token_quant_fp8(x)
    return fp8_scaled_linear_from_quantized(x_fp8, x_scale, weight, x.dtype)


def quantize_linear_weight_block_fp8(
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    block_size: int = 128,
) -> BlockFp8LinearWeight:
    """Quantize a 2D ``[out_features, in_features]`` weight into ``[128, 128]`` E4M3 blocks."""
    rows, cols = int(weight.shape[0]), int(weight.shape[1])
    if rows % block_size != 0 or cols % block_size != 0:
        raise ValueError(
            f"blockwise FP8 linear requires dims divisible by {block_size}, got ({rows}, {cols})"
        )
    blocks_n = rows // block_size
    blocks_k = cols // block_size
    view = weight.view(blocks_n, block_size, blocks_k, block_size)
    amax = view.abs().float().amax(dim=(1, 3), keepdim=True).clamp(min=1e-6)
    scale_inv = amax / 448.0
    if _deep_gemm_wrapper is not None and getattr(_deep_gemm_wrapper, "DEEPGEMM_SCALE_UE8M0", False):
        bits = scale_inv.view(torch.int32)
        exp = (bits >> 23) & 0xFF
        mantissa = bits & 0x7FFFFF
        exp = (exp + (mantissa != 0).to(torch.int32)).clamp(1, 254)
        scale_inv = (exp << 23).view(torch.float32)
    quantized = (
        (view.float() / scale_inv)
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
        .view(rows, cols)
        .contiguous()
    )
    return BlockFp8LinearWeight(
        weight_q=quantized,
        scale_inv=scale_inv.view(blocks_n, blocks_k).contiguous(),
        bias=bias.contiguous() if bias is not None else None,
        out_features=rows,
    )


def block_fp8_linear(
    x: torch.Tensor,
    weight: BlockFp8LinearWeight,
) -> torch.Tensor:
    """Run 1x128 dynamic groupwise activation x 128x128 blockwise weight DeepGEMM."""
    use_ue8m0 = bool(getattr(_deep_gemm_wrapper, "DEEPGEMM_SCALE_UE8M0", False))
    x_q, x_s = _sglang_per_token_group_quant_fp8(
        x,
        128,
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=use_ue8m0,
    )
    out = torch.empty((x.shape[0], weight.out_features), device=x.device, dtype=x.dtype)
    _deep_gemm_wrapper.gemm_nt_f8f8bf16((x_q, x_s), (weight.weight_q, weight.scale_inv), out)
    if weight.bias is not None:
        out.add_(weight.bias)
    return out


if _HAS_TRITON:

    @triton.jit
    def _fused_rmsnorm_fp8_quant_kernel(
        x_ptr,
        w_ptr,
        out8_ptr,
        scale_ptr,
        stride_x,
        stride_o,
        eps: tl.constexpr,
        dim: tl.constexpr,
        block_dim: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, block_dim)
        mask = cols < dim
        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        var = tl.sum(x * x, axis=0) / dim
        y = x * tl.rsqrt(var + eps) * w
        amax = tl.max(tl.abs(y), axis=0)
        scale = tl.maximum(amax, 1e-6) / 448.0
        q = (y / scale).to(tl.float8e4nv)
        tl.store(out8_ptr + row * stride_o + cols, q, mask=mask)
        tl.store(scale_ptr + row, scale)

    @triton.jit
    def _fused_add_rmsnorm_fp8_quant_kernel(
        hs_ptr,
        delta_ptr,
        w_ptr,
        out8_ptr,
        scale_ptr,
        stride_hs,
        stride_delta,
        stride_o,
        eps: tl.constexpr,
        dim: tl.constexpr,
        block_dim: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, block_dim)
        mask = cols < dim
        hs = tl.load(hs_ptr + row * stride_hs + cols, mask=mask, other=0.0).to(tl.float32)
        delta = tl.load(delta_ptr + row * stride_delta + cols, mask=mask, other=0.0).to(tl.float32)
        x = hs + delta
        tl.store(hs_ptr + row * stride_hs + cols, x.to(hs_ptr.dtype.element_ty), mask=mask)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        var = tl.sum(x * x, axis=0) / dim
        y = x * tl.rsqrt(var + eps) * w
        amax = tl.max(tl.abs(y), axis=0)
        scale = tl.maximum(amax, 1e-6) / 448.0
        q = (y / scale).to(tl.float8e4nv)
        tl.store(out8_ptr + row * stride_o + cols, q, mask=mask)
        tl.store(scale_ptr + row, scale)

    @triton.jit
    def _fused_qknorm_rope_kernel(
        qkv_ptr,
        qw_ptr,
        kw_ptr,
        cos_ptr,
        sin_ptr,
        q_out_ptr,
        k_out_ptr,
        v_out_ptr,
        amax_ptr,
        stride_qkv_n,
        stride_out_n,
        stride_cs_n,
        eps: tl.constexpr,
        num_heads: tl.constexpr,
        head_dim: tl.constexpr,
        half_dim: tl.constexpr,
        block_half: tl.constexpr,
        use_qk_norm: tl.constexpr,
        compute_amax: tl.constexpr,
    ):
        row = tl.program_id(0)
        h_offs = tl.arange(0, num_heads)[:, None]
        d_offs = tl.arange(0, block_half)[None, :]
        d_mask = d_offs < half_dim
        base0 = h_offs * head_dim + d_offs
        base1 = h_offs * head_dim + d_offs + half_dim

        qkv_base = row * stride_qkv_n
        hidden = num_heads * head_dim
        q0 = tl.load(qkv_ptr + qkv_base + base0, mask=d_mask, other=0.0).to(tl.float32)
        q1 = tl.load(qkv_ptr + qkv_base + base1, mask=d_mask, other=0.0).to(tl.float32)
        k0 = tl.load(qkv_ptr + qkv_base + hidden + base0, mask=d_mask, other=0.0).to(tl.float32)
        k1 = tl.load(qkv_ptr + qkv_base + hidden + base1, mask=d_mask, other=0.0).to(tl.float32)
        v0 = tl.load(qkv_ptr + qkv_base + 2 * hidden + base0, mask=d_mask, other=0.0).to(tl.float32)
        v1 = tl.load(qkv_ptr + qkv_base + 2 * hidden + base1, mask=d_mask, other=0.0).to(tl.float32)

        if use_qk_norm:
            q_rms = tl.rsqrt((tl.sum(q0 * q0) + tl.sum(q1 * q1)) / hidden + eps)
            k_rms = tl.rsqrt((tl.sum(k0 * k0) + tl.sum(k1 * k1)) / hidden + eps)
            qw0 = tl.load(qw_ptr + base0, mask=d_mask, other=0.0).to(tl.float32)
            qw1 = tl.load(qw_ptr + base1, mask=d_mask, other=0.0).to(tl.float32)
            kw0 = tl.load(kw_ptr + base0, mask=d_mask, other=0.0).to(tl.float32)
            kw1 = tl.load(kw_ptr + base1, mask=d_mask, other=0.0).to(tl.float32)
            q0 = q0 * q_rms * qw0
            q1 = q1 * q_rms * qw1
            k0 = k0 * k_rms * kw0
            k1 = k1 * k_rms * kw1

        cs_base = row * stride_cs_n
        c = tl.load(cos_ptr + cs_base + d_offs, mask=d_mask, other=1.0).to(tl.float32)
        s = tl.load(sin_ptr + cs_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        rq0 = q0 * c - q1 * s
        rq1 = q1 * c + q0 * s
        rk0 = k0 * c - k1 * s
        rk1 = k1 * c + k0 * s

        out_base = row * stride_out_n
        tl.store(q_out_ptr + out_base + base0, rq0.to(q_out_ptr.dtype.element_ty), mask=d_mask)
        tl.store(q_out_ptr + out_base + base1, rq1.to(q_out_ptr.dtype.element_ty), mask=d_mask)
        tl.store(k_out_ptr + out_base + base0, rk0.to(k_out_ptr.dtype.element_ty), mask=d_mask)
        tl.store(k_out_ptr + out_base + base1, rk1.to(k_out_ptr.dtype.element_ty), mask=d_mask)
        tl.store(v_out_ptr + out_base + base0, v0.to(v_out_ptr.dtype.element_ty), mask=d_mask)
        tl.store(v_out_ptr + out_base + base1, v1.to(v_out_ptr.dtype.element_ty), mask=d_mask)

        if compute_amax:
            q_am = tl.maximum(tl.max(tl.abs(rq0), axis=1), tl.max(tl.abs(rq1), axis=1))
            k_am = tl.maximum(tl.max(tl.abs(rk0), axis=1), tl.max(tl.abs(rk1), axis=1))
            v_am = tl.maximum(tl.max(tl.abs(v0), axis=1), tl.max(tl.abs(v1), axis=1))
            h1 = tl.arange(0, num_heads)
            tl.store(amax_ptr + row * (3 * num_heads) + h1, q_am)
            tl.store(amax_ptr + row * (3 * num_heads) + num_heads + h1, k_am)
            tl.store(amax_ptr + row * (3 * num_heads) + 2 * num_heads + h1, v_am)

    @triton.jit
    def _quant_qkv_fp8_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        scales_ptr,
        q8_ptr,
        k8_ptr,
        v8_ptr,
        stride_n,
        num_heads: tl.constexpr,
        head_dim: tl.constexpr,
        block_d: tl.constexpr,
    ):
        row = tl.program_id(0)
        h_offs = tl.arange(0, num_heads)[:, None]
        d_offs = tl.arange(0, block_d)[None, :]
        d_mask = d_offs < head_dim
        offs = h_offs * head_dim + d_offs
        base = row * stride_n
        inv_qs = 1.0 / tl.load(scales_ptr + h_offs)
        inv_ks = 1.0 / tl.load(scales_ptr + num_heads + h_offs)
        inv_vs = 1.0 / tl.load(scales_ptr + 2 * num_heads + h_offs)
        q = tl.load(q_ptr + base + offs, mask=d_mask, other=0.0).to(tl.float32) * inv_qs
        k = tl.load(k_ptr + base + offs, mask=d_mask, other=0.0).to(tl.float32) * inv_ks
        v = tl.load(v_ptr + base + offs, mask=d_mask, other=0.0).to(tl.float32) * inv_vs
        tl.store(q8_ptr + base + offs, q.to(tl.float8e4nv), mask=d_mask)
        tl.store(k8_ptr + base + offs, k.to(tl.float8e4nv), mask=d_mask)
        tl.store(v8_ptr + base + offs, v.to(tl.float8e4nv), mask=d_mask)

    @triton.jit
    def _fused_swiglu_rmsnorm_kernel(
        g13_ptr,
        w_ptr,
        out_ptr,
        stride_in,
        stride_out,
        eps: tl.constexpr,
        mid_dim: tl.constexpr,
        block_mid: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, block_mid)
        mask = cols < mid_dim
        g1 = tl.load(g13_ptr + row * stride_in + cols, mask=mask, other=0.0).to(tl.float32)
        g3 = tl.load(g13_ptr + row * stride_in + mid_dim + cols, mask=mask, other=0.0).to(tl.float32)
        gated = (g1 * tl.sigmoid(g1)) * g3
        rms = tl.rsqrt(tl.sum(gated * gated, axis=0) / mid_dim + eps)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + row * stride_out + cols, (gated * rms * w).to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _fused_swiglu_rmsnorm_fp8_quant_kernel(
        g13_ptr,
        w_ptr,
        out8_ptr,
        scale_ptr,
        stride_in,
        stride_out,
        eps: tl.constexpr,
        mid_dim: tl.constexpr,
        block_mid: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, block_mid)
        mask = cols < mid_dim
        g1 = tl.load(g13_ptr + row * stride_in + cols, mask=mask, other=0.0).to(tl.float32)
        g3 = tl.load(g13_ptr + row * stride_in + mid_dim + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        gated = (g1 * tl.sigmoid(g1)) * g3
        rms = tl.rsqrt(tl.sum(gated * gated, axis=0) / mid_dim + eps)
        y = gated * rms * w
        amax = tl.max(tl.abs(y), axis=0)
        scale = tl.maximum(amax, 1e-6) / 448.0
        q = (y / scale).to(tl.float8e4nv)
        tl.store(out8_ptr + row * stride_out + cols, q, mask=mask)
        tl.store(scale_ptr + row, scale)

    @triton.jit
    def _merge_lse_kernel(
        o0_ptr,
        l0_ptr,
        o1_ptr,
        l1_ptr,
        out_ptr,
        num_tokens,
        num_heads: tl.constexpr,
        head_dim: tl.constexpr,
        block_d: tl.constexpr,
    ):
        row = tl.program_id(0)
        head = tl.program_id(1)
        d_offs = tl.arange(0, block_d)
        mask = d_offs < head_dim
        l0 = tl.load(l0_ptr + head * num_tokens + row).to(tl.float32)
        l1 = tl.load(l1_ptr + head * num_tokens + row).to(tl.float32)
        m = tl.maximum(l0, l1)
        w0 = tl.exp(l0 - m)
        w1 = tl.exp(l1 - m)
        inv_s = 1.0 / (w0 + w1)
        base = (row * num_heads + head) * head_dim
        o0 = tl.load(o0_ptr + base + d_offs, mask=mask, other=0.0).to(tl.float32)
        o1 = tl.load(o1_ptr + base + d_offs, mask=mask, other=0.0).to(tl.float32)
        out = (o0 * w0 + o1 * w1) * inv_s
        tl.store(out_ptr + base + d_offs, out.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _merge_lse_fp8_quant_kernel(
        o0_ptr,
        l0_ptr,
        o1_ptr,
        l1_ptr,
        out8_ptr,
        scale_ptr,
        num_tokens,
        num_heads: tl.constexpr,
        head_dim: tl.constexpr,
        block_hd: tl.constexpr,
    ):
        row = tl.program_id(0)
        idx = tl.arange(0, block_hd)
        hidden = num_heads * head_dim
        mask = idx < hidden
        head = idx // head_dim
        l0 = tl.load(l0_ptr + head * num_tokens + row, mask=mask, other=-1e30).to(tl.float32)
        l1 = tl.load(l1_ptr + head * num_tokens + row, mask=mask, other=-1e30).to(tl.float32)
        m = tl.maximum(l0, l1)
        w0 = tl.exp(l0 - m)
        w1 = tl.exp(l1 - m)
        inv_s = 1.0 / (w0 + w1)
        o0 = tl.load(o0_ptr + row * hidden + idx, mask=mask, other=0.0).to(tl.float32)
        o1 = tl.load(o1_ptr + row * hidden + idx, mask=mask, other=0.0).to(tl.float32)
        y = (o0 * w0 + o1 * w1) * inv_s
        amax = tl.max(tl.abs(y), axis=0)
        scale = tl.maximum(amax, 1e-6) / 448.0
        q = (y / scale).to(tl.float8e4nv)
        tl.store(out8_ptr + row * hidden + idx, q, mask=mask)
        tl.store(scale_ptr + row, scale)


def _next_pow2(value: int) -> int:
    return 1 << (max(int(value) - 1, 0)).bit_length()


def fused_rmsnorm_fp8_quant(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    out_fp8: torch.Tensor,
    out_scale: torch.Tensor,
) -> None:
    num_rows, dim = int(x.shape[0]), int(x.shape[1])
    block_dim = _next_pow2(dim)
    _fused_rmsnorm_fp8_quant_kernel[(num_rows,)](
        x,
        weight,
        out_fp8,
        out_scale,
        x.stride(0),
        out_fp8.stride(0),
        eps=float(eps),
        dim=dim,
        block_dim=block_dim,
        num_warps=8 if block_dim >= 1024 else 4,
    )


def fused_add_rmsnorm_fp8_quant(
    hs: torch.Tensor,
    delta: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    out_fp8: torch.Tensor,
    out_scale: torch.Tensor,
) -> None:
    """In-place ``hs += delta`` fused with RMSNorm and dynamic per-row E4M3 quantization."""
    num_rows, dim = int(hs.shape[0]), int(hs.shape[1])
    block_dim = _next_pow2(dim)
    _fused_add_rmsnorm_fp8_quant_kernel[(num_rows,)](
        hs,
        delta,
        weight,
        out_fp8,
        out_scale,
        hs.stride(0),
        delta.stride(0),
        out_fp8.stride(0),
        eps=float(eps),
        dim=dim,
        block_dim=block_dim,
        num_warps=8 if block_dim >= 1024 else 4,
    )


def fused_qknorm_rope(
    qkv: torch.Tensor,
    q_weight: Optional[torch.Tensor],
    k_weight: Optional[torch.Tensor],
    cos_half: torch.Tensor,
    sin_half: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    *,
    eps: float,
    num_heads: int,
    head_dim: int,
    amax_out: Optional[torch.Tensor] = None,
) -> None:
    num_rows = int(qkv.shape[0])
    half_dim = head_dim // 2
    block_half = _next_pow2(half_dim)
    use_qk_norm = q_weight is not None and k_weight is not None
    compute_amax = amax_out is not None
    dummy_ptr = qkv
    _fused_qknorm_rope_kernel[(num_rows,)](
        qkv,
        q_weight if use_qk_norm else dummy_ptr,
        k_weight if use_qk_norm else dummy_ptr,
        cos_half,
        sin_half,
        q_out,
        k_out,
        v_out,
        amax_out if compute_amax else dummy_ptr,
        qkv.stride(0),
        q_out.stride(0),
        cos_half.stride(0),
        eps=float(eps),
        num_heads=int(num_heads),
        head_dim=int(head_dim),
        half_dim=half_dim,
        block_half=block_half,
        use_qk_norm=use_qk_norm,
        compute_amax=compute_amax,
        num_warps=4,
    )


def quant_qkv_fp8(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scales: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    *,
    num_heads: int,
    head_dim: int,
) -> None:
    num_rows = int(q.shape[0])
    block_d = _next_pow2(head_dim)
    _quant_qkv_fp8_kernel[(num_rows,)](
        q,
        k,
        v,
        scales,
        q_out,
        k_out,
        v_out,
        q.stride(0),
        num_heads=int(num_heads),
        head_dim=int(head_dim),
        block_d=block_d,
        num_warps=4,
    )


def fused_swiglu_rmsnorm(
    g13: torch.Tensor,
    norm_weight: torch.Tensor,
    out: torch.Tensor,
    *,
    eps: float,
    mid_dim: int,
) -> None:
    num_rows = int(g13.shape[0])
    block_mid = _next_pow2(mid_dim)
    _fused_swiglu_rmsnorm_kernel[(num_rows,)](
        g13,
        norm_weight,
        out,
        g13.stride(0),
        out.stride(0),
        eps=float(eps),
        mid_dim=int(mid_dim),
        block_mid=block_mid,
        num_warps=8 if block_mid >= 2048 else 4,
    )


def fused_swiglu_rmsnorm_fp8_quant(
    g13: torch.Tensor,
    norm_weight: torch.Tensor,
    out_fp8: torch.Tensor,
    out_scale: torch.Tensor,
    *,
    eps: float,
    mid_dim: int,
) -> None:
    num_rows = int(g13.shape[0])
    block_mid = _next_pow2(mid_dim)
    _fused_swiglu_rmsnorm_fp8_quant_kernel[(num_rows,)](
        g13,
        norm_weight,
        out_fp8,
        out_scale,
        g13.stride(0),
        out_fp8.stride(0),
        eps=float(eps),
        mid_dim=int(mid_dim),
        block_mid=block_mid,
        num_warps=8 if block_mid >= 2048 else 4,
    )


def merge_attention_lse(
    o0: torch.Tensor,
    lse0: torch.Tensor,
    o1: torch.Tensor,
    lse1: torch.Tensor,
    out: torch.Tensor,
) -> None:
    num_tokens, num_heads, head_dim = int(o0.shape[0]), int(o0.shape[1]), int(o0.shape[2])
    block_d = _next_pow2(head_dim)
    _merge_lse_kernel[(num_tokens, num_heads)](
        o0,
        lse0,
        o1,
        lse1,
        out,
        num_tokens,
        num_heads=num_heads,
        head_dim=head_dim,
        block_d=block_d,
        num_warps=4,
    )


def merge_attention_lse_fp8_quant(
    o0: torch.Tensor,
    lse0: torch.Tensor,
    o1: torch.Tensor,
    lse1: torch.Tensor,
    out_fp8: torch.Tensor,
    out_scale: torch.Tensor,
) -> None:
    num_tokens, num_heads, head_dim = int(o0.shape[0]), int(o0.shape[1]), int(o0.shape[2])
    block_hd = _next_pow2(num_heads * head_dim)
    _merge_lse_fp8_quant_kernel[(num_tokens,)](
        o0,
        lse0,
        o1,
        lse1,
        out_fp8,
        out_scale,
        num_tokens,
        num_heads=num_heads,
        head_dim=head_dim,
        block_hd=block_hd,
        num_warps=8 if block_hd >= 1024 else 4,
    )


__all__ = [
    "BlockFp8LinearWeight",
    "Fp8LinearWeight",
    "block_fp8_linear",
    "fp8_scaled_linear",
    "fp8_scaled_linear_from_quantized",
    "fused_add_rmsnorm_fp8_quant",
    "fused_qknorm_rope",
    "fused_rmsnorm_fp8_quant",
    "fused_swiglu_rmsnorm",
    "fused_swiglu_rmsnorm_fp8_quant",
    "has_deep_gemm_fp8",
    "has_fp8_scaled_mm",
    "has_fused_triton_ops",
    "merge_attention_lse",
    "merge_attention_lse_fp8_quant",
    "quant_qkv_fp8",
    "quantize_linear_weight_block_fp8",
    "quantize_linear_weight_fp8",
]
