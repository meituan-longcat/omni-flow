"""Generic dynamic FP8 prefill wrapper for SGLang's Hopper FA3 backend.

Quantizes BF16/FP16 Q/K/V tensors per KV-head group to E4M3 FP8 right before
Hopper FA3 ``flash_attn_varlen_func`` while leaving KV cache storage and decode
attention completely untouched. Works generically for MLA (including asymmetric
192/128 head dims), MHA, GQA, and MQA without touching the ``sglang`` submodule.
"""

from __future__ import annotations

import os
from typing import Any, Tuple

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    _HAS_TRITON = False

_FA3_FP8_PREFILL_ENV = "OMNI_FLOW_FA3_FP8_PREFILL"
_FA3_FP8_MIN_TOKENS_ENV = "OMNI_FLOW_FA3_FP8_PREFILL_MIN_TOKENS"
_DEFAULT_MIN_TOKENS = 256


def fa3_fp8_prefill_enabled() -> bool:
    raw = os.environ.get(_FA3_FP8_PREFILL_ENV, "")
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _min_tokens_threshold() -> int:
    raw = os.environ.get(_FA3_FP8_MIN_TOKENS_ENV, "")
    if not raw.strip():
        return _DEFAULT_MIN_TOKENS
    try:
        return max(1, int(raw.strip()))
    except ValueError:
        return _DEFAULT_MIN_TOKENS


def _next_pow2(val: int) -> int:
    return 1 << (max(int(val) - 1, 0)).bit_length()


if _HAS_TRITON:

    @triton.jit
    def _head_group_amax_kernel(
        x_ptr,
        amax_ptr,
        stride_n,
        stride_h,
        num_tokens,
        num_heads: tl.constexpr,
        group_size: tl.constexpr,
        head_dim: tl.constexpr,
        block_n: tl.constexpr,
        block_d: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        head = tl.program_id(1)
        rows = pid_n * block_n + tl.arange(0, block_n)
        cols = tl.arange(0, block_d)
        mask = (rows[:, None] < num_tokens) & (cols[None, :] < head_dim)
        offs = rows[:, None] * stride_n + head * stride_h + cols[None, :]
        vals = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        local_max = tl.max(tl.abs(vals))
        kv_head = head // group_size
        tl.atomic_max(amax_ptr + kv_head, local_max)

    @triton.jit
    def _quant_head_group_fp8_kernel(
        x_ptr,
        amax_ptr,
        out_ptr,
        stride_n,
        stride_h,
        out_stride_n,
        out_stride_h,
        num_tokens,
        group_size: tl.constexpr,
        head_dim: tl.constexpr,
        block_n: tl.constexpr,
        block_d: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        head = tl.program_id(1)
        rows = pid_n * block_n + tl.arange(0, block_n)
        cols = tl.arange(0, block_d)
        mask = (rows[:, None] < num_tokens) & (cols[None, :] < head_dim)
        kv_head = head // group_size
        amax = tl.maximum(tl.load(amax_ptr + kv_head), 1e-6)
        inv_scale = 448.0 / amax
        in_offs = rows[:, None] * stride_n + head * stride_h + cols[None, :]
        out_offs = rows[:, None] * out_stride_n + head * out_stride_h + cols[None, :]
        vals = tl.load(x_ptr + in_offs, mask=mask, other=0.0).to(tl.float32) * inv_scale
        tl.store(out_ptr + out_offs, vals.to(tl.float8e4nv), mask=mask)


def quantize_tensor_per_kv_head_fp8(
    tensor: torch.Tensor,
    num_kv_heads: int,
    batch_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dynamically quantize ``[N, H, D]`` to E4M3 FP8 with ``(batch_size, num_kv_heads)`` descale."""
    num_tokens, num_heads, head_dim = (
        int(tensor.shape[0]),
        int(tensor.shape[1]),
        int(tensor.shape[2]),
    )
    if num_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_heads ({num_heads}) must be divisible by num_kv_heads ({num_kv_heads})"
        )
    group_size = num_heads // num_kv_heads
    if not _HAS_TRITON or not tensor.is_cuda:
        amax = tensor.abs().amax(dim=(0, 2)).float().clamp(min=1e-6)
        if group_size > 1:
            amax = amax.view(num_kv_heads, group_size).amax(dim=1)
        scale = amax / 448.0
        q_scale = scale.repeat_interleave(group_size) if group_size > 1 else scale
        out = (tensor.float() / q_scale.view(1, num_heads, 1)).to(torch.float8_e4m3fn)
        descale = scale.view(1, num_kv_heads).expand(batch_size, num_kv_heads).contiguous()
        return out, descale

    if tensor.stride(2) != 1:
        tensor = tensor.contiguous()
    amax = torch.full((num_kv_heads,), 1e-6, dtype=torch.float32, device=tensor.device)
    out = torch.empty(
        (num_tokens, num_heads, head_dim),
        dtype=torch.float8_e4m3fn,
        device=tensor.device,
    )
    block_n = 32
    block_d = _next_pow2(head_dim)
    grid = ((num_tokens + block_n - 1) // block_n, num_heads)
    _head_group_amax_kernel[grid](
        tensor,
        amax,
        tensor.stride(0),
        tensor.stride(1),
        num_tokens,
        num_heads=num_heads,
        group_size=group_size,
        head_dim=head_dim,
        block_n=block_n,
        block_d=block_d,
        num_warps=4,
    )
    _quant_head_group_fp8_kernel[grid](
        tensor,
        amax,
        out,
        tensor.stride(0),
        tensor.stride(1),
        out.stride(0),
        out.stride(1),
        num_tokens,
        group_size=group_size,
        head_dim=head_dim,
        block_n=block_n,
        block_d=block_d,
        num_warps=4,
    )
    scale = amax * (1.0 / 448.0)
    descale = scale.view(1, num_kv_heads).expand(batch_size, num_kv_heads).contiguous()
    return out, descale


def create_fa3_fp8_prefill_backend(runner: Any):
    """Build a FlashAttentionBackend subclass executing long FA3 varlen prefills in FP8."""
    from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend

    min_tokens = _min_tokens_threshold()

    class FlashAttention3Fp8PrefillBackend(FlashAttentionBackend):
        """Hopper FA3 backend with dynamic per-head FP8 prefill quantization."""

        def flash_attn_varlen_func(self, *args, ver: int, **kwargs):
            if (
                ver == 3
                and not args
                and kwargs.get("q_descale") is None
                and kwargs.get("k_descale") is None
                and kwargs.get("v_descale") is None
                and kwargs.get("softcap", 0.0) in (0, 0.0, None)
            ):
                q = kwargs.get("q")
                k = kwargs.get("k")
                v = kwargs.get("v")
                cu_q = kwargs.get("cu_seqlens_q")
                if (
                    isinstance(q, torch.Tensor)
                    and isinstance(k, torch.Tensor)
                    and isinstance(v, torch.Tensor)
                    and isinstance(cu_q, torch.Tensor)
                    and q.is_cuda
                    and q.ndim == 3
                    and k.ndim == 3
                    and v.ndim == 3
                    and q.dtype in (torch.bfloat16, torch.float16)
                    and k.dtype == q.dtype
                    and v.dtype == q.dtype
                    and int(q.shape[0]) >= min_tokens
                    and int(k.shape[0]) >= min_tokens
                    and int(q.shape[2]) <= 256
                    and int(v.shape[2]) <= 256
                ):
                    batch_size = max(int(cu_q.numel()) - 1, 1)
                    num_kv_heads = int(k.shape[1])
                    if (
                        int(q.shape[1]) % num_kv_heads == 0
                        and int(v.shape[1]) == num_kv_heads
                    ):
                        q8, q_descale = quantize_tensor_per_kv_head_fp8(
                            q, num_kv_heads, batch_size
                        )
                        k8, k_descale = quantize_tensor_per_kv_head_fp8(
                            k, num_kv_heads, batch_size
                        )
                        v8, v_descale = quantize_tensor_per_kv_head_fp8(
                            v, num_kv_heads, batch_size
                        )
                        patched = dict(kwargs)
                        patched["q"] = q8
                        patched["k"] = k8
                        patched["v"] = v8
                        patched["q_descale"] = q_descale
                        patched["k_descale"] = k_descale
                        patched["v_descale"] = v_descale
                        return super().flash_attn_varlen_func(ver=ver, **patched)
            return super().flash_attn_varlen_func(*args, ver=ver, **kwargs)

    return FlashAttention3Fp8PrefillBackend(runner)


__all__ = (
    "create_fa3_fp8_prefill_backend",
    "fa3_fp8_prefill_enabled",
    "quantize_tensor_per_kv_head_fp8",
)
