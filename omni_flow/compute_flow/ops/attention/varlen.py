from __future__ import annotations

import torch
import torch.nn.functional as F

from omni_flow.compute_flow.ops.registry import resolve_op_backend

try:
    from flash_attn import flash_attn_varlen_func as _fa2_varlen_func
except ImportError:
    _fa2_varlen_func = None

_fa3_varlen_func = None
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
        _fa3_varlen_func = _sgl_fa3_varlen_func
except Exception:
    pass


def _sdpa_varlen_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    causal: bool = False,
) -> torch.Tensor:
    del max_seqlen_q, max_seqlen_k
    cu_q = cu_seqlens_q.tolist()
    cu_k = cu_seqlens_k.tolist()
    outputs = []
    for idx in range(len(cu_q) - 1):
        qs, qe = int(cu_q[idx]), int(cu_q[idx + 1])
        ks, ke = int(cu_k[idx]), int(cu_k[idx + 1])
        if qe <= qs:
            continue
        q_seg = q[qs:qe].transpose(0, 1).unsqueeze(0)
        k_seg = k[ks:ke].transpose(0, 1).unsqueeze(0)
        v_seg = v[ks:ke].transpose(0, 1).unsqueeze(0)
        out_seg = F.scaled_dot_product_attention(q_seg, k_seg, v_seg, is_causal=causal)
        outputs.append(out_seg.squeeze(0).transpose(0, 1))
    if not outputs:
        return torch.empty_like(q)
    return torch.cat(outputs, dim=0)


def varlen_attention_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    causal: bool = False,
) -> torch.Tensor:
    """Hardware-agnostic packed varlen attention across CUDA, Ascend NPU, and CPU."""
    registered = resolve_op_backend("varlen_attention", q.device)
    if registered is not None:
        return registered(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            causal=causal,
        )
    if _fa3_varlen_func is not None and q.device.type == "cuda" and q.dtype in (torch.bfloat16, torch.float16):
        return _fa3_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            causal=causal,
            ver=3,
        )
    if _fa2_varlen_func is not None and q.device.type == "cuda":
        return _fa2_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            causal=causal,
        )
    return _sdpa_varlen_attention(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        causal=causal,
    )
