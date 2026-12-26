"""Unit tests for shared fused FP8/Triton ops and sequence-parallel utilities."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from omni_flow.compute_flow.utils.modeling.attention import (
    create_attention_backend,
    materialize_packed_sequence_metadata,
)
from omni_flow.compute_flow.utils.modeling.fused_ops import (
    fp8_scaled_linear,
    fused_add_rmsnorm_fp8_quant,
    fused_rmsnorm_fp8_quant,
    has_fp8_scaled_mm,
    has_fused_triton_ops,
    quantize_linear_weight_block_fp8,
    quantize_linear_weight_fp8,
)
from omni_flow.compute_flow.utils.modeling.sequence_parallel import (
    plan_work_balanced_partition,
)


def test_plan_work_balanced_partition_covers_all_tokens():
    lengths = [256, 512, 1024]
    plan = plan_work_balanced_partition(lengths, num_devices=2)
    assert len(plan) == 2
    assigned = sorted(idx for bucket in plan for idx in bucket)
    assert assigned == list(range(len(lengths)))


@pytest.mark.skipif(
    not (torch.cuda.is_available() and has_fused_triton_ops()),
    reason="CUDA + Triton required",
)
def test_fused_add_rmsnorm_fp8_quant_matches_reference():
    torch.manual_seed(0)
    device = torch.device("cuda:0")
    tokens, hidden = 64, 512
    residual = torch.randn(tokens, hidden, dtype=torch.bfloat16, device=device)
    delta = torch.randn(tokens, hidden, dtype=torch.bfloat16, device=device)
    weight = torch.randn(hidden, dtype=torch.bfloat16, device=device)
    eps = 1e-6

    updated_res = residual + delta
    norm_ref = updated_res.float() * torch.rsqrt(
        updated_res.float().pow(2).mean(dim=-1, keepdim=True) + eps
    ) * weight.float()

    hs_inplace = residual.clone()
    q_fp8 = torch.empty((tokens, hidden), dtype=torch.float8_e4m3fn, device=device)
    scale = torch.empty((tokens, 1), dtype=torch.float32, device=device)
    fused_add_rmsnorm_fp8_quant(hs_inplace, delta, weight, eps, q_fp8, scale)
    assert torch.allclose(hs_inplace, updated_res, atol=1e-2, rtol=1e-2)
    dequant = q_fp8.float() * scale
    cos = F.cosine_similarity(dequant.flatten(), norm_ref.flatten(), dim=0).item()
    assert cos > 0.995

    q2 = torch.empty((tokens, hidden), dtype=torch.float8_e4m3fn, device=device)
    s2 = torch.empty((tokens, 1), dtype=torch.float32, device=device)
    fused_rmsnorm_fp8_quant(updated_res, weight, eps, q2, s2)
    cos2 = F.cosine_similarity((q2.float() * s2).flatten(), norm_ref.flatten(), dim=0).item()
    assert cos2 > 0.995


@pytest.mark.skipif(
    not (torch.cuda.is_available() and has_fp8_scaled_mm()),
    reason="CUDA Hopper+ FP8 scaled_mm required",
)
def test_quantize_linear_weight_fp8_and_block_fp8_shapes():
    torch.manual_seed(1)
    device = torch.device("cuda:0")
    weight = torch.randn(256, 512, dtype=torch.bfloat16, device=device)
    act = torch.randn(32, 512, dtype=torch.bfloat16, device=device)

    qw = quantize_linear_weight_fp8(weight)
    out = fp8_scaled_linear(act, qw)
    ref = F.linear(act, weight)
    cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
    assert cos > 0.99

    bw = quantize_linear_weight_block_fp8(weight)
    assert bw.weight_q.shape == (256, 512)
    assert bw.scale_inv.shape == (2, 4)
    assert bw.out_features == 256


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fa3_fp8_multi_sequence_batch_attention():
    device = torch.device("cuda:0")
    try:
        backend_fp8 = create_attention_backend("fa3_fp8", device=device)
        backend_bf16 = create_attention_backend("fa3", device=device)
    except Exception:
        pytest.skip("FA3 FP8 not available on this host")
    torch.manual_seed(2)
    lens = [64, 96, 80]
    total = sum(lens)
    heads, dim = 8, 128
    q = torch.randn(total, heads, dim, dtype=torch.bfloat16, device=device)
    k = torch.randn(total, heads, dim, dtype=torch.bfloat16, device=device)
    v = torch.randn(total, heads, dim, dtype=torch.bfloat16, device=device)
    meta = materialize_packed_sequence_metadata(
        tuple(lens),
        token_count=total,
        device=device,
    )

    out_fp8 = backend_fp8.forward(q, k, v, meta, causal=False, scale=dim**-0.5)
    out_bf16 = backend_bf16.forward(q, k, v, meta, causal=False, scale=dim**-0.5)
    assert out_fp8.shape == out_bf16.shape
    cos = F.cosine_similarity(out_fp8.float().flatten(), out_bf16.float().flatten(), dim=0).item()
    assert cos > 0.99
