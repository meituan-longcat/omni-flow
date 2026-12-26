"""Unit tests for generic SGLang online block FP8 and FA3 FP8 prefill plugins."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from omni_flow.compute_flow.llm.backends.sglang.fa3_fp8_prefill import (
    fa3_fp8_prefill_enabled,
    quantize_tensor_per_kv_head_fp8,
)
from omni_flow.compute_flow.llm.backends.sglang.online_block_fp8 import (
    OnlineBlockFp8Config,
    quantize_2d_block_fp8,
    quantize_3d_block_fp8,
)


def test_fa3_fp8_prefill_env_flag(monkeypatch):
    monkeypatch.delenv("OMNI_FLOW_FA3_FP8_PREFILL", raising=False)
    assert fa3_fp8_prefill_enabled() is False
    monkeypatch.setenv("OMNI_FLOW_FA3_FP8_PREFILL", "1")
    assert fa3_fp8_prefill_enabled() is True
    monkeypatch.setenv("OMNI_FLOW_FA3_FP8_PREFILL", "false")
    assert fa3_fp8_prefill_enabled() is False


def test_quantize_2d_and_3d_block_fp8_accuracy():
    torch.manual_seed(0)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    w2d = torch.randn(256, 384, dtype=torch.bfloat16, device=device)
    q2d, s2d = quantize_2d_block_fp8(w2d, 128, 128)
    assert q2d.shape == (256, 384) and q2d.dtype == torch.float8_e4m3fn
    assert s2d.shape == (2, 3) and s2d.dtype == torch.float32
    deq2d = (
        q2d.view(2, 128, 3, 128).float() * s2d[:, None, :, None]
    ).view(256, 384)
    assert F.cosine_similarity(deq2d.flatten(), w2d.float().flatten(), dim=0).item() > 0.995

    w3d = torch.randn(4, 256, 128, dtype=torch.bfloat16, device=device)
    q3d, s3d = quantize_3d_block_fp8(w3d, 128, 128, expert_chunk=2)
    assert q3d.shape == (4, 256, 128) and q3d.dtype == torch.float8_e4m3fn
    assert s3d.shape == (4, 2, 1) and s3d.dtype == torch.float32

    with pytest.raises(ValueError, match="divisible"):
        quantize_2d_block_fp8(torch.randn(192, 128, device=device), 128, 128)

    assert OnlineBlockFp8Config.get_name() == "online_block_fp8"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for FA3 FP8 quantizer")
def test_quantize_tensor_per_kv_head_fp8_gqa_and_mla_shapes():
    torch.manual_seed(3)
    device = torch.device("cuda:0")
    # GQA: 16 Q heads grouped into 4 KV heads, multi-sequence batch=3
    q = torch.randn(320, 16, 192, dtype=torch.bfloat16, device=device)
    q8, q_descale = quantize_tensor_per_kv_head_fp8(q, num_kv_heads=4, batch_size=3)
    assert q8.shape == q.shape and q8.dtype == torch.float8_e4m3fn
    assert q_descale.shape == (3, 4) and q_descale.dtype == torch.float32
    # Reconstruct using the shared per-KV-head scale
    scale_expanded = q_descale[0].repeat_interleave(4)[None, :, None]
    cos = F.cosine_similarity((q8.float() * scale_expanded).flatten(), q.float().flatten(), dim=0).item()
    assert cos > 0.995
