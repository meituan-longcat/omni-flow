# SPDX-License-Identifier: Apache-2.0
"""Unit and numerical-equivalence tests for omni_flow.compute_flow.ops."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from omni_flow.compute_flow.ops.attention import (
    EXTEND_BLOCK_SPANS_CPU_KEY,
    PrefixKVCache,
    build_external_extend_plan,
    build_fa3_spans_from_cpu_metadata,
    compact_extend_attention_fwd,
    pack_varlen_extend_only_kv,
    pack_varlen_prefix_extend_kv,
    run_external_extend_attention,
)
from omni_flow.compute_flow.ops.audio import (
    SnakeBetaCoefficients,
    extract_log_mel_batched,
    quantize_pcm16,
    run_fused_snake_beta,
)
from omni_flow.compute_flow.ops.gemm import (
    hopper_bf16_gemv,
    routed_linear,
    use_hopper_bf16_gemv,
)
from omni_flow.compute_flow.ops.norm_rope import (
    apply_vision_rope_qk,
    routed_rms_norm,
)
from omni_flow.compute_flow.ops.transfer import PinnedTransferRing
from omni_flow.compute_flow.utils.attention_masks import CompactAttentionMask


def test_cpu_span_parser_normalizes_and_validates():
    parsed = build_fa3_spans_from_cpu_metadata(
        {"total": 10, "data_ptr": 1234, "spans": [(2, 4, 0), (4, 6, 0), (7, 9, 1)]},
        q_lens_cpu=[6, 4],
        p_lens_cpu=[3, 2],
        block_ids_ptr=1234,
    )
    assert parsed is not None
    full_spans, causal_spans, cu_q, cu_k, max_k = parsed
    assert full_spans == [(2, 6, 0, 9), (7, 9, 9, 14)]
    assert causal_spans == [(0, 2, 0, 5), (6, 7, 9, 12), (9, 10, 9, 15)]
    assert cu_q == [0, 6, 10]
    assert cu_k == [0, 9, 15]
    assert max_k == 9
    # Pointer mismatch fails closed to None
    assert (
        build_fa3_spans_from_cpu_metadata(
            {"total": 10, "data_ptr": 9999, "spans": [(2, 4, 0)]},
            [6, 4],
            [3, 2],
            1234,
        )
        is None
    )


def test_sglang_plugin_registers_out_of_tree_backend_and_gemv_provider():
    from omni_flow.compute_flow.llm.backends.sglang.plugin import register_sglang_extensions
    from sglang.srt.arg_groups import choices
    from sglang.srt.layers.attention import attention_registry
    from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
    from sglang.srt.layers.attention.hybrid_attn_backend import HybridAttnBackend
    from sglang.srt.layers.quantization import unquant

    register_sglang_extensions()
    assert "omni_extend" in choices.ATTENTION_BACKEND_CHOICES
    assert "omni_extend" in attention_registry.ATTENTION_BACKENDS
    assert AttentionBackend.supports_external_extend_mask is False
    assert unquant._external_hopper_bf16_gemv_provider is not None
    assert unquant._external_hopper_bf16_gemv_provider[2] is True

    prefill = SimpleNamespace(
        supports_external_extend_mask=True,
        clear_ephemeral_kv_cache=lambda: None,
        notify_req_to_token_updated=lambda: None,
    )
    decode = SimpleNamespace(
        supports_external_extend_mask=False,
        clear_ephemeral_kv_cache=lambda: None,
        notify_req_to_token_updated=lambda: None,
    )
    hybrid = object.__new__(HybridAttnBackend)
    hybrid.prefill_backend = prefill
    hybrid.decode_backend = decode
    assert hybrid.supports_external_extend_mask is True


def test_quantize_pcm16_and_batched_log_mel_cpu():
    wav = torch.tensor([-1.5, -1.0, 0.0, 0.5, 1.0, 1.5], dtype=torch.float32)
    pcm = quantize_pcm16(wav)
    assert pcm.dtype == torch.int16
    # Exact parity with (np.clip(x, -1, 1) * float32(32767.0)).astype('<i2')
    assert pcm.tolist() == [-32767, -32767, 0, 16383, 32767, 32767]

    torch.manual_seed(0)
    n_fft, hop, n_mels = 400, 160, 80
    window = torch.hann_window(n_fft)
    mel_filters = torch.randn(n_fft // 2 + 1, n_mels).abs()
    w1 = torch.randn(1600)
    w2 = torch.randn(2400)
    single1, l1 = extract_log_mel_batched(
        [w1], n_fft=n_fft, hop_length=hop, window=window, mel_filters=mel_filters,
        device="cpu", dtype=torch.float32,
    )
    single2, l2 = extract_log_mel_batched(
        [w2], n_fft=n_fft, hop_length=hop, window=window, mel_filters=mel_filters,
        device="cpu", dtype=torch.float32,
    )
    batched, lb = extract_log_mel_batched(
        [w1, w2], n_fft=n_fft, hop_length=hop, window=window, mel_filters=mel_filters,
        device="cpu", dtype=torch.float32,
    )
    assert lb == [l1[0], l2[0]]
    assert torch.allclose(batched[:, : lb[0]], single1, atol=1e-5, rtol=1e-5)
    assert torch.allclose(batched[:, lb[0] :], single2, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_routed_rms_norm_and_routed_linear_and_vision_rope():
    device = torch.device("cuda")
    torch.manual_seed(42)

    # 2D routed_rms_norm
    x = torch.randn(128, 512, device=device, dtype=torch.bfloat16)
    w_ord = torch.randn(512, device=device, dtype=torch.bfloat16)
    w_gen = torch.randn(512, device=device, dtype=torch.bfloat16)
    mask = torch.rand(128, device=device) > 0.4
    ord_idx = (~mask).nonzero(as_tuple=False).reshape(-1).contiguous()
    gen_idx = mask.nonzero(as_tuple=False).reshape(-1).contiguous()
    out = routed_rms_norm(x, w_ord, w_gen, ord_idx, gen_idx, eps=1e-6)
    x_f = x.float()
    inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    ref = torch.where(
        mask[:, None],
        (x_f * inv_rms * w_gen.float()).bfloat16(),
        (x_f * inv_rms * w_ord.float()).bfloat16(),
    )
    assert torch.allclose(out, ref, atol=2e-2, rtol=2e-2)

    # routed_linear with bias
    w1 = torch.randn(256, 512, device=device, dtype=torch.bfloat16)
    w2 = torch.randn(256, 512, device=device, dtype=torch.bfloat16)
    b1 = torch.randn(256, device=device, dtype=torch.bfloat16)
    b2 = torch.randn(256, device=device, dtype=torch.bfloat16)
    out_lin = routed_linear(x, w1, w2, ord_idx, gen_idx, b1, b2)
    ref_lin = torch.where(mask[:, None], F.linear(x, w2, b2), F.linear(x, w1, b1))
    assert torch.allclose(out_lin, ref_lin, atol=5e-2, rtol=5e-2)

    # vision RoPE QK
    q = torch.randn(32, 8, 64, device=device, dtype=torch.bfloat16)
    k = torch.randn(32, 8, 64, device=device, dtype=torch.bfloat16)
    cos = torch.randn(32, 64, device=device, dtype=torch.bfloat16)
    sin = torch.randn(32, 64, device=device, dtype=torch.bfloat16)
    q_tri, k_tri = apply_vision_rope_qk(q, k, cos, sin, in_place=False)
    q_py, k_py = apply_vision_rope_qk(q.cpu(), k.cpu(), cos.cpu(), sin.cpu(), in_place=False)
    assert torch.allclose(q_tri.cpu(), q_py, atol=2e-2, rtol=2e-2)
    assert torch.allclose(k_tri.cpu(), k_py, atol=2e-2, rtol=2e-2)

    # SnakeBeta (NCHW + NHWC)
    h = torch.randn(2, 64, 128, device=device, dtype=torch.bfloat16)
    act = SimpleNamespace(
        alpha=torch.randn(64, device=device, dtype=torch.float32),
        beta=torch.randn(64, device=device, dtype=torch.float32),
        no_div_by_zero=1e-9,
    )
    coeff = SnakeBetaCoefficients.from_activation(act)
    ref_sb = (h.float() + coeff.inverse_beta.view(1, -1, 1) * torch.sin(h.float() * coeff.alpha_scale.view(1, -1, 1)).pow(2)).bfloat16()
    out_nchw = run_fused_snake_beta(h, coeff.alpha_scale, coeff.inverse_beta)
    out_nhwc = run_fused_snake_beta(h.transpose(1, 2).contiguous().transpose(1, 2), coeff.alpha_scale, coeff.inverse_beta)
    assert torch.allclose(out_nchw, ref_sb, atol=3e-2, rtol=3e-2)
    assert torch.allclose(out_nhwc, ref_sb, atol=3e-2, rtol=3e-2)

    # PinnedTransferRing async H2D
    ring = PinnedTransferRing(dtype=torch.uint8, slots=2, initial_capacity=64)
    for step in range(6):
        src = torch.arange(step, step + 128, dtype=torch.int64)
        dst = ring.stage_h2d(src, device)
        assert torch.equal(dst.cpu(), src)
    ring.synchronize_all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_varlen_kv_pack_and_prefix_kv_cache_and_hopper_gemv():
    device = torch.device("cuda")
    torch.manual_seed(11)

    # Paged prefix + extend KV packing and extend-only update
    k_buf = torch.randn(16, 2, 64, device=device, dtype=torch.bfloat16)
    v_buf = torch.randn(16, 2, 64, device=device, dtype=torch.bfloat16)
    k_ext = torch.randn(7, 2, 64, device=device, dtype=torch.bfloat16)
    v_ext = torch.randn(7, 2, 64, device=device, dtype=torch.bfloat16)
    kv_indices = torch.tensor([5, 1, 9, 2, 12], dtype=torch.int64, device=device)
    kv_indptr = torch.tensor([0, 3, 5], dtype=torch.int32, device=device)
    cu_q = torch.tensor([0, 4, 7], dtype=torch.int32, device=device)
    cu_k = torch.tensor([0, 7, 12], dtype=torch.int32, device=device)
    k_out, v_out = pack_varlen_prefix_extend_kv(
        k_buf, v_buf, k_ext, v_ext, kv_indices, cu_q, kv_indptr, cu_k, 12, 7
    )
    expected_k = torch.cat([k_buf[kv_indices[:3]], k_ext[:4], k_buf[kv_indices[3:]], k_ext[4:]], dim=0)
    expected_v = torch.cat([v_buf[kv_indices[:3]], v_ext[:4], v_buf[kv_indices[3:]], v_ext[4:]], dim=0)
    assert torch.equal(k_out, expected_k)
    assert torch.equal(v_out, expected_v)

    k_ext2 = torch.randn_like(k_ext)
    v_ext2 = torch.randn_like(v_ext)
    pack_varlen_extend_only_kv(k_ext2, v_ext2, k_out, v_out, cu_q, kv_indptr, cu_k, 4)
    expected_k2 = torch.cat([k_buf[kv_indices[:3]], k_ext2[:4], k_buf[kv_indices[3:]], k_ext2[4:]], dim=0)
    assert torch.equal(k_out, expected_k2)

    # Hopper SM90 BF16 GEMV with and without bias
    if torch.cuda.get_device_capability(device)[0] == 9:
        assert use_hopper_bf16_gemv(1, 3584, 3584)
        x = torch.randn(1, 3584, device=device, dtype=torch.bfloat16)
        w = torch.randn(3584, 3584, device=device, dtype=torch.bfloat16)
        bias = torch.randn(3584, device=device, dtype=torch.bfloat16)
        out_no_bias = hopper_bf16_gemv(x, w)
        out_bias = hopper_bf16_gemv(x, w, bias)
        assert torch.allclose(out_no_bias, F.linear(x, w), atol=5e-2, rtol=2e-2)
        assert torch.allclose(out_bias, F.linear(x, w, bias), atol=5e-2, rtol=2e-2)

    # PrefixKVCache reuse + explicit invalidation on KV write
    cache = PrefixKVCache()
    fb = SimpleNamespace(
        extend_seq_lens_cpu=[4, 3],
        extend_prefix_lens_cpu=[3, 2],
        req_pool_indices_cpu=[0, 1],
        request_cache_input={
            "skip_kv_cache_write": True,
            "fa3_prefix_cache_id": "step-loop",
        },
    )
    plan = build_external_extend_plan(
        compact_mask=CompactAttentionMask(full_attention=True),
        forward_batch=fb,
        bs=2,
        device=device,
        prefix_kv_cache=cache,
        req_to_token_ptr=4096,
    )
    if plan.mode == "fa3_full":
        assert plan.fa3_prefix_cache_key is not None
        k1, _ = cache.get_or_pack(
            layer_id=0,
            cache_key=plan.fa3_prefix_cache_key,
            k_buf=k_buf,
            v_buf=v_buf,
            k_3d=k_ext,
            v_3d=v_ext,
            kv_indices=kv_indices,
            kv_indptr=kv_indptr,
            cu_seqlens_q=plan.fa3_cu_seqlens_q,
            cu_seqlens_k=plan.fa3_cu_seqlens_k,
            total_k=plan.fa3_total_k,
            max_seqlen_q=plan.fa3_max_seqlen_q,
            max_seqlen_k=plan.fa3_max_seqlen_k,
        )
        k2, _ = cache.get_or_pack(
            layer_id=0,
            cache_key=plan.fa3_prefix_cache_key,
            k_buf=k_buf,
            v_buf=v_buf,
            k_3d=k_ext2,
            v_3d=v_ext2,
            kv_indices=kv_indices,
            kv_indptr=kv_indptr,
            cu_seqlens_q=plan.fa3_cu_seqlens_q,
            cu_seqlens_k=plan.fa3_cu_seqlens_k,
            total_k=plan.fa3_total_k,
            max_seqlen_q=plan.fa3_max_seqlen_q,
            max_seqlen_k=plan.fa3_max_seqlen_k,
        )
        assert k1.data_ptr() == k2.data_ptr()
        cache.notify_kv_write()
        assert cache._bytes == 0


def test_stage2_shared_guidance_image_audio_and_bucketed_cg():
    import io
    import numpy as np
    from PIL import Image
    from omni_flow.compute_flow.diffusion.guidance import GuidanceInterval
    from omni_flow.compute_flow.encoder.vision_encoder.image_io import load_image_rgb_array
    from omni_flow.compute_flow.encoder.audio_encoder.audio_io import load_audio_with_rate
    from omni_flow.compute_flow.utils.cuda_graph import BucketedSequenceCUDAGraphRunner

    interval = GuidanceInterval(minimum=0.0, maximum=0.8)
    assert interval.forward_branches(
        0.5, output_branch="cond", guided_branches=("cond", "uncond")
    ) == ("cond", "uncond")
    assert interval.forward_branches(
        0.9, output_branch="cond", guided_branches=("cond", "uncond"), state_branches=("state",)
    ) == ("cond", "state")

    buf = io.BytesIO()
    Image.new("RGB", (8, 6), color=(12, 34, 56)).save(buf, format="PNG")
    arr = load_image_rgb_array(buf.getvalue())
    assert arr.shape == (6, 8, 3) and arr.dtype == np.uint8 and tuple(arr[0, 0]) == (12, 34, 56)

    wav, sr = load_audio_with_rate(np.zeros((160, 2), dtype=np.float32), default_sample_rate=24000)
    assert wav.shape == (160,) and sr == 24000

    if torch.cuda.is_available():
        runner = BucketedSequenceCUDAGraphRunner(
            forward_fn=lambda hidden, _meta, extras: hidden * 2.0 + extras["bias"],
            buckets=(16, 32),
            hidden_dim=8,
            device="cuda",
            dtype=torch.bfloat16,
            max_segment_len=16,
            extra_tensor_specs={"bias": ((8,), torch.bfloat16)},
            warmup_steps=1,
        )
        assert runner.warmup_and_capture() == (16, 32)
        x = torch.randn(10, 8, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(10, 8, device="cuda", dtype=torch.bfloat16)
        out = runner.replay(x, (6, 4), {"bias": b})
        assert out is not None
        torch.testing.assert_close(out, x * 2.0 + b)
