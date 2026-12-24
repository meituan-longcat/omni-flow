from types import SimpleNamespace
import unittest
import torch
from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd
from omni_flow.compute_flow.ops.attention import (
    PrefixKVCache,
    build_external_extend_plan,
    compact_extend_attention_fwd,
    run_external_extend_attention,
)
from omni_flow.compute_flow.utils.attention_masks import CompactAttentionMask

def get_device():
    return "cuda"

@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for mask kernel comparison")
class TestCompactMaskKernels(unittest.TestCase):
    def test_compact_segment_mask_matches_dense_for_both_extend_kernels(self):
        device = get_device()
        torch.manual_seed(7)
        prefix_lens = torch.tensor([2, 3], dtype=torch.int32, device=device)
        extend_lens = torch.tensor([5, 4], dtype=torch.int32, device=device)
        qo_indptr = torch.tensor([0, 5, 9], dtype=torch.int32, device=device)
        kv_indptr = torch.tensor([0, 2, 5], dtype=torch.int32, device=device)
        kv_indices = torch.arange(5, dtype=torch.int64, device=device)
        total_extend, heads, kv_heads, dim = 9, 4, 2, 32
        q = torch.randn(total_extend, heads, dim, device=device, dtype=torch.float16)
        k = torch.randn(total_extend, kv_heads, dim, device=device, dtype=torch.float16)
        v = torch.randn_like(k)
        k_buffer = torch.randn(14, kv_heads, dim, device=device, dtype=torch.float16)
        v_buffer = torch.randn_like(k_buffer)
        k_buffer[5:] = k
        v_buffer[5:] = v

        block_ids = torch.tensor(
            [11, 11, 11, -1, -1, 21, 21, -1, -1],
            dtype=torch.int64, device=device,
        )
        route_mask = torch.tensor(
            [0, 0, 0, 1, 1, 0, 0, 1, 1], dtype=torch.bool, device=device
        )
        noise_ids = torch.tensor(
            [3, 3, 3, -1, -1, 4, 4, -1, -1],
            dtype=torch.int64, device=device,
        )
        pad_mask = torch.tensor(
            [1, 1, 1, 1, 0, 1, 1, 1, 1], dtype=torch.bool, device=device
        )
        compact = CompactAttentionMask(
            block_ids=block_ids, route_mask=route_mask,
            noise_block_ids=noise_ids, pad_mask=pad_mask,
        )

        dense_rows, dense_lengths = [], []
        for row in range(2):
            left, right = int(qo_indptr[row]), int(qo_indptr[row + 1])
            extend = right - left
            index = torch.arange(extend, device=device)
            block, route = block_ids[left:right], route_mask[left:right]
            noise, valid = noise_ids[left:right], pad_mask[left:right]
            local = (index[:, None] >= index[None, :]) | (
                (block[:, None] == block[None, :]) & (block[:, None] >= 0)
            ) | (route[:, None] & route[None, :])
            local &= (noise[None, :] < 0) | (noise[:, None] == noise[None, :])
            local &= valid[:, None] & valid[None, :]
            dense = torch.ones(
                extend, int(prefix_lens[row]) + extend,
                dtype=torch.bool, device=device,
            )
            dense[:, int(prefix_lens[row]):] = local
            dense_rows.append(dense.flatten())
            dense_lengths.append(dense.numel())
        dense_mask = torch.cat(dense_rows)
        mask_indptr = torch.tensor(
            [0, dense_lengths[0], sum(dense_lengths)],
            dtype=torch.int64, device=device,
        )

        dense_out, compact_out = torch.empty_like(q), torch.empty_like(q)
        common = dict(
            q_extend=q, k_extend=k, v_extend=v,
            k_buffer=k_buffer, v_buffer=v_buffer,
            qo_indptr=qo_indptr, kv_indptr=kv_indptr, kv_indices=kv_indices,
            is_causal=False, max_len_extend=5, k_scale=1.0, v_scale=1.0,
        )
        extend_attention_fwd(
            o_extend=dense_out, custom_mask=dense_mask,
            mask_indptr=mask_indptr, **common,
        )
        compact_extend_attention_fwd(
            q_extend=q,
            k_extend=k,
            v_extend=v,
            o_extend=compact_out,
            k_buffer=k_buffer,
            v_buffer=v_buffer,
            qo_indptr=qo_indptr,
            kv_indptr=kv_indptr,
            kv_indices=kv_indices,
            compact_mask=compact,
            max_len_extend=5,
            sm_scale=1.0 / (dim ** 0.5),
        )
        self.assertTrue(torch.allclose(dense_out, compact_out, rtol=2e-3, atol=2e-3))

        # Also verify FA3 segmented + full_attention paths match dense oracle.
        for mode_name, mask_obj, use_block in (
            ("full", CompactAttentionMask(full_attention=True), False),
            (
                "segmented",
                CompactAttentionMask(
                    block_ids=torch.tensor(
                        [-1, 0, 0, 0, -1, 1, 1, -1, -1],
                        dtype=torch.int64,
                        device=device,
                    )
                ),
                True,
            ),
        ):
            rows_m, lens_m = [], []
            for row in range(2):
                left, right = int(qo_indptr[row]), int(qo_indptr[row + 1])
                ext = right - left
                idx = torch.arange(ext, device=device)
                if not use_block:
                    loc = torch.ones((ext, ext), dtype=torch.bool, device=device)
                else:
                    blk = mask_obj.block_ids[left:right]
                    loc = (idx[:, None] >= idx[None, :]) | (
                        (blk[:, None] == blk[None, :]) & (blk[:, None] >= 0)
                    )
                full_row = torch.ones(
                    ext, int(prefix_lens[row]) + ext, dtype=torch.bool, device=device
                )
                full_row[:, int(prefix_lens[row]) :] = loc
                rows_m.append(full_row.flatten())
                lens_m.append(full_row.numel())
            ref_out = torch.empty_like(q)
            extend_attention_fwd(
                o_extend=ref_out,
                custom_mask=torch.cat(rows_m),
                mask_indptr=torch.tensor([0, lens_m[0], sum(lens_m)], dtype=torch.int64, device=device),
                **common,
            )
            fb = SimpleNamespace(
                extend_seq_lens_cpu=[5, 4],
                extend_prefix_lens_cpu=[2, 3],
                request_cache_input={},
            )
            plan = build_external_extend_plan(
                compact_mask=mask_obj,
                forward_batch=fb,
                bs=2,
                device=device,
                prefix_kv_cache=PrefixKVCache(),
                min_segmented_seq_len=1,
            )
            act_out = torch.empty_like(q)
            run_external_extend_attention(
                plan=plan,
                q=q,
                k=k,
                v=v,
                o=act_out,
                k_buffer=k_buffer,
                v_buffer=v_buffer,
                qo_indptr=qo_indptr,
                kv_indptr=kv_indptr,
                kv_indices=kv_indices,
                max_len_extend=5,
                scaling=1.0 / (dim ** 0.5),
                layer_id=0,
                tp_q_head_num=heads,
                tp_k_head_num=kv_heads,
                tp_v_head_num=kv_heads,
                qk_head_dim=dim,
                v_head_dim=dim,
                prefix_kv_cache=PrefixKVCache(),
            )
            self.assertTrue(
                torch.allclose(ref_out, act_out, rtol=3e-3, atol=3e-3),
                f"mismatch for {mode_name} (plan.mode={plan.mode})",
            )

    def test_deterministic_compact_extend_is_bitwise_invariant_to_prefix_split(self):
        device = get_device()
        torch.manual_seed(17)
        total_len, heads, kv_heads, dim = 320, 4, 2, 128
        q = torch.randn(total_len, heads, dim, device=device, dtype=torch.bfloat16)
        k = torch.randn(total_len, kv_heads, dim, device=device, dtype=torch.bfloat16)
        v = torch.randn_like(k)
        k_buffer = k.clone()
        v_buffer = v.clone()
        block_ids = torch.full((total_len,), -1, dtype=torch.int64, device=device)
        block_ids[150:220] = 7
        block_ids[240:290] = 9

        ref_out = torch.empty_like(q)
        compact_extend_attention_fwd(
            q_extend=q,
            k_extend=k,
            v_extend=v,
            o_extend=ref_out,
            k_buffer=k_buffer,
            v_buffer=v_buffer,
            qo_indptr=torch.tensor([0, total_len], dtype=torch.int32, device=device),
            kv_indptr=torch.tensor([0, 0], dtype=torch.int32, device=device),
            kv_indices=torch.empty((0,), dtype=torch.int64, device=device),
            compact_mask=CompactAttentionMask(block_ids=block_ids),
            max_len_extend=total_len,
            sm_scale=1.0 / (dim ** 0.5),
            deterministic=True,
        )

        for prefix_len in (1, 17, 63, 64, 65, 127, 128, 131, 150, 220):
            ext_len = total_len - prefix_len
            split_out = torch.empty((ext_len, heads, dim), device=device, dtype=torch.bfloat16)
            compact_extend_attention_fwd(
                q_extend=q[prefix_len:].contiguous(),
                k_extend=k[prefix_len:].contiguous(),
                v_extend=v[prefix_len:].contiguous(),
                o_extend=split_out,
                k_buffer=k_buffer,
                v_buffer=v_buffer,
                qo_indptr=torch.tensor([0, ext_len], dtype=torch.int32, device=device),
                kv_indptr=torch.tensor([0, prefix_len], dtype=torch.int32, device=device),
                kv_indices=torch.arange(prefix_len, dtype=torch.int64, device=device),
                compact_mask=CompactAttentionMask(block_ids=block_ids[prefix_len:].contiguous()),
                max_len_extend=ext_len,
                sm_scale=1.0 / (dim ** 0.5),
                deterministic=True,
            )
            self.assertTrue(
                torch.equal(ref_out[prefix_len:], split_out),
                f"non-bitwise output at prefix_len={prefix_len}, max_diff={(ref_out[prefix_len:] - split_out).abs().max().item()}",
            )



def test_required_mask_cannot_silently_use_causal_fallback(monkeypatch):
    import pytest
    from omni_flow.compute_flow.llm.backends.sglang.attention_backend import _resolve_external_mask
    from omni_flow.compute_flow.utils import attention_masks as mask_registry

    monkeypatch.setattr(mask_registry, "dispatch_custom_mask", lambda *args, **kwargs: (None, None))
    backend = SimpleNamespace(device="cpu", mask_indptr=None, enable_deterministic=False)
    batch = SimpleNamespace(request_cache_input={'custom_mask_required': True})
    with pytest.raises(RuntimeError, match='was not built'):
        _resolve_external_mask(backend, batch, None, 1)


def test_compact_metadata_requires_exact_packed_rows(monkeypatch):
    import pytest
    from omni_flow.compute_flow.llm.backends.sglang.attention_backend import _resolve_external_mask
    from omni_flow.compute_flow.utils import attention_masks as mask_registry

    current = [CompactAttentionMask(block_ids=torch.arange(2))]
    monkeypatch.setattr(mask_registry, "dispatch_custom_mask", lambda *args, **kwargs: current[0])
    backend = SimpleNamespace(device='cpu', mask_indptr=None, enable_deterministic=False)
    batch = SimpleNamespace(request_cache_input={'custom_mask_required': True}, extend_num_tokens=3)
    with pytest.raises(RuntimeError, match='expected 3'):
        _resolve_external_mask(backend, batch, torch.tensor([0, 3]), 1)
    current[0] = CompactAttentionMask(block_ids=torch.arange(3))
    mask, indptr, compact = _resolve_external_mask(backend, batch, torch.tensor([0, 3]), 1)
    assert mask is None and indptr is None
    assert compact.block_ids.dtype == torch.int64 and compact.block_ids.is_contiguous()


def test_required_dynamic_mask_is_ineligible_for_both_graph_kinds():
    from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import PrefillCudaGraphRunner
    from sglang.srt.model_executor.runner.decode_cuda_graph_runner import DecodeCudaGraphRunner

    batch = SimpleNamespace(request_cache_input={'custom_mask_required': True})
    assert not PrefillCudaGraphRunner.can_run_graph(SimpleNamespace(), batch)
    decode_runner = SimpleNamespace(model_runner=SimpleNamespace(model=SimpleNamespace()))
    assert not DecodeCudaGraphRunner.can_run_graph(decode_runner, batch)


def test_required_mask_rejects_backend_without_contract_before_forward():
    import pytest
    from sglang.srt.integration.request_runtime import request_forward_lifecycle

    @request_forward_lifecycle
    def forward(runner, batch):
        raise AssertionError('must not execute a causal fallback')
    runner = SimpleNamespace(attn_backend=SimpleNamespace(), request_cache=None)
    batch = SimpleNamespace(request_cache_input={'custom_mask_required': True})
    with pytest.raises(RuntimeError, match='cannot apply'):
        forward(runner, batch)


def test_external_cache_prefill_graph_setup_stays_eager_before_capture():
    from types import SimpleNamespace
    from sglang.srt.model_executor.model_runner_components.cuda_graph_setup import capture_prefill_graph

    eager = object()
    runner = SimpleNamespace(request_cache=object(), is_draft_worker=False)
    result = capture_prefill_graph(model_runner=runner, eager_runner=eager)
    assert result.runner is eager
    assert result.memory_usage_gb == 0
