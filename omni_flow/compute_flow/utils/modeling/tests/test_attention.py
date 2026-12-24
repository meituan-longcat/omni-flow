import pytest
import torch

from omni_flow.compute_flow.utils.modeling.attention import (
    PackedSequenceMetadata,
    TritonPackedAttentionBackend,
    materialize_packed_sequence_metadata,
)


def test_packed_metadata_round_trips_cuda_graph_tensors():
    metadata = materialize_packed_sequence_metadata(
        (2, 3), token_count=5, device=torch.device("cpu")
    )

    rebuilt = PackedSequenceMetadata.from_graph_tensors(
        metadata.sequence_lengths, metadata.to_graph_tensors()
    )

    assert rebuilt.sequence_lengths == metadata.sequence_lengths
    assert rebuilt.starts is metadata.starts
    assert rebuilt.lengths is metadata.lengths
    assert rebuilt.cu_seqlens is metadata.cu_seqlens
    assert rebuilt.max_seqlen == metadata.max_seqlen
    assert rebuilt.token_count == metadata.token_count


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="requires two CUDA devices to exercise a stale current-device context",
)
def test_triton_packed_attention_guards_the_query_device():
    query = torch.randn(
        64, 2, 64, device="cuda:1", dtype=torch.bfloat16
    )
    key = torch.randn_like(query)
    value = torch.randn_like(query)
    torch.cuda.set_device(0)

    output = TritonPackedAttentionBackend().forward(
        query,
        key,
        value,
        (64,),
        causal=False,
        scale=64**-0.5,
    )
    torch.cuda.synchronize(1)

    assert output.device == query.device
    assert torch.isfinite(output).all()
    # The local guard must restore the caller's device context.
    assert torch.cuda.current_device() == 0


@pytest.mark.parametrize("lengths", [(5, 5, 5), (2, 5, 3), (5,)])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("kv_heads", [1, 4])
@pytest.mark.parametrize("value_dim", [8, 12])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_sdpa_preserves_sequence_boundaries_and_grouped_heads(lengths, causal, kv_heads, value_dim, device):
    from omni_flow.compute_flow.utils.modeling.attention import SdpaPackedAttentionBackend
    generator = torch.Generator().manual_seed(702)
    tokens = sum(lengths)
    # Views from packed projections need not be contiguous. Distinct sequence
    # values make accidental cross-request attention visible in the reference.
    packed = torch.randn(tokens, 3, 4, 8, generator=generator).to(device)
    query = packed[:, 0]
    key = packed[:, 1, :kv_heads]
    value = (packed[:, 2, :kv_heads] if value_dim == 8 else
             torch.randn(tokens, kv_heads, value_dim, generator=generator).to(device))
    actual = SdpaPackedAttentionBackend().forward(
        query, key, value, lengths, causal=causal, scale=0.3)
    offset = 0
    for length in lengths:
        q = query[offset:offset+length].transpose(0, 1).unsqueeze(0)
        k = key[offset:offset+length].repeat_interleave(4 // kv_heads, dim=1).transpose(0, 1).unsqueeze(0)
        v = value[offset:offset+length].repeat_interleave(4 // kv_heads, dim=1).transpose(0, 1).unsqueeze(0)
        expected = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=0.3)
        torch.testing.assert_close(actual[offset:offset+length], expected.squeeze(0).transpose(0, 1))
        offset += length
