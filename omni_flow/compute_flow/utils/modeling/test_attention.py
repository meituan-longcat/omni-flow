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
