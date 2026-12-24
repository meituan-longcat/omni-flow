import pytest
import torch

from omni_flow.compute_flow.encoder.aligned_sequence import (
    build_aligned_hash_ids,
    scatter_embeddings_by_token_id,
)


def test_scatter_embeddings_aligns_any_encoder_modality_to_tokens():
    embeddings = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    token_ids = torch.tensor([10, 99, 11, 99, 12], dtype=torch.int32)

    dense = scatter_embeddings_by_token_id(embeddings, token_ids, 99)

    assert dense.shape == (5, 2)
    torch.testing.assert_close(dense[[1, 3]], embeddings)
    assert not dense[[0, 2, 4]].any()


def test_scatter_embeddings_rejects_token_count_mismatch():
    with pytest.raises(ValueError, match="embedding/token mismatch"):
        scatter_embeddings_by_token_id(
            torch.zeros(2, 4), torch.tensor([99, 10]), 99
        )


def test_aligned_hashes_preserve_native_tokens_and_salt_external_rows():
    token_ids = torch.tensor([10, 99, 11, 99], dtype=torch.int32)

    hashes = build_aligned_hash_ids(
        token_ids, external_token_id=99, content_hash=1234
    )

    assert hashes.dtype == torch.int32
    assert hashes[[0, 2]].tolist() == [10, 11]
    assert hashes[1] != hashes[3]
    assert hashes[1] != 99
