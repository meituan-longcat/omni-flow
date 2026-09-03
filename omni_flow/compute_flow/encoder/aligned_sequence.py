"""Cross-modality encoder outputs aligned to a replacement token sequence."""

from __future__ import annotations

import torch


def scatter_embeddings_by_token_id(
    embeddings: torch.Tensor,
    token_ids: torch.Tensor,
    external_token_id: int,
) -> torch.Tensor:
    """Scatter packed external embeddings into a dense token-aligned tensor."""

    if embeddings.ndim != 2:
        raise ValueError(
            "external embeddings must be [tokens, hidden], got "
            f"{tuple(embeddings.shape)}"
        )
    ids = torch.as_tensor(token_ids, dtype=torch.long, device="cpu").reshape(-1)
    external_mask = ids.eq(int(external_token_id))
    external_count = int(external_mask.sum().item())
    if external_count != int(embeddings.shape[0]):
        raise ValueError(
            "external embedding/token mismatch: "
            f"embeddings={int(embeddings.shape[0])} "
            f"tokens={external_count} sequence={int(ids.numel())}"
        )
    dense = embeddings.new_zeros((int(ids.numel()), int(embeddings.shape[1])))
    dense[external_mask.to(device=embeddings.device)] = embeddings
    return dense


def build_aligned_hash_ids(
    token_ids: torch.Tensor,
    *,
    external_token_id: int,
    content_hash: int,
) -> torch.Tensor:
    """Return token/hash IDs aligned with a dense encoder output.

    Text and wrapper positions use their real token ID. External-embedding
    positions use a content-addressed, position-salted identity so KV-prefix
    matching cannot alias repeated modality placeholder tokens.
    """

    ids = torch.as_tensor(token_ids, dtype=torch.int64, device="cpu").reshape(-1)
    hashes = ids.clone()
    positions = ids.eq(int(external_token_id)).nonzero(as_tuple=False).flatten()
    if positions.numel():
        salt = positions.to(torch.int64) * 2654435761
        hashes[positions] = (int(content_hash) ^ salt) & 0x7FFFFFFF
    return hashes.to(dtype=torch.int32).contiguous()


__all__ = ["build_aligned_hash_ids", "scatter_embeddings_by_token_id"]
