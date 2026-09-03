"""Shared runtime primitives for hook-backed modality encoders."""

from .aligned_sequence import (
    build_aligned_hash_ids,
    scatter_embeddings_by_token_id,
)
from .hook import EncoderHookBase
from .role import BatchedEncoderRoleBase, EncoderBatchMember

__all__ = [
    "BatchedEncoderRoleBase",
    "EncoderBatchMember",
    "EncoderHookBase",
    "build_aligned_hash_ids",
    "scatter_embeddings_by_token_id",
]
