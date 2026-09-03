"""Shared sparse-conditioning helpers for TTS prompt preparation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch


# Deliberately outside the vocabularies used by Qwen3-TTS and Fish Speech,
# while remaining a positive signed int32 value accepted by SGLang's radix
# cache.  Model forward replaces this row before any vocabulary lookup.
TTS_CONDITION_TOKEN_ID = 2_000_000_001


@dataclass(frozen=True)
class ConditioningSpan:
    offset: int
    embedding: torch.Tensor

    @property
    def length(self) -> int:
        return int(self.embedding.shape[0])


def split_conditioning_spans(
    input_ids: Iterable[int], embeddings: torch.Tensor
) -> list[ConditioningSpan]:
    """Split dense engine output into contiguous special-conditioning spans."""
    ids = [int(token) for token in input_ids]
    if embeddings.ndim != 2 or embeddings.shape[0] != len(ids):
        raise ValueError(
            "conditioning embeddings must have shape [len(input_ids), hidden_size]"
        )

    spans: list[ConditioningSpan] = []
    start: int | None = None
    for index, token in enumerate([*ids, -1]):
        is_condition = token == TTS_CONDITION_TOKEN_ID
        if is_condition and start is None:
            start = index
        elif not is_condition and start is not None:
            spans.append(ConditioningSpan(start, embeddings[start:index]))
            start = None
    return spans


__all__ = [
    "ConditioningSpan",
    "TTS_CONDITION_TOKEN_ID",
    "split_conditioning_spans",
]
