# SPDX-License-Identifier: Apache-2.0
"""Small eager attention oracle with lazy tensor-runtime imports."""

from __future__ import annotations

import math
from collections.abc import Sequence

from .layout import AttentionLayout


class ReferenceAttentionError(RuntimeError):
    """Raised when tensors cannot realize a declared attention layout."""


def _torch():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - exercised by import smoke
        raise ReferenceAttentionError(
            "reference attention requires PyTorch at execution time"
        ) from exc
    return torch


def gather_paged_kv(
    page_pool: object,
    page_ids: Sequence[int],
    *,
    page_size: int,
    logical_tokens: int,
):
    """Gather ordered GP pages into a contiguous numerical-oracle tensor."""

    torch = _torch()
    if not isinstance(page_pool, torch.Tensor) or page_pool.ndim < 2:
        raise ReferenceAttentionError(
            "page_pool must be a tensor shaped [pages, page_size, ...]"
        )
    if isinstance(page_size, bool) or not isinstance(page_size, int) or page_size <= 0:
        raise ReferenceAttentionError("page_size must be positive")
    if page_pool.shape[1] != page_size:
        raise ReferenceAttentionError("page_size differs from page pool shape")
    ids = tuple(page_ids)
    if not ids or any(
        isinstance(page_id, bool)
        or not isinstance(page_id, int)
        or not 0 <= page_id < page_pool.shape[0]
        for page_id in ids
    ):
        raise ReferenceAttentionError("page_ids are outside the page pool")
    capacity = len(ids) * page_size
    if (
        isinstance(logical_tokens, bool)
        or not isinstance(logical_tokens, int)
        or not 0 < logical_tokens <= capacity
    ):
        raise ReferenceAttentionError(
            "logical_tokens must fit the selected physical pages"
        )
    index = torch.tensor(ids, dtype=torch.long, device=page_pool.device)
    selected = page_pool.index_select(0, index)
    return selected.flatten(0, 1)[:logical_tokens]


def materialize_visibility_mask(layout: AttentionLayout, *, device: object = None):
    """Return ``[query_tokens, total_tokens]`` boolean visibility."""

    if not isinstance(layout, AttentionLayout):
        raise ReferenceAttentionError("layout must be AttentionLayout")
    torch = _torch()
    query_indexes: list[int] = []
    offset = 0
    for segment in layout.segments:
        if segment.query:
            query_indexes.extend(range(offset, offset + segment.length))
        offset += segment.length
    rows = [
        [
            layout.visible(query_index, key_index)
            for key_index in range(layout.total_tokens)
        ]
        for query_index in query_indexes
    ]
    return torch.tensor(rows, dtype=torch.bool, device=device)


def reference_attention(
    query: object,
    key: object,
    value: object,
    layout: AttentionLayout,
    *,
    scale: float | None = None,
):
    """Compute dense FP32-softmax attention for correctness comparisons.

    Tensor ABI is ``[batch, heads, tokens, head_dim]``.  Query tokens are the
    concatenation of layout segments whose ``query`` flag is set; K/V include
    every layout segment.  The result is cast back to the query dtype.
    """

    torch = _torch()
    tensors = (query, key, value)
    if not all(isinstance(item, torch.Tensor) and item.ndim == 4 for item in tensors):
        raise ReferenceAttentionError("Q/K/V must be rank-4 tensors")
    if query.shape[0:2] != key.shape[0:2] or key.shape[0:3] != value.shape[0:3]:
        raise ReferenceAttentionError("Q/K/V batch, head, and K/V token axes differ")
    if query.shape[-1] != key.shape[-1]:
        raise ReferenceAttentionError("Q and K head dimensions differ")
    if query.shape[-2] != layout.query_tokens:
        raise ReferenceAttentionError("query token count differs from attention layout")
    if key.shape[-2] != layout.total_tokens:
        raise ReferenceAttentionError("KV token count differs from attention layout")
    if query.device != key.device or key.device != value.device:
        raise ReferenceAttentionError("Q/K/V must be on the same device")
    if scale is None:
        scale = 1.0 / math.sqrt(query.shape[-1])
    if (
        isinstance(scale, bool)
        or not isinstance(scale, (int, float))
        or not math.isfinite(float(scale))
        or scale <= 0
    ):
        raise ReferenceAttentionError("scale must be finite and positive")
    logits = torch.matmul(query.float(), key.float().transpose(-2, -1)) * float(scale)
    mask = materialize_visibility_mask(layout, device=query.device)
    logits = logits.masked_fill(~mask[None, None, :, :], float("-inf"))
    probabilities = torch.softmax(logits, dim=-1)
    return torch.matmul(probabilities, value.float()).to(dtype=query.dtype)


__all__ = (
    "ReferenceAttentionError",
    "gather_paged_kv",
    "materialize_visibility_mask",
    "reference_attention",
)
