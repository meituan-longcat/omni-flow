# SPDX-License-Identifier: Apache-2.0
"""Process-local registry for model-owned extend attention masks.

The registry belongs to shared compute resources rather than an engine or
diffusion scheduler.  A model registers its semantic mask once; every
RequestCache adapter and the V2 external-forward endpoint dispatches through
the same immutable snapshot.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from threading import RLock
from typing import Any


COMPACT_MASK_ABI = "omni.segment_causal.v1"
FULL_EXTEND_ATTENTION_KEY = "omni_full_extend_attention"


class CustomMaskRegistryError(ValueError):
    """Raised when a custom-mask registration is malformed."""


@dataclass(frozen=True, slots=True)
class CompactAttentionMask:
    """O(E) metadata for ``causal OR same-segment`` extend attention.

    Prefix KV is always visible.  Over extend KV, ``block_ids`` promotes a
    non-negative segment to full attention, ``route_mask`` promotes all routed
    tokens into one full-attention group, ``noise_block_ids`` prevents a query
    from reading a different noisy group, and ``pad_mask`` removes padded
    query/key pairs.  Every tensor is packed in the same order as the E query
    rows and therefore stays O(E), independent of resident prefix length.

    ``full_attention`` is an explicit fast-path marker for batches whose
    entire extend window is bidirectional and whose resident prefix is fully
    visible. Backends can then select their ordinary non-causal kernel and
    avoid evaluating compact-mask predicates in every attention layer.
    """

    block_ids: Any | None = None
    route_mask: Any | None = None
    noise_block_ids: Any | None = None
    pad_mask: Any | None = None
    full_attention: bool = False
    abi: str = COMPACT_MASK_ABI

    def __post_init__(self) -> None:
        if not isinstance(self.full_attention, bool):
            raise CustomMaskRegistryError("full_attention must be boolean")
        if self.full_attention and any(
            value is not None for value in self.tensors()
        ):
            raise CustomMaskRegistryError(
                "full_attention cannot carry restrictive compact metadata"
            )

    def tensors(self) -> tuple[Any | None, ...]:
        return (
            self.block_ids,
            self.route_mask,
            self.noise_block_ids,
            self.pad_mask,
        )


def compact_segments_are_full_attention(
    metadata: CompactAttentionMask,
    qo_indptr: Any,
) -> bool:
    """Return whether every packed query segment has no effective restriction.

    This recognizes the common diffusion case where each scheduler batch row
    is one homogeneous full-attention block. Separate rows are already
    isolated by the attention batch ABI, so constant noise-group metadata does
    not require per-tile predicates.
    """

    if metadata.full_attention:
        return True
    import torch

    offsets = qo_indptr.tolist()
    if len(offsets) < 2:
        return False
    block_flat = metadata.block_ids.reshape(-1) if metadata.block_ids is not None else None
    route_flat = metadata.route_mask.reshape(-1).bool() if metadata.route_mask is not None else None
    noise_flat = metadata.noise_block_ids.reshape(-1) if metadata.noise_block_ids is not None else None
    pad_flat = metadata.pad_mask.reshape(-1).bool() if metadata.pad_mask is not None else None
    if block_flat is None and route_flat is None:
        return False
    conditions = []
    for start, end in zip(offsets[:-1], offsets[1:], strict=True):
        if end <= start:
            return False
        promoted = None
        if block_flat is not None:
            block = block_flat[start:end]
            promoted = (block[0] >= 0) & torch.all(block == block[0])
        if route_flat is not None:
            route_ok = torch.all(route_flat[start:end])
            promoted = route_ok if promoted is None else (promoted | route_ok)
        segment_ok = promoted
        if noise_flat is not None:
            noise = noise_flat[start:end]
            all_global = torch.all(noise.lt(0))
            one_group = (noise[0] >= 0) & torch.all(noise.eq(noise[0]))
            segment_ok = segment_ok & (all_global | one_group)
        if pad_flat is not None:
            segment_ok = segment_ok & torch.all(pad_flat[start:end])
        conditions.append(segment_ok)
    if not conditions:
        return False
    combined = conditions[0] if len(conditions) == 1 else torch.stack(conditions).all()
    return bool(combined.item())


CustomMaskBuilder = Callable[[Any, Any, int, Any], Any]


def materialize_compact_attention_mask(
    metadata: CompactAttentionMask,
    qo_indptr: Any,
    seq_lens: Any,
    extend_lens: Any,
) -> tuple[Any, Any]:
    """E x L materializer for numerical oracles and explicitly dense mixed batches."""

    import torch

    tensors = tuple(value for value in metadata.tensors() if value is not None)
    if not tensors and not metadata.full_attention:
        raise CustomMaskRegistryError("compact attention metadata is empty")
    device = tensors[0].device if tensors else qo_indptr.device
    offsets = qo_indptr.tolist()
    rows = []
    lengths = []
    for row, (seq_len, extend_len) in enumerate(
        zip(seq_lens.tolist(), extend_lens.tolist(), strict=True)
    ):
        seq_len, extend_len = int(seq_len), int(extend_len)
        prefix_len = seq_len - extend_len
        if extend_len <= 0 or prefix_len < 0:
            raise CustomMaskRegistryError(
                f"invalid compact mask row: seq={seq_len} extend={extend_len}"
            )
        sl = slice(offsets[row], offsets[row + 1])
        index = torch.arange(extend_len, device=device)
        allowed = (
            torch.ones((extend_len, extend_len), dtype=torch.bool, device=device)
            if metadata.full_attention
            else index[:, None] >= index[None, :]
        )
        if metadata.block_ids is not None:
            block = metadata.block_ids.reshape(-1)[sl]
            allowed |= (block[:, None] == block[None, :]) & (block[:, None] >= 0)
        if metadata.route_mask is not None:
            route = metadata.route_mask.reshape(-1)[sl].bool()
            allowed |= route[:, None] & route[None, :]
        if metadata.noise_block_ids is not None:
            noise = metadata.noise_block_ids.reshape(-1)[sl]
            allowed &= (noise[None, :] < 0) | (
                noise[:, None] == noise[None, :]
            )
        if metadata.pad_mask is not None:
            valid = metadata.pad_mask.reshape(-1)[sl].bool()
            allowed &= valid[:, None] & valid[None, :]
        dense = torch.zeros((extend_len, seq_len), dtype=torch.bool, device=device)
        dense[:, :prefix_len] = True
        dense[:, prefix_len:] = allowed
        rows.append(dense.flatten())
        lengths.append(dense.numel())
    packed = torch.cat(rows)
    indptr = torch.zeros(len(rows) + 1, dtype=torch.int64, device=device)
    indptr[1:] = torch.as_tensor(lengths, dtype=torch.int64, device=device).cumsum(0)
    return packed, indptr


_LOCK = RLock()
_BUILDERS: dict[str, CustomMaskBuilder] = {}


def register_custom_mask(name: str, builder: CustomMaskBuilder) -> None:
    """Insert or replace one named builder without importing a role backend."""

    if not isinstance(name, str) or not name.strip():
        raise CustomMaskRegistryError("custom-mask name must be non-empty")
    if not callable(builder):
        raise CustomMaskRegistryError("custom-mask builder must be callable")
    with _LOCK:
        _BUILDERS[name] = builder


def custom_mask_builders() -> tuple[tuple[str, CustomMaskBuilder], ...]:
    """Return an ordered snapshot safe to iterate during a forward."""

    with _LOCK:
        return tuple(_BUILDERS.items())


def dispatch_custom_mask(
    forward_batch: Any,
    qo_indptr: Any,
    bs: int,
    context: Any,
) -> Any:
    """Run registered builders until one claims the current batch.

    Builders may return the compact ABI or the legacy ``(mask, indptr)`` pair.
    The legacy form remains available for unrelated models while diffusion-v2
    adapters migrate without an all-at-once dependency.
    """

    for _name, builder in custom_mask_builders():
        result = builder(forward_batch, qo_indptr, bs, context)
        if isinstance(result, CompactAttentionMask):
            return result
        if result is not None:
            mask, _mask_indptr = result
            if mask is not None:
                return result
    return None, None


__all__ = (
    "CustomMaskBuilder",
    "CustomMaskRegistryError",
    "COMPACT_MASK_ABI",
    "CompactAttentionMask",
    "compact_segments_are_full_attention",
    "FULL_EXTEND_ATTENTION_KEY",
    "dispatch_custom_mask",
    "materialize_compact_attention_mask",
    "register_custom_mask",
    "custom_mask_builders",
)
