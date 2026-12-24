"""Translate compute token indices using the native allocation's rank views.

The planner indexes the canonical (first component) slot space. Independent
physical pools need not allocate the same slot numbers, even in one TP group.
These are derived compute indices; the original lease/grants own every page.
"""
from __future__ import annotations

import torch


def slot_bindings(prepared, page_size):
    """Merge immutable allocation views; never infer rank equality."""
    if type(page_size) is not int or page_size <= 0:
        raise ValueError("KV page size must be positive")
    mappings = {}
    rank_keys = None
    for item in prepared:
        canonical = item.assignment.position_slots
        ranks = item.slots_by_rank
        if not ranks:
            raise ValueError("native external KV allocation lacks rank slot views")
        if rank_keys is None:
            rank_keys = set(ranks)
        elif rank_keys != set(ranks):
            raise ValueError("native KV allocations have different rank coverage")
        for rank, slots in ranks.items():
            if len(slots) != len(canonical):
                raise ValueError("native KV rank slot count differs from canonical allocation")
            mapping = mappings.setdefault(str(rank), {})
            for source, target in zip(canonical, slots, strict=True):
                if type(source) is not int or type(target) is not int or min(source, target) < 0:
                    raise ValueError("native KV slots must be non-negative integers")
                previous = mapping.setdefault(source, target)
                if previous != target:
                    raise ValueError("ambiguous native KV slot mapping across allocations")
    if not mappings:
        raise ValueError("native KV slot bindings are empty")
    canonical = sorted(next(iter(mappings.values())))
    return {"page_size": page_size, "canonical": canonical,
            "by_rank": {rank: [mapping[slot] for slot in canonical]
                        for rank, mapping in mappings.items()}}


def validate_slot_bindings(bindings, ranks):
    """Reject incomplete collective geometry before any worker starts NCCL."""
    if bindings is None:
        raise ValueError("native KV forward requires per-rank slot bindings")
    page_size = bindings["page_size"]
    canonical = bindings["canonical"]
    by_rank = bindings["by_rank"]
    if type(page_size) is not int or page_size <= 0:
        raise ValueError("invalid native KV page size")
    if set(by_rank) != {str(rank) for rank in ranks}:
        raise ValueError("native KV slot bindings do not cover collective ranks")
    if not canonical or any(type(slot) is not int or slot < 0 for slot in canonical):
        raise ValueError("invalid canonical native KV physical slot")
    if canonical != sorted(set(canonical)):
        raise ValueError("canonical native KV slots must be sorted and unique")
    for targets in by_rank.values():
        if len(targets) != len(canonical) or any(type(slot) is not int or slot < 0 for slot in targets):
            raise ValueError("invalid native KV physical slot mapping")


def remap_token_locations(locations, bindings, rank):
    """Map both read-prefix and write-suffix indices before attention runs.

    CUDA checks stay on the worker stream: no per-forward host readback or
    synchronization. Invalid indices fail before any dependent KV operation.
    """
    if bindings is None:
        return locations
    page_size = bindings["page_size"]
    canonical = bindings["canonical"]
    targets = bindings["by_rank"].get(str(rank))
    if type(page_size) is not int or page_size <= 0:
        raise ValueError("invalid native KV page size")
    if not canonical or targets is None or len(targets) != len(canonical):
        raise ValueError("native KV slot bindings do not cover worker rank")
    if any(type(slot) is not int or slot < 0 for slot in (*canonical, *targets)):
        raise ValueError("invalid native KV physical slot")
    if canonical != sorted(set(canonical)):
        raise ValueError("canonical native KV slots must be sorted and unique")
    if locations.ndim != 1 or locations.dtype not in (torch.int32, torch.int64):
        raise ValueError("KV token locations must be a vector of integers")
    return remap_prepared_token_locations(locations, prepare_token_mapping(bindings, rank, locations.device))


def prepare_token_mapping(bindings, rank, device):
    """Own derived integer tensors only; caller retains the original MM grants."""
    canonical = bindings["canonical"]
    targets = bindings["by_rank"][str(rank)]
    source = torch.tensor(canonical, device=device, dtype=torch.int64)
    target = None if canonical == targets else torch.tensor(targets, device=device, dtype=torch.int64)
    return bindings["page_size"], source, target


def remap_prepared_token_locations(locations, mapping):
    page_size, source, target = mapping
    if locations.ndim != 1 or locations.dtype not in (torch.int32, torch.int64):
        raise ValueError("KV token locations must be a vector of integers")
    if locations.device != source.device:
        raise ValueError("prepared token mapping device changed")
    count = source.numel()
    pages = torch.div(locations, page_size, rounding_mode="floor").to(torch.int64)
    positions = torch.searchsorted(source, pages)
    bounded = positions.clamp(max=count - 1)
    torch._assert_async(torch.all((positions < count) & (source[bounded] == pages)),
                        "KV token location is outside the native allocation")
    if target is None:
        return locations
    return (target[bounded] * page_size + locations.remainder(page_size)).to(locations.dtype)
