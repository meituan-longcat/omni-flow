"""Validated, slot-independent plans for paged-memory tier transfers.

``PagedMemory.gen_page_memory_map`` intentionally exposes a physical address
key ``(sub_names, slot, slice)``.  That key is useful to callers returning IPC
allocation information, but it is not a tensor's logical identity across two
storage tiers: source and destination slots are normally different.

This module keeps the public map format unchanged and builds a private transfer
inventory one ``PagedMemory`` at a time.  Physical slot numbers and registration
order are removed from component identity while tensor-shard metadata is kept,
so TP shards remain distinct and PD replicas remain interchangeable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import torch

from omni_flow.data_flow.global_params_memory_pool.paged_memory import PagedMemory


def _as_tuple(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return tuple(_as_tuple(item) for item in value)
    if isinstance(value, dict):
        return tuple(sorted((_as_tuple(key), _as_tuple(item))
                            for key, item in value.items()))
    return value


@dataclass(frozen=True)
class LogicalMemoryKey:
    """Device- and slot-independent identity of one logical tensor shard."""

    sub_names_schema: Tuple[Any, ...]
    slice_names_schema: Tuple[Any, ...]
    mid_shape: Tuple[int, ...]
    post_shape: Tuple[int, ...]
    dtype: str
    page_size: int


def logical_memory_key(paged_memory: PagedMemory) -> LogicalMemoryKey:
    """Return the canonical logical identity shared by tier replicas."""

    meta = paged_memory.layout_meta
    return LogicalMemoryKey(
        sub_names_schema=_as_tuple(
            getattr(meta, "sub_names_list", None) or ()),
        slice_names_schema=_as_tuple(
            getattr(meta, "slice_names_list", None) or ()),
        mid_shape=tuple(getattr(meta, "mid_shape", ()) or ()),
        post_shape=tuple(getattr(meta, "post_shape", ()) or ()),
        dtype=str(getattr(meta, "dtype", "")),
        page_size=int(getattr(meta, "page_size", 0) or 0),
    )


@dataclass(frozen=True)
class ComponentKey:
    """One tensor component within a logical shard, never including a slot."""

    memory: LogicalMemoryKey
    semantic_key: Any
    ordinal: int


@dataclass
class TensorEndpoint:
    paged_memory_index: int
    slot_id: int
    tensor: torch.Tensor
    paged_memory: PagedMemory


@dataclass(frozen=True)
class PageRoute:
    page_id: int
    source_slot: int
    destination_slot: int


@dataclass
class TransferOp:
    page_id: int
    component: ComponentKey
    source: TensorEndpoint
    destination: TensorEndpoint


@dataclass
class TransferPlan:
    """A complete plan.  Holding the plan also keeps every tensor view alive."""

    routes: List[PageRoute]
    operations: List[TransferOp]
    destination_locations: Set[int]


def _validate_slot(paged_memory: PagedMemory, slot_id: int, role: str) -> None:
    page_count = int(getattr(paged_memory, "page_count", 0))
    if slot_id < 0 or slot_id >= page_count:
        raise RuntimeError(
            f"{role} slot {slot_id} is outside PagedMemory page_count={page_count}"
        )


def _semantic_raw_key(raw_key: Any, expected_slot: int) -> Any:
    """Strip a physical slot from the standard wire key.

    Some unit-test/legacy PagedMemory duck types expose an opaque key instead
    of the standard three-tuple.  Such keys are still normalized and compared
    exactly; production keys additionally validate their embedded slot.
    """

    if isinstance(raw_key, tuple) and len(raw_key) == 3:
        sub_names, physical_slot, selector = raw_key
        if physical_slot != expected_slot:
            raise RuntimeError(
                "PagedMemory returned a tensor for physical slot "
                f"{physical_slot}, expected {expected_slot}"
            )
        return (_as_tuple(sub_names), _as_tuple(selector))
    return _as_tuple(raw_key)


def _page_inventory(
    paged_memories: Sequence[PagedMemory],
    slot_id: int,
    role: str,
) -> Dict[ComponentKey, List[TensorEndpoint]]:
    inventory: Dict[ComponentKey, List[TensorEndpoint]] = {}
    for memory_index, paged_memory in enumerate(paged_memories):
        _validate_slot(paged_memory, slot_id, role)
        tensor_map = PagedMemory.gen_page_memory_map(
            [paged_memory], [slot_id]
        )
        if not tensor_map:
            raise RuntimeError(
                f"{role} PagedMemory index={memory_index} produced an empty "
                f"tensor map for slot={slot_id}"
            )
        memory_key = logical_memory_key(paged_memory)
        for raw_key, tensors in tensor_map.items():
            if not isinstance(tensors, (list, tuple)) or not tensors:
                raise RuntimeError(
                    f"{role} component {raw_key!r} has no tensor endpoints"
                )
            semantic_key = _semantic_raw_key(raw_key, slot_id)
            for ordinal, tensor in enumerate(tensors):
                if not isinstance(tensor, torch.Tensor):
                    raise RuntimeError(
                        f"{role} component {raw_key!r} endpoint is "
                        f"{type(tensor).__name__}, expected torch.Tensor"
                    )
                key = ComponentKey(memory_key, semantic_key, ordinal)
                inventory.setdefault(key, []).append(TensorEndpoint(
                    paged_memory_index=memory_index,
                    slot_id=slot_id,
                    tensor=tensor,
                    paged_memory=paged_memory,
                ))
    return inventory


def _format_component_delta(
    source_keys: Set[ComponentKey], destination_keys: Set[ComponentKey]
) -> str:
    missing = sorted(
        (repr(key) for key in source_keys - destination_keys))[:4]
    unexpected = sorted(
        (repr(key) for key in destination_keys - source_keys))[:4]
    return f"missing_destination={missing}, missing_source={unexpected}"


def build_transfer_plan(
    *,
    page_ids: Sequence[int],
    source_slots: Sequence[int],
    destination_slots: Sequence[int],
    source_memories: Sequence[PagedMemory],
    destination_memories: Sequence[PagedMemory],
    source_valid_locations: Optional[Mapping[int, Set[int]]] = None,
) -> TransferPlan:
    """Build and fully validate a cross-tier transfer plan.

    For every logical component one compatible source is selected.  Multiple
    source endpoints with the same key are PD replicas; when residency is
    supplied, only an explicitly valid replica may be selected.  Every
    destination endpoint receives a copy, which naturally broadcasts a lower
    tier canonical shard back to all L1 replicas.

    No tensor is mutated by this function.  Any topology, shape, dtype, slot,
    or residency mismatch raises before the executor can enqueue a copy.
    """

    lengths = {
        "page_ids": len(page_ids),
        "source_slots": len(source_slots),
        "destination_slots": len(destination_slots),
    }
    if len(set(lengths.values())) != 1:
        raise RuntimeError(f"transfer route length mismatch: {lengths}")
    if not page_ids:
        return TransferPlan([], [], set())
    if not source_memories or not destination_memories:
        raise RuntimeError("transfer requires non-empty source and destination memories")
    if len(set(destination_slots)) != len(destination_slots):
        raise RuntimeError(
            f"transfer destination slots must be unique: {list(destination_slots)}"
        )

    routes: List[PageRoute] = []
    operations: List[TransferOp] = []
    destination_locations: Set[int] = set()

    for page_id, source_slot, destination_slot in zip(
        page_ids, source_slots, destination_slots
    ):
        route = PageRoute(
            page_id=int(page_id),
            source_slot=int(source_slot),
            destination_slot=int(destination_slot),
        )
        source_inventory = _page_inventory(
            source_memories, route.source_slot, "source")
        destination_inventory = _page_inventory(
            destination_memories, route.destination_slot, "destination")
        source_keys = set(source_inventory)
        destination_keys = set(destination_inventory)
        if source_keys != destination_keys:
            raise RuntimeError(
                f"incomplete transfer topology for page_id={route.page_id}: "
                + _format_component_delta(source_keys, destination_keys)
            )

        valid_locations = None
        if source_valid_locations is not None:
            valid_locations = source_valid_locations.get(route.source_slot)

        for component in sorted(source_keys, key=repr):
            candidates = source_inventory[component]
            if valid_locations is not None:
                candidates = [
                    endpoint for endpoint in candidates
                    if endpoint.paged_memory_index in valid_locations
                ]
            if not candidates:
                raise RuntimeError(
                    f"no resident source for page_id={route.page_id}, "
                    f"slot={route.source_slot}, component={component!r}, "
                    f"valid_locations={sorted(valid_locations or ())}"
                )

            # Prefer the same physical-memory index when possible, then use a
            # deterministic replica.  Tensor identity never depends on this
            # choice; it only selects one valid PD source.
            destinations = destination_inventory[component]
            for destination in destinations:
                source = next(
                    (candidate for candidate in candidates
                     if candidate.paged_memory_index
                     == destination.paged_memory_index),
                    candidates[0],
                )
                if source.tensor.dtype != destination.tensor.dtype:
                    raise RuntimeError(
                        f"dtype mismatch for page_id={route.page_id}, "
                        f"component={component!r}: {source.tensor.dtype} != "
                        f"{destination.tensor.dtype}"
                    )
                if source.tensor.numel() != destination.tensor.numel():
                    raise RuntimeError(
                        f"numel mismatch for page_id={route.page_id}, "
                        f"component={component!r}: {source.tensor.numel()} != "
                        f"{destination.tensor.numel()}"
                    )
                operations.append(TransferOp(
                    page_id=route.page_id,
                    component=component,
                    source=source,
                    destination=destination,
                ))
                destination_locations.add(destination.paged_memory_index)
        routes.append(route)

    if not operations:
        raise RuntimeError("transfer plan contains no tensor operations")
    return TransferPlan(routes, operations, destination_locations)
