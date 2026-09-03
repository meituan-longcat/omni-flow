"""Causal lease DAG reconstructed from self-contained seals."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Set

from ..protocol.ids import RequestKey

from ..protocol import (
    LeaseSeal,
    ProtocolInvariantError,
    make_lease_id,
)
from .errors import RuntimeInvariantError


class LeaseState(str, Enum):
    OPEN = "OPEN"
    SEALED = "SEALED"
    RESOLVED = "RESOLVED"


@dataclass
class LeaseRecord:
    lease_id: str
    request: object | None = None
    scope_id: str | None = None
    occurrence_key: str | None = None
    slot_id: str | None = None
    children: Set[str] = field(default_factory=set)
    parents: Set[str] = field(default_factory=set)
    seal: LeaseSeal | None = None
    state: LeaseState = LeaseState.OPEN
    root_key: tuple[RequestKey, str, str, str] | None = None


class LeaseRegistry:
    def __init__(self) -> None:
        self._records: Dict[str, LeaseRecord] = {}
        # Root IDs are derived once when a record first receives complete
        # metadata. Readiness checks then use this semantic index rather than
        # serializing and hashing the same root identity on every scan.
        self._roots: Dict[tuple[RequestKey, str, str, str], LeaseRecord] = {}
        self._root_ids: Dict[tuple[RequestKey, str, str, str], str] = {}

    def _record(self, lease_id: str) -> LeaseRecord:
        return self._records.setdefault(lease_id, LeaseRecord(lease_id))

    def record(self, lease_id: str) -> LeaseRecord:
        return self._record(lease_id)

    def seal(self, event: LeaseSeal) -> tuple[str, ...]:
        record = self._record(event.lease_id)
        self._merge_metadata(
            record,
            request=event.request,
            scope_id=event.scope_id,
            occurrence_key=event.occurrence_key,
            slot_id=event.slot_id,
        )
        self._maybe_index_root(record)
        if record.seal is not None and record.seal != event:
            raise ProtocolInvariantError(f"conflicting seal for lease {event.lease_id!r}")
        expected_children = set(event.child_ids)
        unexpected = record.children - expected_children
        if unexpected:
            raise ProtocolInvariantError(
                f"lease {event.lease_id!r} seal omitted declared children "
                f"{tuple(sorted(unexpected))!r}"
            )
        for child_id in event.child_ids:
            child = self._record(child_id)
            self._merge_metadata(
                child,
                request=event.request,
                scope_id=event.scope_id,
                occurrence_key=event.occurrence_key,
                slot_id=event.slot_id,
            )
            self._maybe_index_root(child)
            if child.root_key is not None and child_id not in record.children:
                raise RuntimeInvariantError(
                    f"canonical root lease {child_id!r} cannot have a parent"
                )
            if child_id in record.children:
                continue
            if self._reachable(child_id, record.lease_id):
                raise RuntimeInvariantError(
                    f"lease seal {record.lease_id}->{child_id} creates a cycle"
                )
            record.children.add(child_id)
            child.parents.add(record.lease_id)
        record.seal = event
        if record.state is LeaseState.OPEN:
            record.state = LeaseState.SEALED
        return self._propagate(record.lease_id)

    def _merge_metadata(self, record: LeaseRecord, **values: object) -> None:
        for field_name, value in values.items():
            if value is None:
                continue
            current = getattr(record, field_name)
            if current is not None and current != value:
                raise RuntimeInvariantError(
                    f"lease {record.lease_id!r} has conflicting {field_name}"
                )
            setattr(record, field_name, value)

    def _maybe_index_root(self, record: LeaseRecord) -> None:
        if record.root_key is not None:
            return
        if (
            not isinstance(record.request, RequestKey)
            or record.scope_id is None
            or record.occurrence_key is None
            or record.slot_id is None
        ):
            return
        key = (record.request, record.scope_id, record.occurrence_key, record.slot_id)
        expected_root_id = self._root_ids.get(key)
        if expected_root_id is None:
            expected_root_id = make_lease_id(*key, "root")
            self._root_ids[key] = expected_root_id
        if record.lease_id != expected_root_id:
            return
        existing = self._roots.get(key)
        if existing is not None and existing.lease_id != record.lease_id:
            raise RuntimeInvariantError(f"multiple roots for lease scope {key!r}")
        self._roots[key] = record
        record.root_key = key

    def _reachable(self, start: str, target: str) -> bool:
        stack = [start]
        seen: set[str] = set()
        while stack:
            current = stack.pop()
            if current == target:
                return True
            if current in seen:
                continue
            seen.add(current)
            stack.extend(self._record(current).children)
        return False

    def _can_resolve(self, record: LeaseRecord) -> bool:
        seal = record.seal
        if seal is None:
            return False
        return all(
            self._record(child).state is LeaseState.RESOLVED
            for child in record.children
        )

    def _propagate(self, start: str) -> tuple[str, ...]:
        resolved: list[str] = []
        queue = deque((start,))
        while queue:
            lease_id = queue.popleft()
            record = self._record(lease_id)
            if record.state is LeaseState.RESOLVED:
                continue
            if self._can_resolve(record):
                record.state = LeaseState.RESOLVED
                resolved.append(lease_id)
                queue.extend(sorted(record.parents))
        return tuple(resolved)

    def state(self, lease_id: str) -> LeaseState:
        return self._record(lease_id).state

    def is_resolved(self, lease_id: str) -> bool:
        return self.state(lease_id) is LeaseState.RESOLVED

    def scope_slot_resolved(
        self, scope_id: str, occurrence_key: str, slot_id: str, request: object | None = None
    ) -> bool:
        if request is not None:
            record = self._roots.get((request, scope_id, occurrence_key, slot_id))
            return record is not None and record.state is LeaseState.RESOLVED
        matching = [
            record for (item_request, item_scope, item_occurrence, item_slot), record
            in self._roots.items()
            if item_scope == scope_id
            and item_occurrence == occurrence_key
            and item_slot == slot_id
        ]
        return bool(matching) and all(
            record.state is LeaseState.RESOLVED for record in matching
        )

    def unresolved(self) -> tuple[str, ...]:
        return tuple(
            lease_id for lease_id, record in self._records.items()
            if record.state is not LeaseState.RESOLVED
        )

    def discard_request(self, request: object) -> int:
        ids = {key for key, record in self._records.items() if record.request == request}
        queue = deque(ids)
        while queue:
            current = self._records.get(queue.popleft())
            if current is None:
                continue
            for related in current.children | current.parents:
                if related not in ids:
                    ids.add(related)
                    queue.append(related)
        for key in ids:
            record = self._records.get(key)
            if record is not None and record.root_key is not None:
                self._roots.pop(record.root_key, None)
            self._records.pop(key, None)
        for root_key in [key for key in self._root_ids if key[0] == request]:
            self._root_ids.pop(root_key, None)
        for record in self._records.values():
            record.children.difference_update(ids)
            record.parents.difference_update(ids)
        return len(ids)

    def __len__(self) -> int:
        return len(self.unresolved())


__all__ = ["LeaseRecord", "LeaseRegistry", "LeaseState"]
