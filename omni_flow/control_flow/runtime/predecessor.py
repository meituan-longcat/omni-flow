"""Explicit predecessor-chain admission without sequence-number inference."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Generic, Iterable, List, Optional, TypeVar

from .errors import RuntimeInvariantError
from .models import Milestone


T = TypeVar("T")


@dataclass(frozen=True)
class PendingDelivery(Generic[T]):
    delivery_id: str
    predecessor_delivery_id: str
    required: Milestone
    value: T
    arrival_index: int


class PredecessorLedger(Generic[T]):
    """Tracks milestones and releases successors when their explicit predecessor settles.

    A delivery with no predecessor is immediately admissible.  Unknown predecessor
    IDs are retained; they are never interpreted as numeric gaps or arrival-order
    hints.  Multiple same-yield facets may point at the same predecessor and are
    consequently released in their own arrival order without being chained together.
    """

    def __init__(self) -> None:
        self._milestones: Dict[str, Milestone] = {}
        self._pending: Dict[str, PendingDelivery[T]] = {}
        # A dict-backed ordered set preserves successor arrival order.  The
        # previous set required rebuilding and sorting PendingDelivery objects
        # on every predecessor milestone, adding O(k log k) work to release k
        # ready successors.
        self._by_predecessor: Dict[str, dict[str, None]] = defaultdict(dict)
        self._arrival = 0
        self._closed = False

    def milestone(self, delivery_id: str) -> Optional[Milestone]:
        return self._milestones.get(delivery_id)

    def admit(
        self,
        *,
        delivery_id: str,
        predecessor_delivery_id: Optional[str],
        required: Milestone,
        value: T,
    ) -> bool:
        if self._closed:
            raise RuntimeInvariantError("predecessor ledger is closed")
        if delivery_id in self._pending:
            raise RuntimeInvariantError(f"delivery {delivery_id!r} was admitted twice")
        if predecessor_delivery_id is None:
            return True
        if predecessor_delivery_id == delivery_id:
            raise RuntimeInvariantError("a delivery cannot wait on itself")
        if self._milestones.get(predecessor_delivery_id, Milestone.OBSERVED) >= required:
            return True
        pending = PendingDelivery(
            delivery_id,
            predecessor_delivery_id,
            required,
            value,
            self._arrival,
        )
        self._arrival += 1
        self._pending[delivery_id] = pending
        self._by_predecessor[predecessor_delivery_id][delivery_id] = None
        return False

    def mark(self, delivery_id: str, milestone: Milestone) -> List[T]:
        old = self._milestones.get(delivery_id)
        if old is None or milestone > old:
            self._milestones[delivery_id] = milestone
        ready: list[PendingDelivery[T]] = []
        for successor_id in tuple(self._by_predecessor.get(delivery_id, ())):
            item = self._pending[successor_id]
            if self._milestones[delivery_id] >= item.required:
                ready.append(item)
                del self._pending[successor_id]
                del self._by_predecessor[delivery_id][successor_id]
        if not self._by_predecessor.get(delivery_id):
            self._by_predecessor.pop(delivery_id, None)
        return [item.value for item in ready]

    def settle_all(self, milestone: Milestone = Milestone.ACTIVATION_SETTLED) -> List[T]:
        ready: list[PendingDelivery[T]] = []
        for item in self._pending.values():
            self._milestones[item.predecessor_delivery_id] = milestone
            ready.append(item)
        self._pending.clear()
        self._by_predecessor.clear()
        return [item.value for item in ready]

    def unresolved_predecessors(self) -> set[str]:
        return set(self._by_predecessor)

    def close(self) -> None:
        self._closed = True
        if self._pending:
            raise RuntimeInvariantError(
                "predecessor scope closed with unresolved IDs: "
                f"{sorted(self.unresolved_predecessors())}"
            )

    def discard(self, delivery_id: str) -> None:
        item = self._pending.pop(delivery_id, None)
        if item is None:
            return
        waiting = self._by_predecessor[item.predecessor_delivery_id]
        waiting.pop(delivery_id, None)
        if not waiting:
            del self._by_predecessor[item.predecessor_delivery_id]

    def forget(self, delivery_ids: Iterable[str]) -> None:
        for delivery_id in tuple(delivery_ids):
            self.discard(delivery_id)
            self._milestones.pop(delivery_id, None)

    def pending_values(self) -> tuple[T, ...]:
        return tuple(item.value for item in self._pending.values())

    def __len__(self) -> int:
        return len(self._pending)


__all__ = ["PendingDelivery", "PredecessorLedger"]
