"""Typed single-flight presence for L2/L3/remote uploads into L1.

This module is intentionally *not* a scheduler.  It creates no threads, heap,
executor or physical work queue.  :class:`TransferScheduler` remains the sole
owner of physical admission, and an upload owner binds the resulting
:class:`~.transfer_scheduler.TransferFuture` to one or more logical page
flights.

The registry closes the semantic gap between a physical batch and its callers:

* preload and demand callers join by logical destination-page identity;
* a demand join promotes the already-bound physical future;
* each waiter can detach without cancelling or invalidating an in-progress
  CUDA/RDMA operation;
* a typed terminal outcome is published only after the caller has completed
  commit, safe rollback, or quarantine installation.

The last rule is a hard API boundary.  ``publish_terminal`` never performs
allocator rollback itself.  Publishing ``FAILED_SAFE`` before rollback, or
``UNKNOWN_QUARANTINED`` before installing the quarantine leases, is a caller
bug because it may wake a waiter while slot metadata is still transient.
"""

from __future__ import annotations

import itertools
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, FrozenSet, Optional, Tuple

from omni_flow.data_flow.global_params_memory_pool.transfer_scheduler import (
    TransferFuture,
    TransferReason,
)


@dataclass(frozen=True)
class PageKey:
    """Logical identity of a page at one destination representation.

    The source tier is deliberately absent: L2, L3 and a remote provider are
    alternative sources for the same L1 presence.  ``components=()`` denotes a
    complete immutable page.  Required physical locations are waiter metadata,
    not identity, because joined requests can safely widen that requirement.
    """

    name: str
    page_id: int
    destination_tier: str = "l1"
    layout_id: Optional[str] = None
    layout_epoch: int = 0
    components: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("PageKey.name must be a non-empty string")
        if not isinstance(self.page_id, int):
            raise TypeError("PageKey.page_id must be an int")
        destination_tier = str(self.destination_tier).strip().lower()
        if not destination_tier:
            raise ValueError("PageKey.destination_tier must be non-empty")
        layout_epoch = int(self.layout_epoch)
        if layout_epoch < 0:
            raise ValueError("PageKey.layout_epoch must be non-negative")
        components = tuple(sorted({str(item) for item in self.components}))
        if any(not item for item in components):
            raise ValueError("PageKey.components cannot contain empty names")
        object.__setattr__(self, "destination_tier", destination_tier)
        object.__setattr__(self, "layout_epoch", layout_epoch)
        object.__setattr__(self, "components", components)


class UploadOutcomeStatus(str, Enum):
    """Allocator-safe terminal state of one logical page upload."""

    READY = "ready"
    KNOWN_MISS = "known_miss"
    FAILED_SAFE = "failed_safe"
    UNKNOWN_QUARANTINED = "unknown_quarantined"
    STALE_SCHEMA = "stale_schema"


@dataclass(frozen=True)
class UploadOutcome:
    """Typed page result published after physical cleanup is complete."""

    key: PageKey
    status: UploadOutcomeStatus
    slot_id: Optional[int] = None
    valid_locations: FrozenSet[int] = frozenset()
    value: Any = None
    detail: str = ""
    error: Optional[BaseException] = field(
        default=None, compare=False, repr=False,
    )

    def __post_init__(self) -> None:
        locations = frozenset(int(item) for item in self.valid_locations)
        if any(item < 0 for item in locations):
            raise ValueError("valid_locations must be non-negative")
        object.__setattr__(self, "valid_locations", locations)
        if self.status is UploadOutcomeStatus.READY:
            if self.slot_id is None:
                raise ValueError("READY upload outcome requires slot_id")
            if int(self.slot_id) < 0:
                raise ValueError("READY upload outcome slot_id must be non-negative")
            object.__setattr__(self, "slot_id", int(self.slot_id))
        elif self.slot_id is not None:
            raise ValueError(
                f"{self.status.value} upload outcome cannot publish a slot_id"
            )

    @property
    def ready(self) -> bool:
        return self.status is UploadOutcomeStatus.READY

    @classmethod
    def ready_outcome(
        cls,
        key: PageKey,
        slot_id: int,
        *,
        valid_locations=(),
        value: Any = None,
        detail: str = "",
    ) -> "UploadOutcome":
        return cls(
            key=key,
            status=UploadOutcomeStatus.READY,
            slot_id=slot_id,
            valid_locations=frozenset(valid_locations),
            value=value,
            detail=detail,
        )

    @classmethod
    def known_miss(
        cls, key: PageKey, detail: str = "page absent from every safe source",
    ) -> "UploadOutcome":
        return cls(
            key=key,
            status=UploadOutcomeStatus.KNOWN_MISS,
            detail=detail,
        )

    @classmethod
    def failed_safe(
        cls,
        key: PageKey,
        error: Optional[BaseException] = None,
        detail: str = "upload failed after safe rollback",
    ) -> "UploadOutcome":
        return cls(
            key=key,
            status=UploadOutcomeStatus.FAILED_SAFE,
            detail=detail,
            error=error,
        )

    @classmethod
    def unknown_quarantined(
        cls,
        key: PageKey,
        error: Optional[BaseException] = None,
        detail: str = "completion unknown; source/destination quarantined",
    ) -> "UploadOutcome":
        return cls(
            key=key,
            status=UploadOutcomeStatus.UNKNOWN_QUARANTINED,
            detail=detail,
            error=error,
        )

    @classmethod
    def stale_schema(
        cls,
        key: PageKey,
        detail: str = "destination layout schema changed before commit",
    ) -> "UploadOutcome":
        return cls(
            key=key,
            status=UploadOutcomeStatus.STALE_SCHEMA,
            detail=detail,
        )


class UploadPresenceState(str, Enum):
    """Registry lifecycle; physical copy substates live in TransferFuture."""

    OPEN = "open"
    PHYSICAL_BOUND = "physical_bound"
    TERMINAL = "terminal"


class UploadPresenceError(RuntimeError):
    """Base class for logical upload-presence failures."""


class UploadWaiterDetached(UploadPresenceError):
    """This waiter detached while the shared physical flight may continue."""


class UploadWaiterTimeout(TimeoutError, UploadPresenceError):
    """This waiter exhausted its own deadline and detached."""


class UploadCompletionOrderError(UploadPresenceError):
    """Terminal presence was attempted before physical completion/cleanup."""


class UploadRegistryClosed(UploadPresenceError):
    """The registry no longer accepts new page intents."""


@dataclass
class _PresenceWaiter:
    waiter_id: int
    reason: TransferReason
    deadline: Optional[float]
    required_locations: FrozenSet[int]
    event: threading.Event = field(default_factory=threading.Event)
    outcome: Optional[UploadOutcome] = None
    detach_error: Optional[BaseException] = None
    physical_future: Optional[TransferFuture] = field(default=None, repr=False)

    @property
    def active(self) -> bool:
        return self.outcome is None and self.detach_error is None


@dataclass
class UploadPresenceFlight:
    """One logical owner shared by preload and demand waiters.

    Mutable fields are owned by :class:`UploadPresenceRegistry`'s condition
    lock.  ``physical_future`` is the existing scheduler future; this object
    never runs or queues that work itself.
    """

    key: PageKey
    owner_token: object = field(repr=False)
    owner_reason: TransferReason
    desired_reason: TransferReason
    created_at: float = field(default_factory=time.monotonic)
    state: UploadPresenceState = UploadPresenceState.OPEN
    physical_future: Optional[TransferFuture] = field(default=None, repr=False)
    required_locations: FrozenSet[int] = frozenset()
    outcome: Optional[UploadOutcome] = None
    completed_at: Optional[float] = None
    _waiters: Dict[int, _PresenceWaiter] = field(
        default_factory=dict, repr=False,
    )

    @property
    def waiter_count(self) -> int:
        return sum(waiter.active for waiter in self._waiters.values())


class UploadPresenceTicket:
    """Per-caller handle attached to a shared logical page flight."""

    def __init__(
        self,
        registry: "UploadPresenceRegistry",
        key: PageKey,
        waiter: _PresenceWaiter,
        flight: Optional[UploadPresenceFlight],
        *,
        is_owner: bool,
        owner_token: Optional[object],
    ) -> None:
        self._registry = registry
        self._waiter = waiter
        self._owner_token = owner_token
        self.key = key
        self.flight = flight
        self.is_owner = is_owner

    @property
    def reason(self) -> TransferReason:
        return self._waiter.reason

    @property
    def deadline(self) -> Optional[float]:
        return self._waiter.deadline

    @property
    def required_locations(self) -> FrozenSet[int]:
        return self._waiter.required_locations

    def done(self) -> bool:
        return self._waiter.event.is_set()

    def detached(self) -> bool:
        return self._waiter.detach_error is not None

    def wait(self, timeout: Optional[float] = None) -> UploadOutcome:
        """Wait for terminal presence without cancelling physical transfer.

        ``timeout`` is a relative waiter budget.  The ticket's ``deadline`` is
        absolute monotonic time.  Expiry detaches only this ticket.
        """

        if self._waiter.event.is_set():
            return self._terminal_value()
        now = time.monotonic()
        budgets = []
        if timeout is not None:
            budgets.append(max(0.0, float(timeout)))
        if self._waiter.deadline is not None:
            budgets.append(max(0.0, self._waiter.deadline - now))
        wait_timeout = min(budgets) if budgets else None
        if self._waiter.event.wait(timeout=wait_timeout):
            return self._terminal_value()

        error = UploadWaiterTimeout(
            f"upload presence waiter timed out: {self.key}"
        )
        detached = self._registry._detach_waiter(self, error)
        if detached:
            raise error
        # Terminal publication won the lock race after Event.wait timed out.
        return self._terminal_value()

    result = wait

    def detach(self, detail: str = "upload waiter detached") -> bool:
        """Detach this waiter; the physical TransferFuture is untouched."""

        return self._registry._detach_waiter(
            self, UploadWaiterDetached(f"{detail}: {self.key}"),
        )

    def _terminal_value(self) -> UploadOutcome:
        if self._waiter.outcome is not None:
            return self._waiter.outcome
        if self._waiter.detach_error is not None:
            raise self._waiter.detach_error
        raise RuntimeError("upload ticket event set without outcome or detach error")


class UploadPresenceRegistry:
    """Thread-safe logical single-flight registry with no execution resources."""

    def __init__(self) -> None:
        self._condition = threading.Condition(threading.RLock())
        self._flights: Dict[PageKey, UploadPresenceFlight] = {}
        self._waiter_ids = itertools.count()
        self._accepting = True

    @staticmethod
    def _normalize_reason(reason: TransferReason) -> TransferReason:
        if not isinstance(reason, TransferReason):
            reason = TransferReason(reason)
        if reason is TransferReason.REQUEST:
            return TransferReason.DEMAND
        if reason not in {TransferReason.DEMAND, TransferReason.PRELOAD}:
            raise ValueError(
                "upload presence reason must be DEMAND/REQUEST or PRELOAD"
            )
        return reason

    @staticmethod
    def _is_demand(reason: TransferReason) -> bool:
        return reason is TransferReason.DEMAND

    def claim(
        self,
        key: PageKey,
        *,
        reason: TransferReason,
        deadline: Optional[float] = None,
        required_locations=(),
    ) -> UploadPresenceTicket:
        """Create one owner or join the current flight for ``key``.

        Claim must happen only after an authoritative L1 miss check.  Once a
        terminal outcome is published the registry removes the flight; a later
        miss may therefore create a new owner.
        """

        if not isinstance(key, PageKey):
            raise TypeError("key must be a PageKey")
        reason = self._normalize_reason(reason)
        deadline = None if deadline is None else float(deadline)
        locations = frozenset(int(item) for item in required_locations)
        if any(item < 0 for item in locations):
            raise ValueError("required_locations must be non-negative")

        join_future: Optional[TransferFuture] = None
        with self._condition:
            if not self._accepting:
                raise UploadRegistryClosed("upload presence registry is closed")
            waiter = _PresenceWaiter(
                waiter_id=next(self._waiter_ids),
                reason=reason,
                deadline=deadline,
                required_locations=locations,
            )
            if deadline is not None and deadline <= time.monotonic():
                waiter.detach_error = UploadWaiterTimeout(
                    f"upload deadline expired before presence claim: {key}"
                )
                waiter.event.set()
                return UploadPresenceTicket(
                    self, key, waiter, None,
                    is_owner=False, owner_token=None,
                )

            flight = self._flights.get(key)
            is_owner = flight is None
            if flight is None:
                owner_token = object()
                flight = UploadPresenceFlight(
                    key=key,
                    owner_token=owner_token,
                    owner_reason=reason,
                    desired_reason=reason,
                    required_locations=locations,
                )
                self._flights[key] = flight
            else:
                owner_token = None
                flight.required_locations = frozenset(
                    set(flight.required_locations) | set(locations)
                )
                if (
                    self._is_demand(reason)
                    and not self._is_demand(flight.desired_reason)
                ):
                    flight.desired_reason = TransferReason.DEMAND
                join_future = flight.physical_future
            flight._waiters[waiter.waiter_id] = waiter
            ticket = UploadPresenceTicket(
                self,
                key,
                waiter,
                flight,
                is_owner=is_owner,
                owner_token=owner_token,
            )
            self._condition.notify_all()

        if join_future is not None:
            physical_waiter = join_future.join(
                reason=reason, deadline=deadline)
            with self._condition:
                if waiter.active:
                    waiter.physical_future = physical_waiter
                else:
                    physical_waiter.cancel()
        return ticket

    def bind_physical_future(
        self,
        owner: UploadPresenceTicket,
        future: TransferFuture,
    ) -> None:
        """Bind the scheduler's physical future to a logical owner flight."""

        if not isinstance(future, TransferFuture):
            raise TypeError("future must be a TransferFuture")
        join_waiters = []
        with self._condition:
            flight = self._require_owner_locked(owner)
            if flight.state is UploadPresenceState.TERMINAL:
                raise UploadCompletionOrderError(
                    "cannot bind physical future after terminal publication"
                )
            if (
                flight.physical_future is not None
                and flight.physical_future is not future
            ):
                raise UploadPresenceError(
                    "logical upload flight already has another physical future"
                )
            flight.physical_future = future
            flight.state = UploadPresenceState.PHYSICAL_BOUND
            owner._waiter.physical_future = future
            join_waiters = [
                waiter for waiter in flight._waiters.values()
                if waiter is not owner._waiter
                and waiter.active
                and waiter.physical_future is None
            ]
            self._condition.notify_all()
        for waiter in join_waiters:
            joined = future.join(
                reason=waiter.reason, deadline=waiter.deadline)
            with self._condition:
                if waiter.active and waiter.physical_future is None:
                    waiter.physical_future = joined
                else:
                    joined.cancel()

    def publish_terminal(
        self,
        owner: UploadPresenceTicket,
        outcome: UploadOutcome,
        *,
        require_physical_done: bool = True,
    ) -> None:
        """Publish after commit, safe rollback, or quarantine is complete.

        If a physical future was bound, terminal publication normally requires
        it to be terminal.  ``require_physical_done=False`` is reserved for a
        known miss or planning failure that issued no physical operation.
        """

        if not isinstance(outcome, UploadOutcome):
            raise TypeError("outcome must be an UploadOutcome")
        with self._condition:
            flight = self._require_owner_locked(owner)
            if outcome.key != flight.key:
                raise ValueError("terminal outcome belongs to another PageKey")
            if flight.state is UploadPresenceState.TERMINAL:
                raise UploadCompletionOrderError(
                    "upload presence terminal outcome was already published"
                )
            physical_future = flight.physical_future
            if (
                require_physical_done
                and physical_future is not None
                and not physical_future.done()
            ):
                raise UploadCompletionOrderError(
                    "physical TransferFuture is not terminal; fence and cleanup "
                    "must finish before publishing upload presence"
                )

            # The caller has guaranteed that allocator metadata is now stable.
            # Store the typed result before setting any event, so waiter wakeup
            # is the publication barrier.
            flight.outcome = outcome
            flight.state = UploadPresenceState.TERMINAL
            flight.completed_at = time.monotonic()
            for waiter in flight._waiters.values():
                if waiter.active:
                    waiter.outcome = outcome
                    waiter.event.set()
            if self._flights.get(flight.key) is flight:
                self._flights.pop(flight.key, None)
            self._condition.notify_all()

    def get_flight(self, key: PageKey) -> Optional[UploadPresenceFlight]:
        with self._condition:
            return self._flights.get(key)

    def close(self) -> None:
        """Reject new claims without fabricating terminal physical outcomes.

        Existing owners remain responsible for fencing and calling
        :meth:`publish_terminal`.  No thread or queue needs to be stopped.
        """

        with self._condition:
            self._accepting = False
            self._condition.notify_all()

    def _require_owner_locked(
        self, ticket: UploadPresenceTicket,
    ) -> UploadPresenceFlight:
        if not isinstance(ticket, UploadPresenceTicket):
            raise TypeError("owner must be an UploadPresenceTicket")
        flight = ticket.flight
        if (
            flight is None
            or not ticket.is_owner
            or ticket._owner_token is not flight.owner_token
        ):
            raise PermissionError("only the logical upload owner may publish")
        return flight

    def _detach_waiter(
        self,
        ticket: UploadPresenceTicket,
        error: BaseException,
    ) -> bool:
        physical_future = None
        with self._condition:
            waiter = ticket._waiter
            if waiter.outcome is not None:
                return False
            if waiter.detach_error is not None:
                return True
            waiter.detach_error = error
            waiter.event.set()
            physical_future = waiter.physical_future
            self._condition.notify_all()
            # Drop only this logical waiter's scheduler interest.  A running
            # DMA still owns its leases and drains/fences; other joined waiters
            # keep the shared flight alive.
        if physical_future is not None:
            physical_future.detach()
        return True
