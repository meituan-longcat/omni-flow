"""Process-local, keyed admission for active physical pages.

The controller accounts immutable pages by content identity: the first active
owner pays for the physical page and concurrent owners hold zero-cost shared
references.  Request-private and copy-on-write pages are charged to every
owner.  Admission is atomic and FIFO, so a request never holds a partial page
reservation while waiting for the rest.

Reservations are deliberately opaque and controller-local.  Releasing a
foreign, forged, or already released object fails before any accounting state
is changed.  ``PageAdmissionLease`` is the public request-lifecycle wrapper:
it grows monotonically, moves the exact reservation objects during a
same-owner rollover, and quarantines them instead of releasing them after a
poison event.
"""

from __future__ import annotations

import asyncio
import threading
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


__all__ = [
    "KeyedPageAdmission",
    "PageAdmissionDemand",
    "PageAdmissionLease",
    "PageAdmissionPoisonedError",
]


def _normalize_shared_keys(shared_keys: Tuple[int, ...]) -> Tuple[int, ...]:
    normalized = []
    for key in shared_keys:
        if not isinstance(key, int) or isinstance(key, bool):
            raise TypeError(f"shared_keys must contain integer IDs, got {key!r}")
        normalized.append(key)
    return tuple(dict.fromkeys(normalized))


def _validate_page_count(value: int, *, field: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{field} must be an integer")
    if value < 0:
        raise ValueError(f"{field} must be non-negative")
    return value


@dataclass
class PageAdmissionWaiter:
    """One queued keyed request or an owner-aware exclusive upgrade."""

    shared_keys: Tuple[int, ...] = ()
    private_pages: int = 0
    done: Future = field(default_factory=Future)
    granted: bool = False
    cancelled: bool = False
    reservation: Optional["PageAdmissionReservation"] = None
    # An oversized same-owner growth retains these reservations while waiting
    # for every other owner, then atomically replaces them with one exclusive
    # reservation.  They are never released during the wait.
    upgrade_reservations: Tuple["PageAdmissionReservation", ...] = ()


@dataclass(frozen=True)
class PageAdmissionReservation:
    """Opaque keyed admission ownership returned to one request lease."""

    reservation_id: int
    shared_keys: Tuple[int, ...]
    private_pages: int
    charged_pages: int
    exclusive: bool = False


@dataclass(frozen=True)
class PageAdmissionDemand:
    """Physical page footprint of a request before slot allocation."""

    shared_keys: Tuple[int, ...]
    private_pages: int

    def __post_init__(self) -> None:
        # The controller charges physical content identities, not occurrences
        # in a request's page chain.  Normalising here also makes total_pages
        # agree with acquire_keyed() for callers outside SGLang.
        object.__setattr__(
            self, "shared_keys", _normalize_shared_keys(self.shared_keys)
        )
        object.__setattr__(
            self,
            "private_pages",
            _validate_page_count(self.private_pages, field="private_pages"),
        )

    @property
    def total_pages(self) -> int:
        return len(self.shared_keys) + self.private_pages


class PageAdmissionPoisonedError(RuntimeError):
    """The controller can no longer prove that its capacity is reusable."""


class KeyedPageAdmission:
    """Thread-safe FIFO admission for active physical pages.

    Immutable content pages use keyed reference counting: the first active
    request for a page consumes one permit and later requests consume only a
    reference.  A globally known page still incurs this first local charge
    because provider metadata does not prove local residency.  Writable and
    copy-on-write pages are private and consume one permit per request.

    A demand larger than the configured budget may run exclusively once every
    other owner drains.  This preserves liveness for one valid long request
    without allowing that over-budget request to share physical capacity.
    """

    def __init__(self, total_pages: int) -> None:
        total_pages = _validate_page_count(total_pages, field="total_pages")
        if total_pages == 0:
            raise ValueError("page admission budget must be positive")
        self.total_pages = total_pages
        self._available = total_pages
        self._lock = threading.Lock()
        self._waiters: List[PageAdmissionWaiter] = []
        self._poisoned_error: Optional[BaseException] = None
        self._shared_refcounts: Dict[int, int] = {}
        self._reservations: Dict[int, PageAdmissionReservation] = {}
        self._next_reservation_id = 1
        self._exclusive_reservation_id: Optional[int] = None

    def _poison_exception_locked(self) -> PageAdmissionPoisonedError:
        error = PageAdmissionPoisonedError(
            "page admission is poisoned by an unrecoverable request; "
            "restart the owning backend before accepting more work"
        )
        error.__cause__ = self._poisoned_error
        return error

    def _grant_locked(self) -> None:
        if self._poisoned_error is not None:
            while self._waiters:
                waiter = self._waiters.pop(0)
                if not waiter.done.done():
                    waiter.done.set_exception(self._poison_exception_locked())
            return

        while self._waiters:
            waiter = self._waiters[0]
            if waiter.cancelled:
                self._waiters.pop(0)
                continue

            if waiter.upgrade_reservations:
                owner_ids = {
                    reservation.reservation_id
                    for reservation in waiter.upgrade_reservations
                }
                invalid_owner = self._exclusive_reservation_id is not None or any(
                    self._reservations.get(reservation.reservation_id)
                    is not reservation
                    for reservation in waiter.upgrade_reservations
                )
                if invalid_owner:
                    self._waiters.pop(0)
                    if not waiter.done.done():
                        waiter.done.set_exception(
                            RuntimeError(
                                "page admission upgrade owner changed while waiting"
                            )
                        )
                    continue

                other_ids = set(self._reservations) - owner_ids
                if other_ids:
                    # The owner keeps its existing permits.  A later release
                    # re-enters this drain and completes the atomic swap once
                    # every unrelated owner has gone.
                    return

                keyed_charge = sum(
                    reservation.private_pages
                    for reservation in waiter.upgrade_reservations
                ) + len(self._shared_refcounts)
                if self._available != self.total_pages - keyed_charge:
                    self._waiters.pop(0)
                    if not waiter.done.done():
                        waiter.done.set_exception(
                            RuntimeError(
                                "page admission accounting changed while upgrading"
                            )
                        )
                    continue

                self._reservations.clear()
                self._shared_refcounts.clear()
                reservation_id = self._next_reservation_id
                self._next_reservation_id += 1
                reservation = PageAdmissionReservation(
                    reservation_id=reservation_id,
                    shared_keys=(),
                    private_pages=0,
                    charged_pages=self.total_pages,
                    exclusive=True,
                )
                self._available = 0
                self._exclusive_reservation_id = reservation_id
                self._reservations[reservation_id] = reservation
                self._waiters.pop(0)
                waiter.reservation = reservation
                waiter.granted = True
                if not waiter.done.done():
                    waiter.done.set_result(reservation)
                continue

            if self._exclusive_reservation_id is not None:
                return

            missing_shared = tuple(
                key
                for key in waiter.shared_keys
                if self._shared_refcounts.get(key, 0) == 0
            )
            charged_pages = waiter.private_pages + len(missing_shared)
            exclusive = charged_pages > self.total_pages
            if exclusive:
                if (
                    self._available != self.total_pages
                    or self._shared_refcounts
                    or self._reservations
                ):
                    return
                charged_pages = self.total_pages
            elif charged_pages > self._available:
                return

            reservation_id = self._next_reservation_id
            self._next_reservation_id += 1
            reservation = PageAdmissionReservation(
                reservation_id=reservation_id,
                shared_keys=waiter.shared_keys,
                private_pages=waiter.private_pages,
                charged_pages=charged_pages,
                exclusive=exclusive,
            )
            self._waiters.pop(0)
            self._available -= charged_pages
            if exclusive:
                self._exclusive_reservation_id = reservation_id
            else:
                for key in waiter.shared_keys:
                    self._shared_refcounts[key] = self._shared_refcounts.get(key, 0) + 1
            self._reservations[reservation_id] = reservation
            waiter.reservation = reservation
            waiter.granted = True
            if not waiter.done.done():
                waiter.done.set_result(reservation)

    async def acquire_keyed(
        self,
        shared_keys: Tuple[int, ...],
        private_pages: int,
    ) -> PageAdmissionReservation:
        """Atomically acquire shared-key references and private permits.

        The charge is recomputed at the FIFO head while holding the controller
        lock.  A shared page activated while this request slept therefore
        becomes a zero-cost reference without letting a later waiter bypass it.
        """

        shared_keys = _normalize_shared_keys(shared_keys)
        private_pages = _validate_page_count(
            private_pages,
            field="private_pages",
        )
        if not shared_keys and private_pages == 0:
            return PageAdmissionReservation(0, (), 0, 0)

        waiter = PageAdmissionWaiter(
            shared_keys=shared_keys,
            private_pages=private_pages,
        )
        with self._lock:
            if self._poisoned_error is not None:
                raise self._poison_exception_locked()
            self._waiters.append(waiter)
            self._grant_locked()
        try:
            reservation = await asyncio.shield(asyncio.wrap_future(waiter.done))
        except asyncio.CancelledError:
            with self._lock:
                if waiter.granted and waiter.reservation is not None:
                    self._release_keyed_locked(waiter.reservation)
                else:
                    waiter.cancelled = True
                self._grant_locked()
            raise
        return reservation

    def _release_keyed_many_locked(
        self,
        reservations: Tuple[PageAdmissionReservation, ...],
    ) -> None:
        """Validate, then release one owner's exact tokens atomically.

        A request lease can grow through several reservations.  Validating the
        whole set before mutation prevents a stale/foreign token late in the
        list from partially opening the gate.  FIFO waiters are considered
        only after the complete request footprint has been returned.
        """

        reservations = tuple(
            reservation
            for reservation in reservations
            if reservation.reservation_id != 0
        )
        if not reservations:
            return

        reservation_ids = [reservation.reservation_id for reservation in reservations]
        if len(set(reservation_ids)) != len(reservation_ids):
            raise RuntimeError(
                "page admission release contains a duplicate reservation"
            )
        for reservation in reservations:
            active = self._reservations.get(reservation.reservation_id)
            if active is not reservation:
                raise RuntimeError(
                    "page admission reservation was already released or does not "
                    "belong to this admission controller"
                )

        exclusive = [
            reservation for reservation in reservations if reservation.exclusive
        ]
        if exclusive:
            if (
                len(exclusive) != 1
                or len(reservations) != 1
                or self._exclusive_reservation_id != exclusive[0].reservation_id
            ):
                raise RuntimeError("page admission exclusive owner mismatch")
            released_pages = self.total_pages
            decrements: Dict[int, int] = {}
        else:
            if self._exclusive_reservation_id is not None:
                raise RuntimeError("page admission exclusive owner mismatch")
            decrements = {}
            for reservation in reservations:
                for key in reservation.shared_keys:
                    decrements[key] = decrements.get(key, 0) + 1
            missing_refs = [
                key
                for key, decrement in decrements.items()
                if self._shared_refcounts.get(key, 0) < decrement
            ]
            if missing_refs:
                raise RuntimeError(
                    "page admission shared reference underflow: " f"{missing_refs}"
                )
            released_pages = sum(
                reservation.private_pages for reservation in reservations
            ) + sum(
                self._shared_refcounts[key] == decrement
                for key, decrement in decrements.items()
            )

        new_available = self._available + released_pages
        if new_available > self.total_pages:
            # Every invariant above is checked before this mutation boundary.
            raise RuntimeError("page admission released more pages than reserved")

        for reservation in reservations:
            self._reservations.pop(reservation.reservation_id)
        self._available = new_available
        if exclusive:
            self._exclusive_reservation_id = None
        else:
            for key, decrement in decrements.items():
                refs = self._shared_refcounts[key] - decrement
                if refs:
                    self._shared_refcounts[key] = refs
                else:
                    self._shared_refcounts.pop(key)

    def _release_keyed_locked(
        self,
        reservation: PageAdmissionReservation,
    ) -> None:
        self._release_keyed_many_locked((reservation,))

    def release_keyed(self, reservation: PageAdmissionReservation) -> None:
        """Release one exact reservation object and wake queued requests."""

        with self._lock:
            self._release_keyed_locked(reservation)
            self._grant_locked()

    def release_keyed_many(
        self,
        reservations: Tuple[PageAdmissionReservation, ...],
    ) -> None:
        """Atomically release one lease's exact reservation objects."""

        with self._lock:
            self._release_keyed_many_locked(tuple(reservations))
            self._grant_locked()

    def _rollback_upgrade_locked(self, waiter: PageAdmissionWaiter) -> None:
        """Restore the owner's original tokens after grant-time cancellation."""

        exclusive = waiter.reservation
        if (
            exclusive is None
            or not exclusive.exclusive
            or self._reservations.get(exclusive.reservation_id) is not exclusive
            or self._exclusive_reservation_id != exclusive.reservation_id
        ):
            raise RuntimeError("page admission cannot roll back a lost upgrade owner")

        self._reservations.pop(exclusive.reservation_id)
        self._exclusive_reservation_id = None
        self._shared_refcounts.clear()
        private_pages = 0
        for reservation in waiter.upgrade_reservations:
            if reservation.reservation_id in self._reservations:
                raise RuntimeError("page admission upgrade rollback ID collision")
            self._reservations[reservation.reservation_id] = reservation
            private_pages += reservation.private_pages
            for key in reservation.shared_keys:
                self._shared_refcounts[key] = self._shared_refcounts.get(key, 0) + 1
        restored_charge = private_pages + len(self._shared_refcounts)
        if restored_charge > self.total_pages:
            raise RuntimeError("page admission upgrade rollback exceeds total capacity")
        self._available = self.total_pages - restored_charge
        waiter.reservation = None
        waiter.granted = False

    async def upgrade_to_exclusive(
        self,
        reservations: Tuple[PageAdmissionReservation, ...],
    ) -> PageAdmissionReservation:
        """Wait for other owners, then atomically take the full budget.

        This owner-aware continuation keeps its old reservations while waiting
        and is inserted ahead of ordinary requests.  A second concurrent
        upgrade fails fast so two owners cannot wait on each other forever.
        """

        reservations = tuple(
            reservation
            for reservation in reservations
            if reservation.reservation_id != 0
        )
        if not reservations:
            raise RuntimeError("page admission upgrade requires an active keyed owner")

        waiter = PageAdmissionWaiter(upgrade_reservations=reservations)
        with self._lock:
            if self._poisoned_error is not None:
                raise self._poison_exception_locked()
            if any(
                queued.upgrade_reservations and not queued.cancelled
                for queued in self._waiters
            ):
                raise RuntimeError(
                    "another page admission oversized upgrade is already "
                    "waiting; fail this request so the earlier owner can drain"
                )
            self._waiters.insert(0, waiter)
            self._grant_locked()
        try:
            reservation = await asyncio.shield(asyncio.wrap_future(waiter.done))
        except asyncio.CancelledError:
            with self._lock:
                if waiter.granted:
                    self._rollback_upgrade_locked(waiter)
                else:
                    waiter.cancelled = True
                self._grant_locked()
            raise
        return reservation

    def poison(self, error: BaseException) -> None:
        """Fail all current and future waiters when capacity is unknowable."""

        with self._lock:
            if self._poisoned_error is None:
                self._poisoned_error = error
            self._grant_locked()

    def snapshot(self) -> Dict[str, int]:
        """Return a lock-consistent accounting snapshot for diagnostics."""

        with self._lock:
            return {
                "total_pages": self.total_pages,
                "available_pages": self._available,
                "active_pages": self.total_pages - self._available,
                "queued_requests": sum(
                    not waiter.cancelled for waiter in self._waiters
                ),
            }


class PageAdmissionLease:
    """Monotonic request ownership over a :class:`KeyedPageAdmission`.

    ``reserve_to`` reserves only the delta from the lease's current footprint.
    Reducing a demand does not release pages early: ownership follows the
    request resource barrier and is returned only by ``release``.  A demand
    which grows beyond the controller budget atomically upgrades this same
    owner to the controller's exclusive reservation.

    A same-request activation must use ``transfer_to``/``move`` rather than
    copying fields.  The exact opaque reservation objects move to the new
    lease, the source becomes inert, and a later cleanup of the stale source is
    an idempotent no-op.  ``release`` likewise returns ``False`` after the first
    release.

    ``poison`` is deliberately different: if this lease owns (or is acquiring)
    capacity, the controller is poisoned and all owned reservations remain
    quarantined.  Calling ``release`` on a poisoned lease never reopens that
    capacity; actor restart is the recovery boundary.

    Only one ``reserve_to`` operation may be outstanding for a lease.  This is
    a lifecycle invariant, not a throughput restriction: independent requests
    use independent leases and remain fully concurrent.  Synchronous
    release/transfer racing an outstanding reserve fails closed instead of
    guessing which owner should receive the newly granted token.
    """

    _ACTIVE = "active"
    _MOVED = "moved"
    _RELEASED = "released"
    _POISONED = "poisoned"

    def __init__(self, controller: KeyedPageAdmission) -> None:
        if not isinstance(controller, KeyedPageAdmission):
            raise TypeError("PageAdmissionLease requires a KeyedPageAdmission")
        self._controller = controller
        self._lock = threading.RLock()
        self._state = self._ACTIVE
        self._shared_keys: Tuple[int, ...] = ()
        self._private_pages = 0
        self._reservations: List[PageAdmissionReservation] = []
        self._charged_pages = 0
        self._operation_token: Optional[object] = None
        self._poisoned_error: Optional[BaseException] = None

    @property
    def controller(self) -> KeyedPageAdmission:
        return self._controller

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    @property
    def active(self) -> bool:
        with self._lock:
            return self._state == self._ACTIVE

    @property
    def poisoned(self) -> bool:
        with self._lock:
            return self._state == self._POISONED

    @property
    def shared_keys(self) -> Tuple[int, ...]:
        with self._lock:
            return self._shared_keys

    @property
    def private_pages(self) -> int:
        with self._lock:
            return self._private_pages

    @property
    def reservations(self) -> Tuple[PageAdmissionReservation, ...]:
        """The exact controller-local tokens, exposed read-only for diagnostics."""

        with self._lock:
            return tuple(self._reservations)

    @property
    def charged_pages(self) -> int:
        """Permits charged when each delta was granted (observational only)."""

        with self._lock:
            return self._charged_pages

    @property
    def exclusive(self) -> bool:
        with self._lock:
            return any(reservation.exclusive for reservation in self._reservations)

    @property
    def reserve_in_progress(self) -> bool:
        with self._lock:
            return self._operation_token is not None

    @property
    def poisoned_error(self) -> Optional[BaseException]:
        with self._lock:
            return self._poisoned_error

    def _raise_unavailable_locked(self, operation: str) -> None:
        if self._state == self._POISONED:
            error = PageAdmissionPoisonedError(
                f"cannot {operation}: page admission lease is poisoned"
            )
            error.__cause__ = self._poisoned_error
            raise error
        raise RuntimeError(f"cannot {operation}: page admission lease is {self._state}")

    async def reserve_to(self, demand: PageAdmissionDemand) -> "PageAdmissionLease":
        """Grow this lease to cover ``demand`` without releasing old ownership."""

        if not isinstance(demand, PageAdmissionDemand):
            raise TypeError("reserve_to requires a PageAdmissionDemand")

        with self._lock:
            if self._state != self._ACTIVE:
                self._raise_unavailable_locked("reserve capacity")
            if self._operation_token is not None:
                raise RuntimeError(
                    "page admission lease already has a reserve in progress"
                )

            current_keys = set(self._shared_keys)
            new_shared_keys = tuple(
                key for key in demand.shared_keys if key not in current_keys
            )
            private_delta = max(0, demand.private_pages - self._private_pages)
            effective_shared_keys = tuple(
                dict.fromkeys((*self._shared_keys, *new_shared_keys))
            )
            effective_private_pages = self._private_pages + private_delta

            if not new_shared_keys and private_delta == 0:
                return self

            # An exclusive owner already pays the whole controller budget.  It
            # only needs to remember the larger logical footprint.
            if any(reservation.exclusive for reservation in self._reservations):
                self._shared_keys = effective_shared_keys
                self._private_pages = effective_private_pages
                return self

            operation_token = object()
            self._operation_token = operation_token
            old_reservations = tuple(self._reservations)
            upgrade = bool(old_reservations) and (
                len(effective_shared_keys) + effective_private_pages
                > self._controller.total_pages
            )

        try:
            if upgrade:
                reservation = await self._controller.upgrade_to_exclusive(
                    old_reservations
                )
            else:
                reservation = await self._controller.acquire_keyed(
                    new_shared_keys, private_delta
                )
        except BaseException:
            with self._lock:
                if self._operation_token is operation_token:
                    self._operation_token = None
            raise

        poison_error: Optional[BaseException] = None
        with self._lock:
            if self._operation_token is not operation_token:
                # Mutating lifecycle methods reject an in-flight reserve, so
                # reaching this branch means internal state corruption.  The
                # controller now owns a token which cannot safely be assigned.
                corruption = RuntimeError(
                    "page admission lease lost its reserve operation identity"
                )
                self._controller.poison(corruption)
                self._state = self._POISONED
                self._poisoned_error = corruption
                raise corruption

            if upgrade:
                # upgrade_to_exclusive atomically consumed every exact old
                # token.  Never retain their stale identities in the wrapper.
                self._reservations = [reservation]
                self._charged_pages = self._controller.total_pages
            elif reservation.reservation_id != 0:
                self._reservations.append(reservation)
                self._charged_pages += reservation.charged_pages
            self._shared_keys = effective_shared_keys
            self._private_pages = effective_private_pages
            self._operation_token = None
            if self._state == self._POISONED:
                poison_error = self._poisoned_error

        if poison_error is not None:
            error = PageAdmissionPoisonedError(
                "page admission lease was poisoned while reserving capacity"
            )
            error.__cause__ = poison_error
            raise error
        return self

    def transfer_to(self, target: "PageAdmissionLease") -> "PageAdmissionLease":
        """Move exact ownership into a fresh same-controller lease.

        The target must be active and empty.  Merging two independently active
        owners would change keyed refcounts and is intentionally not supported.
        """

        if not isinstance(target, PageAdmissionLease):
            raise TypeError("target must be a PageAdmissionLease")
        if target is self:
            raise ValueError("cannot transfer a page admission lease to itself")
        if target._controller is not self._controller:
            raise RuntimeError(
                "cannot transfer page admission ownership across controllers"
            )

        first, second = sorted((self, target), key=id)
        with first._lock:
            with second._lock:
                if self._state != self._ACTIVE:
                    self._raise_unavailable_locked("transfer ownership")
                if self._operation_token is not None:
                    raise RuntimeError(
                        "cannot transfer page admission ownership while a "
                        "reserve is in progress"
                    )
                if target._state != target._ACTIVE:
                    target._raise_unavailable_locked("receive ownership")
                if target._operation_token is not None:
                    raise RuntimeError(
                        "cannot transfer into a lease with a reserve in progress"
                    )
                if (
                    target._shared_keys
                    or target._private_pages
                    or target._reservations
                    or target._charged_pages
                ):
                    raise RuntimeError("page admission transfer target must be empty")

                target._shared_keys = self._shared_keys
                target._private_pages = self._private_pages
                # Preserve reservation *object* identity.  A copied dataclass
                # compares equal but cannot release controller-local ownership.
                target._reservations = self._reservations
                target._charged_pages = self._charged_pages

                self._shared_keys = ()
                self._private_pages = 0
                self._reservations = []
                self._charged_pages = 0
                self._state = self._MOVED
        return target

    def move(self) -> "PageAdmissionLease":
        """Create a fresh lease and transfer this lease's ownership into it."""

        target = PageAdmissionLease(self._controller)
        return self.transfer_to(target)

    def release(self) -> bool:
        """Release this lease once; return ``False`` for stale cleanup calls.

        Released and moved-from leases are idempotent no-ops.  Poisoned leases
        are also no-ops, but intentionally retain their controller tokens as a
        quarantine.  A release racing ``reserve_to`` raises so callers cannot
        accidentally leak a just-granted delta.
        """

        with self._lock:
            if self._state in (self._MOVED, self._RELEASED, self._POISONED):
                return False
            if self._operation_token is not None:
                raise RuntimeError(
                    "cannot release page admission ownership while a reserve "
                    "is in progress"
                )
            try:
                self._controller.release_keyed_many(tuple(self._reservations))
            except BaseException as error:
                # release_keyed_many validates the whole set before mutation.
                # Keep every token and fail the controller closed on any
                # identity/accounting violation.
                self._state = self._POISONED
                self._poisoned_error = error
                self._controller.poison(error)
                raise

            self._shared_keys = ()
            self._private_pages = 0
            self._reservations = []
            self._charged_pages = 0
            self._state = self._RELEASED
            return True

    def poison(self, error: BaseException) -> bool:
        """Quarantine owned capacity and fail current/future controller waits."""

        if not isinstance(error, BaseException):
            raise TypeError("page admission poison cause must be an exception")
        with self._lock:
            if self._state == self._POISONED:
                return False
            if self._state in (self._MOVED, self._RELEASED):
                return False

            has_uncertain_capacity = bool(self._reservations) or (
                self._operation_token is not None
            )
            self._state = self._POISONED
            self._poisoned_error = error
            if has_uncertain_capacity:
                # Do this while the lease lock excludes release/transfer.  The
                # controller keeps active tokens valid but rejects every wait
                # and future acquire, exactly matching quarantine semantics.
                self._controller.poison(error)
            return True
