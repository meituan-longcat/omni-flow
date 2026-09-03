"""Transport contract, explicit handlers, and event-driven inflight barriers."""

from __future__ import annotations

import abc
import asyncio
import concurrent.futures
import contextvars
import inspect
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from enum import Enum
from typing import Awaitable, Callable, Dict, Optional, Tuple, Union

from omni_flow.control_flow.protocol.events import (
    ActivationSettlement,
    ActivationTerminalSettlement,
    DataEvent,
    DeliverySettlement,
    LeaseSeal,
    LeaseSealBatch,
    ProtocolEvent,
    ProtocolInvariantError,
    ResultEnvelope,
    ResultKind,
    TerminalStatus,
)
from omni_flow.control_flow.protocol.ids import RequestKey

from .models import (
    DeliveryAck,
    HandlerNotFound,
    LateBusinessMessage,
    MessageFamily,
)


SettlementEvent = Union[
    DeliverySettlement, ActivationTerminalSettlement, ActivationSettlement
]
LeaseEvent = Union[LeaseSeal, LeaseSealBatch]
MaybeAwaitable = Union[object, Awaitable[object]]


@dataclass(slots=True)
class HandlerSet:
    """Handlers are separate so no consumer has to inspect a CtrlKind."""

    on_data: Optional[Callable[[DataEvent], MaybeAwaitable]] = None
    on_settlement: Optional[Callable[[SettlementEvent], MaybeAwaitable]] = None
    on_lease: Optional[Callable[[LeaseEvent], MaybeAwaitable]] = None
    on_result: Optional[Callable[[ResultEnvelope], MaybeAwaitable]] = None
    on_delivery_begin: Optional[Callable[[], MaybeAwaitable]] = None
    on_delivery_end: Optional[Callable[[], MaybeAwaitable]] = None
    on_resource_activity: Optional[Callable[[], MaybeAwaitable]] = None


@dataclass(frozen=True, slots=True)
class TerminalTombstone:
    marked_at: float
    message_id: str | None = None
    fingerprint: bytes | None = None
    graph_id: str | None = None
    node_key: str | None = None
    handler_result: object = None
    terminal_status: TerminalStatus | None = None


@dataclass(frozen=True, slots=True)
class RetirementLease:
    """Ownership token for one reversible ingress-retirement transition.

    Terminal closing is graph-wide, while remote retirement belongs to one
    process-local context incarnation.  A lease prevents cleanup from an old
    or sibling context from reopening request ingress owned by somebody else.
    """

    request: RequestKey
    generation: int
    lease_id: int


@dataclass(frozen=True, slots=True)
class RetirementResult:
    """Generation-CAS result for process-local retirement cleanup."""

    accepted: bool
    generation: int | None
    handlers_removed: int = 0


class TerminalDisposition(str, Enum):
    NEW = "new"
    EXACT = "exact"
    CONFLICT = "conflict"
    BUSINESS_REJECTED = "business_rejected"


class ReplayCapacityExceeded(RuntimeError):
    """Accepted replay metadata budget is exhausted before handler execution."""


class _ReplayBudget(str, Enum):
    BUSINESS = "business"
    RESULT = "result"
    LEASE = "lease"
    CONTROL = "control"


@dataclass(slots=True)
class _BootstrapFlight:
    generation: int
    graph_id: str
    future: concurrent.futures.Future[None]
    owner_task: asyncio.Task | None = None
    registered_keys: set[tuple[RequestKey, str]] | None = None


@dataclass(frozen=True, slots=True)
class _AcceptedReplay:
    accepted_at: float
    fingerprint: bytes
    graph_id: str
    node_key: str
    handler_result: object
    budget: _ReplayBudget


@dataclass(frozen=True, slots=True)
class _ReplayFlight:
    fingerprint: bytes
    graph_id: str
    node_key: str
    future: concurrent.futures.Future[object]
    budget: _ReplayBudget


_BOOTSTRAP_CONTEXT: contextvars.ContextVar[
    tuple[int, RequestKey, int] | None
] = contextvars.ContextVar("control_flow_bootstrap_context", default=None)
_PROTOCOL_FINGERPRINT_CONTEXT: contextvars.ContextVar[
    tuple[ProtocolEvent, bytes] | None
] = contextvars.ContextVar("control_flow_protocol_fingerprint_context", default=None)


def protocol_message_fingerprint(message: ProtocolEvent) -> bytes:
    """Return the lightweight identity-only replay marker.

    Replay identity is carried by the transport key
    ``(RequestKey, family, message_id)`` and by the runtime ``dedup_key``.  Do
    not recursively serialize arbitrary business payloads merely to reject a
    buggy same-id/different-content retry.  This keeps accepted retry
    suppression while matching the baseline's payload-agnostic ACK contract.
    """

    current = _PROTOCOL_FINGERPRINT_CONTEXT.get()
    if current is not None and current[0] is message:
        return current[1]
    return b""


def transport_message_fingerprint(
    message: ProtocolEvent,
) -> bytes:
    return protocol_message_fingerprint(message)


def family_for_event(event: ProtocolEvent) -> MessageFamily:
    if isinstance(event, DataEvent):
        return MessageFamily.DATA
    if isinstance(
        event,
        (DeliverySettlement, ActivationTerminalSettlement, ActivationSettlement),
    ):
        return MessageFamily.SETTLEMENT
    if isinstance(event, (LeaseSeal, LeaseSealBatch)):
        return MessageFamily.LEASE
    if isinstance(event, ResultEnvelope):
        return MessageFamily.RESULT
    raise TypeError(f"unsupported transport event {type(event).__name__}")


class _InflightLedger:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._total = 0
        self._by_request: Dict[RequestKey, int] = {}
        self._waiters: list[
            tuple[RequestKey | None, asyncio.AbstractEventLoop, asyncio.Future]
        ] = []

    def begin(self, request: RequestKey) -> None:
        with self._lock:
            self._total += 1
            self._by_request[request] = self._by_request.get(request, 0) + 1

    def end(self, request: RequestKey) -> None:
        notify = []
        with self._lock:
            self._total -= 1
            remaining = self._by_request[request] - 1
            if remaining:
                self._by_request[request] = remaining
            else:
                self._by_request.pop(request, None)
            kept = []
            for target, loop, future in self._waiters:
                idle = self._total == 0 if target is None else target not in self._by_request
                if idle:
                    notify.append((loop, future))
                else:
                    kept.append((target, loop, future))
            self._waiters = kept
        for loop, future in notify:
            loop.call_soon_threadsafe(self._resolve, future)

    @staticmethod
    def _resolve(future: asyncio.Future) -> None:
        if not future.done():
            future.set_result(None)

    async def wait(self, request: RequestKey | None = None) -> None:
        loop = asyncio.get_running_loop()
        with self._lock:
            idle = self._total == 0 if request is None else request not in self._by_request
            if idle:
                return
            future = loop.create_future()
            self._waiters.append((request, loop, future))
        try:
            await future
        finally:
            with self._lock:
                self._waiters = [entry for entry in self._waiters if entry[2] is not future]

    def count(self, request: RequestKey | None = None) -> int:
        with self._lock:
            return self._total if request is None else self._by_request.get(request, 0)


class HandlerRegistry:
    """Request/node handlers pinned to their owner event loop."""

    def __init__(
        self,
        *,
        terminal_ttl_s: float = 300.0,
        max_terminal_tombstones: int = 10_000,
        bootstrap_timeout_s: float = 60.0,
        replay_ttl_s: float | None = None,
        max_replay_records: int | None = None,
        max_replay_records_per_request: int = 65_536,
        max_result_replay_records: int | None = None,
        max_result_replay_records_per_request: int = 65_536,
        max_lease_replay_records: int | None = None,
        max_lease_replay_records_per_request: int = 65_536,
        max_retained_requests: int | None = None,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        if terminal_ttl_s <= 0:
            raise ValueError("terminal_ttl_s must be positive")
        if max_terminal_tombstones <= 0:
            raise ValueError("max_terminal_tombstones must be positive")
        if bootstrap_timeout_s <= 0:
            raise ValueError("bootstrap_timeout_s must be positive")
        if replay_ttl_s is not None and replay_ttl_s <= 0:
            raise ValueError("replay_ttl_s must be positive")
        if replay_ttl_s is not None and replay_ttl_s != terminal_ttl_s:
            raise ValueError("terminal and replay retention must be identical")
        for name, value in (
            ("max_replay_records", max_replay_records),
            ("max_result_replay_records", max_result_replay_records),
            ("max_lease_replay_records", max_lease_replay_records),
        ):
            if value is not None and value <= 0:
                raise ValueError(f"{name} must be positive")
        if min(
            max_replay_records_per_request,
            max_result_replay_records_per_request,
            max_lease_replay_records_per_request,
        ) <= 0:
            raise ValueError("replay record limits must be positive")
        retained_limit = (
            max_terminal_tombstones
            if max_retained_requests is None
            else min(max_retained_requests, max_terminal_tombstones)
        )
        if retained_limit <= 0:
            raise ValueError("max_retained_requests must be positive")
        self._lock = threading.Lock()
        self._handlers: Dict[
            Tuple[RequestKey, str], tuple[asyncio.AbstractEventLoop, HandlerSet]
        ] = {}
        self._handler_keys: Dict[RequestKey, set[tuple[RequestKey, str]]] = {}
        self._terminal_ttl_s = terminal_ttl_s
        self._max_terminal_tombstones = max_terminal_tombstones
        self._monotonic = monotonic
        self._bootstrap_timeout_s = bootstrap_timeout_s
        self._replay_ttl_s = terminal_ttl_s
        self._max_retained_requests = retained_limit
        # One primary ERROR, one aggregated pre-finish cleanup ERROR, and the
        # final SYSTEM_FINISH are the bounded owner control records.
        self._reserved_control_records_per_request = 3
        per_request_limits = {
            _ReplayBudget.BUSINESS: max_replay_records_per_request,
            _ReplayBudget.RESULT: max_result_replay_records_per_request,
            _ReplayBudget.LEASE: max_lease_replay_records_per_request,
            _ReplayBudget.CONTROL: self._reserved_control_records_per_request,
        }
        global_limits = {
            _ReplayBudget.BUSINESS: max_replay_records
            if max_replay_records is not None
            else retained_limit * max_replay_records_per_request,
            _ReplayBudget.RESULT: max_result_replay_records
            if max_result_replay_records is not None
            else retained_limit * max_result_replay_records_per_request,
            _ReplayBudget.LEASE: max_lease_replay_records
            if max_lease_replay_records is not None
            else retained_limit * max_lease_replay_records_per_request,
            _ReplayBudget.CONTROL: (
                retained_limit * self._reserved_control_records_per_request
            ),
        }
        self._max_replay_records_per_request_by_budget = per_request_limits
        self._max_replay_records_by_budget = global_limits
        # Keep the historical attributes for diagnostics and callers that tune
        # the ordinary data/settlement replay budget.
        self._max_replay_records_per_request = max_replay_records_per_request
        self._max_replay_records = global_limits[_ReplayBudget.BUSINESS]
        self._effective_admission_limit = min(
            retained_limit,
            *(
                global_limits[budget] // per_request_limits[budget]
                for budget in _ReplayBudget
            ),
        )
        if self._effective_admission_limit <= 0:
            raise ValueError("global replay budget cannot admit one request")
        self._terminal: OrderedDict[RequestKey, TerminalTombstone] = OrderedDict()
        # A remote participant may become locally idle while another process is
        # still doing long-running work for the same GC. Retiring that local
        # participant releases its handlers without making the whole request
        # terminal. Keep accepted replay for a bounded interval so delayed
        # duplicates remain idempotent, while a genuinely new packet can lazy
        # bootstrap the participant again.
        self._retired: OrderedDict[RequestKey, float] = OrderedDict()
        self._graphs: Dict[RequestKey, str] = {}
        self._bootstrap: Optional[Callable[..., MaybeAwaitable]] = None
        self._bootstraps: Dict[RequestKey, _BootstrapFlight] = {}
        self._bootstrapped: Dict[RequestKey, int] = {}
        self._generations: Dict[RequestKey, int] = {}
        self._next_generation = 0
        self._replay: OrderedDict[
            tuple[RequestKey, MessageFamily, str], _AcceptedReplay
        ] = OrderedDict()
        self._replay_flights: Dict[
            tuple[RequestKey, MessageFamily, str], _ReplayFlight
        ] = {}
        self._replay_keys: Dict[
            RequestKey, set[tuple[RequestKey, MessageFamily, str]]
        ] = {}
        self._replay_counts: Dict[_ReplayBudget, Dict[RequestKey, int]] = {
            budget: {} for budget in _ReplayBudget
        }
        self._replay_flight_counts: Dict[_ReplayBudget, Dict[RequestKey, int]] = {
            budget: {} for budget in _ReplayBudget
        }
        # Accepted plus in-flight records.  It makes every family-wide capacity
        # check O(1) while terminal expiry still removes a whole request group.
        self._replay_totals: Dict[_ReplayBudget, int] = {
            budget: 0 for budget in _ReplayBudget
        }
        self._admitted: OrderedDict[RequestKey, None] = OrderedDict()
        self._finish_reservations: Dict[
            RequestKey, tuple[RequestKey, MessageFamily, str]
        ] = {}
        # Terminal closing is graph-wide. Reversible retirement is owned by a
        # specific context generation and may have more than one participant
        # in the shared InMemory transport. Keeping the states separate avoids
        # one participant cleanup reopening the owner's terminal fence.
        self._terminal_closing: set[RequestKey] = set()
        self._retirement_leases: Dict[
            RequestKey, Dict[int, RetirementLease]
        ] = {}
        self._next_retirement_lease_id = 0
        # A graph context can fix CANCELLED/FAILED before its SYSTEM_FINISH is
        # delivered, and a remote participant never receives its own final
        # result at all.  Keep that process-local disposition separate from a
        # terminal tombstone: it may suppress DATA after the request fence has
        # won, but it must not unregister handlers or manufacture final-message
        # identity.  The hint is folded into the tombstone by terminal cleanup.
        self._terminal_status_hints: Dict[RequestKey, TerminalStatus] = {}

    def begin_closing(self, request: RequestKey) -> None:
        """Fence business while terminal cleanup still ACKs teardown tails."""

        with self._lock:
            if request in self._terminal:
                return
            if request not in self._graphs:
                raise LateBusinessMessage(f"unknown request {request!r} cannot close")
            self._terminal_closing.add(request)

    def begin_retiring(self, request: RequestKey) -> RetirementLease:
        """Acquire a generation-scoped reversible participant fence."""

        with self._lock:
            if request in self._terminal:
                # Terminal ingress already provides the stronger fence, but a
                # remote context must still be allowed to drain its local
                # finalizers and retire. Return a non-published lease whose
                # later completion is an idempotent no-op.
                self._next_retirement_lease_id += 1
                return RetirementLease(
                    request=request,
                    generation=self._generations.get(request, 0),
                    lease_id=self._next_retirement_lease_id,
                )
            if request not in self._graphs:
                raise LateBusinessMessage(f"unknown request {request!r} cannot close")
            generation = self._generations.get(request)
            if generation is None:
                generation = self._new_generation_locked(request)
            self._next_retirement_lease_id += 1
            lease = RetirementLease(
                request=request,
                generation=generation,
                lease_id=self._next_retirement_lease_id,
            )
            self._retirement_leases.setdefault(request, {})[
                lease.lease_id
            ] = lease
            return lease

    def cancel_retiring(
        self,
        request: RequestKey,
        retirement_lease: RetirementLease,
    ) -> None:
        """Release only the caller's reversible retirement fence."""

        with self._lock:
            if request in self._terminal:
                return
            self._release_retirement_lease_locked(
                request, retirement_lease
            )

    def _owns_retirement_lease_locked(
        self,
        request: RequestKey,
        retirement_lease: RetirementLease,
    ) -> bool:
        leases = self._retirement_leases.get(request)
        return (
            leases is not None
            and retirement_lease.request == request
            and self._generations.get(request)
            == retirement_lease.generation
            and leases.get(retirement_lease.lease_id)
            == retirement_lease
        )

    def _release_retirement_lease_locked(
        self,
        request: RequestKey,
        retirement_lease: RetirementLease,
    ) -> bool:
        if not self._owns_retirement_lease_locked(
            request, retirement_lease
        ):
            return False
        leases = self._retirement_leases[request]
        leases.pop(retirement_lease.lease_id)
        if not leases:
            self._retirement_leases.pop(request)
        return True

    def _closing_disposition_locked(
        self, request: RequestKey
    ) -> bool | None:
        """Return tail-ACK policy, or None when ingress remains open."""

        if request in self._terminal_closing:
            return True
        if self._retirement_leases.get(request):
            return False
        return None

    def _cancelled_data_tail_locked(
        self,
        request: RequestKey,
        family: MessageFamily,
    ) -> bool:
        if family is not MessageFamily.DATA:
            return False
        tombstone = self._terminal.get(request)
        return (
            tombstone is not None
            and tombstone.terminal_status is TerminalStatus.CANCELLED
        ) or (
            self._terminal_status_hints.get(request)
            is TerminalStatus.CANCELLED
        )

    def mark_terminal_status(
        self,
        request: RequestKey,
        terminal_status: TerminalStatus,
    ) -> None:
        """Publish a locally fixed outcome without terminalizing the request.

        Distributed participants do not receive the owner's SYSTEM_FINISH, and
        the owner itself has an ACK window between freezing that result and
        installing its local tombstone.  Publishing the status at the graph
        fence closes both windows.  Only CANCELLED changes DATA dispatch (late
        frames become acknowledged no-ops); FAILED/SUCCEEDED remain fail-closed
        and are retained here only to detect contradictory terminal cleanup.
        """

        if not isinstance(terminal_status, TerminalStatus):
            raise TypeError("terminal_status must be TerminalStatus")
        with self._lock:
            self._prune_terminal_locked(self._monotonic())
            if request in self._terminal:
                self._mark_terminal_locked(
                    request,
                    message_id=None,
                    fingerprint=None,
                    terminal_status=terminal_status,
                )
                return
            if (
                request not in self._graphs
                and request not in self._terminal_closing
                and request not in self._retirement_leases
            ):
                raise LateBusinessMessage(
                    f"unknown request {request!r} cannot fix terminal status"
                )
            existing = self._terminal_status_hints.get(request)
            if existing is not None and existing is not terminal_status:
                if (
                    existing is TerminalStatus.FAILED
                    and terminal_status is TerminalStatus.CANCELLED
                ):
                    # Before SYSTEM_FINISH is frozen, an explicit user cancel
                    # is the one legal outcome promotion: GraphCallLifecycle
                    # deliberately gives it precedence over an earlier sibling
                    # failure.  No other transition may weaken a local fence.
                    self._terminal_status_hints[request] = terminal_status
                    return
                raise ProtocolInvariantError(
                    "terminal status conflicts with locally fixed outcome"
                )
            self._terminal_status_hints[request] = terminal_status

    def set_bootstrap(self, callback: Callable[..., MaybeAwaitable]) -> None:
        """Install the one process-wide lazy request bootstrap callback."""

        if not callable(callback):
            raise TypeError("bootstrap callback must be callable")
        with self._lock:
            self._bootstrap = callback

    def bind_graph(self, request: RequestKey, graph_id: str) -> int:
        if not graph_id:
            raise ValueError("graph_id must not be empty")
        with self._lock:
            now = self._monotonic()
            self._prune_terminal_locked(now)
            self._prune_replay_locked(now)
            self._admit_request_locked(request)
            self._validate_mutation_generation_locked(request, "graph binding")
            current = self._graphs.get(request)
            if current is not None and current != graph_id:
                raise ValueError(
                    f"request {request!r} is already bound to graph {current!r}"
                )
            self._graphs[request] = graph_id
            # A new bootstrap has made this request active again. Its accepted
            # replay records now belong to an active request and must not age
            # out underneath it.
            self._retired.pop(request, None)
            return self._generation_locked(request)

    def graph_id(self, request: RequestKey) -> str | None:
        """Return the immutable graph binding used for dispatch."""

        with self._lock:
            now = self._monotonic()
            self._prune_terminal_locked(now)
            self._prune_replay_locked(now)
            return self._graphs.get(request)

    def dispatch_graph_id(
        self,
        request: RequestKey,
        family: MessageFamily,
        message_id: str,
    ) -> str | None:
        """Resolve active or retained immutable graph identity for a packet."""

        with self._lock:
            self._prune_terminal_locked(self._monotonic())
            active = self._graphs.get(request)
            if active is not None:
                return active
            key = (request, family, message_id)
            accepted = self._replay.get(key)
            if accepted is not None:
                return accepted.graph_id
            flight = self._replay_flights.get(key)
            if flight is not None:
                return flight.graph_id
            terminal = self._terminal.get(request)
            if terminal is not None:
                if terminal.graph_id is not None:
                    return terminal.graph_id
                retained_keys = self._replay_keys.get(request)
                if retained_keys:
                    retained = self._replay.get(next(iter(retained_keys)))
                    if retained is not None:
                        return retained.graph_id
            return None

    def rollback_request_registration(
        self,
        request: RequestKey,
        graph_id: str,
        generation: int,
        retirement_lease: RetirementLease | None = None,
    ) -> bool:
        """Roll back a failed registration attempt without making it terminal.

        The generation/spec fence prevents an old failed creator from tearing
        down a newer retry.  Accepted replay and terminal state are never
        removed by this operation.
        """

        with self._lock:
            if (
                request in self._terminal
                or request in self._terminal_status_hints
                or request in self._replay_keys
            ):
                return False
            if self._generations.get(request) != generation:
                return False
            if self._graphs.get(request) != graph_id:
                return False
            if request in self._handler_keys:
                return False
            if request in self._terminal_closing:
                return False
            if retirement_lease is not None:
                leases = self._retirement_leases.get(request)
                if leases is None or len(leases) != 1:
                    return False
                if not self._release_retirement_lease_locked(
                    request, retirement_lease
                ):
                    return False
            elif self._retirement_leases.get(request):
                return False
            self._graphs.pop(request, None)
            self._bootstrapped.pop(request, None)
            if request not in self._bootstraps:
                self._generations.pop(request, None)
            self._release_orphan_admission_locked(request)
            return True

    def register(
        self,
        request: RequestKey,
        node_key: str,
        handlers: HandlerSet,
        *,
        loop: asyncio.AbstractEventLoop | None = None,
    ) -> None:
        owner = loop or asyncio.get_running_loop()
        with self._lock:
            self._prune_terminal_locked(self._monotonic())
            self._admit_request_locked(request)
            self._validate_mutation_generation_locked(request, "handler registration")
            key = (request, node_key)
            is_new = key not in self._handlers
            self._handlers[key] = (owner, handlers)
            if is_new:
                self._handler_keys.setdefault(request, set()).add(key)
            token = _BOOTSTRAP_CONTEXT.get()
            if token is not None and token[0] == id(self) and token[1] == request:
                flight = self._bootstraps.get(request)
                if flight is not None and flight.generation == token[2]:
                    if flight.registered_keys is None:
                        flight.registered_keys = set()
                    flight.registered_keys.add(key)

    def _validate_mutation_generation_locked(
        self, request: RequestKey, operation: str
    ) -> None:
        token = _BOOTSTRAP_CONTEXT.get()
        if token is not None and token[0] == id(self) and token[1] == request:
            if self._generations.get(request) != token[2]:
                raise LateBusinessMessage(
                    f"request {request!r} became terminal during bootstrap"
                )
        if request in self._terminal:
            raise LateBusinessMessage(
                f"request {request!r} is terminal; {operation} is forbidden"
            )

    def unregister(self, request: RequestKey, node_key: str) -> None:
        with self._lock:
            self._remove_handler_locked((request, node_key))

    def has_handler(
        self, request: RequestKey, node_key: str, family: MessageFamily
    ) -> bool:
        """Read-only compatibility check; never invokes request bootstrap."""

        with self._lock:
            binding = self._handlers.get((request, node_key))
            if binding is None:
                return False
            handlers = binding[1]
            return {
                MessageFamily.DATA: handlers.on_data,
                MessageFamily.SETTLEMENT: handlers.on_settlement,
                MessageFamily.LEASE: handlers.on_lease,
                MessageFamily.RESULT: handlers.on_result,
            }[family] is not None

    def _remove_handler_locked(self, key: tuple[RequestKey, str]) -> None:
        if self._handlers.pop(key, None) is None:
            return
        keys = self._handler_keys.get(key[0])
        if keys is not None:
            keys.discard(key)
            if not keys:
                self._handler_keys.pop(key[0], None)

    def _admit_request_locked(self, request: RequestKey) -> bool:
        if request in self._admitted:
            return False
        if len(self._admitted) >= self._effective_admission_limit:
            raise ReplayCapacityExceeded("retained request admission budget exhausted")
        self._admitted[request] = None
        return True

    def _release_orphan_admission_locked(self, request: RequestKey) -> None:
        if (
            request in self._terminal
            or request in self._terminal_status_hints
            or request in self._graphs
        ):
            return
        if request in self._handler_keys or request in self._bootstraps:
            return
        if request in self._replay_keys:
            return
        if any(
            counts.get(request, 0)
            for counts in self._replay_flight_counts.values()
        ):
            return
        self._admitted.pop(request, None)

    def _prune_terminal_locked(self, now: float) -> None:
        expires_before = now - self._terminal_ttl_s
        while self._terminal:
            request, tombstone = next(iter(self._terminal.items()))
            if tombstone.marked_at > expires_before:
                break
            self._terminal.popitem(last=False)
            self._remove_request_replay_locked(request)
            self._admitted.pop(request, None)
            self._terminal_status_hints.pop(request, None)
            self._forget_generation_locked(request)

    def _prune_replay_locked(self, now: float) -> None:
        # Active requests never lose accepted metadata silently. A retired
        # remote participant, however, has no live handlers and may never see
        # the request's final frame, so its replay/admission state needs its own
        # bounded retirement period.
        expires_before = now - self._replay_ttl_s
        while self._retired:
            request, retired_at = next(iter(self._retired.items()))
            if retired_at > expires_before:
                break
            self._retired.popitem(last=False)
            self._remove_request_replay_locked(request)
            self._admitted.pop(request, None)
            self._forget_generation_locked(request)

    def _remove_request_replay_locked(self, request: RequestKey) -> None:
        for key in self._replay_keys.pop(request, ()):
            self._replay.pop(key, None)
        for budget, counts in self._replay_counts.items():
            self._replay_totals[budget] -= counts.pop(request, 0)

    def _ensure_replay_capacity_locked(
        self, request: RequestKey, *, budget: _ReplayBudget
    ) -> None:
        admitted_now = self._admit_request_locked(request)
        try:
            count = (
                self._replay_counts[budget].get(request, 0)
                + self._replay_flight_counts[budget].get(request, 0)
            )
            if count >= self._max_replay_records_per_request_by_budget[budget]:
                raise ReplayCapacityExceeded(
                    f"accepted {budget.value} replay budget exhausted "
                    f"for request {request!r}"
                )
            if (
                self._replay_totals[budget]
                >= self._max_replay_records_by_budget[budget]
            ):
                raise ReplayCapacityExceeded(
                    f"global accepted {budget.value} replay budget exhausted"
                )
        except BaseException:
            if admitted_now:
                self._admitted.pop(request, None)
            raise

    def _reserve_replay_locked(
        self,
        request: RequestKey,
        family: MessageFamily,
        message_id: str,
        fingerprint: bytes,
        graph_id: str,
        node_key: str,
        budget: _ReplayBudget,
    ) -> tuple[str, object, _ReplayFlight | None]:
        key = (request, family, message_id)
        accepted = self._replay.get(key)
        if accepted is not None:
            if (
                accepted.fingerprint == fingerprint
                and accepted.graph_id == graph_id
                and accepted.node_key == node_key
            ):
                return "exact", accepted.handler_result, None
            return "conflict", None, None
        flight = self._replay_flights.get(key)
        if flight is not None:
            if (
                flight.fingerprint == fingerprint
                and flight.graph_id == graph_id
                and flight.node_key == node_key
            ):
                return "inflight", None, flight
            return "conflict", None, flight
        self._ensure_replay_capacity_locked(request, budget=budget)
        flight = _ReplayFlight(
            fingerprint, graph_id, node_key, concurrent.futures.Future(), budget
        )
        self._replay_flights[key] = flight
        counts = self._replay_flight_counts[budget]
        counts[request] = counts.get(request, 0) + 1
        self._replay_totals[budget] += 1
        return "owner", None, flight

    def _fail_replay_flight(
        self,
        key: tuple[RequestKey, MessageFamily, str],
        flight: _ReplayFlight,
        exc: BaseException,
    ) -> None:
        with self._lock:
            if self._replay_flights.get(key) is flight:
                self._replay_flights.pop(key, None)
                self._decrement_replay_flight_count_locked(key[0], flight)
            if self._finish_reservations.get(key[0]) == key:
                self._finish_reservations.pop(key[0], None)
            self._release_orphan_admission_locked(key[0])
        if not flight.future.done():
            flight.future.set_exception(exc)
            try:
                flight.future.exception()
            except BaseException:
                pass

    def _ack_replay_flight_without_retention(
        self,
        key: tuple[RequestKey, MessageFamily, str],
        flight: _ReplayFlight,
    ) -> None:
        """Resolve a cancelled DATA tail without consuming replay capacity.

        The request-level frozen cancellation disposition (an early status
        hint or its eventual tombstone) already makes every later DATA delivery
        an idempotent no-op. Retaining one accepted record per tail message
        would add no semantic information and could exhaust the ordinary
        business replay budget during a cancellation storm.
        """

        with self._lock:
            if self._replay_flights.get(key) is flight:
                self._replay_flights.pop(key, None)
                self._decrement_replay_flight_count_locked(key[0], flight)
            self._release_orphan_admission_locked(key[0])
        if not flight.future.done():
            flight.future.set_result(None)

    def _decrement_replay_flight_count_locked(
        self,
        request: RequestKey,
        flight: _ReplayFlight,
        *,
        release_capacity: bool = True,
    ) -> None:
        counts = self._replay_flight_counts[flight.budget]
        remaining = counts.get(request, 0) - 1
        if remaining > 0:
            counts[request] = remaining
        else:
            counts.pop(request, None)
        if release_capacity:
            self._replay_totals[flight.budget] -= 1

    def _accept_replay_flight(
        self,
        key: tuple[RequestKey, MessageFamily, str],
        flight: _ReplayFlight,
        *,
        handler_result: object,
        is_system_finish: bool,
        terminal_status: TerminalStatus | None = None,
    ) -> None:
        request, _family, message_id = key
        with self._lock:
            now = self._monotonic()
            self._prune_replay_locked(now)
            if is_system_finish:
                # Validate/fix the request terminal identity before publishing
                # the accepted replay record.  A conflicting final can never
                # leave behind a replayable success.
                self._mark_terminal_locked(
                    request,
                    message_id=message_id,
                    fingerprint=flight.fingerprint,
                    graph_id=flight.graph_id,
                    node_key=flight.node_key,
                    handler_result=handler_result,
                    terminal_status=terminal_status,
                )
            self._replay[key] = _AcceptedReplay(
                now,
                flight.fingerprint,
                flight.graph_id,
                flight.node_key,
                handler_result,
                flight.budget,
            )
            self._replay.move_to_end(key)
            self._replay_keys.setdefault(request, set()).add(key)
            accepted_counts = self._replay_counts[flight.budget]
            accepted_counts[request] = accepted_counts.get(request, 0) + 1
            if self._replay_flights.get(key) is flight:
                self._replay_flights.pop(key, None)
                self._decrement_replay_flight_count_locked(
                    request, flight, release_capacity=False
                )
            if self._finish_reservations.get(request) == key:
                self._finish_reservations.pop(request, None)
        if not flight.future.done():
            flight.future.set_result(handler_result)

    def _forget_generation_locked(self, request: RequestKey) -> None:
        if request in self._bootstraps:
            return
        if request in self._handler_keys:
            return
        self._generations.pop(request, None)
        self._bootstrapped.pop(request, None)

    def _new_generation_locked(self, request: RequestKey) -> int:
        self._next_generation += 1
        self._generations[request] = self._next_generation
        self._bootstrapped.pop(request, None)
        return self._next_generation

    def _generation_locked(self, request: RequestKey) -> int:
        generation = self._generations.get(request)
        if generation is None:
            generation = self._new_generation_locked(request)
        return generation

    @staticmethod
    def _cancel_task(task: asyncio.Task) -> None:
        if task.done():
            return
        loop = task.get_loop()
        if loop.is_running():
            loop.call_soon_threadsafe(task.cancel)

    def _abort_bootstrap_locked(
        self,
        request: RequestKey,
        flight: _BootstrapFlight,
        exc: BaseException,
        *,
        discard_generation: bool,
    ) -> None:
        if self._bootstraps.get(request) is flight:
            self._bootstraps.pop(request, None)
        for key in flight.registered_keys or ():
            self._remove_handler_locked(key)
        self._graphs.pop(request, None)
        self._bootstrapped.pop(request, None)
        if discard_generation and self._generations.get(request) == flight.generation:
            self._generations.pop(request, None)
        if not flight.future.done():
            flight.future.set_exception(exc)
        if flight.owner_task is not None:
            self._cancel_task(flight.owner_task)

    def _mark_terminal_locked(
        self,
        request: RequestKey,
        *,
        message_id: str | None,
        fingerprint: bytes | None,
        graph_id: str | None = None,
        node_key: str | None = None,
        handler_result: object = None,
        terminal_status: TerminalStatus | None = None,
    ) -> None:
        now = self._monotonic()
        self._prune_terminal_locked(now)
        bound_graph_id = self._graphs.get(request)
        if (
            graph_id is not None
            and bound_graph_id is not None
            and graph_id != bound_graph_id
        ):
            raise ProtocolInvariantError(
                "terminal graph_id conflicts with active request binding"
            )
        # Status-only cleanup does not have a terminal message/node identity,
        # but it still runs while the live request graph binding is available.
        # Preserve that immutable graph id before cleanup removes ``_graphs``.
        # Without this snapshot, a cancelled remote participant with no
        # accepted replay cannot resolve the graph for a late DATA packet and
        # therefore fails before reaching the intended ACK-and-drop fast path.
        effective_graph_id = graph_id or bound_graph_id
        hinted_status = self._terminal_status_hints.get(request)
        if (
            hinted_status is not None
            and terminal_status is not None
            and hinted_status is not terminal_status
        ):
            raise ProtocolInvariantError(
                "terminal status conflicts with locally fixed outcome"
            )
        effective_status = terminal_status or hinted_status
        existing = self._terminal.get(request)
        if existing is not None:
            if message_id is None:
                if effective_status is not None:
                    if (
                        existing.terminal_status is not None
                        and existing.terminal_status is not effective_status
                    ):
                        raise ProtocolInvariantError(
                            "terminal status conflicts with accepted terminal"
                        )
                    if existing.terminal_status is None:
                        self._terminal[request] = TerminalTombstone(
                            marked_at=existing.marked_at,
                            message_id=existing.message_id,
                            fingerprint=existing.fingerprint,
                            graph_id=existing.graph_id,
                            node_key=existing.node_key,
                            handler_result=existing.handler_result,
                            terminal_status=effective_status,
                        )
                self._terminal_status_hints.pop(request, None)
                return
            if existing.message_id is None:
                if (
                    existing.terminal_status is not None
                    and effective_status is not None
                    and existing.terminal_status is not effective_status
                ):
                    raise ProtocolInvariantError(
                        "terminal status conflicts with accepted terminal"
                    )
                self._terminal[request] = TerminalTombstone(
                    marked_at=existing.marked_at,
                    message_id=message_id,
                    fingerprint=fingerprint,
                    graph_id=effective_graph_id,
                    node_key=node_key,
                    handler_result=handler_result,
                    terminal_status=(
                        existing.terminal_status or effective_status
                    ),
                )
                self._terminal_status_hints.pop(request, None)
                return
            if (
                existing.message_id != message_id
                or existing.fingerprint != fingerprint
                or (graph_id is not None and existing.graph_id != graph_id)
                or (node_key is not None and existing.node_key != node_key)
            ):
                raise ProtocolInvariantError(
                    "terminal message conflicts with accepted terminal"
                )
            if (
                effective_status is not None
                and existing.terminal_status is not None
                and existing.terminal_status is not effective_status
            ):
                raise ProtocolInvariantError(
                    "terminal status conflicts with accepted terminal"
                )
            self._terminal_status_hints.pop(request, None)
            return
        self._admit_request_locked(request)
        self._retired.pop(request, None)
        self._new_generation_locked(request)
        self._terminal[request] = TerminalTombstone(
            marked_at=now,
            message_id=message_id,
            fingerprint=fingerprint,
            graph_id=effective_graph_id,
            node_key=node_key,
            handler_result=handler_result,
            terminal_status=effective_status,
        )
        self._terminal_status_hints.pop(request, None)
        self._terminal_closing.discard(request)
        self._retirement_leases.pop(request, None)
        self._terminal.move_to_end(request)
        pending = self._bootstraps.get(request)
        if pending is not None:
            self._abort_bootstrap_locked(
                request,
                pending,
                LateBusinessMessage(
                    f"request {request!r} became terminal during bootstrap"
                ),
                discard_generation=False,
            )
        self._prune_terminal_locked(now)

    def mark_terminal(
        self,
        request: RequestKey,
        *,
        message_id: str | None = None,
        fingerprint: bytes | None = None,
        graph_id: str | None = None,
        node_key: str | None = None,
        handler_result: object = None,
        terminal_status: TerminalStatus | None = None,
    ) -> None:
        if (message_id is None) != (fingerprint is None):
            raise ValueError("terminal message_id and fingerprint must be provided together")
        if message_id is not None and not message_id:
            raise ValueError("terminal message_id must not be empty")
        if fingerprint is not None and not isinstance(fingerprint, bytes):
            raise TypeError("terminal fingerprint must be bytes")
        if (graph_id is None) != (node_key is None):
            raise ValueError("terminal graph_id and node_key must be provided together")
        with self._lock:
            self._mark_terminal_locked(
                request,
                message_id=message_id,
                fingerprint=fingerprint,
                graph_id=graph_id,
                node_key=node_key,
                handler_result=handler_result,
                terminal_status=terminal_status,
            )

    def _classify_terminal_locked(
        self,
        request: RequestKey,
        *,
        is_system_finish: bool,
        message_id: str,
        fingerprint: bytes,
        graph_id: str | None,
        node_key: str | None,
    ) -> tuple[TerminalDisposition, object]:
        existing = self._terminal.get(request)
        if existing is not None:
            if not is_system_finish:
                return TerminalDisposition.BUSINESS_REJECTED, None
            if (
                existing.message_id == message_id
                and existing.fingerprint == fingerprint
                and (graph_id is None or existing.graph_id == graph_id)
                and (node_key is None or existing.node_key == node_key)
            ):
                return TerminalDisposition.EXACT, existing.handler_result
            return TerminalDisposition.CONFLICT, None
        return TerminalDisposition.NEW, None

    def is_terminal(self, request: RequestKey) -> bool:
        with self._lock:
            self._prune_terminal_locked(self._monotonic())
            return request in self._terminal

    async def dispatch(
        self,
        request: RequestKey,
        node_key: str,
        family: MessageFamily,
        message: ProtocolEvent,
        *,
        graph_id: str | None = None,
        origin: object | None = None,
        on_new: Callable[[], Callable[[], None] | None] | None = None,
        fingerprint: bytes | None = None,
    ) -> object:
        if not graph_id:
            with self._lock:
                self._prune_terminal_locked(self._monotonic())
                graph_id = self._graphs.get(request)
        if not graph_id:
            raise ValueError("graph_id is required for transport dispatch")

        if family is MessageFamily.DATA:
            with self._lock:
                self._prune_terminal_locked(self._monotonic())
                if self._cancelled_data_tail_locked(request, family):
                    # The request-level frozen cancellation is the idempotence
                    # record.  Do not allocate one replay entry per late DATA
                    # payload whose handler is deliberately never invoked.
                    return None

        system_finish = (
            message
            if isinstance(message, ResultEnvelope)
            and message.kind is ResultKind.SYSTEM_FINISH
            else None
        )
        is_system_finish = system_finish is not None
        is_control_replay = (
            isinstance(message, ResultEnvelope)
            and message.kind in {ResultKind.ERROR, ResultKind.SYSTEM_FINISH}
        )
        replay_budget = (
            _ReplayBudget.CONTROL
            if is_control_replay
            else _ReplayBudget.LEASE
            if family is MessageFamily.LEASE
            else _ReplayBudget.RESULT
            if family is MessageFamily.RESULT
            else _ReplayBudget.BUSINESS
        )
        if fingerprint is None:
            fingerprint = transport_message_fingerprint(message)
        elif not isinstance(fingerprint, bytes):
            raise TypeError("normalized transport fingerprint must be bytes")
        replay_key = (request, family, message.message_id)
        finish_conflict = False
        finish_pending = False
        closing_rejected = False
        closing_tail_ack = False
        cancelled_data_tail_ack = False
        run_on_new = False
        with self._lock:
            now = self._monotonic()
            self._prune_terminal_locked(now)
            self._prune_replay_locked(now)
            replay_state, exact_result, replay_flight = self._reserve_replay_locked(
                request,
                family,
                message.message_id,
                fingerprint,
                graph_id,
                node_key,
                replay_budget,
            )
            terminal_tombstone = self._terminal.get(request)
            cancelled_data_tail_ack = self._cancelled_data_tail_locked(
                request, family
            )
            closing_disposition = self._closing_disposition_locked(request)
            if (
                replay_state == "owner"
                and closing_disposition is not None
                and not is_control_replay
            ):
                if (
                    (
                        closing_disposition
                        and family in {
                            MessageFamily.SETTLEMENT, MessageFamily.LEASE,
                        }
                    )
                    or cancelled_data_tail_ack
                ):
                    closing_tail_ack = True
                else:
                    assert replay_flight is not None
                    self._replay_flights.pop(replay_key, None)
                    self._decrement_replay_flight_count_locked(request, replay_flight)
                    self._release_orphan_admission_locked(request)
                    closing_rejected = True
            terminal = terminal_tombstone is not None
            if replay_state == "owner" and is_system_finish and not terminal:
                reservation = self._finish_reservations.get(request)
                if reservation is None:
                    self._finish_reservations[request] = replay_key
                elif reservation != replay_key:
                    assert replay_flight is not None
                    self._replay_flights.pop(replay_key, None)
                    self._decrement_replay_flight_count_locked(request, replay_flight)
                    self._release_orphan_admission_locked(request)
                    finish_conflict = True
            elif (
                replay_state == "owner"
                and not is_system_finish
            ):
                finish_pending = request in self._finish_reservations
                if finish_pending:
                    assert replay_flight is not None
                    self._replay_flights.pop(replay_key, None)
                    self._decrement_replay_flight_count_locked(request, replay_flight)
                    self._release_orphan_admission_locked(request)
            if (
                replay_state == "owner"
                and terminal
                and not cancelled_data_tail_ack
            ):
                assert replay_flight is not None
                self._replay_flights.pop(replay_key, None)
                self._decrement_replay_flight_count_locked(request, replay_flight)
                self._release_orphan_admission_locked(request)
            run_on_new = (
                replay_state == "owner"
                and not terminal
                and not finish_conflict
                and not finish_pending
                and not closing_rejected
                and not closing_tail_ack
                and on_new is not None
            )
        if replay_state == "exact":
            return exact_result
        if replay_state == "inflight":
            assert replay_flight is not None
            return await asyncio.shield(asyncio.wrap_future(replay_flight.future))
        if replay_state == "conflict":
            raise ProtocolInvariantError(
                "message id conflicts with accepted transport replay"
            )
        assert replay_flight is not None
        if closing_tail_ack:
            # The owner has already fixed its outcome and is removing request
            # handlers. A remote cancel/failure settlement or DATA frame already
            # in flight after a confirmed cancellation can no longer affect
            # public semantics; ACK it so sender teardown completes.
            if cancelled_data_tail_ack:
                self._ack_replay_flight_without_retention(
                    replay_key, replay_flight
                )
            else:
                self._accept_replay_flight(
                    replay_key,
                    replay_flight,
                    handler_result=None,
                    is_system_finish=False,
                )
            return None
        if closing_rejected:
            raise LateBusinessMessage(
                f"business event {message.message_id} arrived while owner is closing"
            )
        if finish_conflict:
            raise ProtocolInvariantError(
                "conflicting SYSTEM_FINISH is already in flight"
            )
        if finish_pending:
            raise LateBusinessMessage(
                f"business event {message.message_id} arrived during terminal acceptance"
            )
        if terminal:
            if (
                family in {MessageFamily.SETTLEMENT, MessageFamily.LEASE}
                or cancelled_data_tail_ack
            ):
                # Cancellation/failure may cut the caller's synchronous data
                # await just before the remote handler emits its teardown
                # settlement. Cancellation can likewise leave a DATA frame
                # already in flight when its terminal result wins. The public
                # result is frozen, so these tails cannot change request
                # semantics; acknowledge them without invoking a handler so
                # remote teardown can complete.
                if cancelled_data_tail_ack:
                    self._ack_replay_flight_without_retention(
                        replay_key, replay_flight
                    )
                else:
                    self._accept_replay_flight(
                        replay_key,
                        replay_flight,
                        handler_result=None,
                        is_system_finish=False,
                    )
                return None
            if is_system_finish:
                raise ProtocolInvariantError(
                    "terminal message conflicts with accepted terminal"
                )
            raise LateBusinessMessage(
                f"business event {message.message_id} arrived after terminal state"
            )

        try:
            await self._ensure_handler(
                request, node_key, graph_id, origin
            )
        except BaseException as exc:
            cancelled_during_bootstrap = False
            if isinstance(exc, LateBusinessMessage) and family is MessageFamily.DATA:
                with self._lock:
                    self._prune_terminal_locked(self._monotonic())
                    cancelled_during_bootstrap = self._cancelled_data_tail_locked(
                        request, family
                    )
            if cancelled_during_bootstrap:
                self._ack_replay_flight_without_retention(
                    replay_key, replay_flight
                )
                return None
            self._fail_replay_flight(replay_key, replay_flight, exc)
            raise
        with self._lock:
            self._prune_terminal_locked(self._monotonic())
            terminal_tombstone = self._terminal.get(request)
            cancelled_after_bootstrap = self._cancelled_data_tail_locked(
                request, family
            )
            binding = self._handlers.get((request, node_key))
        if cancelled_after_bootstrap:
            self._ack_replay_flight_without_retention(
                replay_key, replay_flight
            )
            return None
        if terminal_tombstone is not None:
            if (
                terminal_tombstone.terminal_status is TerminalStatus.CANCELLED
                and family is MessageFamily.DATA
            ):
                self._ack_replay_flight_without_retention(
                    replay_key, replay_flight
                )
                return None
            exc = LateBusinessMessage(
                f"business event {message.message_id} arrived after terminal state"
            )
            self._fail_replay_flight(replay_key, replay_flight, exc)
            raise exc
        if binding is None:
            exc = HandlerNotFound(f"no handler for {request!r}/{node_key}")
            self._fail_replay_flight(replay_key, replay_flight, exc)
            raise exc
        owner_loop, handlers = binding
        handler = {
            MessageFamily.DATA: handlers.on_data,
            MessageFamily.SETTLEMENT: handlers.on_settlement,
            MessageFamily.LEASE: handlers.on_lease,
            MessageFamily.RESULT: handlers.on_result,
        }[family]
        if handler is None:
            exc = HandlerNotFound(
                f"no {family.value} handler for {request!r}/{node_key}"
            )
            self._fail_replay_flight(replay_key, replay_flight, exc)
            raise exc

        on_new_rollback: Callable[[], None] | None = None
        if run_on_new:
            try:
                assert on_new is not None
                on_new_rollback = on_new()
            except BaseException as exc:
                self._fail_replay_flight(replay_key, replay_flight, exc)
                raise

        async def invoke() -> object:
            token = None
            delivery_started = False
            if isinstance(
                message,
                (
                    DataEvent,
                    DeliverySettlement,
                    ActivationTerminalSettlement,
                    ActivationSettlement,
                    LeaseSeal,
                    LeaseSealBatch,
                    ResultEnvelope,
                ),
            ):
                token = _PROTOCOL_FINGERPRINT_CONTEXT.set((message, fingerprint))
            try:
                if handlers.on_delivery_begin is not None:
                    started = handlers.on_delivery_begin()
                    if inspect.isawaitable(started):
                        await started
                    delivery_started = True
                result = handler(message)  # type: ignore[arg-type]
                if inspect.isawaitable(result):
                    result = await result
                return result
            finally:
                try:
                    if delivery_started and handlers.on_delivery_end is not None:
                        ended = handlers.on_delivery_end()
                        if inspect.isawaitable(ended):
                            await ended
                finally:
                    if token is not None:
                        _PROTOCOL_FINGERPRINT_CONTEXT.reset(token)

        try:
            current = asyncio.get_running_loop()
            if current is owner_loop:
                result = await invoke()
            else:
                if not owner_loop.is_running():
                    raise RuntimeError("handler owner loop is not running")
                concurrent_result: concurrent.futures.Future[object] = (
                    concurrent.futures.Future()
                )

                def schedule() -> None:
                    task = owner_loop.create_task(invoke())

                    def complete(done: asyncio.Task) -> None:
                        if done.cancelled():
                            concurrent_result.cancel()
                        elif done.exception() is not None:
                            concurrent_result.set_exception(done.exception())
                        else:
                            concurrent_result.set_result(done.result())

                    task.add_done_callback(complete)

                owner_loop.call_soon_threadsafe(schedule)
                result = await asyncio.wrap_future(concurrent_result)
        except BaseException as exc:
            if on_new_rollback is not None:
                on_new_rollback()
            self._fail_replay_flight(replay_key, replay_flight, exc)
            raise
        try:
            self._accept_replay_flight(
                replay_key,
                replay_flight,
                handler_result=result,
                is_system_finish=is_system_finish,
                terminal_status=(
                    system_finish.terminal_status
                    if system_finish is not None else None
                ),
            )
        except BaseException as exc:
            if on_new_rollback is not None:
                on_new_rollback()
            self._fail_replay_flight(replay_key, replay_flight, exc)
            raise
        return result

    async def _ensure_handler(
        self,
        request: RequestKey,
        node_key: str,
        graph_id: str,
        origin: object | None,
    ) -> None:
        key = (request, node_key)
        owner = False
        with self._lock:
            self._prune_terminal_locked(self._monotonic())
            if request in self._terminal:
                raise LateBusinessMessage(
                    f"request {request!r} is terminal; bootstrap is forbidden"
                )
            current_graph = self._graphs.get(request)
            if current_graph is not None and current_graph != graph_id:
                raise ValueError(
                    f"request graph_id changed from {current_graph!r} to {graph_id!r}"
                )
            if key in self._handlers:
                self._graphs.setdefault(request, graph_id)
                return
            callback = self._bootstrap
            if callback is None:
                return
            generation = self._generation_locked(request)
            if self._bootstrapped.get(request) == generation:
                raise HandlerNotFound(f"no handler for {request!r}/{node_key}")
            pending = self._bootstraps.get(request)
            if pending is None:
                pending = _BootstrapFlight(
                    generation,
                    graph_id,
                    concurrent.futures.Future(),
                    registered_keys=set(),
                )
                self._bootstraps[request] = pending
                owner = True
            elif pending.graph_id != graph_id:
                raise ValueError(
                    f"request bootstrap graph_id changed from "
                    f"{pending.graph_id!r} to {graph_id!r}"
                )
        if not owner:
            await asyncio.shield(asyncio.wrap_future(pending.future))
            self._validate_bootstrap_handler(
                request, node_key, graph_id, pending.generation
            )
            return
        token = _BOOTSTRAP_CONTEXT.set(
            (id(self), request, pending.generation)
        )
        try:
            async def run_callback() -> None:
                result = callback(request, node_key, graph_id, origin)
                if inspect.isawaitable(result):
                    await result

            callback_task = asyncio.create_task(
                run_callback(),
                name=f"token-path-bootstrap:{request.session_id}:{request.gc_id}",
            )
            with self._lock:
                if self._bootstraps.get(request) is pending:
                    pending.owner_task = callback_task
                else:
                    self._cancel_task(callback_task)
            await asyncio.wait_for(callback_task, self._bootstrap_timeout_s)
            with self._lock:
                self._prune_terminal_locked(self._monotonic())
                if (
                    request in self._terminal
                    or self._generations.get(request) != pending.generation
                ):
                    raise LateBusinessMessage(
                        f"request {request!r} became terminal during bootstrap"
                    )
                if key not in self._handlers:
                    raise HandlerNotFound(
                        f"bootstrap did not register {request!r}/{node_key}"
                    )
                self._graphs.setdefault(request, graph_id)
                self._bootstrapped[request] = pending.generation
                if self._bootstraps.get(request) is pending:
                    self._bootstraps.pop(request, None)
            if not pending.future.done():
                pending.future.set_result(None)
        except BaseException as exc:
            with self._lock:
                if self._bootstraps.get(request) is pending:
                    self._abort_bootstrap_locked(
                        request,
                        pending,
                        exc,
                        discard_generation=request not in self._terminal,
                    )
            if pending.future.done():
                stored = pending.future.exception()
                if stored is not None:
                    raise stored
            else:
                pending.future.set_exception(exc)
                try:
                    pending.future.exception()
                except BaseException:
                    pass
            raise
        finally:
            _BOOTSTRAP_CONTEXT.reset(token)

    def _validate_bootstrap_handler(
        self,
        request: RequestKey,
        node_key: str,
        graph_id: str,
        generation: int,
    ) -> None:
        with self._lock:
            self._prune_terminal_locked(self._monotonic())
            if (
                request in self._terminal
                or self._generations.get(request) != generation
            ):
                raise LateBusinessMessage(
                    f"request {request!r} became terminal during bootstrap"
                )
            current_graph = self._graphs.get(request)
            if current_graph is not None and current_graph != graph_id:
                raise ValueError(
                    f"request graph_id changed from {current_graph!r} to {graph_id!r}"
                )
            if (request, node_key) not in self._handlers:
                raise HandlerNotFound(f"no handler for {request!r}/{node_key}")

    def cleanup_request(self, request: RequestKey) -> int:
        with self._lock:
            self._mark_terminal_locked(
                request, message_id=None, fingerprint=None
            )
            keys = tuple(self._handler_keys.get(request, ()))
            for key in keys:
                self._remove_handler_locked(key)
            self._graphs.pop(request, None)
            self._terminal_closing.discard(request)
            self._retirement_leases.pop(request, None)
            self._bootstrapped.pop(request, None)
            pending = self._bootstraps.get(request)
            if pending is not None and not pending.future.done():
                pending.future.set_exception(
                    LateBusinessMessage(
                        f"request {request!r} became terminal during bootstrap"
                    )
                )
            return len(keys)

    def retire_request(self, request: RequestKey) -> int:
        """Compatibility API returning the number of removed handlers."""

        return self.retire_request_cas(request).handlers_removed

    def retire_request_cas(
        self,
        request: RequestKey,
        retirement_lease: RetirementLease | None = None,
    ) -> RetirementResult:
        """Release one idle remote participant without terminating the GC.

        Exact delayed duplicates continue to use retained replay. A genuinely
        new business message can lazy-bootstrap a fresh local context while a
        different process is still working on the same RequestKey.
        """

        with self._lock:
            now = self._monotonic()
            self._prune_terminal_locked(now)
            self._prune_replay_locked(now)
            generation = self._generations.get(request)
            if request in self._terminal:
                # Never weaken an already committed terminal fence if an idle
                # timer races with terminal cleanup.
                return RetirementResult(True, generation)
            if retirement_lease is not None:
                if not self._owns_retirement_lease_locked(
                    request, retirement_lease
                ):
                    return RetirementResult(False, generation)
            elif self._retirement_leases.get(request):
                return RetirementResult(False, generation)
            terminalized = request in self._terminal_status_hints
            if terminalized:
                # Remote idle cleanup is normally reversible because another
                # process can still extend this GC.  Once this participant has
                # fixed an outcome, however, re-bootstrap would resurrect a
                # request which its local cancellation/failure fence already
                # killed.  Promote the hint to the same bounded tombstone used
                # by ordinary terminal cleanup before dropping live maps.
                self._mark_terminal_locked(
                    request, message_id=None, fingerprint=None
                )
            keys = tuple(self._handler_keys.get(request, ()))
            for key in keys:
                self._remove_handler_locked(key)
            self._graphs.pop(request, None)
            self._terminal_closing.discard(request)
            self._retirement_leases.pop(request, None)
            self._bootstrapped.pop(request, None)
            if terminalized:
                return RetirementResult(True, generation, len(keys))
            pending = self._bootstraps.get(request)
            if pending is not None:
                self._abort_bootstrap_locked(
                    request,
                    pending,
                    LateBusinessMessage(
                        f"request {request!r} was retired during bootstrap"
                    ),
                    discard_generation=False,
                )
            # Fence registration tokens belonging to the retired context. The
            # next packet bootstraps against this fresh generation.
            self._new_generation_locked(request)
            self._retired[request] = now
            self._retired.move_to_end(request)
            return RetirementResult(True, generation, len(keys))

    def complete_shared_participant_retirement(
        self,
        request: RequestKey,
        retirement_lease: RetirementLease,
    ) -> None:
        """Reopen one retired participant in a shared in-process registry.

        A production transport owns one HandlerRegistry per process, so
        ``retire_request`` may remove every request handler and graph binding
        in that registry.  InMemoryTransport intentionally shares one registry
        across the owner and all simulated remote engines.  Applying the full
        process cleanup there would also delete still-live owner/sibling
        handlers.  Instead, GraphCallContext has already unregistered only the
        retiring context's nodes; this method releases only that context's
        retirement lease. Registration advances only after the final lease is
        gone and no owner terminal-close fence remains, while shared handlers
        and graph identity stay intact.

        A fixed FAILED/CANCELLED/SUCCEEDED hint is different: it represents a
        graph-wide terminal fence in this shared simulation.  Keep that fence
        and its closing disposition until owner terminal cleanup folds it into
        the bounded tombstone; reopening admission would resurrect killed work.
        """

        with self._lock:
            now = self._monotonic()
            self._prune_terminal_locked(now)
            self._prune_replay_locked(now)
            if (
                request in self._terminal
                or request in self._terminal_status_hints
            ):
                return
            if request not in self._graphs:
                # Registration failed before graph binding, or another cleanup
                # already completed this transition.  There is no shared live
                # identity to reopen and no state mutation is required.
                return
            if not self._release_retirement_lease_locked(
                request, retirement_lease
            ):
                return
            if (
                request in self._terminal_closing
                or self._retirement_leases.get(request)
            ):
                return
            self._bootstrapped.pop(request, None)
            self._new_generation_locked(request)


class Transport(abc.ABC):
    """Explicit token-path transport contract."""

    @abc.abstractmethod
    async def send_data(self, event: DataEvent, **kwargs: object) -> DeliveryAck: ...

    @abc.abstractmethod
    async def send_settlement(
        self, event: SettlementEvent, **kwargs: object
    ) -> DeliveryAck: ...

    @abc.abstractmethod
    async def send_lease(self, event: LeaseEvent, **kwargs: object) -> DeliveryAck: ...

    @abc.abstractmethod
    async def send_result(
        self, event: ResultEnvelope, **kwargs: object
    ) -> DeliveryAck: ...

    @abc.abstractmethod
    async def flush(self, request: RequestKey | None = None) -> None: ...

    @abc.abstractmethod
    async def cleanup_request(self, request: RequestKey) -> None: ...

    # Remote contexts have a reversible, generation-scoped lifetime distinct
    # from graph-wide terminal cleanup. Implementations supporting remote
    # execution must implement this lease protocol as one unit.
    def begin_retiring(self, request: RequestKey) -> RetirementLease:
        raise RuntimeError("transport does not support remote retirement")

    def cancel_retiring(
        self,
        request: RequestKey,
        retirement_lease: RetirementLease,
    ) -> None:
        raise RuntimeError("transport does not support remote retirement")

    def rollback_request_registration(
        self,
        request: RequestKey,
        graph_id: str,
        generation: int,
        retirement_lease: RetirementLease,
    ) -> bool:
        raise RuntimeError("transport does not support remote retirement")

    async def cleanup_remote_request(
        self,
        request: RequestKey,
        retirement_lease: RetirementLease,
    ) -> None:
        raise RuntimeError("transport does not support remote retirement")


__all__ = [
    "HandlerRegistry",
    "HandlerSet",
    "LeaseEvent",
    "SettlementEvent",
    "ReplayCapacityExceeded",
    "RetirementLease",
    "RetirementResult",
    "TerminalDisposition",
    "TerminalTombstone",
    "Transport",
    "_InflightLedger",
    "family_for_event",
    "protocol_message_fingerprint",
    "transport_message_fingerprint",
]
