"""Unified scheduling primitives for global-parameter data movement.

The global-parameter cache has three logically different operations:

* :class:`TransferKind.OFFLOAD` demotes a page (L1 -> L2 -> L3);
* :class:`TransferKind.UPLOAD` promotes a page (L3/L2 -> L1);
* :class:`TransferKind.REMOTE_COPY_TO` moves a complete page between hosts.

They share admission, deadlines, dependency tracking and page-flight
deduplication, but they deliberately do *not* share one FIFO or one CUDA
stream.  ``resource_lane`` identifies the physical resource which serializes a
job (for example ``gpu0:offload`` or ``nic0:remote-copy``).  Different lanes
can make progress independently, which is required for a cascade such as
L2 -> L3 followed by L1 -> L2.

The scheduler owns only orchestration.  Slot reservation, tensor copies,
fences and metadata publication stay in ``SlotsManager``/``LevelStorage`` and
retain their reserve -> copy -> fence -> validate -> commit transaction.

Cancellation semantics are intentionally conservative.  A queued task can be
cancelled without side effects.  Once a task starts, cancellation becomes a
request observed through :class:`TransferContext`; it never interrupts CUDA or
RDMA.  The executor must fence the I/O and validate its slot/page generation
before it releases any lease.  This mirrors the presence/event boundary used
by KVBM while keeping Python callers synchronous during the migration.
"""

from __future__ import annotations

import concurrent.futures
import heapq
import inspect
import itertools
import json
import math
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, Hashable, Iterable, Mapping, Optional, Sequence, Tuple


TRANSFER_DIAGNOSTICS_ENV = "OMNI_FLOW_TRANSFER_DIAGNOSTICS"
TRANSFER_DIAGNOSTICS_TASK_KEY = "_omni_flow_transfer_diagnostics"
_TRANSFER_DIAGNOSTIC_EVENT = "omni_flow.transfer_batch"
_TRANSFER_DIAGNOSTIC_PREFIX = "[TRANSFER-DIAG]"
_TRANSFER_DIAGNOSTIC_STAGES = (
    "planner",
    "planning",
    "admission_queue",
    "prepare",
    "admission_rpc",
    "descriptor_wait",
    "rdma",
    "remote_rpc",
    "sender_permute",
    "receiver_permute",
    "copy",
    "fence",
    "strict_ack",
    "topology_commit",
    "commit",
    "total",
)
_TRUE_ENV_VALUES = frozenset({"1", "true", "yes", "on"})


def transfer_diagnostics_enabled() -> bool:
    """Return whether low-volume transfer-batch diagnostics are enabled.

    The environment is intentionally consulted only when a transfer operation is
    being planned.  Normal scheduler tasks neither allocate a diagnostic object
    nor call a clock/logger when the switch is disabled.
    """

    return os.environ.get(TRANSFER_DIAGNOSTICS_ENV, "").strip().lower() in (
        _TRUE_ENV_VALUES
    )


@dataclass
class TransferBatchDiagnostics:
    """One bounded, structured timing record for a physical transfer batch.

    A requester and provider may each emit one record with the same
    ``batch_id``.  This is deliberate: monotonic clocks are not comparable
    across hosts.  The provider owns queue/prepare/RDMA/sender-permute timing;
    the requester owns planner/RPC/receiver-permute timing.  Offline analysis
    joins the two records by ``batch_id`` without guessing clock offsets.

    Instances are created only when :data:`TRANSFER_DIAGNOSTICS_ENV` is true.
    Stage methods never log; :meth:`emit_once` produces the sole JSON log line.
    """

    side: str
    param_name: str
    peer: str
    pages: int
    nbytes: int
    components: int
    placement: str
    operation: str = "remote_copy_to"
    batch_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    started_ns: int = field(default_factory=time.perf_counter_ns)
    _durations_ns: Dict[str, int] = field(default_factory=dict, repr=False)
    _stage_started_ns: Dict[str, int] = field(default_factory=dict, repr=False)
    _status: str = field(default="pending", repr=False)
    _active_transfer_stage: Optional[str] = field(default=None, repr=False)
    _emitted: bool = field(default=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @classmethod
    def maybe_create(cls, **kwargs: Any) -> Optional["TransferBatchDiagnostics"]:
        if not transfer_diagnostics_enabled():
            return None
        return cls(**kwargs)

    @staticmethod
    def _now_ns() -> int:
        return time.perf_counter_ns()

    @staticmethod
    def _safe_nonnegative_int(value: Any, default: int = 0) -> int:
        try:
            return max(0, int(value))
        except (TypeError, ValueError, OverflowError):
            return max(0, int(default))

    @staticmethod
    def _safe_duration_ns_from_ms(value: Any) -> int:
        try:
            duration_ms = float(value)
        except (TypeError, ValueError, OverflowError):
            return 0
        if not math.isfinite(duration_ms) or duration_ms < 0:
            return 0
        # A corrupt peer must not manufacture an unbounded Python integer/log.
        return int(min(duration_ms, 86_400_000.0) * 1_000_000.0)

    @classmethod
    def from_wire(
        cls,
        payload: Any,
        *,
        side: str,
        param_name: str,
        peer: str,
        pages: int,
    ) -> Optional["TransferBatchDiagnostics"]:
        """Create a local record from bounded requester-supplied metadata."""

        if not transfer_diagnostics_enabled() or not isinstance(payload, dict):
            return None
        raw_batch_id = payload.get("batch_id", "")
        batch_id = str(raw_batch_id)[:128]
        if not batch_id or any(
                character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
                for character in batch_id):
            batch_id = uuid.uuid4().hex
        diagnostic = cls(
            side=side,
            param_name=str(param_name),
            peer=str(peer),
            pages=max(0, int(pages)),
            nbytes=cls._safe_nonnegative_int(payload.get("bytes")),
            components=cls._safe_nonnegative_int(payload.get("components")),
            placement=str(payload.get("placement", "unknown"))[:64],
            batch_id=batch_id,
        )
        diagnostic._durations_ns["planner"] = (
            cls._safe_duration_ns_from_ms(payload.get("planner_ms"))
        )
        return diagnostic

    def to_wire(self) -> Dict[str, Any]:
        """Return the small, pointer-free phase-one correlation payload."""

        return {
            "version": 1,
            "batch_id": self.batch_id,
            "planner_ms": self.duration_ms("planner"),
            "pages": self.pages,
            "bytes": self.nbytes,
            "components": self.components,
            "placement": self.placement,
        }

    def scheduler_event(self, event: str) -> None:
        """Consume scheduler admission events without logging under its lock."""

        now_ns = self._now_ns()
        if event == "submitted":
            self._stage_started_ns.setdefault("admission_queue", now_ns)
        elif event == "admitted":
            self.finish_stage("admission_queue", now_ns=now_ns)

    def transfer_state(self, state: Any) -> None:
        """Measure scheduler state residence for local offload batches.

        Remote copy has finer explicit boundaries in ``memory_pool.py`` and
        therefore does not use this coarse state mapping.
        """

        if self.operation != TransferKind.OFFLOAD.value:
            return
        stage_by_state = {
            TransferState.PLANNING: "planning",
            TransferState.COPYING: "copy",
            TransferState.FENCING: "fence",
            TransferState.COMMITTING: "commit",
        }
        next_stage = stage_by_state.get(state)
        if self._active_transfer_stage is not None:
            self.finish_stage(self._active_transfer_stage)
        self._active_transfer_stage = next_stage
        if next_stage is not None:
            self.begin_stage(next_stage)

    def begin_stage(self, stage: str, *, now_ns: Optional[int] = None) -> None:
        if stage not in _TRANSFER_DIAGNOSTIC_STAGES:
            raise ValueError(f"unknown transfer diagnostic stage: {stage}")
        self._stage_started_ns[stage] = (
            self._now_ns() if now_ns is None else int(now_ns)
        )

    def finish_stage(self, stage: str, *, now_ns: Optional[int] = None) -> None:
        started_ns = self._stage_started_ns.pop(stage, None)
        if started_ns is None:
            return
        finished_ns = self._now_ns() if now_ns is None else int(now_ns)
        self.add_duration_ns(stage, max(0, finished_ns - started_ns))

    def add_duration_ns(self, stage: str, duration_ns: int) -> None:
        if stage not in _TRANSFER_DIAGNOSTIC_STAGES:
            raise ValueError(f"unknown transfer diagnostic stage: {stage}")
        self._durations_ns[stage] = (
            self._durations_ns.get(stage, 0) + max(0, int(duration_ns))
        )

    def set_duration_ms(self, stage: str, duration_ms: Any) -> None:
        if stage not in _TRANSFER_DIAGNOSTIC_STAGES:
            raise ValueError(f"unknown transfer diagnostic stage: {stage}")
        self._durations_ns[stage] = self._safe_duration_ns_from_ms(duration_ms)

    def duration_ms(self, stage: str) -> float:
        return round(self._durations_ns.get(stage, 0) / 1_000_000.0, 3)

    def update_batch(
        self,
        *,
        pages: Optional[int] = None,
        nbytes: Optional[int] = None,
        components: Optional[int] = None,
        placement: Optional[str] = None,
    ) -> None:
        if pages is not None:
            self.pages = self._safe_nonnegative_int(pages, self.pages)
        if nbytes is not None:
            self.nbytes = self._safe_nonnegative_int(nbytes, self.nbytes)
        if components is not None:
            self.components = self._safe_nonnegative_int(
                components, self.components)
        if placement is not None:
            self.placement = str(placement)[:64]

    def set_status(self, status: str) -> None:
        self._status = str(status)[:64]

    def snapshot(
        self,
        *,
        status: Optional[str] = None,
        now_ns: Optional[int] = None,
    ) -> Dict[str, Any]:
        finished_ns = self._now_ns() if now_ns is None else int(now_ns)
        if "total" not in self._durations_ns:
            self._durations_ns["total"] = max(
                0, finished_ns - int(self.started_ns))
        record: Dict[str, Any] = {
            "event": _TRANSFER_DIAGNOSTIC_EVENT,
            "version": 1,
            "operation": self.operation,
            "batch_id": self.batch_id,
            "side": self.side,
            "status": str(status or self._status),
            "param": self.param_name,
            "peer": self.peer,
            "pages": self.pages,
            "bytes": self.nbytes,
            "components": self.components,
            "placement": self.placement,
        }
        record.update({
            f"{stage}_ms": self.duration_ms(stage)
            for stage in _TRANSFER_DIAGNOSTIC_STAGES
        })
        # Mooncake's batch API is synchronous: ``rdma_ms`` includes its native
        # completion fence; ``fence_ms`` is post-return validation/lease release.
        record["rdma_scope"] = (
            "not_applicable"
            if self.operation == TransferKind.OFFLOAD.value
            else "sync_backend"
            if self.side == "provider"
            else "provider_record"
        )
        return record

    def emit_once(
        self,
        log,
        *,
        status: Optional[str] = None,
        now_ns: Optional[int] = None,
    ) -> bool:
        """Emit exactly one compact JSON line; return whether it was emitted."""

        with self._lock:
            if self._emitted:
                return False
            self._emitted = True
            emitted_ns = self._now_ns() if now_ns is None else int(now_ns)
            # Admission failures and exceptions may leave the current stage
            # open. Close it at the one terminal log boundary so failed work is
            # just as useful in bottleneck analysis as successful work.
            for stage in tuple(self._stage_started_ns):
                self.finish_stage(stage, now_ns=emitted_ns)
            record = self.snapshot(status=status, now_ns=emitted_ns)
        log.info(
            "%s %s",
            _TRANSFER_DIAGNOSTIC_PREFIX,
            json.dumps(record, sort_keys=True, separators=(",", ":")),
        )
        return True


class TransferKind(str, Enum):
    OFFLOAD = "offload"
    UPLOAD = "upload"
    REMOTE_COPY_TO = "remote_copy_to"


class TransferReason(str, Enum):
    # Request-critical reasons.
    REQUEST = "request"
    DEMAND = "demand"
    # Opportunistic reasons.
    PRELOAD = "preload"
    WATERMARK = "watermark"


class TransferState(str, Enum):
    NEW = "new"
    WAITING_DEPENDENCIES = "waiting_dependencies"
    QUEUED = "queued"
    ADMITTED = "admitted"
    RUNNING = "running"
    PLANNING = "planning"
    RESERVED = "reserved"
    COPYING = "copying"
    FENCING = "fencing"
    VALIDATING = "validating"
    COMMITTING = "committing"
    COMMITTED = "committed"
    COMPLETED = "completed"
    EXPIRED = "expired"
    CANCELLED = "cancelled"
    FAILED = "failed"
    QUARANTINED = "quarantined"


_TERMINAL_STATES = {
    TransferState.COMPLETED,
    TransferState.EXPIRED,
    TransferState.CANCELLED,
    TransferState.FAILED,
    TransferState.QUARANTINED,
}


class TransferDeadlineExceeded(TimeoutError):
    """The task expired before it was admitted to a resource lane."""


class TransferCancelled(concurrent.futures.CancelledError):
    """A waiter or a not-yet-running transfer was cancelled."""


class TransferAdmissionBusy(RuntimeError):
    """A try-once task could not enter its physical resource lane."""


@dataclass(frozen=True)
class TransferKey:
    """Logical identity used for page-flight deduplication.

    ``page_id`` may be a page integer or a caller-generated immutable batch/job
    identity.  Page uploads should use the integer page id and include the
    schema epoch; capacity offloads should normally set ``deduplicate=False``
    or provide a coalescing key for a watermark tier.
    """

    page_id: Hashable
    src_tier: str
    dst_tier: str
    resource_lane: str = "local"
    namespace: str = ""
    name: str = ""
    schema_epoch: int = 0


ExecuteFn = Callable[..., Any]
ValidateFn = Callable[..., Any]


@dataclass
class TransferTask:
    key: TransferKey
    kind: TransferKind
    reason: TransferReason
    execute: ExecuteFn
    # Absolute ``time.monotonic()`` deadline.  It gates admission only.  An
    # already running operation is fenced and completed even when it becomes
    # late; see ``TransferFuture.completed_after_deadline``.
    deadline: Optional[float] = None
    dependencies: Tuple[Any, ...] = ()
    validate: Optional[ValidateFn] = None
    priority: Optional[int] = None
    deduplicate: bool = True
    coalesce_key: Optional[Hashable] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    # ``False`` implements blocking=False/timeout=0: enter only if a worker is
    # available immediately; never leave a mutation-capable task queued.
    queue_if_busy: bool = True
    # Optional per-task override.  Otherwise the scheduler aligns admission to
    # the configured lane/kind batch window.
    batch_window_s: Optional[float] = None

    @classmethod
    def with_timeout(
        cls,
        *,
        timeout: Optional[float],
        **kwargs: Any,
    ) -> "TransferTask":
        deadline = (
            time.monotonic() + max(0.0, float(timeout))
            if timeout is not None else None
        )
        return cls(deadline=deadline, **kwargs)


@dataclass(frozen=True)
class WatermarkSnapshot:
    total_slots: int
    free_slots: int
    evictable_slots: int
    pending_free_slots: int = 0

    @property
    def effective_free_slots(self) -> int:
        return max(0, self.free_slots + self.pending_free_slots)


@dataclass(frozen=True)
class WatermarkPolicy:
    """Hysteretic free-capacity policy for a source tier."""

    trigger_free_ratio: float = 0.10
    target_free_ratio: float = 0.20
    interval_s: float = 0.10
    max_slots_per_task: int = 32

    def __post_init__(self) -> None:
        if not 0.0 <= self.trigger_free_ratio <= 1.0:
            raise ValueError("trigger_free_ratio must be in [0, 1]")
        if not 0.0 <= self.target_free_ratio <= 1.0:
            raise ValueError("target_free_ratio must be in [0, 1]")
        if self.target_free_ratio < self.trigger_free_ratio:
            raise ValueError("target_free_ratio must be >= trigger_free_ratio")
        if self.interval_s <= 0:
            raise ValueError("interval_s must be positive")
        if self.max_slots_per_task <= 0:
            raise ValueError("max_slots_per_task must be positive")


def _reason_priority(reason: TransferReason) -> int:
    # Lower values are dequeued first.  REQUEST and DEMAND share the critical
    # class; sequence order preserves FIFO within that class.
    return {
        TransferReason.REQUEST: 0,
        TransferReason.DEMAND: 0,
        TransferReason.PRELOAD: 20,
        TransferReason.WATERMARK: 30,
    }[reason]


def _is_terminal(state: TransferState) -> bool:
    return state in _TERMINAL_STATES


@dataclass
class _Flight:
    flight_id: int
    task: TransferTask
    dedup_key: Hashable
    state: TransferState = TransferState.NEW
    result: Any = None
    exception: Optional[BaseException] = None
    queue_version: int = 0
    sequence: int = 0
    waiter_ids: set[int] = field(default_factory=set)
    waiter_deadlines: Dict[int, Optional[float]] = field(default_factory=dict)
    waiter_reasons: Dict[int, TransferReason] = field(default_factory=dict)
    waiter_priorities: Dict[int, int] = field(default_factory=dict)
    expired_waiter_ids: set[int] = field(default_factory=set)
    cancel_requested: bool = False
    completed_after_deadline: bool = False
    dependency_error: Optional[BaseException] = None
    completion_time: Optional[float] = None
    ready_at: float = 0.0


class TransferContext:
    """Execution-time view of a transfer flight.

    Executors can publish detailed state transitions and check cancellation at
    safe boundaries.  They must not treat cancellation as permission to reuse
    an in-flight source/destination buffer.
    """

    def __init__(self, scheduler: "TransferScheduler", flight: _Flight):
        self._scheduler = scheduler
        self._flight = flight

    @property
    def task(self) -> TransferTask:
        return self._flight.task

    @property
    def cancel_requested(self) -> bool:
        with self._scheduler._condition:
            return self._flight.cancel_requested

    @property
    def deadline_expired(self) -> bool:
        with self._scheduler._condition:
            self._scheduler._prune_expired_waiters_locked(self._flight)
            return not self._flight.waiter_ids

    @property
    def state(self) -> TransferState:
        with self._scheduler._condition:
            return self._flight.state

    def transition(self, state: TransferState) -> None:
        if state in (TransferState.NEW, TransferState.WAITING_DEPENDENCIES,
                     TransferState.QUEUED, TransferState.ADMITTED):
            raise ValueError(f"executor cannot transition back to {state.value}")
        self._scheduler._transition_running(self._flight, state)
        diagnostic = self._flight.task.metadata.get(
            TRANSFER_DIAGNOSTICS_TASK_KEY)
        if diagnostic is not None:
            try:
                diagnostic.transfer_state(state)
            except BaseException:
                # Physical state already changed; observability cannot undo it.
                pass

    def stop_before_copy_requested(self) -> bool:
        """Return True only while an executor can still roll back normally."""

        with self._scheduler._condition:
            return (
                (self._flight.cancel_requested or self.deadline_expired)
                and self._flight.state in {
                    TransferState.ADMITTED,
                    TransferState.PLANNING,
                    TransferState.RESERVED,
                }
            )


class TransferFuture:
    """A waiter handle attached to a possibly shared page flight."""

    def __init__(
        self,
        scheduler: "TransferScheduler",
        flight: _Flight,
        waiter_id: int,
        deadline: Optional[float],
    ) -> None:
        self._scheduler = scheduler
        self._flight = flight
        self._waiter_id = waiter_id
        self._deadline = deadline
        self._cancelled = False
        self._expired = False

    @property
    def flight_id(self) -> int:
        return self._flight.flight_id

    @property
    def state(self) -> TransferState:
        with self._scheduler._condition:
            return self._flight.state

    @property
    def completed_after_deadline(self) -> bool:
        with self._scheduler._condition:
            return self._flight.completed_after_deadline

    @property
    def shared_waiter_count(self) -> int:
        with self._scheduler._condition:
            return len(self._flight.waiter_ids)

    def done(self) -> bool:
        with self._scheduler._condition:
            return _is_terminal(self._flight.state)

    def running(self) -> bool:
        with self._scheduler._condition:
            return self._flight.state in {
                TransferState.ADMITTED,
                TransferState.RUNNING,
                TransferState.PLANNING,
                TransferState.RESERVED,
                TransferState.COPYING,
                TransferState.FENCING,
                TransferState.VALIDATING,
                TransferState.COMMITTING,
                TransferState.COMMITTED,
            }

    def cancel(self) -> bool:
        if self._cancelled:
            return True
        cancelled = self._scheduler._detach_waiter(
            self._flight, self._waiter_id)
        # ``False`` follows concurrent.futures semantics: the operation was
        # already running and therefore cannot be cancelled.  Keep this waiter
        # attached so it can still observe the fenced result.
        self._cancelled = cancelled
        return cancelled

    def detach(self) -> bool:
        """Drop only this waiter's interest; never interrupt physical I/O."""

        detached_before_run = self._scheduler._detach_waiter(
            self._flight, self._waiter_id, request_cancel=False)
        return detached_before_run

    def promote(self, reason: TransferReason) -> bool:
        """Raise this waiter's priority without creating another transfer."""

        if not isinstance(reason, TransferReason):
            reason = TransferReason(reason)
        return self._scheduler._promote_waiter(
            self._flight, self._waiter_id, reason)

    def join(
        self,
        *,
        reason: TransferReason,
        deadline: Optional[float] = None,
    ) -> "TransferFuture":
        """Attach an independent waiter to this physical flight.

        Logical page-presence waiters use this instead of merely promoting the
        owner's handle.  Each caller then owns its own deadline/cancellation;
        an expiring demand waiter cannot cancel an unbounded preload which has
        joined the same DMA.
        """

        return self._scheduler.join(
            self, reason=reason, deadline=deadline)

    def cancelled(self) -> bool:
        return self._cancelled

    def result(self, timeout: Optional[float] = None) -> Any:
        deadline = (
            time.monotonic() + max(0.0, timeout)
            if timeout is not None else None
        )
        with self._scheduler._condition:
            while not _is_terminal(self._flight.state):
                if self._cancelled:
                    raise TransferCancelled()
                if (self._deadline is not None
                        and time.monotonic() >= self._deadline):
                    self._scheduler._expire_waiter_locked(
                        self._flight, self._waiter_id)
                    self._expired = True
                    raise TransferDeadlineExceeded(
                        f"transfer waiter expired: {self._flight.task.key}"
                    )
                now = time.monotonic()
                result_remaining = (
                    None if deadline is None else deadline - now
                )
                if result_remaining is not None and result_remaining <= 0:
                    # A result timeout is a waiter timeout, not an I/O cancel.
                    raise TimeoutError("transfer result timed out")
                waiter_remaining = (
                    None if self._deadline is None else self._deadline - now
                )
                wait_timeout = min(
                    remaining
                    for remaining in (result_remaining, waiter_remaining)
                    if remaining is not None
                ) if (
                    result_remaining is not None or waiter_remaining is not None
                ) else None
                self._scheduler._condition.wait(timeout=wait_timeout)
            if self._cancelled:
                raise TransferCancelled()
            if (self._expired
                    or self._waiter_id in self._flight.expired_waiter_ids):
                raise TransferDeadlineExceeded(
                    f"transfer waiter expired: {self._flight.task.key}"
                )
            if self._flight.state is TransferState.EXPIRED:
                raise TransferDeadlineExceeded(
                    f"transfer expired before admission: {self._flight.task.key}"
                )
            if self._flight.state is TransferState.CANCELLED:
                raise TransferCancelled()
            if self._flight.exception is not None:
                raise self._flight.exception
            return self._flight.result

    def drain(self, timeout: Optional[float] = None) -> Any:
        """Wait for the physical flight, ignoring this waiter's deadline.

        This is intentionally narrower than :meth:`result`: callers use it
        only after a transfer has crossed the copy boundary and can no longer
        be cancelled safely.  The method does not resurrect an expired waiter;
        it merely keeps source/destination leases alive until the executor has
        fenced and reached a terminal state.
        """

        deadline = (
            time.monotonic() + max(0.0, timeout)
            if timeout is not None else None
        )
        with self._scheduler._condition:
            while not _is_terminal(self._flight.state):
                remaining = (
                    None if deadline is None
                    else deadline - time.monotonic()
                )
                if remaining is not None and remaining <= 0:
                    raise TimeoutError("transfer drain timed out")
                self._scheduler._condition.wait(timeout=remaining)
            if self._flight.state is TransferState.EXPIRED:
                raise TransferDeadlineExceeded(
                    f"transfer expired before admission: {self._flight.task.key}"
                )
            if self._flight.state is TransferState.CANCELLED:
                raise TransferCancelled()
            if self._flight.exception is not None:
                raise self._flight.exception
            return self._flight.result

    def exception(self, timeout: Optional[float] = None) -> Optional[BaseException]:
        try:
            self.result(timeout=timeout)
        except BaseException as exc:  # Future-compatible inspection API.
            return exc
        return None

    def add_done_callback(self, callback: Callable[["TransferFuture"], Any]) -> None:
        run_now = False
        with self._scheduler._condition:
            if _is_terminal(self._flight.state):
                run_now = True
            else:
                callbacks = getattr(self._flight, "callbacks", None)
                if callbacks is None:
                    callbacks = self._flight.callbacks = []
                callbacks.append((callback, self))
        if run_now:
            callback(self)


@dataclass
class _Lane:
    name: str
    heap: list[tuple[int, float, int, int, Optional[_Flight]]] = field(
        default_factory=list)
    workers: list[threading.Thread] = field(default_factory=list)
    running_count: int = 0


class TransferScheduler:
    """Priority scheduler with page-flight dedup and resource lanes."""

    def __init__(
        self,
        worker_counts: Optional[Mapping[str, int]] = None,
        *,
        batch_windows: Optional[Mapping[Any, float]] = None,
        default_batch_window_s: float = 0.0,
        autostart: bool = True,
        thread_name_prefix: str = "gp-transfer",
    ) -> None:
        self._worker_counts = dict(worker_counts or {})
        self._batch_windows = dict(batch_windows or {})
        self._default_batch_window_s = max(
            0.0, float(default_batch_window_s))
        self._thread_name_prefix = thread_name_prefix
        # Dependency callbacks may complete synchronously while submit still
        # owns the condition.  An RLock keeps that path linearizable without
        # requiring a callback thread solely to re-enter the scheduler.
        self._condition = threading.Condition(threading.RLock())
        self._flights: Dict[Hashable, _Flight] = {}
        self._lanes: Dict[str, _Lane] = {}
        self._accepting = True
        self._started = autostart
        self._flight_ids = itertools.count(1)
        self._waiter_ids = itertools.count(1)
        self._sequences = itertools.count(1)

    def _lane_worker_count(self, lane_name: str) -> int:
        return max(1, int(self._worker_counts.get(lane_name, 1)))

    def _ensure_lane_locked(self, lane_name: str) -> _Lane:
        lane = self._lanes.get(lane_name)
        if lane is None:
            lane = _Lane(lane_name)
            self._lanes[lane_name] = lane
            if self._started:
                self._start_lane_locked(lane)
        return lane

    def _start_lane_locked(self, lane: _Lane) -> None:
        if lane.workers:
            return
        for index in range(self._lane_worker_count(lane.name)):
            worker = threading.Thread(
                target=self._worker_loop,
                args=(lane,),
                daemon=True,
                name=f"{self._thread_name_prefix}-{lane.name}-{index}",
            )
            lane.workers.append(worker)
            worker.start()

    def start(self) -> None:
        with self._condition:
            if self._started:
                return
            self._started = True
            for lane in self._lanes.values():
                self._start_lane_locked(lane)

    @staticmethod
    def _dedup_key(task: TransferTask, unique_id: int) -> Hashable:
        if not task.deduplicate:
            return (task.kind, "unique", unique_id)
        identity = task.coalesce_key if task.coalesce_key is not None else task.key
        return (task.kind, identity)

    @staticmethod
    def _priority(task: TransferTask) -> int:
        return int(task.priority) if task.priority is not None else _reason_priority(task.reason)

    def _batch_window(self, task: TransferTask) -> float:
        if task.batch_window_s is not None:
            return max(0.0, float(task.batch_window_s))
        for key in (
            task.key.resource_lane,
            task.kind,
            task.kind.value,
            "default",
        ):
            if key in self._batch_windows:
                return max(0.0, float(self._batch_windows[key]))
        return self._default_batch_window_s

    def _ready_at(self, task: TransferTask) -> float:
        now = time.monotonic()
        window = self._batch_window(task)
        if window <= 0:
            return now
        # Align all arrivals in one fixed period to the same wave boundary.
        return math.ceil(now / window) * window

    def submit(self, task: TransferTask) -> TransferFuture:
        if not isinstance(task.kind, TransferKind):
            task.kind = TransferKind(task.kind)
        if not isinstance(task.reason, TransferReason):
            task.reason = TransferReason(task.reason)
        if not isinstance(task.dependencies, tuple):
            task.dependencies = tuple(task.dependencies)

        with self._condition:
            if not self._accepting:
                raise RuntimeError("transfer scheduler is shutting down")
            flight_id = next(self._flight_ids)
            dedup_key = self._dedup_key(task, flight_id)
            flight = self._flights.get(dedup_key)
            if flight is not None and not _is_terminal(flight.state):
                waiter_id = next(self._waiter_ids)
                flight.waiter_ids.add(waiter_id)
                flight.waiter_deadlines[waiter_id] = task.deadline
                flight.waiter_reasons[waiter_id] = task.reason
                flight.waiter_priorities[waiter_id] = self._priority(task)
                self._merge_joined_task_locked(flight, task, waiter_id)
                return TransferFuture(self, flight, waiter_id, task.deadline)

            waiter_id = next(self._waiter_ids)
            flight = _Flight(
                flight_id=flight_id,
                task=task,
                dedup_key=dedup_key,
                state=TransferState.NEW,
                sequence=next(self._sequences),
                waiter_ids={waiter_id},
                waiter_deadlines={waiter_id: task.deadline},
                waiter_reasons={waiter_id: task.reason},
                waiter_priorities={waiter_id: self._priority(task)},
                ready_at=self._ready_at(task),
            )
            diagnostic = task.metadata.get(TRANSFER_DIAGNOSTICS_TASK_KEY)
            if diagnostic is not None:
                try:
                    diagnostic.scheduler_event("submitted")
                except BaseException:
                    # Diagnostics are observers and may never alter admission.
                    pass
            self._flights[dedup_key] = flight
            lane = self._ensure_lane_locked(task.key.resource_lane)
            if not task.queue_if_busy:
                lane_capacity = self._lane_worker_count(lane.name)
                has_queued_work = any(
                    active.task.key.resource_lane == lane.name
                    and active.state in {
                        TransferState.NEW,
                        TransferState.WAITING_DEPENDENCIES,
                        TransferState.QUEUED,
                    }
                    for active in self._flights.values()
                    if active is not flight
                )
                if lane.running_count >= lane_capacity or has_queued_work:
                    self._flights.pop(dedup_key, None)
                    raise TransferAdmissionBusy(
                        f"transfer lane is busy: {lane.name}"
                    )
            if task.dependencies:
                flight.state = TransferState.WAITING_DEPENDENCIES
                self._arm_dependencies_locked(flight)
            else:
                self._enqueue_locked(lane, flight)
            return TransferFuture(self, flight, waiter_id, task.deadline)

    def join(
        self,
        future: TransferFuture,
        *,
        reason: TransferReason,
        deadline: Optional[float] = None,
    ) -> TransferFuture:
        """Join an existing flight without creating another execute closure."""

        if not isinstance(future, TransferFuture) or future._scheduler is not self:
            raise TypeError("future must belong to this TransferScheduler")
        if not isinstance(reason, TransferReason):
            reason = TransferReason(reason)
        normalized_deadline = (
            None if deadline is None else float(deadline)
        )
        with self._condition:
            flight = future._flight
            waiter_id = next(self._waiter_ids)
            if not _is_terminal(flight.state):
                flight.waiter_ids.add(waiter_id)
                flight.waiter_deadlines[waiter_id] = normalized_deadline
                flight.waiter_reasons[waiter_id] = reason
                flight.waiter_priorities[waiter_id] = _reason_priority(reason)
                self._merge_joined_task_locked(
                    flight,
                    TransferTask(
                        key=flight.task.key,
                        kind=flight.task.kind,
                        reason=reason,
                        execute=flight.task.execute,
                        deadline=normalized_deadline,
                        metadata={},
                    ),
                    waiter_id,
                )
            return TransferFuture(
                self, flight, waiter_id, normalized_deadline)

    def _merge_joined_task_locked(
        self, flight: _Flight, joined: TransferTask, waiter_id: int,
    ) -> None:
        old_priority = self._priority(flight.task)
        self._recompute_priority_locked(flight)
        new_priority = self._priority(flight.task)
        # Admission deadlines belong to waiters, not the shared flight.  An
        # expired request joining a watermark/preload flight must detach without
        # cancelling the background owner.
        for key in (
            "target_free_slots",
            "watermark_target_free_slots",
            "watermark_max_slots_per_task",
            "target_bytes",
            "required_locations",
        ):
            if key not in joined.metadata:
                continue
            if key == "required_locations":
                current = set(flight.task.metadata.get(key, ()))
                current.update(joined.metadata[key])
                flight.task.metadata[key] = current
            else:
                flight.task.metadata[key] = max(
                    int(flight.task.metadata.get(key, 0)),
                    int(joined.metadata[key]),
                )
        if flight.state is TransferState.QUEUED and new_priority < old_priority:
            lane = self._ensure_lane_locked(flight.task.key.resource_lane)
            self._enqueue_locked(lane, flight)

    def _recompute_priority_locked(self, flight: _Flight) -> None:
        if not flight.waiter_priorities:
            return
        winner = min(
            flight.waiter_priorities,
            key=lambda waiter_id: (
                flight.waiter_priorities[waiter_id], waiter_id),
        )
        flight.task.priority = flight.waiter_priorities[winner]
        flight.task.reason = flight.waiter_reasons[winner]

    def _promote_waiter(
        self,
        flight: _Flight,
        waiter_id: int,
        reason: TransferReason,
    ) -> bool:
        with self._condition:
            if (_is_terminal(flight.state)
                    or waiter_id not in flight.waiter_ids):
                return False
            old_priority = self._priority(flight.task)
            requested = _reason_priority(reason)
            current = flight.waiter_priorities.get(waiter_id, requested)
            if requested >= current:
                return False
            flight.waiter_priorities[waiter_id] = requested
            flight.waiter_reasons[waiter_id] = reason
            self._recompute_priority_locked(flight)
            if (flight.state is TransferState.QUEUED
                    and self._priority(flight.task) < old_priority):
                self._enqueue_locked(
                    self._ensure_lane_locked(flight.task.key.resource_lane),
                    flight,
                )
            self._condition.notify_all()
            return True

    def _arm_dependencies_locked(self, flight: _Flight) -> None:
        def dependency_done(_dependency: Any) -> None:
            self._dependency_completed(flight)

        for dependency in flight.task.dependencies:
            add_callback = getattr(dependency, "add_done_callback", None)
            if add_callback is None:
                raise TypeError("transfer dependency must provide add_done_callback")
            add_callback(dependency_done)
        # Dependencies may already have been complete and callbacks synchronous.
        self._dependency_completed(flight)

    @staticmethod
    def _dependency_terminal(dependency: Any) -> bool:
        done = getattr(dependency, "done", None)
        return bool(done is not None and done())

    def _dependency_completed(self, flight: _Flight) -> None:
        callbacks: list[tuple[Callable, TransferFuture]] = []
        with self._condition:
            if flight.state is not TransferState.WAITING_DEPENDENCIES:
                return
            if not all(self._dependency_terminal(dep)
                       for dep in flight.task.dependencies):
                return
            for dependency in flight.task.dependencies:
                exception_fn = getattr(dependency, "exception", None)
                if exception_fn is None:
                    continue
                try:
                    dependency_error = exception_fn()
                except BaseException as exc:
                    dependency_error = exc
                if dependency_error is not None:
                    callbacks = self._finish_locked(
                        flight,
                        TransferState.FAILED,
                        exception=RuntimeError(
                            f"transfer dependency failed: {dependency_error}"
                        ),
                    )
                    break
            else:
                lane = self._ensure_lane_locked(flight.task.key.resource_lane)
                self._enqueue_locked(lane, flight)
        self._run_callbacks(callbacks)

    def _enqueue_locked(self, lane: _Lane, flight: _Flight) -> None:
        flight.state = TransferState.QUEUED
        flight.queue_version += 1
        heapq.heappush(
            lane.heap,
            (self._priority(flight.task), flight.ready_at, flight.sequence,
             flight.queue_version, flight),
        )
        self._condition.notify_all()

    def _worker_loop(self, lane: _Lane) -> None:
        while True:
            callbacks: list[tuple[Callable, TransferFuture]] = []
            flight: Optional[_Flight] = None
            with self._condition:
                while not lane.heap:
                    if not self._accepting:
                        return
                    self._condition.wait()
                _priority, ready_at, _sequence, version, candidate = lane.heap[0]
                if candidate is None:
                    heapq.heappop(lane.heap)
                    return
                wait_for_wave = ready_at - time.monotonic()
                if wait_for_wave > 0:
                    self._condition.wait(timeout=wait_for_wave)
                    continue
                heapq.heappop(lane.heap)
                if (candidate.state is not TransferState.QUEUED
                        or version != candidate.queue_version):
                    continue
                self._prune_expired_waiters_locked(candidate)
                if not candidate.waiter_ids:
                    callbacks = self._finish_locked(
                        candidate, TransferState.EXPIRED)
                else:
                    candidate.state = TransferState.RUNNING
                    lane.running_count += 1
                    flight = candidate
                    diagnostic = candidate.task.metadata.get(
                        TRANSFER_DIAGNOSTICS_TASK_KEY)
                    if diagnostic is not None:
                        try:
                            diagnostic.scheduler_event("admitted")
                        except BaseException:
                            # Never let observability stall a physical lane.
                            pass
                    self._condition.notify_all()
            if callbacks:
                self._run_callbacks(callbacks)
            if flight is None:
                continue
            try:
                self._execute_flight(flight)
            finally:
                with self._condition:
                    lane.running_count = max(0, lane.running_count - 1)
                    self._condition.notify_all()

    @staticmethod
    def _invoke(callable_obj: Callable[..., Any], *args: Any) -> Any:
        try:
            signature = inspect.signature(callable_obj)
        except (TypeError, ValueError):
            return callable_obj(*args)
        positional = [
            parameter for parameter in signature.parameters.values()
            if parameter.kind in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
        ]
        accepts_varargs = any(
            parameter.kind is inspect.Parameter.VAR_POSITIONAL
            for parameter in signature.parameters.values()
        )
        if accepts_varargs or positional:
            return callable_obj(*args)
        return callable_obj()

    def _execute_flight(self, flight: _Flight) -> None:
        context = TransferContext(self, flight)
        try:
            value = self._invoke(flight.task.execute, context)
            context.transition(TransferState.VALIDATING)
            if flight.task.validate is not None:
                value = self._invoke(flight.task.validate, value, context)
            callbacks: list[tuple[Callable, TransferFuture]]
            with self._condition:
                flight.completed_after_deadline = (
                    not flight.waiter_ids
                )
                callbacks = self._finish_locked(
                    flight, TransferState.COMPLETED, result=value)
        except BaseException as exc:
            with self._condition:
                terminal = (
                    TransferState.QUARANTINED
                    if flight.state is TransferState.QUARANTINED
                    else TransferState.FAILED
                )
                callbacks = self._finish_locked(
                    flight, terminal, exception=exc)
        self._run_callbacks(callbacks)

    def _transition_running(
        self, flight: _Flight, state: TransferState,
    ) -> None:
        with self._condition:
            if _is_terminal(flight.state):
                raise RuntimeError(
                    f"cannot transition terminal transfer {flight.flight_id}"
                )
            flight.state = state
            self._condition.notify_all()

    def _finish_locked(
        self,
        flight: _Flight,
        state: TransferState,
        *,
        result: Any = None,
        exception: Optional[BaseException] = None,
    ) -> list[tuple[Callable, TransferFuture]]:
        flight.state = state
        flight.result = result
        flight.exception = exception
        flight.completion_time = time.monotonic()
        if self._flights.get(flight.dedup_key) is flight:
            self._flights.pop(flight.dedup_key, None)
        callbacks = list(getattr(flight, "callbacks", ()))
        setattr(flight, "callbacks", [])
        self._condition.notify_all()
        return callbacks

    @staticmethod
    def _run_callbacks(
        callbacks: Iterable[tuple[Callable, TransferFuture]],
    ) -> None:
        for callback, future in callbacks:
            try:
                callback(future)
            except Exception:
                # Completion callbacks are observers; scheduler progress must
                # not depend on user callback behavior.
                pass

    def _detach_waiter(
        self,
        flight: _Flight,
        waiter_id: int,
        *,
        request_cancel: bool = True,
    ) -> bool:
        callbacks: list[tuple[Callable, TransferFuture]] = []
        with self._condition:
            if waiter_id not in flight.waiter_ids:
                return flight.state in {
                    TransferState.NEW,
                    TransferState.WAITING_DEPENDENCIES,
                    TransferState.QUEUED,
                    TransferState.EXPIRED,
                    TransferState.CANCELLED,
                }
            if flight.state in {
                TransferState.NEW,
                TransferState.WAITING_DEPENDENCIES,
                TransferState.QUEUED,
            }:
                flight.waiter_ids.discard(waiter_id)
                flight.waiter_deadlines.pop(waiter_id, None)
                flight.waiter_reasons.pop(waiter_id, None)
                flight.waiter_priorities.pop(waiter_id, None)
                if flight.waiter_ids:
                    old_priority = self._priority(flight.task)
                    self._recompute_priority_locked(flight)
                    if (flight.state is TransferState.QUEUED
                            and self._priority(flight.task) != old_priority):
                        self._enqueue_locked(
                            self._ensure_lane_locked(
                                flight.task.key.resource_lane),
                            flight,
                        )
                    return True
                callbacks = self._finish_locked(
                    flight, TransferState.CANCELLED)
                cancelled_before_run = True
            else:
                flight.waiter_ids.discard(waiter_id)
                flight.waiter_deadlines.pop(waiter_id, None)
                flight.waiter_reasons.pop(waiter_id, None)
                flight.waiter_priorities.pop(waiter_id, None)
                self._recompute_priority_locked(flight)
                # The executor observes cancellation only at a safe boundary.
                # Detaching one logical waiter must not cancel a shared
                # preload/demand flight which still has another interested
                # waiter.  A last explicit cancel records the request, but the
                # worker still owns every lease until its fence completes.
                if request_cancel and not flight.waiter_ids:
                    flight.cancel_requested = True
                self._condition.notify_all()
                cancelled_before_run = False
        self._run_callbacks(callbacks)
        return cancelled_before_run

    def _expire_waiter_locked(self, flight: _Flight, waiter_id: int) -> None:
        if waiter_id not in flight.waiter_ids:
            return
        flight.waiter_ids.discard(waiter_id)
        flight.waiter_deadlines.pop(waiter_id, None)
        flight.waiter_reasons.pop(waiter_id, None)
        flight.waiter_priorities.pop(waiter_id, None)
        flight.expired_waiter_ids.add(waiter_id)
        self._recompute_priority_locked(flight)
        if (not flight.waiter_ids
                and flight.state in {
                    TransferState.NEW,
                    TransferState.WAITING_DEPENDENCIES,
                    TransferState.QUEUED,
                }):
            self._finish_locked(flight, TransferState.EXPIRED)

    def _prune_expired_waiters_locked(self, flight: _Flight) -> None:
        now = time.monotonic()
        for waiter_id, deadline in list(flight.waiter_deadlines.items()):
            if deadline is not None and now >= deadline:
                flight.waiter_ids.discard(waiter_id)
                flight.waiter_deadlines.pop(waiter_id, None)
                flight.waiter_reasons.pop(waiter_id, None)
                flight.waiter_priorities.pop(waiter_id, None)
                flight.expired_waiter_ids.add(waiter_id)
        self._recompute_priority_locked(flight)

    def snapshot(self) -> Dict[str, Any]:
        with self._condition:
            states: Dict[str, int] = {}
            for flight in self._flights.values():
                states[flight.state.value] = states.get(flight.state.value, 0) + 1
            return {
                "accepting": self._accepting,
                "lanes": {
                    name: {"queued": len(lane.heap), "workers": len(lane.workers)}
                    for name, lane in self._lanes.items()
                },
                "states": states,
                "flights": len(self._flights),
            }

    def shutdown(self, wait: bool = True) -> None:
        callbacks: list[tuple[Callable, TransferFuture]] = []
        with self._condition:
            if not self._accepting:
                lanes = list(self._lanes.values())
            else:
                self._accepting = False
                for flight in list(self._flights.values()):
                    if flight.state in {
                        TransferState.NEW,
                        TransferState.WAITING_DEPENDENCIES,
                        TransferState.QUEUED,
                    }:
                        callbacks.extend(self._finish_locked(
                            flight, TransferState.CANCELLED))
                    elif not _is_terminal(flight.state):
                        flight.cancel_requested = True
                lanes = list(self._lanes.values())
                for lane in lanes:
                    for _worker in lane.workers:
                        heapq.heappush(
                            lane.heap,
                            (math.inf, math.inf, next(self._sequences), -1, None),
                        )
                self._condition.notify_all()
        self._run_callbacks(callbacks)
        if wait:
            for lane in lanes:
                for worker in lane.workers:
                    worker.join()


class WatermarkOffloadController:
    """Periodically coalesce source-tier free-capacity intents.

    Victims are intentionally not selected here.  ``build_task`` receives the
    current deficit, and its executor must select/reserve candidates only after
    the scheduler admits the job.  This prevents queued maintenance work from
    holding slots hostage.
    """

    def __init__(
        self,
        scheduler: TransferScheduler,
        tiers: Sequence[str],
        sample: Callable[[str], WatermarkSnapshot],
        build_task: Callable[[str, int], TransferTask],
        *,
        policy: Optional[WatermarkPolicy] = None,
        autostart: bool = True,
    ) -> None:
        self.scheduler = scheduler
        self.tiers = tuple(tiers)
        self.sample = sample
        self.build_task = build_task
        self.policy = policy or WatermarkPolicy()
        self._stop = threading.Event()
        self._poke = threading.Event()
        self._state_lock = threading.Lock()
        self._active_tiers: set[str] = set()
        self._thread = threading.Thread(
            target=self._loop,
            name="gp-watermark-offload",
            daemon=True,
        )
        if autostart:
            self.start()

    def start(self) -> None:
        if not self._thread.is_alive():
            self._thread.start()

    def poke(self) -> None:
        self._poke.set()

    def tick_once(self) -> list[TransferFuture]:
        submitted: list[TransferFuture] = []
        for tier in self.tiers:
            snapshot = self.sample(tier)
            if snapshot.total_slots <= 0:
                with self._state_lock:
                    self._active_tiers.discard(tier)
                continue
            trigger_slots = math.ceil(
                snapshot.total_slots * self.policy.trigger_free_ratio)
            target_slots = math.ceil(
                snapshot.total_slots * self.policy.target_free_ratio)
            with self._state_lock:
                active = tier in self._active_tiers
                if not active and snapshot.effective_free_slots <= trigger_slots:
                    self._active_tiers.add(tier)
                    active = True
                if active and snapshot.effective_free_slots >= target_slots:
                    self._active_tiers.discard(tier)
                    active = False
            # Hysteresis: after crossing the trigger line, keep scheduling
            # bounded chunks while free capacity is between trigger and target.
            # Without this state a first small batch could move free=9% to 11%
            # and incorrectly stop before the configured 20% target.
            if not active:
                continue
            deficit = max(0, target_slots - snapshot.effective_free_slots)
            deficit = min(
                deficit,
                snapshot.evictable_slots,
                self.policy.max_slots_per_task,
            )
            if deficit <= 0:
                continue
            task = self.build_task(tier, deficit)
            if task.kind is not TransferKind.OFFLOAD:
                raise ValueError("watermark builder must create an OFFLOAD task")
            task.reason = TransferReason.WATERMARK
            task.deduplicate = True
            if task.coalesce_key is None:
                task.coalesce_key = (
                    task.key.namespace, tier, "watermark-demote")
            # Keep both the bounded enqueue-time intent and the absolute
            # hysteresis goal.  A task can wait behind request work while
            # callers release slots; its executor must therefore resample and
            # recompute the deficit at admission instead of blindly applying
            # this stale ``deficit``.
            task.metadata["target_free_slots"] = deficit
            task.metadata["watermark_target_free_slots"] = target_slots
            task.metadata["watermark_max_slots_per_task"] = (
                self.policy.max_slots_per_task
            )
            submitted.append(self.scheduler.submit(task))
        return submitted

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._poke.wait(timeout=self.policy.interval_s)
            self._poke.clear()
            if self._stop.is_set():
                break
            try:
                self.tick_once()
            except Exception:
                # The owning MemoryManager records detailed transfer failures;
                # a sampler error must not terminate maintenance permanently.
                continue

    def stop(self, wait: bool = True) -> None:
        self._stop.set()
        self._poke.set()
        if wait and self._thread.is_alive():
            self._thread.join()
