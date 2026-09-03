# SPDX-License-Identifier: Apache-2.0
"""Compatible leaf scheduler with bounded HOL bypass and multi-budget packing."""

from __future__ import annotations

from dataclasses import dataclass
from threading import RLock

from ..identity import RequestGeneration
from .admission import (
    AdmissionController,
    AdmissionViolation,
    ResourceDemand,
    check_budget,
)
from .batch import BatchPlan, InvocationCandidate
from .fairness import FairQueueState


class SchedulerError(RuntimeError):
    """Base scheduler contract error."""


class QueueFullError(SchedulerError):
    """Raised when the bounded waiting queue is full."""


class DuplicateInvocationError(SchedulerError):
    """Raised when an invocation identity is already queued or in flight."""


class UnschedulableCandidateError(SchedulerError):
    """Raised when a single candidate can never fit the configured hard caps."""


class SessionOrderError(SchedulerError):
    """Raised when semantic chunks are submitted out of session order."""


@dataclass(frozen=True, slots=True)
class SchedulerConfig:
    max_queue_size: int = 256
    hol_scan_limit: int = 32
    batch_wait_ns: int = 0
    initial_batch_wait_ns: int = 0

    def __post_init__(self) -> None:
        for name in (
            "max_queue_size",
            "hol_scan_limit",
            "batch_wait_ns",
            "initial_batch_wait_ns",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise SchedulerError(f"{name} must be a non-negative integer")
        if self.max_queue_size == 0 or self.hol_scan_limit == 0:
            raise SchedulerError("queue size and HOL scan limit must be positive")


@dataclass(frozen=True, slots=True)
class SchedulerTick:
    plan: BatchPlan | None
    expired: tuple[InvocationCandidate, ...] = ()
    hol_skips: int = 0


@dataclass(frozen=True, slots=True)
class SchedulerMetrics:
    waiting: int
    inflight_plans: int
    dispatched_plans: int
    dispatched_requests: int
    hol_skips: int
    expired: int


@dataclass(frozen=True, slots=True)
class _QueueEntry:
    sequence: int
    candidate: InvocationCandidate


class DiffusionScheduler:
    """Schedules request-local leaf invocations without owning model execution."""

    def __init__(
        self,
        admission: AdmissionController,
        *,
        config: SchedulerConfig | None = None,
        fairness: FairQueueState | None = None,
    ) -> None:
        config = config or SchedulerConfig()
        if not isinstance(admission, AdmissionController):
            raise SchedulerError("scheduler requires AdmissionController")
        if not isinstance(config, SchedulerConfig):
            raise SchedulerError("scheduler requires SchedulerConfig")
        self.admission = admission
        self.config = config
        self.fairness = fairness or FairQueueState()
        self._queue: list[_QueueEntry] = []
        self._inflight: dict[str, BatchPlan] = {}
        self._sequence = 0
        self._plan_generation = 0
        self._dispatched_plans = 0
        self._dispatched_requests = 0
        self._hol_skips = 0
        self._expired = 0
        self._lock = RLock()

    @property
    def waiting(self) -> tuple[InvocationCandidate, ...]:
        with self._lock:
            return tuple(entry.candidate for entry in self._queue)

    @property
    def metrics(self) -> SchedulerMetrics:
        with self._lock:
            return SchedulerMetrics(
                waiting=len(self._queue),
                inflight_plans=len(self._inflight),
                dispatched_plans=self._dispatched_plans,
                dispatched_requests=self._dispatched_requests,
                hol_skips=self._hol_skips,
                expired=self._expired,
            )

    def submit(self, candidate: InvocationCandidate) -> None:
        if not isinstance(candidate, InvocationCandidate):
            raise SchedulerError("submit requires InvocationCandidate")
        with self._lock:
            if len(self._queue) >= self.config.max_queue_size:
                raise QueueFullError("scheduler waiting queue is full")
            if self._contains_invocation(candidate.invocation_id):
                raise DuplicateInvocationError(
                    f"invocation is already queued or in flight: {candidate.invocation_id}"
                )
            if candidate.chunk_index is not None:
                prior_chunks = [
                    item.chunk_index
                    for item in self._session_candidates(candidate.session_id)
                    if item.chunk_index is not None
                ]
                if prior_chunks and candidate.chunk_index <= max(prior_chunks):
                    raise SessionOrderError(
                        "semantic chunk_index must increase within a session"
                    )
            violations = check_budget(
                self.admission.budget,
                candidate.demand,
                request_count=1,
                per_request_demands=(candidate.demand,),
            )
            if violations:
                raise UnschedulableCandidateError(
                    _format_violations("candidate exceeds hard cap", violations)
                )
            self._sequence += 1
            self._queue.append(_QueueEntry(self._sequence, candidate))

    def _contains_invocation(self, invocation_id: str) -> bool:
        return any(
            entry.candidate.invocation_id == invocation_id for entry in self._queue
        ) or any(
            candidate.invocation_id == invocation_id
            for plan in self._inflight.values()
            for candidate in plan.candidates
        )

    def abort_queued(
        self, request_generation: RequestGeneration
    ) -> tuple[InvocationCandidate, ...]:
        """Remove queued work for one request; running work uses S04 abort."""

        with self._lock:
            removed = tuple(
                entry.candidate
                for entry in self._queue
                if entry.candidate.request_generation == request_generation
            )
            self._queue = [
                entry
                for entry in self._queue
                if entry.candidate.request_generation != request_generation
            ]
            return removed

    def schedule(self, *, now_ns: int) -> SchedulerTick:
        if isinstance(now_ns, bool) or not isinstance(now_ns, int) or now_ns < 0:
            raise SchedulerError("now_ns must be a non-negative integer")
        with self._lock:
            expired = self._pop_expired(now_ns)
            heads = self._session_heads()
            eligible = [
                entry
                for entry in heads
                if entry.candidate.ready_after_ns <= now_ns
                and not entry.candidate.output_backpressured
                and entry.candidate.session_id not in self._inflight_sessions()
            ]
            if not eligible:
                return SchedulerTick(None, expired)
            ranked = sorted(
                eligible,
                key=lambda entry: self.fairness.rank(
                    entry.candidate,
                    now_ns=now_ns,
                    enqueue_sequence=entry.sequence,
                ),
            )
            first = ranked[0].candidate
            wait_ns = self.config.batch_wait_ns
            step_index = first.compatibility.fields.get("step_index")
            if (
                isinstance(step_index, int)
                and not isinstance(step_index, bool)
                and step_index == 0
            ):
                wait_ns = max(wait_ns, self.config.initial_batch_wait_ns)
            compatible = [
                entry.candidate
                for entry in ranked
                if entry.candidate.compatibility.digest == first.compatibility.digest
            ]
            # Do not sit on a batch that already fills a hard fusion dimension.
            # This keeps the longer first-step rendezvous free for a complete C4
            # wave while avoiding the same delay on every subsequent step.
            saturated = (
                len(compatible) >= first.max_fused_requests
                or sum(len(item.rows) for item in compatible)
                >= first.max_fused_rows
                or sum(item.demand.current_tokens for item in compatible)
                >= first.max_fused_tokens
            )
            coalescing_deadline = first.enqueued_ns + wait_ns
            request_deadline = first.deadline_ns
            if (
                wait_ns
                and not saturated
                and now_ns < coalescing_deadline
                and (request_deadline is None or request_deadline > coalescing_deadline)
            ):
                return SchedulerTick(None, expired)
            window = ranked[: self.config.hol_scan_limit]
            anchor_index, anchor = self._first_feasible(window)
            if anchor is None:
                skips = len(window)
                self._hol_skips += skips
                return SchedulerTick(None, expired, skips)

            selected = [anchor]
            combined = anchor.candidate.demand
            request_limit = anchor.candidate.max_fused_requests
            row_limit = anchor.candidate.max_fused_rows
            token_limit = anchor.candidate.max_fused_tokens
            if anchor.candidate.fusible:
                for entry in window[anchor_index + 1 :]:
                    candidate = entry.candidate
                    if not candidate.fusible:
                        continue
                    if (
                        candidate.compatibility.digest
                        != anchor.candidate.compatibility.digest
                    ):
                        continue
                    if (
                        candidate.collective_signature
                        != anchor.candidate.collective_signature
                    ):
                        continue
                    proposed_request_limit = min(
                        request_limit, candidate.max_fused_requests
                    )
                    if len(selected) + 1 > proposed_request_limit:
                        continue
                    proposed_rows = (
                        combined.physical_rows + candidate.demand.physical_rows
                    )
                    proposed_row_limit = min(row_limit, candidate.max_fused_rows)
                    if proposed_rows > proposed_row_limit:
                        continue
                    proposed_tokens = (
                        combined.current_tokens + candidate.demand.current_tokens
                    )
                    proposed_token_limit = min(token_limit, candidate.max_fused_tokens)
                    if proposed_tokens > proposed_token_limit:
                        continue
                    proposed_demands = tuple(
                        item.candidate.demand for item in selected
                    ) + (candidate.demand,)
                    proposed = ResourceDemand.combine(proposed_demands)
                    violations = self.admission.check(
                        proposed,
                        request_count=len(selected) + 1,
                        per_request_demands=proposed_demands,
                    )
                    if violations:
                        continue
                    selected.append(entry)
                    combined = proposed
                    request_limit = proposed_request_limit
                    row_limit = proposed_row_limit
                    token_limit = proposed_token_limit

            demands = tuple(entry.candidate.demand for entry in selected)
            combined = ResourceDemand.combine(demands)
            lease = self.admission.acquire(
                combined,
                request_count=len(selected),
                per_request_demands=demands,
            )
            self._plan_generation += 1
            candidates = tuple(entry.candidate for entry in selected)
            plan = BatchPlan(
                generation=self._plan_generation,
                compatibility=anchor.candidate.compatibility,
                candidates=candidates,
                rows=tuple(row for item in candidates for row in item.rows),
                demand=combined,
                collective_signature=anchor.candidate.collective_signature,
                admission_lease=lease,
            )
            selected_sequences = {entry.sequence for entry in selected}
            self._queue = [
                entry
                for entry in self._queue
                if entry.sequence not in selected_sequences
            ]
            self._inflight[plan.digest] = plan
            for candidate in candidates:
                self.fairness.account(candidate)
            skipped = anchor_index + sum(
                1
                for entry in window[anchor_index + 1 :]
                if entry.sequence not in selected_sequences
            )
            self._hol_skips += skipped
            self._dispatched_plans += 1
            self._dispatched_requests += len(candidates)
            return SchedulerTick(plan, expired, skipped)

    def _pop_expired(self, now_ns: int) -> tuple[InvocationCandidate, ...]:
        expired_entries = [
            entry
            for entry in self._queue
            if entry.candidate.deadline_ns is not None
            and entry.candidate.deadline_ns <= now_ns
        ]
        if not expired_entries:
            return ()
        sequences = {entry.sequence for entry in expired_entries}
        self._queue = [
            entry for entry in self._queue if entry.sequence not in sequences
        ]
        self._expired += len(expired_entries)
        return tuple(entry.candidate for entry in expired_entries)

    def _session_heads(self) -> list[_QueueEntry]:
        heads: dict[str, _QueueEntry] = {}
        for entry in self._queue:
            heads.setdefault(entry.candidate.session_id, entry)
        return list(heads.values())

    def _inflight_sessions(self) -> set[str]:
        return {
            candidate.session_id
            for plan in self._inflight.values()
            for candidate in plan.candidates
        }

    def _session_candidates(self, session_id: str) -> tuple[InvocationCandidate, ...]:
        queued = tuple(
            entry.candidate
            for entry in self._queue
            if entry.candidate.session_id == session_id
        )
        inflight = tuple(
            candidate
            for plan in self._inflight.values()
            for candidate in plan.candidates
            if candidate.session_id == session_id
        )
        return queued + inflight

    def _first_feasible(
        self, entries: list[_QueueEntry]
    ) -> tuple[int, _QueueEntry | None]:
        for index, entry in enumerate(entries):
            candidate = entry.candidate
            violations = self.admission.check(
                candidate.demand,
                request_count=1,
                per_request_demands=(candidate.demand,),
            )
            if not violations:
                return index, entry
        return len(entries), None

    def complete(
        self,
        plan_digest: str,
        *,
        actual: ResourceDemand | None = None,
    ) -> BatchPlan:
        """Release a dispatched plan and optionally validate executor usage."""

        with self._lock:
            try:
                plan = self._inflight.pop(plan_digest)
            except KeyError as exc:
                raise SchedulerError("batch plan is not in flight") from exc
            try:
                self.admission.report_actual(
                    plan.admission_lease.lease_id,
                    actual or plan.demand,
                )
            finally:
                self.admission.release(plan.admission_lease.lease_id)
            return plan


def _format_violations(prefix: str, violations: tuple[AdmissionViolation, ...]) -> str:
    detail = ", ".join(
        f"{item.resource}={item.requested}>{item.limit}" for item in violations
    )
    return f"{prefix}: {detail}"


__all__ = (
    "DiffusionScheduler",
    "DuplicateInvocationError",
    "QueueFullError",
    "SchedulerConfig",
    "SchedulerError",
    "SchedulerMetrics",
    "SchedulerTick",
    "SessionOrderError",
    "UnschedulableCandidateError",
)
