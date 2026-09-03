# SPDX-License-Identifier: Apache-2.0
"""Single-request lifecycle, commit CAS, cleanup, and quarantine state machine."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from enum import Enum

from ..events import (
    ErrorCode,
    LifecycleEvent,
    LifecycleEventKind,
    StructuredError,
    TerminalEvent,
    TerminalKind,
    TerminalMailbox,
)
from ..identity import FrozenParams, RequestGeneration, stable_digest
from .abort import AbortReason, RequestAbortToken


class LifecycleInvariantError(RuntimeError):
    """Raised when a request attempts an unsafe lifecycle transition."""


class CompletionUnknownError(RuntimeError):
    """Signals that resource completion cannot be proven and needs quarantine."""


class RequestPhase(str, Enum):
    QUEUED = "queued"
    PREPARING = "preparing"
    ADMITTING = "admitting"
    READY = "ready"
    RUNNING = "running"
    PREVIEW = "preview"
    FINALIZING_CHUNK = "finalizing_chunk"
    COMMITTING = "committing"
    CHUNK_COMMITTED = "chunk_committed"
    DECODING = "decoding"
    MATERIALIZING = "materializing"
    ABORTING = "aborting"
    FAILING = "failing"
    QUARANTINED = "quarantined"
    CLEANING = "cleaning"
    FINISHED = "finished"
    ABORTED = "aborted"
    FAILED = "failed"


_TERMINAL_PHASES = frozenset(
    {RequestPhase.FINISHED, RequestPhase.ABORTED, RequestPhase.FAILED}
)

_TRANSITIONS: dict[RequestPhase, frozenset[RequestPhase]] = {
    RequestPhase.QUEUED: frozenset(
        {RequestPhase.PREPARING, RequestPhase.ABORTING, RequestPhase.FAILING}
    ),
    RequestPhase.PREPARING: frozenset(
        {RequestPhase.ADMITTING, RequestPhase.ABORTING, RequestPhase.FAILING}
    ),
    RequestPhase.ADMITTING: frozenset(
        {RequestPhase.READY, RequestPhase.ABORTING, RequestPhase.FAILING}
    ),
    RequestPhase.READY: frozenset(
        {RequestPhase.RUNNING, RequestPhase.ABORTING, RequestPhase.FAILING}
    ),
    RequestPhase.RUNNING: frozenset(
        {
            RequestPhase.READY,
            RequestPhase.PREVIEW,
            RequestPhase.FINALIZING_CHUNK,
            RequestPhase.DECODING,
            RequestPhase.ABORTING,
            RequestPhase.FAILING,
        }
    ),
    RequestPhase.PREVIEW: frozenset(
        {RequestPhase.RUNNING, RequestPhase.ABORTING, RequestPhase.FAILING}
    ),
    RequestPhase.FINALIZING_CHUNK: frozenset(
        {RequestPhase.COMMITTING, RequestPhase.ABORTING, RequestPhase.FAILING}
    ),
    RequestPhase.COMMITTING: frozenset(
        {
            RequestPhase.CHUNK_COMMITTED,
            RequestPhase.ABORTING,
            RequestPhase.FAILING,
            RequestPhase.QUARANTINED,
        }
    ),
    RequestPhase.CHUNK_COMMITTED: frozenset(
        {
            RequestPhase.READY,
            RequestPhase.DECODING,
            RequestPhase.ABORTING,
            RequestPhase.FAILING,
        }
    ),
    RequestPhase.DECODING: frozenset(
        {RequestPhase.MATERIALIZING, RequestPhase.ABORTING, RequestPhase.FAILING}
    ),
    RequestPhase.MATERIALIZING: frozenset(
        {RequestPhase.CLEANING, RequestPhase.ABORTING, RequestPhase.FAILING}
    ),
    RequestPhase.ABORTING: frozenset({RequestPhase.CLEANING, RequestPhase.QUARANTINED}),
    RequestPhase.FAILING: frozenset({RequestPhase.CLEANING, RequestPhase.QUARANTINED}),
    RequestPhase.QUARANTINED: frozenset({RequestPhase.CLEANING}),
    RequestPhase.CLEANING: _TERMINAL_PHASES,
    RequestPhase.FINISHED: frozenset(),
    RequestPhase.ABORTED: frozenset(),
    RequestPhase.FAILED: frozenset(),
}


class ResourceKind(str, Enum):
    ADMISSION_LEASE = "admission_lease"
    TMP_REF = "tmp_ref"
    SCRATCH_PAGE = "scratch_page"
    CACHE_LEASE = "cache_lease"
    PRODUCER_OUTPUT = "producer_output"
    OTHER = "other"


class ResourceStatus(str, Enum):
    ACTIVE = "active"
    RELEASED = "released"
    TRANSFERRED = "transferred"
    QUARANTINED = "quarantined"


@dataclass(frozen=True, slots=True)
class ResourceRecord:
    resource_id: str
    kind: ResourceKind
    status: ResourceStatus = ResourceStatus.ACTIVE
    metadata: FrozenParams = field(default_factory=FrozenParams)

    def __post_init__(self) -> None:
        if not isinstance(self.resource_id, str) or not self.resource_id:
            raise LifecycleInvariantError("resource_id must be non-empty")
        if not isinstance(self.kind, ResourceKind):
            object.__setattr__(self, "kind", ResourceKind(self.kind))
        if not isinstance(self.status, ResourceStatus):
            object.__setattr__(self, "status", ResourceStatus(self.status))
        if not isinstance(self.metadata, FrozenParams):
            object.__setattr__(self, "metadata", FrozenParams(self.metadata))


class CleanupOutcome(str, Enum):
    RELEASED = "released"
    COMPLETION_UNKNOWN = "completion_unknown"


@dataclass(frozen=True, slots=True)
class CleanupReport:
    released: tuple[str, ...]
    quarantined: tuple[str, ...]
    failed: tuple[tuple[str, str], ...]
    transferred_outputs: tuple[str, ...]

    @property
    def clean(self) -> bool:
        return not self.failed


ResourceReleaser = Callable[[ResourceRecord], CleanupOutcome]


class ResourceLedger:
    """Request-local ownership ledger; transferred outputs are never reclaimed."""

    def __init__(self) -> None:
        self._records: dict[str, ResourceRecord] = {}

    @property
    def records(self) -> tuple[ResourceRecord, ...]:
        return tuple(self._records[key] for key in sorted(self._records))

    def acquire(
        self,
        resource_id: str,
        kind: ResourceKind,
        *,
        metadata: FrozenParams | None = None,
    ) -> ResourceRecord:
        if resource_id in self._records:
            raise LifecycleInvariantError(f"resource already registered: {resource_id}")
        record = ResourceRecord(
            resource_id,
            kind,
            metadata=metadata or FrozenParams(),
        )
        self._records[resource_id] = record
        return record

    def _active(self, resource_id: str) -> ResourceRecord:
        try:
            record = self._records[resource_id]
        except KeyError as exc:
            raise LifecycleInvariantError(f"unknown resource: {resource_id}") from exc
        if record.status is not ResourceStatus.ACTIVE:
            raise LifecycleInvariantError(
                f"resource {resource_id} is already {record.status.value}"
            )
        return record

    def release(self, resource_id: str) -> None:
        self._records[resource_id] = replace(
            self._active(resource_id), status=ResourceStatus.RELEASED
        )

    def transfer_output(self, resource_id: str) -> None:
        record = self._active(resource_id)
        if record.kind is not ResourceKind.PRODUCER_OUTPUT:
            raise LifecycleInvariantError(
                "only producer outputs may transfer ownership"
            )
        self._records[resource_id] = replace(record, status=ResourceStatus.TRANSFERRED)

    def quarantine(self, resource_id: str) -> None:
        self._records[resource_id] = replace(
            self._active(resource_id), status=ResourceStatus.QUARANTINED
        )

    @property
    def terminal_safe(self) -> bool:
        return not any(
            record.status is ResourceStatus.ACTIVE for record in self._records.values()
        )

    def quarantine_active(self) -> tuple[str, ...]:
        quarantined: list[str] = []
        for record in self.records:
            if record.status is ResourceStatus.ACTIVE:
                self.quarantine(record.resource_id)
                quarantined.append(record.resource_id)
        return tuple(quarantined)

    def cleanup(self, releaser: ResourceReleaser | None = None) -> CleanupReport:
        releaser = releaser or (lambda record: CleanupOutcome.RELEASED)
        released: list[str] = []
        quarantined: list[str] = []
        failed: list[tuple[str, str]] = []
        for record in self.records:
            if record.status is not ResourceStatus.ACTIVE:
                continue
            try:
                outcome = releaser(record)
                if not isinstance(outcome, CleanupOutcome):
                    outcome = CleanupOutcome(outcome)
                if outcome is CleanupOutcome.COMPLETION_UNKNOWN:
                    self.quarantine(record.resource_id)
                    quarantined.append(record.resource_id)
                else:
                    self.release(record.resource_id)
                    released.append(record.resource_id)
            except CompletionUnknownError:
                self.quarantine(record.resource_id)
                quarantined.append(record.resource_id)
            except Exception as exc:  # noqa: BLE001 - cleanup boundary normalizes callbacks
                failed.append((record.resource_id, f"{type(exc).__name__}: {exc}"))
        transferred = tuple(
            record.resource_id
            for record in self.records
            if record.status is ResourceStatus.TRANSFERRED
        )
        return CleanupReport(
            tuple(released),
            tuple(quarantined),
            tuple(failed),
            transferred,
        )


class CommitResolution(str, Enum):
    SUCCESS = "success"
    ROLLED_BACK = "rolled_back"
    COMPLETION_UNKNOWN = "completion_unknown"


@dataclass(frozen=True, slots=True)
class CommitAttempt:
    generation: int
    intent_digest: str
    token: str
    resolution: CommitResolution | None = None


class RequestLifecycle:
    """CAS-guarded lifecycle for one request generation."""

    def __init__(
        self,
        request_generation: RequestGeneration,
        *,
        deadline_ns: int | None = None,
    ) -> None:
        if not isinstance(request_generation, RequestGeneration):
            raise LifecycleInvariantError("lifecycle requires RequestGeneration")
        self.request_generation = request_generation
        self.phase = RequestPhase.QUEUED
        self.revision = 0
        self.abort_token = RequestAbortToken(
            request_generation, deadline_ns=deadline_ns
        )
        self.resources = ResourceLedger()
        self.mailbox = TerminalMailbox(request_generation)
        self.events: list[LifecycleEvent] = []
        self.commit_attempt: CommitAttempt | None = None
        self.committed_generation = 0
        self._terminal_intent: TerminalKind | None = None
        self._error: StructuredError | None = None
        self._sequence = 0
        self._last_observed_ns = 0

    @property
    def terminal(self) -> bool:
        return self.phase in _TERMINAL_PHASES

    @property
    def last_observed_ns(self) -> int:
        return self._last_observed_ns

    def _require_observed(self, observed_ns: int) -> None:
        if (
            isinstance(observed_ns, bool)
            or not isinstance(observed_ns, int)
            or observed_ns < self._last_observed_ns
        ):
            raise LifecycleInvariantError(
                "lifecycle event timestamp cannot move backwards"
            )

    def _emit(
        self,
        kind: LifecycleEventKind,
        observed_ns: int,
        details: dict[str, object] | None = None,
    ) -> LifecycleEvent:
        self._require_observed(observed_ns)
        event = LifecycleEvent(
            self.request_generation,
            self._sequence,
            kind,
            self.phase.value,
            observed_ns,
            FrozenParams(details),
        )
        self._sequence += 1
        self._last_observed_ns = observed_ns
        self.events.append(event)
        return event

    def advance(
        self,
        target: RequestPhase,
        *,
        observed_ns: int,
        expected_revision: int | None = None,
    ) -> int:
        self._require_observed(observed_ns)
        if not isinstance(target, RequestPhase):
            target = RequestPhase(target)
        if expected_revision is not None and expected_revision != self.revision:
            raise LifecycleInvariantError(
                f"lifecycle revision conflict: expected {expected_revision}, got {self.revision}"
            )
        if target not in _TRANSITIONS[self.phase]:
            raise LifecycleInvariantError(
                f"invalid lifecycle transition {self.phase.value} -> {target.value}"
            )
        previous = self.phase
        self.phase = target
        self.revision += 1
        self._emit(
            LifecycleEventKind.STATE_CHANGED,
            observed_ns,
            {"from": previous.value, "to": target.value, "revision": self.revision},
        )
        return self.revision

    def check_deadline(self, observed_ns: int) -> bool:
        self._require_observed(observed_ns)
        if not self.abort_token.check_deadline(observed_ns):
            return False
        self._record_abort(observed_ns)
        return True

    def request_abort(
        self,
        reason: AbortReason,
        *,
        observed_ns: int,
        detail: str = "",
    ) -> bool:
        self._require_observed(observed_ns)
        if self.terminal:
            return False
        if not self.abort_token.request_abort(
            reason, observed_ns=observed_ns, detail=detail
        ):
            return False
        self._record_abort(observed_ns)
        return True

    def _record_abort(self, observed_ns: int) -> None:
        request = self.abort_token.request
        if request is None:
            raise LifecycleInvariantError("abort request disappeared")
        if self._terminal_intent is not TerminalKind.FAILED:
            self._terminal_intent = TerminalKind.ABORTED
        self._emit(
            (
                LifecycleEventKind.DEADLINE_EXPIRED
                if request.reason is AbortReason.DEADLINE
                else LifecycleEventKind.ABORT_REQUESTED
            ),
            observed_ns,
            {"reason": request.reason.value, "detail": request.detail},
        )
        if self.phase not in {
            RequestPhase.COMMITTING,
            RequestPhase.ABORTING,
            RequestPhase.FAILING,
            RequestPhase.QUARANTINED,
            RequestPhase.CLEANING,
        }:
            self.advance(RequestPhase.ABORTING, observed_ns=observed_ns)

    def fail(self, error: StructuredError, *, observed_ns: int) -> None:
        self._require_observed(observed_ns)
        if self.terminal:
            raise LifecycleInvariantError("terminal lifecycle cannot fail again")
        if not isinstance(error, StructuredError):
            raise LifecycleInvariantError("fail requires StructuredError")
        self._terminal_intent = TerminalKind.FAILED
        self._error = error
        if self.phase not in {
            RequestPhase.COMMITTING,
            RequestPhase.ABORTING,
            RequestPhase.FAILING,
            RequestPhase.QUARANTINED,
            RequestPhase.CLEANING,
        }:
            self.advance(RequestPhase.FAILING, observed_ns=observed_ns)

    def begin_commit(
        self,
        generation: int,
        intent_digest: str,
        *,
        observed_ns: int,
        expected_revision: int,
    ) -> CommitAttempt:
        self._require_observed(observed_ns)
        if self.phase is not RequestPhase.FINALIZING_CHUNK:
            raise LifecycleInvariantError("commit requires FINALIZING_CHUNK")
        if expected_revision != self.revision:
            raise LifecycleInvariantError("commit begin lost lifecycle CAS")
        if generation != self.committed_generation + 1:
            raise LifecycleInvariantError("commit generation must be monotonic")
        if not isinstance(intent_digest, str) or not intent_digest:
            raise LifecycleInvariantError("commit intent_digest must be non-empty")
        token = stable_digest(
            "diffusion-v2/commit-attempt",
            self.request_generation,
            generation,
            intent_digest,
            self.revision,
        )
        attempt = CommitAttempt(generation, intent_digest, token)
        self.commit_attempt = attempt
        self.advance(
            RequestPhase.COMMITTING,
            observed_ns=observed_ns,
            expected_revision=expected_revision,
        )
        self._emit(
            LifecycleEventKind.COMMIT_STARTED,
            observed_ns,
            {"generation": generation, "token": token},
        )
        return attempt

    def resolve_commit(
        self,
        token: str,
        resolution: CommitResolution,
        *,
        observed_ns: int,
    ) -> None:
        self._require_observed(observed_ns)
        attempt = self.commit_attempt
        if (
            self.phase is not RequestPhase.COMMITTING
            or attempt is None
            or attempt.resolution is not None
        ):
            raise LifecycleInvariantError("there is no in-flight commit")
        if token != attempt.token:
            raise LifecycleInvariantError("commit completion lost attempt CAS")
        if not isinstance(resolution, CommitResolution):
            resolution = CommitResolution(resolution)
        self.commit_attempt = replace(attempt, resolution=resolution)
        self._emit(
            LifecycleEventKind.COMMIT_RESOLVED,
            observed_ns,
            {"generation": attempt.generation, "resolution": resolution.value},
        )
        if resolution is CommitResolution.SUCCESS:
            self.committed_generation = attempt.generation
            self.advance(RequestPhase.CHUNK_COMMITTED, observed_ns=observed_ns)
            if self._terminal_intent is TerminalKind.FAILED:
                self.advance(RequestPhase.FAILING, observed_ns=observed_ns)
            elif self.abort_token.requested:
                self.advance(RequestPhase.ABORTING, observed_ns=observed_ns)
            return
        if resolution is CommitResolution.COMPLETION_UNKNOWN:
            self._terminal_intent = TerminalKind.FAILED
            self._error = StructuredError(
                ErrorCode.COMPLETION_UNKNOWN,
                "commit completion is unknown; resources quarantined",
                retryable=False,
                details={"generation": attempt.generation, "token": token},
            )
            self.advance(RequestPhase.QUARANTINED, observed_ns=observed_ns)
            for resource_id in self.resources.quarantine_active():
                self._emit(
                    LifecycleEventKind.RESOURCE_QUARANTINED,
                    observed_ns,
                    {"resource_id": resource_id, "reason": "completion_unknown"},
                )
            return
        if self._terminal_intent is TerminalKind.FAILED:
            self.advance(RequestPhase.FAILING, observed_ns=observed_ns)
        elif self.abort_token.requested:
            self.advance(RequestPhase.ABORTING, observed_ns=observed_ns)
        else:
            self._terminal_intent = TerminalKind.FAILED
            self._error = StructuredError(
                ErrorCode.COMMIT_CONFLICT,
                "commit rolled back before publication",
            )
            self.advance(RequestPhase.FAILING, observed_ns=observed_ns)

    def start_cleanup(self, *, observed_ns: int) -> None:
        self._require_observed(observed_ns)
        if self.terminal:
            raise LifecycleInvariantError("terminal lifecycle cannot clean again")
        if self.commit_attempt is not None and self.commit_attempt.resolution is None:
            raise LifecycleInvariantError(
                "cannot cleanup while commit completion is unknown"
            )
        if self.abort_token.requested and not self.abort_token.can_cleanup:
            raise LifecycleInvariantError(
                "abort cleanup requires collective/unsafe-section convergence"
            )
        if self._terminal_intent is None:
            self._terminal_intent = TerminalKind.FINISHED
        if self.phase is not RequestPhase.CLEANING:
            self.advance(RequestPhase.CLEANING, observed_ns=observed_ns)

    def cleanup_and_finish(
        self,
        *,
        observed_ns: int,
        releaser: ResourceReleaser | None = None,
    ) -> TerminalEvent:
        self.start_cleanup(observed_ns=observed_ns)
        report = self.resources.cleanup(releaser)
        for resource_id in report.released:
            self._emit(
                LifecycleEventKind.RESOURCE_RELEASED,
                observed_ns,
                {"resource_id": resource_id},
            )
        for resource_id in report.quarantined:
            self._emit(
                LifecycleEventKind.RESOURCE_QUARANTINED,
                observed_ns,
                {"resource_id": resource_id},
            )
        if report.failed:
            for resource_id, _ in report.failed:
                self.resources.quarantine(resource_id)
                self._emit(
                    LifecycleEventKind.RESOURCE_QUARANTINED,
                    observed_ns,
                    {"resource_id": resource_id, "reason": "cleanup_failed"},
                )
            self._terminal_intent = TerminalKind.FAILED
            self._error = StructuredError(
                ErrorCode.RESOURCE_CLEANUP_FAILED,
                "one or more request resources could not be released",
                details={"failures": report.failed},
            )
            report = CleanupReport(
                report.released,
                tuple(
                    sorted((*report.quarantined, *(item[0] for item in report.failed)))
                ),
                report.failed,
                report.transferred_outputs,
            )
        all_quarantined = tuple(
            record.resource_id
            for record in self.resources.records
            if record.status is ResourceStatus.QUARANTINED
        )
        if all_quarantined != report.quarantined:
            report = CleanupReport(
                report.released,
                all_quarantined,
                report.failed,
                report.transferred_outputs,
            )
        return self._complete_cleanup(report, observed_ns)

    def _complete_cleanup(
        self,
        report: CleanupReport,
        observed_ns: int,
    ) -> TerminalEvent:
        if self.phase is not RequestPhase.CLEANING:
            raise LifecycleInvariantError("terminal requires CLEANING phase")
        if not self.resources.terminal_safe:
            raise LifecycleInvariantError(
                "active resources remain at terminal boundary"
            )
        if self.abort_token.requested and not self.abort_token.can_cleanup:
            raise LifecycleInvariantError(
                "terminal abort requires collective/unsafe-section convergence"
            )
        intent = self._terminal_intent
        if intent is None:
            raise LifecycleInvariantError("terminal intent is missing")
        target = {
            TerminalKind.FINISHED: RequestPhase.FINISHED,
            TerminalKind.ABORTED: RequestPhase.ABORTED,
            TerminalKind.FAILED: RequestPhase.FAILED,
        }[intent]
        if self.mailbox.event is not None:
            raise LifecycleInvariantError("terminal was already published")
        self.advance(target, observed_ns=observed_ns)
        event = TerminalEvent(
            self.request_generation,
            self._sequence,
            intent,
            self.phase.value,
            observed_ns,
            report.released,
            report.quarantined,
            report.transferred_outputs,
            self._error,
        )
        self.mailbox.publish(event)
        self._emit(
            LifecycleEventKind.TERMINAL,
            observed_ns,
            {"terminal_kind": intent.value, "terminal_event_id": event.event_id},
        )
        return event


__all__ = (
    "CleanupOutcome",
    "CleanupReport",
    "CommitAttempt",
    "CommitResolution",
    "CompletionUnknownError",
    "LifecycleInvariantError",
    "RequestLifecycle",
    "RequestPhase",
    "ResourceKind",
    "ResourceLedger",
    "ResourceRecord",
    "ResourceStatus",
)
