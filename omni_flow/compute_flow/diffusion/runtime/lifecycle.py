# SPDX-License-Identifier: Apache-2.0
"""Single-request lifecycle, commit CAS, cleanup, and quarantine state machine."""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from omni_flow_data_flow_v2_native import NativeRequestLifecycle, NativeResourceLedger, NativeLifecycleError

from ..events import (
    ErrorCode,
    LifecycleEvent,
    LifecycleEventKind,
    StructuredError,
    TerminalEvent,
    TerminalKind,
    TerminalMailbox,
)
from .. import identity as _identity_module
from ..identity import FrozenParams, RequestGeneration, stable_digest
from .abort import AbortReason, RequestAbortToken

# Prebuilt native extensions compiled before the diffusion_v2 -> diffusion rename
# still import `omni_flow.compute_flow.diffusion_v2.identity` via PyO3.
sys.modules.setdefault("omni_flow.compute_flow.diffusion_v2.identity", _identity_module)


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


class ResourceKind(str, Enum):
    ADMISSION_LEASE = "admission_lease"
    TMP_REF = "tmp_ref"
    SCRATCH_PAGE = "scratch_page"
    CACHE_LEASE = "cache_lease"
    PRODUCER_OUTPUT = "producer_output"
    OTHER = "other"


class ResourceStatus(str, Enum):
    ACTIVE = "active"
    RELEASING = "releasing"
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
        self._native = NativeResourceLedger()

    @staticmethod
    def _call(method, *args):
        try:
            return method(*args)
        except NativeLifecycleError as exc:
            raise LifecycleInvariantError(str(exc)) from exc

    @property
    def records(self) -> tuple[ResourceRecord, ...]:
        return tuple(ResourceRecord(resource_id, kind, status, metadata)
                     for resource_id, kind, status, metadata in self._native.records)

    def acquire(
        self,
        resource_id: str,
        kind: ResourceKind,
        *,
        metadata: FrozenParams | None = None,
        retained: object | None = None,
    ) -> ResourceRecord:
        record = ResourceRecord(
            resource_id,
            kind,
            metadata=metadata or FrozenParams(),
        )
        self._call(self._native.acquire, resource_id, record.kind.value, record.metadata, retained)
        return record

    def release(self, resource_id: str) -> None:
        self._call(self._native.transition, resource_id, "released")

    def acquire_output_frame(self, frame) -> None:
        self._call(self._native.acquire_output_frame, frame, FrozenParams())

    def transfer_output(self, resource_id: str) -> None:
        self._call(self._native.transition, resource_id, "transferred")

    def retained(self, resource_id: str) -> object | None:
        return self._call(self._native.retained, resource_id)

    def quarantine(self, resource_id: str) -> None:
        self._call(self._native.transition, resource_id, "quarantined")

    @property
    def terminal_safe(self) -> bool:
        return self._native.terminal_safe

    def quarantine_active(self) -> tuple[str, ...]:
        return tuple(self._native.quarantine_active())

    def cleanup(self, releaser: ResourceReleaser | None = None) -> CleanupReport:
        return CleanupReport(*(tuple(items) for items in self._call(
            self._native.cleanup_local, ResourceRecord, releaser, CompletionUnknownError)))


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
    """DTO facade over the shared Rust lifecycle authority."""

    def __init__(self, request_generation: RequestGeneration, *, deadline_ns: int | None = None) -> None:
        if not isinstance(request_generation, RequestGeneration):
            raise LifecycleInvariantError("lifecycle requires RequestGeneration")
        self.request_generation = request_generation
        self.abort_token = RequestAbortToken(request_generation, deadline_ns=deadline_ns)
        self.resources = ResourceLedger()
        self._native = NativeRequestLifecycle(self.abort_token._native, self.resources._native)
        self.mailbox = TerminalMailbox(request_generation)

    @staticmethod
    def _call(method, *args):
        try:
            return method(*args)
        except NativeLifecycleError as exc:
            raise LifecycleInvariantError(str(exc)) from exc

    @property
    def phase(self) -> RequestPhase:
        return RequestPhase(self._native.phase)

    @property
    def revision(self) -> int:
        return self._native.revision

    @property
    def committed_generation(self) -> int:
        return self._native.committed_generation

    @property
    def terminal(self) -> bool:
        return self._native.terminal

    @property
    def cleanup_ready(self) -> bool:
        return self._native.cleanup_ready

    @property
    def last_observed_ns(self) -> int:
        return self._native.observed

    @property
    def commit_attempt(self) -> CommitAttempt | None:
        row = self._native.commit
        if row is None:
            return None
        generation, intent, token, resolution = row
        return CommitAttempt(generation, intent, token, None if resolution is None else CommitResolution(resolution))

    @property
    def events(self) -> list[LifecycleEvent]:
        return [LifecycleEvent(self.request_generation, sequence, LifecycleEventKind(kind), phase, observed, FrozenParams(details))
                for sequence, kind, phase, observed, details in self._native.events]

    @property
    def _error(self) -> StructuredError | None:
        row = self._native.error
        if row is None:
            return None
        business, native = row
        if native is None:
            return business
        code, message, details = native
        return StructuredError(ErrorCode(code), message, details=details)

    def _require_observed(self, observed_ns: int) -> None:
        if isinstance(observed_ns, bool) or not isinstance(observed_ns, int) or observed_ns < 0:
            raise LifecycleInvariantError("lifecycle event timestamp cannot move backwards")
        self._call(self._native.require_observed, observed_ns)

    def _emit(self, kind: LifecycleEventKind, observed_ns: int, details: dict[str, object] | None = None) -> LifecycleEvent:
        self._require_observed(observed_ns)
        kind = LifecycleEventKind(kind)
        sequence, phase = self._call(self._native.emit, kind.value, observed_ns, details or {})
        return LifecycleEvent(self.request_generation, sequence, kind, phase, observed_ns, FrozenParams(details))

    def prepare(self, *, observed_ns: int) -> None:
        self._call(self._native.prepare, observed_ns,
                   f"admission:{self.request_generation.digest}", FrozenParams())

    def advance(self, target: RequestPhase, *, observed_ns: int, expected_revision: int | None = None) -> int:
        self._require_observed(observed_ns)
        return self._call(self._native.advance, RequestPhase(target).value, observed_ns, expected_revision)

    def check_deadline(self, observed_ns: int) -> bool:
        self._require_observed(observed_ns)
        return self._call(self._native.check_deadline, observed_ns)

    def request_abort(self, reason: AbortReason, *, observed_ns: int, detail: str = "") -> bool:
        self._require_observed(observed_ns)
        return self._call(self._native.request_abort, AbortReason(reason).value, observed_ns, detail)

    def _record_abort(self, observed_ns: int) -> None:
        request = self.abort_token.request
        if request is None:
            raise LifecycleInvariantError("abort request disappeared")
        self._call(self._native.record_abort, request.reason.value, request.detail, observed_ns)

    def fail(self, error: StructuredError, *, observed_ns: int) -> None:
        self._require_observed(observed_ns)
        if not isinstance(error, StructuredError):
            raise LifecycleInvariantError("fail requires StructuredError")
        self._call(self._native.fail, error, observed_ns)

    def begin_commit(self, generation: int, intent_digest: str, *, observed_ns: int, expected_revision: int) -> CommitAttempt:
        self._require_observed(observed_ns)
        if not isinstance(intent_digest, str) or not intent_digest:
            raise LifecycleInvariantError("commit intent_digest must be non-empty")
        token = stable_digest("diffusion-v2/commit-attempt", self.request_generation, generation, intent_digest, self.revision)
        self._call(self._native.begin_commit, generation, intent_digest, token, observed_ns, expected_revision)
        return self.commit_attempt

    def resolve_commit(self, token: str, resolution: CommitResolution, *, observed_ns: int) -> None:
        self._require_observed(observed_ns)
        quarantine = self._call(self._native.resolve_commit, token, CommitResolution(resolution).value, observed_ns)
        if quarantine:
            for resource_id in self.resources.quarantine_active():
                self._emit(LifecycleEventKind.RESOURCE_QUARANTINED, observed_ns, {"resource_id": resource_id, "reason": "completion_unknown"})

    def start_cleanup(self, *, observed_ns: int) -> None:
        self._require_observed(observed_ns)
        self._call(self._native.start_cleanup, observed_ns)

    def cleanup_and_finish(self, *, observed_ns: int, releaser: ResourceReleaser | None = None) -> TerminalEvent:
        self._require_observed(observed_ns)
        return self._call(
            self._native.finish_terminal, observed_ns, self.request_generation,
            self.mailbox._native, ResourceRecord, releaser, CompletionUnknownError,
            TerminalEvent, StructuredError)

    def progress_terminal(self, state, *, observed_ns: int,
                          releaser: ResourceReleaser | None = None,
                          abort: tuple[str, str] | None = None,
                          completed_cursor=None) -> TerminalEvent | None:
        return self._call(
            self._native.progress_terminal, state._native, observed_ns,
            self.request_generation, self.mailbox._native, ResourceRecord,
            releaser, CompletionUnknownError, TerminalEvent, StructuredError, abort,
            None if completed_cursor is None else completed_cursor._native)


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
