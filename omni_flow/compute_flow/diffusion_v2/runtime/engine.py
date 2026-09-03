# SPDX-License-Identifier: Apache-2.0
"""Minimal lifecycle engine around the reference interpreter.

This is deliberately not the S05 batch scheduler.  It owns per-request
lifecycle, abort, cleanup, and terminal publication while executing one request
quantum at a time.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from time import monotonic_ns

from ..events import ErrorCode, StructuredError, TerminalEvent
from ..identity import RequestGeneration
from ..program.compiler import BoundProgram
from ..program.interpreter import (
    InterpreterError,
    OperationHandlerRegistry,
    ReferenceInterpreter,
)
from .abort import AbortReason
from .cursor import CursorStatus, ProgramCursor
from .lifecycle import (
    CommitAttempt,
    CommitResolution,
    RequestLifecycle,
    RequestPhase,
    ResourceKind,
    ResourceReleaser,
)
from .state import DiffusionRequestState


class RuntimeEngineError(RuntimeError):
    """Raised when a request is missing or the lifecycle engine is draining."""


Clock = Callable[[], int]


@dataclass(slots=True)
class ManagedRequest:
    request_generation: RequestGeneration
    lifecycle: RequestLifecycle
    state: DiffusionRequestState
    interpreter: ReferenceInterpreter
    cursor: ProgramCursor
    releaser: ResourceReleaser | None = None

    @property
    def terminal_event(self) -> TerminalEvent | None:
        return self.lifecycle.mailbox.event


@dataclass(frozen=True, slots=True)
class DrainSnapshot:
    terminal_events: tuple[TerminalEvent, ...]
    pending_requests: tuple[RequestGeneration, ...]

    @property
    def drained(self) -> bool:
        return not self.pending_requests


class DiffusionLifecycleEngine:
    """Request-isolated reference engine with no cross-request scheduling."""

    def __init__(self, *, clock: Clock = monotonic_ns) -> None:
        if not callable(clock):
            raise TypeError("clock must be callable")
        self._clock = clock
        self._requests: dict[str, ManagedRequest] = {}
        self._draining = False

    @staticmethod
    def _key(request_generation: RequestGeneration) -> str:
        if not isinstance(request_generation, RequestGeneration):
            raise RuntimeEngineError("request identity must be RequestGeneration")
        return request_generation.digest

    def submit(
        self,
        *,
        bound_program: BoundProgram,
        handlers: OperationHandlerRegistry,
        state: DiffusionRequestState,
        deadline_ns: int | None = None,
        releaser: ResourceReleaser | None = None,
    ) -> ManagedRequest:
        if self._draining:
            raise RuntimeEngineError("engine is draining and rejects new requests")
        key = self._key(state.request_generation)
        if key in self._requests:
            raise RuntimeEngineError("request generation is already registered")
        interpreter = ReferenceInterpreter(bound_program, handlers)
        lifecycle = RequestLifecycle(
            state.request_generation,
            deadline_ns=deadline_ns,
        )
        managed = ManagedRequest(
            state.request_generation,
            lifecycle,
            state,
            interpreter,
            interpreter.create_cursor(state),
            releaser,
        )
        self._requests[key] = managed
        return managed

    def request(self, request_generation: RequestGeneration) -> ManagedRequest:
        try:
            return self._requests[self._key(request_generation)]
        except KeyError as exc:
            raise RuntimeEngineError("request generation is not registered") from exc

    def prepare(
        self,
        request_generation: RequestGeneration,
        *,
        observed_ns: int | None = None,
    ) -> ManagedRequest:
        managed = self.request(request_generation)
        lifecycle = managed.lifecycle
        now = self._clock() if observed_ns is None else observed_ns
        if lifecycle.phase is not RequestPhase.QUEUED:
            raise RuntimeEngineError("prepare requires QUEUED request")
        lifecycle.advance(RequestPhase.PREPARING, observed_ns=now)
        lifecycle.advance(RequestPhase.ADMITTING, observed_ns=now)
        lifecycle.resources.acquire(
            f"admission:{request_generation.digest}",
            ResourceKind.ADMISSION_LEASE,
        )
        lifecycle.advance(RequestPhase.READY, observed_ns=now)
        return managed

    def run_quantum(
        self,
        request_generation: RequestGeneration,
        *,
        max_operations: int | None = None,
        observed_ns: int | None = None,
    ) -> TerminalEvent | None:
        managed = self.request(request_generation)
        lifecycle = managed.lifecycle
        now = self._clock() if observed_ns is None else observed_ns
        if lifecycle.terminal:
            return lifecycle.mailbox.event
        lifecycle.check_deadline(now)
        if lifecycle.abort_token.requested:
            managed.state.request_abort()
        if lifecycle.phase in {
            RequestPhase.ABORTING,
            RequestPhase.FAILING,
            RequestPhase.QUARANTINED,
        }:
            return self._try_cleanup(managed, now)
        if lifecycle.phase is RequestPhase.QUEUED:
            self.prepare(request_generation, observed_ns=now)
        if lifecycle.phase is RequestPhase.READY:
            lifecycle.advance(RequestPhase.RUNNING, observed_ns=now)
        if lifecycle.phase is not RequestPhase.RUNNING:
            raise RuntimeEngineError(f"request cannot run from {lifecycle.phase.value}")
        unsafe_section = f"quantum:{managed.cursor.invocation_count}"
        lifecycle.abort_token.enter_unsafe_section(unsafe_section)
        execution_failed = False
        try:
            managed.cursor = managed.interpreter.execute(
                managed.state,
                cursor=managed.cursor,
                max_operations=max_operations,
            )
        except InterpreterError as exc:
            lifecycle.fail(
                StructuredError(ErrorCode.HANDLER_ERROR, str(exc)),
                observed_ns=now,
            )
            execution_failed = True
        finally:
            lifecycle.abort_token.leave_unsafe_section(unsafe_section)
        now = max(now, lifecycle.last_observed_ns, self._clock())
        if execution_failed:
            return self._try_cleanup(managed, now)

        if (
            lifecycle.abort_token.requested
            or managed.cursor.status is CursorStatus.ABORTED
        ):
            if not lifecycle.abort_token.requested:
                lifecycle.request_abort(
                    AbortReason.INTERNAL,
                    observed_ns=now,
                    detail="reference interpreter observed abort",
                )
            return self._try_cleanup(managed, now)
        if managed.cursor.status is CursorStatus.FAILED:
            lifecycle.fail(
                StructuredError(
                    ErrorCode.HANDLER_ERROR,
                    managed.cursor.error or "reference interpreter failed",
                ),
                observed_ns=now,
            )
            return self._try_cleanup(managed, now)
        if managed.cursor.status is CursorStatus.COMPLETED:
            lifecycle.advance(RequestPhase.DECODING, observed_ns=now)
            lifecycle.advance(RequestPhase.MATERIALIZING, observed_ns=now)
            return lifecycle.cleanup_and_finish(
                observed_ns=now,
                releaser=managed.releaser,
            )
        lifecycle.advance(RequestPhase.READY, observed_ns=now)
        return None

    def abort(
        self,
        request_generation: RequestGeneration,
        *,
        reason: AbortReason = AbortReason.CLIENT,
        detail: str = "",
        observed_ns: int | None = None,
    ) -> TerminalEvent | None:
        managed = self.request(request_generation)
        now = self._clock() if observed_ns is None else observed_ns
        if managed.lifecycle.terminal:
            return managed.lifecycle.mailbox.event
        managed.lifecycle.request_abort(
            reason,
            observed_ns=now,
            detail=detail,
        )
        managed.state.request_abort()
        return self._try_cleanup(managed, now)

    def iterator_closed(
        self,
        request_generation: RequestGeneration,
        *,
        observed_ns: int | None = None,
    ) -> TerminalEvent | None:
        return self.abort(
            request_generation,
            reason=AbortReason.ITERATOR_CLOSED,
            detail="result iterator closed",
            observed_ns=observed_ns,
        )

    def disconnected(
        self,
        request_generation: RequestGeneration,
        *,
        observed_ns: int | None = None,
    ) -> TerminalEvent | None:
        return self.abort(
            request_generation,
            reason=AbortReason.DISCONNECTED,
            detail="client disconnected",
            observed_ns=observed_ns,
        )

    def progress_terminal(
        self,
        request_generation: RequestGeneration,
        *,
        observed_ns: int | None = None,
    ) -> TerminalEvent | None:
        managed = self.request(request_generation)
        now = self._clock() if observed_ns is None else observed_ns
        if managed.lifecycle.terminal:
            return managed.lifecycle.mailbox.event
        return self._try_cleanup(managed, now)

    def _try_cleanup(
        self,
        managed: ManagedRequest,
        observed_ns: int,
    ) -> TerminalEvent | None:
        lifecycle = managed.lifecycle
        if lifecycle.phase is RequestPhase.COMMITTING:
            return None
        if lifecycle.abort_token.requested and not lifecycle.abort_token.can_cleanup:
            return None
        if lifecycle.phase not in {
            RequestPhase.ABORTING,
            RequestPhase.FAILING,
            RequestPhase.QUARANTINED,
            RequestPhase.MATERIALIZING,
        }:
            return None
        return lifecycle.cleanup_and_finish(
            observed_ns=observed_ns,
            releaser=managed.releaser,
        )

    def begin_chunk_commit(
        self,
        request_generation: RequestGeneration,
        *,
        generation: int,
        intent_digest: str,
        observed_ns: int | None = None,
    ) -> CommitAttempt:
        managed = self.request(request_generation)
        now = self._clock() if observed_ns is None else observed_ns
        lifecycle = managed.lifecycle
        if lifecycle.phase is RequestPhase.RUNNING:
            lifecycle.advance(RequestPhase.FINALIZING_CHUNK, observed_ns=now)
        return lifecycle.begin_commit(
            generation,
            intent_digest,
            observed_ns=now,
            expected_revision=lifecycle.revision,
        )

    def resolve_chunk_commit(
        self,
        request_generation: RequestGeneration,
        *,
        token: str,
        resolution: CommitResolution,
        observed_ns: int | None = None,
    ) -> TerminalEvent | None:
        managed = self.request(request_generation)
        now = self._clock() if observed_ns is None else observed_ns
        managed.lifecycle.resolve_commit(token, resolution, observed_ns=now)
        if managed.lifecycle.phase in {
            RequestPhase.ABORTING,
            RequestPhase.FAILING,
            RequestPhase.QUARANTINED,
        }:
            return self._try_cleanup(managed, now)
        return None

    def shutdown(self, *, observed_ns: int | None = None) -> tuple[TerminalEvent, ...]:
        self._draining = True
        now = self._clock() if observed_ns is None else observed_ns
        terminals: list[TerminalEvent] = []
        for managed in tuple(self._requests.values()):
            if managed.lifecycle.terminal:
                continue
            event = self.abort(
                managed.request_generation,
                reason=AbortReason.SHUTDOWN,
                detail="engine shutdown",
                observed_ns=now,
            )
            if event is not None:
                terminals.append(event)
        return tuple(terminals)

    def drain(self, *, observed_ns: int | None = None) -> DrainSnapshot:
        """Progress safe cleanup and report requests waiting on external fences."""

        self._draining = True
        now = self._clock() if observed_ns is None else observed_ns
        terminals: list[TerminalEvent] = []
        pending: list[RequestGeneration] = []
        for managed in tuple(self._requests.values()):
            if not managed.lifecycle.terminal:
                self._try_cleanup(managed, now)
            event = managed.lifecycle.mailbox.event
            if event is None:
                pending.append(managed.request_generation)
            else:
                terminals.append(event)
        return DrainSnapshot(tuple(terminals), tuple(pending))

    def remove(self, request_generation: RequestGeneration) -> TerminalEvent:
        key = self._key(request_generation)
        managed = self.request(request_generation)
        event = managed.lifecycle.mailbox.event
        if event is None:
            raise RuntimeEngineError("cannot remove a non-terminal request")
        del self._requests[key]
        return event


__all__ = (
    "DiffusionLifecycleEngine",
    "DrainSnapshot",
    "ManagedRequest",
    "RuntimeEngineError",
)
