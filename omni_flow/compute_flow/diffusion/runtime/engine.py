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
from omni_flow_data_flow_v2_native import NativeOwnedValues, NativeOwnedValuesError

from ..events import ErrorCode, StructuredError, TerminalEvent
from ..identity import FrozenParams, RequestGeneration
from ..program.compiler import BoundProgram
from ..program.interpreter import (
    InterpreterError,
    OperationHandlerRegistry,
    ReferenceInterpreter,
)
from .abort import AbortReason
from .cursor import ProgramCursor
from .lifecycle import (
    CommitAttempt,
    CommitResolution,
    RequestLifecycle,
    RequestPhase,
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

    @classmethod
    def create(cls, *, bound_program, handlers, state, deadline_ns=None, releaser=None):
        """Bind one request's original owners without registering another index."""
        interpreter = ReferenceInterpreter(bound_program, handlers)
        return cls(state.request_generation,
                   RequestLifecycle(state.request_generation, deadline_ns=deadline_ns),
                   state, interpreter, interpreter.create_cursor(state), releaser)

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
        self._native = NativeOwnedValues()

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
        if self._native.draining:
            raise RuntimeEngineError("engine is draining and rejects new requests")
        key = self._key(state.request_generation)
        if self._native.contains(key):
            raise RuntimeEngineError("request generation is already registered")
        managed = ManagedRequest.create(bound_program=bound_program, handlers=handlers,
            state=state, deadline_ns=deadline_ns, releaser=releaser)
        try:
            self._native.insert(key, key, managed)
        except NativeOwnedValuesError as exc:
            raise RuntimeEngineError(str(exc)) from exc
        return managed

    def request(self, request_generation: RequestGeneration) -> ManagedRequest:
        managed = self._native.get(self._key(request_generation))
        if managed is None:
            raise RuntimeEngineError("request generation is not registered")
        return managed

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
        lifecycle.prepare(observed_ns=now)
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
        disposition, unsafe_section = lifecycle._call(
            lifecycle._native.begin_quantum, managed.state._native, managed.cursor._native, now,
            f"admission:{request_generation.digest}", FrozenParams(),
        )
        if disposition == "terminal":
            return lifecycle.mailbox.event
        if disposition == "cleanup":
            return self._try_cleanup(managed, now)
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
                observed_ns=max(now, lifecycle.last_observed_ns, self._clock()),
            )
            execution_failed = True
        finally:
            lifecycle.abort_token.leave_unsafe_section(unsafe_section)
        now = max(now, lifecycle.last_observed_ns, self._clock())
        if lifecycle._call(
            lifecycle._native.finish_quantum,
            managed.cursor._native, execution_failed, now,
        ):
            return lifecycle.cleanup_and_finish(
                observed_ns=now,
                releaser=managed.releaser,
            )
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
        return managed.lifecycle.progress_terminal(
            managed.state, observed_ns=now, releaser=managed.releaser,
            abort=(AbortReason(reason).value, detail))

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
        return self._try_cleanup(managed, now)

    def _try_cleanup(
        self,
        managed: ManagedRequest,
        observed_ns: int,
    ) -> TerminalEvent | None:
        return managed.lifecycle.progress_terminal(
            managed.state, observed_ns=observed_ns, releaser=managed.releaser)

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
        self._native.begin_drain()
        now = self._clock() if observed_ns is None else observed_ns
        terminals: list[TerminalEvent] = []
        for managed in self._native.values():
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

        self._native.begin_drain()
        now = self._clock() if observed_ns is None else observed_ns
        terminals: list[TerminalEvent] = []
        pending: list[RequestGeneration] = []
        for managed in self._native.values():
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
        # Removal follows terminal physical drain. Observers may still retain
        # ManagedRequest/stream frames: retire obsolete business payloads here
        # so those observers do not keep MM-backed input views alive. The
        # existing lifecycle and transport remain the admission/fence owners.
        managed.state._native.retire_projection(managed.state)
        self._native.remove(key)
        return event


__all__ = (
    "DiffusionLifecycleEngine",
    "DrainSnapshot",
    "ManagedRequest",
    "RuntimeEngineError",
)
