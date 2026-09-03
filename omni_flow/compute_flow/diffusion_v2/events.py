# SPDX-License-Identifier: Apache-2.0
"""Structured lifecycle and terminal events for diffusion V2."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from threading import Lock

from .identity import FrozenParams, RequestGeneration, stable_digest


class EventContractError(ValueError):
    """Raised when an event or mailbox violates exactly-once semantics."""


class LifecycleEventKind(str, Enum):
    STATE_CHANGED = "state_changed"
    ABORT_REQUESTED = "abort_requested"
    DEADLINE_EXPIRED = "deadline_expired"
    COLLECTIVE_CONVERGED = "collective_converged"
    COMMIT_STARTED = "commit_started"
    COMMIT_RESOLVED = "commit_resolved"
    RESOURCE_RELEASED = "resource_released"
    RESOURCE_QUARANTINED = "resource_quarantined"
    RESULT_READY = "result_ready"
    TERMINAL = "terminal"


class TerminalKind(str, Enum):
    FINISHED = "finished"
    ABORTED = "aborted"
    FAILED = "failed"


class ErrorCode(str, Enum):
    INVALID_REQUEST = "invalid_request"
    DEADLINE_EXCEEDED = "deadline_exceeded"
    ABORTED = "aborted"
    HANDLER_ERROR = "handler_error"
    COMMIT_CONFLICT = "commit_conflict"
    COMPLETION_UNKNOWN = "completion_unknown"
    RESOURCE_CLEANUP_FAILED = "resource_cleanup_failed"
    SHUTDOWN = "shutdown"
    INTERNAL = "internal"


@dataclass(frozen=True, slots=True)
class StructuredError:
    code: ErrorCode
    message: str
    retryable: bool = False
    details: FrozenParams = field(default_factory=FrozenParams)

    def __post_init__(self) -> None:
        if not isinstance(self.code, ErrorCode):
            object.__setattr__(self, "code", ErrorCode(self.code))
        if not isinstance(self.message, str) or not self.message:
            raise EventContractError("structured error message must be non-empty")
        if not isinstance(self.retryable, bool):
            raise EventContractError("structured error retryable must be a bool")
        if not isinstance(self.details, FrozenParams):
            object.__setattr__(self, "details", FrozenParams(self.details))

    def to_dict(self) -> dict[str, object]:
        return {
            "code": self.code.value,
            "message": self.message,
            "retryable": self.retryable,
            "details": self.details.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> StructuredError:
        if not isinstance(value, Mapping):
            raise EventContractError("structured error must be a mapping")
        allowed = {"code", "message", "retryable", "details"}
        required = {"code", "message"}
        if not required.issubset(value) or set(value) - allowed:
            raise EventContractError("structured error fields are invalid")
        return cls(
            code=value["code"],  # type: ignore[arg-type]
            message=value["message"],  # type: ignore[arg-type]
            retryable=value.get("retryable", False),  # type: ignore[arg-type]
            details=FrozenParams(value.get("details", {})),  # type: ignore[arg-type]
        )


@dataclass(frozen=True, slots=True)
class LifecycleEvent:
    request_generation: RequestGeneration
    sequence: int
    kind: LifecycleEventKind
    phase: str
    observed_ns: int
    details: FrozenParams = field(default_factory=FrozenParams)

    def __post_init__(self) -> None:
        if not isinstance(self.request_generation, RequestGeneration):
            raise EventContractError("lifecycle event requires RequestGeneration")
        for name in ("sequence", "observed_ns"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise EventContractError(f"{name} must be non-negative")
        if not isinstance(self.kind, LifecycleEventKind):
            object.__setattr__(self, "kind", LifecycleEventKind(self.kind))
        if not isinstance(self.phase, str) or not self.phase:
            raise EventContractError("event phase must be non-empty")
        if not isinstance(self.details, FrozenParams):
            object.__setattr__(self, "details", FrozenParams(self.details))

    @property
    def event_id(self) -> str:
        return stable_digest(
            "diffusion-v2/lifecycle-event",
            self.request_generation,
            self.sequence,
            self.kind,
            self.phase,
            self.details,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "request_generation": self.request_generation.to_dict(),
            "sequence": self.sequence,
            "kind": self.kind.value,
            "phase": self.phase,
            "observed_ns": self.observed_ns,
            "details": self.details.to_dict(),
            "event_id": self.event_id,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> LifecycleEvent:
        if not isinstance(value, Mapping):
            raise EventContractError("lifecycle event must be a mapping")
        required = {
            "request_generation",
            "sequence",
            "kind",
            "phase",
            "observed_ns",
            "details",
            "event_id",
        }
        if set(value) != required:
            raise EventContractError("lifecycle event fields are invalid")
        event = cls(
            RequestGeneration.from_dict(
                value["request_generation"]  # type: ignore[arg-type]
            ),
            value["sequence"],  # type: ignore[arg-type]
            value["kind"],  # type: ignore[arg-type]
            value["phase"],  # type: ignore[arg-type]
            value["observed_ns"],  # type: ignore[arg-type]
            FrozenParams(value["details"]),  # type: ignore[arg-type]
        )
        if value["event_id"] != event.event_id:
            raise EventContractError("lifecycle event_id does not match payload")
        return event


@dataclass(frozen=True, slots=True)
class TerminalEvent:
    request_generation: RequestGeneration
    sequence: int
    kind: TerminalKind
    final_phase: str
    observed_ns: int
    cleanup_released: tuple[str, ...] = ()
    cleanup_quarantined: tuple[str, ...] = ()
    transferred_outputs: tuple[str, ...] = ()
    error: StructuredError | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.request_generation, RequestGeneration):
            raise EventContractError("terminal event requires RequestGeneration")
        for name in ("sequence", "observed_ns"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise EventContractError(f"{name} must be non-negative")
        if not isinstance(self.kind, TerminalKind):
            object.__setattr__(self, "kind", TerminalKind(self.kind))
        if not isinstance(self.final_phase, str) or not self.final_phase:
            raise EventContractError("terminal final_phase must be non-empty")
        for name in (
            "cleanup_released",
            "cleanup_quarantined",
            "transferred_outputs",
        ):
            values = tuple(getattr(self, name))
            if not all(isinstance(item, str) and item for item in values):
                raise EventContractError(f"terminal {name} must contain strings")
            if len(set(values)) != len(values):
                raise EventContractError(f"terminal {name} contains duplicates")
            object.__setattr__(self, name, tuple(sorted(values)))
        if self.kind is TerminalKind.FAILED and self.error is None:
            raise EventContractError("failed terminal requires StructuredError")
        if self.kind is not TerminalKind.FAILED and self.error is not None:
            raise EventContractError("only failed terminal may carry error")
        expected_phase = {
            TerminalKind.FINISHED: "finished",
            TerminalKind.ABORTED: "aborted",
            TerminalKind.FAILED: "failed",
        }[self.kind]
        if self.final_phase != expected_phase:
            raise EventContractError(
                f"terminal {self.kind.value} requires final_phase={expected_phase!r}"
            )

    @property
    def event_id(self) -> str:
        return stable_digest(
            "diffusion-v2/terminal-event",
            self.request_generation,
            self.sequence,
            self.kind,
            self.final_phase,
            self.cleanup_released,
            self.cleanup_quarantined,
            self.transferred_outputs,
            self.error,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "request_generation": self.request_generation.to_dict(),
            "sequence": self.sequence,
            "kind": self.kind.value,
            "final_phase": self.final_phase,
            "observed_ns": self.observed_ns,
            "cleanup_released": list(self.cleanup_released),
            "cleanup_quarantined": list(self.cleanup_quarantined),
            "transferred_outputs": list(self.transferred_outputs),
            "error": None if self.error is None else self.error.to_dict(),
            "event_id": self.event_id,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> TerminalEvent:
        if not isinstance(value, Mapping):
            raise EventContractError("terminal event must be a mapping")
        required = {
            "request_generation",
            "sequence",
            "kind",
            "final_phase",
            "observed_ns",
            "cleanup_released",
            "cleanup_quarantined",
            "transferred_outputs",
            "error",
            "event_id",
        }
        if set(value) != required:
            raise EventContractError("terminal event fields are invalid")
        error = value["error"]
        event = cls(
            RequestGeneration.from_dict(
                value["request_generation"]  # type: ignore[arg-type]
            ),
            value["sequence"],  # type: ignore[arg-type]
            value["kind"],  # type: ignore[arg-type]
            value["final_phase"],  # type: ignore[arg-type]
            value["observed_ns"],  # type: ignore[arg-type]
            tuple(value["cleanup_released"]),  # type: ignore[arg-type]
            tuple(value["cleanup_quarantined"]),  # type: ignore[arg-type]
            tuple(value["transferred_outputs"]),  # type: ignore[arg-type]
            (
                None if error is None else StructuredError.from_dict(error)  # type: ignore[arg-type]
            ),
        )
        if value["event_id"] != event.event_id:
            raise EventContractError("terminal event_id does not match payload")
        return event


class TerminalMailbox:
    """One-slot control mailbox independent from any bounded data queue."""

    def __init__(self, request_generation: RequestGeneration) -> None:
        if not isinstance(request_generation, RequestGeneration):
            raise EventContractError("mailbox requires RequestGeneration")
        self._request_generation = request_generation
        self._event: TerminalEvent | None = None
        self._lock = Lock()

    @property
    def event(self) -> TerminalEvent | None:
        with self._lock:
            return self._event

    def publish(self, event: TerminalEvent) -> None:
        if not isinstance(event, TerminalEvent):
            raise EventContractError("mailbox only accepts TerminalEvent")
        with self._lock:
            if event.request_generation != self._request_generation:
                raise EventContractError(
                    "terminal event belongs to a different request"
                )
            if self._event is not None:
                raise EventContractError("terminal mailbox already contains an event")
            self._event = event


__all__ = (
    "ErrorCode",
    "EventContractError",
    "LifecycleEvent",
    "LifecycleEventKind",
    "StructuredError",
    "TerminalEvent",
    "TerminalKind",
    "TerminalMailbox",
)
