# SPDX-License-Identifier: Apache-2.0
"""Serializable structured cursor for a compiled diffusion program."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from omni_flow_data_flow_v2_native import NativeProgramCursor, NativeCursorError

from ..identity import RequestGeneration, stable_digest
from .state import RNGReservation

_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")


class CursorContractError(ValueError):
    """Raised when a cursor snapshot is incomplete or inconsistent."""


class CursorStatus(str, Enum):
    READY = "ready"
    RUNNING = "running"
    SUSPENDED = "suspended"
    COMPLETED = "completed"
    ABORTED = "aborted"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class CursorFrame:
    """One structured-region activation on the request-local stack."""

    target_id: str
    phase: str = "enter"
    index: int = 0
    iteration: int = 0
    limit: int = 0
    selected: str | None = None

    def __post_init__(self) -> None:
        for field_name in ("target_id", "phase"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value:
                raise CursorContractError(f"cursor {field_name} must be non-empty")
        for field_name in ("index", "iteration", "limit"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise CursorContractError(
                    f"cursor {field_name} must be a non-negative integer"
                )
        if self.selected is not None and not isinstance(self.selected, str):
            raise CursorContractError("cursor selected must be a string")

    def to_dict(self) -> dict[str, object]:
        return {
            "target_id": self.target_id,
            "phase": self.phase,
            "index": self.index,
            "iteration": self.iteration,
            "limit": self.limit,
            "selected": self.selected,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> CursorFrame:
        if not isinstance(value, Mapping):
            raise CursorContractError("cursor frame must be a mapping")
        required = {"target_id", "phase", "index", "iteration", "limit", "selected"}
        if set(value) != required:
            raise CursorContractError("cursor frame fields are invalid")
        return cls(
            target_id=value["target_id"],  # type: ignore[arg-type]
            phase=value["phase"],  # type: ignore[arg-type]
            index=value["index"],  # type: ignore[arg-type]
            iteration=value["iteration"],  # type: ignore[arg-type]
            limit=value["limit"],  # type: ignore[arg-type]
            selected=value["selected"],  # type: ignore[arg-type]
        )


@dataclass(frozen=True, slots=True)
class PendingInvocation:
    """A yielded operation awaiting one success/failure acknowledgement."""

    invocation_id: str
    node_id: str
    op_id: str
    rng_reservations: tuple[RNGReservation, ...] = ()

    def __post_init__(self) -> None:
        for field_name in ("invocation_id", "node_id", "op_id"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value:
                raise CursorContractError(f"pending {field_name} must be non-empty")
        reservations = tuple(self.rng_reservations)
        if not all(isinstance(item, RNGReservation) for item in reservations):
            raise CursorContractError(
                "pending rng_reservations must contain RNGReservation"
            )
        if len({item.stream for item in reservations}) != len(reservations):
            raise CursorContractError("pending RNG streams must be unique")
        object.__setattr__(self, "rng_reservations", reservations)

    def to_dict(self) -> dict[str, object]:
        return {
            "invocation_id": self.invocation_id,
            "node_id": self.node_id,
            "op_id": self.op_id,
            "rng_reservations": [item.to_dict() for item in self.rng_reservations],
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> PendingInvocation:
        if not isinstance(value, Mapping):
            raise CursorContractError("pending invocation must be a mapping")
        required = {"invocation_id", "node_id", "op_id", "rng_reservations"}
        if set(value) != required:
            raise CursorContractError("pending invocation fields are invalid")
        reservations = value["rng_reservations"]
        if isinstance(reservations, (str, bytes, bytearray)) or not isinstance(
            reservations, Sequence
        ):
            raise CursorContractError("rng_reservations must be a sequence")
        return cls(
            invocation_id=value["invocation_id"],  # type: ignore[arg-type]
            node_id=value["node_id"],  # type: ignore[arg-type]
            op_id=value["op_id"],  # type: ignore[arg-type]
            rng_reservations=tuple(
                RNGReservation.from_dict(item)  # type: ignore[arg-type]
                for item in reservations
            ),
        )


class ProgramCursor:
    """DTO facade for a native cursor; snapshots contain no tensor values."""

    def __init__(self, bound_program_digest, request_generation, frames,
                 status=CursorStatus.READY, invocation_count=0, pending=None, error=None):
        if not isinstance(bound_program_digest, str) or not _DIGEST_RE.fullmatch(bound_program_digest):
            raise CursorContractError("bound_program_digest must be a BLAKE2b-256 digest")
        if not isinstance(request_generation, RequestGeneration):
            raise CursorContractError("cursor requires a RequestGeneration")
        if not isinstance(frames, list) or not all(isinstance(item, CursorFrame) for item in frames):
            raise CursorContractError("cursor frames must be a CursorFrame list")
        if isinstance(invocation_count, bool) or not isinstance(invocation_count, int) or invocation_count < 0:
            raise CursorContractError("invocation_count must be non-negative")
        if pending is not None and not isinstance(pending, PendingInvocation):
            raise CursorContractError("cursor pending must be PendingInvocation")
        if error is not None and not isinstance(error, str):
            raise CursorContractError("cursor error must be a string")
        self.bound_program_digest = bound_program_digest
        self.request_generation = request_generation
        self._native = self._call(NativeProgramCursor, [self._frame_row(frame) for frame in frames],
                                 CursorStatus(status).value, invocation_count,
                                 None if pending is None else self._pending_row(pending), error)

    @staticmethod
    def _call(method, *args):
        try:
            return method(*args)
        except NativeCursorError as exc:
            raise CursorContractError(str(exc)) from exc

    @staticmethod
    def _frame_row(frame):
        return frame.target_id, frame.phase, frame.index, frame.iteration, frame.limit, frame.selected

    @staticmethod
    def _pending_row(pending):
        return pending.invocation_id, pending.node_id, pending.op_id, pending

    @property
    def frames(self) -> list[CursorFrame]:
        return [CursorFrame(*row) for row in self._native.frames]

    @property
    def status(self) -> CursorStatus:
        return CursorStatus(self._native.status)

    @property
    def invocation_count(self) -> int:
        return self._native.invocation_count

    @property
    def pending(self) -> PendingInvocation | None:
        return self._native.pending

    @pending.setter
    def pending(self, value: PendingInvocation) -> None:
        if not isinstance(value, PendingInvocation):
            raise CursorContractError("cursor pending must be PendingInvocation")
        self._call(self._native.prepare, *self._pending_row(value))

    @property
    def error(self) -> str | None:
        return self._native.error

    @classmethod
    def create(
        cls,
        *,
        bound_program_digest: str,
        request_generation: RequestGeneration,
        root_target_id: str,
    ) -> ProgramCursor:
        return cls(
            bound_program_digest,
            request_generation,
            [CursorFrame(root_target_id)],
        )

    @property
    def digest(self) -> str:
        return stable_digest("diffusion-v2/program-cursor", self.to_dict())

    @property
    def terminal(self) -> bool:
        return self._native.terminal

    def replace_top(self, frame: CursorFrame) -> None:
        if not isinstance(frame, CursorFrame):
            raise CursorContractError("cursor frame must be CursorFrame")
        self._call(self._native.replace_top, self._frame_row(frame))

    def push(self, target_id: str) -> None:
        frame = CursorFrame(target_id)
        self._call(self._native.push, frame.target_id)

    def pop(self) -> CursorFrame:
        return CursorFrame(*self._call(self._native.pop))

    def suspend(self) -> None:
        self._call(self._native.suspend)

    def resume(self) -> None:
        self._call(self._native.resume)

    def complete_pending(self, invocation_id: str, *, terminal: CursorStatus | None = None) -> None:
        self._call(self._native.complete, invocation_id, None if terminal is None else CursorStatus(terminal).value)

    def fail(self, error: str) -> None:
        if not isinstance(error, str) or not error:
            raise CursorContractError("cursor failure requires an error")
        self._call(self._native.fail, error)

    def to_dict(self) -> dict[str, object]:
        return {
            "bound_program_digest": self.bound_program_digest,
            "request_generation": self.request_generation.to_dict(),
            "frames": [item.to_dict() for item in self.frames],
            "status": self.status.value,
            "invocation_count": self.invocation_count,
            "pending": None if self.pending is None else self.pending.to_dict(),
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> ProgramCursor:
        if not isinstance(value, Mapping):
            raise CursorContractError("program cursor must be a mapping")
        required = {
            "bound_program_digest",
            "request_generation",
            "frames",
            "status",
            "invocation_count",
            "pending",
            "error",
        }
        if set(value) != required:
            raise CursorContractError("program cursor fields are invalid")
        raw_frames = value["frames"]
        if isinstance(raw_frames, (str, bytes, bytearray)) or not isinstance(
            raw_frames, Sequence
        ):
            raise CursorContractError("cursor frames must be a sequence")
        pending = value["pending"]
        return cls(
            bound_program_digest=value["bound_program_digest"],  # type: ignore[arg-type]
            request_generation=RequestGeneration.from_dict(
                value["request_generation"]  # type: ignore[arg-type]
            ),
            frames=[CursorFrame.from_dict(item) for item in raw_frames],  # type: ignore[arg-type]
            status=value["status"],  # type: ignore[arg-type]
            invocation_count=value["invocation_count"],  # type: ignore[arg-type]
            pending=(
                None if pending is None else PendingInvocation.from_dict(pending)  # type: ignore[arg-type]
            ),
            error=value["error"],  # type: ignore[arg-type]
        )


__all__ = (
    "CursorContractError",
    "CursorFrame",
    "CursorStatus",
    "PendingInvocation",
    "ProgramCursor",
)
