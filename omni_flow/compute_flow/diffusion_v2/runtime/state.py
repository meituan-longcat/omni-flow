# SPDX-License-Identifier: Apache-2.0
"""Request-local state and deterministic RNG for the reference runtime."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum

from ..artifacts import ArtifactSpec
from ..identity import BatchRowKey, FrozenParams, RequestGeneration, stable_digest


class RuntimeStateError(ValueError):
    """Raised when request-local runtime state violates its contract."""


def _artifact_schema(spec: ArtifactSpec) -> tuple[object, ...]:
    return (
        spec.kind,
        spec.shape,
        spec.dtype,
        spec.layout,
        spec.metadata,
    )


def artifact_specs_compatible(left: ArtifactSpec, right: ArtifactSpec) -> bool:
    """Return whether two differently named ports have the same value ABI."""

    return _artifact_schema(left) == _artifact_schema(right)


@dataclass(frozen=True, slots=True)
class ArtifactValue:
    """An opaque runtime value paired with its validated logical schema."""

    spec: ArtifactSpec
    value: object

    def __post_init__(self) -> None:
        if not isinstance(self.spec, ArtifactSpec):
            raise RuntimeStateError("artifact value requires an ArtifactSpec")


@dataclass(frozen=True, slots=True)
class RNGReservation:
    """Retry-stable named RNG values not committed until an op succeeds."""

    stream: str
    start_counter: int
    values: tuple[int, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.stream, str) or not self.stream:
            raise RuntimeStateError("RNG reservation stream must be non-empty")
        if (
            isinstance(self.start_counter, bool)
            or not isinstance(self.start_counter, int)
            or self.start_counter < 0
        ):
            raise RuntimeStateError("RNG reservation counter must be non-negative")
        values = tuple(self.values)
        if not all(
            isinstance(value, int) and not isinstance(value, bool) and value >= 0
            for value in values
        ):
            raise RuntimeStateError("RNG reservation values must be unsigned integers")
        object.__setattr__(self, "values", values)

    @property
    def count(self) -> int:
        return len(self.values)

    def to_dict(self) -> dict[str, object]:
        return {
            "stream": self.stream,
            "start_counter": self.start_counter,
            "values": list(self.values),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> RNGReservation:
        if not isinstance(value, Mapping):
            raise RuntimeStateError("RNG reservation must be a mapping")
        required = {"stream", "start_counter", "values"}
        if set(value) != required:
            raise RuntimeStateError("RNG reservation fields are invalid")
        raw_values = value["values"]
        if isinstance(raw_values, (str, bytes, bytearray)) or not isinstance(
            raw_values, Sequence
        ):
            raise RuntimeStateError("RNG reservation values must be a sequence")
        return cls(
            stream=value["stream"],  # type: ignore[arg-type]
            start_counter=value["start_counter"],  # type: ignore[arg-type]
            values=tuple(raw_values),  # type: ignore[arg-type]
        )


@dataclass(slots=True)
class NamedRNGState:
    """Counter-based RNG keyed by request generation and logical stream name."""

    request_generation: RequestGeneration
    base_seed: int
    _counters: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.request_generation, RequestGeneration):
            raise RuntimeStateError("RNG requires a RequestGeneration")
        if (
            isinstance(self.base_seed, bool)
            or not isinstance(self.base_seed, int)
            or self.base_seed < 0
        ):
            raise RuntimeStateError("base_seed must be a non-negative integer")
        if not isinstance(self._counters, dict):
            raise RuntimeStateError("RNG counters must be a dictionary")
        for stream, counter in self._counters.items():
            self._validate_stream(stream)
            if isinstance(counter, bool) or not isinstance(counter, int) or counter < 0:
                raise RuntimeStateError("RNG counters must be non-negative integers")

    @staticmethod
    def _validate_stream(stream: object) -> str:
        if not isinstance(stream, str) or not stream or len(stream) > 160:
            raise RuntimeStateError("RNG stream must be a non-empty bounded string")
        return stream

    def counter(self, stream: str) -> int:
        return self._counters.get(self._validate_stream(stream), 0)

    def reserve(self, stream: str, count: int) -> RNGReservation:
        stream = self._validate_stream(stream)
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise RuntimeStateError("RNG reservation count must be non-negative")
        start = self.counter(stream)
        values = tuple(
            int(
                stable_digest(
                    "diffusion-v2/rng-value",
                    self.request_generation,
                    self.base_seed,
                    stream,
                    start + offset,
                )[:16],
                16,
            )
            for offset in range(count)
        )
        return RNGReservation(stream, start, values)

    def commit(self, reservations: Sequence[RNGReservation]) -> None:
        if isinstance(reservations, (str, bytes, bytearray)) or not isinstance(
            reservations, Sequence
        ):
            raise RuntimeStateError("RNG reservations must be a sequence")
        reservations = tuple(reservations)
        if not all(isinstance(item, RNGReservation) for item in reservations):
            raise RuntimeStateError("RNG commit requires RNGReservation entries")
        if len({item.stream for item in reservations}) != len(reservations):
            raise RuntimeStateError("an RNG commit may reserve each stream only once")
        for reservation in reservations:
            if self.counter(reservation.stream) != reservation.start_counter:
                raise RuntimeStateError(
                    f"stale RNG reservation for stream {reservation.stream!r}"
                )
        for reservation in reservations:
            self._counters[reservation.stream] = (
                reservation.start_counter + reservation.count
            )

    def snapshot(self) -> dict[str, object]:
        return {
            "request_generation": self.request_generation.to_dict(),
            "base_seed": self.base_seed,
            "counters": dict(sorted(self._counters.items())),
        }

    @classmethod
    def from_snapshot(cls, value: Mapping[str, object]) -> NamedRNGState:
        if not isinstance(value, Mapping):
            raise RuntimeStateError("RNG snapshot must be a mapping")
        required = {"request_generation", "base_seed", "counters"}
        if set(value) != required:
            raise RuntimeStateError("RNG snapshot fields are invalid")
        counters = value["counters"]
        if not isinstance(counters, Mapping) or not all(
            isinstance(key, str) for key in counters
        ):
            raise RuntimeStateError("RNG snapshot counters must be a mapping")
        return cls(
            RequestGeneration.from_dict(
                value["request_generation"]  # type: ignore[arg-type]
            ),
            value["base_seed"],  # type: ignore[arg-type]
            dict(counters),  # type: ignore[arg-type]
        )


class TerminalDisposition(str, Enum):
    COMPLETED = "completed"
    ABORTED = "aborted"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class RuntimeTraceEvent:
    sequence: int
    kind: str
    region_id: str | None = None
    op_id: str | None = None
    details: FrozenParams = field(default_factory=FrozenParams)

    def __post_init__(self) -> None:
        if isinstance(self.sequence, bool) or not isinstance(self.sequence, int):
            raise RuntimeStateError("trace sequence must be an integer")
        if self.sequence < 0:
            raise RuntimeStateError("trace sequence must be non-negative")
        if not isinstance(self.kind, str) or not self.kind:
            raise RuntimeStateError("trace kind must be non-empty")
        if self.region_id is not None and not isinstance(self.region_id, str):
            raise RuntimeStateError("trace region_id must be a string")
        if self.op_id is not None and not isinstance(self.op_id, str):
            raise RuntimeStateError("trace op_id must be a string")
        if not isinstance(self.details, FrozenParams):
            object.__setattr__(self, "details", FrozenParams(self.details))


@dataclass(slots=True)
class _TransactionState:
    name: str
    write_observed: bool = False


@dataclass(slots=True)
class DiffusionRequestState:
    """All mutable execution data owned by exactly one request generation."""

    request_generation: RequestGeneration
    initial_artifacts: tuple[ArtifactValue, ...]
    parameters: FrozenParams = field(default_factory=FrozenParams)
    base_seed: int = 0
    physical_rows: int = 1
    artifacts: dict[str, ArtifactValue] = field(init=False, default_factory=dict)
    rng: NamedRNGState = field(init=False)
    trace: list[RuntimeTraceEvent] = field(init=False, default_factory=list)
    solver_state: dict[str, object] = field(init=False, default_factory=dict)
    cache_state: dict[str, object] = field(init=False, default_factory=dict)
    region_state: dict[str, object] = field(init=False, default_factory=dict)
    abort_requested: bool = field(init=False, default=False)
    terminal: TerminalDisposition | None = field(init=False, default=None)
    error: str | None = field(init=False, default=None)
    _transactions: list[_TransactionState] = field(init=False, default_factory=list)

    def __post_init__(self) -> None:
        if not isinstance(self.request_generation, RequestGeneration):
            raise RuntimeStateError("state requires a RequestGeneration")
        initial = tuple(self.initial_artifacts)
        if not all(isinstance(item, ArtifactValue) for item in initial):
            raise RuntimeStateError("initial_artifacts must contain ArtifactValue")
        if len({item.spec.name for item in initial}) != len(initial):
            raise RuntimeStateError("initial_artifacts contains duplicate names")
        object.__setattr__(self, "initial_artifacts", initial)
        if not isinstance(self.parameters, FrozenParams):
            object.__setattr__(self, "parameters", FrozenParams(self.parameters))
        if (
            isinstance(self.physical_rows, bool)
            or not isinstance(self.physical_rows, int)
            or self.physical_rows <= 0
        ):
            raise RuntimeStateError("physical_rows must be positive")
        self.artifacts.update({item.spec.name: item for item in initial})
        self.rng = NamedRNGState(self.request_generation, self.base_seed)

    def artifact(self, name: str) -> ArtifactValue:
        try:
            return self.artifacts[name]
        except KeyError as exc:
            raise RuntimeStateError(f"artifact is not bound: {name}") from exc

    def bind(
        self,
        spec: ArtifactSpec,
        value: object,
        *,
        replace_existing: bool,
    ) -> ArtifactValue:
        if not isinstance(spec, ArtifactSpec):
            raise RuntimeStateError("bind requires an ArtifactSpec")
        if spec.name in self.artifacts and not replace_existing:
            raise RuntimeStateError(f"artifact is already bound: {spec.name}")
        if isinstance(value, ArtifactValue):
            if not artifact_specs_compatible(spec, value.spec):
                raise RuntimeStateError(
                    f"artifact value schema mismatch for {spec.name}"
                )
            bound = ArtifactValue(spec, value.value)
        else:
            bound = ArtifactValue(spec, value)
        self.artifacts[spec.name] = bound
        return bound

    def remove_artifacts(self, names: Sequence[str]) -> None:
        for name in names:
            self.artifacts.pop(name, None)

    def lookup(self, path: str) -> object:
        if not isinstance(path, str) or not path:
            raise RuntimeStateError("lookup path must be non-empty")
        value: object = self.parameters.to_dict()
        for segment in path.split("."):
            if not isinstance(value, Mapping) or segment not in value:
                raise RuntimeStateError(f"runtime parameter is not bound: {path}")
            value = value[segment]
        return value

    def append_trace(
        self,
        kind: str,
        *,
        region_id: str | None = None,
        op_id: str | None = None,
        details: Mapping[str, object] | FrozenParams | None = None,
    ) -> RuntimeTraceEvent:
        frozen = details if isinstance(details, FrozenParams) else FrozenParams(details)
        event = RuntimeTraceEvent(len(self.trace), kind, region_id, op_id, frozen)
        self.trace.append(event)
        return event

    def initialize_solver_row(self, row_key: BatchRowKey, value: object) -> None:
        self._validate_solver_row(row_key, value)
        if row_key.request_generation != self.request_generation:
            raise RuntimeStateError("solver row belongs to a different request")
        if value.step_index != 0:  # type: ignore[attr-defined]
            raise RuntimeStateError("initial solver row must start at step_index=0")
        key = row_key.digest
        if key in self.solver_state:
            raise RuntimeStateError("solver row is already initialized")
        self.solver_state[key] = value

    def advance_solver_row(self, row_key: BatchRowKey, value: object) -> None:
        self._validate_solver_row(row_key, value)
        key = row_key.digest
        try:
            previous = self.solver_state[key]
        except KeyError as exc:
            raise RuntimeStateError("solver row is not initialized") from exc
        if previous.schedule_digest != value.schedule_digest:  # type: ignore[attr-defined]
            raise RuntimeStateError("solver schedule identity changed during execution")
        if value.step_index != previous.step_index + 1:  # type: ignore[attr-defined]
            raise RuntimeStateError("solver row step_index must advance exactly once")
        self.solver_state[key] = value

    def solver_row(self, row_key: BatchRowKey) -> object:
        if not isinstance(row_key, BatchRowKey):
            raise RuntimeStateError("solver row key must be BatchRowKey")
        try:
            return self.solver_state[row_key.digest]
        except KeyError as exc:
            raise RuntimeStateError("solver row is not initialized") from exc

    @staticmethod
    def _validate_solver_row(row_key: BatchRowKey, value: object) -> None:
        if not isinstance(row_key, BatchRowKey):
            raise RuntimeStateError("solver row key must be BatchRowKey")
        if getattr(value, "row_key", None) != row_key:
            raise RuntimeStateError("solver state row identity mismatch")
        schedule_digest = getattr(value, "schedule_digest", None)
        if not isinstance(schedule_digest, str) or not schedule_digest:
            raise RuntimeStateError("solver state schedule identity is invalid")
        step_index = getattr(value, "step_index", None)
        if isinstance(step_index, bool) or not isinstance(step_index, int):
            raise RuntimeStateError("solver state step_index is invalid")

    def request_abort(self) -> None:
        if self.terminal is None:
            self.abort_requested = True

    def begin_transaction(self, name: str) -> None:
        if self._transactions:
            raise RuntimeStateError("nested runtime transactions are not supported")
        self._transactions.append(_TransactionState(name))

    def note_transaction_write(self) -> None:
        if not self._transactions:
            raise RuntimeStateError("cache/history write has no active transaction")
        self._transactions[-1].write_observed = True

    def commit_transaction(self) -> None:
        if not self._transactions:
            raise RuntimeStateError("commit has no active transaction")
        transaction = self._transactions[-1]
        if not transaction.write_observed:
            raise RuntimeStateError("transaction commit has no observed write")
        self._transactions.pop()

    def rollback_transactions(self) -> None:
        self._transactions.clear()

    @property
    def transaction_depth(self) -> int:
        return len(self._transactions)

    def mark_terminal(
        self,
        disposition: TerminalDisposition,
        *,
        error: str | None = None,
    ) -> None:
        if self.terminal is not None:
            raise RuntimeStateError("request already has a terminal disposition")
        if not isinstance(disposition, TerminalDisposition):
            disposition = TerminalDisposition(disposition)
        if disposition is TerminalDisposition.FAILED and not error:
            raise RuntimeStateError("failed terminal requires an error")
        if disposition is not TerminalDisposition.FAILED and error is not None:
            raise RuntimeStateError("only failed terminal may carry an error")
        self.terminal = disposition
        self.error = error


__all__ = (
    "ArtifactValue",
    "DiffusionRequestState",
    "NamedRNGState",
    "RNGReservation",
    "RuntimeStateError",
    "RuntimeTraceEvent",
    "TerminalDisposition",
    "artifact_specs_compatible",
)
