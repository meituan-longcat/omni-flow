# SPDX-License-Identifier: Apache-2.0
"""Request-local state and deterministic RNG for the reference runtime."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from omni_flow_data_flow_v2_native import NativeExecutionState, NativeExecutionStateError, NativeNamedCounters
from omni_flow.compute_flow.diffusion.runtime.native_values import NativeValueMap

from ..artifacts import ArtifactSpec
from ..identity import BatchRowKey, FrozenParams, RequestGeneration
from ..identity import _identity_codec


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


class NamedRNGState:
    """Numerical RNG projection with native named counter ownership."""

    def __init__(self, request_generation, base_seed, _counters=None):
        if not isinstance(request_generation, RequestGeneration):
            raise RuntimeStateError("RNG requires a RequestGeneration")
        if isinstance(base_seed, bool) or not isinstance(base_seed, int) or base_seed < 0:
            raise RuntimeStateError("base_seed must be a non-negative integer")
        counters = {} if _counters is None else _counters
        if not isinstance(counters, dict):
            raise RuntimeStateError("RNG counters must be a dictionary")
        for stream, counter in counters.items():
            self._validate_stream(stream)
            if isinstance(counter, bool) or not isinstance(counter, int) or counter < 0:
                raise RuntimeStateError("RNG counters must be non-negative integers")
        self.request_generation = request_generation
        self.base_seed = base_seed
        self._native = NativeNamedCounters(counters)

    @staticmethod
    def _validate_stream(stream: object) -> str:
        if not isinstance(stream, str) or not stream or len(stream) > 160:
            raise RuntimeStateError("RNG stream must be a non-empty bounded string")
        return stream

    def counter(self, stream: str) -> int:
        return self._native.counter(self._validate_stream(stream))

    def reserve(self, stream: str, count: int) -> RNGReservation:
        stream = self._validate_stream(stream)
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise RuntimeStateError("RNG reservation count must be non-negative")
        try:
            start, values = self._native.reserve(
                _identity_codec, self.request_generation, self.base_seed, stream, count
            )
        except NativeExecutionStateError as error:
            raise RuntimeStateError(str(error)) from error
        return RNGReservation(stream, start, tuple(values))

    def commit(self, reservations: Sequence[RNGReservation]) -> None:
        if isinstance(reservations, (str, bytes, bytearray)) or not isinstance(
            reservations, Sequence
        ):
            raise RuntimeStateError("RNG reservations must be a sequence")
        reservations = tuple(reservations)
        if not all(isinstance(item, RNGReservation) for item in reservations):
            raise RuntimeStateError("RNG commit requires RNGReservation entries")
        try:
            self._native.commit([(item.stream, item.start_counter, item.count) for item in reservations])
        except NativeExecutionStateError as exc:
            raise RuntimeStateError(str(exc)) from exc

    def snapshot(self) -> dict[str, object]:
        return {
            "request_generation": self.request_generation.to_dict(),
            "base_seed": self.base_seed,
            "counters": self._native.snapshot(),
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
class DiffusionRequestState:
    """All mutable execution data owned by exactly one request generation."""

    request_generation: RequestGeneration
    initial_artifacts: tuple[ArtifactValue, ...]
    parameters: FrozenParams = field(default_factory=FrozenParams)
    base_seed: int = 0
    physical_rows: int = 1
    artifacts: NativeValueMap = field(init=False, default_factory=NativeValueMap)
    rng: NamedRNGState = field(init=False)
    solver_state: NativeValueMap = field(init=False, default_factory=NativeValueMap)
    cache_state: NativeValueMap = field(init=False, default_factory=NativeValueMap)
    region_state: NativeValueMap = field(init=False, default_factory=NativeValueMap)
    _native: object = field(init=False, repr=False)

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
        self._native = NativeExecutionState()

    @staticmethod
    def _call(method, *args):
        try:
            return method(*args)
        except NativeExecutionStateError as exc:
            raise RuntimeStateError(str(exc)) from exc

    @property
    def abort_requested(self) -> bool:
        return self._native.abort_requested

    @property
    def terminal(self) -> TerminalDisposition | None:
        value = self._native.terminal
        return None if value is None else TerminalDisposition(value)

    @property
    def error(self) -> str | None:
        return self._native.error

    @property
    def trace(self) -> list[RuntimeTraceEvent]:
        return [RuntimeTraceEvent(*row) for row in self._native.traces]

    def artifact(self, name: str) -> ArtifactValue:
        try:
            return self.artifacts[name]
        except KeyError as exc:
            raise RuntimeStateError(f"artifact is not bound: {name}") from exc

    def system_operation(self, kind: str, operation_id: str) -> str | None:
        return self._call(self._native.system_operation, kind, operation_id, FrozenParams())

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
        self.artifacts.discard_many(names)

    def bind_many(self, values, *, replace_existing: bool, remove=()) -> None:
        """Project validated DTOs into one atomic native artifact handoff."""
        from omni_flow_data_flow_v2_native import NativeOwnedValuesError
        projected = []
        for spec, value in values:
            if not isinstance(spec, ArtifactSpec):
                raise RuntimeStateError("bind requires an ArtifactSpec")
            if isinstance(value, ArtifactValue):
                if not artifact_specs_compatible(spec, value.spec):
                    raise RuntimeStateError(f"artifact value schema mismatch for {spec.name}")
                value = value.value
            projected.append((spec.name, ArtifactValue(spec, value)))
        try:
            self.artifacts.update_atomic(projected, remove=remove, replace=replace_existing)
        except NativeOwnedValuesError as exc:
            raise RuntimeStateError(str(exc)) from exc

    def lookup(self, path: str) -> object:
        if not isinstance(path, str) or not path:
            raise RuntimeStateError("lookup path must be non-empty")
        return self._call(self._native.lookup_parameter, self.parameters, path)

    def append_trace(
        self,
        kind: str,
        *,
        region_id: str | None = None,
        op_id: str | None = None,
        details: Mapping[str, object] | FrozenParams | None = None,
    ) -> RuntimeTraceEvent:
        frozen = details if isinstance(details, FrozenParams) else FrozenParams(details)
        # Validate the DTO before changing the native trace sequence.
        RuntimeTraceEvent(0, kind, region_id, op_id, frozen)
        sequence = self._call(self._native.append_trace, kind, region_id, op_id, frozen)
        return RuntimeTraceEvent(sequence, kind, region_id, op_id, frozen)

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
        self._native.request_abort()

    def begin_transaction(self, name: str) -> None:
        self._call(self._native.begin_transaction, name)

    def note_transaction_write(self) -> None:
        self._call(self._native.note_transaction_write)

    def commit_transaction(self) -> None:
        self._call(self._native.commit_transaction)

    def rollback_transactions(self) -> None:
        self._native.rollback_transactions()

    @property
    def transaction_depth(self) -> int:
        return self._native.transaction_depth

    def mark_terminal(
        self,
        disposition: TerminalDisposition,
        *,
        error: str | None = None,
    ) -> None:
        self._call(self._native.mark_terminal, TerminalDisposition(disposition).value, error)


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
