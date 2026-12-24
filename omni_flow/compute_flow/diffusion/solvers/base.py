# SPDX-License-Identifier: Apache-2.0
"""Common schedules, tensor algebra, and request-local solver state."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum
from itertools import pairwise
from typing import Generic, Protocol, TypeVar

from ..identity import BatchRowKey, FrozenParams, stable_digest


class SolverContractError(ValueError):
    """Raised when schedule or solver state is inconsistent."""


class PredictionType(str, Enum):
    FLOW = "flow_prediction"
    SAMPLE = "sample_prediction"
    EPSILON = "epsilon_prediction"


T = TypeVar("T")


class TensorAlgebra(Protocol[T]):
    """Minimal leaf algebra required by solvers and guidance reducers."""

    def add(self, left: T, right: T) -> T: ...

    def sub(self, left: T, right: T) -> T: ...

    def scale(self, value: T, factor: float) -> T: ...

    def norm(self, value: T, mode: str = "global") -> T | float: ...

    def ratio_scale(
        self,
        value: T,
        numerator: T | float,
        denominator: T | float,
        *,
        minimum: float,
        maximum: float,
        epsilon: float,
    ) -> T: ...


def _map_binary(left: object, right: object, operation) -> object:
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return operation(float(left), float(right))
    if isinstance(left, (tuple, list)) and isinstance(right, (tuple, list)):
        if len(left) != len(right):
            raise SolverContractError("reference tensor shapes do not match")
        values = tuple(
            _map_binary(left_item, right_item, operation)
            for left_item, right_item in zip(left, right)
        )
        return values if isinstance(left, tuple) else list(values)
    raise SolverContractError("reference tensor structures do not match")


def _map_scalar(value: object, operation) -> object:
    if isinstance(value, (int, float)):
        return operation(float(value))
    if isinstance(value, (tuple, list)):
        values = tuple(_map_scalar(item, operation) for item in value)
        return values if isinstance(value, tuple) else list(values)
    raise SolverContractError("reference tensor contains a non-numeric value")


def _flatten(value: object) -> tuple[float, ...]:
    if isinstance(value, (int, float)):
        return (float(value),)
    if isinstance(value, (tuple, list)):
        return tuple(number for item in value for number in _flatten(item))
    raise SolverContractError("reference tensor contains a non-numeric value")


def _multiply_broadcast(value: object, scale: object) -> object:
    if isinstance(scale, (int, float)):
        return _map_scalar(value, lambda item: item * float(scale))
    if isinstance(value, (tuple, list)) and isinstance(scale, (tuple, list)):
        if len(value) != len(scale):
            raise SolverContractError("reference broadcast shapes do not match")
        values = tuple(
            _multiply_broadcast(item, item_scale)
            for item, item_scale in zip(value, scale)
        )
        return values if isinstance(value, tuple) else list(values)
    raise SolverContractError("reference ratio cannot broadcast over tensor")


class ReferenceTensorAlgebra(TensorAlgebra[object]):
    """Pure-Python correctness algebra; optimized backends provide adapters."""

    def add(self, left: object, right: object) -> object:
        return _map_binary(left, right, lambda a, b: a + b)

    def sub(self, left: object, right: object) -> object:
        return _map_binary(left, right, lambda a, b: a - b)

    def scale(self, value: object, factor: float) -> object:
        if not math.isfinite(factor):
            raise SolverContractError("scale factor must be finite")
        return _map_scalar(value, lambda item: item * factor)

    def norm(self, value: object, mode: str = "global") -> object | float:
        mode = str(mode).lower()
        if mode == "global":
            return math.sqrt(sum(item * item for item in _flatten(value)))
        if mode in {"channel", "local"}:
            if not isinstance(value, (tuple, list)):
                return abs(float(value))
            if not value:
                raise SolverContractError("cannot normalize an empty tensor")
            if all(isinstance(item, (int, float)) for item in value):
                return math.sqrt(sum(float(item) ** 2 for item in value))
            norms = tuple(self.norm(item, "channel") for item in value)
            return norms if isinstance(value, tuple) else list(norms)
        raise SolverContractError(f"unsupported norm mode: {mode!r}")

    def ratio_scale(
        self,
        value: object,
        numerator: object | float,
        denominator: object | float,
        *,
        minimum: float,
        maximum: float,
        epsilon: float,
    ) -> object:
        ratio = _map_binary(
            numerator,
            denominator,
            lambda top, bottom: min(max(top / (bottom + epsilon), minimum), maximum),
        )
        return _multiply_broadcast(value, ratio)


def linear_combination(
    algebra: TensorAlgebra[T],
    terms: Sequence[tuple[float, T]],
) -> T:
    terms = tuple(terms)
    if not terms:
        raise SolverContractError("linear combination requires at least one term")
    result = algebra.scale(terms[0][1], terms[0][0])
    for coefficient, value in terms[1:]:
        result = algebra.add(result, algebra.scale(value, coefficient))
    return result


@dataclass(frozen=True, slots=True)
class SolverScheduleStep:
    index: int
    sigma: float
    sigma_next: float
    timestep: float

    def __post_init__(self) -> None:
        if (
            isinstance(self.index, bool)
            or not isinstance(self.index, int)
            or self.index < 0
        ):
            raise SolverContractError("schedule step index must be non-negative")
        for name in ("sigma", "sigma_next", "timestep"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise SolverContractError(f"{name} must be finite")
        if not 0.0 <= self.sigma <= 1.0 or not 0.0 <= self.sigma_next <= 1.0:
            raise SolverContractError("flow sigmas must be within [0, 1]")
        if self.sigma_next >= self.sigma:
            raise SolverContractError("flow sigma schedule must be strictly decreasing")

    @property
    def delta_sigma(self) -> float:
        return self.sigma_next - self.sigma


@dataclass(frozen=True, slots=True)
class SolverSchedule:
    steps: tuple[SolverScheduleStep, ...]
    prediction_type: PredictionType = PredictionType.FLOW
    accumulation_dtype: str = "float32"
    metadata: FrozenParams = field(default_factory=FrozenParams)

    def __post_init__(self) -> None:
        steps = tuple(self.steps)
        if not steps:
            raise SolverContractError("solver schedule must contain steps")
        if not all(isinstance(item, SolverScheduleStep) for item in steps):
            raise SolverContractError("schedule contains an invalid step")
        if tuple(item.index for item in steps) != tuple(range(len(steps))):
            raise SolverContractError("schedule step indexes must be contiguous")
        for left, right in pairwise(steps):
            if not math.isclose(left.sigma_next, right.sigma, abs_tol=1e-12):
                raise SolverContractError("schedule sigma boundaries are discontinuous")
        object.__setattr__(self, "steps", steps)
        if not isinstance(self.prediction_type, PredictionType):
            object.__setattr__(
                self, "prediction_type", PredictionType(self.prediction_type)
            )
        if self.accumulation_dtype != "float32":
            raise SolverContractError("reference solver requires float32 accumulation")
        if not isinstance(self.metadata, FrozenParams):
            object.__setattr__(self, "metadata", FrozenParams(self.metadata))

    @property
    def digest(self) -> str:
        return stable_digest(
            "diffusion-v2/solver-schedule",
            tuple(
                (item.index, item.sigma, item.sigma_next, item.timestep)
                for item in self.steps
            ),
            self.prediction_type,
            self.accumulation_dtype,
            self.metadata,
        )

    def step(self, index: int) -> SolverScheduleStep:
        try:
            return self.steps[index]
        except (IndexError, TypeError) as exc:
            raise SolverContractError("solver step index is outside schedule") from exc

    def slice(self, begin_index: int, end_index: int | None = None) -> SolverSchedule:
        """Return a re-indexed schedule segment for strength/refinement phases."""
        if isinstance(begin_index, bool) or not isinstance(begin_index, int):
            raise SolverContractError("schedule slice begin_index must be an integer")
        if end_index is None:
            end_index = len(self.steps)
        if isinstance(end_index, bool) or not isinstance(end_index, int):
            raise SolverContractError("schedule slice end_index must be an integer")
        if not 0 <= begin_index < end_index <= len(self.steps):
            raise SolverContractError("schedule slice bounds are invalid")
        selected = self.steps[begin_index:end_index]
        return SolverSchedule(
            tuple(
                SolverScheduleStep(
                    index,
                    item.sigma,
                    item.sigma_next,
                    item.timestep,
                )
                for index, item in enumerate(selected)
            ),
            self.prediction_type,
            self.accumulation_dtype,
            FrozenParams(
                {
                    **self.metadata.to_dict(),
                    "parent_schedule_digest": self.digest,
                    "parent_begin_index": begin_index,
                    "parent_end_index": end_index,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class ModelHistoryEntry(Generic[T]):
    sigma: float
    value: T

    def __post_init__(self) -> None:
        if not isinstance(self.sigma, (int, float)) or not math.isfinite(
            float(self.sigma)
        ):
            raise SolverContractError("history sigma must be finite")
        if not 0.0 <= float(self.sigma) <= 1.0:
            raise SolverContractError("history sigma must be within [0, 1]")


@dataclass(frozen=True, slots=True)
class SolverRowState(Generic[T]):
    row_key: BatchRowKey
    schedule_digest: str
    step_index: int
    sample: T
    model_history: tuple[ModelHistoryEntry[T], ...] = ()
    last_sample: T | None = None
    lower_order_count: int = 0
    this_order: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.row_key, BatchRowKey):
            raise SolverContractError("solver row state requires BatchRowKey")
        if not isinstance(self.schedule_digest, str) or not self.schedule_digest:
            raise SolverContractError("schedule_digest must be non-empty")
        for name in ("step_index", "lower_order_count", "this_order"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise SolverContractError(f"{name} must be non-negative")
        if self.this_order == 0:
            raise SolverContractError("this_order must be positive")
        history = tuple(self.model_history)
        if not all(isinstance(item, ModelHistoryEntry) for item in history):
            raise SolverContractError("model_history entries are invalid")
        object.__setattr__(self, "model_history", history)


@dataclass(frozen=True, slots=True)
class SolverStepOutput(Generic[T]):
    previous_sample: T
    state: SolverRowState[T]
    predicted_original_sample: T | None = None


def initialize_row_state(
    row_key: BatchRowKey,
    schedule: SolverSchedule,
    sample: T,
) -> SolverRowState[T]:
    return SolverRowState(row_key, schedule.digest, 0, sample)


def solver_rng_stream(row_key: BatchRowKey, purpose: str = "initial_noise") -> str:
    if not isinstance(row_key, BatchRowKey):
        raise SolverContractError("solver RNG stream requires BatchRowKey")
    if not isinstance(purpose, str) or not purpose:
        raise SolverContractError("solver RNG purpose must be non-empty")
    return f"solver:{purpose}:{row_key.digest}"


def require_step(
    state: SolverRowState[T], schedule: SolverSchedule
) -> SolverScheduleStep:
    if state.schedule_digest != schedule.digest:
        raise SolverContractError("solver state belongs to a different schedule")
    return schedule.step(state.step_index)


__all__ = (
    "ModelHistoryEntry",
    "PredictionType",
    "ReferenceTensorAlgebra",
    "SolverContractError",
    "SolverRowState",
    "SolverSchedule",
    "SolverScheduleStep",
    "SolverStepOutput",
    "TensorAlgebra",
    "initialize_row_state",
    "linear_combination",
    "require_step",
    "solver_rng_stream",
)
