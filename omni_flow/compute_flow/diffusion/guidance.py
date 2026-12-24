# SPDX-License-Identifier: Apache-2.0
"""Stable-row classical, distilled, and N-branch guidance reduction."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from threading import RLock
from typing import Generic, TypeVar

from .identity import BatchRowKey, RequestGeneration
from .solvers.base import TensorAlgebra, linear_combination

T = TypeVar("T")


class GuidanceContractError(ValueError):
    """Raised when guidance branches or coefficients are inconsistent."""


class GuidanceMode(str, Enum):
    POSITIVE_ONLY = "positive_only"
    CLASSICAL = "classical"
    MULTI_BRANCH = "multi_branch"
    DISTILLED = "distilled"


class RenormMode(str, Enum):
    NONE = "none"
    GLOBAL = "global"
    CHANNEL = "channel"


@dataclass(frozen=True, slots=True)
class GuidanceInterval:
    minimum: float
    maximum: float
    include_minimum: bool = False
    include_maximum: bool = True

    def __post_init__(self) -> None:
        if not all(
            isinstance(value, (int, float)) and math.isfinite(float(value))
            for value in (self.minimum, self.maximum)
        ):
            raise GuidanceContractError("guidance interval must be finite")
        if self.minimum > self.maximum:
            raise GuidanceContractError("guidance interval is reversed")
        if not isinstance(self.include_minimum, bool) or not isinstance(
            self.include_maximum, bool
        ):
            raise GuidanceContractError("guidance interval flags must be bools")

    def active(self, value: float) -> bool:
        if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise GuidanceContractError("guidance progress must be finite")
        lower = value >= self.minimum if self.include_minimum else value > self.minimum
        upper = value <= self.maximum if self.include_maximum else value < self.maximum
        return lower and upper

    def forward_branches(
        self,
        progress: float,
        *,
        output_branch: str,
        guided_branches: tuple[str, ...],
        state_branches: tuple[str, ...] = (),
    ) -> tuple[str, ...]:
        """Prediction dependencies plus branches whose forward initializes or maintains state."""
        predictions = guided_branches if self.active(progress) else (output_branch,)
        return tuple(dict.fromkeys((*predictions, *state_branches)))


@dataclass(frozen=True, slots=True)
class GuidanceTerm:
    positive_branch: str
    negative_branch: str
    scale: float

    def __post_init__(self) -> None:
        for name in ("positive_branch", "negative_branch"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise GuidanceContractError(f"{name} must be non-empty")
        if self.positive_branch == self.negative_branch:
            raise GuidanceContractError("guidance term branches must differ")
        if not isinstance(self.scale, (int, float)) or not math.isfinite(
            float(self.scale)
        ):
            raise GuidanceContractError("guidance scale must be finite")


@dataclass(frozen=True, slots=True)
class GuidancePlan:
    mode: GuidanceMode
    output_branch: str = "cond"
    anchor_branch: str = "cond"
    terms: tuple[GuidanceTerm, ...] = ()
    interval: GuidanceInterval | None = None
    renorm_mode: RenormMode = RenormMode.NONE
    renorm_minimum: float = 0.0
    rescale: float = 0.0
    epsilon: float = 1e-8

    def __post_init__(self) -> None:
        if not isinstance(self.mode, GuidanceMode):
            object.__setattr__(self, "mode", GuidanceMode(self.mode))
        for name in ("output_branch", "anchor_branch"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise GuidanceContractError(f"{name} must be non-empty")
        terms = tuple(self.terms)
        if not all(isinstance(item, GuidanceTerm) for item in terms):
            raise GuidanceContractError("guidance terms are invalid")
        object.__setattr__(self, "terms", terms)
        if self.mode in {GuidanceMode.POSITIVE_ONLY, GuidanceMode.DISTILLED}:
            if terms:
                raise GuidanceContractError(
                    f"{self.mode.value} guidance cannot contain reduction terms"
                )
            if self.anchor_branch != self.output_branch:
                raise GuidanceContractError(
                    f"{self.mode.value} guidance requires anchor_branch=output_branch"
                )
        elif not terms:
            raise GuidanceContractError(
                f"{self.mode.value} guidance requires reduction terms"
            )
        if self.mode is GuidanceMode.CLASSICAL and (
            len(terms) != 1
            or self.anchor_branch != terms[0].negative_branch
            or self.output_branch != terms[0].positive_branch
        ):
            raise GuidanceContractError(
                "classical guidance requires one output-minus-anchor term"
            )
        if self.interval is not None and not isinstance(
            self.interval, GuidanceInterval
        ):
            raise GuidanceContractError("interval must be GuidanceInterval")
        if not isinstance(self.renorm_mode, RenormMode):
            object.__setattr__(self, "renorm_mode", RenormMode(self.renorm_mode))
        for name in ("renorm_minimum", "rescale", "epsilon"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise GuidanceContractError(f"{name} must be finite")
        if not 0.0 <= self.renorm_minimum <= 1.0:
            raise GuidanceContractError("renorm_minimum must be within [0, 1]")
        if not 0.0 <= self.rescale <= 1.0:
            raise GuidanceContractError("rescale must be within [0, 1]")
        if self.epsilon <= 0.0:
            raise GuidanceContractError("epsilon must be positive")

    @classmethod
    def classical(
        cls,
        scale: float,
        *,
        conditional: str = "cond",
        unconditional: str = "uncond",
        interval: GuidanceInterval | None = None,
        renorm_mode: RenormMode = RenormMode.NONE,
        renorm_minimum: float = 0.0,
        rescale: float = 0.0,
    ) -> GuidancePlan:
        return cls(
            GuidanceMode.CLASSICAL,
            output_branch=conditional,
            anchor_branch=unconditional,
            terms=(GuidanceTerm(conditional, unconditional, scale),),
            interval=interval,
            renorm_mode=renorm_mode,
            renorm_minimum=renorm_minimum,
            rescale=rescale,
        )

    def active(self, progress: float) -> bool:
        return self.interval is None or self.interval.active(progress)

    def required_branches(self, progress: float) -> tuple[str, ...]:
        output_only = self.mode in {
            GuidanceMode.POSITIVE_ONLY,
            GuidanceMode.DISTILLED,
        } or (
            self.mode is GuidanceMode.CLASSICAL
            and len(self.terms) == 1
            and self.terms[0].scale == 1.0
            and self.terms[0].positive_branch == self.output_branch
        )
        if output_only:
            branches = (self.output_branch,)
        else:
            names = {
                self.output_branch,
                self.anchor_branch,
                *(term.positive_branch for term in self.terms),
                *(term.negative_branch for term in self.terms),
            }
            branches = tuple(sorted(names))
        if self.interval is None:
            return branches
        return self.interval.forward_branches(
            progress,
            output_branch=self.output_branch,
            guided_branches=branches,
        )


@dataclass(frozen=True, slots=True)
class BranchPrediction(Generic[T]):
    row_key: BatchRowKey
    value: T

    @property
    def branch_id(self) -> str:
        return self.row_key.branch_id


@dataclass(frozen=True, slots=True)
class GuidedPrediction(Generic[T]):
    row_key: BatchRowKey
    value: T
    consumed_branches: tuple[str, ...]


class GuidanceReducer(Generic[T]):
    def __init__(self, plan: GuidancePlan, algebra: TensorAlgebra[T]) -> None:
        if not isinstance(plan, GuidancePlan):
            raise GuidanceContractError("guidance reducer requires GuidancePlan")
        self.plan = plan
        self.algebra = algebra

    def reduce(
        self,
        predictions: tuple[BranchPrediction[T], ...],
        *,
        progress: float,
    ) -> GuidedPrediction[T]:
        predictions = tuple(predictions)
        if not predictions:
            raise GuidanceContractError("guidance requires branch predictions")
        first = predictions[0].row_key
        if any(
            item.row_key.request_generation != first.request_generation
            or item.row_key.output_id != first.output_id
            for item in predictions
        ):
            raise GuidanceContractError(
                "guidance rows must share request generation and output_id"
            )
        by_branch: dict[str, T] = {}
        for item in predictions:
            if item.branch_id in by_branch:
                raise GuidanceContractError("duplicate guidance branch prediction")
            by_branch[item.branch_id] = item.value
        required = self.plan.required_branches(progress)
        missing = tuple(name for name in required if name not in by_branch)
        if missing:
            raise GuidanceContractError(
                "missing guidance branches: " + ", ".join(missing)
            )
        if len(required) == 1:
            value = by_branch[self.plan.output_branch]
        else:
            value = by_branch[self.plan.anchor_branch]
            for term in self.plan.terms:
                difference = self.algebra.sub(
                    by_branch[term.positive_branch],
                    by_branch[term.negative_branch],
                )
                value = self.algebra.add(
                    value, self.algebra.scale(difference, term.scale)
                )
            reference = by_branch[self.plan.output_branch]
            if self.plan.rescale:
                reference_norm = self.algebra.norm(reference, "global")
                value_norm = self.algebra.norm(value, "global")
                rescaled = self.algebra.ratio_scale(
                    value,
                    reference_norm,
                    value_norm,
                    minimum=0.0,
                    maximum=float("inf"),
                    epsilon=self.plan.epsilon,
                )
                value = linear_combination(
                    self.algebra,
                    (
                        (1.0 - self.plan.rescale, value),
                        (self.plan.rescale, rescaled),
                    ),
                )
            if self.plan.renorm_mode is not RenormMode.NONE:
                mode = self.plan.renorm_mode.value
                value = self.algebra.ratio_scale(
                    value,
                    self.algebra.norm(reference, mode),
                    self.algebra.norm(value, mode),
                    minimum=self.plan.renorm_minimum,
                    maximum=1.0,
                    epsilon=self.plan.epsilon,
                )
        return GuidedPrediction(
            BatchRowKey(first.request_generation, first.output_id, "guided"),
            value,
            required,
        )


class GuidanceAccumulator(Generic[T]):
    """Collects request/output branch waves without binding transient row indexes."""

    def __init__(self, reducer: GuidanceReducer[T]) -> None:
        if not isinstance(reducer, GuidanceReducer):
            raise GuidanceContractError("guidance accumulator requires GuidanceReducer")
        self.reducer = reducer
        self._predictions: dict[tuple[str, str], dict[str, BranchPrediction[T]]] = {}
        self._lock = RLock()

    @staticmethod
    def _key(row_key: BatchRowKey) -> tuple[str, str]:
        return row_key.request_generation.digest, row_key.output_id

    def add_wave(self, predictions: tuple[BranchPrediction[T], ...]) -> None:
        predictions = tuple(predictions)
        if not predictions:
            raise GuidanceContractError("guidance wave must not be empty")
        additions: list[tuple[tuple[str, str], BranchPrediction[T]]] = []
        seen: set[tuple[tuple[str, str], str]] = set()
        with self._lock:
            for prediction in predictions:
                if not isinstance(prediction, BranchPrediction):
                    raise GuidanceContractError(
                        "guidance wave contains an invalid prediction"
                    )
                key = self._key(prediction.row_key)
                identity = key, prediction.branch_id
                if identity in seen or prediction.branch_id in self._predictions.get(
                    key, {}
                ):
                    raise GuidanceContractError(
                        "duplicate guidance branch across waves"
                    )
                seen.add(identity)
                additions.append((key, prediction))
            for key, prediction in additions:
                self._predictions.setdefault(key, {})[prediction.branch_id] = prediction

    def ready(self, row_key: BatchRowKey, *, progress: float) -> bool:
        with self._lock:
            present = self._predictions.get(self._key(row_key), {})
            return set(self.reducer.plan.required_branches(progress)).issubset(present)

    def reduce(self, row_key: BatchRowKey, *, progress: float) -> GuidedPrediction[T]:
        key = self._key(row_key)
        with self._lock:
            values = self._predictions.get(key, {})
            if not set(self.reducer.plan.required_branches(progress)).issubset(values):
                raise GuidanceContractError(
                    "guidance output is not ready for reduction"
                )
            ordered = tuple(values[name] for name in sorted(values))
            result = self.reducer.reduce(ordered, progress=progress)
            del self._predictions[key]
            return result

    def abort_output(self, row_key: BatchRowKey) -> tuple[str, ...]:
        with self._lock:
            removed = self._predictions.pop(self._key(row_key), {})
            return tuple(sorted(removed))

    def abort_request(self, request_generation: RequestGeneration) -> tuple[str, ...]:
        if not isinstance(request_generation, RequestGeneration):
            raise GuidanceContractError(
                "abort_request requires a typed RequestGeneration"
            )
        request_generation_digest = request_generation.digest
        with self._lock:
            keys = tuple(
                key for key in self._predictions if key[0] == request_generation_digest
            )
            removed = tuple(
                sorted(branch for key in keys for branch in self._predictions[key])
            )
            for key in keys:
                del self._predictions[key]
            return removed


def predictions_from_mapping(
    row_key: BatchRowKey,
    values: Mapping[str, T],
) -> tuple[BranchPrediction[T], ...]:
    if not isinstance(values, Mapping):
        raise GuidanceContractError("branch values must be a mapping")
    return tuple(
        BranchPrediction(
            BatchRowKey(row_key.request_generation, row_key.output_id, branch),
            value,
        )
        for branch, value in sorted(values.items())
    )


__all__ = (
    "BranchPrediction",
    "GuidanceAccumulator",
    "GuidanceContractError",
    "GuidanceInterval",
    "GuidanceMode",
    "GuidancePlan",
    "GuidanceReducer",
    "GuidanceTerm",
    "GuidedPrediction",
    "RenormMode",
    "predictions_from_mapping",
)
