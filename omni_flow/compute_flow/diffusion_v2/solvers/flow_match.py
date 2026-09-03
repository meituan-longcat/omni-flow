# SPDX-License-Identifier: Apache-2.0
"""Flow-matching sigma schedules and shifted Euler solver."""

from __future__ import annotations

import math
from typing import Generic, TypeVar

from ..identity import FrozenParams
from .base import (
    PredictionType,
    SolverContractError,
    SolverSchedule,
    SolverScheduleStep,
    TensorAlgebra,
)
from .euler import EulerSolver

T = TypeVar("T")


def rational_time_shift(sigma: float, shift: float) -> float:
    if not math.isfinite(sigma) or not 0.0 <= sigma <= 1.0:
        raise SolverContractError("sigma must be finite and within [0, 1]")
    if not math.isfinite(shift) or shift <= 0.0:
        raise SolverContractError("flow shift must be finite and positive")
    return shift * sigma / (1.0 + (shift - 1.0) * sigma)


def exponential_time_shift(
    sigma: float,
    *,
    mu: float,
    exponent: float = 1.0,
) -> float:
    if not math.isfinite(sigma) or not 0.0 <= sigma <= 1.0:
        raise SolverContractError("sigma must be finite and within [0, 1]")
    if not math.isfinite(mu) or not math.isfinite(exponent) or exponent <= 0.0:
        raise SolverContractError("dynamic shift parameters are invalid")
    if sigma in {0.0, 1.0}:
        return sigma
    exp_mu = math.exp(mu)
    return exp_mu / (exp_mu + (1.0 / sigma - 1.0) ** exponent)


def build_flow_match_schedule(
    num_inference_steps: int,
    *,
    shift: float = 1.0,
    sigma_start: float = 1.0,
    sigma_end: float = 0.0,
    num_train_timesteps: int = 1_000,
    dynamic_mu: float | None = None,
    dynamic_exponent: float = 1.0,
) -> SolverSchedule:
    if (
        isinstance(num_inference_steps, bool)
        or not isinstance(num_inference_steps, int)
        or num_inference_steps <= 0
    ):
        raise SolverContractError("num_inference_steps must be positive")
    if (
        isinstance(num_train_timesteps, bool)
        or not isinstance(num_train_timesteps, int)
        or num_train_timesteps <= 0
    ):
        raise SolverContractError("num_train_timesteps must be positive")
    if not 0.0 <= sigma_end < sigma_start <= 1.0:
        raise SolverContractError("sigma range must satisfy 0 <= end < start <= 1")
    # Spell the endpoints exactly.  Re-evaluating the affine expression at
    # ``index == num_inference_steps`` can produce a tiny negative value (for
    # example -1e-16 for a 35-step 0.999 -> 0 schedule), which is outside the
    # solver contract even though the requested endpoint is exactly zero.
    raw = (
        sigma_start,
        *(
            sigma_start
            + (sigma_end - sigma_start) * index / num_inference_steps
            for index in range(1, num_inference_steps)
        ),
        sigma_end,
    )
    if dynamic_mu is None:
        boundaries = tuple(rational_time_shift(value, shift) for value in raw)
        shift_kind = "rational"
    else:
        boundaries = tuple(
            exponential_time_shift(
                value,
                mu=dynamic_mu,
                exponent=dynamic_exponent,
            )
            for value in raw
        )
        shift_kind = "dynamic"
    steps = tuple(
        SolverScheduleStep(
            index,
            boundaries[index],
            boundaries[index + 1],
            boundaries[index] * num_train_timesteps,
        )
        for index in range(num_inference_steps)
    )
    return SolverSchedule(
        steps,
        prediction_type=PredictionType.FLOW,
        metadata=FrozenParams(
            {
                "kind": "flow_match",
                "shift_kind": shift_kind,
                "shift": shift,
                "dynamic_mu": dynamic_mu,
                "dynamic_exponent": dynamic_exponent,
                "num_train_timesteps": num_train_timesteps,
            }
        ),
    )


def build_explicit_flow_schedule(
    sigmas: tuple[float, ...],
    *,
    final_sigma: float = 0.0,
    num_train_timesteps: int = 1_000,
) -> SolverSchedule:
    """Build a flow schedule from an adapter-provided descending sigma trace."""
    try:
        boundaries = tuple(float(value) for value in sigmas) + (float(final_sigma),)
    except (TypeError, ValueError) as exc:
        raise SolverContractError("explicit sigmas must be numeric") from exc
    if len(boundaries) < 2:
        raise SolverContractError("explicit flow schedule requires at least one sigma")
    if (
        isinstance(num_train_timesteps, bool)
        or not isinstance(num_train_timesteps, int)
        or num_train_timesteps <= 0
    ):
        raise SolverContractError("num_train_timesteps must be positive")
    if not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in boundaries):
        raise SolverContractError("explicit sigmas must be finite and within [0, 1]")
    if any(
        boundaries[index + 1] >= boundaries[index]
        for index in range(len(boundaries) - 1)
    ):
        raise SolverContractError("explicit sigmas must be strictly decreasing")
    steps = tuple(
        SolverScheduleStep(
            index,
            boundaries[index],
            boundaries[index + 1],
            boundaries[index] * num_train_timesteps,
        )
        for index in range(len(boundaries) - 1)
    )
    return SolverSchedule(
        steps,
        prediction_type=PredictionType.FLOW,
        metadata=FrozenParams(
            {
                "kind": "flow_match_explicit",
                "num_train_timesteps": num_train_timesteps,
            }
        ),
    )


class FlowMatchEulerSolver(EulerSolver[T], Generic[T]):
    def __init__(self, schedule: SolverSchedule, algebra: TensorAlgebra[T]) -> None:
        if schedule.prediction_type is not PredictionType.FLOW:
            raise SolverContractError(
                "FlowMatchEulerSolver requires flow_prediction schedule"
            )
        super().__init__(schedule, algebra)


__all__ = (
    "FlowMatchEulerSolver",
    "build_explicit_flow_schedule",
    "build_flow_match_schedule",
    "exponential_time_shift",
    "rational_time_shift",
)
