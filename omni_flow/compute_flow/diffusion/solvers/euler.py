# SPDX-License-Identifier: Apache-2.0
"""Clean-room explicit Euler updates for flow-matching schedules."""

from __future__ import annotations

from dataclasses import replace
from typing import Generic, TypeVar

from .base import (
    PredictionType,
    SolverContractError,
    SolverRowState,
    SolverSchedule,
    SolverStepOutput,
    TensorAlgebra,
    require_step,
)

T = TypeVar("T")


def convert_prediction(
    algebra: TensorAlgebra[T],
    *,
    prediction_type: PredictionType,
    sample: T,
    model_output: T,
    sigma: float,
) -> tuple[T, T]:
    """Return ``(flow_derivative, predicted_x0)`` in FP32 algebra semantics."""

    if prediction_type is PredictionType.FLOW:
        flow = model_output
        predicted_x0 = algebra.sub(sample, algebra.scale(flow, sigma))
        return flow, predicted_x0
    if prediction_type is PredictionType.SAMPLE:
        if sigma <= 0.0:
            raise SolverContractError("sample prediction cannot derive flow at sigma=0")
        predicted_x0 = model_output
        flow = algebra.scale(algebra.sub(sample, predicted_x0), 1.0 / sigma)
        return flow, predicted_x0
    if prediction_type is PredictionType.EPSILON:
        alpha = 1.0 - sigma
        if alpha <= 0.0:
            raise SolverContractError("epsilon prediction cannot derive x0 at alpha=0")
        predicted_x0 = algebra.scale(
            algebra.sub(sample, algebra.scale(model_output, sigma)),
            1.0 / alpha,
        )
        flow = algebra.sub(model_output, predicted_x0)
        return flow, predicted_x0
    raise SolverContractError(f"unsupported prediction type: {prediction_type}")


class EulerSolver(Generic[T]):
    def __init__(self, schedule: SolverSchedule, algebra: TensorAlgebra[T]) -> None:
        if not isinstance(schedule, SolverSchedule):
            raise SolverContractError("Euler solver requires SolverSchedule")
        self.schedule = schedule
        self.algebra = algebra

    def step(self, state: SolverRowState[T], model_output: T) -> SolverStepOutput[T]:
        schedule_step = require_step(state, self.schedule)
        flow, predicted_x0 = convert_prediction(
            self.algebra,
            prediction_type=self.schedule.prediction_type,
            sample=state.sample,
            model_output=model_output,
            sigma=schedule_step.sigma,
        )
        previous_sample = self.algebra.add(
            state.sample,
            self.algebra.scale(flow, schedule_step.delta_sigma),
        )
        next_state = replace(
            state,
            step_index=state.step_index + 1,
            sample=previous_sample,
            model_history=(),
            last_sample=None,
            lower_order_count=0,
            this_order=1,
        )
        return SolverStepOutput(previous_sample, next_state, predicted_x0)

    def add_noise(self, original: T, noise: T, *, sigma: float) -> T:
        if not 0.0 <= sigma <= 1.0:
            raise SolverContractError("noise sigma must be within [0, 1]")
        return self.algebra.add(
            self.algebra.scale(original, 1.0 - sigma),
            self.algebra.scale(noise, sigma),
        )


__all__ = ("EulerSolver", "convert_prediction")
