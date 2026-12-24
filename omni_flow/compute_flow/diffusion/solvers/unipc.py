# SPDX-License-Identifier: Apache-2.0
"""Request-local UniP/UniC predictor-corrector for flow matching.

The implementation follows the public UniPC B(h) equations. All tensor
operations are delegated to ``TensorAlgebra``; coefficients and the small
order matrix solve remain scalar control-plane math.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Generic, TypeVar

from .base import (
    ModelHistoryEntry,
    PredictionType,
    SolverContractError,
    SolverRowState,
    SolverSchedule,
    SolverStepOutput,
    TensorAlgebra,
    linear_combination,
    require_step,
)

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class UniPCConfig:
    solver_order: int = 2
    solver_type: str = "bh2"
    lower_order_final: bool = True
    disable_corrector: tuple[int, ...] = ()
    lambda_epsilon: float = 1e-6

    def __post_init__(self) -> None:
        if (
            isinstance(self.solver_order, bool)
            or not isinstance(self.solver_order, int)
            or not 1 <= self.solver_order <= 3
        ):
            raise SolverContractError("UniPC solver_order must be within [1, 3]")
        solver_type = str(self.solver_type).lower()
        if solver_type not in {"bh1", "bh2"}:
            raise SolverContractError("UniPC solver_type must be 'bh1' or 'bh2'")
        object.__setattr__(self, "solver_type", solver_type)
        if not isinstance(self.lower_order_final, bool):
            raise SolverContractError("lower_order_final must be a bool")
        disabled = tuple(self.disable_corrector)
        if not all(
            isinstance(item, int) and not isinstance(item, bool) and item >= 0
            for item in disabled
        ):
            raise SolverContractError(
                "disable_corrector must contain non-negative indexes"
            )
        if len(set(disabled)) != len(disabled):
            raise SolverContractError("disable_corrector contains duplicates")
        object.__setattr__(self, "disable_corrector", tuple(sorted(disabled)))
        if (
            not isinstance(self.lambda_epsilon, (int, float))
            or not math.isfinite(float(self.lambda_epsilon))
            or not 0.0 < self.lambda_epsilon < 0.5
        ):
            raise SolverContractError("lambda_epsilon must be within (0, 0.5)")


def _solve(
    matrix: tuple[tuple[float, ...], ...], rhs: tuple[float, ...]
) -> tuple[float, ...]:
    size = len(matrix)
    if size == 0 or len(rhs) != size or any(len(row) != size for row in matrix):
        raise SolverContractError("UniPC coefficient system must be square")
    augmented = [list(row) + [rhs[index]] for index, row in enumerate(matrix)]
    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot][column]) < 1e-12:
            raise SolverContractError("UniPC coefficient system is singular")
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        divisor = augmented[column][column]
        augmented[column] = [value / divisor for value in augmented[column]]
        for row in range(size):
            if row == column:
                continue
            factor = augmented[row][column]
            augmented[row] = [
                value - factor * pivot_value
                for value, pivot_value in zip(augmented[row], augmented[column])
            ]
    return tuple(augmented[index][-1] for index in range(size))


class UniPCFlowSolver(Generic[T]):
    def __init__(
        self,
        schedule: SolverSchedule,
        algebra: TensorAlgebra[T],
        config: UniPCConfig | None = None,
    ) -> None:
        config = config or UniPCConfig()
        if not isinstance(schedule, SolverSchedule):
            raise SolverContractError("UniPC requires SolverSchedule")
        if schedule.prediction_type is not PredictionType.FLOW:
            raise SolverContractError("flow UniPC requires flow_prediction schedule")
        if not isinstance(config, UniPCConfig):
            raise SolverContractError("UniPC config is invalid")
        self.schedule = schedule
        self.algebra = algebra
        self.config = config

    def _lambda(self, sigma: float) -> float:
        epsilon = self.config.lambda_epsilon
        sigma = min(max(sigma, epsilon), 1.0 - epsilon)
        return math.log1p(-sigma) - math.log(sigma)

    def _coefficients(
        self,
        *,
        h: float,
        rks: tuple[float, ...],
        order: int,
    ) -> tuple[tuple[tuple[float, ...], ...], tuple[float, ...], float, float]:
        hh = -h
        if abs(hh) < 1e-12:
            raise SolverContractError("UniPC lambda step must be non-zero")
        phi_1 = math.expm1(hh)
        phi_k = phi_1 / hh - 1.0
        b_h = hh if self.config.solver_type == "bh1" else phi_1
        if abs(b_h) < 1e-12:
            raise SolverContractError("UniPC B(h) coefficient is singular")
        rows: list[tuple[float, ...]] = []
        rhs: list[float] = []
        factorial = 1
        for power in range(order):
            rows.append(tuple(rk**power for rk in rks))
            rhs.append(phi_k * factorial / b_h)
            factorial *= power + 2
            phi_k = phi_k / hh - 1.0 / factorial
        return tuple(rows), tuple(rhs), phi_1, b_h

    def _history_differences(
        self,
        history: tuple[ModelHistoryEntry[T], ...],
        *,
        base_sigma: float,
        h: float,
        order: int,
    ) -> tuple[tuple[float, ...], tuple[T, ...]]:
        m0 = history[-1].value
        lambda_s0 = self._lambda(base_sigma)
        rks: list[float] = []
        differences: list[T] = []
        for offset in range(1, order):
            entry = history[-(offset + 1)]
            rk = (self._lambda(entry.sigma) - lambda_s0) / h
            if abs(rk) < 1e-12:
                raise SolverContractError("UniPC history has duplicate lambda values")
            rks.append(rk)
            differences.append(
                self.algebra.scale(
                    self.algebra.sub(entry.value, m0),
                    1.0 / rk,
                )
            )
        return tuple(rks), tuple(differences)

    def _predict(
        self,
        sample: T,
        history: tuple[ModelHistoryEntry[T], ...],
        *,
        sigma: float,
        sigma_next: float,
        order: int,
    ) -> T:
        lambda_s0 = self._lambda(sigma)
        h = self._lambda(sigma_next) - lambda_s0
        rks, differences = self._history_differences(
            history, base_sigma=sigma, h=h, order=order
        )
        matrix, rhs, phi_1, b_h = self._coefficients(h=h, rks=(*rks, 1.0), order=order)
        m0 = history[-1].value
        alpha_target = 1.0 - sigma_next
        base = linear_combination(
            self.algebra,
            (
                (sigma_next / sigma, sample),
                (-alpha_target * phi_1, m0),
            ),
        )
        if not differences:
            return base
        if order == 2:
            rho = (0.5,)
        else:
            reduced_matrix = tuple(row[:-1] for row in matrix[:-1])
            rho = _solve(reduced_matrix, rhs[:-1])
        residual = linear_combination(self.algebra, tuple(zip(rho, differences)))
        return self.algebra.add(base, self.algebra.scale(residual, -alpha_target * b_h))

    def _correct(
        self,
        this_model_output: T,
        *,
        last_sample: T,
        this_sample: T,
        history: tuple[ModelHistoryEntry[T], ...],
        step_index: int,
        order: int,
    ) -> T:
        sigma = self.schedule.steps[step_index].sigma
        sigma_previous = self.schedule.steps[step_index - 1].sigma
        h = self._lambda(sigma) - self._lambda(sigma_previous)
        rks, differences = self._history_differences(
            history,
            base_sigma=sigma_previous,
            h=h,
            order=order,
        )
        matrix, rhs, phi_1, b_h = self._coefficients(h=h, rks=(*rks, 1.0), order=order)
        m0 = history[-1].value
        alpha_target = 1.0 - sigma
        base = linear_combination(
            self.algebra,
            (
                (sigma / sigma_previous, last_sample),
                (-alpha_target * phi_1, m0),
            ),
        )
        rho = (0.5,) if order == 1 else _solve(matrix, rhs)
        correction_terms: list[tuple[float, T]] = []
        correction_terms.extend(zip(rho[:-1], differences))
        correction_terms.append((rho[-1], self.algebra.sub(this_model_output, m0)))
        correction = linear_combination(self.algebra, tuple(correction_terms))
        corrected = self.algebra.add(
            base, self.algebra.scale(correction, -alpha_target * b_h)
        )
        # ``this_sample`` is intentionally not used in the closed-form update;
        # it is the model evaluation point and retained in the method contract.
        del this_sample
        return corrected

    def step(self, state: SolverRowState[T], model_output: T) -> SolverStepOutput[T]:
        schedule_step = require_step(state, self.schedule)
        sigma = schedule_step.sigma
        predicted_x0 = self.algebra.sub(
            state.sample, self.algebra.scale(model_output, sigma)
        )
        sample = state.sample
        if (
            state.step_index > 0
            and state.step_index - 1 not in self.config.disable_corrector
            and state.last_sample is not None
        ):
            sample = self._correct(
                predicted_x0,
                last_sample=state.last_sample,
                this_sample=sample,
                history=state.model_history,
                step_index=state.step_index,
                order=state.this_order,
            )
        history = (*state.model_history, ModelHistoryEntry(sigma, predicted_x0))[
            -self.config.solver_order :
        ]
        remaining = len(self.schedule.steps) - state.step_index
        requested_order = (
            min(self.config.solver_order, remaining)
            if self.config.lower_order_final
            else self.config.solver_order
        )
        this_order = min(requested_order, state.lower_order_count + 1)
        previous_sample = self._predict(
            sample,
            history,
            sigma=sigma,
            sigma_next=schedule_step.sigma_next,
            order=this_order,
        )
        next_state = replace(
            state,
            step_index=state.step_index + 1,
            sample=previous_sample,
            model_history=history,
            last_sample=sample,
            lower_order_count=min(
                self.config.solver_order, state.lower_order_count + 1
            ),
            this_order=this_order,
        )
        return SolverStepOutput(previous_sample, next_state, predicted_x0)


__all__ = ("UniPCConfig", "UniPCFlowSolver")
