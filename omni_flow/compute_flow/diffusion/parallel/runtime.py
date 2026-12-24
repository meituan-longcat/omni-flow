# SPDX-License-Identifier: Apache-2.0
"""Collective-safe executor over startup-injected provider handles."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from ..runtime.abort import RequestAbortToken
from ..runtime.batch import BatchExecutionState
from .contracts import CollectiveSchedule, CollectiveStep, ParallelContractError


class ParallelExecutionError(RuntimeError):
    """Raised before or after a collective without inventing rollback."""


class ParallelExecutionAborted(ParallelExecutionError):
    """Raised when abort wins at a collective-safe boundary."""


class CollectiveCompletionUnknown(ParallelExecutionError):
    """Raised when a provider fails with convergence unknown."""


@dataclass(frozen=True, slots=True)
class CollectiveCompletion:
    signature: str
    value: object
    converged_ranks: tuple[int, ...]


class CollectiveProvider(Protocol):
    def execute(self, step: CollectiveStep, value: object) -> CollectiveCompletion: ...


class CollectiveExecutor:
    def __init__(self, provider: CollectiveProvider) -> None:
        if not callable(getattr(provider, "execute", None)):
            raise ParallelContractError("provider must implement execute")
        self._provider = provider

    def run(
        self,
        schedule: CollectiveSchedule,
        values: dict[str, object],
        *,
        abort_token: RequestAbortToken | tuple[RequestAbortToken, ...],
        batch_state: BatchExecutionState | None = None,
    ) -> dict[str, object]:
        if not isinstance(schedule, CollectiveSchedule):
            raise ParallelContractError("schedule must be CollectiveSchedule")
        if isinstance(abort_token, RequestAbortToken):
            tokens = (abort_token,)
        elif isinstance(abort_token, tuple):
            tokens = abort_token
        else:
            raise ParallelContractError(
                "abort_token must be RequestAbortToken or a tuple"
            )
        if not tokens or not all(
            isinstance(item, RequestAbortToken) for item in tokens
        ):
            raise ParallelContractError("abort_token must contain RequestAbortToken")
        generations = tuple(item.request_generation for item in tokens)
        if len(set(generations)) != len(generations):
            raise ParallelContractError("abort tokens contain duplicate requests")
        if set(values) != set(schedule.signatures):
            raise ParallelContractError("values must exactly match schedule signatures")
        if batch_state is not None:
            if not isinstance(batch_state, BatchExecutionState):
                raise ParallelContractError("batch_state must be BatchExecutionState")
            if batch_state.plan.collective_signature != schedule.signatures:
                raise ParallelContractError(
                    "batch collective signature differs from execution schedule"
                )
            expected_generations = {
                item.request_generation for item in batch_state.plan.candidates
            }
            if set(generations) != expected_generations:
                raise ParallelContractError(
                    "abort tokens must exactly cover batch requests"
                )
            for token in tokens:
                if token.requested:
                    batch_state.mark_request_inactive(token.request_generation)
            if not any(batch_state.active_mask):
                raise ParallelExecutionAborted(
                    "all batch requests aborted before collective sequence"
                )
        elif any(item.requested for item in tokens):
            raise ParallelExecutionAborted(
                "abort won before the collective sequence started"
            )
        output = dict(values)
        if batch_state is not None:
            batch_state.begin_collective(schedule.signatures)
        for step in schedule.steps:
            for token in tokens:
                token.begin_collective(step.signature, step.participants)
            try:
                completion = self._provider.execute(step, output[step.signature])
            except Exception as exc:
                raise CollectiveCompletionUnknown(
                    f"collective {step.signature!r} completion is unknown"
                ) from exc
            if not isinstance(completion, CollectiveCompletion):
                raise CollectiveCompletionUnknown(
                    f"collective {step.signature!r} returned an invalid completion"
                )
            if completion.signature != step.signature:
                raise CollectiveCompletionUnknown(
                    "collective completion signature mismatch"
                )
            if completion.converged_ranks != step.participants:
                raise CollectiveCompletionUnknown(
                    "collective provider did not prove full rank convergence"
                )
            for rank in completion.converged_ranks:
                for token in tokens:
                    token.acknowledge_collective(step.signature, rank)
            for token in tokens:
                token.end_collective(step.signature)
            output[step.signature] = completion.value
        if batch_state is not None:
            batch_state.end_collective(schedule.signatures)
        return output


__all__ = (
    "CollectiveCompletion",
    "CollectiveCompletionUnknown",
    "CollectiveExecutor",
    "CollectiveProvider",
    "ParallelExecutionAborted",
    "ParallelExecutionError",
)
