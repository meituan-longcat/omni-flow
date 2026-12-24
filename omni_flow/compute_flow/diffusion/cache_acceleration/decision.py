# SPDX-License-Identifier: Apache-2.0
"""Deterministic all-rank convergence for cache skip/refresh decisions."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

from .base import CacheAccelerationError, CacheAction, CacheDecision

_ACTION_PRIORITY = {
    CacheAction.INACTIVE: 0,
    CacheAction.SKIP: 1,
    CacheAction.REFRESH: 2,
    CacheAction.FULL_COMPUTE: 3,
}


class DecisionConsensus(Protocol):
    """A provider returns one vote per declared rank in collective order."""

    def converge(
        self,
        local: CacheDecision,
        *,
        group_id: str,
        participants: tuple[int, ...],
        local_rank: int,
    ) -> tuple[CacheDecision, ...]: ...


class LocalDecisionConsensus:
    """Single-participant correctness provider."""

    def converge(
        self,
        local: CacheDecision,
        *,
        group_id: str,
        participants: tuple[int, ...],
        local_rank: int,
    ) -> tuple[CacheDecision, ...]:
        if participants != (local_rank,):
            raise CacheAccelerationError(
                "local consensus only supports one local participant"
            )
        return (local,)


@dataclass(frozen=True, slots=True)
class CacheDecisionBatch:
    decisions: tuple[CacheDecision, ...]

    def __post_init__(self) -> None:
        decisions = tuple(self.decisions)
        if not decisions or not all(
            isinstance(item, CacheDecision) for item in decisions
        ):
            raise CacheAccelerationError("decision batch must be non-empty")
        identities = {(item.key, item.step_index) for item in decisions}
        if len(identities) != len(decisions):
            raise CacheAccelerationError(
                "decision batch row-step identities must be unique"
            )
        ordered = tuple(
            sorted(
                decisions,
                key=lambda item: (
                    item.step_index,
                    item.key.row_key.output_id,
                    item.key.row_key.branch_id,
                    item.key.component_digest,
                    -1 if item.key.chunk_index is None else item.key.chunk_index,
                ),
            )
        )
        object.__setattr__(self, "decisions", ordered)


def converge_decision(
    local: CacheDecision,
    *,
    consensus: DecisionConsensus,
    group_id: str,
    participants: tuple[int, ...],
    local_rank: int,
) -> CacheDecision:
    if not isinstance(group_id, str) or not group_id:
        raise CacheAccelerationError("decision group_id must be non-empty")
    if not participants or len(set(participants)) != len(participants):
        raise CacheAccelerationError(
            "decision participants must be unique and non-empty"
        )
    if local_rank not in participants:
        raise CacheAccelerationError("local rank is not a decision participant")
    votes = tuple(
        consensus.converge(
            local,
            group_id=group_id,
            participants=participants,
            local_rank=local_rank,
        )
    )
    _validate_votes(votes, participants)
    if any(
        (vote.consensus_identity, vote.step_index)
        != (local.consensus_identity, local.step_index)
        for vote in votes
    ):
        raise CacheAccelerationError(
            "all cache votes must target the same decision group-step"
        )
    inactive = tuple(vote.action is CacheAction.INACTIVE for vote in votes)
    if any(inactive) and not all(inactive):
        raise CacheAccelerationError("cache row activation differs across ranks")
    action = max((vote.action for vote in votes), key=_ACTION_PRIORITY.__getitem__)
    statistics = tuple(
        float(vote.statistic) for vote in votes if vote.statistic is not None
    )
    statistic = max(statistics) if statistics else None
    return CacheDecision(
        local.key,
        local.step_index,
        action,
        f"consensus:{action.value}",
        statistic,
        max(vote.decision_epoch for vote in votes),
        local.decision_group_digest,
    )


def _validate_votes(
    votes: Iterable[CacheDecision], participants: tuple[int, ...]
) -> None:
    values = tuple(votes)
    if len(values) != len(participants):
        raise CacheAccelerationError(
            "decision consensus returned incomplete rank votes"
        )
    if not all(isinstance(item, CacheDecision) for item in values):
        raise CacheAccelerationError("decision consensus returned an invalid vote")


__all__ = (
    "CacheDecisionBatch",
    "DecisionConsensus",
    "LocalDecisionConsensus",
    "converge_decision",
)
