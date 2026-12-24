# SPDX-License-Identifier: Apache-2.0
"""Expert placement contract, separate from Wan-style dual-DiT routing."""

from __future__ import annotations

from dataclasses import dataclass

from ..domains import GroupRef
from .contracts import ParallelContractError


@dataclass(frozen=True, slots=True)
class ExpertPlacement:
    ep_group: GroupRef
    expert_count: int
    experts_by_local_rank: tuple[tuple[int, ...], ...]

    def __post_init__(self) -> None:
        if not isinstance(self.ep_group, GroupRef) or self.ep_group.role != "ep":
            raise ParallelContractError("expert placement requires an EP group")
        if (
            isinstance(self.expert_count, bool)
            or not isinstance(self.expert_count, int)
            or self.expert_count <= 0
        ):
            raise ParallelContractError("expert_count must be positive")
        placements = tuple(tuple(item) for item in self.experts_by_local_rank)
        if len(placements) != self.ep_group.size:
            raise ParallelContractError("expert placements must cover every EP rank")
        flattened = tuple(expert for rank in placements for expert in rank)
        if sorted(flattened) != list(range(self.expert_count)):
            raise ParallelContractError("every expert must have exactly one owner")
        object.__setattr__(self, "experts_by_local_rank", placements)

    def owner_local_rank(self, expert_id: int) -> int:
        if (
            isinstance(expert_id, bool)
            or not isinstance(expert_id, int)
            or not 0 <= expert_id < self.expert_count
        ):
            raise ParallelContractError("expert_id is outside placement")
        return next(
            rank
            for rank, experts in enumerate(self.experts_by_local_rank)
            if expert_id in experts
        )


def balanced_expert_placement(ep_group: GroupRef, expert_count: int) -> ExpertPlacement:
    if not isinstance(ep_group, GroupRef) or ep_group.role != "ep":
        raise ParallelContractError("balanced placement requires an EP group")
    if (
        isinstance(expert_count, bool)
        or not isinstance(expert_count, int)
        or expert_count <= 0
    ):
        raise ParallelContractError("expert_count must be positive")
    base, remainder = divmod(expert_count, ep_group.size)
    offset = 0
    placements: list[tuple[int, ...]] = []
    for rank in range(ep_group.size):
        count = base + int(rank < remainder)
        placements.append(tuple(range(offset, offset + count)))
        offset += count
    return ExpertPlacement(ep_group, expert_count, tuple(placements))


__all__ = ("ExpertPlacement", "balanced_expert_placement")
