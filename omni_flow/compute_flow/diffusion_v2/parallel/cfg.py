# SPDX-License-Identifier: Apache-2.0
"""Fixed-width CFG waves that keep every rank collective-convergent."""

from __future__ import annotations

from dataclasses import dataclass

from .contracts import ParallelContractError


@dataclass(frozen=True, slots=True)
class CFGWave:
    wave_index: int
    branch_by_cfg_rank: tuple[str | None, ...]

    @property
    def active_mask(self) -> tuple[bool, ...]:
        return tuple(item is not None for item in self.branch_by_cfg_rank)


def plan_cfg_waves(branch_ids: tuple[str, ...], cfg_size: int) -> tuple[CFGWave, ...]:
    branches = tuple(branch_ids)
    if not branches or not all(isinstance(item, str) and item for item in branches):
        raise ParallelContractError("branch_ids must be non-empty")
    if len(set(branches)) != len(branches):
        raise ParallelContractError("branch_ids contains duplicates")
    if isinstance(cfg_size, bool) or not isinstance(cfg_size, int) or cfg_size <= 0:
        raise ParallelContractError("cfg_size must be positive")
    result: list[CFGWave] = []
    for wave_index, offset in enumerate(range(0, len(branches), cfg_size)):
        slots = branches[offset : offset + cfg_size]
        result.append(CFGWave(wave_index, slots + (None,) * (cfg_size - len(slots))))
    return tuple(result)


__all__ = ("CFGWave", "plan_cfg_waves")
