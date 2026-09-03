# SPDX-License-Identifier: Apache-2.0
"""Canonical torch.distributed process-group materialization.

The startup owner initializes the world process group. Every rank then calls
``materialize_torch_mesh`` exactly once with the same topology; this module
creates all orthogonal axis groups in canonical order and returns only the
rank-local bindings. Model integrations consume the mesh and never invent
their own global-rank formula or group creation order.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any

from .contracts import (
    ParallelContractError,
    ParallelCoordinates,
    ParallelTopology,
)


_AXES = ("dp", "cfg", "ep", "sp", "tp")


@dataclass(frozen=True, slots=True)
class TorchAxisGroup:
    role: str
    ranks: tuple[int, ...]
    global_rank: int
    local_rank: int
    process_group: Any | None

    @property
    def world_size(self) -> int:
        return len(self.ranks)


@dataclass(frozen=True, slots=True)
class TorchGroupMesh:
    topology: ParallelTopology
    global_rank: int
    world_group: TorchAxisGroup
    axis_groups: tuple[TorchAxisGroup, ...]

    def axis(self, role: str) -> TorchAxisGroup:
        normalized = str(role).strip().lower()
        for group in self.axis_groups:
            if group.role == normalized:
                return group
        raise ParallelContractError(f"torch mesh has no axis {normalized!r}")


def _all_axis_rank_sets(
    topology: ParallelTopology, axis: str
) -> tuple[tuple[int, ...], ...]:
    sizes = {
        "dp": topology.dp_size,
        "cfg": topology.cfg_size,
        "sp": topology.sp_size,
        "tp": topology.tp_size,
        "ep": topology.ep_size,
    }
    other_axes = tuple(item for item in _AXES if item != axis)
    groups: list[tuple[int, ...]] = []
    for values in product(*(range(sizes[item]) for item in other_axes)):
        fixed = dict(zip(other_axes, values))
        ranks = []
        for axis_rank in range(sizes[axis]):
            coordinates = ParallelCoordinates(
                dp_rank=fixed.get("dp", axis_rank),
                cfg_rank=fixed.get("cfg", axis_rank),
                sp_rank=fixed.get("sp", axis_rank),
                tp_rank=fixed.get("tp", axis_rank),
                ep_rank=fixed.get("ep", axis_rank),
            )
            ranks.append(topology.global_rank(coordinates))
        groups.append(tuple(ranks))
    return tuple(sorted(groups))


def materialize_torch_mesh(
    topology: ParallelTopology,
    *,
    global_rank: int | None = None,
    backend: str | None = None,
) -> TorchGroupMesh:
    """Create orthogonal axis groups after the world group is initialized."""

    if not isinstance(topology, ParallelTopology):
        raise ParallelContractError("torch mesh requires ParallelTopology")
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_initialized():
        raise ParallelContractError(
            "torch mesh requires an initialized torch.distributed world group"
        )
    world_size = dist.get_world_size()
    rank = dist.get_rank() if global_rank is None else global_rank
    if world_size != topology.world_size:
        raise ParallelContractError(
            f"distributed world_size={world_size} differs from topology "
            f"world_size={topology.world_size}"
        )
    if rank != dist.get_rank() or not 0 <= rank < world_size:
        raise ParallelContractError("global_rank differs from distributed rank")

    local: dict[str, TorchAxisGroup] = {}
    for axis in _AXES:
        size = getattr(topology, f"{axis}_size")
        if size == 1:
            local[axis] = TorchAxisGroup(axis, (rank,), rank, 0, None)
            continue
        for ranks in _all_axis_rank_sets(topology, axis):
            group = dist.new_group(ranks=list(ranks), backend=backend)
            if rank in ranks:
                local[axis] = TorchAxisGroup(
                    axis,
                    ranks,
                    rank,
                    ranks.index(rank),
                    group,
                )
    if set(local) != set(_AXES):
        raise ParallelContractError("torch mesh did not bind every local axis")
    world_ranks = tuple(range(world_size))
    return TorchGroupMesh(
        topology,
        rank,
        TorchAxisGroup("world", world_ranks, rank, rank, dist.group.WORLD),
        tuple(local[axis] for axis in _AXES),
    )


__all__ = (
    "TorchAxisGroup",
    "TorchGroupMesh",
    "materialize_torch_mesh",
)
