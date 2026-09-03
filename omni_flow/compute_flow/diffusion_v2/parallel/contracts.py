# SPDX-License-Identifier: Apache-2.0
"""Rank coordinates, sharding, and ordered collective contracts."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from ..domains import GroupRef
from ..identity import stable_digest


class ParallelContractError(ValueError):
    """Raised when rank topology or collective order can diverge."""


def _positive(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ParallelContractError(f"{name} must be positive")
    return value


def _non_negative(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ParallelContractError(f"{name} must be non-negative")
    return value


def _token(value: object, name: str) -> str:
    if not isinstance(value, str) or not value or any(char.isspace() for char in value):
        raise ParallelContractError(f"{name} must be a non-empty token")
    return value


@dataclass(frozen=True, slots=True)
class ParallelCoordinates:
    dp_rank: int
    cfg_rank: int
    sp_rank: int
    tp_rank: int
    ep_rank: int = 0

    def __post_init__(self) -> None:
        for name in ("dp_rank", "cfg_rank", "sp_rank", "tp_rank", "ep_rank"):
            _non_negative(getattr(self, name), name)


@dataclass(frozen=True, slots=True)
class ParallelTopology:
    """Canonical world order: ``((((dp, cfg), ep), sp), tp)``."""

    dp_size: int = 1
    cfg_size: int = 1
    sp_size: int = 1
    tp_size: int = 1
    ep_size: int = 1

    def __post_init__(self) -> None:
        for name in ("dp_size", "cfg_size", "sp_size", "tp_size", "ep_size"):
            _positive(getattr(self, name), name)

    @property
    def world_size(self) -> int:
        return self.dp_size * self.cfg_size * self.ep_size * self.sp_size * self.tp_size

    def coordinates(self, global_rank: int) -> ParallelCoordinates:
        rank = _non_negative(global_rank, "global_rank")
        if rank >= self.world_size:
            raise ParallelContractError("global_rank is outside topology")
        tp_rank = rank % self.tp_size
        rank //= self.tp_size
        sp_rank = rank % self.sp_size
        rank //= self.sp_size
        ep_rank = rank % self.ep_size
        rank //= self.ep_size
        cfg_rank = rank % self.cfg_size
        dp_rank = rank // self.cfg_size
        return ParallelCoordinates(dp_rank, cfg_rank, sp_rank, tp_rank, ep_rank)

    def global_rank(self, coordinates: ParallelCoordinates) -> int:
        if not isinstance(coordinates, ParallelCoordinates):
            raise ParallelContractError("coordinates must be ParallelCoordinates")
        limits = (
            (coordinates.dp_rank, self.dp_size, "dp_rank"),
            (coordinates.cfg_rank, self.cfg_size, "cfg_rank"),
            (coordinates.sp_rank, self.sp_size, "sp_rank"),
            (coordinates.tp_rank, self.tp_size, "tp_rank"),
            (coordinates.ep_rank, self.ep_size, "ep_rank"),
        )
        for value, size, name in limits:
            if value >= size:
                raise ParallelContractError(f"{name} is outside topology")
        return (
            (
                (coordinates.dp_rank * self.cfg_size + coordinates.cfg_rank)
                * self.ep_size
                + coordinates.ep_rank
            )
            * self.sp_size
            + coordinates.sp_rank
        ) * self.tp_size + coordinates.tp_rank

    def axis_ranks(
        self, axis: str, coordinates: ParallelCoordinates
    ) -> tuple[int, ...]:
        axis = _token(axis, "axis").lower()
        sizes = {
            "dp": self.dp_size,
            "cfg": self.cfg_size,
            "sp": self.sp_size,
            "tp": self.tp_size,
            "ep": self.ep_size,
        }
        if axis not in sizes:
            raise ParallelContractError(f"unknown parallel axis: {axis!r}")
        result: list[int] = []
        for rank in range(sizes[axis]):
            values = {
                "dp_rank": coordinates.dp_rank,
                "cfg_rank": coordinates.cfg_rank,
                "sp_rank": coordinates.sp_rank,
                "tp_rank": coordinates.tp_rank,
                "ep_rank": coordinates.ep_rank,
            }
            values[f"{axis}_rank"] = rank
            result.append(self.global_rank(ParallelCoordinates(**values)))
        return tuple(result)


@dataclass(frozen=True, slots=True)
class ParallelBinding:
    topology: ParallelTopology
    global_rank: int
    groups: tuple[GroupRef, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.topology, ParallelTopology):
            raise ParallelContractError("topology must be ParallelTopology")
        coordinates = self.topology.coordinates(self.global_rank)
        groups = tuple(self.groups)
        if not groups or not all(isinstance(item, GroupRef) for item in groups):
            raise ParallelContractError("groups must contain GroupRef")
        by_role = {item.role: item for item in groups}
        if len(by_role) != len(groups):
            raise ParallelContractError("groups contain duplicate roles")
        for group in groups:
            if group.local_rank is None or not group.handle_ref:
                raise ParallelContractError(
                    f"group {group.role!r} is not bound to a startup handle"
                )
            if group.ranks[group.local_rank] != self.global_rank:
                raise ParallelContractError(
                    f"group {group.role!r} local rank binds another global rank"
                )
        world = by_role.get("world")
        if world is None or world.ranks != tuple(range(self.topology.world_size)):
            raise ParallelContractError("world group differs from parallel topology")
        for role in ("dp", "cfg", "ep", "sp", "tp"):
            size = getattr(self.topology, f"{role}_size")
            group = by_role.get(role)
            if size == 1:
                if group is not None and group.ranks != (self.global_rank,):
                    raise ParallelContractError(
                        f"singleton {role} group must contain only local global rank"
                    )
                continue
            if group is None:
                raise ParallelContractError(f"topology requires a {role} group")
            expected = self.topology.axis_ranks(role, coordinates)
            if group.ranks != expected:
                raise ParallelContractError(
                    f"{role} group rank order differs from canonical topology"
                )
        object.__setattr__(
            self, "groups", tuple(sorted(groups, key=lambda item: item.role))
        )

    @property
    def coordinates(self) -> ParallelCoordinates:
        return self.topology.coordinates(self.global_rank)

    def group(self, role: str) -> GroupRef:
        role = _token(role, "role").lower()
        for group in self.groups:
            if group.role == role:
                return group
        raise ParallelContractError(f"parallel group is not bound: {role!r}")


@dataclass(frozen=True, slots=True)
class ShardRange:
    original_size: int
    padded_size: int
    start: int
    stop: int
    valid_stop: int

    @property
    def width(self) -> int:
        return self.stop - self.start

    @property
    def valid_width(self) -> int:
        return max(0, self.valid_stop - self.start)

    @property
    def padding(self) -> int:
        return self.width - self.valid_width


def shard_range(size: int, parts: int, rank: int, *, allow_padding: bool) -> ShardRange:
    size = _positive(size, "size")
    parts = _positive(parts, "parts")
    rank = _non_negative(rank, "rank")
    if rank >= parts:
        raise ParallelContractError("rank must be smaller than parts")
    if not isinstance(allow_padding, bool):
        raise ParallelContractError("allow_padding must be a bool")
    if size % parts and not allow_padding:
        raise ParallelContractError(
            "shard size is not divisible and padding is disabled"
        )
    width = (size + parts - 1) // parts
    padded = width * parts
    start = rank * width
    stop = start + width
    return ShardRange(size, padded, start, stop, min(stop, size))


class CollectiveKind(str, Enum):
    ALL_REDUCE = "all_reduce"
    ALL_GATHER = "all_gather"
    REDUCE_SCATTER = "reduce_scatter"
    ALL_TO_ALL = "all_to_all"
    BROADCAST = "broadcast"


@dataclass(frozen=True, slots=True)
class CollectiveDescriptor:
    group_role: str
    kind: CollectiveKind
    tensor_role: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "group_role", _token(self.group_role, "group_role").lower()
        )
        if not isinstance(self.kind, CollectiveKind):
            object.__setattr__(self, "kind", CollectiveKind(self.kind))
        _token(self.tensor_role, "tensor_role")


@dataclass(frozen=True, slots=True)
class CollectiveStep:
    sequence_index: int
    signature: str
    group_role: str
    kind: CollectiveKind
    tensor_role: str
    participants: tuple[int, ...]

    def __post_init__(self) -> None:
        _non_negative(self.sequence_index, "sequence_index")
        _token(self.signature, "signature")
        object.__setattr__(
            self, "group_role", _token(self.group_role, "group_role").lower()
        )
        if not isinstance(self.kind, CollectiveKind):
            object.__setattr__(self, "kind", CollectiveKind(self.kind))
        _token(self.tensor_role, "tensor_role")
        participants = tuple(self.participants)
        if not participants or len(set(participants)) != len(participants):
            raise ParallelContractError(
                "collective participants must be non-empty and unique"
            )
        if any(
            isinstance(rank, bool) or not isinstance(rank, int) or rank < 0
            for rank in participants
        ):
            raise ParallelContractError(
                "collective participants must be non-negative ranks"
            )
        object.__setattr__(self, "participants", participants)

    @property
    def digest(self) -> str:
        return stable_digest(
            "diffusion-v2/collective-step",
            self.sequence_index,
            self.signature,
            self.group_role,
            self.kind,
            self.tensor_role,
            self.participants,
        )


@dataclass(frozen=True, slots=True)
class CollectiveSchedule:
    binding: ParallelBinding
    steps: tuple[CollectiveStep, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.binding, ParallelBinding):
            raise ParallelContractError("schedule requires ParallelBinding")
        steps = tuple(self.steps)
        if not all(isinstance(item, CollectiveStep) for item in steps):
            raise ParallelContractError("steps must contain CollectiveStep")
        if not steps:
            raise ParallelContractError("collective schedule must not be empty")
        if tuple(item.sequence_index for item in steps) != tuple(range(len(steps))):
            raise ParallelContractError(
                "collective sequence indexes must be contiguous"
            )
        if len({item.signature for item in steps}) != len(steps):
            raise ParallelContractError("collective signatures must be unique")
        for step in steps:
            group = self.binding.group(step.group_role)
            if group.ranks != step.participants:
                raise ParallelContractError(
                    f"collective {step.signature!r} participants differ from group order"
                )
        object.__setattr__(self, "steps", steps)

    @property
    def signatures(self) -> tuple[str, ...]:
        return tuple(item.signature for item in self.steps)

    @property
    def digest(self) -> str:
        return stable_digest(
            "diffusion-v2/collective-schedule",
            self.binding.topology,
            self.binding.global_rank,
            tuple(item.digest for item in self.steps),
        )


def build_collective_schedule(
    binding: ParallelBinding,
    signatures: tuple[str, ...],
    descriptors: tuple[CollectiveDescriptor, ...],
) -> CollectiveSchedule:
    signatures = tuple(signatures)
    descriptors = tuple(descriptors)
    if len(signatures) != len(descriptors):
        raise ParallelContractError(
            "collective signatures and descriptors must have equal length"
        )
    if not all(isinstance(item, CollectiveDescriptor) for item in descriptors):
        raise ParallelContractError("descriptors must contain CollectiveDescriptor")
    steps = tuple(
        CollectiveStep(
            index,
            signature,
            descriptor.group_role,
            descriptor.kind,
            descriptor.tensor_role,
            binding.group(descriptor.group_role).ranks,
        )
        for index, (signature, descriptor) in enumerate(zip(signatures, descriptors))
    )
    return CollectiveSchedule(binding, steps)


__all__ = (
    "CollectiveDescriptor",
    "CollectiveKind",
    "CollectiveSchedule",
    "CollectiveStep",
    "ParallelBinding",
    "ParallelContractError",
    "ParallelCoordinates",
    "ParallelTopology",
    "ShardRange",
    "build_collective_schedule",
    "shard_range",
)
