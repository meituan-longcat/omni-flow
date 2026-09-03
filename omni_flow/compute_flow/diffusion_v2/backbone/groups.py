# SPDX-License-Identifier: Apache-2.0
"""Immutable process-group startup plan shared by all leaf backends."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..domains import GroupRef
from ..identity import FrozenParams, stable_digest


class GroupPlanError(ValueError):
    """Raised when process-group topology or a rank-local binding is unsafe."""


_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:/+~-]{0,159}$")
_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")


def _token(value: object, name: str) -> str:
    if not isinstance(value, str) or not _TOKEN_RE.fullmatch(value):
        raise GroupPlanError(f"{name} is not a valid token: {value!r}")
    return value


@dataclass(frozen=True, slots=True)
class GroupTopology:
    group_id: str
    role: str
    ranks: tuple[int, ...]
    initializer: str
    backend: str
    metadata: FrozenParams = field(default_factory=FrozenParams)

    def __post_init__(self) -> None:
        _token(self.group_id, "group_id")
        object.__setattr__(self, "role", _token(self.role, "role").lower())
        ranks = tuple(self.ranks)
        if not ranks or len(set(ranks)) != len(ranks):
            raise GroupPlanError("group ranks must be non-empty and unique")
        if not all(
            isinstance(rank, int) and not isinstance(rank, bool) and rank >= 0
            for rank in ranks
        ):
            raise GroupPlanError("group ranks must be non-negative integers")
        object.__setattr__(self, "ranks", ranks)
        object.__setattr__(
            self, "initializer", _token(self.initializer, "initializer").lower()
        )
        object.__setattr__(self, "backend", _token(self.backend, "backend").lower())
        if not isinstance(self.metadata, FrozenParams):
            object.__setattr__(self, "metadata", FrozenParams(self.metadata))

    def to_dict(self) -> dict[str, object]:
        return {
            "group_id": self.group_id,
            "role": self.role,
            "ranks": list(self.ranks),
            "initializer": self.initializer,
            "backend": self.backend,
            "metadata": self.metadata.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class ProcessGroupPlan:
    plan_id: str
    version: str
    world_size: int
    groups: tuple[GroupTopology, ...]
    device_by_rank: tuple[str, ...]
    metadata: FrozenParams = field(default_factory=FrozenParams)

    def __post_init__(self) -> None:
        _token(self.plan_id, "plan_id")
        _token(self.version, "version")
        if (
            isinstance(self.world_size, bool)
            or not isinstance(self.world_size, int)
            or self.world_size <= 0
        ):
            raise GroupPlanError("world_size must be positive")
        groups = tuple(self.groups)
        if not groups or not all(isinstance(item, GroupTopology) for item in groups):
            raise GroupPlanError("groups must contain GroupTopology")
        if len({item.group_id for item in groups}) != len(groups):
            raise GroupPlanError("groups contains duplicate group_id")
        for group in groups:
            if any(rank >= self.world_size for rank in group.ranks):
                raise GroupPlanError(f"group {group.group_id!r} has rank outside world")
        world = tuple(item for item in groups if item.role == "world")
        if len(world) != 1 or world[0].ranks != tuple(range(self.world_size)):
            raise GroupPlanError("plan requires one ordered full-world group")
        object.__setattr__(self, "groups", groups)
        devices = tuple(self.device_by_rank)
        if len(devices) != self.world_size:
            raise GroupPlanError("device_by_rank length must equal world_size")
        for device in devices:
            _token(device, "device_by_rank[]")
        object.__setattr__(self, "device_by_rank", devices)
        if not isinstance(self.metadata, FrozenParams):
            object.__setattr__(self, "metadata", FrozenParams(self.metadata))

    @property
    def digest(self) -> str:
        return stable_digest("diffusion-v2/process-group-plan", self.to_dict())

    def to_dict(self) -> dict[str, object]:
        return {
            "plan_id": self.plan_id,
            "version": self.version,
            "world_size": self.world_size,
            "groups": [item.to_dict() for item in self.groups],
            "device_by_rank": list(self.device_by_rank),
            "metadata": self.metadata.to_dict(),
        }

    def memberships(self, global_rank: int) -> tuple[GroupTopology, ...]:
        if (
            isinstance(global_rank, bool)
            or not isinstance(global_rank, int)
            or not 0 <= global_rank < self.world_size
        ):
            raise GroupPlanError("global_rank is outside process-group plan")
        return tuple(group for group in self.groups if global_rank in group.ranks)


@dataclass(frozen=True, slots=True)
class GroupHandleBinding:
    plan_digest: str
    group_id: str
    global_rank: int
    local_rank: int
    handle_ref: str
    device: str

    def __post_init__(self) -> None:
        if not isinstance(self.plan_digest, str) or not _DIGEST_RE.fullmatch(
            self.plan_digest
        ):
            raise GroupPlanError("plan_digest is invalid")
        _token(self.group_id, "group_id")
        for name in ("global_rank", "local_rank"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise GroupPlanError(f"{name} must be non-negative")
        _token(self.handle_ref, "handle_ref")
        _token(self.device, "device")


def bind_group_refs(
    plan: ProcessGroupPlan,
    global_rank: int,
    bindings: tuple[GroupHandleBinding, ...],
) -> tuple[GroupRef, ...]:
    memberships = plan.memberships(global_rank)
    roles = tuple(item.role for item in memberships)
    if len(set(roles)) != len(roles):
        raise GroupPlanError("rank belongs to multiple groups with the same role")
    expected = {item.group_id: item for item in memberships}
    bindings = tuple(bindings)
    if len({item.group_id for item in bindings}) != len(bindings):
        raise GroupPlanError("bindings contains duplicate group_id")
    if set(expected) != {item.group_id for item in bindings}:
        raise GroupPlanError("bindings do not exactly cover rank memberships")
    result: list[GroupRef] = []
    for binding in bindings:
        topology = expected[binding.group_id]
        expected_local_rank = topology.ranks.index(global_rank)
        if binding.plan_digest != plan.digest:
            raise GroupPlanError("binding plan_digest mismatch")
        if binding.global_rank != global_rank:
            raise GroupPlanError("binding global_rank mismatch")
        if binding.local_rank != expected_local_rank:
            raise GroupPlanError("binding local_rank mismatch")
        if binding.device != plan.device_by_rank[global_rank]:
            raise GroupPlanError("binding device mismatch")
        result.append(
            GroupRef(
                topology.group_id,
                topology.role,
                len(topology.ranks),
                topology.ranks,
                local_rank=binding.local_rank,
                handle_ref=binding.handle_ref,
            )
        )
    return tuple(sorted(result, key=lambda item: (item.role, item.group_id)))


__all__ = (
    "GroupHandleBinding",
    "GroupPlanError",
    "GroupTopology",
    "ProcessGroupPlan",
    "bind_group_refs",
)
