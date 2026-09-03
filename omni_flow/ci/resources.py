"""Resource inventory models and deterministic automatic allocation."""

from __future__ import annotations
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator
from .executor import NodeBinding
from .manifest import NodeSpec, ResourceRequirement


class ResourceAllocationError(RuntimeError):
    pass


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AcceleratorSpec(StrictModel):
    type: Literal["gpu", "npu"]
    model: str
    count: int = Field(ge=1)
    memory_gb: float = Field(gt=0)
    device_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_ids(self):
        if self.device_ids and len(self.device_ids) != self.count:
            raise ValueError("device_ids length must equal accelerator count")
        return self


class MachineSpec(StrictModel):
    id: str
    host: str
    workdir: str
    cpu_count: int = Field(default=0, ge=0)
    accelerator: AcceleratorSpec | None = None
    labels: dict[str, str] = Field(default_factory=dict)
    enabled: bool = True
    transport: Literal["local", "ssh"] | None = None
    ssh_user: str | None = None
    ssh_port: int | None = Field(default=None, ge=1, le=65535)
    ssh_options: str | None = None


class ResourceInventory(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    machines: list[MachineSpec]

    @model_validator(mode="after")
    def validate_ids(self):
        ids = [item.id for item in self.machines]
        if len(ids) != len(set(ids)):
            raise ValueError("machine ids must be unique")
        return self


@dataclass(frozen=True)
class Allocation:
    node_id: str
    machine_id: str
    host: str
    workdir: str
    accelerator_type: str | None
    accelerator_model: str | None
    accelerator_count: int
    accelerator_memory_gb: float | None
    device_ids: tuple[str, ...]
    transport: str | None = None
    ssh_user: str | None = None
    ssh_port: int | None = None
    ssh_options: str | None = None
    labels: dict[str, str] | None = None

    def to_binding(self):
        attrs = {
            "machine_id": self.machine_id,
            "accelerator_type": self.accelerator_type or "cpu",
            "accelerator_model": self.accelerator_model or "",
            "accelerator_count": str(self.accelerator_count),
            "device_ids": ",".join(self.device_ids),
        }
        if self.ssh_user:
            attrs["ssh_user"] = self.ssh_user
        if self.ssh_port:
            attrs["ssh_port"] = str(self.ssh_port)
        if self.ssh_options:
            attrs["ssh_options"] = self.ssh_options
        for key, value in (self.labels or {}).items():
            attrs.setdefault(key, value)
        return NodeBinding(self.node_id, self.host, self.workdir, attrs, self.transport)


@dataclass
class _State:
    machine: MachineSpec
    free_cards: int
    free_cpus: int
    exclusive: bool = False
    allocations: int = 0


class ResourceAllocator:
    def __init__(self, inventory: ResourceInventory):
        self.inventory = inventory

    def allocate(
        self,
        nodes: list[NodeSpec],
        *,
        transport: Literal["local", "ssh"] | None = None,
    ) -> list[Allocation]:
        states = [
            _State(m, m.accelerator.count if m.accelerator else 0, m.cpu_count)
            for m in sorted(self.inventory.machines, key=lambda x: x.id)
            if m.enabled
            and (
                transport is None
                or m.transport == transport
                or (transport == "local" and m.transport is None)
            )
        ]
        return [
            self._allocate(
                node, node.resources or requirement_from_selector(node), states
            )
            for node in nodes
        ]

    @staticmethod
    def _allocate(node, req, states):
        if req.node_count != 1:
            raise ResourceAllocationError(
                f"node {node.id!r}: declare multiple logical nodes when node_count > 1"
            )
        reasons = []
        for state in states:
            reason = mismatch_reason(state, req)
            if reason:
                reasons.append(f"{state.machine.id}: {reason}")
                continue
            machine, accelerator = state.machine, state.machine.accelerator
            offset = accelerator.count - state.free_cards if accelerator else 0
            all_ids = (
                (accelerator.device_ids or [str(i) for i in range(accelerator.count)])
                if accelerator
                else []
            )
            selected = tuple(all_ids[offset : offset + req.accelerator_count])
            state.free_cards -= req.accelerator_count
            state.free_cpus -= req.cpu_count
            if req.exclusive:
                state.exclusive = True
            state.allocations += 1
            return Allocation(
                node.id,
                machine.id,
                machine.host,
                node.working_directory or machine.workdir,
                accelerator.type if accelerator else None,
                accelerator.model if accelerator else None,
                req.accelerator_count,
                accelerator.memory_gb if accelerator else None,
                selected,
                machine.transport,
                machine.ssh_user,
                machine.ssh_port,
                machine.ssh_options,
                dict(machine.labels),
            )
        raise ResourceAllocationError(
            f"no resource matches node {node.id!r}: {'; '.join(reasons) or 'no enabled machines'}"
        )


def requirement_from_selector(node):
    kind = node.selector.get("accelerator", "cpu")
    return ResourceRequirement(
        accelerator_type=kind,
        accelerator_count=int(
            node.selector.get("devices", "0" if kind == "cpu" else "1")
        ),
        accelerator_model=node.selector.get("model"),
        memory_gb_per_accelerator=(
            float(node.selector["memory_gb"]) if "memory_gb" in node.selector else None
        ),
        labels={k[6:]: v for k, v in node.selector.items() if k.startswith("label.")},
    )


def mismatch_reason(state, req):
    machine = state.machine
    if state.exclusive:
        return "already allocated exclusively"
    if req.exclusive and state.allocations:
        return "requires an unused exclusive machine"
    if req.distinct_machines and state.allocations:
        return "requires a distinct machine"
    if state.free_cpus < req.cpu_count:
        return f"requires {req.cpu_count} CPUs, only {state.free_cpus} free"
    for key, value in req.labels.items():
        if machine.labels.get(key) != value:
            return f"label {key}={value} not satisfied"
    if req.accelerator_type == "cpu":
        return None
    acc = machine.accelerator
    if acc is None:
        return "has no accelerator"
    if acc.type != req.accelerator_type:
        return f"requires {req.accelerator_type}, has {acc.type}"
    if req.accelerator_model and acc.model.lower() != req.accelerator_model.lower():
        return f"requires {req.accelerator_model}, has {acc.model}"
    if state.free_cards < req.accelerator_count:
        return f"requires {req.accelerator_count} cards, only {state.free_cards} free"
    if req.memory_gb_per_accelerator and acc.memory_gb < req.memory_gb_per_accelerator:
        return f"requires {req.memory_gb_per_accelerator}GB/card, has {acc.memory_gb}GB/card"
    return None


def load_resource_inventory(path: str | Path):
    return ResourceInventory.model_validate(
        json.loads(os.path.expandvars(Path(path).read_text(encoding="utf-8")))
    )
