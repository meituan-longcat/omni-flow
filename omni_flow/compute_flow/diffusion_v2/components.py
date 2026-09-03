# SPDX-License-Identifier: Apache-2.0
"""Backend-neutral component load and residency handles.

These objects are control-plane references only.  They never contain a module,
parameter tensor, allocator, or backend-private runner object.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum

from .artifacts import FenceRef, LeaseRef, Ownership, normalize_dtype
from .domains import ComponentRef
from .identity import FrozenParams, stable_digest


class ComponentContractError(ValueError):
    """Raised when a component handle is ambiguous or unsafe."""


_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")


def _text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value or any(char.isspace() for char in value):
        raise ComponentContractError(f"{name} must be a non-empty token")
    return value


def _digest(value: object, name: str) -> str:
    if not isinstance(value, str) or not _DIGEST_RE.fullmatch(value):
        raise ComponentContractError(f"{name} must be a BLAKE2b-256 digest")
    return value


class ComponentState(str, Enum):
    LOADING = "loading"
    READY = "ready"
    FAILED = "failed"
    RELEASED = "released"


@dataclass(frozen=True, slots=True)
class ComponentLoadSpec:
    component_ref: ComponentRef
    source_uri: str
    revision: str
    dtype: str
    quantization_profile: str = "none"
    placement: str = "resident"
    shared_weight: bool = False
    source_manifest_digest: str | None = None
    metadata: FrozenParams = field(default_factory=FrozenParams)

    def __post_init__(self) -> None:
        if not isinstance(self.component_ref, ComponentRef):
            raise ComponentContractError("component_ref must be ComponentRef")
        _text(self.source_uri, "source_uri")
        _text(self.revision, "revision")
        object.__setattr__(self, "dtype", normalize_dtype(self.dtype))
        _text(self.quantization_profile, "quantization_profile")
        _text(self.placement, "placement")
        if not isinstance(self.shared_weight, bool):
            raise ComponentContractError("shared_weight must be a bool")
        if self.source_manifest_digest is not None:
            _digest(self.source_manifest_digest, "source_manifest_digest")
        if not isinstance(self.metadata, FrozenParams):
            object.__setattr__(self, "metadata", FrozenParams(self.metadata))

    @property
    def digest(self) -> str:
        return stable_digest("diffusion-v2/component-load-spec", self.to_dict())

    def to_dict(self) -> dict[str, object]:
        return {
            "component_ref": self.component_ref.to_canonical(),
            "source_uri": self.source_uri,
            "revision": self.revision,
            "dtype": self.dtype,
            "quantization_profile": self.quantization_profile,
            "placement": self.placement,
            "shared_weight": self.shared_weight,
            "source_manifest_digest": self.source_manifest_digest,
            "metadata": self.metadata.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> ComponentLoadSpec:
        if not isinstance(value, Mapping):
            raise ComponentContractError("component load spec must be a mapping")
        required = {"component_ref", "source_uri", "revision", "dtype"}
        optional = {
            "quantization_profile",
            "placement",
            "shared_weight",
            "source_manifest_digest",
            "metadata",
        }
        if missing := required - set(value):
            raise ComponentContractError(f"missing load fields: {sorted(missing)!r}")
        if unknown := set(value) - required - optional:
            raise ComponentContractError(f"unknown load fields: {sorted(unknown)!r}")
        component = value["component_ref"]
        return cls(
            component_ref=(
                component
                if isinstance(component, ComponentRef)
                else ComponentRef.from_mapping(component)  # type: ignore[arg-type]
            ),
            source_uri=value["source_uri"],  # type: ignore[arg-type]
            revision=value["revision"],  # type: ignore[arg-type]
            dtype=value["dtype"],  # type: ignore[arg-type]
            quantization_profile=value.get("quantization_profile", "none"),  # type: ignore[arg-type]
            placement=value.get("placement", "resident"),  # type: ignore[arg-type]
            shared_weight=value.get("shared_weight", False),  # type: ignore[arg-type]
            source_manifest_digest=value.get("source_manifest_digest"),  # type: ignore[arg-type]
            metadata=FrozenParams(value.get("metadata", {})),  # type: ignore[arg-type]
        )


@dataclass(frozen=True, slots=True)
class ComponentHandle:
    """Opaque, generation-fenced reference returned by a component provider."""

    handle_ref: str
    component_ref: ComponentRef
    backend_id: str
    device: str
    load_spec_digest: str
    generation: int = 0
    state: ComponentState = ComponentState.READY
    ownership: Ownership = Ownership.OWNED
    lease: LeaseRef | None = None
    ready_fence: FenceRef | None = None
    metadata: FrozenParams = field(default_factory=FrozenParams)
    _digest: str = field(init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        _text(self.handle_ref, "handle_ref")
        if not isinstance(self.component_ref, ComponentRef):
            raise ComponentContractError("component_ref must be ComponentRef")
        _text(self.backend_id, "backend_id")
        _text(self.device, "device")
        _digest(self.load_spec_digest, "load_spec_digest")
        if (
            isinstance(self.generation, bool)
            or not isinstance(self.generation, int)
            or self.generation < 0
        ):
            raise ComponentContractError("generation must be non-negative")
        if not isinstance(self.state, ComponentState):
            object.__setattr__(self, "state", ComponentState(self.state))
        if not isinstance(self.ownership, Ownership):
            object.__setattr__(self, "ownership", Ownership(self.ownership))
        if self.lease is not None and not isinstance(self.lease, LeaseRef):
            raise ComponentContractError("lease must be LeaseRef")
        if self.ready_fence is not None and not isinstance(self.ready_fence, FenceRef):
            raise ComponentContractError("ready_fence must be FenceRef")
        if self.ownership is Ownership.SHARED_READ_ONLY and self.lease is None:
            raise ComponentContractError("shared read-only handle requires a lease")
        if self.state is ComponentState.READY and self.ready_fence is None:
            raise ComponentContractError("ready component handle requires a fence")
        if not isinstance(self.metadata, FrozenParams):
            object.__setattr__(self, "metadata", FrozenParams(self.metadata))
        object.__setattr__(
            self,
            "_digest",
            stable_digest("diffusion-v2/component-handle", self.to_dict()),
        )

    @property
    def component_id(self) -> str:
        return self.component_ref.component_id

    @property
    def digest(self) -> str:
        return self._digest

    def to_dict(self) -> dict[str, object]:
        return {
            "handle_ref": self.handle_ref,
            "component_ref": self.component_ref.to_canonical(),
            "backend_id": self.backend_id,
            "device": self.device,
            "load_spec_digest": self.load_spec_digest,
            "generation": self.generation,
            "state": self.state.value,
            "ownership": self.ownership.value,
            "lease": None if self.lease is None else self.lease.to_dict(),
            "ready_fence": (
                None if self.ready_fence is None else self.ready_fence.to_dict()
            ),
            "metadata": self.metadata.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> ComponentHandle:
        if not isinstance(value, Mapping):
            raise ComponentContractError("component handle must be a mapping")
        required = {
            "handle_ref",
            "component_ref",
            "backend_id",
            "device",
            "load_spec_digest",
        }
        optional = {
            "generation",
            "state",
            "ownership",
            "lease",
            "ready_fence",
            "metadata",
        }
        if missing := required - set(value):
            raise ComponentContractError(f"missing handle fields: {sorted(missing)!r}")
        if unknown := set(value) - required - optional:
            raise ComponentContractError(f"unknown handle fields: {sorted(unknown)!r}")
        component = value["component_ref"]
        lease = value.get("lease")
        fence = value.get("ready_fence")
        return cls(
            handle_ref=value["handle_ref"],  # type: ignore[arg-type]
            component_ref=(
                component
                if isinstance(component, ComponentRef)
                else ComponentRef.from_mapping(component)  # type: ignore[arg-type]
            ),
            backend_id=value["backend_id"],  # type: ignore[arg-type]
            device=value["device"],  # type: ignore[arg-type]
            load_spec_digest=value["load_spec_digest"],  # type: ignore[arg-type]
            generation=value.get("generation", 0),  # type: ignore[arg-type]
            state=value.get("state", ComponentState.READY),  # type: ignore[arg-type]
            ownership=value.get("ownership", Ownership.OWNED),  # type: ignore[arg-type]
            lease=None if lease is None else LeaseRef.from_dict(lease),  # type: ignore[arg-type]
            ready_fence=(
                None if fence is None else FenceRef.from_dict(fence)  # type: ignore[arg-type]
            ),
            metadata=FrozenParams(value.get("metadata", {})),  # type: ignore[arg-type]
        )


def require_component_bindings(
    expected: Sequence[ComponentRef], handles: Sequence[ComponentHandle]
) -> tuple[ComponentHandle, ...]:
    expected_by_id = {item.component_id: item for item in expected}
    handles = tuple(handles)
    if len({item.component_id for item in handles}) != len(handles):
        raise ComponentContractError("component handles contain duplicate component_id")
    if set(expected_by_id) != {item.component_id for item in handles}:
        raise ComponentContractError("component handle set does not match binding")
    for handle in handles:
        if handle.state is not ComponentState.READY:
            raise ComponentContractError(
                f"component {handle.component_id!r} is not ready"
            )
        if handle.component_ref != expected_by_id[handle.component_id]:
            raise ComponentContractError(
                f"component {handle.component_id!r} identity does not match binding"
            )
    return tuple(sorted(handles, key=lambda item: item.component_id))


__all__ = (
    "ComponentContractError",
    "ComponentHandle",
    "ComponentLoadSpec",
    "ComponentState",
    "require_component_bindings",
)
