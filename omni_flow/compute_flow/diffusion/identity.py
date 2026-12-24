"""Stable, backend-neutral identities for the diffusion V2 runtime.

This module intentionally has no tensor or execution-framework dependency.  Its
values are safe to use as scheduler/cache keys and to serialize across workers.
"""

from __future__ import annotations

import math
from functools import cached_property
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Union

from omni_flow.control_flow.sdk.protocol import RequestKey


IDENTITY_SCHEMA_VERSION = "omni-flow/diffusion-v2/identity/v1"


class IdentityContractError(ValueError):
    """Raised when a value cannot form a stable diffusion identity."""


def _require_id(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise IdentityContractError(f"{field_name} must be a non-empty string")
    return value


def _require_generation(value: object, field_name: str = "generation") -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise IdentityContractError(f"{field_name} must be an integer")
    if value < 0:
        raise IdentityContractError(f"{field_name} must be non-negative")
    return value


FrozenScalar = Union[None, bool, int, float, str]
FrozenValue = Union[FrozenScalar, tuple["FrozenValue", ...], "FrozenParams"]


def _freeze_value(value: object, *, path: str, active: set[int]) -> FrozenValue:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise IdentityContractError(f"{path} contains a non-finite float")
        return value
    if isinstance(value, FrozenParams):
        return value
    if isinstance(value, Mapping):
        marker = id(value)
        if marker in active:
            raise IdentityContractError(f"{path} contains a reference cycle")
        active.add(marker)
        try:
            return FrozenParams._from_mapping(value, path=path, active=active)
        finally:
            active.remove(marker)
    if isinstance(value, Sequence) and not isinstance(
        value, (str, bytes, bytearray, memoryview)
    ):
        marker = id(value)
        if marker in active:
            raise IdentityContractError(f"{path} contains a reference cycle")
        active.add(marker)
        try:
            return tuple(
                _freeze_value(item, path=f"{path}[{index}]", active=active)
                for index, item in enumerate(value)
            )
        finally:
            active.remove(marker)
    raise IdentityContractError(
        f"{path} has unsupported value type {type(value).__module__}."
        f"{type(value).__qualname__}"
    )


def _thaw_value(value: FrozenValue) -> object:
    if isinstance(value, FrozenParams):
        return value.to_dict()
    if isinstance(value, tuple):
        return [_thaw_value(item) for item in value]
    return value


@dataclass(frozen=True, init=False)
class FrozenParams(Mapping[str, FrozenValue]):
    """A recursively immutable, deterministically ordered parameter mapping.

    Only JSON-like scalar, sequence, and string-keyed mapping values are
    accepted.  Input containers are copied recursively, so caller mutation can
    never change an identity after construction.
    """

    _items: tuple[tuple[str, FrozenValue], ...]

    def __init__(self, values: Mapping[str, object] | None = None) -> None:
        if values is None:
            items: tuple[tuple[str, FrozenValue], ...] = ()
        elif isinstance(values, FrozenParams):
            items = values._items
        elif isinstance(values, Mapping):
            items = self._from_mapping(values, path="params", active=set())._items
        else:
            raise IdentityContractError("params must be a mapping")
        object.__setattr__(self, "_items", items)

    @classmethod
    def _from_mapping(
        cls,
        values: Mapping[object, object],
        *,
        path: str,
        active: set[int],
    ) -> "FrozenParams":
        frozen_items: list[tuple[str, FrozenValue]] = []
        for key, value in values.items():
            if not isinstance(key, str) or not key.strip():
                raise IdentityContractError(
                    f"{path} keys must be non-empty strings"
                )
            frozen_items.append(
                (key, _freeze_value(value, path=f"{path}.{key}", active=active))
            )
        frozen_items.sort(key=lambda item: item[0])
        instance = object.__new__(cls)
        object.__setattr__(instance, "_items", tuple(frozen_items))
        return instance

    def __getitem__(self, key: str) -> FrozenValue:
        for candidate, value in self._items:
            if candidate == key:
                return value
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return (key for key, _ in self._items)

    def __len__(self) -> int:
        return len(self._items)

    def to_dict(self) -> dict[str, object]:
        return {key: _thaw_value(value) for key, value in self._items}

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> "FrozenParams":
        return cls(value)

    @cached_property
    def digest(self) -> str:
        return stable_digest("identity/frozen-params", self)


from omni_flow_data_flow_v2_native import NativeIdentityCodec, NativeIdentityError

_identity_codec = NativeIdentityCodec(FrozenParams, RequestKey)


def canonical_json(value: object) -> bytes:
    """Serialize using the original versioned native Compute identity codec."""
    try:
        return _identity_codec.canonical(value)
    except NativeIdentityError as error:
        raise IdentityContractError(str(error)) from error


def stable_digest(namespace: str, *parts: object) -> str:
    """Return the original domain-separated BLAKE2b-256 identity."""
    _require_id(namespace, "namespace")
    try:
        return _identity_codec.digest(namespace, parts)
    except NativeIdentityError as error:
        raise IdentityContractError(str(error)) from error


def _require_mapping(value: object, field_name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise IdentityContractError(f"{field_name} must be a mapping")
    if not all(isinstance(key, str) for key in value):
        raise IdentityContractError(f"{field_name} keys must be strings")
    return value  # type: ignore[return-value]


def _require_keys(
    value: Mapping[str, object],
    *,
    required: frozenset[str],
    optional: frozenset[str] = frozenset(),
) -> None:
    missing = required.difference(value)
    unknown = set(value).difference(required | optional)
    if missing:
        raise IdentityContractError(f"missing fields: {sorted(missing)!r}")
    if unknown:
        raise IdentityContractError(f"unknown fields: {sorted(unknown)!r}")


@dataclass(frozen=True)
class RequestGeneration:
    """One lifecycle incarnation of a graph request key."""

    request_key: RequestKey
    generation: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.request_key, RequestKey):
            raise IdentityContractError("request_key must be a RequestKey")
        _require_generation(self.generation)

    @cached_property
    def digest(self) -> str:
        return stable_digest("identity/request-generation", self)

    def to_dict(self) -> dict[str, object]:
        return {
            "request_key": {
                "session_id": self.request_key.session_id,
                "gc_id": self.request_key.gc_id,
            },
            "generation": self.generation,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> "RequestGeneration":
        data = _require_mapping(value, "request generation")
        _require_keys(data, required=frozenset({"request_key", "generation"}))
        request_data = _require_mapping(data["request_key"], "request_key")
        _require_keys(
            request_data, required=frozenset({"session_id", "gc_id"})
        )
        return cls(
            request_key=RequestKey(
                session_id=request_data["session_id"],  # type: ignore[arg-type]
                gc_id=request_data["gc_id"],  # type: ignore[arg-type]
            ),
            generation=data["generation"],  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class BatchRowKey:
    """Stable output/branch row identity, independent of physical batch order."""

    request_generation: RequestGeneration
    output_id: str
    branch_id: str

    def __post_init__(self) -> None:
        if not isinstance(self.request_generation, RequestGeneration):
            raise IdentityContractError(
                "request_generation must be a RequestGeneration"
            )
        _require_id(self.output_id, "output_id")
        _require_id(self.branch_id, "branch_id")

    @property
    def request_key(self) -> RequestKey:
        return self.request_generation.request_key

    @property
    def generation(self) -> int:
        return self.request_generation.generation

    @cached_property
    def digest(self) -> str:
        return stable_digest("identity/batch-row", self)

    def to_dict(self) -> dict[str, object]:
        return {
            "request_generation": self.request_generation.to_dict(),
            "output_id": self.output_id,
            "branch_id": self.branch_id,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> "BatchRowKey":
        data = _require_mapping(value, "batch row key")
        _require_keys(
            data,
            required=frozenset(
                {"request_generation", "output_id", "branch_id"}
            ),
        )
        return cls(
            request_generation=RequestGeneration.from_dict(
                _require_mapping(data["request_generation"], "request_generation")
            ),
            output_id=data["output_id"],  # type: ignore[arg-type]
            branch_id=data["branch_id"],  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class ComponentIdentity:
    """Canonical identity of one separately placeable/loadable component."""

    component_id: str
    component_kind: str
    implementation: str
    revision: str
    params: FrozenParams = field(default_factory=FrozenParams)

    def __post_init__(self) -> None:
        _require_id(self.component_id, "component_id")
        _require_id(self.component_kind, "component_kind")
        _require_id(self.implementation, "implementation")
        _require_id(self.revision, "revision")
        if not isinstance(self.params, FrozenParams):
            object.__setattr__(self, "params", FrozenParams(self.params))

    @cached_property
    def digest(self) -> str:
        return stable_digest("identity/component", self)

    def to_dict(self) -> dict[str, object]:
        return {
            "component_id": self.component_id,
            "component_kind": self.component_kind,
            "implementation": self.implementation,
            "revision": self.revision,
            "params": self.params.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> "ComponentIdentity":
        data = _require_mapping(value, "component identity")
        _require_keys(
            data,
            required=frozenset(
                {
                    "component_id",
                    "component_kind",
                    "implementation",
                    "revision",
                }
            ),
            optional=frozenset({"params"}),
        )
        raw_params = data.get("params", {})
        return cls(
            component_id=data["component_id"],  # type: ignore[arg-type]
            component_kind=data["component_kind"],  # type: ignore[arg-type]
            implementation=data["implementation"],  # type: ignore[arg-type]
            revision=data["revision"],  # type: ignore[arg-type]
            params=FrozenParams(_require_mapping(raw_params, "params")),
        )


__all__ = [
    "IDENTITY_SCHEMA_VERSION",
    "IdentityContractError",
    "RequestKey",
    "FrozenParams",
    "RequestGeneration",
    "BatchRowKey",
    "ComponentIdentity",
    "canonical_json",
    "stable_digest",
]
