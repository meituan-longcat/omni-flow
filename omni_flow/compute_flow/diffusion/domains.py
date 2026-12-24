"""Immutable execution-domain contracts for diffusion V2 leaf operations.

An execution domain describes *where and how* components execute.  It does not
contain request state, scheduler decisions, cache ownership, or backend-private
request objects.  The contracts remain standard-library-only so they can be
validated before importing an execution backend.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import PurePosixPath
import re
from typing import ClassVar

from .artifacts import normalize_dtype
from .capabilities import CapabilityError, CapabilityManifest
from .identity import stable_digest


_ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.:/-]{0,159}$")
_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:+~-]{0,127}$")
_VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+~-]{0,63}$")
_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")
_UNPINNED_VERSIONS = frozenset({"latest", "main", "master", "head"})


def _identifier(value: object, *, field_name: str) -> str:
    if not isinstance(value, str) or not _ID_RE.fullmatch(value):
        raise ValueError(f"{field_name} is not a valid identifier: {value!r}")
    return value


def _token(value: object, *, field_name: str, lower: bool = False) -> str:
    if not isinstance(value, str) or not _TOKEN_RE.fullmatch(value):
        raise ValueError(f"{field_name} is not a valid token: {value!r}")
    return value.lower() if lower else value


def _version(value: object, *, field_name: str) -> str:
    if not isinstance(value, str) or not _VERSION_RE.fullmatch(value):
        raise ValueError(f"{field_name} is not a pinned version: {value!r}")
    if value.lower() in _UNPINNED_VERSIONS:
        raise ValueError(f"{field_name} must be pinned; got {value!r}")
    return value


def _text(value: object, *, field_name: str, max_length: int = 1024) -> str:
    if not isinstance(value, str) or not value or len(value) > max_length:
        raise ValueError(f"{field_name} must be a non-empty string")
    if any(ord(char) < 32 or char.isspace() for char in value):
        raise ValueError(f"{field_name} may not contain whitespace/control characters")
    return value


def _positive_int(value: object, *, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer")
    return value


def _non_negative_int(value: object, *, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer")
    return value


def _optional_positive_int(value: object, *, field_name: str) -> int | None:
    return None if value is None else _positive_int(value, field_name=field_name)


def _strict_bool(value: object, *, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{field_name} must be a boolean")
    return value


def _reject_unknown(mapping: Mapping[str, object], allowed: set[str], *, kind: str) -> None:
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        raise ValueError(f"unknown {kind} fields: {', '.join(unknown)}")


def _unique_tokens(values: object, *, field_name: str) -> tuple[str, ...]:
    if isinstance(values, str) or not isinstance(values, (tuple, list)):
        raise TypeError(f"{field_name} must be a sequence of tokens")
    normalized = tuple(
        _token(value, field_name=f"{field_name}[]", lower=True) for value in values
    )
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"{field_name} contains duplicates")
    return tuple(sorted(normalized))


def _mapping_or_instance(value: object, cls: type, *, field_name: str):
    if isinstance(value, cls):
        return value
    if not isinstance(value, Mapping):
        raise TypeError(f"{field_name} must be {cls.__name__} or a mapping")
    return cls.from_mapping(value)


class KVAccess(str, Enum):
    """The only KV ownership modes visible to a leaf backend."""

    NONE = "NONE"
    GP_NON_OWNING_PAGED_VIEW = "GP_NON_OWNING_PAGED_VIEW"


@dataclass(frozen=True, slots=True)
class BackendRef:
    backend_id: str
    version: str
    capability_digest: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "backend_id", _identifier(self.backend_id, field_name="backend_id")
        )
        object.__setattr__(self, "version", _version(self.version, field_name="backend version"))
        if self.capability_digest and not _DIGEST_RE.fullmatch(self.capability_digest):
            raise ValueError("backend capability_digest must be a lowercase BLAKE2b-256 hex digest")

    @classmethod
    def from_mapping(cls, value: "BackendRef | Mapping[str, object]") -> "BackendRef":
        if isinstance(value, cls):
            return value
        if not isinstance(value, Mapping):
            raise TypeError("backend ref must be a mapping")
        _reject_unknown(value, {"backend_id", "version", "capability_digest"}, kind="backend ref")
        missing = {"backend_id", "version"} - set(value)
        if missing:
            raise ValueError(f"backend ref missing fields: {', '.join(sorted(missing))}")
        return cls(
            backend_id=value["backend_id"],  # type: ignore[arg-type]
            version=value["version"],  # type: ignore[arg-type]
            capability_digest=value.get("capability_digest", ""),  # type: ignore[arg-type]
        )

    def to_canonical(self) -> dict[str, object]:
        return {
            "backend_id": self.backend_id,
            "version": self.version,
            "capability_digest": self.capability_digest,
        }

    @property
    def digest(self) -> str:
        return stable_digest("diffusion-v2/backend-ref", self.to_canonical())


@dataclass(frozen=True, slots=True)
class ComponentRef:
    component_id: str
    kind: str
    weight_identity: str
    source_partition: str = "."

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "component_id", _identifier(self.component_id, field_name="component_id")
        )
        object.__setattr__(self, "kind", _identifier(self.kind, field_name="component kind"))
        object.__setattr__(
            self,
            "weight_identity",
            _text(self.weight_identity, field_name="weight_identity", max_length=2048),
        )
        partition = self.source_partition
        if not isinstance(partition, str) or not partition or "\\" in partition:
            raise ValueError("source_partition must be a canonical relative POSIX path")
        path = PurePosixPath(partition)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("source_partition must not be absolute or contain '..'")
        canonical = str(path)
        if canonical != partition:
            raise ValueError(
                f"source_partition is not canonical: {partition!r}; use {canonical!r}"
            )

    @classmethod
    def from_mapping(cls, value: "ComponentRef | Mapping[str, object]") -> "ComponentRef":
        if isinstance(value, cls):
            return value
        if not isinstance(value, Mapping):
            raise TypeError("component ref must be a mapping")
        _reject_unknown(
            value,
            {"component_id", "kind", "weight_identity", "source_partition"},
            kind="component ref",
        )
        missing = {"component_id", "kind", "weight_identity"} - set(value)
        if missing:
            raise ValueError(f"component ref missing fields: {', '.join(sorted(missing))}")
        return cls(
            component_id=value["component_id"],  # type: ignore[arg-type]
            kind=value["kind"],  # type: ignore[arg-type]
            weight_identity=value["weight_identity"],  # type: ignore[arg-type]
            source_partition=value.get("source_partition", "."),  # type: ignore[arg-type]
        )

    def to_canonical(self) -> dict[str, object]:
        return {
            "component_id": self.component_id,
            "kind": self.kind,
            "weight_identity": self.weight_identity,
            "source_partition": self.source_partition,
        }

    @property
    def digest(self) -> str:
        return stable_digest("diffusion-v2/component-ref", self.to_canonical())


@dataclass(frozen=True, slots=True)
class GroupRef:
    """A non-owning reference to one startup-created process group."""

    group_id: str
    role: str
    size: int
    ranks: tuple[int, ...]
    local_rank: int | None = None
    handle_ref: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "group_id", _identifier(self.group_id, field_name="group_id"))
        object.__setattr__(self, "role", _identifier(self.role, field_name="group role").lower())
        size = _positive_int(self.size, field_name="group size")
        if isinstance(self.ranks, (str, bytes)):
            raise TypeError("group ranks must be a sequence of integers")
        try:
            ranks = tuple(self.ranks)
        except TypeError as exc:
            raise TypeError("group ranks must be a sequence of integers") from exc
        for rank in ranks:
            _non_negative_int(rank, field_name="group rank")
        if len(ranks) != size:
            raise ValueError(f"group size {size} does not match {len(ranks)} ranks")
        if len(set(ranks)) != len(ranks):
            raise ValueError("group ranks contain duplicates")
        object.__setattr__(self, "ranks", ranks)

        if self.local_rank is not None:
            local_rank = _non_negative_int(self.local_rank, field_name="local_rank")
            if local_rank >= size:
                raise ValueError("local_rank must be smaller than group size")
        if self.handle_ref:
            _text(self.handle_ref, field_name="handle_ref")

    @classmethod
    def from_mapping(cls, value: "GroupRef | Mapping[str, object]") -> "GroupRef":
        if isinstance(value, cls):
            return value
        if not isinstance(value, Mapping):
            raise TypeError("group ref must be a mapping")
        _reject_unknown(
            value,
            {"group_id", "role", "size", "ranks", "local_rank", "handle_ref"},
            kind="group ref",
        )
        missing = {"group_id", "role", "size", "ranks"} - set(value)
        if missing:
            raise ValueError(f"group ref missing fields: {', '.join(sorted(missing))}")
        return cls(
            group_id=value["group_id"],  # type: ignore[arg-type]
            role=value["role"],  # type: ignore[arg-type]
            size=value["size"],  # type: ignore[arg-type]
            ranks=tuple(value["ranks"]),  # type: ignore[arg-type]
            local_rank=value.get("local_rank"),  # type: ignore[arg-type]
            handle_ref=value.get("handle_ref", ""),  # type: ignore[arg-type]
        )

    def to_canonical(self) -> dict[str, object]:
        return {
            "group_id": self.group_id,
            "role": self.role,
            "size": self.size,
            "ranks": list(self.ranks),
            "local_rank": self.local_rank,
            "handle_ref": self.handle_ref,
        }

    def to_topology_canonical(self) -> dict[str, object]:
        """Return only global group topology, excluding rank-local bindings."""

        return {
            "group_id": self.group_id,
            "role": self.role,
            "size": self.size,
            "ranks": list(self.ranks),
        }

    @property
    def digest(self) -> str:
        return stable_digest("diffusion-v2/group-ref", self.to_canonical())


# The longer name is kept for callers that want to make the startup ownership
# boundary explicit; both names denote the same immutable wire contract.
ProcessGroupRef = GroupRef


@dataclass(frozen=True, slots=True)
class QuantizationProfile:
    weight_format: str = "none"
    activation_format: str = "none"
    kv_format: str = "none"
    compute_dtype: str | None = None
    group_size: int | None = None

    def __post_init__(self) -> None:
        for field_name in ("weight_format", "activation_format", "kv_format"):
            object.__setattr__(
                self,
                field_name,
                _token(getattr(self, field_name), field_name=field_name, lower=True),
            )
        if self.compute_dtype is not None:
            object.__setattr__(
                self,
                "compute_dtype",
                normalize_dtype(self.compute_dtype),
            )
        group_size = _optional_positive_int(self.group_size, field_name="quant group_size")
        if group_size is not None and self.weight_format == "none":
            raise ValueError("quant group_size requires a quantized weight_format")

    @classmethod
    def from_mapping(
        cls, value: "QuantizationProfile | Mapping[str, object]"
    ) -> "QuantizationProfile":
        if isinstance(value, cls):
            return value
        if not isinstance(value, Mapping):
            raise TypeError("quantization profile must be a mapping")
        _reject_unknown(
            value,
            {"weight_format", "activation_format", "kv_format", "compute_dtype", "group_size"},
            kind="quantization profile",
        )
        return cls(**value)  # type: ignore[arg-type]

    def to_canonical(self) -> dict[str, object]:
        return {
            "weight_format": self.weight_format,
            "activation_format": self.activation_format,
            "kv_format": self.kv_format,
            "compute_dtype": self.compute_dtype,
            "group_size": self.group_size,
        }


@dataclass(frozen=True, slots=True)
class LoaderProfile:
    loader_id: str = "native"
    version: str = "1"
    format: str = "safetensors"
    shared_weight: bool = False
    follower_read_only: bool = False
    allow_partial: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "loader_id", _identifier(self.loader_id, field_name="loader_id"))
        object.__setattr__(self, "version", _version(self.version, field_name="loader version"))
        object.__setattr__(self, "format", _token(self.format, field_name="loader format", lower=True))
        for field_name in ("shared_weight", "follower_read_only", "allow_partial"):
            _strict_bool(getattr(self, field_name), field_name=field_name)
        if self.follower_read_only and not self.shared_weight:
            raise ValueError("follower_read_only requires shared_weight")
        if self.follower_read_only and self.allow_partial:
            raise ValueError("a read-only shared-weight follower cannot allow partial loading")

    @classmethod
    def from_mapping(cls, value: "LoaderProfile | Mapping[str, object]") -> "LoaderProfile":
        if isinstance(value, cls):
            return value
        if not isinstance(value, Mapping):
            raise TypeError("loader profile must be a mapping")
        _reject_unknown(
            value,
            {"loader_id", "version", "format", "shared_weight", "follower_read_only", "allow_partial"},
            kind="loader profile",
        )
        return cls(**value)  # type: ignore[arg-type]

    def to_canonical(self) -> dict[str, object]:
        return {
            "loader_id": self.loader_id,
            "version": self.version,
            "format": self.format,
            "shared_weight": self.shared_weight,
            "follower_read_only": self.follower_read_only,
            "allow_partial": self.allow_partial,
        }


@dataclass(frozen=True, slots=True)
class BatchProfile:
    """Independent admission and leaf-forward row limits.

    One admitted request may expand into multiple model rows through CFG
    branches, requested outputs, or packed modalities. Consequently
    ``max_request_batch_size`` limits scheduler requests while
    ``max_model_batch_rows`` limits the expanded executor batch.
    ``max_total_tokens`` is the sum of current query/extend positions over the
    expanded physical model rows, including CFG branches and requested outputs.
    For stream diffusion it sums only the current chunk rows, never retained
    prefix or committed history positions. It is an independent work budget and
    therefore has no numeric ordering constraint with ``max_model_batch_rows``.
    """

    max_request_batch_size: int = 1
    max_model_batch_rows: int = 1
    max_total_tokens: int = 1
    max_inflight_requests: int = 1

    def __post_init__(self) -> None:
        for field_name in (
            "max_request_batch_size",
            "max_model_batch_rows",
            "max_total_tokens",
            "max_inflight_requests",
        ):
            _positive_int(getattr(self, field_name), field_name=field_name)
        if self.max_request_batch_size > self.max_inflight_requests:
            raise ValueError(
                "max_request_batch_size cannot exceed max_inflight_requests"
            )
        if self.max_model_batch_rows < self.max_request_batch_size:
            raise ValueError(
                "max_model_batch_rows cannot be smaller than "
                "max_request_batch_size"
            )

    @classmethod
    def from_mapping(cls, value: "BatchProfile | Mapping[str, object]") -> "BatchProfile":
        if isinstance(value, cls):
            return value
        if not isinstance(value, Mapping):
            raise TypeError("batch profile must be a mapping")
        _reject_unknown(
            value,
            {
                "max_request_batch_size",
                "max_model_batch_rows",
                "max_total_tokens",
                "max_inflight_requests",
            },
            kind="batch profile",
        )
        return cls(**value)  # type: ignore[arg-type]

    def to_canonical(self) -> dict[str, object]:
        return {
            "max_request_batch_size": self.max_request_batch_size,
            "max_model_batch_rows": self.max_model_batch_rows,
            "max_total_tokens": self.max_total_tokens,
            "max_inflight_requests": self.max_inflight_requests,
        }


@dataclass(frozen=True, slots=True)
class ResourceProfile:
    device_type: str = "cuda"
    device_ids: tuple[int, ...] = (0,)
    workspace_bytes: int = 0
    reserved_memory_bytes: int = 0
    max_output_bytes: int = 1
    timeout_ms: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "device_type", _token(self.device_type, field_name="device_type", lower=True)
        )
        if isinstance(self.device_ids, (str, bytes)):
            raise TypeError("device_ids must be a sequence of integers")
        try:
            device_ids = tuple(self.device_ids)
        except TypeError as exc:
            raise TypeError("device_ids must be a sequence of integers") from exc
        for device_id in device_ids:
            _non_negative_int(device_id, field_name="device_id")
        if len(set(device_ids)) != len(device_ids):
            raise ValueError("device_ids contains duplicates")
        if self.device_type != "cpu" and not device_ids:
            raise ValueError("non-CPU resource profiles require at least one device_id")
        object.__setattr__(self, "device_ids", device_ids)
        _non_negative_int(self.workspace_bytes, field_name="workspace_bytes")
        _non_negative_int(self.reserved_memory_bytes, field_name="reserved_memory_bytes")
        _positive_int(self.max_output_bytes, field_name="max_output_bytes")
        _optional_positive_int(self.timeout_ms, field_name="timeout_ms")

    @classmethod
    def from_mapping(cls, value: "ResourceProfile | Mapping[str, object]") -> "ResourceProfile":
        if isinstance(value, cls):
            return value
        if not isinstance(value, Mapping):
            raise TypeError("resource profile must be a mapping")
        _reject_unknown(
            value,
            {
                "device_type",
                "device_ids",
                "workspace_bytes",
                "reserved_memory_bytes",
                "max_output_bytes",
                "timeout_ms",
            },
            kind="resource profile",
        )
        return cls(**value)  # type: ignore[arg-type]

    def to_canonical(self) -> dict[str, object]:
        return {
            "device_type": self.device_type,
            "device_ids": list(self.device_ids),
            "workspace_bytes": self.workspace_bytes,
            "reserved_memory_bytes": self.reserved_memory_bytes,
            "max_output_bytes": self.max_output_bytes,
            "timeout_ms": self.timeout_ms,
        }


def _empty_capabilities() -> CapabilityManifest:
    return CapabilityManifest("unbound", ())


@dataclass(frozen=True, slots=True)
class ExecutionDomainSpec:
    """Fully validated and digestible readiness-time leaf binding.

    ``digest`` is intentionally rank-local because group ``local_rank`` and
    runtime ``handle_ref`` participate in it. ``topology_digest`` identifies the
    shared global process-group topology and is equal on every participating
    rank.
    """

    domain_id: str
    backend_ref: BackendRef
    component_refs: tuple[ComponentRef, ...]
    group_refs: tuple[GroupRef, ...] = field(default_factory=tuple)
    kv_access: KVAccess = KVAccess.NONE
    quantization: QuantizationProfile = field(default_factory=QuantizationProfile)
    loader: LoaderProfile = field(default_factory=LoaderProfile)
    batch: BatchProfile = field(default_factory=BatchProfile)
    resources: ResourceProfile = field(default_factory=ResourceProfile)
    capabilities: CapabilityManifest = field(default_factory=_empty_capabilities)
    required_capabilities: tuple[str, ...] = field(default_factory=tuple)
    schema_version: str = "1"
    forward_abi_version: str = "1"
    dtype: str = "float32"
    artifact_kinds: tuple[str, ...] = field(default_factory=tuple)
    attention_layouts: tuple[str, ...] = field(default_factory=tuple)
    operator_capabilities: tuple[str, ...] = field(default_factory=tuple)
    cache_instrumentation: tuple[str, ...] = field(default_factory=tuple)
    compile_profile: str = "eager"
    offload_profile: str = "none"
    residency_profile: str = "resident"
    _digest: str = field(init=False, repr=False, compare=False)
    _topology_digest: str = field(init=False, repr=False, compare=False)

    _FIELDS: ClassVar[set[str]] = {
        "domain_id",
        "backend_ref",
        "component_refs",
        "group_refs",
        "kv_access",
        "quantization",
        "loader",
        "batch",
        "resources",
        "capabilities",
        "required_capabilities",
        "schema_version",
        "forward_abi_version",
        "dtype",
        "artifact_kinds",
        "attention_layouts",
        "operator_capabilities",
        "cache_instrumentation",
        "compile_profile",
        "offload_profile",
        "residency_profile",
    }

    def __post_init__(self) -> None:
        object.__setattr__(self, "domain_id", _identifier(self.domain_id, field_name="domain_id"))
        object.__setattr__(self, "schema_version", _version(self.schema_version, field_name="schema_version"))
        object.__setattr__(
            self,
            "forward_abi_version",
            _version(self.forward_abi_version, field_name="forward_abi_version"),
        )
        object.__setattr__(self, "dtype", normalize_dtype(self.dtype))

        backend = _mapping_or_instance(self.backend_ref, BackendRef, field_name="backend_ref")
        object.__setattr__(self, "backend_ref", backend)

        if isinstance(self.component_refs, (str, bytes)):
            raise TypeError("component_refs must be a sequence")
        components = tuple(
            _mapping_or_instance(item, ComponentRef, field_name="component_refs[]")
            for item in self.component_refs
        )
        if not components:
            raise ValueError("an execution domain requires at least one component_ref")
        component_ids = [item.component_id for item in components]
        if len(set(component_ids)) != len(component_ids):
            raise ValueError("component_refs contains duplicate component_id values")
        object.__setattr__(self, "component_refs", tuple(sorted(components, key=lambda item: item.component_id)))

        if isinstance(self.group_refs, (str, bytes)):
            raise TypeError("group_refs must be a sequence")
        groups = tuple(
            _mapping_or_instance(item, GroupRef, field_name="group_refs[]")
            for item in self.group_refs
        )
        group_ids = [item.group_id for item in groups]
        roles = [item.role for item in groups]
        if len(set(group_ids)) != len(group_ids):
            raise ValueError("group_refs contains duplicate group_id values")
        if len(set(roles)) != len(roles):
            raise ValueError("group_refs contains duplicate role values")
        world = next((item for item in groups if item.role == "world"), None)
        if world is not None:
            world_ranks = set(world.ranks)
            for group in groups:
                if not set(group.ranks).issubset(world_ranks):
                    raise ValueError(f"group {group.group_id!r} contains ranks outside world")
        object.__setattr__(self, "group_refs", tuple(sorted(groups, key=lambda item: (item.role, item.group_id))))

        try:
            kv_access = (
                self.kv_access
                if isinstance(self.kv_access, KVAccess)
                else KVAccess(str(self.kv_access).upper())
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid kv_access: {self.kv_access!r}") from exc
        object.__setattr__(self, "kv_access", kv_access)

        quantization = _mapping_or_instance(self.quantization, QuantizationProfile, field_name="quantization")
        loader = _mapping_or_instance(self.loader, LoaderProfile, field_name="loader")
        batch = _mapping_or_instance(self.batch, BatchProfile, field_name="batch")
        resources = _mapping_or_instance(self.resources, ResourceProfile, field_name="resources")
        capabilities = _mapping_or_instance(self.capabilities, CapabilityManifest, field_name="capabilities")
        object.__setattr__(self, "quantization", quantization)
        object.__setattr__(self, "loader", loader)
        object.__setattr__(self, "batch", batch)
        object.__setattr__(self, "resources", resources)
        object.__setattr__(self, "capabilities", capabilities)

        if kv_access is KVAccess.NONE and quantization.kv_format != "none":
            raise ValueError("KV quantization requires GP_NON_OWNING_PAGED_VIEW access")

        for field_name in (
            "artifact_kinds",
            "attention_layouts",
            "operator_capabilities",
            "cache_instrumentation",
        ):
            object.__setattr__(
                self,
                field_name,
                _unique_tokens(getattr(self, field_name), field_name=field_name),
            )
        for field_name in ("compile_profile", "offload_profile", "residency_profile"):
            object.__setattr__(
                self,
                field_name,
                _token(getattr(self, field_name), field_name=field_name, lower=True),
            )

        explicit_required = _unique_tokens(
            self.required_capabilities, field_name="required_capabilities"
        )
        if not explicit_required:
            raise CapabilityError(
                "ready execution domain requires explicit required_capabilities"
            )
        capability_closure = tuple(
            sorted(
                set(explicit_required).union(
                    self._derived_capability_requirements()
                )
            )
        )
        object.__setattr__(self, "required_capabilities", capability_closure)
        self.require_valid()
        canonical = self.to_canonical()
        object.__setattr__(
            self,
            "_digest",
            stable_digest("diffusion-v2/execution-domain", canonical),
        )
        object.__setattr__(
            self,
            "_topology_digest",
            stable_digest(
                "diffusion-v2/execution-domain-topology",
                {
                    "schema_version": self.schema_version,
                    "group_refs": [
                        item.to_topology_canonical() for item in self.group_refs
                    ],
                },
            ),
        )

    def _derived_capability_requirements(self) -> tuple[str, ...]:
        """Derive fail-closed readiness requirements from execution settings."""

        required: set[str] = {f"dtype.{self.dtype}"}

        for group in self.group_refs:
            if group.role != "world":
                required.add(f"parallel.{group.role}")

        if self.kv_access is KVAccess.GP_NON_OWNING_PAGED_VIEW:
            required.add("kv.paged_view")

        for axis, quant_format in (
            ("weight", self.quantization.weight_format),
            ("activation", self.quantization.activation_format),
            ("kv", self.quantization.kv_format),
        ):
            if quant_format != "none":
                required.add(f"quant.{axis}.{quant_format}")

        if self.loader.shared_weight:
            required.add("weights.shared")
        if self.loader.follower_read_only:
            required.add("weights.shared.read_only")

        required.update(
            f"operator.{operator}" for operator in self.operator_capabilities
        )
        for instrumentation in self.cache_instrumentation:
            normalized = instrumentation.replace("_", ".")
            if normalized.startswith("cache."):
                normalized = normalized.removeprefix("cache.")
            required.add(f"cache.{normalized}")
        required.update(
            f"attention.layout.{layout}" for layout in self.attention_layouts
        )

        if self.compile_profile != "eager":
            required.add(f"compile.{self.compile_profile}")
        if self.offload_profile != "none":
            required.add(f"offload.{self.offload_profile}")
        if self.residency_profile != "resident":
            required.add(f"residency.{self.residency_profile}")

        return tuple(sorted(required))

    @classmethod
    def from_mapping(
        cls, value: "ExecutionDomainSpec | Mapping[str, object]"
    ) -> "ExecutionDomainSpec":
        if isinstance(value, cls):
            return value
        if not isinstance(value, Mapping):
            raise TypeError("execution domain must be a mapping")
        _reject_unknown(value, cls._FIELDS, kind="execution domain")
        missing = {
            "domain_id",
            "backend_ref",
            "component_refs",
            "capabilities",
            "required_capabilities",
        } - set(value)
        if missing:
            raise ValueError(f"execution domain missing fields: {', '.join(sorted(missing))}")

        data = dict(value)
        data["backend_ref"] = BackendRef.from_mapping(data["backend_ref"])  # type: ignore[arg-type]
        components = data["component_refs"]
        if isinstance(components, (str, bytes)) or not isinstance(components, (tuple, list)):
            raise TypeError("component_refs must be a sequence")
        data["component_refs"] = tuple(ComponentRef.from_mapping(item) for item in components)
        groups = data.get("group_refs", ())
        if isinstance(groups, (str, bytes)) or not isinstance(groups, (tuple, list)):
            raise TypeError("group_refs must be a sequence")
        data["group_refs"] = tuple(GroupRef.from_mapping(item) for item in groups)
        if "quantization" in data:
            data["quantization"] = QuantizationProfile.from_mapping(data["quantization"])  # type: ignore[arg-type]
        if "loader" in data:
            data["loader"] = LoaderProfile.from_mapping(data["loader"])  # type: ignore[arg-type]
        if "batch" in data:
            data["batch"] = BatchProfile.from_mapping(data["batch"])  # type: ignore[arg-type]
        if "resources" in data:
            data["resources"] = ResourceProfile.from_mapping(data["resources"])  # type: ignore[arg-type]
        if "capabilities" in data:
            raw_capabilities = data["capabilities"]
            if isinstance(raw_capabilities, CapabilityManifest):
                pass
            elif isinstance(raw_capabilities, Mapping):
                manifest_name = (
                    None
                    if "name" in raw_capabilities
                    else f"{data['domain_id']}/capabilities"
                )
                data["capabilities"] = CapabilityManifest.from_mapping(
                    raw_capabilities, name=manifest_name
                )
            else:
                raise TypeError("capabilities must be CapabilityManifest or a mapping")
        domain = cls(**data)  # type: ignore[arg-type]
        return domain.require_valid()

    def require_valid(self) -> "ExecutionDomainSpec":
        """Reject any ready binding without complete capability evidence."""

        if not self.backend_ref.capability_digest:
            raise CapabilityError(
                "ready execution domain requires backend capability_digest"
            )
        if not self.capabilities.capabilities:
            raise CapabilityError(
                "ready execution domain requires a non-empty capability manifest"
            )
        if not self.required_capabilities:
            raise CapabilityError(
                "ready execution domain requires required_capabilities"
            )

        groups_by_role = {group.role: group for group in self.group_refs}
        bound_global_ranks: dict[int, list[str]] = {}
        for group in self.group_refs:
            if group.local_rank is None:
                raise CapabilityError(
                    f"ready group {group.role!r} requires local_rank"
                )
            if not group.handle_ref:
                raise CapabilityError(
                    f"ready group {group.role!r} requires handle_ref"
                )
            global_rank = group.ranks[group.local_rank]
            bound_global_ranks.setdefault(global_rank, []).append(group.role)

        if len(bound_global_ranks) > 1:
            bindings = ", ".join(
                f"global rank {rank}: {','.join(sorted(roles))}"
                for rank, roles in sorted(bound_global_ranks.items())
            )
            raise CapabilityError(
                "all ready process groups must bind the same global rank; "
                + bindings
            )

        for capability in self.required_capabilities:
            if not capability.startswith("parallel."):
                continue
            role = capability.removeprefix("parallel.")
            if role != "world" and role not in groups_by_role:
                raise CapabilityError(
                    f"required capability {capability!r} requires a corresponding "
                    f"{role!r} group"
                )

        if "operator.moe" in self.required_capabilities and "ep" not in groups_by_role:
            raise CapabilityError("operator.moe requires an 'ep' group")

        self.capabilities.require(self.required_capabilities)
        return self

    def component(self, component_id: str) -> ComponentRef:
        component_id = _identifier(component_id, field_name="component_id")
        for component in self.component_refs:
            if component.component_id == component_id:
                return component
        raise KeyError(component_id)

    def group(self, role: str) -> GroupRef | None:
        role = _identifier(role, field_name="group role").lower()
        return next((group for group in self.group_refs if group.role == role), None)

    @property
    def digest(self) -> str:
        """Rank-local binding digest, including local rank and runtime handles."""

        return self._digest

    @property
    def topology_digest(self) -> str:
        """Global process-group topology digest, identical across local bindings."""

        return self._topology_digest

    def to_canonical(self) -> dict[str, object]:
        return {
            "domain_id": self.domain_id,
            "schema_version": self.schema_version,
            "backend_ref": self.backend_ref.to_canonical(),
            "component_refs": [item.to_canonical() for item in self.component_refs],
            "group_refs": [item.to_canonical() for item in self.group_refs],
            "kv_access": self.kv_access.value,
            "quantization": self.quantization.to_canonical(),
            "loader": self.loader.to_canonical(),
            "batch": self.batch.to_canonical(),
            "resources": self.resources.to_canonical(),
            "capabilities": self.capabilities.to_canonical(),
            "required_capabilities": list(self.required_capabilities),
            "forward_abi_version": self.forward_abi_version,
            "dtype": self.dtype,
            "artifact_kinds": list(self.artifact_kinds),
            "attention_layouts": list(self.attention_layouts),
            "operator_capabilities": list(self.operator_capabilities),
            "cache_instrumentation": list(self.cache_instrumentation),
            "compile_profile": self.compile_profile,
            "offload_profile": self.offload_profile,
            "residency_profile": self.residency_profile,
        }

    def to_dict(self) -> dict[str, object]:
        """Return the strict wire mapping consumed by :mod:`diffusion_v2.config`."""

        return self.to_canonical()


__all__ = [
    "BackendRef",
    "BatchProfile",
    "ComponentRef",
    "ExecutionDomainSpec",
    "GroupRef",
    "KVAccess",
    "LoaderProfile",
    "ProcessGroupRef",
    "QuantizationProfile",
    "ResourceProfile",
]
