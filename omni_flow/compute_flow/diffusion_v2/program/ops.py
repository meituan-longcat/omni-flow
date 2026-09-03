# SPDX-License-Identifier: Apache-2.0
"""Immutable operation contracts for the diffusion V2 program IR.

This module contains data only.  It deliberately has no handler callable,
tensor runtime, scheduler, or backend-private request type.  A later executor
binds a validated ``OperationSpec`` to a separately registered implementation.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, ClassVar

from ..artifacts import ArtifactSpec
from ..identity import FrozenParams, stable_digest

_ID_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.:/-]{0,159}$")
_VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+~-]{0,63}$")
_UNPINNED = frozenset({"latest", "main", "master", "head"})


class OperationContractError(ValueError):
    """Raised when an operation contract is ambiguous or unsafe."""


def _identifier(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not _ID_RE.fullmatch(value):
        raise OperationContractError(
            f"{field_name} is not a valid identifier: {value!r}"
        )
    return value


def _version(value: object, field_name: str = "version") -> str:
    if not isinstance(value, str) or not _VERSION_RE.fullmatch(value):
        raise OperationContractError(f"{field_name} is not a pinned version: {value!r}")
    if value.lower() in _UNPINNED:
        raise OperationContractError(f"{field_name} must be pinned")
    return value


def _boolean(value: object, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise OperationContractError(f"{field_name} must be a boolean")
    return value


def _non_negative(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise OperationContractError(f"{field_name} must be a non-negative integer")
    return value


def _positive(value: object, field_name: str) -> int:
    result = _non_negative(value, field_name)
    if result == 0:
        raise OperationContractError(f"{field_name} must be positive")
    return result


def _mapping(value: object, field_name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise OperationContractError(f"{field_name} must be a string-keyed mapping")
    return value  # type: ignore[return-value]


def _sequence(value: object, field_name: str) -> Sequence[Any]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise OperationContractError(f"{field_name} must be a sequence")
    return value


def _strict(
    value: object,
    field_name: str,
    required: set[str] | frozenset[str],
    optional: set[str] | frozenset[str] = frozenset(),
) -> dict[str, object]:
    data = dict(_mapping(value, field_name))
    missing = sorted(set(required) - set(data))
    unknown = sorted(set(data) - set(required) - set(optional))
    if missing:
        raise OperationContractError(
            f"missing {field_name} fields: {', '.join(missing)}"
        )
    if unknown:
        raise OperationContractError(
            f"unknown {field_name} fields: {', '.join(unknown)}"
        )
    return data


def _enum(enum_type: type[Enum], value: object, field_name: str) -> Enum:
    if isinstance(value, enum_type):
        return value
    if not isinstance(value, str):
        raise OperationContractError(f"{field_name} must be a string enum value")
    try:
        return enum_type(value)
    except ValueError as exc:
        raise OperationContractError(f"unsupported {field_name}: {value!r}") from exc


def _tokens(value: object, field_name: str) -> tuple[str, ...]:
    values = tuple(
        _identifier(item, f"{field_name}[]").lower()
        for item in _sequence(value, field_name)
    )
    if len(set(values)) != len(values):
        raise OperationContractError(f"{field_name} contains duplicates")
    return tuple(sorted(values))


def _frozen(value: object, field_name: str) -> FrozenParams:
    if isinstance(value, FrozenParams):
        return value
    try:
        return FrozenParams(_mapping(value, field_name))
    except ValueError as exc:
        raise OperationContractError(str(exc)) from exc


class OperationScope(str, Enum):
    REQUEST = "request"
    OUTPUT = "output"
    CHUNK = "chunk"
    REFINEMENT = "refinement"
    STEP = "step"
    BRANCH = "branch"


class EffectKind(str, Enum):
    PURE = "pure"
    SCRATCH_WRITE = "scratch_write"
    CACHE_READ = "cache_read"
    CACHE_PUBLISH = "cache_publish"
    HISTORY_APPEND = "history_append"
    EXTERNAL_IO = "external_io"
    PROVISIONAL_EMIT = "provisional_emit"
    DURABLE_EMIT = "durable_emit"
    TERMINAL_EMIT = "terminal_emit"
    RESOURCE_ACQUIRE = "resource_acquire"
    RESOURCE_RELEASE = "resource_release"
    ABORT_SAFE_POINT = "abort_safe_point"
    CANONICAL_FORWARD = "canonical_forward"
    COMMIT_ACK = "commit_ack"
    CLEANUP = "cleanup"


class OutputDisposition(str, Enum):
    NONE = "none"
    PROVISIONAL = "provisional"
    DURABLE = "durable"
    TERMINAL = "terminal"


@dataclass(frozen=True, slots=True)
class BatchContract:
    fusible: bool = False
    compatibility_fields: tuple[str, ...] = ()
    stable_row_identity: bool = True
    allows_variable_shape: bool = False
    allows_variable_timestep: bool = False
    max_rows: int = 1

    def __post_init__(self) -> None:
        for name in (
            "fusible",
            "stable_row_identity",
            "allows_variable_shape",
            "allows_variable_timestep",
        ):
            _boolean(getattr(self, name), name)
        object.__setattr__(
            self,
            "compatibility_fields",
            _tokens(self.compatibility_fields, "compatibility_fields"),
        )
        _positive(self.max_rows, "max_rows")
        if self.fusible and not self.stable_row_identity:
            raise OperationContractError(
                "fusible operations require stable row identity"
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "fusible": self.fusible,
            "compatibility_fields": list(self.compatibility_fields),
            "stable_row_identity": self.stable_row_identity,
            "allows_variable_shape": self.allows_variable_shape,
            "allows_variable_timestep": self.allows_variable_timestep,
            "max_rows": self.max_rows,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> BatchContract:
        data = _strict(
            value,
            "batch contract",
            set(),
            {
                "fusible",
                "compatibility_fields",
                "stable_row_identity",
                "allows_variable_shape",
                "allows_variable_timestep",
                "max_rows",
            },
        )
        return cls(
            fusible=data.get("fusible", False),  # type: ignore[arg-type]
            compatibility_fields=tuple(
                _sequence(data.get("compatibility_fields", ()), "compatibility_fields")
            ),
            stable_row_identity=data.get("stable_row_identity", True),  # type: ignore[arg-type]
            allows_variable_shape=data.get("allows_variable_shape", False),  # type: ignore[arg-type]
            allows_variable_timestep=data.get("allows_variable_timestep", False),  # type: ignore[arg-type]
            max_rows=data.get("max_rows", 1),  # type: ignore[arg-type]
        )


@dataclass(frozen=True, slots=True)
class ParallelContract:
    group_roles: tuple[str, ...] = ()
    collective_signature: tuple[str, ...] = ()
    rank_convergent: bool = True
    output_rank: str = "all"

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "group_roles", _tokens(self.group_roles, "group_roles")
        )
        signatures = tuple(
            _identifier(item, "collective_signature[]")
            for item in _sequence(self.collective_signature, "collective_signature")
        )
        object.__setattr__(self, "collective_signature", signatures)
        _boolean(self.rank_convergent, "rank_convergent")
        _identifier(self.output_rank, "output_rank")
        if signatures and not self.group_roles:
            raise OperationContractError("collective signature requires group_roles")
        if signatures and not self.rank_convergent:
            raise OperationContractError(
                "collective operations must be rank-convergent"
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "group_roles": list(self.group_roles),
            "collective_signature": list(self.collective_signature),
            "rank_convergent": self.rank_convergent,
            "output_rank": self.output_rank,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> ParallelContract:
        data = _strict(
            value,
            "parallel contract",
            set(),
            {"group_roles", "collective_signature", "rank_convergent", "output_rank"},
        )
        return cls(
            group_roles=tuple(_sequence(data.get("group_roles", ()), "group_roles")),
            collective_signature=tuple(
                _sequence(data.get("collective_signature", ()), "collective_signature")
            ),
            rank_convergent=data.get("rank_convergent", True),  # type: ignore[arg-type]
            output_rank=data.get("output_rank", "all"),  # type: ignore[arg-type]
        )


@dataclass(frozen=True, slots=True)
class CacheContract:
    read_namespaces: tuple[str, ...] = ()
    write_namespaces: tuple[str, ...] = ()
    identity_fields: tuple[str, ...] = ()
    invalidation_fields: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in (
            "read_namespaces",
            "write_namespaces",
            "identity_fields",
            "invalidation_fields",
        ):
            object.__setattr__(self, name, _tokens(getattr(self, name), name))
        if self.write_namespaces and not self.identity_fields:
            raise OperationContractError("cache writes require identity_fields")
        if self.write_namespaces and not self.invalidation_fields:
            raise OperationContractError("cache writes require invalidation_fields")

    def to_dict(self) -> dict[str, object]:
        return {
            "read_namespaces": list(self.read_namespaces),
            "write_namespaces": list(self.write_namespaces),
            "identity_fields": list(self.identity_fields),
            "invalidation_fields": list(self.invalidation_fields),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> CacheContract:
        data = _strict(
            value,
            "cache contract",
            set(),
            {
                "read_namespaces",
                "write_namespaces",
                "identity_fields",
                "invalidation_fields",
            },
        )
        return cls(
            read_namespaces=tuple(
                _sequence(data.get("read_namespaces", ()), "read_namespaces")
            ),
            write_namespaces=tuple(
                _sequence(data.get("write_namespaces", ()), "write_namespaces")
            ),
            identity_fields=tuple(
                _sequence(data.get("identity_fields", ()), "identity_fields")
            ),
            invalidation_fields=tuple(
                _sequence(data.get("invalidation_fields", ()), "invalidation_fields")
            ),
        )


@dataclass(frozen=True, slots=True)
class RNGContract:
    streams: tuple[str, ...] = ()
    values_per_row: int = 0
    branch_stable: bool = True
    retry_stable: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "streams", _tokens(self.streams, "rng streams"))
        _non_negative(self.values_per_row, "values_per_row")
        _boolean(self.branch_stable, "branch_stable")
        _boolean(self.retry_stable, "retry_stable")
        if self.streams and self.values_per_row == 0:
            raise OperationContractError(
                "RNG streams require a non-zero consumption contract"
            )
        if not self.streams and self.values_per_row:
            raise OperationContractError("RNG consumption requires named streams")

    def to_dict(self) -> dict[str, object]:
        return {
            "streams": list(self.streams),
            "values_per_row": self.values_per_row,
            "branch_stable": self.branch_stable,
            "retry_stable": self.retry_stable,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> RNGContract:
        data = _strict(
            value,
            "rng contract",
            set(),
            {"streams", "values_per_row", "branch_stable", "retry_stable"},
        )
        return cls(
            streams=tuple(_sequence(data.get("streams", ()), "streams")),
            values_per_row=data.get("values_per_row", 0),  # type: ignore[arg-type]
            branch_stable=data.get("branch_stable", True),  # type: ignore[arg-type]
            retry_stable=data.get("retry_stable", True),  # type: ignore[arg-type]
        )


@dataclass(frozen=True, slots=True)
class AbortContract:
    safe_point: bool = False
    collective_safe: bool = True
    idempotent: bool = True
    compensation: str | None = None

    def __post_init__(self) -> None:
        _boolean(self.safe_point, "safe_point")
        _boolean(self.collective_safe, "collective_safe")
        _boolean(self.idempotent, "idempotent")
        if self.compensation is not None:
            _identifier(self.compensation, "compensation")
        if not self.idempotent and self.compensation is None:
            raise OperationContractError(
                "non-idempotent operation requires compensation"
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "safe_point": self.safe_point,
            "collective_safe": self.collective_safe,
            "idempotent": self.idempotent,
            "compensation": self.compensation,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> AbortContract:
        data = _strict(
            value,
            "abort contract",
            set(),
            {"safe_point", "collective_safe", "idempotent", "compensation"},
        )
        return cls(
            safe_point=data.get("safe_point", False),  # type: ignore[arg-type]
            collective_safe=data.get("collective_safe", True),  # type: ignore[arg-type]
            idempotent=data.get("idempotent", True),  # type: ignore[arg-type]
            compensation=data.get("compensation"),  # type: ignore[arg-type]
        )


@dataclass(frozen=True, slots=True)
class ResourceContract:
    current_tokens: int = 0
    peak_device_bytes: int = 0
    workspace_bytes: int = 0
    output_bytes: int = 0
    estimator: str = "static"

    def __post_init__(self) -> None:
        for name in (
            "current_tokens",
            "peak_device_bytes",
            "workspace_bytes",
            "output_bytes",
        ):
            _non_negative(getattr(self, name), name)
        _identifier(self.estimator, "estimator")

    def to_dict(self) -> dict[str, object]:
        return {
            "current_tokens": self.current_tokens,
            "peak_device_bytes": self.peak_device_bytes,
            "workspace_bytes": self.workspace_bytes,
            "output_bytes": self.output_bytes,
            "estimator": self.estimator,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> ResourceContract:
        data = _strict(
            value,
            "resource contract",
            set(),
            {
                "current_tokens",
                "peak_device_bytes",
                "workspace_bytes",
                "output_bytes",
                "estimator",
            },
        )
        return cls(**data)  # type: ignore[arg-type]


@dataclass(frozen=True, slots=True)
class CompileContract:
    modes: tuple[str, ...] = ("eager",)
    dynamic_shapes: bool = False
    bucket_fields: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "modes", _tokens(self.modes, "compile modes"))
        if not self.modes:
            raise OperationContractError("compile modes must not be empty")
        _boolean(self.dynamic_shapes, "dynamic_shapes")
        object.__setattr__(
            self, "bucket_fields", _tokens(self.bucket_fields, "bucket_fields")
        )
        if "cuda_graph" in self.modes and not self.bucket_fields:
            raise OperationContractError("cuda_graph mode requires bucket_fields")

    def to_dict(self) -> dict[str, object]:
        return {
            "modes": list(self.modes),
            "dynamic_shapes": self.dynamic_shapes,
            "bucket_fields": list(self.bucket_fields),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> CompileContract:
        data = _strict(
            value,
            "compile contract",
            set(),
            {"modes", "dynamic_shapes", "bucket_fields"},
        )
        return cls(
            modes=tuple(_sequence(data.get("modes", ("eager",)), "modes")),
            dynamic_shapes=data.get("dynamic_shapes", False),  # type: ignore[arg-type]
            bucket_fields=tuple(
                _sequence(data.get("bucket_fields", ()), "bucket_fields")
            ),
        )


@dataclass(frozen=True, slots=True)
class OutputContract:
    disposition: OutputDisposition = OutputDisposition.NONE
    requires_commit_ack: bool = False
    max_bytes: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "disposition",
            _enum(OutputDisposition, self.disposition, "output disposition"),
        )
        _boolean(self.requires_commit_ack, "requires_commit_ack")
        _non_negative(self.max_bytes, "max_bytes")
        if (
            self.disposition is OutputDisposition.PROVISIONAL
            and self.requires_commit_ack
        ):
            raise OperationContractError("provisional output cannot require commit ACK")

    def to_dict(self) -> dict[str, object]:
        return {
            "disposition": self.disposition.value,
            "requires_commit_ack": self.requires_commit_ack,
            "max_bytes": self.max_bytes,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> OutputContract:
        data = _strict(
            value,
            "output contract",
            set(),
            {"disposition", "requires_commit_ack", "max_bytes"},
        )
        return cls(
            disposition=data.get("disposition", OutputDisposition.NONE.value),  # type: ignore[arg-type]
            requires_commit_ack=data.get("requires_commit_ack", False),  # type: ignore[arg-type]
            max_bytes=data.get("max_bytes", 0),  # type: ignore[arg-type]
        )


@dataclass(frozen=True, slots=True)
class OperationSpec:
    """One backend-neutral operation invocation schema."""

    op_id: str
    kind: str
    version: str
    inputs: tuple[ArtifactSpec, ...] = ()
    outputs: tuple[ArtifactSpec, ...] = ()
    scope: OperationScope = OperationScope.REQUEST
    effects: tuple[EffectKind, ...] = (EffectKind.PURE,)
    execution_domain_id: str | None = None
    component_ids: tuple[str, ...] = ()
    required_capabilities: tuple[str, ...] = ()
    batch: BatchContract = field(default_factory=BatchContract)
    parallel: ParallelContract = field(default_factory=ParallelContract)
    cache: CacheContract = field(default_factory=CacheContract)
    rng: RNGContract = field(default_factory=RNGContract)
    abort: AbortContract = field(default_factory=AbortContract)
    resources: ResourceContract = field(default_factory=ResourceContract)
    compile: CompileContract = field(default_factory=CompileContract)
    output: OutputContract = field(default_factory=OutputContract)
    metadata: FrozenParams = field(default_factory=FrozenParams)
    _digest: str = field(init=False, compare=False, repr=False)

    _FIELDS: ClassVar[frozenset[str]] = frozenset(
        {
            "op_id",
            "kind",
            "version",
            "inputs",
            "outputs",
            "scope",
            "effects",
            "execution_domain_id",
            "component_ids",
            "required_capabilities",
            "batch",
            "parallel",
            "cache",
            "rng",
            "abort",
            "resources",
            "compile",
            "output",
            "metadata",
        }
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "op_id", _identifier(self.op_id, "op_id"))
        object.__setattr__(
            self, "kind", _identifier(self.kind, "operation kind").lower()
        )
        object.__setattr__(self, "version", _version(self.version))
        for name in ("inputs", "outputs"):
            values = tuple(_sequence(getattr(self, name), name))
            if not all(isinstance(item, ArtifactSpec) for item in values):
                values = tuple(
                    item
                    if isinstance(item, ArtifactSpec)
                    else ArtifactSpec.from_dict(_mapping(item, f"{name}[]"))
                    for item in values
                )
            artifact_names = [item.name for item in values]
            if len(set(artifact_names)) != len(artifact_names):
                raise OperationContractError(
                    f"{name} contains duplicate artifact names"
                )
            object.__setattr__(self, name, values)
        object.__setattr__(self, "scope", _enum(OperationScope, self.scope, "scope"))
        effects = tuple(
            _enum(EffectKind, item, "effect")
            for item in _sequence(self.effects, "effects")
        )
        if not effects or len(set(effects)) != len(effects):
            raise OperationContractError("effects must be non-empty and unique")
        effects = tuple(sorted(effects, key=lambda item: item.value))
        if EffectKind.PURE in effects and len(effects) != 1:
            raise OperationContractError("pure cannot be combined with side effects")
        object.__setattr__(self, "effects", effects)
        if self.execution_domain_id is not None:
            object.__setattr__(
                self,
                "execution_domain_id",
                _identifier(self.execution_domain_id, "execution_domain_id"),
            )
        object.__setattr__(
            self, "component_ids", _tokens(self.component_ids, "component_ids")
        )
        object.__setattr__(
            self,
            "required_capabilities",
            _tokens(self.required_capabilities, "required_capabilities"),
        )
        nested = {
            "batch": BatchContract,
            "parallel": ParallelContract,
            "cache": CacheContract,
            "rng": RNGContract,
            "abort": AbortContract,
            "resources": ResourceContract,
            "compile": CompileContract,
            "output": OutputContract,
        }
        for name, contract_type in nested.items():
            value = getattr(self, name)
            if not isinstance(value, contract_type):
                object.__setattr__(
                    self, name, contract_type.from_dict(_mapping(value, name))
                )
        object.__setattr__(self, "metadata", _frozen(self.metadata, "metadata"))
        if EffectKind.CACHE_READ in effects and not self.cache.read_namespaces:
            raise OperationContractError("cache_read effect requires read_namespaces")
        if (
            EffectKind.CACHE_PUBLISH in effects or EffectKind.HISTORY_APPEND in effects
        ) and not self.cache.write_namespaces:
            raise OperationContractError(
                "cache/history write effect requires write_namespaces"
            )
        if (
            EffectKind.CACHE_PUBLISH in effects or EffectKind.HISTORY_APPEND in effects
        ) and (self.abort.idempotent or self.abort.compensation is None):
            raise OperationContractError(
                "cache/history publish must be non-idempotent with explicit compensation"
            )
        expected_output_effect = {
            OutputDisposition.NONE: None,
            OutputDisposition.PROVISIONAL: EffectKind.PROVISIONAL_EMIT,
            OutputDisposition.DURABLE: EffectKind.DURABLE_EMIT,
            OutputDisposition.TERMINAL: EffectKind.TERMINAL_EMIT,
        }[self.output.disposition]
        if expected_output_effect is not None and expected_output_effect not in effects:
            raise OperationContractError(
                f"{self.output.disposition.value} output requires {expected_output_effect.value} effect"
            )
        output_effects = {
            EffectKind.PROVISIONAL_EMIT,
            EffectKind.DURABLE_EMIT,
            EffectKind.TERMINAL_EMIT,
        }.intersection(effects)
        if self.output.disposition is OutputDisposition.NONE and output_effects:
            raise OperationContractError(
                "output effect requires a matching OutputContract"
            )
        if len(output_effects) > 1:
            raise OperationContractError(
                "an operation may have only one output disposition"
            )
        if self.parallel.collective_signature and not self.abort.collective_safe:
            raise OperationContractError(
                "collective operation must be abort-collective-safe"
            )
        object.__setattr__(
            self,
            "_digest",
            stable_digest("diffusion-v2/operation-spec", self.to_dict()),
        )

    @property
    def digest(self) -> str:
        return self._digest

    def to_dict(self) -> dict[str, object]:
        return {
            "op_id": self.op_id,
            "kind": self.kind,
            "version": self.version,
            "inputs": [item.to_dict() for item in self.inputs],
            "outputs": [item.to_dict() for item in self.outputs],
            "scope": self.scope.value,
            "effects": [item.value for item in self.effects],
            "execution_domain_id": self.execution_domain_id,
            "component_ids": list(self.component_ids),
            "required_capabilities": list(self.required_capabilities),
            "batch": self.batch.to_dict(),
            "parallel": self.parallel.to_dict(),
            "cache": self.cache.to_dict(),
            "rng": self.rng.to_dict(),
            "abort": self.abort.to_dict(),
            "resources": self.resources.to_dict(),
            "compile": self.compile.to_dict(),
            "output": self.output.to_dict(),
            "metadata": self.metadata.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> OperationSpec:
        data = _strict(
            value,
            "operation spec",
            {"op_id", "kind", "version"},
            cls._FIELDS - {"op_id", "kind", "version"},
        )
        return cls(
            op_id=data["op_id"],  # type: ignore[arg-type]
            kind=data["kind"],  # type: ignore[arg-type]
            version=data["version"],  # type: ignore[arg-type]
            inputs=tuple(
                ArtifactSpec.from_dict(_mapping(item, "inputs[]"))
                for item in _sequence(data.get("inputs", ()), "inputs")
            ),
            outputs=tuple(
                ArtifactSpec.from_dict(_mapping(item, "outputs[]"))
                for item in _sequence(data.get("outputs", ()), "outputs")
            ),
            scope=data.get("scope", OperationScope.REQUEST.value),  # type: ignore[arg-type]
            effects=tuple(
                _sequence(data.get("effects", (EffectKind.PURE.value,)), "effects")
            ),
            execution_domain_id=data.get("execution_domain_id"),  # type: ignore[arg-type]
            component_ids=tuple(
                _sequence(data.get("component_ids", ()), "component_ids")
            ),
            required_capabilities=tuple(
                _sequence(
                    data.get("required_capabilities", ()), "required_capabilities"
                )
            ),
            batch=BatchContract.from_dict(_mapping(data.get("batch", {}), "batch")),
            parallel=ParallelContract.from_dict(
                _mapping(data.get("parallel", {}), "parallel")
            ),
            cache=CacheContract.from_dict(_mapping(data.get("cache", {}), "cache")),
            rng=RNGContract.from_dict(_mapping(data.get("rng", {}), "rng")),
            abort=AbortContract.from_dict(_mapping(data.get("abort", {}), "abort")),
            resources=ResourceContract.from_dict(
                _mapping(data.get("resources", {}), "resources")
            ),
            compile=CompileContract.from_dict(
                _mapping(data.get("compile", {}), "compile")
            ),
            output=OutputContract.from_dict(_mapping(data.get("output", {}), "output")),
            metadata=_frozen(data.get("metadata", {}), "metadata"),
        )


@dataclass(frozen=True, slots=True)
class OperationDefinition:
    """Catalog entry describing which data-only specs a handler family accepts."""

    kind: str
    version: str
    allowed_scopes: tuple[OperationScope, ...]
    allowed_effects: tuple[EffectKind, ...]
    requires_execution_domain: bool = True
    required_capabilities: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "kind", _identifier(self.kind, "definition kind").lower()
        )
        object.__setattr__(self, "version", _version(self.version))
        scopes = tuple(
            _enum(OperationScope, item, "allowed scope")
            for item in _sequence(self.allowed_scopes, "allowed_scopes")
        )
        effects = tuple(
            _enum(EffectKind, item, "allowed effect")
            for item in _sequence(self.allowed_effects, "allowed_effects")
        )
        if not scopes or not effects:
            raise OperationContractError(
                "operation definition scopes/effects must not be empty"
            )
        object.__setattr__(
            self,
            "allowed_scopes",
            tuple(sorted(set(scopes), key=lambda item: item.value)),
        )
        object.__setattr__(
            self,
            "allowed_effects",
            tuple(sorted(set(effects), key=lambda item: item.value)),
        )
        _boolean(self.requires_execution_domain, "requires_execution_domain")
        object.__setattr__(
            self,
            "required_capabilities",
            _tokens(self.required_capabilities, "definition required_capabilities"),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "version": self.version,
            "allowed_scopes": [item.value for item in self.allowed_scopes],
            "allowed_effects": [item.value for item in self.allowed_effects],
            "requires_execution_domain": self.requires_execution_domain,
            "required_capabilities": list(self.required_capabilities),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> OperationDefinition:
        data = _strict(
            value,
            "operation definition",
            {"kind", "version", "allowed_scopes", "allowed_effects"},
            {"requires_execution_domain", "required_capabilities"},
        )
        return cls(
            kind=data["kind"],  # type: ignore[arg-type]
            version=data["version"],  # type: ignore[arg-type]
            allowed_scopes=tuple(_sequence(data["allowed_scopes"], "allowed_scopes")),
            allowed_effects=tuple(
                _sequence(data["allowed_effects"], "allowed_effects")
            ),
            requires_execution_domain=data.get("requires_execution_domain", True),  # type: ignore[arg-type]
            required_capabilities=tuple(
                _sequence(
                    data.get("required_capabilities", ()),
                    "required_capabilities",
                )
            ),
        )


@dataclass(frozen=True, slots=True)
class OperationCatalog:
    """Immutable, versioned operation registry with no executable callbacks."""

    name: str
    definitions: tuple[OperationDefinition, ...]
    schema_version: str = "1"

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _identifier(self.name, "catalog name"))
        object.__setattr__(
            self, "schema_version", _version(self.schema_version, "schema_version")
        )
        definitions = tuple(_sequence(self.definitions, "definitions"))
        if not definitions or not all(
            isinstance(item, OperationDefinition) for item in definitions
        ):
            raise OperationContractError("catalog requires OperationDefinition entries")
        keys = [(item.kind, item.version) for item in definitions]
        if len(set(keys)) != len(keys):
            raise OperationContractError(
                "catalog contains duplicate kind/version entries"
            )
        if any(item.kind.startswith("system.") for item in definitions):
            raise OperationContractError(
                "system.* operation kinds are compiler-reserved"
            )
        object.__setattr__(
            self,
            "definitions",
            tuple(sorted(definitions, key=lambda item: (item.kind, item.version))),
        )

    @property
    def digest(self) -> str:
        return stable_digest("diffusion-v2/operation-catalog", self.to_dict())

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "schema_version": self.schema_version,
            "definitions": [item.to_dict() for item in self.definitions],
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> OperationCatalog:
        data = _strict(
            value,
            "operation catalog",
            {"name", "schema_version", "definitions"},
        )
        return cls(
            name=data["name"],  # type: ignore[arg-type]
            schema_version=data["schema_version"],  # type: ignore[arg-type]
            definitions=tuple(
                OperationDefinition.from_dict(_mapping(item, "definitions[]"))
                for item in _sequence(data["definitions"], "definitions")
            ),
        )

    def definition_for(self, operation: OperationSpec) -> OperationDefinition:
        for definition in self.definitions:
            if (
                definition.kind == operation.kind
                and definition.version == operation.version
            ):
                return definition
        raise OperationContractError(
            f"operation {operation.kind}@{operation.version} is not registered"
        )

    def validate(self, operation: OperationSpec) -> OperationDefinition:
        definition = self.definition_for(operation)
        if operation.scope not in definition.allowed_scopes:
            raise OperationContractError(
                f"operation {operation.op_id} scope is not allowed by its definition"
            )
        unexpected = set(operation.effects) - set(definition.allowed_effects)
        if unexpected:
            raise OperationContractError(
                f"operation {operation.op_id} declares forbidden effects: "
                + ", ".join(sorted(item.value for item in unexpected))
            )
        if (
            definition.requires_execution_domain
            and operation.execution_domain_id is None
        ):
            raise OperationContractError(
                f"operation {operation.op_id} requires an execution_domain_id"
            )
        if (
            not definition.requires_execution_domain
            and operation.execution_domain_id is not None
        ):
            raise OperationContractError(
                f"operation {operation.op_id} must not bind an execution domain"
            )
        missing = set(definition.required_capabilities) - set(
            operation.required_capabilities
        )
        if missing:
            raise OperationContractError(
                f"operation {operation.op_id} omits definition capabilities: "
                + ", ".join(sorted(missing))
            )
        return definition


__all__ = (
    "AbortContract",
    "BatchContract",
    "CacheContract",
    "CompileContract",
    "EffectKind",
    "OperationCatalog",
    "OperationContractError",
    "OperationDefinition",
    "OperationScope",
    "OperationSpec",
    "OutputContract",
    "OutputDisposition",
    "ParallelContract",
    "RNGContract",
    "ResourceContract",
)
