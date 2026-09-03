# SPDX-License-Identifier: Apache-2.0
"""Strict, backend-neutral configuration for the diffusion V2 runtime.

The configuration objects in this module are deliberately immutable.  They
describe runtime policy only; model-specific hard limits remain in capability
manifests and execution domains and are intersected during readiness.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any, ClassVar, Mapping, TypeVar

from .artifacts import normalize_dtype
from .contracts import RequestArtifact
from .domains import ExecutionDomainSpec
from .identity import stable_digest
from .parallel.sp import SequenceParallelMode, normalize_sp_mode


class ConfigError(ValueError):
    """Raised when a diffusion V2 configuration is invalid or ambiguous."""


class ExecutionMode(str, Enum):
    REQUEST = "request"
    STEP = "step"
    CHUNK = "chunk"


class GroupProvider(str, Enum):
    SRT_BRIDGE = "srt_bridge"
    INJECTED = "injected"
    STANDALONE_TORCH = "standalone_torch"


class PublishPolicy(str, Enum):
    NONE = "none"
    REQUEST = "request"
    SESSION = "session"


class HistoryWritePolicy(str, Enum):
    READ_ONLY = "read_only"
    APPEND = "append"


class StreamMode(str, Enum):
    FINAL = "final"
    PREVIEW = "preview"
    CHUNK = "chunk"
    PREVIEW_AND_CHUNK = "preview_and_chunk"


class PreviewBackpressure(str, Enum):
    COALESCE = "coalesce"
    BLOCK = "block"
    DROP = "drop"


class MaterializePolicy(str, Enum):
    DEVICE_HANDLE = "device_handle"
    HOST_TENSOR = "host_tensor"
    SHARED_MEMORY = "shared_memory"
    FILE = "file"


class WeightIdentityMode(str, Enum):
    EXACT_PATH = "exact_path"
    MANIFEST_V1 = "manifest_v1"


class OwnerFailurePolicy(str, Enum):
    ERROR = "error"


class OffloadMode(str, Enum):
    NONE = "none"
    MODULE = "module"
    LAYER = "layer"


class CompileMode(str, Enum):
    EAGER = "eager"
    REGIONAL = "regional"
    CUDA_GRAPH = "cuda_graph"


class FallbackPolicy(str, Enum):
    ERROR = "error"
    EAGER = "eager"


_T = TypeVar("_T")


def _as_mapping(value: object, field_name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{field_name} must be a mapping")
    if not all(isinstance(key, str) for key in value):
        raise ConfigError(f"{field_name} keys must be strings")
    return value


def _strict_values(
    value: object,
    field_name: str,
    allowed: set[str] | frozenset[str],
) -> dict[str, Any]:
    mapping = _as_mapping(value, field_name)
    unknown = sorted(set(mapping) - set(allowed))
    if unknown:
        raise ConfigError(f"unknown {field_name} field(s): {', '.join(unknown)}")
    return dict(mapping)


def _enum_value(enum_type: type[_T], value: object, field_name: str) -> _T:
    if isinstance(value, enum_type):
        return value
    try:
        return enum_type(value)  # type: ignore[call-arg]
    except (TypeError, ValueError) as error:
        choices = ", ".join(member.value for member in enum_type)  # type: ignore[attr-defined]
        raise ConfigError(f"{field_name} must be one of: {choices}") from error


def _integer(
    value: object,
    field_name: str,
    *,
    minimum: int = 0,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{field_name} must be an integer")
    if value < minimum:
        qualifier = "positive" if minimum == 1 else f">= {minimum}"
        raise ConfigError(f"{field_name} must be {qualifier}")
    return value


def _optional_integer(
    value: object,
    field_name: str,
    *,
    minimum: int = 0,
) -> int | None:
    if value is None:
        return None
    return _integer(value, field_name, minimum=minimum)


def _finite_number(
    value: object,
    field_name: str,
    *,
    minimum: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{field_name} must be a finite number")
    converted = float(value)
    if not math.isfinite(converted):
        raise ConfigError(f"{field_name} must be finite")
    if minimum is not None and converted < minimum:
        raise ConfigError(f"{field_name} must be >= {minimum}")
    return converted


def _non_empty(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ConfigError(f"{field_name} must be a non-empty string")
    return value


def _string_tuple(value: object, field_name: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(
        value, (list, tuple)
    ):
        raise ConfigError(f"{field_name} must be a list of strings")
    result = tuple(_non_empty(item, field_name) for item in value)
    return result


def _string_pairs(value: object, field_name: str) -> tuple[tuple[str, str], ...]:
    mapping = _as_mapping(value, field_name)
    pairs = tuple(
        sorted(
            (
                _non_empty(key, f"{field_name} key"),
                _non_empty(item, f"{field_name}[{key!r}]"),
            )
            for key, item in mapping.items()
        )
    )
    return pairs


def _enum_json(value: Enum) -> str:
    return str(value.value)


def _dtype_or_special(value: object, field_name: str) -> str:
    normalized = _non_empty(value, field_name).lower()
    if normalized in {"auto", "none"}:
        return normalized
    try:
        return normalize_dtype(normalized)
    except ValueError as error:
        raise ConfigError(str(error)) from error


class _ConfigSchema:
    """Shared digest contract for immutable configuration records."""

    @property
    def digest(self) -> str:
        return stable_digest("diffusion-v2/config", self.to_dict())

    def to_dict(self) -> dict[str, Any]:  # pragma: no cover - abstract helper
        raise NotImplementedError


@dataclass(frozen=True, slots=True)
class RuntimeConfig(_ConfigSchema):
    """Scheduler admission limits.

    ``max_total_tokens`` counts only current query/extend positions.  Prefix or
    committed history pages are accounted for by the independent page and
    attention-work budgets.
    """

    execution_mode: ExecutionMode = ExecutionMode.STEP
    max_running_requests: int = 8
    max_queue_size: int = 256
    max_total_tokens: int = 65_536
    max_batch_size: int = 0
    max_model_batch_rows: int = 0
    max_attention_work: int = 0
    max_batched_kv_pages: int = 0
    max_private_pages_per_request: int = 0
    max_latent_bytes: int = 0
    max_cache_bytes: int = 0
    max_workspace_bytes: int = 0
    max_output_bytes: int = 0
    max_inflight_materializations: int = 2
    batch_wait_ms: float = 5.0

    _FIELDS: ClassVar[frozenset[str]] = frozenset(
        {
            "execution_mode",
            "max_running_requests",
            "max_queue_size",
            "max_total_tokens",
            "max_batch_size",
            "max_model_batch_rows",
            "max_attention_work",
            "max_batched_kv_pages",
            "max_private_pages_per_request",
            "max_latent_bytes",
            "max_cache_bytes",
            "max_workspace_bytes",
            "max_output_bytes",
            "max_inflight_materializations",
            "batch_wait_ms",
        }
    )

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "execution_mode",
            _enum_value(ExecutionMode, self.execution_mode, "execution_mode"),
        )
        for name in (
            "max_running_requests",
            "max_queue_size",
            "max_total_tokens",
            "max_inflight_materializations",
        ):
            object.__setattr__(
                self, name, _integer(getattr(self, name), name, minimum=1)
            )
        for name in (
            "max_batch_size",
            "max_model_batch_rows",
            "max_attention_work",
            "max_batched_kv_pages",
            "max_private_pages_per_request",
            "max_latent_bytes",
            "max_cache_bytes",
            "max_workspace_bytes",
            "max_output_bytes",
        ):
            object.__setattr__(self, name, _integer(getattr(self, name), name))
        object.__setattr__(
            self,
            "batch_wait_ms",
            _finite_number(self.batch_wait_ms, "batch_wait_ms", minimum=0.0),
        )

    @classmethod
    def from_mapping(cls, value: object) -> "RuntimeConfig":
        if isinstance(value, cls):
            return value
        return cls(**_strict_values(value, "runtime", cls._FIELDS))

    def to_dict(self) -> dict[str, Any]:
        return {
            name: _enum_json(value) if isinstance(value, Enum) else value
            for name in self._FIELDS
            if (value := getattr(self, name)) is not None
        }


@dataclass(frozen=True, slots=True)
class ParallelConfig(_ConfigSchema):
    group_provider: GroupProvider = GroupProvider.SRT_BRIDGE
    process_group_plan: str = "main"
    tp_size: int = 1
    sp_size: int = 1
    sp_mode: SequenceParallelMode = SequenceParallelMode.ULYSSES
    cfg_size: int = 1
    ep_size: int = 1
    dp_size: int = 1
    pp_size: int = 1

    _FIELDS: ClassVar[frozenset[str]] = frozenset(
        {
            "group_provider",
            "process_group_plan",
            "tp_size",
            "sp_size",
            "sp_mode",
            "cfg_size",
            "ep_size",
            "dp_size",
            "pp_size",
        }
    )

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "group_provider",
            _enum_value(GroupProvider, self.group_provider, "group_provider"),
        )
        object.__setattr__(
            self,
            "process_group_plan",
            _non_empty(self.process_group_plan, "process_group_plan"),
        )
        for name in ("tp_size", "sp_size", "cfg_size", "ep_size", "dp_size", "pp_size"):
            object.__setattr__(
                self, name, _integer(getattr(self, name), name, minimum=1)
            )
        try:
            object.__setattr__(self, "sp_mode", normalize_sp_mode(self.sp_mode))
        except ValueError as exc:
            raise ConfigError(str(exc)) from exc
        # PP is kept in the serialized schema so a future implementation does
        # not need another configuration format.  The current rank topology,
        # group mesh and executor do not carry a PP coordinate, though, so
        # accepting pp_size > 1 would reserve extra devices without ever
        # executing a pipeline shard (and can deadlock startup rendezvous).
        if self.pp_size != 1:
            raise ConfigError(
                "parallel.pp_size>1 is reserved but not implemented by the "
                "diffusion_v2 topology"
            )

    @classmethod
    def from_mapping(cls, value: object) -> "ParallelConfig":
        if isinstance(value, cls):
            return value
        return cls(**_strict_values(value, "parallel", cls._FIELDS))

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_provider": self.group_provider.value,
            "process_group_plan": self.process_group_plan,
            "tp_size": self.tp_size,
            "sp_size": self.sp_size,
            "sp_mode": self.sp_mode.value,
            "cfg_size": self.cfg_size,
            "ep_size": self.ep_size,
            "dp_size": self.dp_size,
            "pp_size": self.pp_size,
        }


@dataclass(frozen=True, slots=True)
class KVConfig(_ConfigSchema):
    global_parameter_binding: str = "kv_cache"
    history_parameter_binding: str = "history_info"
    expected_page_size: int | None = None
    prefix_cache: bool = True
    publish_policy: PublishPolicy = PublishPolicy.NONE
    history_write_policy: HistoryWritePolicy = HistoryWritePolicy.READ_ONLY
    chunk_size: int | None = None
    window_chunks: int | None = None
    sink_chunks: int = 0

    _FIELDS: ClassVar[frozenset[str]] = frozenset(
        {
            "global_parameter_binding",
            "history_parameter_binding",
            "expected_page_size",
            "prefix_cache",
            "publish_policy",
            "history_write_policy",
            "chunk_size",
            "window_chunks",
            "sink_chunks",
        }
    )

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "global_parameter_binding",
            _non_empty(self.global_parameter_binding, "global_parameter_binding"),
        )
        object.__setattr__(
            self,
            "history_parameter_binding",
            _non_empty(self.history_parameter_binding, "history_parameter_binding"),
        )
        object.__setattr__(
            self,
            "expected_page_size",
            _optional_integer(self.expected_page_size, "expected_page_size", minimum=1),
        )
        if not isinstance(self.prefix_cache, bool):
            raise ConfigError("prefix_cache must be a boolean")
        object.__setattr__(
            self,
            "publish_policy",
            _enum_value(PublishPolicy, self.publish_policy, "publish_policy"),
        )
        object.__setattr__(
            self,
            "history_write_policy",
            _enum_value(
                HistoryWritePolicy,
                self.history_write_policy,
                "history_write_policy",
            ),
        )
        object.__setattr__(
            self,
            "chunk_size",
            _optional_integer(self.chunk_size, "chunk_size", minimum=1),
        )
        object.__setattr__(
            self,
            "window_chunks",
            _optional_integer(self.window_chunks, "window_chunks", minimum=1),
        )
        object.__setattr__(
            self, "sink_chunks", _integer(self.sink_chunks, "sink_chunks")
        )
        if self.window_chunks is not None and self.chunk_size is None:
            raise ConfigError("window_chunks requires chunk_size")
        if self.sink_chunks and self.chunk_size is None:
            raise ConfigError("sink_chunks requires chunk_size")
        if self.window_chunks is not None and self.sink_chunks > self.window_chunks:
            raise ConfigError("sink_chunks cannot exceed window_chunks")
        if (
            self.publish_policy is PublishPolicy.SESSION
            and self.history_write_policy is not HistoryWritePolicy.APPEND
        ):
            raise ConfigError(
                "session publish_policy requires append history_write_policy"
            )

    @classmethod
    def from_mapping(cls, value: object) -> "KVConfig":
        if isinstance(value, cls):
            return value
        return cls(**_strict_values(value, "kv", cls._FIELDS))

    def to_dict(self) -> dict[str, Any]:
        return {
            "global_parameter_binding": self.global_parameter_binding,
            "history_parameter_binding": self.history_parameter_binding,
            "expected_page_size": self.expected_page_size,
            "prefix_cache": self.prefix_cache,
            "publish_policy": self.publish_policy.value,
            "history_write_policy": self.history_write_policy.value,
            "chunk_size": self.chunk_size,
            "window_chunks": self.window_chunks,
            "sink_chunks": self.sink_chunks,
        }


@dataclass(frozen=True, slots=True)
class StreamConfig(_ConfigSchema):
    mode: StreamMode = StreamMode.FINAL
    queue_size: int = 2
    queue_bytes: int = 0
    terminal_mailbox: bool = True
    preview_interval_steps: int = 0
    preview_backpressure: PreviewBackpressure = PreviewBackpressure.COALESCE
    materialize_async: bool = True
    handle_ttl_ms: int = 30_000

    _FIELDS: ClassVar[frozenset[str]] = frozenset(
        {
            "mode",
            "queue_size",
            "queue_bytes",
            "terminal_mailbox",
            "preview_interval_steps",
            "preview_backpressure",
            "materialize_async",
            "handle_ttl_ms",
        }
    )

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "mode", _enum_value(StreamMode, self.mode, "stream.mode")
        )
        object.__setattr__(
            self, "queue_size", _integer(self.queue_size, "queue_size", minimum=1)
        )
        object.__setattr__(
            self, "queue_bytes", _integer(self.queue_bytes, "queue_bytes")
        )
        object.__setattr__(
            self,
            "preview_interval_steps",
            _integer(self.preview_interval_steps, "preview_interval_steps"),
        )
        object.__setattr__(
            self,
            "preview_backpressure",
            _enum_value(
                PreviewBackpressure,
                self.preview_backpressure,
                "preview_backpressure",
            ),
        )
        object.__setattr__(
            self,
            "handle_ttl_ms",
            _integer(self.handle_ttl_ms, "handle_ttl_ms", minimum=1),
        )
        for name in ("terminal_mailbox", "materialize_async"):
            if not isinstance(getattr(self, name), bool):
                raise ConfigError(f"{name} must be a boolean")
        if not self.terminal_mailbox:
            raise ConfigError("terminal_mailbox must remain enabled")
        if self.mode in (StreamMode.PREVIEW, StreamMode.PREVIEW_AND_CHUNK):
            if self.preview_interval_steps < 1:
                raise ConfigError(
                    "preview streaming requires preview_interval_steps >= 1"
                )
        elif self.preview_interval_steps != 0:
            raise ConfigError(
                "preview_interval_steps must be 0 without preview streaming"
            )

    @classmethod
    def from_mapping(cls, value: object) -> "StreamConfig":
        if isinstance(value, cls):
            return value
        return cls(**_strict_values(value, "stream", cls._FIELDS))

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode.value,
            "queue_size": self.queue_size,
            "queue_bytes": self.queue_bytes,
            "terminal_mailbox": self.terminal_mailbox,
            "preview_interval_steps": self.preview_interval_steps,
            "preview_backpressure": self.preview_backpressure.value,
            "materialize_async": self.materialize_async,
            "handle_ttl_ms": self.handle_ttl_ms,
        }


_OUTPUT_ARTIFACT_ORDER = tuple(item.value for item in RequestArtifact)
_OUTPUT_ARTIFACTS = frozenset(_OUTPUT_ARTIFACT_ORDER)


@dataclass(frozen=True, slots=True)
class OutputConfig(_ConfigSchema):
    artifacts: tuple[str, ...] = ("final",)
    trajectory_stride: int = 1
    max_trajectory_bytes: int = 0
    materialize_policy: MaterializePolicy = MaterializePolicy.DEVICE_HANDLE

    _FIELDS: ClassVar[frozenset[str]] = frozenset(
        {"artifacts", "trajectory_stride", "max_trajectory_bytes", "materialize_policy"}
    )

    def __post_init__(self) -> None:
        artifacts = _string_tuple(self.artifacts, "artifacts")
        if not artifacts or "final" not in artifacts:
            raise ConfigError("output artifacts must include final")
        if len(set(artifacts)) != len(artifacts):
            raise ConfigError("output artifacts must be unique")
        unknown = sorted(set(artifacts) - _OUTPUT_ARTIFACTS)
        if unknown:
            raise ConfigError(f"unknown output artifact(s): {', '.join(unknown)}")
        artifact_order = {
            artifact: index for index, artifact in enumerate(_OUTPUT_ARTIFACT_ORDER)
        }
        object.__setattr__(
            self,
            "artifacts",
            tuple(sorted(artifacts, key=artifact_order.__getitem__)),
        )
        object.__setattr__(
            self,
            "trajectory_stride",
            _integer(self.trajectory_stride, "trajectory_stride", minimum=1),
        )
        object.__setattr__(
            self,
            "max_trajectory_bytes",
            _integer(self.max_trajectory_bytes, "max_trajectory_bytes"),
        )
        object.__setattr__(
            self,
            "materialize_policy",
            _enum_value(
                MaterializePolicy, self.materialize_policy, "materialize_policy"
            ),
        )

    @classmethod
    def from_mapping(cls, value: object) -> "OutputConfig":
        if isinstance(value, cls):
            return value
        values = _strict_values(value, "output", cls._FIELDS)
        if "artifacts" in values:
            values["artifacts"] = _string_tuple(values["artifacts"], "artifacts")
        return cls(**values)

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifacts": list(self.artifacts),
            "trajectory_stride": self.trajectory_stride,
            "max_trajectory_bytes": self.max_trajectory_bytes,
            "materialize_policy": self.materialize_policy.value,
        }


@dataclass(frozen=True, slots=True)
class CacheDitConfig(_ConfigSchema):
    profile: str = "dbcache"
    warmup_steps: int = 1
    front_blocks: tuple[str, ...] = ()
    back_blocks: tuple[str, ...] = ()
    threshold: float | None = None
    max_continuous_skips: int = 0
    force_refresh_steps: tuple[int, ...] = ()
    cross_chunk_state: bool = False

    _FIELDS: ClassVar[frozenset[str]] = frozenset(
        {
            "profile",
            "warmup_steps",
            "front_blocks",
            "back_blocks",
            "threshold",
            "max_continuous_skips",
            "force_refresh_steps",
            "cross_chunk_state",
        }
    )
    _PROFILES: ClassVar[frozenset[str]] = frozenset({"dbcache", "taylorseer", "scm"})

    def __post_init__(self) -> None:
        profile = _non_empty(self.profile, "cache_dit.profile")
        if profile not in self._PROFILES:
            raise ConfigError(
                f"cache_dit.profile must be one of: {', '.join(sorted(self._PROFILES))}"
            )
        object.__setattr__(self, "profile", profile)
        object.__setattr__(
            self, "warmup_steps", _integer(self.warmup_steps, "warmup_steps")
        )
        object.__setattr__(
            self, "front_blocks", _string_tuple(self.front_blocks, "front_blocks")
        )
        object.__setattr__(
            self, "back_blocks", _string_tuple(self.back_blocks, "back_blocks")
        )
        if self.threshold is not None:
            object.__setattr__(
                self,
                "threshold",
                _finite_number(self.threshold, "threshold", minimum=0.0),
            )
        object.__setattr__(
            self,
            "max_continuous_skips",
            _integer(self.max_continuous_skips, "max_continuous_skips"),
        )
        if isinstance(
            self.force_refresh_steps, (str, bytes, bytearray)
        ) or not isinstance(self.force_refresh_steps, (list, tuple)):
            raise ConfigError("force_refresh_steps must be a list of integers")
        refresh = tuple(
            _integer(step, "force_refresh_steps", minimum=0)
            for step in self.force_refresh_steps
        )
        if len(set(refresh)) != len(refresh):
            raise ConfigError("force_refresh_steps must be unique")
        object.__setattr__(self, "force_refresh_steps", tuple(sorted(refresh)))
        if not isinstance(self.cross_chunk_state, bool):
            raise ConfigError("cross_chunk_state must be a boolean")

    @classmethod
    def from_mapping(cls, value: object) -> "CacheDitConfig":
        if isinstance(value, cls):
            return value
        values = _strict_values(value, "cache_dit", cls._FIELDS)
        for field_name in ("front_blocks", "back_blocks"):
            if field_name in values:
                values[field_name] = _string_tuple(values[field_name], field_name)
        if "force_refresh_steps" in values:
            raw = values["force_refresh_steps"]
            if isinstance(raw, (str, bytes, bytearray)) or not isinstance(
                raw, (list, tuple)
            ):
                raise ConfigError("force_refresh_steps must be a list of integers")
            values["force_refresh_steps"] = tuple(raw)
        return cls(**values)

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "warmup_steps": self.warmup_steps,
            "front_blocks": list(self.front_blocks),
            "back_blocks": list(self.back_blocks),
            "threshold": self.threshold,
            "max_continuous_skips": self.max_continuous_skips,
            "force_refresh_steps": list(self.force_refresh_steps),
            "cross_chunk_state": self.cross_chunk_state,
        }


@dataclass(frozen=True, slots=True)
class CacheAccelerationConfig(_ConfigSchema):
    backend: str = "none"
    feature_dtype: str = "auto"
    max_bytes: int = 0
    max_cached_states: int = 0
    cache_dit: CacheDitConfig | None = None

    _FIELDS: ClassVar[frozenset[str]] = frozenset(
        {"backend", "feature_dtype", "max_bytes", "max_cached_states", "cache_dit"}
    )
    _IMPLEMENTED_BACKENDS: ClassVar[frozenset[str]] = frozenset(
        {"none", "cache_dit"}
    )

    def __post_init__(self) -> None:
        backend = _non_empty(self.backend, "cache backend").lower()
        if backend not in self._IMPLEMENTED_BACKENDS:
            raise ConfigError(
                f"cache backend {backend!r} is not implemented; supported: "
                + ", ".join(sorted(self._IMPLEMENTED_BACKENDS))
            )
        object.__setattr__(self, "backend", backend)
        object.__setattr__(
            self,
            "feature_dtype",
            _dtype_or_special(self.feature_dtype, "feature_dtype"),
        )
        object.__setattr__(self, "max_bytes", _integer(self.max_bytes, "max_bytes"))
        object.__setattr__(
            self,
            "max_cached_states",
            _integer(self.max_cached_states, "max_cached_states"),
        )
        if self.cache_dit is not None and not isinstance(
            self.cache_dit, CacheDitConfig
        ):
            object.__setattr__(
                self, "cache_dit", CacheDitConfig.from_mapping(self.cache_dit)
            )
        if self.backend == "cache_dit" and self.cache_dit is None:
            raise ConfigError("cache_dit backend requires a cache_dit configuration")
        if self.backend != "cache_dit" and self.cache_dit is not None:
            raise ConfigError("cache_dit settings require backend=cache_dit")
        if self.backend == "cache_dit" and (
            self.max_bytes < 1 or self.max_cached_states < 1
        ):
            raise ConfigError(
                "cache_dit backend requires max_bytes and max_cached_states >= 1"
            )
        if self.backend == "none" and (
            self.max_bytes != 0 or self.max_cached_states != 0
        ):
            raise ConfigError(
                "cache budgets require an implemented cache acceleration backend"
            )

    @classmethod
    def from_mapping(cls, value: object) -> "CacheAccelerationConfig":
        if isinstance(value, cls):
            return value
        values = _strict_values(value, "cache_acceleration", cls._FIELDS)
        if values.get("cache_dit") is not None:
            values["cache_dit"] = CacheDitConfig.from_mapping(values["cache_dit"])
        return cls(**values)

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "feature_dtype": self.feature_dtype,
            "max_bytes": self.max_bytes,
            "max_cached_states": self.max_cached_states,
            "cache_dit": None if self.cache_dit is None else self.cache_dit.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class SharedWeightsConfig(_ConfigSchema):
    enabled: bool = False
    group: str = "llm_diffusion_backbone"
    identity_mode: WeightIdentityMode = WeightIdentityMode.EXACT_PATH
    canonical_source_aliases: tuple[tuple[str, str], ...] = ()
    owner_failure_policy: OwnerFailurePolicy = OwnerFailurePolicy.ERROR

    _FIELDS: ClassVar[frozenset[str]] = frozenset(
        {
            "enabled",
            "group",
            "identity_mode",
            "canonical_source_aliases",
            "owner_failure_policy",
        }
    )

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ConfigError("shared_weights.enabled must be a boolean")
        object.__setattr__(
            self, "group", _non_empty(self.group, "shared_weights.group")
        )
        object.__setattr__(
            self,
            "identity_mode",
            _enum_value(WeightIdentityMode, self.identity_mode, "identity_mode"),
        )
        aliases = self.canonical_source_aliases
        if isinstance(aliases, Mapping):
            aliases = _string_pairs(aliases, "canonical_source_aliases")
        elif isinstance(aliases, (list, tuple)):
            try:
                aliases = tuple(
                    sorted(
                        (_non_empty(k, "alias key"), _non_empty(v, "alias value"))
                        for k, v in aliases
                    )
                )
            except (TypeError, ValueError) as error:
                raise ConfigError(
                    "canonical_source_aliases must be a string mapping"
                ) from error
        else:
            raise ConfigError("canonical_source_aliases must be a string mapping")
        if len({key for key, _ in aliases}) != len(aliases):
            raise ConfigError("canonical_source_aliases contains duplicate keys")
        alias_map = dict(aliases)
        for source, target in aliases:
            if source == target:
                raise ConfigError(
                    "canonical_source_aliases cannot map an alias to itself: "
                    f"{source!r}"
                )
        for source in alias_map:
            path: list[str] = []
            offsets: dict[str, int] = {}
            current = source
            while current in alias_map:
                if current in offsets:
                    cycle = path[offsets[current] :] + [current]
                    raise ConfigError(
                        "canonical_source_aliases contains a cycle: "
                        + " -> ".join(cycle)
                    )
                offsets[current] = len(path)
                path.append(current)
                current = alias_map[current]
        object.__setattr__(self, "canonical_source_aliases", aliases)
        object.__setattr__(
            self,
            "owner_failure_policy",
            _enum_value(
                OwnerFailurePolicy,
                self.owner_failure_policy,
                "owner_failure_policy",
            ),
        )
        if aliases and self.identity_mode is not WeightIdentityMode.MANIFEST_V1:
            raise ConfigError(
                "canonical_source_aliases require identity_mode=manifest_v1"
            )

    @classmethod
    def from_mapping(cls, value: object) -> "SharedWeightsConfig":
        if isinstance(value, cls):
            return value
        values = _strict_values(value, "shared_weights", cls._FIELDS)
        if "canonical_source_aliases" in values:
            values["canonical_source_aliases"] = _string_pairs(
                values["canonical_source_aliases"], "canonical_source_aliases"
            )
        return cls(**values)

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "group": self.group,
            "identity_mode": self.identity_mode.value,
            "canonical_source_aliases": dict(self.canonical_source_aliases),
            "owner_failure_policy": self.owner_failure_policy.value,
        }


@dataclass(frozen=True, slots=True)
class AdapterConfig(_ConfigSchema):
    enabled: bool = False
    allowlist: tuple[str, ...] = ()
    max_loaded: int = 0
    max_rank: int = 0

    _FIELDS: ClassVar[frozenset[str]] = frozenset(
        {"enabled", "allowlist", "max_loaded", "max_rank"}
    )

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ConfigError("adapters.enabled must be a boolean")
        allowlist = _string_tuple(self.allowlist, "allowlist")
        if len(set(allowlist)) != len(allowlist):
            raise ConfigError("allowlist must be unique")
        object.__setattr__(self, "allowlist", tuple(sorted(allowlist)))
        object.__setattr__(self, "max_loaded", _integer(self.max_loaded, "max_loaded"))
        object.__setattr__(self, "max_rank", _integer(self.max_rank, "max_rank"))
        if self.enabled and self.max_loaded < 1:
            raise ConfigError("enabled adapters require max_loaded >= 1")

    @classmethod
    def from_mapping(cls, value: object) -> "AdapterConfig":
        if isinstance(value, cls):
            return value
        values = _strict_values(value, "adapters", cls._FIELDS)
        if "allowlist" in values:
            values["allowlist"] = _string_tuple(values["allowlist"], "allowlist")
        return cls(**values)

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "allowlist": list(self.allowlist),
            "max_loaded": self.max_loaded,
            "max_rank": self.max_rank,
        }


@dataclass(frozen=True, slots=True)
class QuantizationConfig(_ConfigSchema):
    weight: str | None = None
    activation: str | None = None
    kv_dtype: str = "auto"
    cache_feature_dtype: str = "auto"
    collective: str | None = None

    _FIELDS: ClassVar[frozenset[str]] = frozenset(
        {"weight", "activation", "kv_dtype", "cache_feature_dtype", "collective"}
    )

    def __post_init__(self) -> None:
        for name in ("weight", "activation", "collective"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _non_empty(value, name))
        for name in ("kv_dtype", "cache_feature_dtype"):
            object.__setattr__(self, name, _dtype_or_special(getattr(self, name), name))

    @classmethod
    def from_mapping(cls, value: object) -> "QuantizationConfig":
        if isinstance(value, cls):
            return value
        return cls(**_strict_values(value, "quantization", cls._FIELDS))

    def to_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self._FIELDS}

    @property
    def weight_enabled(self) -> bool:
        return self.weight is not None and self.weight.strip().lower() != "none"


@dataclass(frozen=True, slots=True)
class AttentionConfig(_ConfigSchema):
    backend: str = "reference"
    fallback_policy: FallbackPolicy = FallbackPolicy.ERROR

    _FIELDS: ClassVar[frozenset[str]] = frozenset({"backend", "fallback_policy"})

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "backend", _non_empty(self.backend, "attention.backend")
        )
        object.__setattr__(
            self,
            "fallback_policy",
            _enum_value(
                FallbackPolicy, self.fallback_policy, "attention.fallback_policy"
            ),
        )

    @classmethod
    def from_mapping(cls, value: object) -> "AttentionConfig":
        if isinstance(value, cls):
            return value
        return cls(**_strict_values(value, "attention", cls._FIELDS))

    def to_dict(self) -> dict[str, Any]:
        return {"backend": self.backend, "fallback_policy": self.fallback_policy.value}


@dataclass(frozen=True, slots=True)
class OffloadConfig(_ConfigSchema):
    mode: OffloadMode = OffloadMode.NONE
    pinned_cpu_bytes: int = 0
    gpu_resident_bytes: int = 0
    resident_layers: tuple[str, ...] = ()
    prefetch_depth: int = 0
    overlap: bool = False

    _FIELDS: ClassVar[frozenset[str]] = frozenset(
        {
            "mode",
            "pinned_cpu_bytes",
            "gpu_resident_bytes",
            "resident_layers",
            "prefetch_depth",
            "overlap",
        }
    )

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "mode", _enum_value(OffloadMode, self.mode, "offload.mode")
        )
        for name in ("pinned_cpu_bytes", "gpu_resident_bytes", "prefetch_depth"):
            object.__setattr__(self, name, _integer(getattr(self, name), name))
        object.__setattr__(
            self,
            "resident_layers",
            _string_tuple(self.resident_layers, "resident_layers"),
        )
        if not isinstance(self.overlap, bool):
            raise ConfigError("offload.overlap must be a boolean")
        if self.mode is OffloadMode.NONE and (
            self.resident_layers or self.prefetch_depth or self.overlap
        ):
            raise ConfigError("offload tuning requires mode=module or mode=layer")

    @classmethod
    def from_mapping(cls, value: object) -> "OffloadConfig":
        if isinstance(value, cls):
            return value
        values = _strict_values(value, "offload", cls._FIELDS)
        if "resident_layers" in values:
            values["resident_layers"] = _string_tuple(
                values["resident_layers"], "resident_layers"
            )
        return cls(**values)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode.value,
            "pinned_cpu_bytes": self.pinned_cpu_bytes,
            "gpu_resident_bytes": self.gpu_resident_bytes,
            "resident_layers": list(self.resident_layers),
            "prefetch_depth": self.prefetch_depth,
            "overlap": self.overlap,
        }


@dataclass(frozen=True, slots=True)
class CompileConfig(_ConfigSchema):
    mode: CompileMode = CompileMode.EAGER
    fallback_policy: FallbackPolicy = FallbackPolicy.ERROR
    max_capture_bytes: int = 0
    max_capture_buckets: int = 0
    single_flight: bool = True

    _FIELDS: ClassVar[frozenset[str]] = frozenset(
        {
            "mode",
            "fallback_policy",
            "max_capture_bytes",
            "max_capture_buckets",
            "single_flight",
        }
    )

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "mode", _enum_value(CompileMode, self.mode, "compile.mode")
        )
        object.__setattr__(
            self,
            "fallback_policy",
            _enum_value(
                FallbackPolicy, self.fallback_policy, "compile.fallback_policy"
            ),
        )
        for name in ("max_capture_bytes", "max_capture_buckets"):
            object.__setattr__(self, name, _integer(getattr(self, name), name))
        if not isinstance(self.single_flight, bool):
            raise ConfigError("compile.single_flight must be a boolean")
        if self.mode is CompileMode.CUDA_GRAPH and self.max_capture_buckets < 1:
            raise ConfigError("cuda_graph mode requires max_capture_buckets >= 1")

    @classmethod
    def from_mapping(cls, value: object) -> "CompileConfig":
        if isinstance(value, cls):
            return value
        return cls(**_strict_values(value, "compile", cls._FIELDS))

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode.value,
            "fallback_policy": self.fallback_policy.value,
            "max_capture_bytes": self.max_capture_bytes,
            "max_capture_buckets": self.max_capture_buckets,
            "single_flight": self.single_flight,
        }


@dataclass(frozen=True, slots=True)
class DiffusionV2Config(_ConfigSchema):
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    parallel: ParallelConfig = field(default_factory=ParallelConfig)
    kv: KVConfig = field(default_factory=KVConfig)
    stream: StreamConfig = field(default_factory=StreamConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    cache_acceleration: CacheAccelerationConfig = field(
        default_factory=CacheAccelerationConfig
    )
    shared_weights: SharedWeightsConfig = field(default_factory=SharedWeightsConfig)
    adapters: AdapterConfig = field(default_factory=AdapterConfig)
    quantization: QuantizationConfig = field(default_factory=QuantizationConfig)
    attention: AttentionConfig = field(default_factory=AttentionConfig)
    offload: OffloadConfig = field(default_factory=OffloadConfig)
    compile: CompileConfig = field(default_factory=CompileConfig)
    execution_domains: tuple[ExecutionDomainSpec, ...] = ()

    _FIELDS: ClassVar[frozenset[str]] = frozenset(
        {
            "runtime",
            "parallel",
            "kv",
            "stream",
            "output",
            "cache_acceleration",
            "shared_weights",
            "adapters",
            "quantization",
            "attention",
            "offload",
            "compile",
            "execution_domains",
        }
    )

    def __post_init__(self) -> None:
        nested = {
            "runtime": RuntimeConfig,
            "parallel": ParallelConfig,
            "kv": KVConfig,
            "stream": StreamConfig,
            "output": OutputConfig,
            "cache_acceleration": CacheAccelerationConfig,
            "shared_weights": SharedWeightsConfig,
            "adapters": AdapterConfig,
            "quantization": QuantizationConfig,
            "attention": AttentionConfig,
            "offload": OffloadConfig,
            "compile": CompileConfig,
        }
        for name, schema in nested.items():
            value = getattr(self, name)
            if not isinstance(value, schema):
                object.__setattr__(self, name, schema.from_mapping(value))
        domains = self.execution_domains
        if isinstance(domains, (str, bytes, bytearray)) or not isinstance(
            domains, (list, tuple)
        ):
            raise ConfigError("execution_domains must be a list")
        try:
            frozen_domains = tuple(
                ExecutionDomainSpec.from_mapping(item) for item in domains
            )
            for domain in frozen_domains:
                domain.require_valid()
        except (TypeError, ValueError) as error:
            raise ConfigError(f"invalid execution domain: {error}") from error
        domain_ids = [domain.domain_id for domain in frozen_domains]
        if len(set(domain_ids)) != len(domain_ids):
            raise ConfigError("execution domain ids must be unique")
        object.__setattr__(self, "execution_domains", frozen_domains)
        if self.stream.mode in (StreamMode.CHUNK, StreamMode.PREVIEW_AND_CHUNK):
            if self.runtime.execution_mode is not ExecutionMode.CHUNK:
                raise ConfigError(
                    "chunk streaming requires runtime.execution_mode=chunk"
                )
        if self.stream.mode in (StreamMode.PREVIEW, StreamMode.PREVIEW_AND_CHUNK):
            if self.runtime.execution_mode is ExecutionMode.REQUEST:
                raise ConfigError(
                    "preview streaming requires step or chunk execution_mode"
                )
        if self.cache_acceleration.cache_dit is not None:
            if self.cache_acceleration.cache_dit.cross_chunk_state:
                if self.runtime.execution_mode is not ExecutionMode.CHUNK:
                    raise ConfigError("cross_chunk_state requires chunk execution_mode")

    @classmethod
    def from_mapping(cls, value: object) -> "DiffusionV2Config":
        if isinstance(value, cls):
            return value
        values = _strict_values(value, "diffusion_v2 config", cls._FIELDS)
        nested = {
            "runtime": RuntimeConfig,
            "parallel": ParallelConfig,
            "kv": KVConfig,
            "stream": StreamConfig,
            "output": OutputConfig,
            "cache_acceleration": CacheAccelerationConfig,
            "shared_weights": SharedWeightsConfig,
            "adapters": AdapterConfig,
            "quantization": QuantizationConfig,
            "attention": AttentionConfig,
            "offload": OffloadConfig,
            "compile": CompileConfig,
        }
        for name, schema in nested.items():
            if name in values:
                values[name] = schema.from_mapping(values[name])
        if "execution_domains" in values:
            raw_domains = values["execution_domains"]
            if isinstance(raw_domains, (str, bytes, bytearray)) or not isinstance(
                raw_domains, (list, tuple)
            ):
                raise ConfigError("execution_domains must be a list")
            try:
                values["execution_domains"] = tuple(
                    ExecutionDomainSpec.from_mapping(item) for item in raw_domains
                )
            except (TypeError, ValueError) as error:
                raise ConfigError(f"invalid execution domain: {error}") from error
        return cls(**values)

    def to_dict(self) -> dict[str, Any]:
        return {
            "runtime": self.runtime.to_dict(),
            "parallel": self.parallel.to_dict(),
            "kv": self.kv.to_dict(),
            "stream": self.stream.to_dict(),
            "output": self.output.to_dict(),
            "cache_acceleration": self.cache_acceleration.to_dict(),
            "shared_weights": self.shared_weights.to_dict(),
            "adapters": self.adapters.to_dict(),
            "quantization": self.quantization.to_dict(),
            "attention": self.attention.to_dict(),
            "offload": self.offload.to_dict(),
            "compile": self.compile.to_dict(),
            "execution_domains": [
                domain.to_dict() for domain in self.execution_domains
            ],
        }


__all__ = (
    "AdapterConfig",
    "AttentionConfig",
    "CacheAccelerationConfig",
    "CacheDitConfig",
    "CompileConfig",
    "CompileMode",
    "ConfigError",
    "DiffusionV2Config",
    "ExecutionMode",
    "FallbackPolicy",
    "GroupProvider",
    "HistoryWritePolicy",
    "KVConfig",
    "MaterializePolicy",
    "OffloadConfig",
    "OffloadMode",
    "OutputConfig",
    "OwnerFailurePolicy",
    "ParallelConfig",
    "PreviewBackpressure",
    "PublishPolicy",
    "QuantizationConfig",
    "RuntimeConfig",
    "SharedWeightsConfig",
    "StreamConfig",
    "StreamMode",
    "WeightIdentityMode",
)
