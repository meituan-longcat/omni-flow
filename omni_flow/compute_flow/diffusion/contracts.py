# SPDX-License-Identifier: Apache-2.0
"""Canonical request contracts for the diffusion V2 engine.

Legacy graph payloads are normalized into these immutable values at the Role
boundary.  The engine and scheduler must never observe legacy aliases, raw
framework tensors, backend request objects, or mutable parameter dictionaries.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any, ClassVar
from urllib.parse import urlparse

from .artifacts import (
    ArtifactKind,
    FenceRef,
    LeaseRef,
    TensorHandle,
    normalize_dtype,
)
from .identity import FrozenParams, RequestGeneration, RequestKey, stable_digest


class RequestContractError(ValueError):
    """Raised when a canonical diffusion request is invalid or ambiguous."""


class PrefixMode(str, Enum):
    NONE = "none"
    EXTERNAL_KV = "external_kv"
    RECOMPUTE_IDS = "recompute_ids"
    RECOMPUTE_EMBEDS = "recompute_embeds"


class PrefixMissPolicy(str, Enum):
    FAIL = "fail"
    RECOMPUTE_IDS = "recompute_ids"
    RECOMPUTE_EMBEDS = "recompute_embeds"


class CachePublishPolicy(str, Enum):
    NONE = "none"
    REQUEST = "request"
    SESSION = "session"


class GuidanceMode(str, Enum):
    NONE = "none"
    CLASSICAL = "classical"
    DISTILLED = "distilled"
    CUSTOM = "custom"


class RequestStreamMode(str, Enum):
    FINAL = "final"
    PREVIEW = "preview"
    CHUNK = "chunk"
    PREVIEW_AND_CHUNK = "preview_and_chunk"


class AbortPolicy(str, Enum):
    SAFE_POINT = "safe_point"
    BOUNDARY_ONLY = "boundary_only"


class MediaTransport(str, Enum):
    OMNIFLOW_MEDIA = "omniflow_media"
    HTTPS = "https"
    OBJECT_STORE = "object_store"
    FILE = "file"


class MediaDurability(str, Enum):
    REQUEST = "request"
    SESSION = "session"
    EXTERNAL_IMMUTABLE = "external_immutable"


class OutputModality(str, Enum):
    IMAGE = "image"
    VIDEO = "video"
    AUDIO = "audio"
    ACTION = "action"
    MESH = "mesh"
    LATENT = "latent"
    MULTIMODAL = "multimodal"


class RequestArtifact(str, Enum):
    FINAL = "final"
    TIMESTEPS = "timesteps"
    LATENTS = "latents"
    NOISE_PREDICTIONS = "noise_predictions"
    LOG_PROBS = "log_probs"
    DECODED = "decoded"


class RequestMaterializePolicy(str, Enum):
    DEVICE_HANDLE = "device_handle"
    HOST_TENSOR = "host_tensor"
    SHARED_MEMORY = "shared_memory"
    FILE = "file"


def _mapping(value: object, field_name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise RequestContractError(f"{field_name} must be a mapping")
    if not all(isinstance(key, str) for key in value):
        raise RequestContractError(f"{field_name} keys must be strings")
    return value


def _strict(
    value: object,
    field_name: str,
    required: set[str] | frozenset[str],
    optional: set[str] | frozenset[str] = frozenset(),
) -> dict[str, Any]:
    data = dict(_mapping(value, field_name))
    missing = sorted(set(required) - set(data))
    unknown = sorted(set(data) - set(required) - set(optional))
    if missing:
        raise RequestContractError(
            f"{field_name} missing field(s): {', '.join(missing)}"
        )
    if unknown:
        raise RequestContractError(
            f"unknown {field_name} field(s): {', '.join(unknown)}"
        )
    return data


def _enum(enum_type: type[Enum], value: object, field_name: str) -> Enum:
    if isinstance(value, enum_type):
        return value
    try:
        return enum_type(value)
    except (TypeError, ValueError) as error:
        choices = ", ".join(item.value for item in enum_type)
        raise RequestContractError(f"{field_name} must be one of: {choices}") from error


def _text(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RequestContractError(f"{field_name} must be a non-empty string")
    return value


def _optional_text(value: object, field_name: str) -> str | None:
    if value is None:
        return None
    return _text(value, field_name)


def _digest_text(value: object, field_name: str) -> str:
    digest = _text(value, field_name)
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        raise RequestContractError(
            f"{field_name} must be a lowercase BLAKE2b-256 hex digest"
        )
    return digest


def _integer(value: object, field_name: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RequestContractError(f"{field_name} must be an integer")
    if minimum is not None and value < minimum:
        raise RequestContractError(f"{field_name} must be >= {minimum}")
    return value


def _finite(value: object, field_name: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RequestContractError(f"{field_name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise RequestContractError(f"{field_name} must be finite")
    if minimum is not None and result < minimum:
        raise RequestContractError(f"{field_name} must be >= {minimum}")
    return result


def _sequence(value: object, field_name: str) -> Sequence[Any]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise RequestContractError(f"{field_name} must be a sequence")
    return value


def _ids(value: object, field_name: str) -> tuple[int, ...]:
    result = tuple(_integer(item, f"{field_name}[]") for item in _sequence(value, field_name))
    return result


def token_ids_digest(token_ids: Sequence[int]) -> str:
    """Return the canonical content digest for an ordered token-ID sequence."""

    canonical_ids = _ids(token_ids, "token_ids")
    return stable_digest("request/token-ids/v1", canonical_ids)


def _frozen(value: object, field_name: str) -> FrozenParams:
    if isinstance(value, FrozenParams):
        return value
    try:
        return FrozenParams(_mapping(value, field_name))
    except ValueError as error:
        raise RequestContractError(str(error)) from error


def _request_generation(value: object) -> RequestGeneration:
    if isinstance(value, RequestGeneration):
        return value
    try:
        return RequestGeneration.from_dict(_mapping(value, "request_generation"))
    except (TypeError, ValueError) as error:
        raise RequestContractError(str(error)) from error


def _tensor_handle(value: object, field_name: str) -> TensorHandle:
    if isinstance(value, TensorHandle):
        return value
    try:
        return TensorHandle.from_dict(_mapping(value, field_name))
    except (TypeError, ValueError) as error:
        raise RequestContractError(str(error)) from error


def _lease_ref(value: object, field_name: str) -> LeaseRef:
    if isinstance(value, LeaseRef):
        return value
    try:
        return LeaseRef.from_dict(_mapping(value, field_name))
    except (TypeError, ValueError) as error:
        raise RequestContractError(str(error)) from error


def _fence_ref(value: object, field_name: str) -> FenceRef:
    if isinstance(value, FenceRef):
        return value
    try:
        return FenceRef.from_dict(_mapping(value, field_name))
    except (TypeError, ValueError) as error:
        raise RequestContractError(str(error)) from error


@dataclass(frozen=True, slots=True)
class PrefixCacheRef:
    """Semantic identity and lease for immutable paged prefix KV.

    This is not a page table.  GlobalParameter resolves it into a rank-local
    non-owning ``PagedKVViewRef`` only after validating every fingerprint field.
    """

    cache_id: str
    owner: RequestGeneration
    branch_id: str
    prefix_length: int
    content_digest: str
    prefix_token_ids_digest: str
    semantic_layout_digest: str
    source_layout_digest: str
    source_topology_digest: str
    component_identity_digest: str
    model_revision: str
    tokenizer_digest: str
    base_weight_epoch: int
    adapter_version: str
    quantization_identity: str
    kv_generation: int
    page_size: int
    commit_rule_version: str
    lease: LeaseRef

    def __post_init__(self) -> None:
        for name in (
            "cache_id",
            "branch_id",
            "model_revision",
            "adapter_version",
            "quantization_identity",
            "commit_rule_version",
        ):
            _text(getattr(self, name), name)
        for name in (
            "content_digest",
            "prefix_token_ids_digest",
            "semantic_layout_digest",
            "source_layout_digest",
            "source_topology_digest",
            "component_identity_digest",
            "tokenizer_digest",
        ):
            object.__setattr__(
                self, name, _digest_text(getattr(self, name), name)
            )
        if not isinstance(self.owner, RequestGeneration):
            object.__setattr__(self, "owner", _request_generation(self.owner))
        for name, minimum in (
            ("prefix_length", 1),
            ("base_weight_epoch", 0),
            ("kv_generation", 0),
            ("page_size", 1),
        ):
            object.__setattr__(self, name, _integer(getattr(self, name), name, minimum=minimum))
        if not isinstance(self.lease, LeaseRef):
            object.__setattr__(self, "lease", _lease_ref(self.lease, "lease"))

    @property
    def session_id(self) -> str:
        return self.owner.request_key.session_id

    @property
    def request_key(self) -> RequestKey:
        return self.owner.request_key

    @property
    def compatibility_digest(self) -> str:
        return stable_digest(
            "request/prefix-compatibility",
            self.content_digest,
            self.prefix_token_ids_digest,
            self.semantic_layout_digest,
            self.component_identity_digest,
            self.model_revision,
            self.tokenizer_digest,
            self.prefix_length,
            self.base_weight_epoch,
            self.adapter_version,
            self.quantization_identity,
            self.page_size,
            self.commit_rule_version,
        )

    @property
    def digest(self) -> str:
        return stable_digest("request/prefix-cache-ref", self)

    def to_dict(self) -> dict[str, object]:
        return {
            "cache_id": self.cache_id,
            "owner": self.owner.to_dict(),
            "branch_id": self.branch_id,
            "prefix_length": self.prefix_length,
            "content_digest": self.content_digest,
            "prefix_token_ids_digest": self.prefix_token_ids_digest,
            "semantic_layout_digest": self.semantic_layout_digest,
            "source_layout_digest": self.source_layout_digest,
            "source_topology_digest": self.source_topology_digest,
            "component_identity_digest": self.component_identity_digest,
            "model_revision": self.model_revision,
            "tokenizer_digest": self.tokenizer_digest,
            "base_weight_epoch": self.base_weight_epoch,
            "adapter_version": self.adapter_version,
            "quantization_identity": self.quantization_identity,
            "kv_generation": self.kv_generation,
            "page_size": self.page_size,
            "commit_rule_version": self.commit_rule_version,
            "lease": self.lease.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> "PrefixCacheRef":
        fields = {
            "cache_id",
            "owner",
            "branch_id",
            "prefix_length",
            "content_digest",
            "prefix_token_ids_digest",
            "semantic_layout_digest",
            "source_layout_digest",
            "source_topology_digest",
            "component_identity_digest",
            "model_revision",
            "tokenizer_digest",
            "base_weight_epoch",
            "adapter_version",
            "quantization_identity",
            "kv_generation",
            "page_size",
            "commit_rule_version",
            "lease",
        }
        data = _strict(value, "prefix cache ref", fields)
        data["owner"] = _request_generation(data["owner"])
        data["lease"] = _lease_ref(data["lease"], "lease")
        return cls(**data)


@dataclass(frozen=True, slots=True)
class MediaSourceRef:
    """Typed, content-addressed reference to raw media transport."""

    source_id: str
    uri: str
    transport: MediaTransport
    durability: MediaDurability
    content_digest: str
    mime_type: str
    byte_length: int | None = None
    duration_ns: int | None = None
    lease: LeaseRef | None = None
    ready_fence: FenceRef | None = None

    def __post_init__(self) -> None:
        _text(self.source_id, "source_id")
        uri = _text(self.uri, "uri")
        object.__setattr__(
            self, "transport", _enum(MediaTransport, self.transport, "transport")
        )
        object.__setattr__(
            self,
            "durability",
            _enum(MediaDurability, self.durability, "durability"),
        )
        object.__setattr__(
            self,
            "content_digest",
            _digest_text(self.content_digest, "content_digest"),
        )
        mime_type = _text(self.mime_type, "mime_type").lower()
        if "/" not in mime_type or any(character.isspace() for character in mime_type):
            raise RequestContractError("mime_type must be an IANA-style media type")
        object.__setattr__(self, "mime_type", mime_type)
        scheme = urlparse(uri).scheme.lower()
        expected_schemes = {
            MediaTransport.OMNIFLOW_MEDIA: {"omniflow-media"},
            MediaTransport.HTTPS: {"https"},
            MediaTransport.OBJECT_STORE: {"s3", "oss", "gs"},
            MediaTransport.FILE: {"file"},
        }[self.transport]
        if scheme not in expected_schemes:
            raise RequestContractError(
                f"uri scheme {scheme!r} is invalid for transport={self.transport.value}"
            )
        if self.byte_length is not None:
            object.__setattr__(
                self,
                "byte_length",
                _integer(self.byte_length, "byte_length", minimum=1),
            )
        if self.duration_ns is not None:
            object.__setattr__(
                self,
                "duration_ns",
                _integer(self.duration_ns, "duration_ns", minimum=1),
            )
        if self.lease is not None and not isinstance(self.lease, LeaseRef):
            object.__setattr__(self, "lease", _lease_ref(self.lease, "lease"))
        if self.ready_fence is not None and not isinstance(self.ready_fence, FenceRef):
            object.__setattr__(
                self,
                "ready_fence",
                _fence_ref(self.ready_fence, "ready_fence"),
            )
        if self.transport is MediaTransport.OMNIFLOW_MEDIA and self.lease is None:
            raise RequestContractError("omniflow_media transport requires a lease")

    @property
    def digest(self) -> str:
        return stable_digest("request/media-source", self)

    def to_dict(self) -> dict[str, object]:
        return {
            "source_id": self.source_id,
            "uri": self.uri,
            "transport": self.transport.value,
            "durability": self.durability.value,
            "content_digest": self.content_digest,
            "mime_type": self.mime_type,
            "byte_length": self.byte_length,
            "duration_ns": self.duration_ns,
            "lease": None if self.lease is None else self.lease.to_dict(),
            "ready_fence": (
                None if self.ready_fence is None else self.ready_fence.to_dict()
            ),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> "MediaSourceRef":
        data = _strict(
            value,
            "media source ref",
            {
                "source_id",
                "uri",
                "transport",
                "durability",
                "content_digest",
                "mime_type",
            },
            {"byte_length", "duration_ns", "lease", "ready_fence"},
        )
        lease = data.get("lease")
        fence = data.get("ready_fence")
        return cls(
            source_id=data["source_id"],
            uri=data["uri"],
            transport=data["transport"],
            durability=data["durability"],
            content_digest=data["content_digest"],
            mime_type=data["mime_type"],
            byte_length=data.get("byte_length"),
            duration_ns=data.get("duration_ns"),
            lease=None if lease is None else _lease_ref(lease, "lease"),
            ready_fence=(
                None if fence is None else _fence_ref(fence, "ready_fence")
            ),
        )


@dataclass(frozen=True, slots=True)
class NamedTensor:
    """One named tensor in a multimodal condition bundle."""

    name: str
    handle: TensorHandle

    def __post_init__(self) -> None:
        _text(self.name, "named tensor name")
        if not isinstance(self.handle, TensorHandle):
            object.__setattr__(self, "handle", _tensor_handle(self.handle, "handle"))

    def to_dict(self) -> dict[str, object]:
        return {"name": self.name, "handle": self.handle.to_dict()}

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> "NamedTensor":
        data = _strict(value, "named tensor", {"name", "handle"})
        return cls(name=data["name"], handle=_tensor_handle(data["handle"], "handle"))


@dataclass(frozen=True, slots=True)
class ConditionInput:
    """Typed media/control condition, independent of model-specific semantics."""

    condition_id: str
    modality: str
    content_digest: str
    condition_profile_ref: str
    role: str = "condition"
    prompt_run_index: int = 0
    source: MediaSourceRef | None = None
    tensors: tuple[NamedTensor, ...] = ()
    source_tensor_equivalence_digest: str | None = None
    media_shape: tuple[int, ...] = ()
    token_offset: int | None = None
    token_length: int | None = None
    separator_token_ids: tuple[int, ...] = ()
    metadata: FrozenParams = field(default_factory=FrozenParams)

    def __post_init__(self) -> None:
        for name in ("condition_id", "modality", "condition_profile_ref", "role"):
            _text(getattr(self, name), name)
        object.__setattr__(
            self,
            "content_digest",
            _digest_text(self.content_digest, "content_digest"),
        )
        object.__setattr__(
            self,
            "prompt_run_index",
            _integer(self.prompt_run_index, "prompt_run_index", minimum=0),
        )
        if self.source is not None and not isinstance(self.source, MediaSourceRef):
            object.__setattr__(
                self,
                "source",
                MediaSourceRef.from_dict(_mapping(self.source, "source")),
            )
        tensors = tuple(_sequence(self.tensors, "tensors"))
        if not all(isinstance(item, NamedTensor) for item in tensors):
            tensors = tuple(
                item if isinstance(item, NamedTensor) else NamedTensor.from_dict(_mapping(item, "tensor"))
                for item in tensors
            )
        if len({item.name for item in tensors}) != len(tensors):
            raise RequestContractError("condition tensor names must be unique")
        object.__setattr__(
            self, "tensors", tuple(sorted(tensors, key=lambda item: item.name))
        )
        if self.source is None and not tensors:
            raise RequestContractError("condition requires a media source or encoded tensors")
        if self.source is not None and self.source.content_digest != self.content_digest:
            raise RequestContractError(
                "condition content_digest must match its media source"
            )
        if self.source is not None and tensors:
            if self.source_tensor_equivalence_digest is None:
                raise RequestContractError(
                    "source plus encoded tensors require source_tensor_equivalence_digest"
                )
            object.__setattr__(
                self,
                "source_tensor_equivalence_digest",
                _digest_text(
                    self.source_tensor_equivalence_digest,
                    "source_tensor_equivalence_digest",
                ),
            )
        elif self.source_tensor_equivalence_digest is not None:
            raise RequestContractError(
                "source_tensor_equivalence_digest requires both source and tensors"
            )
        media_shape = tuple(
            _integer(item, "media_shape[]", minimum=1)
            for item in _sequence(self.media_shape, "media_shape")
        )
        if self.modality in {"image", "video", "audio"} and not media_shape:
            raise RequestContractError(
                f"{self.modality} condition requires a concrete media_shape"
            )
        object.__setattr__(self, "media_shape", media_shape)
        if (self.token_offset is None) != (self.token_length is None):
            raise RequestContractError(
                "token_offset and token_length must be provided together"
            )
        if self.token_offset is not None:
            object.__setattr__(
                self,
                "token_offset",
                _integer(self.token_offset, "token_offset", minimum=0),
            )
            object.__setattr__(
                self,
                "token_length",
                _integer(self.token_length, "token_length", minimum=1),
            )
        object.__setattr__(
            self,
            "separator_token_ids",
            _ids(self.separator_token_ids, "separator_token_ids"),
        )
        object.__setattr__(self, "metadata", _frozen(self.metadata, "metadata"))

    def to_dict(self) -> dict[str, object]:
        return {
            "condition_id": self.condition_id,
            "modality": self.modality,
            "content_digest": self.content_digest,
            "condition_profile_ref": self.condition_profile_ref,
            "role": self.role,
            "prompt_run_index": self.prompt_run_index,
            "source": None if self.source is None else self.source.to_dict(),
            "tensors": [item.to_dict() for item in self.tensors],
            "source_tensor_equivalence_digest": self.source_tensor_equivalence_digest,
            "media_shape": list(self.media_shape),
            "token_offset": self.token_offset,
            "token_length": self.token_length,
            "separator_token_ids": list(self.separator_token_ids),
            "metadata": self.metadata.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> "ConditionInput":
        data = _strict(
            value,
            "condition input",
            {
                "condition_id",
                "modality",
                "content_digest",
                "condition_profile_ref",
            },
            {
                "role",
                "prompt_run_index",
                "source",
                "tensors",
                "source_tensor_equivalence_digest",
                "media_shape",
                "token_offset",
                "token_length",
                "separator_token_ids",
                "metadata",
            },
        )
        raw_tensors = _sequence(data.get("tensors", ()), "tensors")
        source = data.get("source")
        return cls(
            condition_id=data["condition_id"],
            modality=data["modality"],
            content_digest=data["content_digest"],
            condition_profile_ref=data["condition_profile_ref"],
            role=data.get("role", "condition"),
            prompt_run_index=data.get("prompt_run_index", 0),
            source=(
                None
                if source is None
                else MediaSourceRef.from_dict(_mapping(source, "source"))
            ),
            tensors=tuple(NamedTensor.from_dict(_mapping(item, "tensor")) for item in raw_tensors),
            source_tensor_equivalence_digest=data.get(
                "source_tensor_equivalence_digest"
            ),
            media_shape=tuple(_sequence(data.get("media_shape", ()), "media_shape")),
            token_offset=data.get("token_offset"),
            token_length=data.get("token_length"),
            separator_token_ids=_ids(data.get("separator_token_ids", ()), "separator_token_ids"),
            metadata=_frozen(data.get("metadata", {}), "metadata"),
        )


@dataclass(frozen=True, slots=True)
class BranchInput:
    """One semantically distinct conditioning/guidance branch."""

    branch_id: str
    prefix_mode: PrefixMode = PrefixMode.NONE
    prompt: str | None = None
    messages: tuple[FrozenParams, ...] = ()
    full_input_ids: tuple[int, ...] = ()
    full_input_embeds: TensorHandle | None = None
    embedding_token_axis: int = 0
    dynamic_input_ids: tuple[int, ...] = ()
    prefix_miss_policy: PrefixMissPolicy = PrefixMissPolicy.FAIL
    fallback_input_ids: tuple[int, ...] = ()
    fallback_input_embeds: TensorHandle | None = None
    fallback_embedding_token_axis: int = 0
    fallback_prefix_content_digest: str | None = None
    conditions: tuple[ConditionInput, ...] = ()
    prefix_ref: PrefixCacheRef | None = None
    publish_policy: CachePublishPolicy = CachePublishPolicy.NONE
    metadata: FrozenParams = field(default_factory=FrozenParams)

    def __post_init__(self) -> None:
        _text(self.branch_id, "branch_id")
        object.__setattr__(self, "prefix_mode", _enum(PrefixMode, self.prefix_mode, "prefix_mode"))
        if self.prompt is not None:
            object.__setattr__(self, "prompt", _text(self.prompt, "prompt"))
        messages = tuple(
            _frozen(item, "message")
            for item in _sequence(self.messages, "messages")
        )
        object.__setattr__(self, "messages", messages)
        if self.prompt is not None and messages:
            raise RequestContractError("prompt and messages are mutually exclusive")
        object.__setattr__(self, "full_input_ids", _ids(self.full_input_ids, "full_input_ids"))
        object.__setattr__(
            self, "dynamic_input_ids", _ids(self.dynamic_input_ids, "dynamic_input_ids")
        )
        if self.full_input_embeds is not None and not isinstance(self.full_input_embeds, TensorHandle):
            object.__setattr__(
                self,
                "full_input_embeds",
                _tensor_handle(self.full_input_embeds, "full_input_embeds"),
            )
        object.__setattr__(
            self,
            "embedding_token_axis",
            _integer(self.embedding_token_axis, "embedding_token_axis", minimum=0),
        )
        object.__setattr__(
            self,
            "prefix_miss_policy",
            _enum(
                PrefixMissPolicy,
                self.prefix_miss_policy,
                "prefix_miss_policy",
            ),
        )
        object.__setattr__(
            self,
            "fallback_input_ids",
            _ids(self.fallback_input_ids, "fallback_input_ids"),
        )
        if self.fallback_input_embeds is not None and not isinstance(
            self.fallback_input_embeds, TensorHandle
        ):
            object.__setattr__(
                self,
                "fallback_input_embeds",
                _tensor_handle(
                    self.fallback_input_embeds, "fallback_input_embeds"
                ),
            )
        object.__setattr__(
            self,
            "fallback_embedding_token_axis",
            _integer(
                self.fallback_embedding_token_axis,
                "fallback_embedding_token_axis",
                minimum=0,
            ),
        )
        if self.fallback_prefix_content_digest is not None:
            object.__setattr__(
                self,
                "fallback_prefix_content_digest",
                _digest_text(
                    self.fallback_prefix_content_digest,
                    "fallback_prefix_content_digest",
                ),
            )
        if self.full_input_embeds is None and self.embedding_token_axis != 0:
            raise RequestContractError(
                "embedding_token_axis must be 0 without full_input_embeds"
            )
        if (
            self.fallback_input_embeds is None
            and self.fallback_embedding_token_axis != 0
        ):
            raise RequestContractError(
                "fallback_embedding_token_axis must be 0 without fallback_input_embeds"
            )
        conditions = tuple(_sequence(self.conditions, "conditions"))
        if not all(isinstance(item, ConditionInput) for item in conditions):
            conditions = tuple(
                item if isinstance(item, ConditionInput) else ConditionInput.from_dict(_mapping(item, "condition"))
                for item in conditions
            )
        if len({item.condition_id for item in conditions}) != len(conditions):
            raise RequestContractError("condition_id must be unique within a branch")
        object.__setattr__(self, "conditions", conditions)
        if self.prefix_ref is not None and not isinstance(self.prefix_ref, PrefixCacheRef):
            object.__setattr__(
                self,
                "prefix_ref",
                PrefixCacheRef.from_dict(_mapping(self.prefix_ref, "prefix_ref")),
            )
        object.__setattr__(
            self,
            "publish_policy",
            _enum(CachePublishPolicy, self.publish_policy, "publish_policy"),
        )
        object.__setattr__(self, "metadata", _frozen(self.metadata, "metadata"))
        if self.prefix_ref is not None and self.prefix_ref.branch_id != self.branch_id:
            raise RequestContractError("prefix_ref branch_id does not match branch_id")
        has_raw_text = self.prompt is not None or bool(self.messages)
        has_prepared_text = bool(
            self.full_input_ids
            or self.full_input_embeds is not None
            or self.dynamic_input_ids
            or self.fallback_input_ids
            or self.fallback_input_embeds is not None
        )
        if has_raw_text and has_prepared_text:
            raise RequestContractError(
                "prompt/messages cannot be combined with token IDs or embeddings"
            )
        if self.prefix_mode is PrefixMode.EXTERNAL_KV:
            if self.prefix_ref is None:
                raise RequestContractError("external_kv requires prefix_ref")
            if self.full_input_ids or self.full_input_embeds is not None:
                raise RequestContractError(
                    "external_kv cannot carry active full input payloads; use fallback fields"
                )
            if has_raw_text:
                raise RequestContractError(
                    "external_kv text identity is carried by prefix_ref, not raw prompt/messages"
                )
        elif self.prefix_ref is not None:
            raise RequestContractError("prefix_ref is only valid for external_kv")
        if self.prefix_mode is PrefixMode.NONE:
            if has_prepared_text:
                raise RequestContractError(
                    "prepared token payloads require an explicit prefix_mode"
                )
        elif self.prefix_mode is PrefixMode.RECOMPUTE_IDS:
            if not self.full_input_ids:
                raise RequestContractError("recompute_ids requires full_input_ids")
            if self.full_input_embeds is not None:
                raise RequestContractError(
                    "recompute_ids cannot carry full_input_embeds"
                )
        elif self.prefix_mode is PrefixMode.RECOMPUTE_EMBEDS:
            if not self.full_input_ids or self.full_input_embeds is None:
                raise RequestContractError(
                    "recompute_embeds requires both full_input_ids and full_input_embeds"
                )
            self._validate_embedding_length(
                self.full_input_embeds,
                self.embedding_token_axis,
                self.full_input_ids,
                "full_input_embeds",
            )
        if self.prefix_mode is not PrefixMode.EXTERNAL_KV:
            if self.prefix_miss_policy is not PrefixMissPolicy.FAIL:
                raise RequestContractError(
                    "prefix_miss_policy is only valid for external_kv"
                )
            if (
                self.fallback_input_ids
                or self.fallback_input_embeds is not None
                or self.fallback_prefix_content_digest is not None
            ):
                raise RequestContractError(
                    "fallback payloads are only valid for external_kv"
                )
        elif self.prefix_miss_policy is PrefixMissPolicy.FAIL:
            if (
                self.fallback_input_ids
                or self.fallback_input_embeds is not None
                or self.fallback_prefix_content_digest is not None
            ):
                raise RequestContractError(
                    "fallback payload supplied with prefix_miss_policy=fail"
                )
        elif self.prefix_miss_policy is PrefixMissPolicy.RECOMPUTE_IDS:
            if not self.fallback_input_ids or self.fallback_input_embeds is not None:
                raise RequestContractError(
                    "recompute_ids prefix fallback requires IDs and no embeddings"
                )
        elif self.prefix_miss_policy is PrefixMissPolicy.RECOMPUTE_EMBEDS:
            if not self.fallback_input_ids or self.fallback_input_embeds is None:
                raise RequestContractError(
                    "recompute_embeds prefix fallback requires IDs and embeddings"
                )
            self._validate_embedding_length(
                self.fallback_input_embeds,
                self.fallback_embedding_token_axis,
                self.fallback_input_ids,
                "fallback_input_embeds",
            )
        if self.prefix_miss_policy in (
            PrefixMissPolicy.RECOMPUTE_IDS,
            PrefixMissPolicy.RECOMPUTE_EMBEDS,
        ):
            if self.fallback_prefix_content_digest is None:
                raise RequestContractError(
                    "prefix fallback requires fallback_prefix_content_digest"
                )
            if self.fallback_prefix_content_digest != self.prefix_ref.content_digest:
                raise RequestContractError(
                    "fallback_prefix_content_digest must match prefix_ref.content_digest"
                )
        suffix_source = (
            self.fallback_input_ids
            if self.prefix_mode is PrefixMode.EXTERNAL_KV
            else self.full_input_ids
        )
        if self.dynamic_input_ids and suffix_source:
            if len(self.dynamic_input_ids) > len(suffix_source) or tuple(
                suffix_source[-len(self.dynamic_input_ids) :]
            ) != self.dynamic_input_ids:
                raise RequestContractError(
                    "dynamic_input_ids must be an exact suffix of the full/fallback IDs"
                )
        if (
            self.prefix_mode is PrefixMode.EXTERNAL_KV
            and self.fallback_input_ids
            and len(self.fallback_input_ids)
            != self.prefix_ref.prefix_length + len(self.dynamic_input_ids)
        ):
            raise RequestContractError(
                "fallback_input_ids must equal external prefix plus dynamic suffix"
            )
        if self.prefix_mode is PrefixMode.EXTERNAL_KV and self.fallback_input_ids:
            fallback_prefix_ids = self.fallback_input_ids[
                : self.prefix_ref.prefix_length
            ]
            if (
                token_ids_digest(fallback_prefix_ids)
                != self.prefix_ref.prefix_token_ids_digest
            ):
                raise RequestContractError(
                    "fallback prefix token IDs do not match prefix_ref identity"
                )

    @staticmethod
    def _validate_embedding_length(
        handle: TensorHandle,
        token_axis: int,
        input_ids: tuple[int, ...],
        field_name: str,
    ) -> None:
        if handle.spec.kind is not ArtifactKind.EMBEDDINGS:
            raise RequestContractError(
                f"{field_name} artifact kind must be embeddings"
            )
        if token_axis >= len(handle.spec.shape):
            raise RequestContractError(
                f"{field_name} token axis is outside the artifact shape"
            )
        token_dimension = handle.spec.shape[token_axis]
        if not isinstance(token_dimension, int) or token_dimension != len(input_ids):
            raise RequestContractError(
                f"{field_name} token dimension must equal the input ID length"
            )
        declared_token_ids_digest = handle.spec.metadata.get("token_ids_digest")
        if declared_token_ids_digest is None:
            raise RequestContractError(
                f"{field_name} metadata.token_ids_digest is required"
            )
        declared_token_ids_digest = _digest_text(
            declared_token_ids_digest,
            f"{field_name} metadata.token_ids_digest",
        )
        if declared_token_ids_digest != token_ids_digest(input_ids):
            raise RequestContractError(
                f"{field_name} metadata.token_ids_digest does not match input IDs"
            )

    @property
    def digest(self) -> str:
        return stable_digest("request/branch", self)

    def to_dict(self) -> dict[str, object]:
        return {
            "branch_id": self.branch_id,
            "prefix_mode": self.prefix_mode.value,
            "prompt": self.prompt,
            "messages": [item.to_dict() for item in self.messages],
            "full_input_ids": list(self.full_input_ids),
            "full_input_embeds": None if self.full_input_embeds is None else self.full_input_embeds.to_dict(),
            "embedding_token_axis": self.embedding_token_axis,
            "dynamic_input_ids": list(self.dynamic_input_ids),
            "prefix_miss_policy": self.prefix_miss_policy.value,
            "fallback_input_ids": list(self.fallback_input_ids),
            "fallback_input_embeds": (
                None
                if self.fallback_input_embeds is None
                else self.fallback_input_embeds.to_dict()
            ),
            "fallback_embedding_token_axis": self.fallback_embedding_token_axis,
            "fallback_prefix_content_digest": self.fallback_prefix_content_digest,
            "conditions": [item.to_dict() for item in self.conditions],
            "prefix_ref": None if self.prefix_ref is None else self.prefix_ref.to_dict(),
            "publish_policy": self.publish_policy.value,
            "metadata": self.metadata.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> "BranchInput":
        data = _strict(
            value,
            "branch input",
            {"branch_id"},
            {
                "prefix_mode",
                "prompt",
                "messages",
                "full_input_ids",
                "full_input_embeds",
                "embedding_token_axis",
                "dynamic_input_ids",
                "prefix_miss_policy",
                "fallback_input_ids",
                "fallback_input_embeds",
                "fallback_embedding_token_axis",
                "fallback_prefix_content_digest",
                "conditions",
                "prefix_ref",
                "publish_policy",
                "metadata",
            },
        )
        embeds = data.get("full_input_embeds")
        fallback_embeds = data.get("fallback_input_embeds")
        prefix_ref = data.get("prefix_ref")
        return cls(
            branch_id=data["branch_id"],
            prefix_mode=data.get("prefix_mode", PrefixMode.NONE.value),
            prompt=data.get("prompt"),
            messages=tuple(
                _frozen(item, "message")
                for item in _sequence(data.get("messages", ()), "messages")
            ),
            full_input_ids=_ids(data.get("full_input_ids", ()), "full_input_ids"),
            full_input_embeds=None if embeds is None else _tensor_handle(embeds, "full_input_embeds"),
            embedding_token_axis=data.get("embedding_token_axis", 0),
            dynamic_input_ids=_ids(data.get("dynamic_input_ids", ()), "dynamic_input_ids"),
            prefix_miss_policy=data.get(
                "prefix_miss_policy", PrefixMissPolicy.FAIL.value
            ),
            fallback_input_ids=_ids(
                data.get("fallback_input_ids", ()), "fallback_input_ids"
            ),
            fallback_input_embeds=(
                None
                if fallback_embeds is None
                else _tensor_handle(fallback_embeds, "fallback_input_embeds")
            ),
            fallback_embedding_token_axis=data.get(
                "fallback_embedding_token_axis", 0
            ),
            fallback_prefix_content_digest=data.get(
                "fallback_prefix_content_digest"
            ),
            conditions=tuple(
                ConditionInput.from_dict(_mapping(item, "condition"))
                for item in _sequence(data.get("conditions", ()), "conditions")
            ),
            prefix_ref=None if prefix_ref is None else PrefixCacheRef.from_dict(_mapping(prefix_ref, "prefix_ref")),
            publish_policy=data.get("publish_policy", CachePublishPolicy.NONE.value),
            metadata=_frozen(data.get("metadata", {}), "metadata"),
        )


@dataclass(frozen=True, slots=True)
class RNGStreamSpec:
    name: str
    seed: int
    algorithm: str = "philox"
    version: str = "1"

    def __post_init__(self) -> None:
        for name in ("name", "algorithm", "version"):
            _text(getattr(self, name), name)
        object.__setattr__(self, "seed", _integer(self.seed, "seed"))

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "seed": self.seed,
            "algorithm": self.algorithm,
            "version": self.version,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> "RNGStreamSpec":
        data = _strict(
            value,
            "RNG stream",
            {"name", "seed"},
            {"algorithm", "version"},
        )
        return cls(**data)


@dataclass(frozen=True, slots=True)
class DiffusionSamplingParams:
    solver: str
    num_steps: int
    seed: int
    num_outputs: int = 1
    guidance_mode: GuidanceMode = GuidanceMode.NONE
    guidance_scale: float = 1.0
    eta: float = 0.0
    rng_stream: str = "diffusion"
    rng_algorithm: str = "philox"
    rng_version: str = "1"
    additional_rng_streams: tuple[RNGStreamSpec, ...] = ()
    params: FrozenParams = field(default_factory=FrozenParams)

    def __post_init__(self) -> None:
        _text(self.solver, "solver")
        for name in ("rng_stream", "rng_algorithm", "rng_version"):
            _text(getattr(self, name), name)
        object.__setattr__(self, "num_steps", _integer(self.num_steps, "num_steps", minimum=1))
        object.__setattr__(self, "seed", _integer(self.seed, "seed"))
        object.__setattr__(self, "num_outputs", _integer(self.num_outputs, "num_outputs", minimum=1))
        object.__setattr__(
            self, "guidance_mode", _enum(GuidanceMode, self.guidance_mode, "guidance_mode")
        )
        object.__setattr__(
            self,
            "guidance_scale",
            _finite(self.guidance_scale, "guidance_scale", minimum=0.0),
        )
        object.__setattr__(self, "eta", _finite(self.eta, "eta", minimum=0.0))
        additional = tuple(
            item
            if isinstance(item, RNGStreamSpec)
            else RNGStreamSpec.from_dict(_mapping(item, "RNG stream"))
            for item in _sequence(
                self.additional_rng_streams, "additional_rng_streams"
            )
        )
        names = [item.name for item in additional]
        if self.rng_stream in names or len(set(names)) != len(names):
            raise RequestContractError("RNG stream names must be unique")
        object.__setattr__(
            self,
            "additional_rng_streams",
            tuple(sorted(additional, key=lambda item: item.name)),
        )
        object.__setattr__(self, "params", _frozen(self.params, "sampling params"))

    @property
    def digest(self) -> str:
        return stable_digest("request/sampling", self)

    def to_dict(self) -> dict[str, object]:
        return {
            "solver": self.solver,
            "num_steps": self.num_steps,
            "seed": self.seed,
            "rng_stream": self.rng_stream,
            "rng_algorithm": self.rng_algorithm,
            "rng_version": self.rng_version,
            "additional_rng_streams": [
                item.to_dict() for item in self.additional_rng_streams
            ],
            "num_outputs": self.num_outputs,
            "guidance_mode": self.guidance_mode.value,
            "guidance_scale": self.guidance_scale,
            "eta": self.eta,
            "params": self.params.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> "DiffusionSamplingParams":
        data = _strict(
            value,
            "sampling params",
            {"solver", "num_steps", "seed"},
            {
                "rng_stream",
                "rng_algorithm",
                "rng_version",
                "additional_rng_streams",
                "num_outputs",
                "guidance_mode",
                "guidance_scale",
                "eta",
                "params",
            },
        )
        return cls(
            solver=data["solver"],
            num_steps=data["num_steps"],
            seed=data["seed"],
            rng_stream=data.get("rng_stream", "diffusion"),
            rng_algorithm=data.get("rng_algorithm", "philox"),
            rng_version=data.get("rng_version", "1"),
            additional_rng_streams=tuple(
                RNGStreamSpec.from_dict(_mapping(item, "RNG stream"))
                for item in _sequence(
                    data.get("additional_rng_streams", ()),
                    "additional_rng_streams",
                )
            ),
            num_outputs=data.get("num_outputs", 1),
            guidance_mode=data.get("guidance_mode", GuidanceMode.NONE.value),
            guidance_scale=data.get("guidance_scale", 1.0),
            eta=data.get("eta", 0.0),
            params=_frozen(data.get("params", {}), "sampling params"),
        )


@dataclass(frozen=True, slots=True)
class StreamPolicy:
    mode: RequestStreamMode = RequestStreamMode.FINAL
    preview_interval_steps: int = 0
    max_chunks: int | None = None
    semantic_chunk_profile_ref: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "mode", _enum(RequestStreamMode, self.mode, "stream mode"))
        object.__setattr__(
            self,
            "preview_interval_steps",
            _integer(self.preview_interval_steps, "preview_interval_steps", minimum=0),
        )
        if self.max_chunks is not None:
            object.__setattr__(self, "max_chunks", _integer(self.max_chunks, "max_chunks", minimum=1))
        if self.semantic_chunk_profile_ref is not None:
            object.__setattr__(
                self,
                "semantic_chunk_profile_ref",
                _text(
                    self.semantic_chunk_profile_ref,
                    "semantic_chunk_profile_ref",
                ),
            )
        if self.mode in (RequestStreamMode.PREVIEW, RequestStreamMode.PREVIEW_AND_CHUNK):
            if self.preview_interval_steps < 1:
                raise RequestContractError("preview streaming requires preview_interval_steps >= 1")
        elif self.preview_interval_steps != 0:
            raise RequestContractError(
                "preview_interval_steps must be 0 without preview streaming"
            )
        if self.mode in (RequestStreamMode.CHUNK, RequestStreamMode.PREVIEW_AND_CHUNK):
            if self.max_chunks is None:
                raise RequestContractError("chunk streaming requires max_chunks")
            if self.semantic_chunk_profile_ref is None:
                raise RequestContractError(
                    "chunk streaming requires semantic_chunk_profile_ref"
                )
        elif self.max_chunks is not None or self.semantic_chunk_profile_ref is not None:
            raise RequestContractError(
                "chunk fields require chunk streaming"
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "mode": self.mode.value,
            "preview_interval_steps": self.preview_interval_steps,
            "max_chunks": self.max_chunks,
            "semantic_chunk_profile_ref": self.semantic_chunk_profile_ref,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> "StreamPolicy":
        data = _strict(
            value,
            "stream policy",
            set(),
            {
                "mode",
                "preview_interval_steps",
                "max_chunks",
                "semantic_chunk_profile_ref",
            },
        )
        return cls(**data)


@dataclass(frozen=True, slots=True)
class OutputProductSpec:
    """One independently shaped and materialized final output product."""

    product_id: str
    modality: OutputModality
    shape: tuple[int, ...]
    dtype: str = "float32"
    timebase_num: int | None = None
    timebase_den: int | None = None
    codec: str | None = None
    container: str | None = None
    materialize_policy: RequestMaterializePolicy = (
        RequestMaterializePolicy.DEVICE_HANDLE
    )
    metadata: FrozenParams = field(default_factory=FrozenParams)

    def __post_init__(self) -> None:
        _text(self.product_id, "product_id")
        object.__setattr__(
            self,
            "modality",
            _enum(OutputModality, self.modality, "output modality"),
        )
        concrete_shape = tuple(
            _integer(item, "output shape[]", minimum=1)
            for item in _sequence(self.shape, "output shape")
        )
        if not concrete_shape:
            raise RequestContractError("output shape must not be empty")
        object.__setattr__(self, "shape", concrete_shape)
        try:
            object.__setattr__(self, "dtype", normalize_dtype(self.dtype))
        except ValueError as error:
            raise RequestContractError(str(error)) from error
        if (self.timebase_num is None) != (self.timebase_den is None):
            raise RequestContractError(
                "timebase_num and timebase_den must be provided together"
            )
        if self.timebase_num is not None:
            object.__setattr__(
                self,
                "timebase_num",
                _integer(self.timebase_num, "timebase_num", minimum=1),
            )
            object.__setattr__(
                self,
                "timebase_den",
                _integer(self.timebase_den, "timebase_den", minimum=1),
            )
        for name in ("codec", "container"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _text(value, name).lower())
        object.__setattr__(
            self,
            "materialize_policy",
            _enum(
                RequestMaterializePolicy,
                self.materialize_policy,
                "materialize_policy",
            ),
        )
        object.__setattr__(
            self, "metadata", _frozen(self.metadata, "output product metadata")
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "product_id": self.product_id,
            "modality": self.modality.value,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "timebase_num": self.timebase_num,
            "timebase_den": self.timebase_den,
            "codec": self.codec,
            "container": self.container,
            "materialize_policy": self.materialize_policy.value,
            "metadata": self.metadata.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> "OutputProductSpec":
        data = _strict(
            value,
            "output product",
            {"product_id", "modality", "shape"},
            {
                "dtype",
                "timebase_num",
                "timebase_den",
                "codec",
                "container",
                "materialize_policy",
                "metadata",
            },
        )
        return cls(
            product_id=data["product_id"],
            modality=data["modality"],
            shape=tuple(_sequence(data["shape"], "output shape")),
            dtype=data.get("dtype", "float32"),
            timebase_num=data.get("timebase_num"),
            timebase_den=data.get("timebase_den"),
            codec=data.get("codec"),
            container=data.get("container"),
            materialize_policy=data.get(
                "materialize_policy",
                RequestMaterializePolicy.DEVICE_HANDLE.value,
            ),
            metadata=_frozen(data.get("metadata", {}), "output product metadata"),
        )


@dataclass(frozen=True, slots=True)
class OutputSpec:
    products: tuple[OutputProductSpec, ...]
    primary_product_id: str | None = None
    mux_policy: str = "none"
    artifacts: tuple[RequestArtifact, ...] = (RequestArtifact.FINAL,)
    trajectory_stride: int = 1
    max_trajectory_bytes: int = 0
    metadata: FrozenParams = field(default_factory=FrozenParams)

    def __post_init__(self) -> None:
        products = tuple(
            item
            if isinstance(item, OutputProductSpec)
            else OutputProductSpec.from_dict(_mapping(item, "output product"))
            for item in _sequence(self.products, "products")
        )
        if not products:
            raise RequestContractError("output products must not be empty")
        product_ids = [item.product_id for item in products]
        if len(set(product_ids)) != len(product_ids):
            raise RequestContractError("output product_id values must be unique")
        object.__setattr__(self, "products", products)
        primary = self.primary_product_id or products[0].product_id
        if primary not in product_ids:
            raise RequestContractError("primary_product_id does not name an output product")
        object.__setattr__(self, "primary_product_id", primary)
        object.__setattr__(self, "mux_policy", _text(self.mux_policy, "mux_policy"))
        artifacts = tuple(
            _enum(RequestArtifact, item, "output artifact")
            for item in _sequence(self.artifacts, "output artifacts")
        )
        if not artifacts or RequestArtifact.FINAL not in artifacts:
            raise RequestContractError("output artifacts must include final")
        if len(set(artifacts)) != len(artifacts):
            raise RequestContractError("output artifacts must be unique")
        artifact_order = {item: index for index, item in enumerate(RequestArtifact)}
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
            _integer(self.max_trajectory_bytes, "max_trajectory_bytes", minimum=0),
        )
        object.__setattr__(
            self, "metadata", _frozen(self.metadata, "output metadata")
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "products": [item.to_dict() for item in self.products],
            "primary_product_id": self.primary_product_id,
            "mux_policy": self.mux_policy,
            "artifacts": [item.value for item in self.artifacts],
            "trajectory_stride": self.trajectory_stride,
            "max_trajectory_bytes": self.max_trajectory_bytes,
            "metadata": self.metadata.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> "OutputSpec":
        data = _strict(
            value,
            "output spec",
            {"products"},
            {
                "primary_product_id",
                "mux_policy",
                "artifacts",
                "trajectory_stride",
                "max_trajectory_bytes",
                "metadata",
            },
        )
        return cls(
            products=tuple(
                OutputProductSpec.from_dict(_mapping(item, "output product"))
                for item in _sequence(data["products"], "products")
            ),
            primary_product_id=data.get("primary_product_id"),
            mux_policy=data.get("mux_policy", "none"),
            artifacts=tuple(
                _sequence(
                    data.get("artifacts", (RequestArtifact.FINAL.value,)),
                    "artifacts",
                )
            ),
            trajectory_stride=data.get("trajectory_stride", 1),
            max_trajectory_bytes=data.get("max_trajectory_bytes", 0),
            metadata=_frozen(data.get("metadata", {}), "output metadata"),
        )


@dataclass(frozen=True, slots=True)
class DiffusionRequest:
    """Complete canonical input to ``DiffusionEngine.submit``."""

    request_generation: RequestGeneration
    model_id: str
    model_revision: str
    model_variant: str
    model_manifest_digest: str
    task: str
    branches: tuple[BranchInput, ...]
    sampling: DiffusionSamplingParams
    output: OutputSpec
    stream: StreamPolicy = field(default_factory=StreamPolicy)
    execution_profile_ref: str = "default"
    cache_profile_ref: str = "none"
    priority: int = 0
    deadline_ns: int | None = None
    abort_policy: AbortPolicy = AbortPolicy.SAFE_POINT
    controls: FrozenParams = field(default_factory=FrozenParams)
    metadata: FrozenParams = field(default_factory=FrozenParams)

    _REQUIRED: ClassVar[frozenset[str]] = frozenset(
        {
            "request_generation",
            "model_id",
            "model_revision",
            "model_variant",
            "model_manifest_digest",
            "task",
            "branches",
            "sampling",
            "output",
        }
    )
    _OPTIONAL: ClassVar[frozenset[str]] = frozenset(
        {
            "stream",
            "execution_profile_ref",
            "cache_profile_ref",
            "priority",
            "deadline_ns",
            "abort_policy",
            "controls",
            "metadata",
        }
    )

    def __post_init__(self) -> None:
        if not isinstance(self.request_generation, RequestGeneration):
            object.__setattr__(self, "request_generation", _request_generation(self.request_generation))
        for name in (
            "model_id",
            "model_revision",
            "model_variant",
            "task",
            "execution_profile_ref",
            "cache_profile_ref",
        ):
            _text(getattr(self, name), name)
        object.__setattr__(
            self,
            "model_manifest_digest",
            _digest_text(self.model_manifest_digest, "model_manifest_digest"),
        )
        branches = tuple(_sequence(self.branches, "branches"))
        if not branches:
            raise RequestContractError("branches must not be empty")
        if not all(isinstance(item, BranchInput) for item in branches):
            branches = tuple(
                item if isinstance(item, BranchInput) else BranchInput.from_dict(_mapping(item, "branch"))
                for item in branches
            )
        branch_ids = [item.branch_id for item in branches]
        if len(set(branch_ids)) != len(branch_ids):
            raise RequestContractError("branch_id must be unique within a request")
        object.__setattr__(self, "branches", branches)
        if not isinstance(self.sampling, DiffusionSamplingParams):
            object.__setattr__(self, "sampling", DiffusionSamplingParams.from_dict(_mapping(self.sampling, "sampling")))
        if not isinstance(self.output, OutputSpec):
            object.__setattr__(self, "output", OutputSpec.from_dict(_mapping(self.output, "output")))
        if not isinstance(self.stream, StreamPolicy):
            object.__setattr__(self, "stream", StreamPolicy.from_dict(_mapping(self.stream, "stream")))
        object.__setattr__(self, "priority", _integer(self.priority, "priority"))
        if self.deadline_ns is not None:
            object.__setattr__(self, "deadline_ns", _integer(self.deadline_ns, "deadline_ns", minimum=1))
        object.__setattr__(self, "abort_policy", _enum(AbortPolicy, self.abort_policy, "abort_policy"))
        object.__setattr__(self, "controls", _frozen(self.controls, "controls"))
        object.__setattr__(self, "metadata", _frozen(self.metadata, "metadata"))
        if self.sampling.guidance_mode is GuidanceMode.CLASSICAL and len(branches) < 2:
            raise RequestContractError("classical guidance requires at least two branches")
        if self.sampling.guidance_mode is GuidanceMode.NONE and len(branches) != 1:
            raise RequestContractError("guidance_mode=none requires exactly one branch")

    @property
    def request_key(self) -> RequestKey:
        return self.request_generation.request_key

    @property
    def generation(self) -> int:
        return self.request_generation.generation

    @property
    def request_id(self) -> str:
        return self.request_generation.digest

    @property
    def digest(self) -> str:
        return stable_digest("request/diffusion", self)

    def to_dict(self) -> dict[str, object]:
        return {
            "request_generation": self.request_generation.to_dict(),
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "model_variant": self.model_variant,
            "model_manifest_digest": self.model_manifest_digest,
            "task": self.task,
            "branches": [item.to_dict() for item in self.branches],
            "sampling": self.sampling.to_dict(),
            "output": self.output.to_dict(),
            "stream": self.stream.to_dict(),
            "execution_profile_ref": self.execution_profile_ref,
            "cache_profile_ref": self.cache_profile_ref,
            "priority": self.priority,
            "deadline_ns": self.deadline_ns,
            "abort_policy": self.abort_policy.value,
            "controls": self.controls.to_dict(),
            "metadata": self.metadata.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> "DiffusionRequest":
        data = _strict(value, "diffusion request", cls._REQUIRED, cls._OPTIONAL)
        return cls(
            request_generation=_request_generation(data["request_generation"]),
            model_id=data["model_id"],
            model_revision=data["model_revision"],
            model_variant=data["model_variant"],
            model_manifest_digest=data["model_manifest_digest"],
            task=data["task"],
            branches=tuple(
                BranchInput.from_dict(_mapping(item, "branch"))
                for item in _sequence(data["branches"], "branches")
            ),
            sampling=DiffusionSamplingParams.from_dict(_mapping(data["sampling"], "sampling")),
            output=OutputSpec.from_dict(_mapping(data["output"], "output")),
            stream=StreamPolicy.from_dict(_mapping(data.get("stream", {}), "stream")),
            execution_profile_ref=data.get("execution_profile_ref", "default"),
            cache_profile_ref=data.get("cache_profile_ref", "none"),
            priority=data.get("priority", 0),
            deadline_ns=data.get("deadline_ns"),
            abort_policy=data.get("abort_policy", AbortPolicy.SAFE_POINT.value),
            controls=_frozen(data.get("controls", {}), "controls"),
            metadata=_frozen(data.get("metadata", {}), "metadata"),
        )


__all__ = (
    "AbortPolicy",
    "BranchInput",
    "CachePublishPolicy",
    "ConditionInput",
    "DiffusionRequest",
    "DiffusionSamplingParams",
    "GuidanceMode",
    "MediaDurability",
    "MediaSourceRef",
    "MediaTransport",
    "NamedTensor",
    "OutputModality",
    "OutputProductSpec",
    "OutputSpec",
    "PrefixCacheRef",
    "PrefixMissPolicy",
    "PrefixMode",
    "RNGStreamSpec",
    "RequestArtifact",
    "RequestContractError",
    "RequestMaterializePolicy",
    "RequestStreamMode",
    "StreamPolicy",
    "token_ids_digest",
)
