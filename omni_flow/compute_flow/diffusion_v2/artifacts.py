"""Typed, immutable artifact references for diffusion V2.

The classes in this module describe data; they never allocate, transfer, free,
or synchronize it.  In particular :class:`PagedKVViewRef` is an explicitly
non-owning borrow issued by GlobalParameter/MemoryManager.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
import re
from typing import Union

from .identity import FrozenParams, IdentityContractError, stable_digest


class ArtifactContractError(ValueError):
    """Raised when artifact metadata is ambiguous or unsafe."""


def _require_id(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ArtifactContractError(f"{field_name} must be a non-empty string")
    return value


def _require_non_negative_int(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ArtifactContractError(f"{field_name} must be an integer")
    if value < 0:
        raise ArtifactContractError(f"{field_name} must be non-negative")
    return value


def _require_positive_int(value: object, field_name: str) -> int:
    result = _require_non_negative_int(value, field_name)
    if result == 0:
        raise ArtifactContractError(f"{field_name} must be positive")
    return result


def _require_mapping(value: object, field_name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or not all(
        isinstance(key, str) for key in value
    ):
        raise ArtifactContractError(f"{field_name} must be a string-keyed mapping")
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
        raise ArtifactContractError(f"missing fields: {sorted(missing)!r}")
    if unknown:
        raise ArtifactContractError(f"unknown fields: {sorted(unknown)!r}")


def _frozen_params(value: object, field_name: str) -> FrozenParams:
    if isinstance(value, FrozenParams):
        return value
    try:
        return FrozenParams(_require_mapping(value, field_name))
    except IdentityContractError as exc:
        raise ArtifactContractError(str(exc)) from exc


class ArtifactKind(str, Enum):
    """Semantic artifact categories understood by the V2 program ABI."""

    TENSOR = "tensor"
    TEXT = "text"
    TOKEN_IDS = "token_ids"
    EMBEDDINGS = "embeddings"
    CONDITION = "condition"
    MASK = "mask"
    TIMESTEP = "timestep"
    LATENT = "latent"
    NOISE_PREDICTION = "noise_prediction"
    KV_CACHE = "kv_cache"
    IMAGE = "image"
    VIDEO = "video"
    AUDIO = "audio"
    ACTION = "action"
    MESH = "mesh"
    TRAJECTORY = "trajectory"
    METADATA = "metadata"
    BYTES = "bytes"


class Ownership(str, Enum):
    """Who may release or mutate storage referenced by a tensor handle."""

    OWNED = "owned"
    BORROWED = "borrowed"
    SHARED_READ_ONLY = "shared_read_only"

    # Readable alias for contracts that want to emphasize absence of ownership.
    NON_OWNING = "borrowed"


class PagedKVAccess(str, Enum):
    READ_ONLY = "read_only"
    READ_WRITE = "read_write"


_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")


ShapeDim = Union[int, str, None]


_DTYPE_ALIASES = {
    "half": "float16",
    "fp16": "float16",
    "torch.float16": "float16",
    "bf16": "bfloat16",
    "torch.bfloat16": "bfloat16",
    "float": "float32",
    "fp32": "float32",
    "torch.float32": "float32",
    "double": "float64",
    "fp64": "float64",
    "torch.float64": "float64",
    "torch.float8_e4m3fn": "float8_e4m3fn",
    "torch.float8_e5m2": "float8_e5m2",
    "torch.complex64": "complex64",
    "torch.complex128": "complex128",
    "long": "int64",
    "torch.int64": "int64",
    "torch.int32": "int32",
    "torch.int16": "int16",
    "torch.int8": "int8",
    "torch.uint8": "uint8",
    "torch.bool": "bool",
}

_SUPPORTED_DTYPES = frozenset(
    {
        "bool",
        "uint8",
        "int8",
        "int16",
        "int32",
        "int64",
        "float8_e4m3fn",
        "float8_e5m2",
        "float16",
        "bfloat16",
        "float32",
        "float64",
        "complex64",
        "complex128",
        "utf8",
        "bytes",
        "json",
    }
)


def normalize_dtype(value: object) -> str:
    """Normalize a framework-free dtype name and reject unknown spellings."""

    dtype = _require_id(value, "dtype").lower()
    dtype = _DTYPE_ALIASES.get(dtype, dtype)
    if dtype not in _SUPPORTED_DTYPES:
        raise ArtifactContractError(f"unsupported dtype: {value!r}")
    return dtype


def _normalize_shape(value: object) -> tuple[ShapeDim, ...]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise ArtifactContractError("shape must be a sequence of dimensions")
    dimensions: list[ShapeDim] = []
    for index, dimension in enumerate(value):
        if dimension is None:
            dimensions.append(None)
        elif isinstance(dimension, bool):
            raise ArtifactContractError(f"shape[{index}] must not be boolean")
        elif isinstance(dimension, int):
            if dimension < 0:
                raise ArtifactContractError(
                    f"shape[{index}] must be non-negative or symbolic"
                )
            dimensions.append(dimension)
        elif isinstance(dimension, str) and dimension.strip():
            dimensions.append(dimension)
        else:
            raise ArtifactContractError(
                f"shape[{index}] must be a non-negative int, non-empty symbol, or None"
            )
    return tuple(dimensions)


def _enum_value(enum_type: type[Enum], value: object, field_name: str) -> Enum:
    if isinstance(value, enum_type):
        return value
    if not isinstance(value, str):
        raise ArtifactContractError(f"{field_name} must be a string enum value")
    try:
        return enum_type(value)
    except ValueError as exc:
        raise ArtifactContractError(
            f"unsupported {field_name}: {value!r}"
        ) from exc


@dataclass(frozen=True)
class ArtifactSpec:
    """Logical ABI of an artifact, independent of its current storage."""

    name: str
    kind: ArtifactKind
    shape: tuple[ShapeDim, ...]
    dtype: str
    layout: str | None = None
    optional: bool = False
    metadata: FrozenParams = field(default_factory=FrozenParams)

    def __post_init__(self) -> None:
        _require_id(self.name, "name")
        object.__setattr__(self, "kind", _enum_value(ArtifactKind, self.kind, "kind"))
        object.__setattr__(self, "shape", _normalize_shape(self.shape))
        object.__setattr__(self, "dtype", normalize_dtype(self.dtype))
        if self.layout is not None:
            _require_id(self.layout, "layout")
        if not isinstance(self.optional, bool):
            raise ArtifactContractError("optional must be a bool")
        object.__setattr__(
            self, "metadata", _frozen_params(self.metadata, "metadata")
        )

    @property
    def digest(self) -> str:
        return stable_digest("artifact/spec", self)

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "kind": self.kind.value,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "layout": self.layout,
            "optional": self.optional,
            "metadata": self.metadata.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> "ArtifactSpec":
        data = _require_mapping(value, "artifact spec")
        _require_keys(
            data,
            required=frozenset({"name", "kind", "shape", "dtype"}),
            optional=frozenset({"layout", "optional", "metadata"}),
        )
        return cls(
            name=data["name"],  # type: ignore[arg-type]
            kind=data["kind"],  # type: ignore[arg-type]
            shape=data["shape"],  # type: ignore[arg-type]
            dtype=data["dtype"],  # type: ignore[arg-type]
            layout=data.get("layout"),  # type: ignore[arg-type]
            optional=data.get("optional", False),  # type: ignore[arg-type]
            metadata=_frozen_params(data.get("metadata", {}), "metadata"),
        )


@dataclass(frozen=True)
class FenceRef:
    """Opaque completion fence reference; this object cannot wait on it."""

    fence_id: str
    generation: int = 0
    producer: str = "local"

    def __post_init__(self) -> None:
        _require_id(self.fence_id, "fence_id")
        _require_non_negative_int(self.generation, "generation")
        _require_id(self.producer, "producer")

    @property
    def digest(self) -> str:
        return stable_digest("artifact/fence-ref", self)

    def to_dict(self) -> dict[str, object]:
        return {
            "fence_id": self.fence_id,
            "generation": self.generation,
            "producer": self.producer,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> "FenceRef":
        data = _require_mapping(value, "fence ref")
        _require_keys(
            data,
            required=frozenset({"fence_id"}),
            optional=frozenset({"generation", "producer"}),
        )
        return cls(
            fence_id=data["fence_id"],  # type: ignore[arg-type]
            generation=data.get("generation", 0),  # type: ignore[arg-type]
            producer=data.get("producer", "local"),  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class LeaseRef:
    """Opaque storage lease reference; this object cannot renew or release it."""

    lease_id: str
    generation: int = 0
    issuer: str = "global-parameter"
    expires_at_ns: int | None = None

    def __post_init__(self) -> None:
        _require_id(self.lease_id, "lease_id")
        _require_non_negative_int(self.generation, "generation")
        _require_id(self.issuer, "issuer")
        if self.expires_at_ns is not None:
            _require_non_negative_int(self.expires_at_ns, "expires_at_ns")

    @property
    def digest(self) -> str:
        return stable_digest("artifact/lease-ref", self)

    def to_dict(self) -> dict[str, object]:
        return {
            "lease_id": self.lease_id,
            "generation": self.generation,
            "issuer": self.issuer,
            "expires_at_ns": self.expires_at_ns,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> "LeaseRef":
        data = _require_mapping(value, "lease ref")
        _require_keys(
            data,
            required=frozenset({"lease_id"}),
            optional=frozenset(
                {"generation", "issuer", "expires_at_ns"}
            ),
        )
        return cls(
            lease_id=data["lease_id"],  # type: ignore[arg-type]
            generation=data.get("generation", 0),  # type: ignore[arg-type]
            issuer=data.get("issuer", "global-parameter"),  # type: ignore[arg-type]
            expires_at_ns=data.get("expires_at_ns"),  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class TensorHandle:
    """Framework-free reference to externally managed tensor storage."""

    handle_id: str
    spec: ArtifactSpec
    device: str
    ownership: Ownership = Ownership.BORROWED
    generation: int = 0
    lease: LeaseRef | None = None
    ready_fence: FenceRef | None = None
    byte_offset: int = 0
    nbytes: int | None = None

    def __post_init__(self) -> None:
        _require_id(self.handle_id, "handle_id")
        if not isinstance(self.spec, ArtifactSpec):
            raise ArtifactContractError("spec must be an ArtifactSpec")
        _require_id(self.device, "device")
        object.__setattr__(
            self, "ownership", _enum_value(Ownership, self.ownership, "ownership")
        )
        _require_non_negative_int(self.generation, "generation")
        if self.lease is not None and not isinstance(self.lease, LeaseRef):
            raise ArtifactContractError("lease must be a LeaseRef or None")
        if self.ready_fence is not None and not isinstance(
            self.ready_fence, FenceRef
        ):
            raise ArtifactContractError(
                "ready_fence must be a FenceRef or None"
            )
        _require_non_negative_int(self.byte_offset, "byte_offset")
        if self.nbytes is not None:
            _require_non_negative_int(self.nbytes, "nbytes")

    @property
    def digest(self) -> str:
        return stable_digest("artifact/tensor-handle", self)

    def to_dict(self) -> dict[str, object]:
        return {
            "handle_id": self.handle_id,
            "spec": self.spec.to_dict(),
            "device": self.device,
            "ownership": self.ownership.value,
            "generation": self.generation,
            "lease": None if self.lease is None else self.lease.to_dict(),
            "ready_fence": (
                None if self.ready_fence is None else self.ready_fence.to_dict()
            ),
            "byte_offset": self.byte_offset,
            "nbytes": self.nbytes,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> "TensorHandle":
        data = _require_mapping(value, "tensor handle")
        _require_keys(
            data,
            required=frozenset({"handle_id", "spec", "device"}),
            optional=frozenset(
                {
                    "ownership",
                    "generation",
                    "lease",
                    "ready_fence",
                    "byte_offset",
                    "nbytes",
                }
            ),
        )
        raw_lease = data.get("lease")
        raw_fence = data.get("ready_fence")
        return cls(
            handle_id=data["handle_id"],  # type: ignore[arg-type]
            spec=ArtifactSpec.from_dict(_require_mapping(data["spec"], "spec")),
            device=data["device"],  # type: ignore[arg-type]
            ownership=data.get("ownership", Ownership.BORROWED),  # type: ignore[arg-type]
            generation=data.get("generation", 0),  # type: ignore[arg-type]
            lease=(
                None
                if raw_lease is None
                else LeaseRef.from_dict(_require_mapping(raw_lease, "lease"))
            ),
            ready_fence=(
                None
                if raw_fence is None
                else FenceRef.from_dict(
                    _require_mapping(raw_fence, "ready_fence")
                )
            ),
            byte_offset=data.get("byte_offset", 0),  # type: ignore[arg-type]
            nbytes=data.get("nbytes"),  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class PageRange:
    """Exclusive logical token span, physical pages, and least privilege.

    A view may contain an immutable prefix and a writable scratch suffix.  The
    access bit therefore belongs to the span, not to the whole view.
    """

    logical_start: int
    logical_stop: int
    page_ids: tuple[int, ...]
    access: PagedKVAccess

    def __post_init__(self) -> None:
        _require_non_negative_int(self.logical_start, "logical_start")
        _require_non_negative_int(self.logical_stop, "logical_stop")
        if self.logical_stop <= self.logical_start:
            raise ArtifactContractError(
                "logical_stop must be greater than logical_start"
            )
        if isinstance(self.page_ids, (str, bytes, bytearray)) or not isinstance(
            self.page_ids, Sequence
        ):
            raise ArtifactContractError("page_ids must be a sequence")
        page_ids = tuple(self.page_ids)
        if not page_ids:
            raise ArtifactContractError("page_ids must not be empty")
        for page_id in page_ids:
            _require_non_negative_int(page_id, "page_id")
        object.__setattr__(self, "page_ids", page_ids)
        object.__setattr__(
            self, "access", _enum_value(PagedKVAccess, self.access, "access")
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "logical_start": self.logical_start,
            "logical_stop": self.logical_stop,
            "page_ids": list(self.page_ids),
            "access": self.access.value,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> "PageRange":
        data = _require_mapping(value, "page range")
        _require_keys(
            data,
            required=frozenset(
                {"logical_start", "logical_stop", "page_ids", "access"}
            ),
        )
        return cls(
            logical_start=data["logical_start"],  # type: ignore[arg-type]
            logical_stop=data["logical_stop"],  # type: ignore[arg-type]
            page_ids=data["page_ids"],  # type: ignore[arg-type]
            access=data["access"],  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class PagedKVViewRef:
    """A rank-local, non-owning view of GP-managed paged KV storage.

    The API deliberately exposes no allocation, COW, publish, free, or lease
    extension operation.  ``access`` only describes writes already authorized
    by the issuing GP transaction.
    """

    view_id: str
    kv_handle: TensorHandle
    rank: int
    page_size: int
    ranges: tuple[PageRange, ...]
    layout_generation: int
    lease: LeaseRef
    ready_fence: FenceRef | None = None
    metadata: FrozenParams = field(default_factory=FrozenParams)

    def __post_init__(self) -> None:
        _require_id(self.view_id, "view_id")
        if not isinstance(self.kv_handle, TensorHandle):
            raise ArtifactContractError("kv_handle must be a TensorHandle")
        if self.kv_handle.spec.kind is not ArtifactKind.KV_CACHE:
            raise ArtifactContractError("kv_handle spec kind must be kv_cache")
        if self.kv_handle.ownership is not Ownership.BORROWED:
            raise ArtifactContractError(
                "PagedKVViewRef requires a borrowed TensorHandle"
            )
        _require_non_negative_int(self.rank, "rank")
        _require_positive_int(self.page_size, "page_size")
        pool_metadata = self.kv_handle.spec.metadata
        try:
            declared_page_size = pool_metadata["page_size"]
            page_capacity = pool_metadata["page_capacity"]
            pool_layout_digest = pool_metadata["pool_layout_digest"]
        except KeyError as exc:
            raise ArtifactContractError(
                "paged KV TensorHandle metadata must declare page_size, "
                "page_capacity, and pool_layout_digest"
            ) from exc
        if (
            isinstance(declared_page_size, bool)
            or not isinstance(declared_page_size, int)
            or declared_page_size != self.page_size
        ):
            raise ArtifactContractError(
                "view page_size must match the KV pool metadata"
            )
        page_capacity = _require_positive_int(page_capacity, "page_capacity")
        if (
            not isinstance(pool_layout_digest, str)
            or not _DIGEST_RE.fullmatch(pool_layout_digest)
        ):
            raise ArtifactContractError(
                "pool_layout_digest must be a lowercase BLAKE2b-256 hex digest"
            )
        if isinstance(self.ranges, (str, bytes, bytearray)) or not isinstance(
            self.ranges, Sequence
        ):
            raise ArtifactContractError("ranges must be a sequence")
        ranges = tuple(self.ranges)
        if not ranges or not all(isinstance(item, PageRange) for item in ranges):
            raise ArtifactContractError(
                "ranges must contain at least one PageRange"
            )
        previous_stop = -1
        logical_to_physical: dict[int, int] = {}
        physical_to_logical: dict[int, int] = {}
        for page_range in ranges:
            if page_range.logical_start < previous_stop:
                raise ArtifactContractError(
                    "logical page ranges must be sorted and non-overlapping"
                )
            required_pages = (
                (page_range.logical_stop - 1) // self.page_size
                - page_range.logical_start // self.page_size
                + 1
            )
            if len(page_range.page_ids) != required_pages:
                raise ArtifactContractError(
                    "page_ids must exactly cover the logical range"
                )
            first_logical_page = page_range.logical_start // self.page_size
            for offset, physical_page_id in enumerate(page_range.page_ids):
                if physical_page_id >= page_capacity:
                    raise ArtifactContractError(
                        "physical page_id exceeds the KV pool capacity"
                    )
                logical_page_id = first_logical_page + offset
                existing_physical = logical_to_physical.get(logical_page_id)
                if (
                    existing_physical is not None
                    and existing_physical != physical_page_id
                ):
                    raise ArtifactContractError(
                        "one logical page cannot map to multiple physical pages"
                    )
                existing_logical = physical_to_logical.get(physical_page_id)
                if existing_logical is not None and existing_logical != logical_page_id:
                    raise ArtifactContractError(
                        "one physical page cannot alias multiple logical pages"
                    )
                logical_to_physical[logical_page_id] = physical_page_id
                physical_to_logical[physical_page_id] = logical_page_id
            previous_stop = page_range.logical_stop
        object.__setattr__(self, "ranges", ranges)
        _require_non_negative_int(self.layout_generation, "layout_generation")
        if not isinstance(self.lease, LeaseRef):
            raise ArtifactContractError("lease must be a LeaseRef")
        if self.kv_handle.lease is not None and self.kv_handle.lease != self.lease:
            raise ArtifactContractError(
                "view lease must match the TensorHandle lease"
            )
        if self.ready_fence is not None and not isinstance(
            self.ready_fence, FenceRef
        ):
            raise ArtifactContractError(
                "ready_fence must be a FenceRef or None"
            )
        if self.ready_fence is None and self.kv_handle.ready_fence is not None:
            object.__setattr__(self, "ready_fence", self.kv_handle.ready_fence)
        elif (
            self.ready_fence is not None
            and self.kv_handle.ready_fence is not None
            and self.ready_fence != self.kv_handle.ready_fence
        ):
            raise ArtifactContractError(
                "view ready_fence must match the TensorHandle fence"
            )
        if self.ready_fence is None:
            raise ArtifactContractError(
                "paged KV view requires an authoritative ready_fence"
            )
        object.__setattr__(
            self, "metadata", _frozen_params(self.metadata, "metadata")
        )

    @property
    def ownership(self) -> Ownership:
        return Ownership.BORROWED

    @property
    def access(self) -> PagedKVAccess:
        """Maximum access present in the view; ranges remain authoritative."""

        if any(item.access is PagedKVAccess.READ_WRITE for item in self.ranges):
            return PagedKVAccess.READ_WRITE
        return PagedKVAccess.READ_ONLY

    @property
    def page_capacity(self) -> int:
        return self.kv_handle.spec.metadata["page_capacity"]  # type: ignore[return-value]

    @property
    def pool_layout_digest(self) -> str:
        return self.kv_handle.spec.metadata["pool_layout_digest"]  # type: ignore[return-value]

    @property
    def digest(self) -> str:
        return stable_digest("artifact/paged-kv-view", self)

    def to_dict(self) -> dict[str, object]:
        return {
            "view_id": self.view_id,
            "kv_handle": self.kv_handle.to_dict(),
            "rank": self.rank,
            "page_size": self.page_size,
            "ranges": [item.to_dict() for item in self.ranges],
            "layout_generation": self.layout_generation,
            "lease": self.lease.to_dict(),
            "ready_fence": (
                None if self.ready_fence is None else self.ready_fence.to_dict()
            ),
            "metadata": self.metadata.to_dict(),
            "ownership": self.ownership.value,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> "PagedKVViewRef":
        data = _require_mapping(value, "paged KV view")
        _require_keys(
            data,
            required=frozenset(
                {
                    "view_id",
                    "kv_handle",
                    "rank",
                    "page_size",
                    "ranges",
                    "layout_generation",
                    "lease",
                }
            ),
            optional=frozenset({"ready_fence", "metadata", "ownership"}),
        )
        raw_ownership = data.get("ownership", Ownership.BORROWED.value)
        if _enum_value(Ownership, raw_ownership, "ownership") is not Ownership.BORROWED:
            raise ArtifactContractError("PagedKVViewRef must be non-owning")
        raw_ranges = data["ranges"]
        if isinstance(raw_ranges, (str, bytes, bytearray)) or not isinstance(
            raw_ranges, Sequence
        ):
            raise ArtifactContractError("ranges must be a sequence")
        raw_fence = data.get("ready_fence")
        return cls(
            view_id=data["view_id"],  # type: ignore[arg-type]
            kv_handle=TensorHandle.from_dict(
                _require_mapping(data["kv_handle"], "kv_handle")
            ),
            rank=data["rank"],  # type: ignore[arg-type]
            page_size=data["page_size"],  # type: ignore[arg-type]
            ranges=tuple(
                PageRange.from_dict(_require_mapping(item, "page range"))
                for item in raw_ranges
            ),
            layout_generation=data["layout_generation"],  # type: ignore[arg-type]
            lease=LeaseRef.from_dict(_require_mapping(data["lease"], "lease")),
            ready_fence=(
                None
                if raw_fence is None
                else FenceRef.from_dict(
                    _require_mapping(raw_fence, "ready_fence")
                )
            ),
            metadata=_frozen_params(data.get("metadata", {}), "metadata"),
        )


__all__ = [
    "ArtifactContractError",
    "ArtifactKind",
    "Ownership",
    "PagedKVAccess",
    "ShapeDim",
    "normalize_dtype",
    "ArtifactSpec",
    "FenceRef",
    "LeaseRef",
    "TensorHandle",
    "PageRange",
    "PagedKVViewRef",
]
