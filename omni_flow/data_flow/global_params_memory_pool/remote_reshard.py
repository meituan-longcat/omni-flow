"""Logical, rank-independent planning for remote tensor resharding.

The existing remote fast path can copy byte-identical TP shards directly, but
registration order is not a tensor identity.  This module describes every
transfer unit with semantic ``sub_names_list`` and ``slice_names_list`` labels,
then plans source selection and target placement from complete atom coverage.

There are deliberately no workers, queues, slots, raw pointers, or transfer
leases here.  The resulting immutable plan is suitable for a queued logical
intent.  Physical source/destination tensors are supplied only to the CPU
executor after admission.  Its canonical buffers can later be backed by a
typed view of :class:`RemoteStagingBufferPool` storage.

Codec shapes
------------

``L1_BLOCK_V1``
    One sub-component page, ``[T, *mid, *local_slice, *post]``.  Every local
    slice coordinate is identified by its semantic label tuple, never by the
    PagedMemory registration rank.

``UNIVERSAL_V1``
    One sub-component canonical page, ``[atom, 1, no, T, hd]``, where ``atom``
    follows the descriptor's explicit semantic atom order, ``no=prod(mid)``
    and ``hd=prod(post)``.  This is the flattened form of OmniFlow/KVBM's
    ``[nh, nl, no, nt, hd]`` universal layout with ``nl=1``.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from dataclasses import dataclass
from enum import Enum
from math import prod
from typing import (
    Any,
    ClassVar,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Mapping,
    MutableMapping,
    Optional,
    Sequence,
    Set,
    Tuple,
)

import torch

from omni_flow.data_flow.global_params_memory_pool.layout_meta import LayoutMeta


WIRE_VERSION = 1


class RemoteReshardError(RuntimeError):
    """Base class for descriptor, planning, and execution failures."""


class DescriptorError(RemoteReshardError):
    """A versioned logical or physical descriptor is invalid."""


class CoverageGapError(RemoteReshardError):
    """Source and target do not cover the same logical atoms."""


class CoverageOverlapError(RemoteReshardError):
    """Two non-replica shards cover at least one identical logical atom."""


class ReplicaUnavailableError(RemoteReshardError):
    """No available physical replica can serve a logical source shard."""


class TensorExecutionError(RemoteReshardError):
    """A physical tensor does not satisfy a validated reshard plan."""


class ReshardBatchPreparationError(TensorExecutionError):
    """A batch failed validation before any gather/scatter was submitted."""


class TensorCodec(str, Enum):
    L1_BLOCK_V1 = "L1_BLOCK_V1"
    UNIVERSAL_V1 = "UNIVERSAL_V1"


class PermutationPlacement(str, Enum):
    """Physical side preferred for one codec group's semantic permutation."""

    DIRECT = "direct"
    SENDER = "sender"
    RECEIVER = "receiver"


class PermutationPlacementReason(str, Enum):
    """Stable, machine-readable reason for a placement decision."""

    EXACT_DIRECT = "exact_direct"
    SOURCE_LARGER_SINGLE_PEER = "source_larger_single_peer"
    TARGET_LARGER = "target_larger"
    EQUAL_COVERAGE_RECEIVER = "equal_coverage_receiver"
    MULTI_PEER_SOURCE = "multi_peer_source"
    UNKNOWN_SOURCE_PEER = "unknown_source_peer"


@dataclass(frozen=True)
class PermutationPlacementDecisionV1:
    """Versioned, fail-closed placement wire descriptor.

    Coverage counts semantic ``(sub_labels, slice_labels)`` atoms, rather than
    TP rank or registration order.  The descriptor is intentionally separate
    from the current receiver staging wire.  A sender-side executor must parse
    and validate this object before advertising target-native output; silently
    ignoring an unknown/missing field is not permitted.
    """

    placement: PermutationPlacement
    reason: PermutationPlacementReason
    codec_group_id: str
    total_atoms: int
    source_max_atoms: int
    target_max_atoms: int
    source_peer_count: int
    selected_source_peer: str = ""
    version: int = WIRE_VERSION
    kind: str = "tp_permutation_placement"
    wire_codec: str = "SEMANTIC_ATOM_PERMUTE_V1"

    VERSION: ClassVar[int] = WIRE_VERSION
    KIND: ClassVar[str] = "tp_permutation_placement"
    PERMUTE_CODEC: ClassVar[str] = "SEMANTIC_ATOM_PERMUTE_V1"
    DIRECT_CODEC: ClassVar[str] = "DIRECT_COPY_V1"
    _WIRE_FIELDS: ClassVar[FrozenSet[str]] = frozenset({
        "version",
        "kind",
        "placement",
        "reason",
        "codec_group_id",
        "total_atoms",
        "source_max_atoms",
        "target_max_atoms",
        "source_peer_count",
        "selected_source_peer",
        "wire_codec",
    })

    def __post_init__(self) -> None:
        if int(self.version) != self.VERSION:
            raise DescriptorError(
                "unsupported permutation placement version="
                f"{self.version}; expected {self.VERSION}"
            )
        if str(self.kind) != self.KIND:
            raise DescriptorError(
                f"unsupported permutation placement kind={self.kind!r}"
            )
        try:
            placement = (
                self.placement
                if isinstance(self.placement, PermutationPlacement)
                else PermutationPlacement(self.placement)
            )
        except (TypeError, ValueError) as exc:
            raise DescriptorError(
                f"unsupported permutation placement={self.placement!r}"
            ) from exc
        try:
            reason = (
                self.reason
                if isinstance(self.reason, PermutationPlacementReason)
                else PermutationPlacementReason(self.reason)
            )
        except (TypeError, ValueError) as exc:
            raise DescriptorError(
                f"unsupported permutation placement reason={self.reason!r}"
            ) from exc
        object.__setattr__(self, "placement", placement)
        object.__setattr__(self, "reason", reason)

        group_id = str(self.codec_group_id)
        if not group_id:
            raise DescriptorError("permutation codec_group_id must not be empty")
        object.__setattr__(self, "codec_group_id", group_id)
        total = int(self.total_atoms)
        source_max = int(self.source_max_atoms)
        target_max = int(self.target_max_atoms)
        peer_count = int(self.source_peer_count)
        if total <= 0:
            raise DescriptorError("permutation total_atoms must be positive")
        if not 0 < source_max <= total:
            raise DescriptorError(
                "permutation source_max_atoms must be in [1, total_atoms]"
            )
        if not 0 < target_max <= total:
            raise DescriptorError(
                "permutation target_max_atoms must be in [1, total_atoms]"
            )
        if peer_count < 0:
            raise DescriptorError(
                "permutation source_peer_count must be non-negative"
            )
        object.__setattr__(self, "total_atoms", total)
        object.__setattr__(self, "source_max_atoms", source_max)
        object.__setattr__(self, "target_max_atoms", target_max)
        object.__setattr__(self, "source_peer_count", peer_count)

        selected_peer = str(self.selected_source_peer or "")
        object.__setattr__(self, "selected_source_peer", selected_peer)
        expected_codec = (
            self.DIRECT_CODEC
            if placement is PermutationPlacement.DIRECT
            else self.PERMUTE_CODEC
        )
        if str(self.wire_codec) != expected_codec:
            raise DescriptorError(
                f"placement={placement.value} requires wire_codec="
                f"{expected_codec}, got {self.wire_codec!r}"
            )
        if placement is PermutationPlacement.SENDER:
            if peer_count != 1 or not selected_peer:
                raise DescriptorError(
                    "sender permutation requires one selected source peer"
                )
            if source_max <= target_max:
                raise DescriptorError(
                    "sender permutation requires source coverage larger than "
                    "target coverage"
                )
            if reason is not PermutationPlacementReason.SOURCE_LARGER_SINGLE_PEER:
                raise DescriptorError(
                    "sender permutation has an inconsistent placement reason"
                )
        elif placement is PermutationPlacement.DIRECT:
            if reason is not PermutationPlacementReason.EXACT_DIRECT:
                raise DescriptorError(
                    "direct placement has an inconsistent placement reason"
                )
        elif reason in {
            PermutationPlacementReason.EXACT_DIRECT,
            PermutationPlacementReason.SOURCE_LARGER_SINGLE_PEER,
        }:
            raise DescriptorError(
                "receiver placement has an inconsistent placement reason"
            )

    def to_wire(self) -> Dict[str, Any]:
        return {
            "version": self.VERSION,
            "kind": self.KIND,
            "placement": self.placement.value,
            "reason": self.reason.value,
            "codec_group_id": self.codec_group_id,
            "total_atoms": self.total_atoms,
            "source_max_atoms": self.source_max_atoms,
            "target_max_atoms": self.target_max_atoms,
            "source_peer_count": self.source_peer_count,
            "selected_source_peer": self.selected_source_peer,
            "wire_codec": self.wire_codec,
        }

    @classmethod
    def from_wire(
        cls, value: Mapping[str, Any],
    ) -> "PermutationPlacementDecisionV1":
        if not isinstance(value, Mapping):
            raise DescriptorError("permutation placement wire must be a mapping")
        fields = set(value)
        missing = cls._WIRE_FIELDS - fields
        unknown = fields - cls._WIRE_FIELDS
        if missing or unknown:
            raise DescriptorError(
                "permutation placement wire fields differ: "
                f"missing={sorted(missing)}, unknown={sorted(unknown)}"
            )
        try:
            return cls(
                placement=PermutationPlacement(value["placement"]),
                reason=PermutationPlacementReason(value["reason"]),
                codec_group_id=str(value["codec_group_id"]),
                total_atoms=int(value["total_atoms"]),
                source_max_atoms=int(value["source_max_atoms"]),
                target_max_atoms=int(value["target_max_atoms"]),
                source_peer_count=int(value["source_peer_count"]),
                selected_source_peer=str(value["selected_source_peer"]),
                version=int(value["version"]),
                kind=str(value["kind"]),
                wire_codec=str(value["wire_codec"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise DescriptorError(
                f"invalid permutation placement wire: {exc}"
            ) from exc


def _labels(value: Iterable[Any]) -> Tuple[str, ...]:
    return tuple(str(item) for item in value)


def _axes(value: Iterable[Iterable[Any]], *, field_name: str) -> Tuple[Tuple[str, ...], ...]:
    result = tuple(_labels(axis) for axis in value)
    for axis_index, axis in enumerate(result):
        if not axis:
            raise DescriptorError(
                f"{field_name}[{axis_index}] must contain at least one label"
            )
        if len(set(axis)) != len(axis):
            raise DescriptorError(
                f"{field_name}[{axis_index}] contains duplicate labels: {axis!r}"
            )
    return result


def _shape(value: Iterable[Any], *, field_name: str) -> Tuple[int, ...]:
    result = tuple(int(item) for item in value)
    if any(item <= 0 for item in result):
        raise DescriptorError(f"{field_name} dimensions must be positive: {result!r}")
    return result


def _cartesian(axes: Tuple[Tuple[str, ...], ...]) -> Tuple[Tuple[str, ...], ...]:
    if not axes:
        return ((),)
    return tuple(tuple(item) for item in itertools.product(*axes))


def _normalize_dtype(dtype: Any) -> str:
    value = str(dtype).replace("torch.", "")
    candidate = getattr(torch, value, None)
    if not isinstance(candidate, torch.dtype):
        raise DescriptorError(f"unsupported torch dtype: {dtype!r}")
    return value


def _torch_dtype(dtype: str) -> torch.dtype:
    candidate = getattr(torch, str(dtype).replace("torch.", ""), None)
    if not isinstance(candidate, torch.dtype):
        raise DescriptorError(f"unsupported torch dtype: {dtype!r}")
    return candidate


@dataclass(frozen=True, order=True)
class LogicalAtomV1:
    """Smallest semantically addressable transfer unit.

    A single atom is the ``[T, *mid, *post]`` view at one sub-name and one
    slice-label coordinate.  Physical endpoint, registration rank, device,
    slot, and tensor address are intentionally absent.
    """

    sub_labels: Tuple[str, ...]
    slice_labels: Tuple[str, ...]
    version: int = WIRE_VERSION

    VERSION: ClassVar[int] = WIRE_VERSION

    def __post_init__(self) -> None:
        if int(self.version) != self.VERSION:
            raise DescriptorError(
                f"unsupported logical atom version={self.version}; expected {self.VERSION}"
            )
        object.__setattr__(self, "sub_labels", _labels(self.sub_labels))
        object.__setattr__(self, "slice_labels", _labels(self.slice_labels))

    def to_wire(self) -> Dict[str, Any]:
        return {
            "version": self.VERSION,
            "sub_labels": list(self.sub_labels),
            "slice_labels": list(self.slice_labels),
        }

    @classmethod
    def from_wire(cls, value: Mapping[str, Any]) -> "LogicalAtomV1":
        return cls(
            sub_labels=_labels(value.get("sub_labels", ())),
            slice_labels=_labels(value.get("slice_labels", ())),
            version=int(value.get("version", 0)),
        )


@dataclass(frozen=True)
class CodecDescriptorV1:
    """Versioned physical codec with an explicit semantic atom order."""

    codec: TensorCodec
    page_size: int
    mid_shape: Tuple[int, ...]
    post_shape: Tuple[int, ...]
    dtype: str
    slice_axes: Tuple[Tuple[str, ...], ...] = ()
    atom_order: Tuple[LogicalAtomV1, ...] = ()
    version: int = WIRE_VERSION

    VERSION: ClassVar[int] = WIRE_VERSION

    def __post_init__(self) -> None:
        if int(self.version) != self.VERSION:
            raise DescriptorError(
                f"unsupported codec version={self.version}; expected {self.VERSION}"
            )
        codec = self.codec if isinstance(self.codec, TensorCodec) else TensorCodec(self.codec)
        object.__setattr__(self, "codec", codec)
        page_size = int(self.page_size)
        if page_size <= 0:
            raise DescriptorError(f"page_size must be positive, got {page_size}")
        object.__setattr__(self, "page_size", page_size)
        object.__setattr__(self, "mid_shape", _shape(self.mid_shape, field_name="mid_shape"))
        object.__setattr__(self, "post_shape", _shape(self.post_shape, field_name="post_shape"))
        object.__setattr__(self, "dtype", _normalize_dtype(self.dtype))
        normalized_axes = _axes(self.slice_axes, field_name="slice_axes")
        object.__setattr__(self, "slice_axes", normalized_axes)
        atoms = tuple(self.atom_order)
        if len(set(atoms)) != len(atoms):
            raise DescriptorError("UNIVERSAL_V1 atom_order contains duplicates")
        object.__setattr__(self, "atom_order", atoms)

        if codec is TensorCodec.L1_BLOCK_V1:
            if atoms:
                raise DescriptorError("L1_BLOCK_V1 must not carry atom_order")
        elif codec is TensorCodec.UNIVERSAL_V1:
            if normalized_axes:
                raise DescriptorError("UNIVERSAL_V1 uses atom_order, not slice_axes")
            if not atoms:
                raise DescriptorError("UNIVERSAL_V1 requires a non-empty atom_order")
            sub_labels = {atom.sub_labels for atom in atoms}
            if len(sub_labels) != 1:
                raise DescriptorError(
                    "one UNIVERSAL_V1 descriptor may contain only one sub component"
                )

    @property
    def torch_dtype(self) -> torch.dtype:
        return _torch_dtype(self.dtype)

    @property
    def num_outer(self) -> int:
        return int(prod(self.mid_shape)) if self.mid_shape else 1

    @property
    def head_dim(self) -> int:
        return int(prod(self.post_shape)) if self.post_shape else 1

    @property
    def physical_shape(self) -> Tuple[int, ...]:
        if self.codec is TensorCodec.L1_BLOCK_V1:
            return (
                self.page_size,
                *self.mid_shape,
                *(len(axis) for axis in self.slice_axes),
                *self.post_shape,
            )
        return (
            len(self.atom_order),
            1,
            self.num_outer,
            self.page_size,
            self.head_dim,
        )

    @property
    def numel(self) -> int:
        return int(prod(self.physical_shape))

    @property
    def nbytes(self) -> int:
        return self.numel * torch.empty((), dtype=self.torch_dtype).element_size()

    def to_wire(self) -> Dict[str, Any]:
        return {
            "version": self.VERSION,
            "codec": self.codec.value,
            "page_size": self.page_size,
            "mid_shape": list(self.mid_shape),
            "post_shape": list(self.post_shape),
            "dtype": self.dtype,
            "slice_axes": [list(axis) for axis in self.slice_axes],
            "atom_order": [atom.to_wire() for atom in self.atom_order],
        }

    @classmethod
    def from_wire(cls, value: Mapping[str, Any]) -> "CodecDescriptorV1":
        return cls(
            codec=TensorCodec(value["codec"]),
            page_size=int(value["page_size"]),
            mid_shape=tuple(value.get("mid_shape", ())),
            post_shape=tuple(value.get("post_shape", ())),
            dtype=str(value["dtype"]),
            slice_axes=tuple(
                _labels(axis) for axis in value.get("slice_axes", ())
            ),
            atom_order=tuple(
                LogicalAtomV1.from_wire(atom)
                for atom in value.get("atom_order", ())
            ),
            version=int(value.get("version", 0)),
        )

    @classmethod
    def l1_from_layout_meta(cls, layout_meta: LayoutMeta) -> "CodecDescriptorV1":
        return cls(
            codec=TensorCodec.L1_BLOCK_V1,
            page_size=int(layout_meta.page_size),
            mid_shape=tuple(layout_meta.mid_shape or ()),
            post_shape=tuple(layout_meta.post_shape or ()),
            dtype=_normalize_dtype(layout_meta.dtype),
            slice_axes=tuple(
                _labels(axis) for axis in (layout_meta.slice_names_list or ())
            ),
        )

    @classmethod
    def universal_for_atoms(
        cls,
        reference: "CodecDescriptorV1",
        atoms: Sequence[LogicalAtomV1],
    ) -> "CodecDescriptorV1":
        return cls(
            codec=TensorCodec.UNIVERSAL_V1,
            page_size=reference.page_size,
            mid_shape=reference.mid_shape,
            post_shape=reference.post_shape,
            dtype=reference.dtype,
            atom_order=tuple(atoms),
        )


@dataclass(frozen=True)
class ShardDescriptorV1:
    """One physical endpoint's semantic L1 coverage.

    ``endpoint_id`` is a caller-owned stable handle used to resolve a tensor
    after dispatch.  It is not part of logical atom identity.  Two endpoints
    with exactly equal coverage are replicas even when devices or registration
    positions differ.
    """

    endpoint_id: str
    sub_axes: Tuple[Tuple[str, ...], ...]
    codec: CodecDescriptorV1
    layout_id: str = ""
    device: str = ""
    version: int = WIRE_VERSION

    VERSION: ClassVar[int] = WIRE_VERSION

    def __post_init__(self) -> None:
        if int(self.version) != self.VERSION:
            raise DescriptorError(
                f"unsupported shard version={self.version}; expected {self.VERSION}"
            )
        endpoint_id = str(self.endpoint_id)
        if not endpoint_id:
            raise DescriptorError("endpoint_id must not be empty")
        object.__setattr__(self, "endpoint_id", endpoint_id)
        object.__setattr__(self, "sub_axes", _axes(self.sub_axes, field_name="sub_axes"))
        if self.codec.codec is not TensorCodec.L1_BLOCK_V1:
            raise DescriptorError("shard endpoints must use L1_BLOCK_V1")
        object.__setattr__(self, "layout_id", str(self.layout_id or ""))
        object.__setattr__(self, "device", str(self.device or ""))

    @classmethod
    def from_layout_meta(
        cls, endpoint_id: str, layout_meta: LayoutMeta,
    ) -> "ShardDescriptorV1":
        return cls(
            endpoint_id=str(endpoint_id),
            sub_axes=tuple(
                _labels(axis) for axis in (layout_meta.sub_names_list or ())
            ),
            codec=CodecDescriptorV1.l1_from_layout_meta(layout_meta),
            layout_id=str(
                layout_meta.layout_id or layout_meta.compute_layout_id()
            ),
            device=str(layout_meta.device or ""),
        )

    @property
    def sub_components(self) -> Tuple[Tuple[str, ...], ...]:
        return _cartesian(self.sub_axes)

    @property
    def slice_components(self) -> Tuple[Tuple[str, ...], ...]:
        return _cartesian(self.codec.slice_axes)

    @property
    def coverage(self) -> FrozenSet[LogicalAtomV1]:
        return frozenset(
            LogicalAtomV1(sub_labels=sub_labels, slice_labels=slice_labels)
            for sub_labels in self.sub_components
            for slice_labels in self.slice_components
        )

    def to_wire(self) -> Dict[str, Any]:
        return {
            "version": self.VERSION,
            "endpoint_id": self.endpoint_id,
            "sub_axes": [list(axis) for axis in self.sub_axes],
            "codec": self.codec.to_wire(),
            "layout_id": self.layout_id,
            "device": self.device,
        }

    @classmethod
    def from_wire(cls, value: Mapping[str, Any]) -> "ShardDescriptorV1":
        return cls(
            endpoint_id=str(value["endpoint_id"]),
            sub_axes=tuple(_labels(axis) for axis in value.get("sub_axes", ())),
            codec=CodecDescriptorV1.from_wire(value["codec"]),
            layout_id=str(value.get("layout_id", "")),
            device=str(value.get("device", "")),
            version=int(value.get("version", 0)),
        )


@dataclass(frozen=True, order=True)
class ShardTensorKeyV1:
    endpoint_id: str
    sub_labels: Tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "endpoint_id", str(self.endpoint_id))
        object.__setattr__(self, "sub_labels", _labels(self.sub_labels))


@dataclass(frozen=True)
class AtomLocationV1:
    endpoint_id: str
    atom: LogicalAtomV1
    sub_index: Tuple[int, ...]
    slice_index: Tuple[int, ...]


@dataclass(frozen=True)
class CanonicalGatherV1:
    atom: LogicalAtomV1
    source: AtomLocationV1
    canonical_index: int


@dataclass(frozen=True)
class CanonicalScatterV1:
    atom: LogicalAtomV1
    target: AtomLocationV1
    canonical_index: int


@dataclass(frozen=True)
class ReplicaChoiceV1:
    coverage: Tuple[LogicalAtomV1, ...]
    candidates: Tuple[str, ...]
    selected: str


@dataclass(frozen=True)
class CanonicalComponentV1:
    sub_labels: Tuple[str, ...]
    codec: CodecDescriptorV1
    element_offset: int

    @property
    def numel(self) -> int:
        return self.codec.numel


@dataclass(frozen=True)
class RemoteReshardPlanV1:
    """Immutable plan containing no tensor, slot, pointer, or lease."""

    source_shards: Tuple[ShardDescriptorV1, ...]
    target_shards: Tuple[ShardDescriptorV1, ...]
    replica_choices: Tuple[ReplicaChoiceV1, ...]
    gathers: Tuple[CanonicalGatherV1, ...]
    scatters: Tuple[CanonicalScatterV1, ...]
    canonical_components: Tuple[CanonicalComponentV1, ...]
    source_tp_degree: int
    target_tp_degree: int
    requires_reshard: bool
    version: int = WIRE_VERSION

    VERSION: ClassVar[int] = WIRE_VERSION

    @property
    def canonical_numel(self) -> int:
        return sum(component.numel for component in self.canonical_components)

    @property
    def canonical_nbytes(self) -> int:
        if not self.canonical_components:
            return 0
        dtype = self.canonical_components[0].codec.torch_dtype
        return self.canonical_numel * torch.empty((), dtype=dtype).element_size()


def _descriptor_signature(shard: ShardDescriptorV1) -> Tuple[Any, ...]:
    codec = shard.codec
    return (
        codec.page_size,
        codec.mid_shape,
        codec.post_shape,
        codec.dtype,
        len(shard.sub_axes),
        len(codec.slice_axes),
    )


def _validate_shards(
    shards: Sequence[ShardDescriptorV1], role: str,
) -> Tuple[ShardDescriptorV1, ...]:
    result = tuple(shards)
    if not result:
        raise DescriptorError(f"{role} shards must not be empty")
    endpoint_ids = [shard.endpoint_id for shard in result]
    if len(set(endpoint_ids)) != len(endpoint_ids):
        raise DescriptorError(f"duplicate {role} endpoint_id: {endpoint_ids!r}")
    reference = _descriptor_signature(result[0])
    for shard in result[1:]:
        signature = _descriptor_signature(shard)
        if signature != reference:
            raise DescriptorError(
                f"incompatible {role} shard codec endpoint={shard.endpoint_id}: "
                f"{signature!r} != {reference!r}"
            )
    return result


def _coverage_groups(
    shards: Sequence[ShardDescriptorV1], role: str,
) -> Dict[FrozenSet[LogicalAtomV1], List[ShardDescriptorV1]]:
    groups: Dict[FrozenSet[LogicalAtomV1], List[ShardDescriptorV1]] = {}
    for shard in shards:
        coverage = shard.coverage
        if not coverage:
            raise DescriptorError(
                f"{role} endpoint={shard.endpoint_id} has empty coverage"
            )
        groups.setdefault(coverage, []).append(shard)

    unique_coverages = list(groups)
    for left_index, left in enumerate(unique_coverages):
        for right in unique_coverages[left_index + 1:]:
            overlap = left.intersection(right)
            if overlap:
                sample = tuple(sorted(overlap))[:4]
                raise CoverageOverlapError(
                    f"{role} non-replica shards overlap on atoms={sample!r}; "
                    "only endpoints with exactly identical complete coverage "
                    "may be treated as replicas"
                )
    return groups


def _atom_locations(shard: ShardDescriptorV1) -> Dict[LogicalAtomV1, AtomLocationV1]:
    result: Dict[LogicalAtomV1, AtomLocationV1] = {}
    sub_indices = itertools.product(
        *(range(len(axis)) for axis in shard.sub_axes)
    ) if shard.sub_axes else ((),)
    for sub_index in sub_indices:
        sub_labels = tuple(
            shard.sub_axes[axis][position]
            for axis, position in enumerate(sub_index)
        )
        for slice_index in itertools.product(
            *(range(len(axis)) for axis in shard.codec.slice_axes)
        ) if shard.codec.slice_axes else ((),):
            slice_labels = tuple(
                shard.codec.slice_axes[axis][position]
                for axis, position in enumerate(slice_index)
            )
            atom = LogicalAtomV1(sub_labels, slice_labels)
            result[atom] = AtomLocationV1(
                endpoint_id=shard.endpoint_id,
                atom=atom,
                sub_index=tuple(int(value) for value in sub_index),
                slice_index=tuple(int(value) for value in slice_index),
            )
    return result


def _format_atoms(atoms: Iterable[LogicalAtomV1]) -> Tuple[str, ...]:
    return tuple(repr(atom) for atom in sorted(atoms)[:6])


def build_remote_reshard_plan(
    *,
    source_shards: Sequence[ShardDescriptorV1],
    target_shards: Sequence[ShardDescriptorV1],
    available_source_endpoint_ids: Optional[Set[str]] = None,
    preferred_source_endpoint_ids: Sequence[str] = (),
) -> RemoteReshardPlanV1:
    """Build a complete TP/replica plan from semantic LayoutMeta descriptors.

    Exact-equal coverage endpoints are replicas.  Any partial overlap is an
    error, so an ambiguous TP topology can never silently become a replica
    selection.  Source and target unions must match exactly.
    """

    sources = _validate_shards(source_shards, "source")
    targets = _validate_shards(target_shards, "target")
    if _descriptor_signature(sources[0]) != _descriptor_signature(targets[0]):
        raise DescriptorError(
            "source and target page/mid/post/dtype/axis-rank codecs differ"
        )

    source_groups = _coverage_groups(sources, "source")
    target_groups = _coverage_groups(targets, "target")
    source_atoms = frozenset().union(*source_groups)
    target_atoms = frozenset().union(*target_groups)
    if source_atoms != target_atoms:
        raise CoverageGapError(
            "source/target logical coverage differs: "
            f"missing_source={_format_atoms(target_atoms - source_atoms)}, "
            f"missing_target={_format_atoms(source_atoms - target_atoms)}"
        )

    known_source_ids = {shard.endpoint_id for shard in sources}
    available = (
        known_source_ids
        if available_source_endpoint_ids is None
        else {str(value) for value in available_source_endpoint_ids}
    )
    unknown_available = available - known_source_ids
    if unknown_available:
        raise DescriptorError(
            f"unknown available source endpoints: {sorted(unknown_available)!r}"
        )
    preferred = tuple(str(value) for value in preferred_source_endpoint_ids)
    unknown_preferred = set(preferred) - known_source_ids
    if unknown_preferred:
        raise DescriptorError(
            f"unknown preferred source endpoints: {sorted(unknown_preferred)!r}"
        )
    preference_rank = {endpoint_id: rank for rank, endpoint_id in enumerate(preferred)}

    choices: List[ReplicaChoiceV1] = []
    selected_by_atom: Dict[LogicalAtomV1, ShardDescriptorV1] = {}
    for coverage, replicas in sorted(
        source_groups.items(), key=lambda item: repr(sorted(item[0]))
    ):
        candidates = [
            shard for shard in replicas if shard.endpoint_id in available
        ]
        if not candidates:
            raise ReplicaUnavailableError(
                "no available source replica for coverage="
                f"{_format_atoms(coverage)!r}; candidates="
                f"{sorted(shard.endpoint_id for shard in replicas)!r}"
            )
        selected = min(
            candidates,
            key=lambda shard: (
                preference_rank.get(shard.endpoint_id, len(preference_rank)),
                shard.endpoint_id,
            ),
        )
        choices.append(ReplicaChoiceV1(
            coverage=tuple(sorted(coverage)),
            candidates=tuple(sorted(shard.endpoint_id for shard in replicas)),
            selected=selected.endpoint_id,
        ))
        for atom in coverage:
            selected_by_atom[atom] = selected

    source_locations = {
        shard.endpoint_id: _atom_locations(shard) for shard in sources
    }
    target_locations = {
        shard.endpoint_id: _atom_locations(shard) for shard in targets
    }
    target_shards_by_atom: Dict[LogicalAtomV1, List[ShardDescriptorV1]] = {}
    for coverage, replicas in target_groups.items():
        for atom in coverage:
            target_shards_by_atom[atom] = list(replicas)

    reference_codec = sources[0].codec
    canonical_components: List[CanonicalComponentV1] = []
    canonical_index: Dict[LogicalAtomV1, int] = {}
    element_offset = 0
    sub_components = sorted({atom.sub_labels for atom in source_atoms})
    for sub_labels in sub_components:
        atoms = tuple(sorted(
            atom for atom in source_atoms if atom.sub_labels == sub_labels
        ))
        codec = CodecDescriptorV1.universal_for_atoms(reference_codec, atoms)
        canonical_components.append(CanonicalComponentV1(
            sub_labels=sub_labels,
            codec=codec,
            element_offset=element_offset,
        ))
        element_offset += codec.numel
        for index, atom in enumerate(atoms):
            canonical_index[atom] = index

    gathers: List[CanonicalGatherV1] = []
    scatters: List[CanonicalScatterV1] = []
    for atom in sorted(source_atoms):
        selected = selected_by_atom[atom]
        gathers.append(CanonicalGatherV1(
            atom=atom,
            source=source_locations[selected.endpoint_id][atom],
            canonical_index=canonical_index[atom],
        ))
        for target in sorted(
            target_shards_by_atom[atom], key=lambda shard: shard.endpoint_id
        ):
            scatters.append(CanonicalScatterV1(
                atom=atom,
                target=target_locations[target.endpoint_id][atom],
                canonical_index=canonical_index[atom],
            ))

    source_partitions = {frozenset(coverage) for coverage in source_groups}
    target_partitions = {frozenset(coverage) for coverage in target_groups}
    requires_reshard = source_partitions != target_partitions
    if not requires_reshard:
        # Equal partitions can still reorder labels within a physical shard.
        for scatter in scatters:
            gather = next(item for item in gathers if item.atom == scatter.atom)
            if (
                gather.source.sub_index != scatter.target.sub_index
                or gather.source.slice_index != scatter.target.slice_index
            ):
                requires_reshard = True
                break

    return RemoteReshardPlanV1(
        source_shards=sources,
        target_shards=targets,
        replica_choices=tuple(choices),
        gathers=tuple(gathers),
        scatters=tuple(scatters),
        canonical_components=tuple(canonical_components),
        source_tp_degree=len(source_groups),
        target_tp_degree=len(target_groups),
        requires_reshard=requires_reshard,
    )


def plan_from_layout_metas(
    *,
    source_layouts: Mapping[str, LayoutMeta],
    target_layouts: Mapping[str, LayoutMeta],
    available_source_endpoint_ids: Optional[Set[str]] = None,
    preferred_source_endpoint_ids: Sequence[str] = (),
) -> RemoteReshardPlanV1:
    """Convenience wrapper; mapping iteration order has no semantic meaning."""

    return build_remote_reshard_plan(
        source_shards=tuple(
            ShardDescriptorV1.from_layout_meta(endpoint_id, layout)
            for endpoint_id, layout in source_layouts.items()
        ),
        target_shards=tuple(
            ShardDescriptorV1.from_layout_meta(endpoint_id, layout)
            for endpoint_id, layout in target_layouts.items()
        ),
        available_source_endpoint_ids=available_source_endpoint_ids,
        preferred_source_endpoint_ids=preferred_source_endpoint_ids,
    )


def _permutation_codec_group_id(plan: RemoteReshardPlanV1) -> str:
    """Return a stable id for one homogeneous physical/semantic codec group."""

    atoms = sorted({gather.atom for gather in plan.gathers})
    payload = {
        "codec": list(_descriptor_signature(plan.source_shards[0])),
        "atoms": [atom.to_wire() for atom in atoms],
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _placement_peer_id(value: Any) -> str:
    if isinstance(value, (tuple, list)):
        if len(value) != 2:
            raise DescriptorError(
                f"source endpoint peer must be (host, port), got {value!r}"
            )
        host = str(value[0]).strip()
        try:
            port = int(value[1])
        except (TypeError, ValueError) as exc:
            raise DescriptorError(
                f"source endpoint peer port is invalid: {value!r}"
            ) from exc
        if not host or not 0 < port <= 65535:
            raise DescriptorError(
                f"source endpoint peer is invalid: {value!r}"
            )
        return f"{host}:{port}"
    peer = str(value).strip()
    if not peer:
        raise DescriptorError("source endpoint peer must not be empty")
    return peer


def choose_permutation_placement(
    plan: RemoteReshardPlanV1,
    *,
    source_endpoint_peers: Mapping[str, Any],
) -> PermutationPlacementDecisionV1:
    """Choose the side with the largest semantic sub+slice atom coverage.

    Sender placement is safe only when every selected source endpoint for this
    codec group belongs to one known provider peer.  A missing peer mapping or
    a multi-peer gather always falls back to receiver placement.  Equal
    coverage also stays on the receiver so an unimplemented/ambiguous sender
    transform cannot be selected accidentally.

    This function is a pure planner: it owns no tensor, slot, pointer, stream or
    staging lease.  Executing a ``SENDER`` result additionally requires the
    provider protocol to parse :class:`PermutationPlacementDecisionV1`, reserve
    provider transform staging and return target-native descriptors.
    """

    if not isinstance(plan, RemoteReshardPlanV1):
        raise TypeError("plan must be RemoteReshardPlanV1")
    gather_atoms = {gather.atom for gather in plan.gathers}
    scatter_atoms = {scatter.atom for scatter in plan.scatters}
    if not gather_atoms or gather_atoms != scatter_atoms:
        raise DescriptorError(
            "permutation placement requires complete gather/scatter coverage"
        )
    total_atoms = len(gather_atoms)
    source_atoms_by_endpoint: Dict[str, Set[LogicalAtomV1]] = {}
    for gather in plan.gathers:
        source_atoms_by_endpoint.setdefault(
            gather.source.endpoint_id, set()
        ).add(gather.atom)
    target_atoms_by_endpoint: Dict[str, Set[LogicalAtomV1]] = {}
    for scatter in plan.scatters:
        target_atoms_by_endpoint.setdefault(
            scatter.target.endpoint_id, set()
        ).add(scatter.atom)
    source_max = max(map(len, source_atoms_by_endpoint.values()))
    target_max = max(map(len, target_atoms_by_endpoint.values()))
    group_id = _permutation_codec_group_id(plan)

    if not plan.requires_reshard:
        return PermutationPlacementDecisionV1(
            placement=PermutationPlacement.DIRECT,
            reason=PermutationPlacementReason.EXACT_DIRECT,
            codec_group_id=group_id,
            total_atoms=total_atoms,
            source_max_atoms=source_max,
            target_max_atoms=target_max,
            source_peer_count=0,
            wire_codec=PermutationPlacementDecisionV1.DIRECT_CODEC,
        )

    source_endpoint_ids = set(source_atoms_by_endpoint)
    normalized_peers: Dict[str, str] = {}
    for endpoint_id in sorted(source_endpoint_ids):
        if endpoint_id in source_endpoint_peers:
            normalized_peers[endpoint_id] = _placement_peer_id(
                source_endpoint_peers[endpoint_id]
            )
    peer_ids = set(normalized_peers.values())
    selected_peer = next(iter(peer_ids)) if len(peer_ids) == 1 else ""

    if set(normalized_peers) != source_endpoint_ids:
        placement = PermutationPlacement.RECEIVER
        reason = PermutationPlacementReason.UNKNOWN_SOURCE_PEER
    elif len(peer_ids) != 1:
        placement = PermutationPlacement.RECEIVER
        reason = PermutationPlacementReason.MULTI_PEER_SOURCE
    elif source_max > target_max:
        placement = PermutationPlacement.SENDER
        reason = PermutationPlacementReason.SOURCE_LARGER_SINGLE_PEER
    elif source_max < target_max:
        placement = PermutationPlacement.RECEIVER
        reason = PermutationPlacementReason.TARGET_LARGER
    else:
        placement = PermutationPlacement.RECEIVER
        reason = PermutationPlacementReason.EQUAL_COVERAGE_RECEIVER

    return PermutationPlacementDecisionV1(
        placement=placement,
        reason=reason,
        codec_group_id=group_id,
        total_atoms=total_atoms,
        source_max_atoms=source_max,
        target_max_atoms=target_max,
        source_peer_count=len(peer_ids),
        selected_source_peer=(
            selected_peer
            if len(peer_ids) == 1 and not (
                reason is PermutationPlacementReason.UNKNOWN_SOURCE_PEER
            )
            else ""
        ),
        wire_codec=PermutationPlacementDecisionV1.PERMUTE_CODEC,
    )


def bind_canonical_buffer(
    plan: RemoteReshardPlanV1,
    buffer: torch.Tensor,
) -> Dict[Tuple[str, ...], torch.Tensor]:
    """Bind plan components to one preallocated typed contiguous buffer.

    A future staging integration can call ``lease.buffer[:nbytes].view(dtype)``
    and pass that typed one-dimensional view here.  Reservation and lifetime
    remain the caller's responsibility.
    """

    if not isinstance(buffer, torch.Tensor):
        raise TensorExecutionError("canonical buffer must be a torch.Tensor")
    if not buffer.is_contiguous():
        raise TensorExecutionError("canonical buffer must be contiguous")
    if not plan.canonical_components:
        return {}
    dtype = plan.canonical_components[0].codec.torch_dtype
    if buffer.dtype != dtype:
        raise TensorExecutionError(
            f"canonical buffer dtype={buffer.dtype} != plan dtype={dtype}"
        )
    if buffer.numel() < plan.canonical_numel:
        raise TensorExecutionError(
            f"canonical buffer numel={buffer.numel()} < required={plan.canonical_numel}"
        )
    flat = buffer.reshape(-1)
    return {
        component.sub_labels: flat.narrow(
            0, component.element_offset, component.numel
        ).reshape(component.codec.physical_shape)
        for component in plan.canonical_components
    }


@dataclass
class CpuReshardResult:
    destinations: Dict[ShardTensorKeyV1, torch.Tensor]
    canonical: Dict[Tuple[str, ...], torch.Tensor]


def _validate_l1_tensor(
    tensor: torch.Tensor,
    shard: ShardDescriptorV1,
    key: ShardTensorKeyV1,
    role: str,
) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TensorExecutionError(
            f"{role} {key!r} is {type(tensor).__name__}, expected torch.Tensor"
        )
    if tuple(tensor.shape) != shard.codec.physical_shape:
        raise TensorExecutionError(
            f"{role} {key!r} shape={tuple(tensor.shape)} != "
            f"{shard.codec.physical_shape}"
        )
    if tensor.dtype != shard.codec.torch_dtype:
        raise TensorExecutionError(
            f"{role} {key!r} dtype={tensor.dtype} != {shard.codec.torch_dtype}"
        )


def _atom_view(
    tensor: torch.Tensor,
    codec: CodecDescriptorV1,
    slice_index: Tuple[int, ...],
) -> torch.Tensor:
    if len(slice_index) != len(codec.slice_axes):
        raise TensorExecutionError(
            f"slice index rank={len(slice_index)} != codec rank={len(codec.slice_axes)}"
        )
    index = (
        (slice(None),)
        + (slice(None),) * len(codec.mid_shape)
        + tuple(int(value) for value in slice_index)
        + (slice(None),) * len(codec.post_shape)
    )
    return tensor[index]


def execute_reshard(
    plan: RemoteReshardPlanV1,
    source_tensors: Mapping[ShardTensorKeyV1, torch.Tensor],
    destination_tensors: Optional[MutableMapping[ShardTensorKeyV1, torch.Tensor]] = None,
    *,
    canonical_buffer: Optional[torch.Tensor] = None,
    synchronize: bool = True,
) -> CpuReshardResult:
    """Gather semantic atoms into UNIVERSAL_V1 and scatter to target shards.

    All shapes, dtypes, devices, and required keys are validated before the
    first write.  Gathering finishes before scattering, so source/destination
    aliasing and in-place label permutations cannot overwrite unread atoms.
    CUDA execution uses only caller-provided source, destination and canonical
    buffers; the gather/scatter views below do not allocate a permutation
    workspace.  ``synchronize=True`` is the publication fence.
    """

    return execute_reshard_batch(
        plans=(plan,),
        source_tensor_maps=(source_tensors,),
        destination_tensor_maps=(destination_tensors,),
        canonical_buffers=(canonical_buffer,),
        synchronize=synchronize,
    )[0]


@dataclass
class _PreparedReshardExecution:
    destinations: MutableMapping[ShardTensorKeyV1, torch.Tensor]
    canonical: Dict[Tuple[str, ...], torch.Tensor]
    canonical_buffer: Optional[torch.Tensor]
    gather_pairs: List[Tuple[torch.Tensor, torch.Tensor]]
    scatter_pairs: List[Tuple[torch.Tensor, torch.Tensor]]
    tensors: List[torch.Tensor]


def _prepare_reshard_execution(
    plan: RemoteReshardPlanV1,
    source_tensors: Mapping[ShardTensorKeyV1, torch.Tensor],
    destination_tensors: Optional[
        MutableMapping[ShardTensorKeyV1, torch.Tensor]
    ],
    canonical_buffer: Optional[torch.Tensor],
) -> _PreparedReshardExecution:
    """Validate and bind one page without enqueueing any copy."""

    source_by_id = {shard.endpoint_id: shard for shard in plan.source_shards}
    target_by_id = {shard.endpoint_id: shard for shard in plan.target_shards}
    required_source_keys = {
        ShardTensorKeyV1(gather.source.endpoint_id, gather.atom.sub_labels)
        for gather in plan.gathers
    }
    for key in sorted(required_source_keys):
        if key not in source_tensors:
            raise TensorExecutionError(f"missing source tensor {key!r}")
        _validate_l1_tensor(
            source_tensors[key], source_by_id[key.endpoint_id], key, "source"
        )

    destinations: MutableMapping[ShardTensorKeyV1, torch.Tensor]
    destinations = destination_tensors if destination_tensors is not None else {}
    default_device = next(iter(source_tensors.values())).device
    required_destination_keys = {
        ShardTensorKeyV1(scatter.target.endpoint_id, scatter.atom.sub_labels)
        for scatter in plan.scatters
    }
    for key in sorted(required_destination_keys):
        shard = target_by_id[key.endpoint_id]
        if key not in destinations:
            destinations[key] = torch.empty(
                shard.codec.physical_shape,
                dtype=shard.codec.torch_dtype,
                device=default_device,
            )
        _validate_l1_tensor(destinations[key], shard, key, "destination")

    if canonical_buffer is None:
        if not plan.canonical_components:
            canonical = {}
        else:
            dtype = plan.canonical_components[0].codec.torch_dtype
            canonical_buffer = torch.empty(
                plan.canonical_numel, dtype=dtype, device=default_device
            )
            canonical = bind_canonical_buffer(plan, canonical_buffer)
    else:
        canonical = bind_canonical_buffer(plan, canonical_buffer)

    component_by_sub = {
        component.sub_labels: component for component in plan.canonical_components
    }
    for sub_labels, tensor in canonical.items():
        component = component_by_sub[sub_labels]
        if tuple(tensor.shape) != component.codec.physical_shape:
            raise TensorExecutionError(
                f"canonical {sub_labels!r} shape mismatch: {tuple(tensor.shape)}"
            )

    gather_pairs: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for gather in plan.gathers:
        key = ShardTensorKeyV1(
            gather.source.endpoint_id, gather.atom.sub_labels
        )
        shard = source_by_id[key.endpoint_id]
        source_atom = _atom_view(
            source_tensors[key], shard.codec, gather.source.slice_index
        )
        mid_rank = len(shard.codec.mid_shape)
        post_rank = len(shard.codec.post_shape)
        source_order = (
            tuple(range(1, 1 + mid_rank))
            + (0,)
            + tuple(range(1 + mid_rank, 1 + mid_rank + post_rank))
        )
        source_universal = source_atom.permute(source_order)
        canonical_atom = canonical[gather.atom.sub_labels][
            gather.canonical_index, 0
        ].reshape(
            *shard.codec.mid_shape,
            shard.codec.page_size,
            *shard.codec.post_shape,
        )
        gather_pairs.append((canonical_atom, source_universal))

    scatter_pairs: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for scatter in plan.scatters:
        key = ShardTensorKeyV1(
            scatter.target.endpoint_id, scatter.atom.sub_labels
        )
        shard = target_by_id[key.endpoint_id]
        canonical_atom = canonical[scatter.atom.sub_labels][
            scatter.canonical_index, 0
        ].reshape(
            *shard.codec.mid_shape,
            shard.codec.page_size,
            *shard.codec.post_shape,
        )
        mid_rank = len(shard.codec.mid_shape)
        post_rank = len(shard.codec.post_shape)
        l1_order = (
            (mid_rank,)
            + tuple(range(mid_rank))
            + tuple(range(mid_rank + 1, mid_rank + 1 + post_rank))
        )
        destination_atom = _atom_view(
            destinations[key], shard.codec, scatter.target.slice_index
        )
        scatter_pairs.append((
            destination_atom, canonical_atom.permute(l1_order)
        ))

    tensors = list(source_tensors.values()) + list(destinations.values())
    if canonical_buffer is not None:
        tensors.append(canonical_buffer)
    return _PreparedReshardExecution(
        destinations=destinations,
        canonical=canonical,
        canonical_buffer=canonical_buffer,
        gather_pairs=gather_pairs,
        scatter_pairs=scatter_pairs,
        tensors=tensors,
    )


def _copy_tensor_pairs_batched(
    pairs: Sequence[Tuple[torch.Tensor, torch.Tensor]],
) -> None:
    """Submit compatible CUDA views through one foreach dispatch per group.

    PyTorch may internally fall back to one copy kernel per strided view. The
    benefit guaranteed here is bounded Python/operator dispatch, not a bounded
    CUDA kernel count.
    """

    groups: Dict[Tuple[Any, ...], List[Tuple[torch.Tensor, torch.Tensor]]] = {}
    for destination, source in pairs:
        key = (
            source.device.type,
            source.device.index,
            destination.device.type,
            destination.device.index,
            source.dtype,
            destination.dtype,
        )
        groups.setdefault(key, []).append((destination, source))

    foreach_copy = getattr(torch, "_foreach_copy_", None)
    for group in groups.values():
        if (
            len(group) > 1
            and foreach_copy is not None
            and all(
                destination.device.type == "cuda"
                and source.device.type == "cuda"
                for destination, source in group
            )
        ):
            foreach_copy(
                [destination for destination, _source in group],
                [source for _destination, source in group],
            )
        else:
            for destination, source in group:
                destination.copy_(source)


def execute_reshard_batch(
    *,
    plans: Sequence[RemoteReshardPlanV1],
    source_tensor_maps: Sequence[
        Mapping[ShardTensorKeyV1, torch.Tensor]
    ],
    destination_tensor_maps: Optional[Sequence[
        Optional[MutableMapping[ShardTensorKeyV1, torch.Tensor]]
    ]] = None,
    canonical_buffers: Optional[Sequence[Optional[torch.Tensor]]] = None,
    synchronize: bool = True,
) -> Tuple[CpuReshardResult, ...]:
    """Execute several pages as two grouped gather/scatter submission waves.

    Every page is fully validated before the first destination is mutated.
    CUDA views are grouped by source/destination device and dtype, then copied
    with ``torch._foreach_copy_``. This preserves arbitrary strided semantic
    atom views and bounds Python/operator dispatches; PyTorch may still launch
    one copy kernel per strided view. CPU/NPU and singleton groups retain the
    exact ``Tensor.copy_`` path.
    """

    try:
        count = len(plans)
        if len(source_tensor_maps) != count:
            raise ValueError(
                "plans and source_tensor_maps must have equal length")
        if destination_tensor_maps is None:
            destination_tensor_maps = (None,) * count
        if canonical_buffers is None:
            canonical_buffers = (None,) * count
        if (len(destination_tensor_maps) != count
                or len(canonical_buffers) != count):
            raise ValueError("reshard batch argument lengths must match plans")

        prepared = tuple(
            _prepare_reshard_execution(plan, sources, destinations, canonical)
            for plan, sources, destinations, canonical in zip(
                plans,
                source_tensor_maps,
                destination_tensor_maps,
                canonical_buffers,
            )
        )
    except ReshardBatchPreparationError:
        raise
    except BaseException as exc:
        raise ReshardBatchPreparationError(str(exc)) from exc
    # All gathers across every page finish on their ordered CUDA streams before
    # any scatter wave is enqueued.  This retains the alias-safety boundary of
    # the scalar executor while grouping submission across pages.
    _copy_tensor_pairs_batched([
        pair for execution in prepared for pair in execution.gather_pairs
    ])
    _copy_tensor_pairs_batched([
        pair for execution in prepared for pair in execution.scatter_pairs
    ])

    if synchronize:
        cuda_devices = {
            tensor.device
            for execution in prepared
            for tensor in execution.tensors
            if isinstance(tensor, torch.Tensor) and tensor.device.type == "cuda"
        }
        for device in sorted(cuda_devices, key=str):
            torch.cuda.synchronize(device)

    return tuple(
        CpuReshardResult(
            destinations=dict(execution.destinations),
            canonical=execution.canonical,
        )
        for execution in prepared
    )


def execute_cpu_reshard(
    plan: RemoteReshardPlanV1,
    source_tensors: Mapping[ShardTensorKeyV1, torch.Tensor],
    destination_tensors: Optional[
        MutableMapping[ShardTensorKeyV1, torch.Tensor]
    ] = None,
    *,
    canonical_buffer: Optional[torch.Tensor] = None,
) -> CpuReshardResult:
    """CPU-only compatibility wrapper used by deterministic unit tests."""

    tensors = list(source_tensors.values())
    if destination_tensors is not None:
        tensors.extend(destination_tensors.values())
    if canonical_buffer is not None:
        tensors.append(canonical_buffer)
    if any(tensor.device.type != "cpu" for tensor in tensors):
        raise TensorExecutionError("CPU executor received a non-CPU tensor")
    return execute_reshard(
        plan,
        source_tensors,
        destination_tensors,
        canonical_buffer=canonical_buffer,
        synchronize=False,
    )


__all__ = [
    "WIRE_VERSION",
    "TensorCodec",
    "PermutationPlacement",
    "PermutationPlacementReason",
    "PermutationPlacementDecisionV1",
    "LogicalAtomV1",
    "CodecDescriptorV1",
    "ShardDescriptorV1",
    "ShardTensorKeyV1",
    "RemoteReshardPlanV1",
    "CpuReshardResult",
    "RemoteReshardError",
    "DescriptorError",
    "CoverageGapError",
    "CoverageOverlapError",
    "ReplicaUnavailableError",
    "TensorExecutionError",
    "ReshardBatchPreparationError",
    "build_remote_reshard_plan",
    "plan_from_layout_metas",
    "choose_permutation_placement",
    "bind_canonical_buffer",
    "execute_reshard",
    "execute_reshard_batch",
    "execute_cpu_reshard",
]
