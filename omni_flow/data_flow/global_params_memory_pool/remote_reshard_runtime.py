"""Admission-time binding for remote TP reshard plans.

The logical planner in :mod:`remote_reshard` is safe to queue because it owns
no slot, tensor or pointer.  This module is called only after the receiver's
UPLOAD task is admitted.  It reserves a fixed staging lease, maps selected
provider shards into the first half, uses the second half as UNIVERSAL_V1
workspace, and exposes versioned semantic wire descriptors.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import (
    Callable,
    Dict,
    Generic,
    Hashable,
    Iterable,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
    TypeVar,
)

import torch

from omni_flow.data_flow.global_params_memory_pool.layout_meta import LayoutMeta
from omni_flow.data_flow.global_params_memory_pool.paged_memory import (
    PAGE_MEMORY_DEFAULT_KEY,
    get_cartesian_product,
)
from omni_flow.data_flow.global_params_memory_pool.remote_reshard import (
    CodecDescriptorV1,
    DescriptorError,
    PermutationPlacement,
    PermutationPlacementDecisionV1,
    RemoteReshardPlanV1,
    ReshardBatchPreparationError,
    ShardDescriptorV1,
    ShardTensorKeyV1,
    build_remote_reshard_plan,
    choose_permutation_placement,
    execute_reshard,
    execute_reshard_batch,
)
from omni_flow.data_flow.global_params_memory_pool.remote_staging_buffer import (
    RemoteStagingBufferPool,
    StagingLease,
)


FULL_SLICE_KEY = (PAGE_MEMORY_DEFAULT_KEY,)
SENDER_RESHARD_VERSION = 1
SENDER_RESHARD_KIND = "sender_reshard_request"


@dataclass(frozen=True)
class SourceLayoutEndpoint:
    endpoint_id: str
    lid: str
    peer: Tuple[str, int]
    layout: LayoutMeta
    layout_index: int
    # Rank among PagedMemory tensors which expose the same sub component in
    # this provider's group layout.  This is a physical lookup hint only; it is
    # never used as logical identity.
    rank_by_sub: Mapping[Tuple[str, ...], int]


@dataclass(frozen=True)
class TargetLayoutEndpoint:
    endpoint_id: str
    layout: LayoutMeta
    layout_index: int
    rank_by_sub: Mapping[Tuple[str, ...], int]


@dataclass(frozen=True)
class StagingWireEntry:
    wire_key: str
    provider_key: Tuple
    endpoint_id: str
    sub_labels: Tuple[str, ...]
    peer: Tuple[str, int]
    source_layout_id: str
    address: int
    nbytes: int
    codec: Mapping[str, object]


_CacheKeyT = TypeVar("_CacheKeyT", bound=Hashable)
_CacheValueT = TypeVar("_CacheValueT")


class _CacheInfo(NamedTuple):
    hits: int
    misses: int
    maxsize: int
    currsize: int


@dataclass
class _CacheFlight(Generic[_CacheValueT]):
    generation: int
    completed: threading.Event = field(default_factory=threading.Event)
    value: Optional[_CacheValueT] = None
    error: Optional[BaseException] = None


class _BoundedSingleFlightCache(Generic[_CacheKeyT, _CacheValueT]):
    """Small bounded LRU whose cold misses are coalesced per cache key.

    ``functools.lru_cache`` releases its internal lock while invoking the
    wrapped function.  That is desirable for unrelated keys, but it also lets
    every concurrent caller execute an expensive planner for the same cold
    schema.  This cache keeps the same bounded/hit/miss surface while an
    in-flight entry lets followers wait for exactly one owner.  User code is
    never executed under the cache lock, so distinct schemas remain parallel.
    """

    def __init__(self, *, maxsize: int) -> None:
        if int(maxsize) <= 0:
            raise ValueError("cache maxsize must be positive")
        self._maxsize = int(maxsize)
        self._values: "OrderedDict[_CacheKeyT, _CacheValueT]" = OrderedDict()
        self._inflight: Dict[_CacheKeyT, _CacheFlight[_CacheValueT]] = {}
        self._lock = threading.RLock()
        self._hits = 0
        self._misses = 0
        self._generation = 0

    def get_or_create(
        self,
        key: _CacheKeyT,
        factory: Callable[[], _CacheValueT],
    ) -> _CacheValueT:
        owner = False
        with self._lock:
            if key in self._values:
                value = self._values.pop(key)
                self._values[key] = value
                self._hits += 1
                return value
            flight = self._inflight.get(key)
            if flight is None:
                flight = _CacheFlight[_CacheValueT](self._generation)
                self._inflight[key] = flight
                self._misses += 1
                owner = True
            else:
                # A coalesced follower is equivalent to a hit: it reuses the
                # owner's one computation and never invokes the factory.
                self._hits += 1

        if not owner:
            flight.completed.wait()
            if flight.error is not None:
                raise flight.error
            # Every successful factory in this module returns a non-None plan
            # or decision.  Keep the explicit guard so a broken cache write
            # fails closed instead of leaking an invalid optional value.
            if flight.value is None:
                raise RuntimeError("single-flight cache completed without value")
            return flight.value

        try:
            value = factory()
        except BaseException as exc:
            with self._lock:
                flight.error = exc
                if self._inflight.get(key) is flight:
                    self._inflight.pop(key, None)
                flight.completed.set()
            raise

        with self._lock:
            # A concurrent clear starts a new cache generation.  Existing
            # waiters still receive this result, but it must not repopulate the
            # freshly-cleared cache or remove a newer flight for the same key.
            if flight.generation == self._generation:
                self._values[key] = value
                self._values.move_to_end(key)
                while len(self._values) > self._maxsize:
                    self._values.popitem(last=False)
            flight.value = value
            if self._inflight.get(key) is flight:
                self._inflight.pop(key, None)
            flight.completed.set()
        return value

    def cache_info(self) -> _CacheInfo:
        with self._lock:
            return _CacheInfo(
                self._hits,
                self._misses,
                self._maxsize,
                len(self._values),
            )

    def cache_clear(self) -> None:
        with self._lock:
            self._values.clear()
            # Do not attempt to cancel owner work.  Detaching old flights
            # gives calls after clear a fresh generation while existing
            # followers remain attached to and are woken by their old owner.
            self._inflight.clear()
            self._hits = 0
            self._misses = 0
            self._generation += 1


@dataclass(frozen=True)
class _SchemaCacheKey:
    """Fixed-size identity for complete ordered source/target descriptors."""

    fingerprint: bytes


@dataclass(frozen=True)
class _PlacementCacheKey:
    schema: _SchemaCacheKey
    source_endpoint_peers: Tuple[Tuple[str, str], ...]


def _schema_cache_key(
    source_shards: Tuple[ShardDescriptorV1, ...],
    target_shards: Tuple[ShardDescriptorV1, ...],
) -> _SchemaCacheKey:
    """Hash immutable schema fields without expanding Cartesian atoms.

    The former placement key was ``RemoteReshardPlanV1`` itself.  Its generated
    dataclass hash recursively visited gathers, scatters, canonical components
    and every logical atom even on a cache hit.  Descriptor wire forms contain
    the exact ordered schema (including endpoint/layout/device/codec metadata)
    but no expanded coverage plan, so constructing this SHA-256 key is bounded
    by schema labels rather than by the Cartesian atom plan.
    """

    payload = {
        "version": 1,
        "source": [shard.to_wire() for shard in source_shards],
        "target": [shard.to_wire() for shard in target_shards],
    }
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return _SchemaCacheKey(hashlib.sha256(canonical.encode("utf-8")).digest())


_REMOTE_RESHARD_PLAN_CACHE = _BoundedSingleFlightCache[
    _SchemaCacheKey, RemoteReshardPlanV1
](maxsize=256)
_REMOTE_RESHARD_PLAN_SET_CACHE = _BoundedSingleFlightCache[
    _SchemaCacheKey, Tuple[RemoteReshardPlanV1, ...]
](maxsize=256)
_PERMUTATION_PLACEMENT_CACHE = _BoundedSingleFlightCache[
    _PlacementCacheKey, PermutationPlacementDecisionV1
](maxsize=256)


def _build_remote_reshard_plan_cached(
    source_shards: Tuple[ShardDescriptorV1, ...],
    target_shards: Tuple[ShardDescriptorV1, ...],
) -> RemoteReshardPlanV1:
    source_shards = tuple(source_shards)
    target_shards = tuple(target_shards)
    key = _schema_cache_key(source_shards, target_shards)
    return _REMOTE_RESHARD_PLAN_CACHE.get_or_create(
        key,
        lambda: build_remote_reshard_plan(
            source_shards=source_shards,
            target_shards=target_shards,
        ),
    )


def _choose_permutation_placement_cached(
    plan: RemoteReshardPlanV1,
    source_endpoint_peers: Tuple[Tuple[str, str], ...],
) -> PermutationPlacementDecisionV1:
    peers = tuple(sorted(
        (str(endpoint_id), str(peer))
        for endpoint_id, peer in source_endpoint_peers
    ))
    key = _PlacementCacheKey(
        schema=_schema_cache_key(plan.source_shards, plan.target_shards),
        source_endpoint_peers=peers,
    )
    return _PERMUTATION_PLACEMENT_CACHE.get_or_create(
        key,
        lambda: choose_permutation_placement(
            plan,
            source_endpoint_peers=dict(peers),
        ),
    )


def _build_remote_reshard_plans_cached(
    source_descriptors: Tuple[ShardDescriptorV1, ...],
    target_descriptors: Tuple[ShardDescriptorV1, ...],
) -> Tuple[RemoteReshardPlanV1, ...]:
    """Cache the immutable, slot-free plan for one complete schema snapshot.

    Shard descriptors include layout IDs, semantic axes, codecs and stable
    endpoint identities, but no tensor, pointer, page or slot.  Consequently a
    schema/topology change produces a different key automatically while pages
    in the same deployment reuse the expensive atom coverage plan.
    """

    source_descriptors = tuple(source_descriptors)
    target_descriptors = tuple(target_descriptors)
    key = _schema_cache_key(source_descriptors, target_descriptors)
    return _REMOTE_RESHARD_PLAN_SET_CACHE.get_or_create(
        key,
        lambda: _build_remote_reshard_plans_uncached(
            source_descriptors, target_descriptors,
        ),
    )


def _build_remote_reshard_plans_uncached(
    source_descriptors: Tuple[ShardDescriptorV1, ...],
    target_descriptors: Tuple[ShardDescriptorV1, ...],
) -> Tuple[RemoteReshardPlanV1, ...]:
    if not source_descriptors or not target_descriptors:
        raise RuntimeError("remote reshard requires source and target layouts")

    def codec_group_key(descriptor: ShardDescriptorV1) -> Tuple[object, ...]:
        codec = descriptor.codec
        return (
            codec.page_size,
            codec.mid_shape,
            codec.post_shape,
            codec.dtype,
            len(descriptor.sub_axes),
            len(codec.slice_axes),
        )

    source_groups: Dict[Tuple[object, ...], List[ShardDescriptorV1]] = {}
    target_groups: Dict[Tuple[object, ...], List[ShardDescriptorV1]] = {}
    for descriptor in source_descriptors:
        source_groups.setdefault(codec_group_key(descriptor), []).append(descriptor)
    for descriptor in target_descriptors:
        target_groups.setdefault(codec_group_key(descriptor), []).append(descriptor)
    if set(source_groups) != set(target_groups):
        raise RuntimeError(
            "remote reshard source/target codec groups differ: "
            f"source={sorted(map(repr, source_groups))}, "
            f"target={sorted(map(repr, target_groups))}"
        )
    return tuple(
        _build_remote_reshard_plan_cached(
            tuple(source_groups[key]), tuple(target_groups[key]),
        )
        for key in sorted(source_groups, key=repr)
    )


def build_remote_reshard_plans(
    *,
    source_endpoints: Sequence[SourceLayoutEndpoint],
    target_endpoints: Sequence[TargetLayoutEndpoint],
) -> Tuple[RemoteReshardPlanV1, ...]:
    """Build or reuse one homogeneous semantic plan per codec group."""

    source_descriptors = tuple(
        ShardDescriptorV1.from_layout_meta(endpoint.endpoint_id, endpoint.layout)
        for endpoint in source_endpoints
    )
    target_descriptors = tuple(
        ShardDescriptorV1.from_layout_meta(endpoint.endpoint_id, endpoint.layout)
        for endpoint in target_endpoints
    )
    return _build_remote_reshard_plans_cached(
        source_descriptors, target_descriptors,
    )


def remote_reshard_plan_cache_info():
    """Expose bounded-cache counters for diagnostics and deterministic tests."""

    return _REMOTE_RESHARD_PLAN_SET_CACHE.cache_info()


def remote_reshard_placement_cache_info():
    """Expose placement-cache counters without making its keys public."""

    return _PERMUTATION_PLACEMENT_CACHE.cache_info()


def clear_remote_reshard_plan_cache() -> None:
    _REMOTE_RESHARD_PLAN_SET_CACHE.cache_clear()
    _REMOTE_RESHARD_PLAN_CACHE.cache_clear()
    _PERMUTATION_PLACEMENT_CACHE.cache_clear()


def _nested_tuple(value):
    if isinstance(value, (tuple, list)):
        return tuple(_nested_tuple(item) for item in value)
    return value


def _sender_target_wire_key(
    codec_group_id: str,
    endpoint_id: str,
    sub_labels: Tuple[str, ...],
) -> str:
    return json.dumps({
        "version": SENDER_RESHARD_VERSION,
        "kind": "sender_reshard_target",
        "codec_group_id": str(codec_group_id),
        "endpoint_id": str(endpoint_id),
        "sub_labels": list(sub_labels),
    }, sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True)
class SenderSourceBindingV1:
    endpoint_id: str
    sub_labels: Tuple[str, ...]
    provider_key: Tuple
    source_layout_id: str

    def __post_init__(self) -> None:
        endpoint_id = str(self.endpoint_id)
        sub_labels = tuple(str(value) for value in self.sub_labels)
        provider_key = _nested_tuple(self.provider_key)
        source_layout_id = str(self.source_layout_id)
        if (not endpoint_id or not sub_labels or not provider_key
                or not source_layout_id):
            raise DescriptorError("sender source binding fields must not be empty")
        object.__setattr__(self, "endpoint_id", endpoint_id)
        object.__setattr__(self, "sub_labels", sub_labels)
        object.__setattr__(self, "provider_key", provider_key)
        object.__setattr__(self, "source_layout_id", source_layout_id)

    @property
    def tensor_key(self) -> ShardTensorKeyV1:
        return ShardTensorKeyV1(self.endpoint_id, self.sub_labels)

    def to_wire(self) -> Dict[str, object]:
        return {
            "endpoint_id": self.endpoint_id,
            "sub_labels": list(self.sub_labels),
            "provider_key": self.provider_key,
            "source_layout_id": self.source_layout_id,
        }

    @classmethod
    def from_wire(cls, value: Mapping[str, object]) -> "SenderSourceBindingV1":
        expected = {
            "endpoint_id", "sub_labels", "provider_key", "source_layout_id"
        }
        if not isinstance(value, Mapping) or set(value) != expected:
            raise DescriptorError(
                "sender source binding wire fields differ: "
                f"actual={sorted(value) if isinstance(value, Mapping) else type(value).__name__}"
            )
        return cls(
            endpoint_id=str(value["endpoint_id"]),
            sub_labels=tuple(str(item) for item in value["sub_labels"]),
            provider_key=_nested_tuple(value["provider_key"]),
            source_layout_id=str(value["source_layout_id"]),
        )


@dataclass(frozen=True)
class SenderReshardGroupV1:
    placement: PermutationPlacementDecisionV1
    source_shards: Tuple[ShardDescriptorV1, ...]
    target_shards: Tuple[ShardDescriptorV1, ...]
    source_bindings: Tuple[SenderSourceBindingV1, ...]

    def __post_init__(self) -> None:
        placement = self.placement
        if not isinstance(placement, PermutationPlacementDecisionV1):
            raise DescriptorError("sender group placement is not versioned")
        if placement.placement is not PermutationPlacement.SENDER:
            raise DescriptorError("sender group requires SENDER placement")
        source_shards = tuple(self.source_shards)
        target_shards = tuple(self.target_shards)
        bindings = tuple(self.source_bindings)
        plan = _build_remote_reshard_plan_cached(
            source_shards, target_shards,
        )
        recomputed = _choose_permutation_placement_cached(
            plan,
            tuple(sorted(
                (shard.endpoint_id, placement.selected_source_peer)
                for shard in source_shards
            )),
        )
        if recomputed != placement:
            raise DescriptorError(
                "sender group placement does not match its shard topology"
            )
        required = {
            ShardTensorKeyV1(
                gather.source.endpoint_id, gather.atom.sub_labels
            )
            for gather in plan.gathers
        }
        actual = [binding.tensor_key for binding in bindings]
        if len(set(actual)) != len(actual) or set(actual) != required:
            raise DescriptorError(
                "sender source bindings do not exactly cover selected shards"
            )
        if len({binding.provider_key for binding in bindings}) != len(bindings):
            raise DescriptorError("sender source bindings reuse a provider key")
        object.__setattr__(self, "source_shards", source_shards)
        object.__setattr__(self, "target_shards", target_shards)
        object.__setattr__(self, "source_bindings", bindings)

    @property
    def plan(self) -> RemoteReshardPlanV1:
        return _build_remote_reshard_plan_cached(
            self.source_shards, self.target_shards,
        )

    @property
    def target_wire_keys(self) -> Tuple[str, ...]:
        keys = {
            _sender_target_wire_key(
                self.placement.codec_group_id,
                scatter.target.endpoint_id,
                scatter.atom.sub_labels,
            )
            for scatter in self.plan.scatters
        }
        return tuple(sorted(keys))

    def to_wire(self) -> Dict[str, object]:
        return {
            "placement": self.placement.to_wire(),
            "source_shards": [shard.to_wire() for shard in self.source_shards],
            "target_shards": [shard.to_wire() for shard in self.target_shards],
            "source_bindings": [
                binding.to_wire() for binding in self.source_bindings
            ],
        }

    @classmethod
    def from_wire(cls, value: Mapping[str, object]) -> "SenderReshardGroupV1":
        expected = {
            "placement", "source_shards", "target_shards", "source_bindings"
        }
        if not isinstance(value, Mapping) or set(value) != expected:
            raise DescriptorError(
                "sender reshard group wire fields differ: "
                f"actual={sorted(value) if isinstance(value, Mapping) else type(value).__name__}"
            )
        try:
            return cls(
                placement=PermutationPlacementDecisionV1.from_wire(
                    value["placement"]
                ),
                source_shards=tuple(
                    ShardDescriptorV1.from_wire(item)
                    for item in value["source_shards"]
                ),
                target_shards=tuple(
                    ShardDescriptorV1.from_wire(item)
                    for item in value["target_shards"]
                ),
                source_bindings=tuple(
                    SenderSourceBindingV1.from_wire(item)
                    for item in value["source_bindings"]
                ),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise DescriptorError(f"invalid sender reshard group: {exc}") from exc


@dataclass(frozen=True)
class SenderReshardRequestV1:
    groups: Tuple[SenderReshardGroupV1, ...]

    def __post_init__(self) -> None:
        groups = tuple(self.groups)
        if not groups:
            raise DescriptorError("sender reshard request has no codec groups")
        group_ids = [group.placement.codec_group_id for group in groups]
        if len(set(group_ids)) != len(group_ids):
            raise DescriptorError("sender reshard request repeats a codec group")
        peers = {group.placement.selected_source_peer for group in groups}
        if len(peers) != 1 or not next(iter(peers)):
            raise DescriptorError(
                "sender reshard codec groups must select one identical peer"
            )
        target_keys = [
            key for group in groups for key in group.target_wire_keys
        ]
        if len(set(target_keys)) != len(target_keys):
            raise DescriptorError("sender reshard target wire keys overlap")
        object.__setattr__(self, "groups", groups)

    @property
    def selected_source_peer(self) -> str:
        return self.groups[0].placement.selected_source_peer

    @property
    def source_provider_keys(self) -> Tuple[Tuple, ...]:
        return tuple(
            binding.provider_key
            for group in self.groups
            for binding in group.source_bindings
        )

    @property
    def target_codecs(self) -> Dict[str, CodecDescriptorV1]:
        result: Dict[str, CodecDescriptorV1] = {}
        for group in self.groups:
            plan = group.plan
            target_by_id = {
                shard.endpoint_id: shard for shard in plan.target_shards
            }
            for scatter in plan.scatters:
                key = _sender_target_wire_key(
                    group.placement.codec_group_id,
                    scatter.target.endpoint_id,
                    scatter.atom.sub_labels,
                )
                result[key] = target_by_id[scatter.target.endpoint_id].codec
        return result

    @property
    def source_layout_ids(self) -> Tuple[str, ...]:
        return tuple(sorted({
            binding.source_layout_id
            for group in self.groups
            for binding in group.source_bindings
        }))

    @property
    def target_wire_keys(self) -> Tuple[str, ...]:
        return tuple(
            key for group in self.groups for key in group.target_wire_keys
        )

    def _payload(self) -> Dict[str, object]:
        return {
            "version": SENDER_RESHARD_VERSION,
            "kind": SENDER_RESHARD_KIND,
            "groups": [group.to_wire() for group in self.groups],
        }

    @property
    def request_id(self) -> str:
        canonical = json.dumps(
            self._payload(), sort_keys=True, separators=(",", ":")
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]

    def to_wire(self) -> Dict[str, object]:
        return {**self._payload(), "request_id": self.request_id}

    @classmethod
    def from_wire(cls, value: Mapping[str, object]) -> "SenderReshardRequestV1":
        expected = {"version", "kind", "groups", "request_id"}
        if not isinstance(value, Mapping) or set(value) != expected:
            raise DescriptorError(
                "sender reshard request wire fields differ: "
                f"actual={sorted(value) if isinstance(value, Mapping) else type(value).__name__}"
            )
        if int(value["version"]) != SENDER_RESHARD_VERSION:
            raise DescriptorError("unsupported sender reshard request version")
        if str(value["kind"]) != SENDER_RESHARD_KIND:
            raise DescriptorError("unsupported sender reshard request kind")
        request = cls(tuple(
            SenderReshardGroupV1.from_wire(item) for item in value["groups"]
        ))
        if str(value["request_id"]) != request.request_id:
            raise DescriptorError("sender reshard request id mismatch")
        return request


@dataclass(frozen=True)
class SenderDestinationEntry:
    wire_key: str
    tensor: torch.Tensor = field(repr=False)
    codec: CodecDescriptorV1


@dataclass(frozen=True)
class SenderReshardRequesterPlan:
    request: SenderReshardRequestV1
    peer: Tuple[str, int]
    destinations: Tuple[SenderDestinationEntry, ...]


def build_sender_reshard_requester_plan(
    *,
    slot_id: int,
    source_endpoints: Sequence[SourceLayoutEndpoint],
    target_endpoints: Sequence[TargetLayoutEndpoint],
    receiver_tensor_map: Mapping[Tuple, List[torch.Tensor]],
) -> Optional[SenderReshardRequesterPlan]:
    """Build address-free phase one and final-L1 phase two target entries.

    ``None`` is an explicit pre-DMA receiver fallback: at least one codec group
    cannot safely execute on a single sender peer.
    """

    plans = build_remote_reshard_plans(
        source_endpoints=source_endpoints,
        target_endpoints=target_endpoints,
    )
    source_by_id = {endpoint.endpoint_id: endpoint for endpoint in source_endpoints}
    target_by_id = {endpoint.endpoint_id: endpoint for endpoint in target_endpoints}
    peer_by_id = {
        endpoint.endpoint_id: endpoint.peer for endpoint in source_endpoints
    }
    groups: List[SenderReshardGroupV1] = []
    destinations: Dict[str, SenderDestinationEntry] = {}
    for original_plan in plans:
        selected_ids = {
            choice.selected for choice in original_plan.replica_choices
        }
        selected_sources = tuple(
            shard for shard in original_plan.source_shards
            if shard.endpoint_id in selected_ids
        )
        plan = _build_remote_reshard_plan_cached(
            selected_sources, original_plan.target_shards,
        )
        decision = _choose_permutation_placement_cached(
            plan,
            tuple(sorted(
                (str(endpoint_id), f"{peer[0]}:{int(peer[1])}")
                for endpoint_id, peer in peer_by_id.items()
            )),
        )
        if decision.placement is not PermutationPlacement.SENDER:
            return None
        required_sources = sorted({
            ShardTensorKeyV1(
                gather.source.endpoint_id, gather.atom.sub_labels
            )
            for gather in plan.gathers
        })
        bindings: List[SenderSourceBindingV1] = []
        for key in required_sources:
            endpoint = source_by_id[key.endpoint_id]
            rank = endpoint.rank_by_sub.get(key.sub_labels)
            if rank is None:
                raise RuntimeError(
                    f"source endpoint={key.endpoint_id} lacks sub={key.sub_labels}"
                )
            bindings.append(SenderSourceBindingV1(
                endpoint_id=key.endpoint_id,
                sub_labels=key.sub_labels,
                provider_key=(key.sub_labels, FULL_SLICE_KEY, rank),
                source_layout_id=endpoint.lid,
            ))
        group = SenderReshardGroupV1(
            placement=decision,
            source_shards=plan.source_shards,
            target_shards=plan.target_shards,
            source_bindings=tuple(bindings),
        )
        groups.append(group)
        required_targets = sorted({
            ShardTensorKeyV1(
                scatter.target.endpoint_id, scatter.atom.sub_labels
            )
            for scatter in plan.scatters
        })
        for key in required_targets:
            endpoint = target_by_id[key.endpoint_id]
            tensors = receiver_tensor_map.get(
                (key.sub_labels, int(slot_id), FULL_SLICE_KEY)
            )
            rank = endpoint.rank_by_sub.get(key.sub_labels)
            if tensors is None or rank is None or rank >= len(tensors):
                raise RuntimeError(
                    f"missing sender target endpoint={key.endpoint_id}, "
                    f"sub={key.sub_labels}, slot={slot_id}"
                )
            wire_key = _sender_target_wire_key(
                decision.codec_group_id, key.endpoint_id, key.sub_labels
            )
            destinations[wire_key] = SenderDestinationEntry(
                wire_key=wire_key,
                tensor=tensors[rank],
                codec=CodecDescriptorV1.l1_from_layout_meta(endpoint.layout),
            )
    request = SenderReshardRequestV1(tuple(groups))
    host, port_text = request.selected_source_peer.rsplit(":", 1)
    return SenderReshardRequesterPlan(
        request=request,
        peer=(host, int(port_text)),
        destinations=tuple(destinations[key] for key in sorted(destinations)),
    )


class SenderTransformCompletionUnknown(RuntimeError):
    """Provider transform launched but its CUDA completion is unknown."""


@dataclass
class SenderTransformRuntime:
    request_id: str
    lease: StagingLease
    outputs: Dict[str, torch.Tensor]
    _execution_specs: Tuple[Tuple[
        RemoteReshardPlanV1,
        Mapping[ShardTensorKeyV1, torch.Tensor],
        Mapping[ShardTensorKeyV1, torch.Tensor],
        torch.Tensor,
    ], ...] = field(repr=False)
    _pool: RemoteStagingBufferPool = field(repr=False)
    _cuda_started: bool = False
    _permuted: bool = False
    _dma_started: bool = False
    _terminal: bool = False
    _lock: threading.RLock = field(
        default_factory=threading.RLock, repr=False
    )

    def mark_dma_started(self) -> None:
        with self._lock:
            if self._terminal:
                raise RuntimeError("sender transform runtime is terminal")
            if not self._permuted:
                raise RuntimeError("sender transform permutation is incomplete")
            if not self._dma_started:
                self._pool.mark_inflight(self.lease, kind="rdma")
                self._dma_started = True

    def finish_dma(self) -> None:
        with self._lock:
            if self._terminal:
                return
            if not self._dma_started:
                raise RuntimeError("sender transform DMA was not launched")
            self._pool.complete_inflight(self.lease, kind="rdma")
            self._pool.release(self.lease)
            self._terminal = True

    def rollback_before_dma(self) -> None:
        with self._lock:
            if self._terminal:
                return
            if self._dma_started:
                raise RuntimeError("cannot rollback sender staging after DMA")
            if self._cuda_started and not self._permuted:
                self._pool.quarantine(
                    self.lease,
                    reason="sender permutation completion unknown",
                )
                self._terminal = True
                return
            self._pool.release(self.lease)
            self._terminal = True

    def quarantine_unknown_dma(self, reason: str) -> None:
        with self._lock:
            if self._terminal:
                return
            self._pool.quarantine(self.lease, reason=reason)
            self._terminal = True


def bind_sender_transform_runtime(
    *,
    request: SenderReshardRequestV1,
    local_tensor_map: Mapping[Tuple, torch.Tensor],
    staging_pool: RemoteStagingBufferPool,
    timeout: Optional[float],
    defer_permute: bool = False,
) -> SenderTransformRuntime:
    """Validate, reserve fixed provider staging and execute sender transform.

    Every descriptor and source tensor is validated before the fixed lease is
    marked CUDA-inflight.  With ``defer_permute=False`` (the compatibility
    default), a returned runtime is fully CUDA-fenced but still owns its output
    buffers until the subsequent network DMA is fenced.  Batch callers bind
    several runtimes with ``defer_permute=True`` and pass them together to
    :func:`launch_sender_permute_batch`.
    """

    if not isinstance(request, SenderReshardRequestV1):
        raise TypeError("request must be SenderReshardRequestV1")
    if staging_pool is None:
        raise RuntimeError("sender permutation requires fixed staging")

    group_sources: List[
        Tuple[SenderReshardGroupV1, Dict[ShardTensorKeyV1, torch.Tensor]]
    ] = []
    device_candidates: List[Tuple[int, str, torch.device]] = []
    for group in request.groups:
        plan = group.plan
        bindings = {binding.tensor_key: binding for binding in group.source_bindings}
        source_tensors: Dict[ShardTensorKeyV1, torch.Tensor] = {}
        source_by_id = {shard.endpoint_id: shard for shard in plan.source_shards}
        coverage_by_endpoint: Dict[str, int] = {}
        for gather in plan.gathers:
            coverage_by_endpoint[gather.source.endpoint_id] = (
                coverage_by_endpoint.get(gather.source.endpoint_id, 0) + 1
            )
        for key, binding in bindings.items():
            tensor = local_tensor_map.get(binding.provider_key)
            if not isinstance(tensor, torch.Tensor):
                raise DescriptorError(
                    f"sender source tensor is missing key={binding.provider_key!r}"
                )
            shard = source_by_id[key.endpoint_id]
            if tuple(tensor.shape) != shard.codec.physical_shape:
                raise DescriptorError(
                    f"sender source shape mismatch endpoint={key.endpoint_id}: "
                    f"{tuple(tensor.shape)} != {shard.codec.physical_shape}"
                )
            if tensor.dtype != shard.codec.torch_dtype:
                raise DescriptorError(
                    f"sender source dtype mismatch endpoint={key.endpoint_id}: "
                    f"{tensor.dtype} != {shard.codec.torch_dtype}"
                )
            source_tensors[key] = tensor
            device_candidates.append((
                coverage_by_endpoint.get(key.endpoint_id, 0),
                key.endpoint_id,
                tensor.device,
            ))
        group_sources.append((group, source_tensors))

    if not device_candidates:
        raise DescriptorError("sender transform has no source tensor")
    # Place the fixed output/canonical arena beside the selected source shard
    # with the largest sub+slice atom coverage.  Stable endpoint-id tie-breaks
    # make the decision deterministic across requester/provider.
    staging_device = max(
        device_candidates, key=lambda item: (item[0], item[1])
    )[2]

    offset = 0
    group_specs = []
    for group, source_tensors in group_sources:
        plan = group.plan
        element_size = plan.canonical_components[0].codec.torch_dtype.itemsize
        offset = (offset + element_size - 1) // element_size * element_size
        canonical_offset = offset
        offset += plan.canonical_nbytes
        target_by_id = {shard.endpoint_id: shard for shard in plan.target_shards}
        output_specs = []
        required_targets = sorted({
            ShardTensorKeyV1(
                scatter.target.endpoint_id, scatter.atom.sub_labels
            )
            for scatter in plan.scatters
        })
        for key in required_targets:
            shard = target_by_id[key.endpoint_id]
            item_size = shard.codec.torch_dtype.itemsize
            offset = (offset + item_size - 1) // item_size * item_size
            wire_key = _sender_target_wire_key(
                group.placement.codec_group_id,
                key.endpoint_id,
                key.sub_labels,
            )
            output_specs.append((key, wire_key, shard, offset))
            offset += shard.codec.nbytes
        group_specs.append((
            group, plan, source_tensors, canonical_offset, output_specs
        ))

    lease = staging_pool.reserve(offset, device=staging_device, timeout=timeout)
    outputs: Dict[str, torch.Tensor] = {}
    execution_specs = []
    try:
        for group, plan, source_tensors, canonical_offset, output_specs in group_specs:
            dtype = plan.canonical_components[0].codec.torch_dtype
            canonical = lease.buffer.narrow(
                0, canonical_offset, plan.canonical_nbytes
            ).view(dtype)
            destinations: Dict[ShardTensorKeyV1, torch.Tensor] = {}
            for key, wire_key, shard, output_offset in output_specs:
                tensor = lease.buffer.narrow(
                    0, output_offset, shard.codec.nbytes
                ).view(shard.codec.torch_dtype).reshape(
                    shard.codec.physical_shape
                )
                destinations[key] = tensor
                outputs[wire_key] = tensor
            execution_specs.append((
                plan, source_tensors, destinations, canonical
            ))
        if set(outputs) != set(request.target_wire_keys):
            raise DescriptorError(
                "sender transform output keys differ from phase-one request"
            )
    except BaseException:
        staging_pool.release(lease)
        raise

    runtime = SenderTransformRuntime(
        request_id=request.request_id,
        lease=lease,
        outputs=outputs,
        _execution_specs=tuple(execution_specs),
        _pool=staging_pool,
    )
    if not defer_permute:
        launch_sender_permute_batch((runtime,))
    return runtime


def launch_sender_permute_batch(
    runtimes: Sequence[SenderTransformRuntime],
) -> Tuple[torch.device, ...]:
    """Execute all bound sender pages in one multi-tensor CUDA wave."""

    active: List[SenderTransformRuntime] = []
    plans: List[RemoteReshardPlanV1] = []
    sources = []
    destinations = []
    canonical_buffers = []
    execution_attempted = False
    try:
        for runtime in runtimes:
            with runtime._lock:
                if runtime._terminal:
                    raise RuntimeError("sender transform runtime is terminal")
                if runtime._permuted:
                    continue
                if runtime._cuda_started:
                    raise RuntimeError(
                        "sender transform permutation is already in flight"
                    )
                runtime._pool.mark_inflight(runtime.lease, kind="cuda")
                runtime._cuda_started = True
                active.append(runtime)
                for plan, source_map, destination_map, canonical in (
                        runtime._execution_specs):
                    plans.append(plan)
                    sources.append(source_map)
                    destinations.append(destination_map)
                    canonical_buffers.append(canonical)

        if plans:
            # Any ordinary exception after entering the executor may follow a
            # partially submitted gather/scatter. Only its typed preparation
            # error guarantees that no CUDA work was launched.
            execution_attempted = True
            execute_reshard_batch(
                plans=tuple(plans),
                source_tensor_maps=tuple(sources),
                destination_tensor_maps=tuple(destinations),
                canonical_buffers=tuple(canonical_buffers),
                synchronize=True,
            )
    except ReshardBatchPreparationError:
        # The executor validates the complete wave before its first copy.
        # Restore the bookkeeping so the caller's ordinary pre-DMA rollback
        # can safely return these chunks to normal capacity.
        for runtime in active:
            with runtime._lock:
                if runtime._terminal:
                    continue
                runtime._pool.complete_inflight(
                    runtime.lease, kind="cuda")
                runtime._cuda_started = False
        raise
    except BaseException as exc:
        if not execution_attempted:
            # Validation/concurrency failed while assembling the batch. No
            # executor call occurred, so earlier runtimes can drop their CUDA
            # bookkeeping instead of permanently losing staging capacity.
            for runtime in active:
                with runtime._lock:
                    if runtime._terminal:
                        continue
                    runtime._pool.complete_inflight(
                        runtime.lease, kind="cuda")
                    runtime._cuda_started = False

            # mark_inflight is normally atomic, but conservatively quarantine
            # an untracked runtime if an injected/backend failure mutated its
            # lease before raising and before _cuda_started could be recorded.
            untracked_unknown = False
            active_ids = {id(runtime) for runtime in active}
            for runtime in runtimes:
                if id(runtime) in active_ids:
                    continue
                with runtime._lock:
                    if (not runtime._terminal
                            and not runtime._cuda_started
                            and "cuda" in runtime.lease.inflight_kinds):
                        runtime._pool.quarantine(
                            runtime.lease,
                            reason="sender CUDA bookkeeping completion unknown",
                        )
                        runtime._terminal = True
                        untracked_unknown = True
            if untracked_unknown:
                raise SenderTransformCompletionUnknown(str(exc)) from exc
            raise

        for runtime in active:
            with runtime._lock:
                if runtime._terminal:
                    continue
                runtime._pool.quarantine(
                    runtime.lease,
                    reason="sender permutation completion unknown",
                )
                runtime._terminal = True
        if isinstance(exc, SenderTransformCompletionUnknown):
            raise
        raise SenderTransformCompletionUnknown(str(exc)) from exc

    for runtime in active:
        with runtime._lock:
            runtime._pool.complete_inflight(runtime.lease, kind="cuda")
            runtime._permuted = True
    return tuple(sorted({
        tensor.device
        for runtime in runtimes
        for _plan, source_map, destination_map, canonical
        in runtime._execution_specs
        for tensor in (
            tuple(source_map.values())
            + tuple(destination_map.values())
            + (canonical,)
        )
        if isinstance(tensor, torch.Tensor) and tensor.device.type == "cuda"
    }, key=str))


def _rank_maps(layouts: Sequence[LayoutMeta]) -> List[Dict[Tuple[str, ...], int]]:
    next_rank: Dict[Tuple[str, ...], int] = {}
    result: List[Dict[Tuple[str, ...], int]] = []
    for layout in layouts:
        ranks: Dict[Tuple[str, ...], int] = {}
        for combine in get_cartesian_product(layout.sub_names_list):
            sub = tuple(str(value) for value in combine)
            rank = next_rank.get(sub, 0)
            ranks[sub] = rank
            next_rank[sub] = rank + 1
        result.append(ranks)
    return result


def source_layout_endpoints(
    provider_entries: Iterable[Tuple[str, str]],
    layouts_by_lid: Mapping[str, Sequence[LayoutMeta]],
) -> Tuple[SourceLayoutEndpoint, ...]:
    endpoints: List[SourceLayoutEndpoint] = []
    for lid, ip_port in provider_entries:
        layouts = tuple(layouts_by_lid.get(lid, ()))
        if not layouts:
            continue
        host, port_text = ip_port.rsplit(":", 1)
        ranks = _rank_maps(layouts)
        for index, layout in enumerate(layouts):
            endpoints.append(SourceLayoutEndpoint(
                endpoint_id=f"src:{lid}:{host}:{port_text}:{index}",
                lid=str(lid),
                peer=(host, int(port_text)),
                layout=layout,
                layout_index=index,
                rank_by_sub=ranks[index],
            ))
    return tuple(endpoints)


def target_layout_endpoints(
    layouts: Sequence[LayoutMeta],
) -> Tuple[TargetLayoutEndpoint, ...]:
    ranks = _rank_maps(layouts)
    return tuple(
        TargetLayoutEndpoint(
            endpoint_id=f"dst:{index}",
            layout=layout,
            layout_index=index,
            rank_by_sub=ranks[index],
        )
        for index, layout in enumerate(layouts)
    )


def _wire_key(endpoint_id: str, sub_labels: Tuple[str, ...]) -> str:
    return json.dumps({
        "version": 1,
        "kind": "remote_reshard_shard",
        "endpoint_id": endpoint_id,
        "sub_labels": list(sub_labels),
    }, sort_keys=True, separators=(",", ":"))


@dataclass
class RemoteReshardRuntime:
    page_id: int
    plans: Tuple[RemoteReshardPlanV1, ...]
    # Pure per-codec-group placement result retained for validation and
    # observability.  This class executes the receiver-staging branch;
    # sender placement is negotiated before binding and uses the separate
    # SenderReshardRequestV1/provider fixed-staging runtime below.
    preferred_placement_decisions: Tuple[
        PermutationPlacementDecisionV1, ...
    ]
    lease: StagingLease
    source_tensors: Dict[ShardTensorKeyV1, torch.Tensor]
    destination_tensors: Dict[ShardTensorKeyV1, torch.Tensor]
    canonical_buffers: Tuple[torch.Tensor, ...]
    wire_entries: Tuple[StagingWireEntry, ...]
    _pool: RemoteStagingBufferPool
    _rdma_started: bool = False
    _rdma_finished: bool = False
    _cuda_started: bool = False
    _terminal: bool = False
    _state_lock: threading.RLock = field(
        default_factory=threading.RLock, repr=False)

    @property
    def expected_wire_keys(self) -> set[str]:
        return {entry.wire_key for entry in self.wire_entries}

    @property
    def plan(self) -> RemoteReshardPlanV1:
        """Compatibility view for homogeneous single-codec pages."""

        if len(self.plans) != 1:
            raise RuntimeError(
                "remote page contains multiple codec groups; use runtime.plans"
            )
        return self.plans[0]

    @property
    def rdma_started(self) -> bool:
        with self._state_lock:
            return self._rdma_started

    def mark_rdma_started(self) -> None:
        with self._state_lock:
            if self._terminal:
                raise RuntimeError("remote reshard runtime is already terminal")
            if not self._rdma_started:
                self._pool.mark_inflight(self.lease, kind="rdma")
                self._rdma_started = True

    def launch_permute(self) -> Tuple[torch.device, ...]:
        """Enqueue receiver permutation without fencing or releasing staging.

        A remote upload callback can contain many pages.  Enqueuing every page
        first and fencing the participating devices once avoids a device-wide
        ``torch.cuda.synchronize`` after every page while retaining one final
        publication boundary for the complete upload batch.
        """
        return launch_receiver_permute_batch((self,))

    @property
    def permutation_cuda_devices(self) -> Tuple[torch.device, ...]:
        tensors = (
            tuple(self.source_tensors.values())
            + tuple(self.destination_tensors.values())
            + tuple(self.canonical_buffers)
        )
        return tuple(sorted({
            tensor.device
            for tensor in tensors
            if isinstance(tensor, torch.Tensor) and tensor.device.type == "cuda"
        }, key=str))

    def complete_permute_after_fence(self) -> None:
        """Release the CUDA/staging lease after an external device fence."""

        with self._state_lock:
            if self._terminal:
                return
            if not self._cuda_started:
                raise RuntimeError("remote reshard permutation was not launched")
            self._pool.complete_inflight(self.lease, kind="cuda")
            self._pool.release(self.lease)
            self._terminal = True

    def quarantine_permute(self, reason: str) -> None:
        with self._state_lock:
            if self._terminal:
                return
            self._pool.quarantine(self.lease, reason=reason)
            self._terminal = True

    def finish_and_permute(self) -> None:
        devices = self.launch_permute()
        try:
            for device in devices:
                torch.cuda.synchronize(device)
        except BaseException:
            self.quarantine_permute(
                "remote TP permutation device fence failed")
            raise
        self.complete_permute_after_fence()

    def finish_known_miss(self) -> None:
        """Fence a definite partial/miss response without publishing bytes."""

        with self._state_lock:
            if self._terminal:
                return
            if not self._rdma_started:
                self._pool.release(self.lease)
                self._terminal = True
                return
            if not self._rdma_finished:
                self._pool.complete_inflight(self.lease, kind="rdma")
                self._rdma_finished = True
            self._pool.release(self.lease)
            self._terminal = True

    def rollback_before_rdma(self) -> None:
        with self._state_lock:
            if self._terminal:
                return
            if self._rdma_started:
                raise RuntimeError("cannot rollback staging after RDMA launch")
            self._pool.release(self.lease)
            self._terminal = True

    def quarantine_unknown_rdma(self, reason: str) -> None:
        with self._state_lock:
            if self._terminal:
                return
            self._pool.quarantine(self.lease, reason=reason)
            self._terminal = True

    def abort_preparation(self, reason: str) -> None:
        """Atomically release pre-launch staging or quarantine in-flight DMA."""

        with self._state_lock:
            if self._terminal:
                return
            if self._rdma_started:
                self._pool.quarantine(self.lease, reason=reason)
            else:
                self._pool.release(self.lease)
            self._terminal = True


def launch_receiver_permute_batch(
    runtimes: Sequence[RemoteReshardRuntime],
) -> Tuple[torch.device, ...]:
    """Enqueue compatible receiver pages through one batched executor call."""

    active: List[RemoteReshardRuntime] = []
    plans: List[RemoteReshardPlanV1] = []
    sources = []
    destinations = []
    canonical_buffers = []
    execution_attempted = False
    try:
        for runtime in runtimes:
            with runtime._state_lock:
                if runtime._terminal:
                    raise RuntimeError(
                        "remote reshard runtime is already terminal")
                if not runtime._rdma_started:
                    raise RuntimeError(
                        "remote reshard RDMA was never launched"
                    )
                if not runtime._rdma_finished:
                    runtime._pool.complete_inflight(
                        runtime.lease, kind="rdma"
                    )
                    runtime._rdma_finished = True
                if runtime._cuda_started:
                    # Another launcher may have set the state before it has
                    # actually enqueued execute_reshard_batch. Treating that
                    # runtime as completed would let a concurrent caller fence
                    # too early and recycle its staging address underneath the
                    # first launch.
                    raise RuntimeError(
                        "remote reshard permutation is already in flight"
                    )
                runtime._pool.mark_inflight(runtime.lease, kind="cuda")
                runtime._cuda_started = True
                active.append(runtime)
                for plan, canonical in zip(
                        runtime.plans, runtime.canonical_buffers):
                    plans.append(plan)
                    sources.append(runtime.source_tensors)
                    destinations.append(runtime.destination_tensors)
                    canonical_buffers.append(canonical)

        if plans:
            execution_attempted = True
            execute_reshard_batch(
                plans=tuple(plans),
                source_tensor_maps=tuple(sources),
                destination_tensor_maps=tuple(destinations),
                canonical_buffers=tuple(canonical_buffers),
                synchronize=False,
            )
    except ReshardBatchPreparationError:
        # No gather/scatter was submitted. Keep a known RDMA-fenced state so
        # the caller can release the staging lease and retry the page.
        for runtime in active:
            with runtime._state_lock:
                if runtime._terminal:
                    continue
                runtime._pool.complete_inflight(
                    runtime.lease, kind="cuda")
                runtime._cuda_started = False
        raise
    except BaseException:
        active_ids = {id(runtime) for runtime in active}
        if execution_attempted:
            for runtime in active:
                runtime.quarantine_permute(
                    "remote TP permutation batch completion unknown"
                )
        else:
            # The executor was never entered. RDMA is already fenced for every
            # active runtime, so undo the CUDA marker and release it as a safe
            # failed batch member instead of quarantining usable capacity.
            for runtime in active:
                with runtime._state_lock:
                    if runtime._terminal:
                        continue
                    runtime._pool.complete_inflight(
                        runtime.lease, kind="cuda")
                    runtime._cuda_started = False
                runtime.finish_known_miss()
        # A bookkeeping failure can happen after RDMA was fenced but before
        # mark_inflight(cuda) appended that runtime to ``active``. Do not leave
        # such a fixed lease non-terminal. Conversely, a runtime already owned
        # by another concurrent CUDA launcher must remain with that launcher.
        for runtime in runtimes:
            if id(runtime) in active_ids:
                continue
            with runtime._state_lock:
                owned_by_other_cuda_launch = (
                    not runtime._terminal and runtime._cuda_started
                )
            if not owned_by_other_cuda_launch:
                runtime.abort_preparation(
                    "remote TP permutation batch setup failed"
                )
        raise

    return tuple(sorted({
        device
        for runtime in runtimes
        for device in runtime.permutation_cuda_devices
    }, key=str))


def bind_remote_reshard_runtime(
    *,
    page_id: int,
    slot_id: int,
    source_endpoints: Sequence[SourceLayoutEndpoint],
    target_endpoints: Sequence[TargetLayoutEndpoint],
    receiver_tensor_map: Mapping[Tuple, List[torch.Tensor]],
    staging_pool: RemoteStagingBufferPool,
    timeout: Optional[float],
) -> RemoteReshardRuntime:
    """Resolve tensors and fixed staging only after queue admission."""

    # A page may contain heterogeneous fields; each plan remains homogeneous
    # while all groups share one staging lease/commit boundary.
    plans = build_remote_reshard_plans(
        source_endpoints=source_endpoints,
        target_endpoints=target_endpoints,
    )
    source_by_id = {endpoint.endpoint_id: endpoint for endpoint in source_endpoints}
    source_endpoint_peers = {
        endpoint.endpoint_id: endpoint.peer for endpoint in source_endpoints
    }
    preferred_placement_decisions = tuple(
        _choose_permutation_placement_cached(
            plan,
            tuple(sorted(
                (str(endpoint_id), f"{peer[0]}:{int(peer[1])}")
                for endpoint_id, peer in source_endpoint_peers.items()
            )),
        )
        for plan in plans
    )

    destination_tensors: Dict[ShardTensorKeyV1, torch.Tensor] = {}
    target_by_id = {endpoint.endpoint_id: endpoint for endpoint in target_endpoints}
    for plan in plans:
        for scatter in plan.scatters:
            endpoint = target_by_id[scatter.target.endpoint_id]
            sub = scatter.atom.sub_labels
            key = ShardTensorKeyV1(endpoint.endpoint_id, sub)
            if key in destination_tensors:
                continue
            tensors = receiver_tensor_map.get((sub, slot_id, FULL_SLICE_KEY))
            rank = endpoint.rank_by_sub.get(sub)
            if tensors is None or rank is None or rank >= len(tensors):
                raise RuntimeError(
                    f"missing target tensor endpoint={endpoint.endpoint_id}, "
                    f"sub={sub}, slot={slot_id}"
                )
            destination_tensors[key] = tensors[rank]

    if not destination_tensors:
        raise RuntimeError("remote reshard has no destination tensors")

    # Preflight source endpoint/rank coverage and lay out each typed group in
    # the byte arena before acquiring capacity.  This keeps every validation
    # failure before reserve and makes the post-reserve section view-only.
    group_specs = []
    total_bytes = 0
    for plan in plans:
        selected_ids = {choice.selected for choice in plan.replica_choices}
        used_source_keys = tuple(sorted({
            ShardTensorKeyV1(
                gather.source.endpoint_id, gather.atom.sub_labels)
            for gather in plan.gathers
        }))
        for key in used_source_keys:
            endpoint = source_by_id.get(key.endpoint_id)
            if endpoint is None:
                raise RuntimeError(
                    f"unknown selected source endpoint={key.endpoint_id}"
                )
            if endpoint.rank_by_sub.get(key.sub_labels) is None:
                raise RuntimeError(
                    f"source layout {endpoint.endpoint_id} lacks "
                    f"sub={key.sub_labels}"
                )
        element_size, remainder = divmod(
            plan.canonical_nbytes, plan.canonical_numel)
        if remainder or element_size <= 0:
            raise RuntimeError(
                "remote reshard canonical byte/element count is inconsistent"
            )
        aligned_offset = (
            (total_bytes + element_size - 1) // element_size * element_size
        )
        native_offset = aligned_offset
        canonical_offset = native_offset + plan.canonical_nbytes
        total_bytes = canonical_offset + plan.canonical_nbytes
        group_specs.append((
            plan,
            selected_ids,
            used_source_keys,
            element_size,
            native_offset,
            canonical_offset,
        ))

    staging_device = next(iter(destination_tensors.values())).device
    lease = staging_pool.reserve(
        total_bytes,
        device=staging_device,
        timeout=timeout,
    )

    try:
        source_tensors: Dict[ShardTensorKeyV1, torch.Tensor] = {}
        wire_entries: List[StagingWireEntry] = []
        canonical_buffers: List[torch.Tensor] = []
        for (
            plan,
            selected_ids,
            used_source_keys,
            element_size,
            native_offset,
            canonical_offset,
        ) in group_specs:
            dtype = plan.canonical_components[0].codec.torch_dtype
            native_flat = lease.buffer.narrow(
                0, native_offset, plan.canonical_nbytes).view(dtype)
            canonical_buffer = lease.buffer.narrow(
                0, canonical_offset, plan.canonical_nbytes).view(dtype)
            canonical_buffers.append(canonical_buffer)
            element_offset = 0
            for key in used_source_keys:
                if key.endpoint_id not in selected_ids:
                    continue
                endpoint = source_by_id[key.endpoint_id]
                codec = CodecDescriptorV1.l1_from_layout_meta(endpoint.layout)
                tensor = native_flat.narrow(
                    0, element_offset, codec.numel).reshape(codec.physical_shape)
                source_tensors[key] = tensor
                rank = endpoint.rank_by_sub[key.sub_labels]
                wire_entries.append(StagingWireEntry(
                    wire_key=_wire_key(endpoint.endpoint_id, key.sub_labels),
                    provider_key=(key.sub_labels, FULL_SLICE_KEY, rank),
                    endpoint_id=endpoint.endpoint_id,
                    sub_labels=key.sub_labels,
                    peer=endpoint.peer,
                    source_layout_id=endpoint.lid,
                    address=(lease.address + native_offset
                             + element_offset * element_size),
                    nbytes=codec.nbytes,
                    codec=codec.to_wire(),
                ))
                element_offset += codec.numel
            if element_offset != plan.canonical_numel:
                raise RuntimeError(
                    f"remote reshard native staging coverage={element_offset} "
                    f"!= canonical={plan.canonical_numel}"
                )
        return RemoteReshardRuntime(
            page_id=int(page_id),
            plans=plans,
            preferred_placement_decisions=preferred_placement_decisions,
            lease=lease,
            source_tensors=source_tensors,
            destination_tensors=destination_tensors,
            canonical_buffers=tuple(canonical_buffers),
            wire_entries=tuple(wire_entries),
            _pool=staging_pool,
        )
    except BaseException:
        # No RDMA/CUDA operation has been issued during binding.  Every failure
        # after reserve is therefore a definite pre-launch failure and the fixed
        # chunks are safe to return immediately.
        staging_pool.release(lease)
        raise


__all__ = [
    "SourceLayoutEndpoint",
    "TargetLayoutEndpoint",
    "StagingWireEntry",
    "SenderSourceBindingV1",
    "SenderReshardGroupV1",
    "SenderReshardRequestV1",
    "SenderDestinationEntry",
    "SenderReshardRequesterPlan",
    "SenderTransformRuntime",
    "SenderTransformCompletionUnknown",
    "ReshardBatchPreparationError",
    "RemoteReshardRuntime",
    "source_layout_endpoints",
    "target_layout_endpoints",
    "build_remote_reshard_plans",
    "remote_reshard_plan_cache_info",
    "remote_reshard_placement_cache_info",
    "clear_remote_reshard_plan_cache",
    "build_sender_reshard_requester_plan",
    "bind_sender_transform_runtime",
    "launch_sender_permute_batch",
    "launch_receiver_permute_batch",
    "bind_remote_reshard_runtime",
]
