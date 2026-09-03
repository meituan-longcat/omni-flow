#!/usr/bin/env python3
"""Pressure the production REMOTE_COPY_TO TP reshard paths locally.

This benchmark deliberately exercises the production semantic planner,
admission-time runtime binding, fixed staging allocator and permutation
executor.  It does not emulate slots or keep a physical tensor in its executor
queue: a submitted job contains only its operation/page id and resolves all
target tensors and staging capacity after a worker admits it.

The default transport drives the complete two-phase requester/provider path,
including placement selection and provider-side sender permutation.  Its DMA
operation is an explicitly reported CPU loopback memcpy, not real RDMA.  The
optional runtime-only transport can run on CUDA to pressure the fixed staging
allocator and receiver permutation executor without the RPC lifecycle.
"""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import itertools
import json
import math
import random
import statistics
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, Mapping, MutableMapping, Optional, Sequence

import torch

from omni_flow.data_flow.global_params_memory_pool.layout_meta import LayoutMeta
from omni_flow.data_flow.global_params_memory_pool.memory_pool import (
    GlobalParamsPoolMixin,
)
from omni_flow.data_flow.global_params_memory_pool.paged_memory import (
    PAGE_MEMORY_DEFAULT_KEY,
)
from omni_flow.data_flow.global_params_memory_pool.remote_copy_admission import (
    RemoteCopyAdmissionRegistry,
)
from omni_flow.data_flow.global_params_memory_pool.remote_reshard import (
    CodecDescriptorV1,
    ShardTensorKeyV1,
)
from omni_flow.data_flow.global_params_memory_pool.remote_reshard_runtime import (
    FULL_SLICE_KEY,
    SourceLayoutEndpoint,
    TargetLayoutEndpoint,
    bind_remote_reshard_runtime,
    source_layout_endpoints,
    target_layout_endpoints,
)
from omni_flow.data_flow.global_params_memory_pool.remote_staging_buffer import (
    RemoteStagingBufferPool,
)
from omni_flow.data_flow.global_params_memory_pool.transfer_scheduler import (
    TransferKey,
    TransferKind,
    TransferReason,
    TransferScheduler,
    TransferState,
    TransferTask,
)


CASE_NAMES = (
    "tp1_to_1",
    "tp1_to_2",
    "tp2_to_1",
    "tp2_reorder",
    "tp2_to_4",
    "tp4_to_2",
)
SCHEMA_VERSION = 1
BENCHMARK_NAME = "remote_copy_to_tp_stress"
RUNTIME_TRANSPORT = "loopback_staging_copy"
FULL_TRANSPORT = "full_two_phase_loopback"
TRANSPORT_NAMES = (FULL_TRANSPORT, RUNTIME_TRANSPORT)
REMOTE_LANE = "remote-tp-stress:remote-copy"


@dataclass(frozen=True)
class BenchmarkConfig:
    iterations: int = 100
    concurrency: int = 8
    device: str = "cpu"
    transport: str = FULL_TRANSPORT
    cases: tuple[str, ...] = CASE_NAMES
    staging_bytes: int = 64 * 1024 * 1024
    chunk_bytes: int = 1024 * 1024
    reserve_timeout_s: float = 10.0
    wave_interval_ms: float = 5.0
    page_size: int = 32
    head_dim: int = 16
    seed: int = 20260815

    def validate(self) -> None:
        if self.iterations <= 0:
            raise ValueError("iterations must be positive")
        if self.concurrency <= 0:
            raise ValueError("concurrency must be positive")
        unknown = sorted(set(self.cases) - set(CASE_NAMES))
        if unknown:
            raise ValueError(
                f"unknown cases={unknown}; supported={list(CASE_NAMES)}"
            )
        if not self.cases:
            raise ValueError("at least one case is required")
        if self.transport not in TRANSPORT_NAMES:
            raise ValueError(
                f"transport must be one of {list(TRANSPORT_NAMES)}"
            )
        if self.staging_bytes <= 0 or self.chunk_bytes <= 0:
            raise ValueError("staging-bytes and chunk-bytes must be positive")
        if self.staging_bytes < self.chunk_bytes:
            raise ValueError("staging-bytes must contain at least one chunk")
        if self.reserve_timeout_s < 0:
            raise ValueError("reserve-timeout-s must be non-negative")
        if self.wave_interval_ms < 0:
            raise ValueError("wave-interval-ms must be non-negative")
        if self.page_size <= 0 or self.head_dim <= 0:
            raise ValueError("page-size and head-dim must be positive")


@dataclass(frozen=True)
class _CaseSpec:
    name: str
    source_layouts: tuple[LayoutMeta, ...]
    target_layouts: tuple[LayoutMeta, ...]
    source_tp: int
    target_tp: int


class _InflightCounter:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active = 0
        self.maximum = 0
        self.maximum_leased_chunks = 0

    def enter(self) -> None:
        with self._lock:
            self._active += 1
            self.maximum = max(self.maximum, self._active)

    def leave(self) -> None:
        with self._lock:
            self._active -= 1
            if self._active < 0:
                raise RuntimeError("negative benchmark in-flight count")

    def observe_leased_chunks(self, value: int) -> None:
        with self._lock:
            self.maximum_leased_chunks = max(
                self.maximum_leased_chunks, int(value)
            )


class _FullProviderSlots:
    """Minimal provider storage using the real REMOTE_COPY_TO scheduler path."""

    def __init__(
        self,
        source_layouts: Sequence[LayoutMeta],
        *,
        concurrency: int,
        wave_interval_ms: float,
    ) -> None:
        self._transfer_scheduler = TransferScheduler(
            worker_counts={"remote-tp-full:remote": concurrency},
            batch_windows={
                TransferKind.REMOTE_COPY_TO: wave_interval_ms / 1000.0,
            },
            thread_name_prefix="remote-tp-full-provider",
        )
        ranks_by_sub: MutableMapping[tuple[str, ...], int] = defaultdict(int)
        self.source_map: Dict[tuple, torch.Tensor] = {}
        for layout in source_layouts:
            for sub in _sub_labels(layout):
                rank = ranks_by_sub[sub]
                ranks_by_sub[sub] += 1
                self.source_map[(sub, FULL_SLICE_KEY, rank)] = _physical_tensor(
                    layout, sub, 0, device="cpu"
                )
        self._lock = threading.Lock()
        self._next_task = 0
        self.pinned: set[str] = set()
        self.search_calls = 0
        self.free_calls = 0
        self.logical_queue_violations = 0

    @staticmethod
    def _contains_physical_resource(value) -> bool:
        if isinstance(value, torch.Tensor):
            return True
        if isinstance(value, Mapping):
            for key, item in value.items():
                normalized = str(key).lower()
                if normalized in {
                    "address", "addresses", "data_ptr", "slot", "slots",
                    "source_tensor", "source_tensors", "staging_lease",
                }:
                    return True
                if _FullProviderSlots._contains_physical_resource(item):
                    return True
            return False
        if isinstance(value, (tuple, list, set)):
            return any(
                _FullProviderSlots._contains_physical_resource(item)
                for item in value
            )
        return False

    def search_for_transfer(self, search_info):
        with self._lock:
            self.search_calls += 1
            if (
                not threading.current_thread().name.startswith(
                    "remote-tp-full-provider"
                )
                or self._contains_physical_resource(search_info)
            ):
                self.logical_queue_violations += 1
            self._next_task += 1
            task_id = f"full-provider-{self._next_task}"
            self.pinned.add(task_id)
        pages = {}
        for page_id, info in search_info.items():
            keys = tuple(info.get("data_keys", ()))
            page = {
                key: self.source_map[key]
                for key in keys if key in self.source_map
            }
            if len(page) == len(keys):
                pages[int(page_id)] = page
        return pages, {"l1": [0]}, task_id

    def free_for_transfer(self, level_slots, task_id=None):
        del level_slots
        with self._lock:
            self.pinned.remove(task_id)
            self.free_calls += 1

    def close(self) -> None:
        self._transfer_scheduler.shutdown(wait=True)


class _FullRdmaEngine:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.calls = 0
        self.transferred_bytes = 0
        self.staging_pools: Dict[str, RemoteStagingBufferPool] = {}
        self.peak_leased_chunks: Dict[str, int] = defaultdict(int)

    def batch_transfer_sync(
        self, *, session_id, buffers, peer_buffer_addresses, lengths,
    ):
        del session_id
        for source, destination, length in zip(
            buffers, peer_buffer_addresses, lengths
        ):
            ctypes.memmove(int(destination), int(source), int(length))
        with self._lock:
            self.calls += 1
            self.transferred_bytes += sum(int(length) for length in lengths)
            for name, pool in self.staging_pools.items():
                snapshot = _device_snapshot(pool, "cpu")
                self.peak_leased_chunks[name] = max(
                    self.peak_leased_chunks[name],
                    int(snapshot["leased_chunks"]),
                )
        return 0


class _FullRequesterEngine:
    @staticmethod
    def get_session_id():
        return "remote-tp-full-loopback"


class _FullMeta:
    def __init__(
        self,
        source_lid: str,
        source_layouts: Sequence[LayoutMeta],
        target_lid: str,
        target_layouts: Sequence[LayoutMeta],
        provider_address: str,
    ) -> None:
        self.source_lid = source_lid
        self.target_lid = target_lid
        self.layouts = {
            source_lid: list(source_layouts),
            target_lid: list(target_layouts),
        }
        self.provider_address = provider_address
        self._lock = threading.Lock()
        self.release_calls = 0

    def get_layout(self, *, param_name, layout_id):
        del param_name
        return self.layouts.get(layout_id)

    def get_page_providers(
        self, *, param_name, page_ids, acquire_lock, layout_ids,
    ):
        del param_name
        if acquire_lock is not True or list(layout_ids) != [self.target_lid]:
            raise RuntimeError("invalid full-loopback provider lookup")
        return {
            int(page_id): {
                "locked_provs": [
                    (self.source_lid, self.provider_address)
                ],
            }
            for page_id in page_ids
        }

    def release_page_provider_lock(self, *, param_name, page_providers):
        del param_name, page_providers
        with self._lock:
            self.release_calls += 1


class _FullLoopbackHttp:
    def __init__(self, provider) -> None:
        self.provider = provider
        self.loop = None
        self._lock = threading.Lock()
        self.transfer_modes: list[str] = []

    async def send_request(self, **kwargs):
        await asyncio.sleep(0)
        request = kwargs["json_data"]
        method = request["method"]
        params = request["params"]
        if method == "prepare_batch_copy":
            result = GlobalParamsPoolMixin.prepare_batch_copy(
                self.provider,
                request["role_name"],
                request["instance_id"],
                **params,
            )
        elif method == "batch_copy":
            modes = [
                str(info.get("transfer_mode", "direct"))
                for info in params["page_info_map"].values()
            ]
            with self._lock:
                self.transfer_modes.extend(modes)
            result = GlobalParamsPoolMixin.batch_copy(
                self.provider,
                request["role_name"],
                request["instance_id"],
                **params,
            )
        else:
            raise RuntimeError(f"unexpected full-loopback method={method}")
        return {"result": {"success": True, "result": result}}


def _layout(
    heads: Iterable[str],
    *,
    sub_axes: Sequence[Sequence[str]],
    device: str,
    page_size: int,
    head_dim: int,
) -> LayoutMeta:
    return LayoutMeta(
        sub_names_list=[list(axis) for axis in sub_axes],
        page_size=page_size,
        mid_shape=(2,),
        slice_names_list=[list(heads)],
        post_shape=(head_dim,),
        dtype=torch.float32,
        first_n_token_for_dummy_output=0,
        sliding_window_size=-1,
        device=device,
    )


def _case_specs(config: BenchmarkConfig, device: str) -> Dict[str, _CaseSpec]:
    src_sub = (("value", "key"), ("layer1", "layer0"))
    dst_sub = (("key", "value"), ("layer0", "layer1"))

    def layout(heads: Sequence[str], sub_axes=src_sub) -> LayoutMeta:
        return _layout(
            heads,
            sub_axes=sub_axes,
            device=device,
            page_size=config.page_size,
            head_dim=config.head_dim,
        )

    full_source = (
        layout(("h6", "h2", "h0", "h4", "h7", "h3", "h1", "h5")),
    )
    full_target = (
        layout(("h6", "h2", "h0", "h4", "h7", "h3", "h1", "h5")),
    )
    split_source = (
        layout(("h7", "h3", "h1", "h5"), dst_sub),
        layout(("h6", "h2", "h0", "h4"), src_sub),
    )
    split_target = (
        layout(("h7", "h3", "h1", "h5"), dst_sub),
        layout(("h6", "h2", "h0", "h4"), src_sub),
    )
    reordered_target = (
        layout(("h4", "h0", "h2", "h6"), dst_sub),
        layout(("h5", "h1", "h3", "h7"), src_sub),
    )
    split_four_source = (
        layout(("h7", "h3"), dst_sub),
        layout(("h1", "h5"), src_sub),
        layout(("h6", "h2"), dst_sub),
        layout(("h0", "h4"), src_sub),
    )
    split_four_target = (
        layout(("h4", "h0"), dst_sub),
        layout(("h5", "h1"), src_sub),
        layout(("h2", "h6"), dst_sub),
        layout(("h3", "h7"), src_sub),
    )
    return {
        "tp1_to_1": _CaseSpec(
            "tp1_to_1", full_source, full_target, 1, 1
        ),
        "tp1_to_2": _CaseSpec(
            "tp1_to_2", full_source, split_target, 1, 2
        ),
        "tp2_to_1": _CaseSpec(
            "tp2_to_1", split_source, full_target, 2, 1
        ),
        "tp2_reorder": _CaseSpec(
            "tp2_reorder", split_source, reordered_target, 2, 2
        ),
        "tp2_to_4": _CaseSpec(
            "tp2_to_4", split_source, split_four_target, 2, 4
        ),
        "tp4_to_2": _CaseSpec(
            "tp4_to_2", split_four_source, reordered_target, 4, 2
        ),
    }


def _normalize_device(requested: str) -> str:
    requested = str(requested).strip().lower()
    if requested == "auto":
        requested = "cuda:0" if torch.cuda.is_available() else "cpu"
    elif requested == "cuda":
        requested = "cuda:0"
    device = torch.device(requested)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA was requested but torch.cuda.is_available() is false")
        index = 0 if device.index is None else device.index
        if index < 0 or index >= torch.cuda.device_count():
            raise ValueError(
                f"CUDA device index {index} is unavailable; "
                f"device_count={torch.cuda.device_count()}"
            )
        return f"cuda:{index}"
    if device.type != "cpu":
        raise ValueError(f"unsupported benchmark device: {device}")
    return "cpu"


def _source_endpoints(
    layouts: Sequence[LayoutMeta],
) -> tuple[SourceLayoutEndpoint, ...]:
    lid = LayoutMeta.compute_group_layout_id(list(layouts))
    return source_layout_endpoints(
        [(lid, "127.0.0.1:18000")],
        {lid: tuple(layouts)},
    )


def _sub_labels(layout: LayoutMeta) -> tuple[tuple[str, ...], ...]:
    return tuple(
        tuple(str(label) for label in labels)
        for labels in itertools.product(*layout.sub_names_list)
    )


def _semantic_offset(
    operation_id: int,
    sub_labels: tuple[str, ...],
    head_label: str,
) -> float:
    # Keep all generated values exactly representable by float32 while still
    # changing the payload between operations (which exposes stale reuse).
    operation_part = (int(operation_id) % 997) * 8192
    sub_part = sum(
        (index + 1) * sum(ord(char) for char in label)
        for index, label in enumerate(sub_labels)
    ) % 1024
    head_part = int(str(head_label).removeprefix("h")) * 128
    return float(operation_part + sub_part + head_part)


def _semantic_block(
    layout: LayoutMeta,
    sub_labels: tuple[str, ...],
    head_label: str,
    operation_id: int,
    *,
    device: str,
) -> torch.Tensor:
    shape = (layout.page_size, *layout.mid_shape, *layout.post_shape)
    numel = math.prod(shape)
    return torch.arange(
        numel,
        dtype=CodecDescriptorV1.l1_from_layout_meta(layout).torch_dtype,
        device=torch.device(device),
    ).reshape(shape).add_(
        _semantic_offset(operation_id, sub_labels, head_label)
    )


def _physical_tensor(
    layout: LayoutMeta,
    sub_labels: tuple[str, ...],
    operation_id: int,
    *,
    device: str,
    empty: bool = False,
) -> torch.Tensor:
    codec = CodecDescriptorV1.l1_from_layout_meta(layout)
    tensor = torch.empty(
        codec.physical_shape,
        dtype=codec.torch_dtype,
        device=torch.device(device),
    )
    if empty:
        tensor.fill_(float("nan"))
        return tensor
    if len(layout.slice_names_list) != 1:
        raise RuntimeError("stress runner currently expects one slice-name axis")
    for index, head_label in enumerate(layout.slice_names_list[0]):
        atom_index = (
            (slice(None),)
            + (slice(None),) * len(layout.mid_shape)
            + (index,)
            + (slice(None),) * len(layout.post_shape)
        )
        tensor[atom_index].copy_(
            _semantic_block(
                layout,
                sub_labels,
                str(head_label),
                operation_id,
                device=device,
            )
        )
    return tensor


def _target_binding(
    layouts: Sequence[LayoutMeta],
    *,
    operation_id: int,
    slot_id: int,
    device: str,
) -> tuple[
    tuple[TargetLayoutEndpoint, ...],
    MutableMapping[tuple, list[torch.Tensor]],
    Mapping[ShardTensorKeyV1, torch.Tensor],
]:
    endpoints = target_layout_endpoints(layouts)
    receiver_map: MutableMapping[tuple, list[torch.Tensor]] = defaultdict(list)
    tensors: Dict[ShardTensorKeyV1, torch.Tensor] = {}
    for endpoint, layout in zip(endpoints, layouts):
        for sub in _sub_labels(layout):
            tensor = _physical_tensor(
                layout, sub, operation_id, device=device, empty=True
            )
            key = (sub, slot_id, FULL_SLICE_KEY)
            expected_rank = len(receiver_map[key])
            if endpoint.rank_by_sub[sub] != expected_rank:
                raise RuntimeError(
                    f"target rank mismatch endpoint={endpoint.endpoint_id}, "
                    f"sub={sub}, expected={expected_rank}, "
                    f"actual={endpoint.rank_by_sub[sub]}"
                )
            receiver_map[key].append(tensor)
            tensors[ShardTensorKeyV1(endpoint.endpoint_id, sub)] = tensor
    return endpoints, receiver_map, tensors


def _simulate_provider_rdma(
    runtime,
    source_endpoints: Sequence[SourceLayoutEndpoint],
    *,
    operation_id: int,
    device: str,
) -> None:
    endpoint_by_id = {
        endpoint.endpoint_id: endpoint for endpoint in source_endpoints
    }
    if not runtime.wire_entries:
        raise RuntimeError("remote runtime exposed no provider wire entries")
    for entry in runtime.wire_entries:
        endpoint = endpoint_by_id[entry.endpoint_id]
        key = ShardTensorKeyV1(entry.endpoint_id, entry.sub_labels)
        staging_tensor = runtime.source_tensors[key]
        if entry.address != staging_tensor.data_ptr():
            raise RuntimeError("wire address does not identify its staging tensor")
        if entry.nbytes != staging_tensor.nbytes:
            raise RuntimeError("wire byte count differs from its staging tensor")
        staging_tensor.copy_(
            _physical_tensor(
                endpoint.layout,
                tuple(entry.sub_labels),
                operation_id,
                device=device,
            )
        )


def _validate_targets(
    target_endpoints: Sequence[TargetLayoutEndpoint],
    tensors: Mapping[ShardTensorKeyV1, torch.Tensor],
    *,
    operation_id: int,
    device: str,
) -> int:
    checks = 0
    for endpoint in target_endpoints:
        layout = endpoint.layout
        for sub in _sub_labels(layout):
            tensor = tensors[ShardTensorKeyV1(endpoint.endpoint_id, sub)]
            for index, head_label in enumerate(layout.slice_names_list[0]):
                atom_index = (
                    (slice(None),)
                    + (slice(None),) * len(layout.mid_shape)
                    + (index,)
                    + (slice(None),) * len(layout.post_shape)
                )
                expected = _semantic_block(
                    layout,
                    sub,
                    str(head_label),
                    operation_id,
                    device=device,
                )
                torch.testing.assert_close(tensor[atom_index], expected)
                checks += 1
    return checks


def _percentile(values: Sequence[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(0, math.ceil(percentile * len(ordered)) - 1)
    return float(ordered[min(rank, len(ordered) - 1)])


def _latency_summary(values_ms: Sequence[float]) -> Dict[str, float]:
    if not values_ms:
        return {key: 0.0 for key in ("avg", "p50", "p95", "p99", "max")}
    return {
        "avg": float(statistics.fmean(values_ms)),
        "p50": _percentile(values_ms, 0.50),
        "p95": _percentile(values_ms, 0.95),
        "p99": _percentile(values_ms, 0.99),
        "max": float(max(values_ms)),
    }


def _device_snapshot(pool: RemoteStagingBufferPool, device: str) -> Dict[str, int]:
    return dict(pool.snapshot()["devices"][device])


def _run_case(
    spec: _CaseSpec,
    config: BenchmarkConfig,
    device: str,
) -> Dict[str, object]:
    pool = RemoteStagingBufferPool(
        total_bytes=config.staging_bytes,
        chunk_bytes=config.chunk_bytes,
        devices=[device],
    )
    before = _device_snapshot(pool, device)
    source = _source_endpoints(spec.source_layouts)
    counter = _InflightCounter()
    latencies_ms: list[float] = []
    transferred_bytes = 0
    errors: list[Dict[str, object]] = []
    correctness_checks = 0
    physical_bind_count = 0
    bind_count_lock = threading.Lock()
    thread_prefix = f"remote-tp-stress-{spec.name}-{time.monotonic_ns()}"
    scheduler = TransferScheduler(
        worker_counts={REMOTE_LANE: config.concurrency},
        batch_windows={
            TransferKind.REMOTE_COPY_TO: config.wave_interval_ms / 1000.0,
        },
        thread_name_prefix=thread_prefix,
        autostart=False,
    )

    def operation(operation_id: int, context=None) -> tuple[float, int, int]:
        nonlocal physical_bind_count
        started = time.perf_counter()
        counter.enter()
        runtime = None
        rdma_started = False
        try:
            # Queue payload is operation_id only.  Target tensors, physical
            # slot binding and staging ownership all start after admission.
            if context is not None:
                context.transition(TransferState.PLANNING)
            with bind_count_lock:
                physical_bind_count += 1
            slot_id = operation_id
            target, receiver_map, target_tensors = _target_binding(
                spec.target_layouts,
                operation_id=operation_id,
                slot_id=slot_id,
                device=device,
            )
            runtime = bind_remote_reshard_runtime(
                page_id=operation_id,
                slot_id=slot_id,
                source_endpoints=source,
                target_endpoints=target,
                receiver_tensor_map=receiver_map,
                staging_pool=pool,
                timeout=config.reserve_timeout_s,
            )
            if context is not None:
                context.transition(TransferState.RESERVED)
            counter.observe_leased_chunks(
                _device_snapshot(pool, device)["leased_chunks"]
            )
            actual_degrees = {
                (plan.source_tp_degree, plan.target_tp_degree)
                for plan in runtime.plans
            }
            expected_degrees = {(spec.source_tp, spec.target_tp)}
            if actual_degrees != expected_degrees:
                raise RuntimeError(
                    f"TP degree mismatch actual={actual_degrees}, "
                    f"expected={expected_degrees}"
                )
            if context is not None:
                context.transition(TransferState.COPYING)
            runtime.mark_rdma_started()
            rdma_started = True
            _simulate_provider_rdma(
                runtime,
                source,
                operation_id=operation_id,
                device=device,
            )
            wire_bytes = sum(entry.nbytes for entry in runtime.wire_entries)
            if context is not None:
                context.transition(TransferState.FENCING)
            runtime.finish_and_permute()
            if context is not None:
                context.transition(TransferState.VALIDATING)
            checks = _validate_targets(
                target,
                target_tensors,
                operation_id=operation_id,
                device=device,
            )
            if context is not None:
                context.transition(TransferState.COMMITTING)
                context.transition(TransferState.COMMITTED)
            return (
                (time.perf_counter() - started) * 1000.0,
                checks,
                wire_bytes,
            )
        except BaseException:
            if runtime is not None:
                try:
                    if rdma_started:
                        runtime.quarantine_unknown_rdma(
                            "stress operation failed after simulated RDMA launch"
                        )
                    else:
                        runtime.rollback_before_rdma()
                except RuntimeError:
                    # finish_and_permute quarantines and terminalizes an
                    # unknown CUDA completion before re-raising.
                    pass
            raise
        finally:
            counter.leave()

    rng = random.Random(config.seed + sum(ord(char) for char in spec.name))
    operation_ids = list(range(config.iterations))
    rng.shuffle(operation_ids)
    futures = []
    queued_snapshot: Dict[str, object] = {}
    zero_pre_admission_resources = False
    case_started = time.perf_counter()
    try:
        for operation_id in operation_ids:
            # The queued TransferTask contains semantic page/schema metadata
            # only.  No target tensor, slot, address or staging lease exists
            # until its REMOTE_COPY_TO worker invokes operation().
            task = TransferTask(
                key=TransferKey(
                    page_id=operation_id,
                    src_tier="l1",
                    dst_tier="remote",
                    resource_lane=REMOTE_LANE,
                    namespace="remote-tp-stress",
                    name=spec.name,
                ),
                kind=TransferKind.REMOTE_COPY_TO,
                reason=TransferReason.DEMAND,
                execute=lambda context, page_id=operation_id: operation(
                    page_id, context
                ),
                deduplicate=False,
                metadata={
                    "page_ids": (operation_id,),
                    "source_schema": tuple(
                        layout.layout_id for layout in spec.source_layouts
                    ),
                    "target_schema": tuple(
                        layout.layout_id for layout in spec.target_layouts
                    ),
                },
            )
            futures.append((operation_id, scheduler.submit(task)))

        queued_snapshot = scheduler.snapshot()
        queued_pool_snapshot = _device_snapshot(pool, device)
        zero_pre_admission_resources = (
            physical_bind_count == 0
            and queued_pool_snapshot["leased_chunks"] == 0
            and queued_pool_snapshot["quarantined_chunks"] == 0
        )
        if not zero_pre_admission_resources:
            raise RuntimeError(
                "REMOTE_COPY_TO queue acquired physical resources before admission"
            )

        scheduler.start()
        for operation_id, future in futures:
            try:
                latency_ms, checks, copied_bytes = future.result()
                latencies_ms.append(latency_ms)
                correctness_checks += checks
                transferred_bytes += copied_bytes
            except BaseException as exc:
                errors.append({
                    "operation_id": operation_id,
                    "type": type(exc).__name__,
                    "message": str(exc),
                })
    finally:
        elapsed_s = time.perf_counter() - case_started
        scheduler.shutdown(wait=True)
        scheduler_after = scheduler.snapshot()
        live_workers = sum(
            thread.name.startswith(thread_prefix) and thread.is_alive()
            for thread in threading.enumerate()
        )
        after = _device_snapshot(pool, device)
        pool.close()

    successes = len(latencies_ms)
    failures = len(errors)
    lease_leaks = int(after["leased_chunks"] + after["quarantined_chunks"])
    return {
        "name": spec.name,
        "source_tp": spec.source_tp,
        "target_tp": spec.target_tp,
        "operations": config.iterations,
        "successes": successes,
        "failures": failures,
        "elapsed_s": elapsed_s,
        "throughput_ops_s": successes / elapsed_s if elapsed_s > 0 else 0.0,
        "transferred_bytes": transferred_bytes,
        "throughput_bytes_s": (
            transferred_bytes / elapsed_s if elapsed_s > 0 else 0.0
        ),
        "latency_ms": _latency_summary(latencies_ms),
        "max_inflight": counter.maximum,
        "peak_staging_leased_chunks": counter.maximum_leased_chunks,
        "correctness_checks": correctness_checks,
        "lease_leaks": lease_leaks,
        "zero_pre_admission_physical_resources": zero_pre_admission_resources,
        "admission": {
            "submitted": config.iterations,
            "admitted": physical_bind_count,
            "completed": successes + failures,
            "queued_without_physical_resources": (
                zero_pre_admission_resources
            ),
        },
        "scheduler": {
            "queued_before_start": queued_snapshot,
            "after_shutdown": scheduler_after,
            "live_workers_after_shutdown": live_workers,
        },
        "staging_before": before,
        "staging_after": after,
        "errors": errors[:20],
    }


def _run_full_two_phase_case(
    spec: _CaseSpec,
    config: BenchmarkConfig,
) -> Dict[str, object]:
    """Run the actual requester→admission→provider-transform→DMA lifecycle."""

    name = "remote-tp-full"
    source_lid = LayoutMeta.compute_group_layout_id(list(spec.source_layouts))
    target_lid = LayoutMeta.compute_group_layout_id(list(spec.target_layouts))
    provider_slots = _FullProviderSlots(
        spec.source_layouts,
        concurrency=config.concurrency,
        wave_interval_ms=config.wave_interval_ms,
    )
    provider_engine = _FullRdmaEngine()
    provider_pool = RemoteStagingBufferPool(
        total_bytes=config.staging_bytes,
        chunk_bytes=config.chunk_bytes,
        devices=["cpu"],
    )
    provider = object.__new__(GlobalParamsPoolMixin)
    provider.ip = "127.0.0.1"
    provider.port = 18000
    provider.local_paged_mem_pool_lock = threading.Lock()
    provider.local_paged_mem_pool_dict = {name: provider_slots}
    provider._remote_copy_admissions = RemoteCopyAdmissionRegistry()
    provider.transfer_engine = provider_engine
    provider.remote_staging_pool = provider_pool
    provider.remote_staging_timeout_s = config.reserve_timeout_s

    requester_pool = RemoteStagingBufferPool(
        total_bytes=config.staging_bytes,
        chunk_bytes=config.chunk_bytes,
        devices=["cpu"],
    )
    requester = object.__new__(GlobalParamsPoolMixin)
    requester.global_params_meta_manager = _FullMeta(
        source_lid,
        spec.source_layouts,
        target_lid,
        spec.target_layouts,
        "127.0.0.1:18000",
    )
    requester.transfer_engine = _FullRequesterEngine()
    requester.ip = "127.0.0.2"
    requester.port = 18001
    requester.role_name = "remote-tp-full-requester"
    requester.remote_staging_pool = requester_pool
    requester.remote_staging_timeout_s = config.reserve_timeout_s
    requester.remote_copy_timeout_s = max(10.0, config.reserve_timeout_s)
    requester.http_server = _FullLoopbackHttp(provider)
    provider_engine.staging_pools = {
        "requester": requester_pool,
        "provider": provider_pool,
    }

    before_requester = _device_snapshot(requester_pool, "cpu")
    before_provider = _device_snapshot(provider_pool, "cpu")
    counter = _InflightCounter()
    latencies_ms: list[float] = []
    correctness_checks = 0
    errors: list[Dict[str, object]] = []

    def operation(operation_id: int) -> tuple[float, int]:
        started = time.perf_counter()
        counter.enter()
        try:
            page_id = operation_id + 1000
            slot_id = operation_id + 2000
            _target, receiver_map, target_tensors = _target_binding(
                spec.target_layouts,
                operation_id=0,
                slot_id=slot_id,
                device="cpu",
            )
            matched, callback = (
                GlobalParamsPoolMixin._global_params_search_and_copy(
                    requester,
                    [page_id],
                    [slot_id],
                    name,
                    None,
                    dict(receiver_map),
                    layout_ids=[target_lid],
                    sub_names_list=None,
                )
            )
            if matched != [page_id]:
                raise RuntimeError(
                    f"full two-phase prepare missed page={page_id}: {matched}"
                )
            callback(None)
            if matched != [page_id]:
                raise RuntimeError(
                    "full two-phase completion failed "
                    f"known={callback._omni_flow_known_failed_page_ids}, "
                    f"unknown={callback._omni_flow_unknown_page_ids}"
                )
            checks = _validate_targets(
                target_layout_endpoints(spec.target_layouts),
                target_tensors,
                operation_id=0,
                device="cpu",
            )
            return (time.perf_counter() - started) * 1000.0, checks
        finally:
            counter.leave()

    case_started = time.perf_counter()
    try:
        with ThreadPoolExecutor(
            max_workers=config.concurrency,
            thread_name_prefix=f"remote-tp-full-{spec.name}",
        ) as executor:
            future_to_id = {
                executor.submit(operation, operation_id): operation_id
                for operation_id in range(config.iterations)
            }
            for future in as_completed(future_to_id):
                operation_id = future_to_id[future]
                try:
                    latency, checks = future.result()
                    latencies_ms.append(latency)
                    correctness_checks += checks
                except BaseException as exc:
                    errors.append({
                        "operation_id": operation_id,
                        "type": type(exc).__name__,
                        "message": str(exc),
                    })
    finally:
        elapsed_s = time.perf_counter() - case_started
        provider_slots.close()
        after_requester = _device_snapshot(requester_pool, "cpu")
        after_provider = _device_snapshot(provider_pool, "cpu")
        registry_snapshot = provider._remote_copy_admissions.snapshot()
        provider_pin_leaks = len(provider_slots.pinned)
        provider_slot_balance = (
            provider_slots.search_calls - provider_slots.free_calls
        )
        provider_lock_balance = (
            config.iterations
            - requester.global_params_meta_manager.release_calls
        )
        logical_queue_violations = provider_slots.logical_queue_violations
        requester_pool.close()
        provider_pool.close()

    mode_to_placement = {
        "direct": "direct",
        "sender_reshard_v1": "sender",
        "reshard_v1": "receiver",
    }
    placement_counts: Dict[str, int] = defaultdict(int)
    for mode in requester.http_server.transfer_modes:
        placement_counts[mode_to_placement.get(mode, f"unknown:{mode}")] += 1
    successes = len(latencies_ms)
    failures = len(errors)
    staging_lease_leaks = sum(
        snapshot["leased_chunks"] + snapshot["quarantined_chunks"]
        for snapshot in (after_requester, after_provider)
    )
    scheduler_leaks = sum(
        thread.name.startswith("remote-tp-full-provider")
        and thread.is_alive()
        for thread in threading.enumerate()
    )
    admission_leaks = int(registry_snapshot["total"])
    lease_leaks = int(
        staging_lease_leaks
        + provider_pin_leaks
        + abs(provider_slot_balance)
        + admission_leaks
        + abs(provider_lock_balance)
    )
    zero_pre_admission_resources = logical_queue_violations == 0
    return {
        "name": spec.name,
        "source_tp": spec.source_tp,
        "target_tp": spec.target_tp,
        "operations": config.iterations,
        "successes": successes,
        "failures": failures,
        "elapsed_s": elapsed_s,
        "throughput_ops_s": successes / elapsed_s if elapsed_s > 0 else 0.0,
        "transferred_bytes": provider_engine.transferred_bytes,
        "throughput_bytes_s": (
            provider_engine.transferred_bytes / elapsed_s
            if elapsed_s > 0 else 0.0
        ),
        "latency_ms": _latency_summary(latencies_ms),
        "max_inflight": counter.maximum,
        "peak_staging_leased_chunks": dict(
            sorted(provider_engine.peak_leased_chunks.items())
        ),
        "correctness_checks": correctness_checks,
        "lease_leaks": lease_leaks,
        "placement_counts": dict(sorted(placement_counts.items())),
        "executed_placement": (
            next(iter(placement_counts)) if len(placement_counts) == 1
            else "mixed"
        ),
        "zero_pre_admission_physical_resources": zero_pre_admission_resources,
        "resource_cleanup": {
            "staging_lease_leaks": staging_lease_leaks,
            "provider_pin_leaks": provider_pin_leaks,
            "provider_slot_balance": provider_slot_balance,
            "admission_leaks": admission_leaks,
            "provider_lock_balance": provider_lock_balance,
        },
        "admission": {
            "submitted": config.iterations,
            "admitted": provider_slots.search_calls,
            "completed": provider_slots.free_calls,
            "queued_without_physical_resources": zero_pre_admission_resources,
            "logical_queue_violations": logical_queue_violations,
            "registry_after": registry_snapshot,
        },
        "scheduler": {
            "after_shutdown": provider_slots._transfer_scheduler.snapshot(),
            "live_workers_after_shutdown": scheduler_leaks,
        },
        "staging_before": {
            "requester": before_requester,
            "provider": before_provider,
        },
        "staging_after": {
            "requester": after_requester,
            "provider": after_provider,
        },
        "errors": errors[:20],
    }


def run_benchmark(config: BenchmarkConfig) -> Dict[str, object]:
    """Run selected TP cases and return a stable JSON-serializable summary."""

    config.validate()
    requested_device = str(config.device).strip().lower()
    if config.transport == FULL_TRANSPORT:
        if requested_device not in {"auto", "cpu"}:
            raise ValueError(
                f"transport={FULL_TRANSPORT} only supports device=cpu; "
                "use transport=loopback_staging_copy for CUDA runtime stress"
            )
        device = "cpu"
    else:
        device = _normalize_device(config.device)
    specs = _case_specs(config, device)
    started = time.perf_counter()
    if config.transport == FULL_TRANSPORT:
        cases = [
            _run_full_two_phase_case(specs[name], config)
            for name in config.cases
        ]
    else:
        cases = [_run_case(specs[name], config, device) for name in config.cases]
    elapsed_s = time.perf_counter() - started
    operations = sum(int(case["operations"]) for case in cases)
    successes = sum(int(case["successes"]) for case in cases)
    failures = sum(int(case["failures"]) for case in cases)
    lease_leaks = sum(int(case["lease_leaks"]) for case in cases)
    scheduler_leaks = sum(
        int(case["scheduler"]["live_workers_after_shutdown"])
        for case in cases
    )
    pre_admission_violations = sum(
        not bool(case["zero_pre_admission_physical_resources"])
        for case in cases
    )
    transferred_bytes = sum(int(case["transferred_bytes"]) for case in cases)
    status = (
        "passed"
        if failures == 0
        and lease_leaks == 0
        and scheduler_leaks == 0
        and pre_admission_violations == 0
        else "failed"
    )
    config_wire = asdict(config)
    config_wire["cases"] = list(config.cases)
    config_wire["device"] = device
    config_wire["requested_device"] = requested_device
    return {
        "schema_version": SCHEMA_VERSION,
        "benchmark": BENCHMARK_NAME,
        "transport": config.transport,
        "execution_device": device,
        "status": status,
        "config": config_wire,
        "cases": cases,
        "totals": {
            "operations": operations,
            "successes": successes,
            "failures": failures,
            "lease_leaks": lease_leaks,
            "scheduler_leaks": scheduler_leaks,
            "pre_admission_violations": pre_admission_violations,
            "transferred_bytes": transferred_bytes,
            "elapsed_s": elapsed_s,
            "throughput_ops_s": successes / elapsed_s if elapsed_s > 0 else 0.0,
            "throughput_bytes_s": (
                transferred_bytes / elapsed_s if elapsed_s > 0 else 0.0
            ),
        },
    }


def _parse_cases(value: str) -> tuple[str, ...]:
    values = tuple(item.strip() for item in str(value).split(",") if item.strip())
    unknown = sorted(set(values) - set(CASE_NAMES))
    if not values:
        raise argparse.ArgumentTypeError("at least one case is required")
    if unknown:
        raise argparse.ArgumentTypeError(
            f"unknown cases={unknown}; supported={list(CASE_NAMES)}"
        )
    # De-duplicate while preserving the requested execution order.
    return tuple(dict.fromkeys(values))


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def _non_negative_float(value: str) -> float:
    parsed = float(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be non-negative")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stress local fixed-buffer REMOTE_COPY_TO TP resharding"
    )
    parser.add_argument("--iterations", type=_positive_int, default=100)
    parser.add_argument("--concurrency", type=_positive_int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--transport",
        choices=TRANSPORT_NAMES,
        default=FULL_TRANSPORT,
        help=(
            "full production two-phase CPU loopback (default), or the "
            "runtime-only staging/permutation path which also supports CUDA"
        ),
    )
    parser.add_argument(
        "--cases",
        type=_parse_cases,
        default=CASE_NAMES,
        metavar=",".join(CASE_NAMES),
    )
    parser.add_argument(
        "--staging-bytes", type=_positive_int, default=64 * 1024 * 1024
    )
    parser.add_argument(
        "--chunk-bytes", type=_positive_int, default=1024 * 1024
    )
    parser.add_argument(
        "--reserve-timeout-s", type=_non_negative_float, default=10.0
    )
    parser.add_argument(
        "--wave-interval-ms", type=_non_negative_float, default=5.0
    )
    parser.add_argument("--page-size", type=_positive_int, default=32)
    parser.add_argument("--head-dim", type=_positive_int, default=16)
    parser.add_argument("--seed", type=int, default=20260815)
    parser.add_argument(
        "--output",
        type=Path,
        help="write the complete JSON summary to this path",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    config = BenchmarkConfig(
        iterations=args.iterations,
        concurrency=args.concurrency,
        device=args.device,
        transport=args.transport,
        cases=args.cases,
        staging_bytes=args.staging_bytes,
        chunk_bytes=args.chunk_bytes,
        reserve_timeout_s=args.reserve_timeout_s,
        wave_interval_ms=args.wave_interval_ms,
        page_size=args.page_size,
        head_dim=args.head_dim,
        seed=args.seed,
    )
    try:
        summary = run_benchmark(config)
    except Exception as exc:
        summary = {
            "schema_version": SCHEMA_VERSION,
            "benchmark": BENCHMARK_NAME,
            "transport": config.transport,
            "execution_device": None,
            "status": "failed",
            "config": {**asdict(config), "cases": list(config.cases)},
            "cases": [],
            "totals": {
                "operations": 0,
                "successes": 0,
                "failures": 1,
                "lease_leaks": 0,
                "scheduler_leaks": 0,
                "pre_admission_violations": 0,
                "transferred_bytes": 0,
                "elapsed_s": 0.0,
                "throughput_ops_s": 0.0,
                "throughput_bytes_s": 0.0,
            },
            "error": {"type": type(exc).__name__, "message": str(exc)},
        }
    rendered = json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if summary["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
