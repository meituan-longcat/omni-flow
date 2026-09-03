"""CPU runtime contracts for fixed-buffer remote TP resharding."""

import itertools
import json
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Iterable, Sequence

import pytest
import torch

from omni_flow.data_flow.global_params_memory_pool.layout_meta import LayoutMeta
from omni_flow.data_flow.global_params_memory_pool.paged_memory import (
    get_cartesian_product,
)
from omni_flow.data_flow.global_params_memory_pool import (
    remote_reshard_runtime as runtime_module,
)
from omni_flow.data_flow.global_params_memory_pool.remote_reshard import (
    CodecDescriptorV1,
    PermutationPlacement,
    ReshardBatchPreparationError,
    ShardTensorKeyV1,
)
from omni_flow.data_flow.global_params_memory_pool.remote_reshard_runtime import (
    FULL_SLICE_KEY,
    SourceLayoutEndpoint,
    TargetLayoutEndpoint,
    bind_remote_reshard_runtime,
    bind_sender_transform_runtime,
    build_remote_reshard_plans,
    build_sender_reshard_requester_plan,
    clear_remote_reshard_plan_cache,
    launch_receiver_permute_batch,
    launch_sender_permute_batch,
    remote_reshard_plan_cache_info,
    remote_reshard_placement_cache_info,
    source_layout_endpoints,
    target_layout_endpoints,
)
from omni_flow.data_flow.global_params_memory_pool.remote_staging_buffer import (
    RemoteStagingBufferPool,
)


SUB = ("kv",)
TOKENS = 3
MID = (2,)
POST = (2,)
SLOT_ID = 7
CHUNK_BYTES = 4096


def _layout(heads: Iterable[str]) -> LayoutMeta:
    return LayoutMeta(
        sub_names_list=[[SUB[0]]],
        page_size=TOKENS,
        mid_shape=MID,
        slice_names_list=[list(heads)],
        post_shape=POST,
        dtype=torch.float32,
        first_n_token_for_dummy_output=0,
        sliding_window_size=-1,
        device="cpu",
    )


def _typed_layout(sub_name, heads, *, dtype, post_dim) -> LayoutMeta:
    return LayoutMeta(
        sub_names_list=[[sub_name]],
        page_size=TOKENS,
        mid_shape=MID,
        slice_names_list=[list(heads)],
        post_shape=(post_dim,),
        dtype=dtype,
        first_n_token_for_dummy_output=0,
        sliding_window_size=-1,
        device="cpu",
    )


def _single_sub(layout: LayoutMeta):
    combinations = [
        tuple(str(value) for value in values)
        for values in get_cartesian_product(layout.sub_names_list)
    ]
    assert len(combinations) == 1
    return combinations[0]


def _head_number(label: str) -> int:
    return int(label.removeprefix("h"))


def _semantic_block(label: str) -> torch.Tensor:
    base = torch.arange(
        TOKENS * MID[0] * POST[0], dtype=torch.float32
    ).reshape(TOKENS, *MID, *POST)
    return base + float(_head_number(label) * 1000)


def _semantic_block_for_layout(layout: LayoutMeta, label: str) -> torch.Tensor:
    if (
        _single_sub(layout) == SUB
        and tuple(layout.mid_shape) == MID
        and tuple(layout.post_shape) == POST
        and str(layout.dtype).replace("torch.", "") == "float32"
    ):
        return _semantic_block(label)
    shape = (int(layout.page_size), *layout.mid_shape, *layout.post_shape)
    values = torch.arange(
        int(torch.tensor(shape).prod().item()), dtype=torch.float32
    ).reshape(shape)
    semantic_name = ":".join((*_single_sub(layout), str(label)))
    offset = sum(
        (index + 1) * ord(char)
        for index, char in enumerate(semantic_name)
    )
    return (values + float(offset)).to(
        CodecDescriptorV1.l1_from_layout_meta(layout).torch_dtype
    )


def _physical_tensor(layout: LayoutMeta, *, fill=None) -> torch.Tensor:
    codec = CodecDescriptorV1.l1_from_layout_meta(layout)
    tensor = torch.empty(codec.physical_shape, dtype=codec.torch_dtype)
    if fill is not None:
        tensor.fill_(fill)
        return tensor
    assert len(layout.slice_names_list) == 1
    for index, label in enumerate(layout.slice_names_list[0]):
        atom_index = (
            (slice(None),)
            + (slice(None),) * len(layout.mid_shape)
            + (index,)
            + (slice(None),) * len(layout.post_shape)
        )
        tensor[atom_index].copy_(_semantic_block_for_layout(layout, label))
    return tensor


def _assert_semantic_tensor(tensor: torch.Tensor, layout: LayoutMeta) -> None:
    assert len(layout.slice_names_list) == 1
    for index, label in enumerate(layout.slice_names_list[0]):
        atom_index = (
            (slice(None),)
            + (slice(None),) * len(layout.mid_shape)
            + (index,)
            + (slice(None),) * len(layout.post_shape)
        )
        torch.testing.assert_close(
            tensor[atom_index], _semantic_block_for_layout(layout, label)
        )


def _multi_sub_layout(
    heads: Iterable[str],
    *,
    sub_axes: Sequence[Sequence[str]],
) -> LayoutMeta:
    return LayoutMeta(
        sub_names_list=[list(axis) for axis in sub_axes],
        page_size=TOKENS,
        mid_shape=MID,
        slice_names_list=[list(heads)],
        post_shape=POST,
        dtype=torch.float32,
        first_n_token_for_dummy_output=0,
        sliding_window_size=-1,
        device="cpu",
    )


def _multi_sub_semantic_block(
    sub_labels: tuple[str, ...], head_label: str,
) -> torch.Tensor:
    shape = (TOKENS, *MID, *POST)
    values = torch.arange(
        int(torch.tensor(shape).prod().item()), dtype=torch.float32
    ).reshape(shape)
    sub_offset = sum(
        (index + 1) * ord(char)
        for index, char in enumerate("/".join(sub_labels))
    )
    return values + float(sub_offset * 10 + _head_number(head_label) * 1000)


def _multi_sub_physical_tensor(
    layout: LayoutMeta,
    sub_labels: tuple[str, ...],
    *,
    fill=None,
) -> torch.Tensor:
    codec = CodecDescriptorV1.l1_from_layout_meta(layout)
    tensor = torch.empty(codec.physical_shape, dtype=codec.torch_dtype)
    if fill is not None:
        tensor.fill_(fill)
        return tensor
    for index, head_label in enumerate(layout.slice_names_list[0]):
        tensor[:, :, index, :].copy_(
            _multi_sub_semantic_block(sub_labels, head_label)
        )
    return tensor


def _assert_multi_sub_semantics(
    tensor: torch.Tensor,
    layout: LayoutMeta,
    sub_labels: tuple[str, ...],
) -> None:
    for index, head_label in enumerate(layout.slice_names_list[0]):
        torch.testing.assert_close(
            tensor[:, :, index, :],
            _multi_sub_semantic_block(sub_labels, head_label),
        )


def _multi_sub_target_binding(layouts: Sequence[LayoutMeta]):
    endpoints = target_layout_endpoints(layouts)
    receiver_map = defaultdict(list)
    tensors = {}
    for endpoint, layout in zip(endpoints, layouts):
        for sub_labels in itertools.product(*layout.sub_names_list):
            sub = tuple(str(value) for value in sub_labels)
            tensor = _multi_sub_physical_tensor(layout, sub, fill=-999.0)
            assert endpoint.rank_by_sub[sub] == len(
                receiver_map[(sub, SLOT_ID, FULL_SLICE_KEY)]
            )
            receiver_map[(sub, SLOT_ID, FULL_SLICE_KEY)].append(tensor)
            tensors[ShardTensorKeyV1(endpoint.endpoint_id, sub)] = tensor
    return endpoints, receiver_map, tensors


def _write_multi_sub_provider_shards(runtime, source_endpoints) -> None:
    endpoint_by_id = {
        endpoint.endpoint_id: endpoint for endpoint in source_endpoints
    }
    for entry in runtime.wire_entries:
        endpoint = endpoint_by_id[entry.endpoint_id]
        key = ShardTensorKeyV1(entry.endpoint_id, entry.sub_labels)
        staging_tensor = runtime.source_tensors[key]
        assert entry.address == staging_tensor.data_ptr()
        staging_tensor.copy_(
            _multi_sub_physical_tensor(
                endpoint.layout, tuple(entry.sub_labels)
            )
        )


def _pool(*, chunks: int = 2) -> RemoteStagingBufferPool:
    return RemoteStagingBufferPool(
        total_bytes=chunks * CHUNK_BYTES,
        chunk_bytes=CHUNK_BYTES,
        devices=["cpu"],
    )


def _source_endpoints(
    layouts: Sequence[LayoutMeta],
    *,
    lid: str = "provider-layout",
) -> tuple[SourceLayoutEndpoint, ...]:
    return source_layout_endpoints(
        [(lid, "10.0.0.1:18000")],
        {lid: tuple(layouts)},
    )


def _target_binding(
    layouts: Sequence[LayoutMeta],
    *,
    fill=-999.0,
):
    endpoints = target_layout_endpoints(layouts)
    tensors = [_physical_tensor(layout, fill=fill) for layout in layouts]
    receiver_map = defaultdict(list)
    for layout, tensor in zip(layouts, tensors):
        receiver_map[(_single_sub(layout), SLOT_ID, FULL_SLICE_KEY)].append(
            tensor)
    return endpoints, receiver_map, tensors


def _write_provider_shards_to_staging(
    runtime,
    source_endpoints: Sequence[SourceLayoutEndpoint],
) -> None:
    """Simulate RDMA writes using only the semantic wire descriptors."""

    endpoint_by_id = {
        endpoint.endpoint_id: endpoint for endpoint in source_endpoints
    }
    assert runtime.wire_entries
    for entry in runtime.wire_entries:
        decoded_wire_key = json.loads(entry.wire_key)
        assert decoded_wire_key == {
            "version": 1,
            "kind": "remote_reshard_shard",
            "endpoint_id": entry.endpoint_id,
            "sub_labels": list(entry.sub_labels),
        }
        # rank remains only in provider_key as a local lookup hint.  Logical
        # identity and codec carry endpoint/sub/head labels instead.
        assert "rank" not in decoded_wire_key
        endpoint = endpoint_by_id[entry.endpoint_id]
        codec = CodecDescriptorV1.from_wire(entry.codec)
        assert codec.slice_axes == tuple(
            tuple(str(label) for label in axis)
            for axis in endpoint.layout.slice_names_list
        )
        key = ShardTensorKeyV1(entry.endpoint_id, entry.sub_labels)
        staging_tensor = runtime.source_tensors[key]
        assert entry.address == staging_tensor.data_ptr()
        assert entry.nbytes == staging_tensor.nbytes
        staging_tensor.copy_(_physical_tensor(endpoint.layout))


def _bind(
    *,
    source_endpoints,
    target_endpoints,
    receiver_map,
    pool,
):
    return bind_remote_reshard_runtime(
        page_id=101,
        slot_id=SLOT_ID,
        source_endpoints=source_endpoints,
        target_endpoints=target_endpoints,
        receiver_tensor_map=receiver_map,
        staging_pool=pool,
        timeout=0,
    )


def test_logical_plan_cache_reuses_schema_and_invalidates_by_descriptor() -> None:
    clear_remote_reshard_plan_cache()
    source = _source_endpoints([_layout(["h0", "h1", "h2", "h3"])])
    target = target_layout_endpoints([
        _layout(["h0", "h2"]), _layout(["h1", "h3"]),
    ])

    first = build_remote_reshard_plans(
        source_endpoints=source, target_endpoints=target,
    )
    second = build_remote_reshard_plans(
        source_endpoints=source, target_endpoints=target,
    )
    info = remote_reshard_plan_cache_info()
    assert second is first
    assert (info.hits, info.misses, info.currsize) == (1, 1, 1)

    # Registration order is semantic for the physical codec.  A changed
    # schema must build a distinct plan rather than reusing stale atom indices.
    changed_target = target_layout_endpoints([
        _layout(["h2", "h0"]), _layout(["h1", "h3"]),
    ])
    changed = build_remote_reshard_plans(
        source_endpoints=source, target_endpoints=changed_target,
    )
    assert changed is not first
    info = remote_reshard_plan_cache_info()
    assert (info.hits, info.misses, info.currsize) == (1, 2, 2)

    moved_source = source_layout_endpoints(
        [("provider-layout", "10.0.0.2:18000")],
        {"provider-layout": (_layout(["h0", "h1", "h2", "h3"]),)},
    )
    moved = build_remote_reshard_plans(
        source_endpoints=moved_source, target_endpoints=target,
    )
    assert moved is not first
    info = remote_reshard_plan_cache_info()
    assert (info.hits, info.misses, info.currsize) == (1, 3, 3)


def _wait_for_cache_hits(info, expected: int, *, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while info().hits < expected and time.monotonic() < deadline:
        time.sleep(0.001)
    assert info().hits == expected


def test_logical_plan_cache_coalesces_concurrent_cold_miss(monkeypatch) -> None:
    clear_remote_reshard_plan_cache()
    source = _source_endpoints([_layout([f"h{index}" for index in range(16)])])
    target = target_layout_endpoints([
        _layout([f"h{index}" for index in range(offset, 16, 4)])
        for offset in range(4)
    ])
    real_builder = runtime_module.build_remote_reshard_plan
    owner_started = threading.Event()
    release_owner = threading.Event()
    count_lock = threading.Lock()
    build_count = 0

    def slow_builder(**kwargs):
        nonlocal build_count
        with count_lock:
            build_count += 1
        owner_started.set()
        assert release_owner.wait(2.0)
        return real_builder(**kwargs)

    monkeypatch.setattr(
        runtime_module, "build_remote_reshard_plan", slow_builder,
    )
    barrier = threading.Barrier(8)

    def build():
        barrier.wait()
        return build_remote_reshard_plans(
            source_endpoints=source, target_endpoints=target,
        )

    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(build) for _ in range(8)]
        assert owner_started.wait(2.0)
        # Followers must attach to the in-flight entry rather than invoking
        # the expensive Cartesian atom planner themselves.
        _wait_for_cache_hits(remote_reshard_plan_cache_info, 7)
        release_owner.set()
        results = [future.result(timeout=2.0) for future in futures]

    assert build_count == 1
    assert all(result is results[0] for result in results)
    assert remote_reshard_plan_cache_info() == (7, 1, 256, 1)


def test_placement_cache_uses_compact_key_and_single_flight(monkeypatch) -> None:
    clear_remote_reshard_plan_cache()
    source = _source_endpoints([_layout([f"h{index}" for index in range(16)])])
    target = target_layout_endpoints([
        _layout([f"h{index}" for index in range(offset, 16, 4)])
        for offset in range(4)
    ])
    plan = build_remote_reshard_plans(
        source_endpoints=source, target_endpoints=target,
    )[0]
    schema_key = runtime_module._schema_cache_key(
        plan.source_shards, plan.target_shards,
    )
    assert len(schema_key.fingerprint) == 32

    # This is the performance contract: placement cache lookup must never
    # invoke RemoteReshardPlanV1's recursive dataclass hash.  Its cache key is
    # the fixed-size schema fingerprint plus the small endpoint/peer tuple.
    def fail_plan_hash(_plan):
        raise AssertionError("placement cache recursively hashed the full plan")

    monkeypatch.setattr(type(plan), "__hash__", fail_plan_hash)
    real_chooser = runtime_module.choose_permutation_placement
    owner_started = threading.Event()
    release_owner = threading.Event()
    count_lock = threading.Lock()
    choose_count = 0

    def slow_chooser(candidate, *, source_endpoint_peers):
        nonlocal choose_count
        with count_lock:
            choose_count += 1
        owner_started.set()
        assert release_owner.wait(2.0)
        return real_chooser(
            candidate, source_endpoint_peers=source_endpoint_peers,
        )

    monkeypatch.setattr(
        runtime_module, "choose_permutation_placement", slow_chooser,
    )
    peers = tuple(
        (endpoint.endpoint_id, "10.0.0.1:18000") for endpoint in source
    )
    barrier = threading.Barrier(8)

    def choose(candidate=plan, endpoint_peers=peers):
        barrier.wait()
        return runtime_module._choose_permutation_placement_cached(
            candidate, endpoint_peers,
        )

    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(choose) for _ in range(8)]
        assert owner_started.wait(2.0)
        _wait_for_cache_hits(remote_reshard_placement_cache_info, 7)
        release_owner.set()
        decisions = [future.result(timeout=2.0) for future in futures]

    assert choose_count == 1
    assert all(decision is decisions[0] for decision in decisions)
    assert remote_reshard_placement_cache_info() == (7, 1, 256, 1)

    # A warm lookup reuses the exact immutable decision.  Peer and ordered
    # physical schema changes must each form a cold key and recompute.
    assert runtime_module._choose_permutation_placement_cached(
        plan, peers,
    ) is decisions[0]
    changed_peers = tuple(
        (endpoint_id, "10.0.0.2:18000") for endpoint_id, _peer in peers
    )
    peer_changed = runtime_module._choose_permutation_placement_cached(
        plan, changed_peers,
    )
    assert peer_changed.selected_source_peer == "10.0.0.2:18000"

    changed_target = target_layout_endpoints([
        _layout(list(reversed([f"h{index}" for index in range(offset, 16, 4)])))
        for offset in range(4)
    ])
    changed_plan = build_remote_reshard_plans(
        source_endpoints=source, target_endpoints=changed_target,
    )[0]
    runtime_module._choose_permutation_placement_cached(changed_plan, peers)
    info = remote_reshard_placement_cache_info()
    assert (info.hits, info.misses, info.maxsize, info.currsize) == (8, 3, 256, 3)
    assert choose_count == 3


def test_tp1_to_tp2_rdma_staging_then_semantic_permute() -> None:
    """One provider shard splits by head labels, not target registration rank."""

    source = _source_endpoints([
        _layout(["h2", "h0", "h3", "h1"]),
    ])
    # Target registration order is intentionally odd-first, even-second.
    target, receiver_map, tensors = _target_binding([
        _layout(["h3", "h1"]),
        _layout(["h0", "h2"]),
    ])
    pool = _pool()
    runtime = _bind(
        source_endpoints=source,
        target_endpoints=target,
        receiver_map=receiver_map,
        pool=pool,
    )
    try:
        assert runtime.plan.source_tp_degree == 1
        assert runtime.plan.target_tp_degree == 2
        assert len(runtime.preferred_placement_decisions) == 1
        assert (
            runtime.preferred_placement_decisions[0].placement
            is PermutationPlacement.SENDER
        )
        assert len(runtime.wire_entries) == 1
        _write_provider_shards_to_staging(runtime, source)
        runtime.mark_rdma_started()
        runtime.finish_and_permute()

        for endpoint, tensor in zip(target, tensors):
            _assert_semantic_tensor(tensor, endpoint.layout)
        snapshot = pool.snapshot()["devices"]["cpu"]
        assert snapshot["leased_chunks"] == 0
        assert snapshot["quarantined_chunks"] == 0
    finally:
        pool.close()


def test_tp2_to_tp1_wire_entries_ignore_provider_registration_rank() -> None:
    """Two physical ranks gather into one tensor according to semantic heads."""

    # h3/h1 is physical rank 0 and h0/h2 rank 1.  Neither rank matches the
    # order requested by the target tensor below.
    source = _source_endpoints([
        _layout(["h3", "h1"]),
        _layout(["h0", "h2"]),
    ])
    target, receiver_map, tensors = _target_binding([
        _layout(["h1", "h2", "h0", "h3"]),
    ])
    pool = _pool()
    runtime = _bind(
        source_endpoints=tuple(reversed(source)),
        target_endpoints=target,
        receiver_map=receiver_map,
        pool=pool,
    )
    try:
        assert runtime.plan.source_tp_degree == 2
        assert runtime.plan.target_tp_degree == 1
        assert len(runtime.preferred_placement_decisions) == 1
        assert (
            runtime.preferred_placement_decisions[0].placement
            is PermutationPlacement.RECEIVER
        )
        assert {entry.provider_key[-1] for entry in runtime.wire_entries} == {0, 1}
        assert len(runtime.expected_wire_keys) == 2
        _write_provider_shards_to_staging(runtime, source)
        runtime.mark_rdma_started()
        runtime.finish_and_permute()
        _assert_semantic_tensor(tensors[0], target[0].layout)
    finally:
        pool.close()


def test_receiver_permute_can_defer_lease_release_until_batch_fence() -> None:
    """Batch callbacks may enqueue all page permutations before one fence."""

    source = _source_endpoints([
        _layout(["h3", "h1"]),
        _layout(["h0", "h2"]),
    ])
    target, receiver_map, tensors = _target_binding([
        _layout(["h1", "h2", "h0", "h3"]),
    ])
    pool = _pool()
    runtime = _bind(
        source_endpoints=source,
        target_endpoints=target,
        receiver_map=receiver_map,
        pool=pool,
    )
    try:
        _write_provider_shards_to_staging(runtime, source)
        runtime.mark_rdma_started()

        assert runtime.launch_permute() == ()
        assert pool.snapshot()["devices"]["cpu"]["leased_chunks"] == 1
        _assert_semantic_tensor(tensors[0], target[0].layout)

        runtime.complete_permute_after_fence()
        assert pool.snapshot()["devices"]["cpu"]["leased_chunks"] == 0
    finally:
        pool.close()


def test_receiver_permute_batches_multiple_pages_in_one_executor_call(
    monkeypatch,
) -> None:
    source = _source_endpoints([
        _layout(["h3", "h1"]),
        _layout(["h0", "h2"]),
    ])
    targets = []
    pool = _pool(chunks=2)
    runtimes = []
    real_execute_batch = runtime_module.execute_reshard_batch
    calls = []

    def recording_execute_batch(**kwargs):
        calls.append(kwargs)
        return real_execute_batch(**kwargs)

    monkeypatch.setattr(
        runtime_module, "execute_reshard_batch", recording_execute_batch
    )
    try:
        for _ in range(2):
            target, receiver_map, tensors = _target_binding([
                _layout(["h1", "h2", "h0", "h3"]),
            ])
            runtime = _bind(
                source_endpoints=source,
                target_endpoints=target,
                receiver_map=receiver_map,
                pool=pool,
            )
            _write_provider_shards_to_staging(runtime, source)
            runtime.mark_rdma_started()
            runtimes.append(runtime)
            targets.append((target, tensors))

        assert launch_receiver_permute_batch(tuple(runtimes)) == ()
        assert len(calls) == 1
        assert len(calls[0]["plans"]) == 2
        assert calls[0]["synchronize"] is False
        for runtime, (target, tensors) in zip(runtimes, targets):
            _assert_semantic_tensor(tensors[0], target[0].layout)
            runtime.complete_permute_after_fence()
        assert pool.snapshot()["devices"]["cpu"]["leased_chunks"] == 0
    finally:
        pool.close()


def test_receiver_preparation_failure_can_release_every_batch_lease(
    monkeypatch,
) -> None:
    source = _source_endpoints([
        _layout(["h3", "h1"]), _layout(["h0", "h2"]),
    ])
    pool = _pool(chunks=2)
    runtimes = []
    try:
        for _ in range(2):
            target, receiver_map, _tensors = _target_binding([
                _layout(["h1", "h2", "h0", "h3"]),
            ])
            runtime = _bind(
                source_endpoints=source,
                target_endpoints=target,
                receiver_map=receiver_map,
                pool=pool,
            )
            _write_provider_shards_to_staging(runtime, source)
            runtime.mark_rdma_started()
            runtimes.append(runtime)

        monkeypatch.setattr(
            runtime_module,
            "execute_reshard_batch",
            lambda **_kwargs: (_ for _ in ()).throw(
                ReshardBatchPreparationError("bad page")
            ),
        )
        with pytest.raises(ReshardBatchPreparationError, match="bad page"):
            launch_receiver_permute_batch(tuple(runtimes))
        snapshot = pool.snapshot()["devices"]["cpu"]
        assert snapshot["quarantined_chunks"] == 0
        assert snapshot["leased_chunks"] == 2
        for runtime in runtimes:
            runtime.finish_known_miss()
        assert pool.snapshot()["devices"]["cpu"]["leased_chunks"] == 0
    finally:
        pool.close()


def test_receiver_cuda_mark_failure_quarantines_untracked_lease(
    monkeypatch,
) -> None:
    source = _source_endpoints([
        _layout(["h3", "h1"]), _layout(["h0", "h2"]),
    ])
    target, receiver_map, _tensors = _target_binding([
        _layout(["h1", "h2", "h0", "h3"]),
    ])
    pool = _pool()
    runtime = _bind(
        source_endpoints=source,
        target_endpoints=target,
        receiver_map=receiver_map,
        pool=pool,
    )
    runtime.mark_rdma_started()
    real_mark_inflight = pool.mark_inflight

    def fail_cuda_mark(lease, *, kind):
        if kind == "cuda":
            raise RuntimeError("cuda bookkeeping failed")
        return real_mark_inflight(lease, kind=kind)

    monkeypatch.setattr(pool, "mark_inflight", fail_cuda_mark)
    try:
        with pytest.raises(RuntimeError, match="cuda bookkeeping failed"):
            launch_receiver_permute_batch((runtime,))

        device_snapshot = pool.snapshot()["devices"]["cpu"]
        assert runtime._terminal
        assert device_snapshot["leased_chunks"] == 1
        assert device_snapshot["quarantined_chunks"] == 1
    finally:
        pool.close()


def test_receiver_rejects_concurrent_permutation_launch(monkeypatch) -> None:
    source = _source_endpoints([
        _layout(["h3", "h1"]),
        _layout(["h0", "h2"]),
    ])
    target, receiver_map, _tensors = _target_binding([
        _layout(["h1", "h2", "h0", "h3"]),
    ])
    pool = _pool()
    runtime = _bind(
        source_endpoints=source,
        target_endpoints=target,
        receiver_map=receiver_map,
        pool=pool,
    )
    _write_provider_shards_to_staging(runtime, source)
    runtime.mark_rdma_started()

    execute_entered = threading.Event()
    allow_execute = threading.Event()
    errors = []
    real_execute_batch = runtime_module.execute_reshard_batch

    def blocking_execute_batch(**kwargs):
        execute_entered.set()
        assert allow_execute.wait(timeout=2)
        return real_execute_batch(**kwargs)

    monkeypatch.setattr(
        runtime_module, "execute_reshard_batch", blocking_execute_batch
    )

    def launch() -> None:
        try:
            launch_receiver_permute_batch((runtime,))
        except BaseException as exc:
            errors.append(exc)

    launch_thread = threading.Thread(target=launch)
    try:
        launch_thread.start()
        assert execute_entered.wait(timeout=2)

        with pytest.raises(RuntimeError, match="already in flight"):
            launch_receiver_permute_batch((runtime,))

        # The rejected caller must not complete/release the first launch's
        # staging lease before its gather/scatter has even been enqueued.
        assert pool.snapshot()["devices"]["cpu"]["leased_chunks"] == 1
        allow_execute.set()
        launch_thread.join(timeout=2)
        assert not launch_thread.is_alive()
        assert errors == []

        runtime.complete_permute_after_fence()
        assert pool.snapshot()["devices"]["cpu"]["leased_chunks"] == 0
    finally:
        allow_execute.set()
        launch_thread.join(timeout=2)
        pool.close()


def test_receiver_prelaunch_conflict_releases_earlier_batch_members() -> None:
    source = _source_endpoints([
        _layout(["h3", "h1"]), _layout(["h0", "h2"]),
    ])
    target, receiver_map, _tensors = _target_binding([
        _layout(["h1", "h2", "h0", "h3"]),
    ])
    pool = _pool(chunks=2)
    first = _bind(
        source_endpoints=source,
        target_endpoints=target,
        receiver_map=receiver_map,
        pool=pool,
    )
    concurrent = _bind(
        source_endpoints=source,
        target_endpoints=target,
        receiver_map=receiver_map,
        pool=pool,
    )
    first.mark_rdma_started()
    concurrent.mark_rdma_started()
    with concurrent._state_lock:
        pool.complete_inflight(concurrent.lease, kind="rdma")
        concurrent._rdma_finished = True
        pool.mark_inflight(concurrent.lease, kind="cuda")
        concurrent._cuda_started = True
    try:
        with pytest.raises(RuntimeError, match="already in flight"):
            launch_receiver_permute_batch((first, concurrent))

        snapshot = pool.snapshot()["devices"]["cpu"]
        assert first._terminal
        assert not concurrent._terminal
        assert snapshot["leased_chunks"] == 1
        assert snapshot["quarantined_chunks"] == 0
    finally:
        concurrent.quarantine_permute("test cleanup")
        pool.close()


def test_sender_permute_batches_multiple_pages_in_one_executor_call(
    monkeypatch,
) -> None:
    source_layout = _layout(["h2", "h0", "h3", "h1"])
    target_layouts = [_layout(["h3", "h1"]), _layout(["h0", "h2"])]
    source = _source_endpoints([source_layout])
    target, receiver_map, _target_tensors = _target_binding(target_layouts)
    requester_plan = build_sender_reshard_requester_plan(
        slot_id=SLOT_ID,
        source_endpoints=source,
        target_endpoints=target,
        receiver_tensor_map=receiver_map,
    )
    assert requester_plan is not None
    local_tensor_map = {
        (SUB, FULL_SLICE_KEY, 0): _physical_tensor(source_layout)
    }
    pool = _pool(chunks=2)
    runtimes = []
    real_execute_batch = runtime_module.execute_reshard_batch
    calls = []

    def recording_execute_batch(**kwargs):
        calls.append(kwargs)
        return real_execute_batch(**kwargs)

    monkeypatch.setattr(
        runtime_module, "execute_reshard_batch", recording_execute_batch
    )
    try:
        for _ in range(2):
            runtimes.append(bind_sender_transform_runtime(
                request=requester_plan.request,
                local_tensor_map=local_tensor_map,
                staging_pool=pool,
                timeout=0,
                defer_permute=True,
            ))

        assert launch_sender_permute_batch(tuple(runtimes)) == ()
        assert len(calls) == 1
        assert len(calls[0]["plans"]) == 2
        assert calls[0]["synchronize"] is True
        for runtime in runtimes:
            outputs = {
                entry.wire_key: entry
                for entry in requester_plan.destinations
            }
            for wire_key, tensor in runtime.outputs.items():
                expected_layout = next(
                    layout for layout in target_layouts
                    if CodecDescriptorV1.l1_from_layout_meta(layout)
                    == outputs[wire_key].codec
                )
                _assert_semantic_tensor(tensor, expected_layout)
            runtime.rollback_before_dma()
        assert pool.snapshot()["devices"]["cpu"]["leased_chunks"] == 0
    finally:
        pool.close()


def test_sender_prelaunch_conflict_restores_earlier_batch_members() -> None:
    source_layout = _layout(["h2", "h0", "h3", "h1"])
    source = _source_endpoints([source_layout])
    target, receiver_map, _tensors = _target_binding([
        _layout(["h3", "h1"]), _layout(["h0", "h2"]),
    ])
    requester_plan = build_sender_reshard_requester_plan(
        slot_id=SLOT_ID,
        source_endpoints=source,
        target_endpoints=target,
        receiver_tensor_map=receiver_map,
    )
    local_tensor_map = {
        (SUB, FULL_SLICE_KEY, 0): _physical_tensor(source_layout)
    }
    pool = _pool(chunks=2)
    first, concurrent = [
        bind_sender_transform_runtime(
            request=requester_plan.request,
            local_tensor_map=local_tensor_map,
            staging_pool=pool,
            timeout=0,
            defer_permute=True,
        )
        for _ in range(2)
    ]
    with concurrent._lock:
        pool.mark_inflight(concurrent.lease, kind="cuda")
        concurrent._cuda_started = True
    try:
        with pytest.raises(RuntimeError, match="already in flight"):
            launch_sender_permute_batch((first, concurrent))

        assert not first._cuda_started
        assert not first._terminal
        assert concurrent._cuda_started
        assert not concurrent._terminal
        first.rollback_before_dma()
        assert pool.snapshot()["devices"]["cpu"]["leased_chunks"] == 1
    finally:
        concurrent.quarantine_unknown_dma("test cleanup")
        pool.close()


def test_sender_preparation_failure_releases_every_batch_lease(
    monkeypatch,
) -> None:
    source_layout = _layout(["h2", "h0", "h3", "h1"])
    source = _source_endpoints([source_layout])
    target, receiver_map, _tensors = _target_binding([
        _layout(["h3", "h1"]), _layout(["h0", "h2"]),
    ])
    requester_plan = build_sender_reshard_requester_plan(
        slot_id=SLOT_ID,
        source_endpoints=source,
        target_endpoints=target,
        receiver_tensor_map=receiver_map,
    )
    local_tensor_map = {
        (SUB, FULL_SLICE_KEY, 0): _physical_tensor(source_layout)
    }
    pool = _pool(chunks=2)
    runtimes = [
        bind_sender_transform_runtime(
            request=requester_plan.request,
            local_tensor_map=local_tensor_map,
            staging_pool=pool,
            timeout=0,
            defer_permute=True,
        )
        for _ in range(2)
    ]
    monkeypatch.setattr(
        runtime_module,
        "execute_reshard_batch",
        lambda **_kwargs: (_ for _ in ()).throw(
            ReshardBatchPreparationError("bad page")
        ),
    )
    try:
        with pytest.raises(ReshardBatchPreparationError, match="bad page"):
            launch_sender_permute_batch(tuple(runtimes))
        snapshot = pool.snapshot()["devices"]["cpu"]
        assert snapshot["quarantined_chunks"] == 0
        assert snapshot["leased_chunks"] == 2
        for runtime in runtimes:
            runtime.rollback_before_dma()
        assert pool.snapshot()["devices"]["cpu"]["leased_chunks"] == 0
    finally:
        pool.close()


@pytest.mark.parametrize(
    "reverse_direction", [False, True], ids=("tp1-to-tp2", "tp2-to-tp1")
)
def test_runtime_permutes_multi_sub_blocks_and_head_atoms(
    reverse_direction: bool,
) -> None:
    """One fixed lease carries every sub block while TP atoms are reshaped."""

    full_layouts = [
        _multi_sub_layout(
            ["h2", "h0", "h3", "h1"],
            sub_axes=(("v", "k"), ("layer1", "layer0")),
        )
    ]
    shard_layouts = [
        _multi_sub_layout(
            ["h3", "h1"],
            sub_axes=(("k", "v"), ("layer0", "layer1")),
        ),
        _multi_sub_layout(
            ["h0", "h2"],
            sub_axes=(("v", "k"), ("layer1", "layer0")),
        ),
    ]
    source_layouts, target_layouts = (
        (shard_layouts, full_layouts)
        if reverse_direction else (full_layouts, shard_layouts)
    )
    source = _source_endpoints(source_layouts)
    target, receiver_map, target_tensors = _multi_sub_target_binding(
        target_layouts
    )
    pool = _pool(chunks=2)
    runtime = _bind(
        source_endpoints=source,
        target_endpoints=target,
        receiver_map=receiver_map,
        pool=pool,
    )
    try:
        assert len(runtime.plans) == 1
        assert len(runtime.plan.canonical_components) == 4
        assert (runtime.plan.source_tp_degree, runtime.plan.target_tp_degree) == (
            (2, 1) if reverse_direction else (1, 2)
        )
        assert len(runtime.wire_entries) == 4 * len(source_layouts)
        _write_multi_sub_provider_shards(runtime, source)
        runtime.mark_rdma_started()
        runtime.finish_and_permute()

        for endpoint, layout in zip(target, target_layouts):
            for sub_labels in itertools.product(*layout.sub_names_list):
                sub = tuple(str(value) for value in sub_labels)
                _assert_multi_sub_semantics(
                    target_tensors[
                        ShardTensorKeyV1(endpoint.endpoint_id, sub)
                    ],
                    layout,
                    sub,
                )
        snapshot = pool.snapshot()["devices"]["cpu"]
        assert snapshot["leased_chunks"] == 0
        assert snapshot["quarantined_chunks"] == 0
    finally:
        pool.close()


@pytest.mark.parametrize(
    ("source_layouts", "target_layouts", "source_tp", "target_tp"),
    [
        (
            [
                _typed_layout(
                    "token_ids", ["h3", "h1", "h2", "h0"],
                    dtype=torch.int32, post_dim=1,
                ),
                _typed_layout(
                    "history_input_embs", ["h2", "h0", "h3", "h1"],
                    dtype=torch.float32, post_dim=3,
                ),
            ],
            [
                _typed_layout(
                    "history_input_embs", ["h3", "h1"],
                    dtype=torch.float32, post_dim=3,
                ),
                _typed_layout(
                    "token_ids", ["h0", "h2"],
                    dtype=torch.int32, post_dim=1,
                ),
                _typed_layout(
                    "token_ids", ["h3", "h1"],
                    dtype=torch.int32, post_dim=1,
                ),
                _typed_layout(
                    "history_input_embs", ["h0", "h2"],
                    dtype=torch.float32, post_dim=3,
                ),
            ],
            1,
            2,
        ),
        (
            [
                _typed_layout(
                    "history_input_embs", ["h3", "h1"],
                    dtype=torch.float32, post_dim=3,
                ),
                _typed_layout(
                    "token_ids", ["h0", "h2"],
                    dtype=torch.int32, post_dim=1,
                ),
                _typed_layout(
                    "token_ids", ["h3", "h1"],
                    dtype=torch.int32, post_dim=1,
                ),
                _typed_layout(
                    "history_input_embs", ["h0", "h2"],
                    dtype=torch.float32, post_dim=3,
                ),
            ],
            [
                _typed_layout(
                    "token_ids", ["h1", "h2", "h0", "h3"],
                    dtype=torch.int32, post_dim=1,
                ),
                _typed_layout(
                    "history_input_embs", ["h1", "h3", "h0", "h2"],
                    dtype=torch.float32, post_dim=3,
                ),
            ],
            2,
            1,
        ),
    ],
    ids=("mixed-dtype-tp1-to-tp2", "mixed-dtype-tp2-to-tp1"),
)
def test_mixed_dtype_runtime_reshards_all_codec_groups_with_one_lease(
    source_layouts,
    target_layouts,
    source_tp,
    target_tp,
) -> None:
    """Typed fields share admission/lifetime but never share codec storage."""

    source = _source_endpoints(source_layouts)
    target, receiver_map, tensors = _target_binding(target_layouts)
    pool = _pool(chunks=1)
    runtime = _bind(
        source_endpoints=source,
        target_endpoints=target,
        receiver_map=receiver_map,
        pool=pool,
    )
    try:
        assert len(runtime.plans) == 2
        assert len(runtime.preferred_placement_decisions) == 2
        expected_placement = (
            PermutationPlacement.SENDER
            if source_tp < target_tp
            else PermutationPlacement.RECEIVER
        )
        assert {
            decision.placement
            for decision in runtime.preferred_placement_decisions
        } == {expected_placement}
        assert len(runtime.canonical_buffers) == 2
        assert {
            plan.canonical_components[0].codec.dtype
            for plan in runtime.plans
        } == {"float32", "int32"}
        assert {
            (plan.source_tp_degree, plan.target_tp_degree)
            for plan in runtime.plans
        } == {(source_tp, target_tp)}
        assert pool.snapshot()["devices"]["cpu"]["leased_chunks"] == 1

        _write_provider_shards_to_staging(runtime, source)
        runtime.mark_rdma_started()
        runtime.finish_and_permute()

        for endpoint, tensor in zip(target, tensors):
            _assert_semantic_tensor(tensor, endpoint.layout)
        snapshot = pool.snapshot()["devices"]["cpu"]
        assert snapshot["leased_chunks"] == 0
        assert snapshot["quarantined_chunks"] == 0
    finally:
        pool.close()


def test_completed_runtime_recycles_address_with_a_new_generation() -> None:
    """A finished batch wave reuses fixed storage without an ABA-equivalent lease."""

    source = _source_endpoints([_layout(["h0", "h1", "h2", "h3"])])
    target, receiver_map, _tensors = _target_binding([
        _layout(["h0", "h2"]),
        _layout(["h1", "h3"]),
    ])
    pool = _pool(chunks=1)
    first = _bind(
        source_endpoints=source,
        target_endpoints=target,
        receiver_map=receiver_map,
        pool=pool,
    )
    first_address = first.lease.address
    first_generation = first.lease.generation
    try:
        _write_provider_shards_to_staging(first, source)
        first.mark_rdma_started()
        first.finish_and_permute()

        second_target, second_map, _ = _target_binding([
            _layout(["h0", "h2"]),
            _layout(["h1", "h3"]),
        ])
        second = _bind(
            source_endpoints=source,
            target_endpoints=second_target,
            receiver_map=second_map,
            pool=pool,
        )
        assert second.lease.address == first_address
        assert second.lease.generation > first_generation
        second.rollback_before_rdma()
        assert pool.snapshot()["devices"]["cpu"]["free_chunks"] == 1
    finally:
        pool.close()


def test_pre_rdma_rollback_releases_staging_without_touching_target() -> None:
    """Descriptor/planning failure before launch safely returns fixed capacity."""

    source = _source_endpoints([_layout(["h0", "h1", "h2", "h3"])])
    target, receiver_map, tensors = _target_binding([
        _layout(["h0", "h1"]),
        _layout(["h2", "h3"]),
    ], fill=-321.0)
    pool = _pool(chunks=1)
    runtime = _bind(
        source_endpoints=source,
        target_endpoints=target,
        receiver_map=receiver_map,
        pool=pool,
    )
    address = runtime.lease.address
    generation = runtime.lease.generation
    try:
        runtime.rollback_before_rdma()
        for tensor in tensors:
            torch.testing.assert_close(tensor, torch.full_like(tensor, -321.0))
        assert pool.snapshot()["devices"]["cpu"]["free_chunks"] == 1

        replacement = _bind(
            source_endpoints=source,
            target_endpoints=target,
            receiver_map=receiver_map,
            pool=pool,
        )
        assert replacement.lease.address == address
        assert replacement.lease.generation > generation
        replacement.rollback_before_rdma()
    finally:
        pool.close()


def test_unknown_rdma_quarantines_staging_instead_of_recycling() -> None:
    """An indeterminate network completion permanently removes its chunk."""

    source = _source_endpoints([_layout(["h0", "h1", "h2", "h3"])])
    target, receiver_map, _tensors = _target_binding([
        _layout(["h0", "h1"]),
        _layout(["h2", "h3"]),
    ])
    pool = _pool(chunks=1)
    runtime = _bind(
        source_endpoints=source,
        target_endpoints=target,
        receiver_map=receiver_map,
        pool=pool,
    )
    try:
        runtime.mark_rdma_started()
        runtime.quarantine_unknown_rdma("RDMA completion unknown")
        snapshot = pool.snapshot()["devices"]["cpu"]
        assert snapshot["quarantined_chunks"] == 1
        assert snapshot["free_chunks"] == 0
        with pytest.raises(RuntimeError, match="quarantin"):
            pool.release(runtime.lease)
        with pytest.raises(TimeoutError):
            pool.reserve(1, device="cpu", timeout=0)
    finally:
        pool.close()


def test_mark_rdma_and_abort_preparation_are_one_atomic_state_transition() -> None:
    """Abort cannot observe the pool INFLIGHT before runtime records launch."""

    source = _source_endpoints([_layout(["h0", "h1", "h2", "h3"])])
    target, receiver_map, _tensors = _target_binding([
        _layout(["h0", "h1"]),
        _layout(["h2", "h3"]),
    ])
    pool = _pool(chunks=1)
    runtime = _bind(
        source_endpoints=source,
        target_endpoints=target,
        receiver_map=receiver_map,
        pool=pool,
    )
    pool_marked = threading.Event()
    allow_mark_to_return = threading.Event()
    abort_entered = threading.Event()
    abort_done = threading.Event()
    errors = []
    original_mark_inflight = pool.mark_inflight

    def blocking_mark_inflight(lease, *, kind):
        original_mark_inflight(lease, kind=kind)
        pool_marked.set()
        assert allow_mark_to_return.wait(timeout=2)

    pool.mark_inflight = blocking_mark_inflight

    def mark() -> None:
        try:
            runtime.mark_rdma_started()
        except BaseException as exc:
            errors.append(exc)

    def abort() -> None:
        abort_entered.set()
        try:
            runtime.abort_preparation("concurrent scheduling failure")
        except BaseException as exc:
            errors.append(exc)
        finally:
            abort_done.set()

    mark_thread = threading.Thread(target=mark)
    abort_thread = threading.Thread(target=abort)
    try:
        mark_thread.start()
        assert pool_marked.wait(timeout=2)
        abort_thread.start()
        assert abort_entered.wait(timeout=2)
        # mark_rdma_started owns the runtime state transition while the pool is
        # already INFLIGHT; abort must wait instead of attempting a stale
        # pre-launch release against that intermediate state.
        assert not abort_done.wait(timeout=0.05)

        allow_mark_to_return.set()
        mark_thread.join(timeout=2)
        abort_thread.join(timeout=2)
        assert not mark_thread.is_alive()
        assert not abort_thread.is_alive()
        assert errors == []

        snapshot = pool.snapshot()["devices"]["cpu"]
        assert snapshot["leased_chunks"] == 1
        assert snapshot["free_chunks"] == 0
        assert snapshot["quarantined_chunks"] == 1
        # Terminal cleanup is idempotent and never makes an address with an
        # unknown launched DMA reusable.
        runtime.abort_preparation("duplicate cleanup")
        assert pool.snapshot()["devices"]["cpu"] == snapshot
    finally:
        allow_mark_to_return.set()
        mark_thread.join(timeout=2)
        abort_thread.join(timeout=2)
        pool.close()
