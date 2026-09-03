"""Correctness-first contracts for cross-tier and remote page transfer.

These tests deliberately avoid Redis, Ray, CUDA, and the transfer engine.  The
remote lookup is driven with a small fake meta server/HTTP peer, while provider
selection goes through :class:`SlotsManager`'s public transfer entry point.

The policy under test is intentionally narrow:

* remote cache admission always transfers a complete page, even when the
  caller asks to return only one field;
* only an exact, ordered, non-replicated layout is remotely transferable;
* a remote provider may serve only a fully-resident L1 page;
* lower-tier-only and partially-resident pages are cache misses;
* Qwen's real ``(page_size, 1, num_heads, head_dim)`` page shape round-trips
  through the lower-tier universal codec without changing logical values.

Replica fan-out, registration-order remapping, and remote lower-tier layout
conversion are intentionally outside this phase.  They must fail closed until
the wire protocol carries logical component identity and a physical codec.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import Future
import threading
from types import SimpleNamespace
from typing import Dict, Iterable, List, Sequence

import pytest
import torch

from omni_flow.data_flow.global_params_memory_pool.layout_meta import LayoutMeta
from omni_flow.data_flow.global_params_memory_pool.memory_pool import (
    GlobalParamsPoolMixin,
    _decode_data_ptr_key,
)
from omni_flow.data_flow.global_params_memory_pool.paged_memory import (
    PAGE_MEMORY_DEFAULT_KEY,
    get_cartesian_product,
)
from omni_flow.data_flow.global_params_memory_pool.slots_manager import (
    LevelStorage,
    SlotsManager,
)


_FULL = (PAGE_MEMORY_DEFAULT_KEY,)


class _CpuPagedMemory:
    """Minimal page memory with the production full-page map convention."""

    def __init__(
        self,
        name: str,
        field: str,
        *,
        page_count: int = 4,
        page_size: int = 2,
        mid_shape: Sequence[int] = (1,),
        slice_names: Sequence[str] = (PAGE_MEMORY_DEFAULT_KEY,),
        post_shape: Sequence[int] = (3,),
        storage_level: str = "l1",
    ) -> None:
        self.name = name
        self.device = "cpu"
        self.page_count = page_count
        self.storage_level = storage_level
        self.layout_meta = LayoutMeta(
            sub_names_list=[[field]],
            page_size=page_size,
            mid_shape=tuple(mid_shape),
            slice_names_list=[list(slice_names)],
            post_shape=tuple(post_shape),
            dtype=torch.float32,
            first_n_token_for_dummy_output=0,
            sliding_window_size=-1,
            device="cpu",
        )
        page_shape = (
            page_count,
            page_size,
            *tuple(mid_shape),
            len(slice_names),
            *tuple(post_shape),
        )
        self.pages = torch.zeros(page_shape, dtype=torch.float32)

    def get_slice_tensor(
        self,
        sub_names_list,
        page_idx_list,
        slice_names_list,
        return_alloc_info=False,
    ):
        assert not return_alloc_info
        assert slice_names_list is None
        own_sub = tuple(self.layout_meta.sub_names_list[0])
        if sub_names_list is not None:
            requested = {
                tuple(values)
                for values in get_cartesian_product(sub_names_list)
            }
            if own_sub not in requested:
                return {}
        return {
            (own_sub, slot_id, _FULL): [self.pages[slot_id]]
            for slot_id in page_idx_list
        }


def _make_storage(
    name: str,
    memories: Iterable[_CpuPagedMemory],
    *,
    storage_level: str,
) -> LevelStorage:
    memories = list(memories)
    assert memories
    storage = LevelStorage(
        name=name,
        page_count=memories[0].page_count,
        page_size=memories[0].layout_meta.page_size,
        device="cpu",
        storage_level=storage_level,
        tinylfu_width=32,
        tinylfu_decay=100,
    )
    for memory in memories:
        storage.add_paged_memory(memory)
    return storage


def _bind_page(
    storage: LevelStorage,
    page_id: int,
    slot_id: int,
    *,
    valid_locations=None,
) -> None:
    storage.free_slots.remove(slot_id)
    storage.publish(
        [slot_id], [page_id], writer_device_indices=valid_locations)


def _reserve_upload_target(
    storage: LevelStorage, slot_id: int, req_id: str,
) -> None:
    storage.free_slots.remove(slot_id)
    storage.slot_refs[slot_id].compute_ref_ids.add(req_id)


def _search_info(fields: Sequence[str], page_id: int) -> Dict[int, Dict]:
    return {
        page_id: {
            "sub_names_tuple": tuple((field,) for field in fields),
            "sub_slice_tuple": _FULL,
            "data_keys": [((field,), _FULL, 0) for field in fields],
        }
    }


def test_group_layout_id_tracks_incremental_memory_registration() -> None:
    first = _CpuPagedMemory("layout-a", "field_a")
    second = _CpuPagedMemory("layout-b", "field_b")
    storage = _make_storage("incremental-layout", [first], storage_level="l1")

    first_id = storage.get_group_layout_id()
    storage.add_paged_memory(second)
    final_id = storage.get_group_layout_id()

    assert final_id != first_id
    assert final_id == LayoutMeta.compute_group_layout_id(
        [first.layout_meta, second.layout_meta]
    )


def test_group_layout_id_read_is_linearized_with_registration(monkeypatch) -> None:
    first = _CpuPagedMemory("layout-race-a", "field_a")
    second = _CpuPagedMemory("layout-race-b", "field_b")
    storage = _make_storage("layout-race", [first], storage_level="l1")
    compute_entered = threading.Event()
    release_compute = threading.Event()
    append_started = threading.Event()
    append_finished = threading.Event()
    original_compute = LayoutMeta.compute_group_layout_id

    def blocking_compute(layout_metas):
        compute_entered.set()
        assert release_compute.wait(timeout=2)
        return original_compute(layout_metas)

    monkeypatch.setattr(
        LayoutMeta,
        "compute_group_layout_id",
        staticmethod(blocking_compute),
    )

    getter = threading.Thread(target=storage.get_group_layout_id)
    getter.start()
    assert compute_entered.wait(timeout=2)

    def append_second() -> None:
        append_started.set()
        storage.add_paged_memory(second)
        append_finished.set()

    appender = threading.Thread(target=append_second)
    appender.start()
    assert append_started.wait(timeout=2)
    # Give the old, unlocked getter interleaving enough time to append B and
    # invalidate the cache before the A-only hash is written back.  With the
    # fixed getter, registration waits on the same LevelStorage lock.
    append_finished.wait(timeout=0.2)
    release_compute.set()
    getter.join(timeout=2)
    appender.join(timeout=2)
    assert not getter.is_alive()
    assert not appender.is_alive()

    final_id = storage.get_group_layout_id()
    assert final_id == original_compute([first.layout_meta, second.layout_meta])


def test_qwen_real_page_shape_round_trips_through_universal_layout() -> None:
    """Qwen uses M=(1), S=(8 heads), P=(128), not ``(T, 8, 1, D)``."""

    page_size = 4
    num_heads = 8
    head_dim = 16
    page_id = 7001
    source_slot = 3
    lower_slot = 1
    restored_slot = 2
    req_id = "qwen-codec-roundtrip"

    source = _CpuPagedMemory(
        "qwen-source", "k_buffer_0",
        page_size=page_size,
        mid_shape=(1,),
        slice_names=tuple(str(i) for i in range(num_heads)),
        post_shape=(head_dim,),
        storage_level="l1",
    )
    lower = _CpuPagedMemory(
        "qwen-lower", "k_buffer_0",
        page_size=page_size,
        mid_shape=(1,),
        slice_names=tuple(str(i) for i in range(num_heads)),
        post_shape=(head_dim,),
        storage_level="l2",
    )
    restored = _CpuPagedMemory(
        "qwen-restored", "k_buffer_0",
        page_size=page_size,
        mid_shape=(1,),
        slice_names=tuple(str(i) for i in range(num_heads)),
        post_shape=(head_dim,),
        storage_level="l1",
    )
    source_storage = _make_storage(
        "qwen-l1-source", [source], storage_level="l1")
    lower_storage = _make_storage(
        "qwen-l2", [lower], storage_level="l2")
    restored_storage = _make_storage(
        "qwen-l1-restored", [restored], storage_level="l1")
    _bind_page(source_storage, page_id, source_slot, valid_locations={0})
    lower_storage.free_slots.remove(lower_slot)

    logical_page = torch.arange(
        page_size * num_heads * head_dim, dtype=torch.float32,
    ).reshape(page_size, 1, num_heads, head_dim)
    source.pages[source_slot].copy_(logical_page)

    offload_done = lower_storage.offload(
        page_ids=[page_id],
        slots=[lower_slot],
        last_access_times=[1.0],
        pre_paged_memories=source_storage.paged_memory_list,
        cur_slots=[source_slot],
        stream=None,
        pre_storage=source_storage,
    )
    offload_done(None)

    # B[t,o,h,d] -> U[h,nl=0,o,t,d].  Lower PagedMemory keeps the logical
    # tensor shape, so compare its physical flat bytes with U's flat bytes.
    expected_universal = (
        logical_page.reshape(page_size, 1, num_heads, head_dim)
        .permute(2, 1, 0, 3)
        .unsqueeze(1)
        .contiguous()
    )
    assert torch.equal(
        lower.pages[lower_slot].reshape(-1),
        expected_universal.reshape(-1),
    )

    _reserve_upload_target(restored_storage, restored_slot, req_id)
    matched, upload_done = lower_storage.match_and_upload(
        page_ids=[page_id],
        slots=[restored_slot],
        l1_paged_memories=restored_storage.paged_memory_list,
        stream=None,
        l1_storage=restored_storage,
        req_id=req_id,
    )
    assert matched == [page_id]
    assert upload_done is not None
    upload_done(None)
    restored_storage.commit_uploaded_slots(
        [restored_slot], [page_id], 2.0, req_id=req_id,
        valid_locations=upload_done._omni_flow_destination_locations,
        loading_task_id=upload_done._omni_flow_loading_task_id,
    )
    assert torch.equal(restored.pages[restored_slot], logical_page)


def test_mid_outer_axis_round_trips_through_universal_layout() -> None:
    """``mid_shape=(2,)`` still needs a codec when the slice axis is scalar."""

    page_size = 3
    num_outer = 2
    head_dim = 3
    page_id = 7002
    source_slot = 3
    lower_slot = 1
    restored_slot = 2
    req_id = "mid-outer-codec-roundtrip"

    source = _CpuPagedMemory(
        "mid-source", "kv_buffer_0",
        page_size=page_size,
        mid_shape=(num_outer,),
        slice_names=("only",),
        post_shape=(head_dim,),
        storage_level="l1",
    )
    lower = _CpuPagedMemory(
        "mid-lower", "kv_buffer_0",
        page_size=page_size,
        mid_shape=(num_outer,),
        slice_names=("only",),
        post_shape=(head_dim,),
        storage_level="l2",
    )
    restored = _CpuPagedMemory(
        "mid-restored", "kv_buffer_0",
        page_size=page_size,
        mid_shape=(num_outer,),
        slice_names=("only",),
        post_shape=(head_dim,),
        storage_level="l1",
    )
    source_storage = _make_storage(
        "mid-l1-source", [source], storage_level="l1")
    lower_storage = _make_storage(
        "mid-l2", [lower], storage_level="l2")
    restored_storage = _make_storage(
        "mid-l1-restored", [restored], storage_level="l1")
    _bind_page(source_storage, page_id, source_slot, valid_locations={0})
    lower_storage.free_slots.remove(lower_slot)

    logical_page = torch.arange(
        page_size * num_outer * head_dim, dtype=torch.float32,
    ).reshape(page_size, num_outer, 1, head_dim)
    source.pages[source_slot].copy_(logical_page)

    offload_done = lower_storage.offload(
        page_ids=[page_id],
        slots=[lower_slot],
        last_access_times=[1.0],
        pre_paged_memories=source_storage.paged_memory_list,
        cur_slots=[source_slot],
        stream=None,
        pre_storage=source_storage,
    )
    offload_done(None)

    expected_universal = (
        logical_page.reshape(page_size, num_outer, 1, head_dim)
        .permute(2, 1, 0, 3)
        .unsqueeze(1)
        .contiguous()
    )
    lower_flat = lower.pages[lower_slot].reshape(-1)
    assert torch.equal(lower_flat, expected_universal.reshape(-1))
    assert not torch.equal(lower_flat, logical_page.reshape(-1))

    _reserve_upload_target(restored_storage, restored_slot, req_id)
    matched, upload_done = lower_storage.match_and_upload(
        page_ids=[page_id],
        slots=[restored_slot],
        l1_paged_memories=restored_storage.paged_memory_list,
        stream=None,
        l1_storage=restored_storage,
        req_id=req_id,
    )
    assert matched == [page_id]
    assert upload_done is not None
    upload_done(None)
    restored_storage.commit_uploaded_slots(
        [restored_slot], [page_id], 2.0, req_id=req_id,
        valid_locations=upload_done._omni_flow_destination_locations,
        loading_task_id=upload_done._omni_flow_loading_task_id,
    )
    assert torch.equal(restored.pages[restored_slot], logical_page)


def _layout(field: str, heads: Sequence[str]) -> LayoutMeta:
    return LayoutMeta(
        sub_names_list=[[field]],
        page_size=2,
        mid_shape=(1,),
        slice_names_list=[list(heads)],
        post_shape=(4,),
        dtype=torch.float32,
        first_n_token_for_dummy_output=0,
        sliding_window_size=-1,
        device="cpu",
    )


class _FakeMetaManager:
    def __init__(self, receiver_layouts, source_layouts, page_id: int) -> None:
        self.layouts = {
            "receiver": list(receiver_layouts),
            "source": list(source_layouts),
        }
        self.page_id = page_id
        self.released = False

    def get_page_providers(self, **_kwargs):
        return {
            self.page_id: {
                "lid": "source",
                "ip_port": "127.0.0.1:19091",
            }
        }

    def get_layout(self, *, param_name, layout_id):
        del param_name
        return self.layouts.get(layout_id)

    def release_page_provider_lock(self, **_kwargs):
        self.released = True


class _FakeHttpServer:
    def __init__(self) -> None:
        self.loop = None
        self.requests: List[Dict] = []

    async def send_request(self, **kwargs):
        self.requests.append(kwargs)
        await asyncio.sleep(0)
        method = kwargs["json_data"]["method"]
        if method == "prepare_batch_copy":
            return {
                "result": {
                    "success": True,
                    "result": {"admission_token": "fake-admission-token"},
                }
            }
        assert method == "batch_copy"
        return self.batch_copy_response(kwargs)

    def batch_copy_response(self, _request):
        return {"result": {"success": True, "result": 0}}


def _remote_lookup(
    receiver_layouts: Sequence[LayoutMeta],
    source_layouts: Sequence[LayoutMeta],
    tensor_map,
    *,
    page_id: int = 8001,
    slot_id: int = 1,
    sub_names_list=None,
):
    pool = object.__new__(GlobalParamsPoolMixin)
    pool.global_params_meta_manager = _FakeMetaManager(
        receiver_layouts, source_layouts, page_id)
    pool.http_server = _FakeHttpServer()
    pool.transfer_engine = SimpleNamespace(get_session_id=lambda: "test-session")
    pool.ip = "127.0.0.1"
    pool.port = 19090
    pool.role_name = "test-role"
    matched, callback = pool._global_params_search_and_copy(
        [page_id], [slot_id], "kv_cache", None, tensor_map,
        layout_ids=["receiver"],
        sub_names_list=sub_names_list,
    )
    callback(None)
    assert pool.global_params_meta_manager.released
    batch_requests = [
        request for request in pool.http_server.requests
        if request["json_data"]["method"] == "batch_copy"
    ]
    return matched, batch_requests


def _full_tensor_map(
    layouts: Sequence[LayoutMeta], *, slot_id: int = 1,
):
    result = {}
    for layout in layouts:
        for combine in get_cartesian_product(layout.sub_names_list):
            key = (tuple(combine), slot_id, _FULL)
            result.setdefault(key, []).append(torch.zeros(8, dtype=torch.float32))
    return result


def test_remote_admission_ignores_return_field_filter_and_sends_full_page() -> None:
    layouts = [
        _layout("history_input_embs", ("full",)),
        _layout("history_input_ids", ("full",)),
        _layout("history_input_hash_ids", ("full",)),
    ]
    matched, requests = _remote_lookup(
        layouts,
        layouts,
        _full_tensor_map(layouts),
        sub_names_list=[["history_input_hash_ids"]],
    )
    assert matched == [8001]
    assert len(requests) == 1
    page_info = requests[0]["json_data"]["params"]["page_info_map"][8001]
    sent_fields = {
        _decode_data_ptr_key(encoded_key)[0][0]
        for encoded_key in page_info["data_ptr"]
    }
    assert sent_fields == {
        "history_input_embs",
        "history_input_ids",
        "history_input_hash_ids",
    }


@pytest.mark.parametrize(
    "source_order",
    [
        ("A", "A", "B", "B"),
        ("A", "B", "A", "B"),
    ],
    ids=("replica-same-order", "replica-interleaved-order"),
)
def test_remote_replica_layout_is_a_whole_page_miss(source_order) -> None:
    layout_by_name = {
        "A": _layout("kv_buffer_0", ("0", "1")),
        "B": _layout("kv_buffer_0", ("2", "3")),
    }
    receiver = [
        layout_by_name[name] for name in ("A", "A", "B", "B")
    ]
    source = [layout_by_name[name] for name in source_order]
    matched, requests = _remote_lookup(
        receiver, source, _full_tensor_map(receiver))
    assert matched == []
    assert requests == []


def test_remote_exact_ordered_non_replica_layout_can_succeed() -> None:
    layouts = [
        _layout("kv_buffer_0", ("0", "1")),
        _layout("kv_buffer_0", ("2", "3")),
    ]
    matched, requests = _remote_lookup(
        layouts, layouts, _full_tensor_map(layouts))
    assert matched == [8001]
    assert len(requests) == 1
    page_info = requests[0]["json_data"]["params"]["page_info_map"][8001]
    assert len(page_info["data_ptr"]) == 2


@pytest.mark.parametrize("mismatch", ["missing", "extra"])
def test_remote_receiver_tensor_map_layout_mismatch_is_a_whole_page_miss(
    mismatch: str,
) -> None:
    layouts = [
        _layout("field_a", ("full",)),
        _layout("field_b", ("full",)),
    ]
    tensor_map = _full_tensor_map(layouts)
    if mismatch == "missing":
        tensor_map.pop((("field_b",), 1, _FULL))
    else:
        tensor_map[(("field_extra",), 1, _FULL)] = [
            torch.zeros(8, dtype=torch.float32)
        ]

    matched, requests = _remote_lookup(layouts, layouts, tensor_map)

    assert matched == []
    assert requests == []


def test_negative_batch_copy_result_is_unknown_not_a_publishable_hit() -> None:
    layouts = [_layout("kv_buffer_0", ("0", "1"))]
    page_id = 8002

    class _NegativeResultHttpServer(_FakeHttpServer):
        def batch_copy_response(self, _request):
            # MemoryManager.batch_copy wraps a transfer-engine ret<0 in an
            # otherwise successful RPC envelope.
            return {"result": {"success": True, "result": -5}}

    pool = object.__new__(GlobalParamsPoolMixin)
    pool.global_params_meta_manager = _FakeMetaManager(
        layouts, layouts, page_id)
    pool.http_server = _NegativeResultHttpServer()
    pool.transfer_engine = SimpleNamespace(
        get_session_id=lambda: "test-session")
    pool.ip = "127.0.0.1"
    pool.port = 19090
    pool.role_name = "test-role"

    matched, callback = pool._global_params_search_and_copy(
        [page_id], [1], "kv_cache", None, _full_tensor_map(layouts),
        layout_ids=["receiver"], sub_names_list=None,
    )
    assert matched == [page_id]
    callback(None)

    assert matched == [None]
    assert callback._omni_flow_unknown_page_ids == {page_id}
    assert pool.global_params_meta_manager.released


def _run_remote_completion_response(response, *, page_id: int = 8004):
    layouts = [_layout("kv_buffer_0", ("0", "1"))]

    class _StaticResultHttpServer(_FakeHttpServer):
        def batch_copy_response(self, _request):
            return response

    pool = object.__new__(GlobalParamsPoolMixin)
    pool.global_params_meta_manager = _FakeMetaManager(
        layouts, layouts, page_id)
    pool.http_server = _StaticResultHttpServer()
    pool.transfer_engine = SimpleNamespace(
        get_session_id=lambda: "test-session")
    pool.ip = "127.0.0.1"
    pool.port = 19090
    pool.role_name = "test-role"
    matched, callback = pool._global_params_search_and_copy(
        [page_id], [1], "kv_cache", None, _full_tensor_map(layouts),
        layout_ids=["receiver"], sub_names_list=None,
    )
    callback(None)
    assert pool.global_params_meta_manager.released
    return matched, callback


def test_remote_completion_exact_zero_is_the_only_publishable_success() -> None:
    page_id = 8004
    matched, callback = _run_remote_completion_response(
        {"result": {"success": True, "result": 0}}, page_id=page_id)

    assert matched == [page_id]
    assert callback._omni_flow_unknown_page_ids == set()
    assert callback._omni_flow_known_failed_page_ids == set()


def test_remote_completion_retryable_missing_is_a_known_miss() -> None:
    page_id = 8005
    matched, callback = _run_remote_completion_response(
        {
            "result": {
                "success": True,
                "result": {"retryable_missing_page_ids": [page_id]},
            }
        },
        page_id=page_id,
    )

    assert matched == [None]
    assert callback._omni_flow_known_failed_page_ids == {page_id}
    assert callback._omni_flow_unknown_page_ids == set()


@pytest.mark.parametrize(
    "response",
    [
        None,
        {},
        {"result": {"result": 0}},
        {"result": {"success": True, "result": "0"}},
        {"result": {"success": True, "result": 1}},
    ],
    ids=("none", "empty-dict", "missing-success", "string", "positive-int"),
)
def test_remote_completion_malformed_response_is_unknown(response) -> None:
    page_id = 8006
    matched, callback = _run_remote_completion_response(
        response, page_id=page_id)

    assert matched == [None]
    assert callback._omni_flow_unknown_page_ids == {page_id}
    assert callback._omni_flow_known_failed_page_ids == set()


def test_remote_prelaunch_layout_error_releases_provider_lock_once() -> None:
    layouts = [_layout("kv_buffer_0", ("0", "1"))]
    page_id = 8007

    class _LayoutFailureMetaManager(_FakeMetaManager):
        def __init__(self):
            super().__init__(layouts, layouts, page_id)
            self.release_count = 0

        def get_layout(self, *, param_name, layout_id):
            del param_name, layout_id
            raise RuntimeError("invalid provider layout")

        def release_page_provider_lock(self, **_kwargs):
            self.release_count += 1

    pool = object.__new__(GlobalParamsPoolMixin)
    meta = _LayoutFailureMetaManager()
    pool.global_params_meta_manager = meta
    pool.http_server = _FakeHttpServer()
    pool.transfer_engine = SimpleNamespace(
        get_session_id=lambda: "test-session")
    pool.ip = "127.0.0.1"
    pool.port = 19090
    pool.role_name = "test-role"

    with pytest.raises(RuntimeError, match="invalid provider layout"):
        pool._global_params_search_and_copy(
            [page_id], [1], "kv_cache", None, _full_tensor_map(layouts),
            layout_ids=["receiver"], sub_names_list=None,
        )

    assert meta.release_count == 1
    assert pool.http_server.requests == []


def test_remote_normal_callback_releases_provider_lock_exactly_once() -> None:
    layouts = [_layout("kv_buffer_0", ("0", "1"))]
    page_id = 8008

    class _CountingMetaManager(_FakeMetaManager):
        def __init__(self):
            super().__init__(layouts, layouts, page_id)
            self.release_count = 0

        def release_page_provider_lock(self, **_kwargs):
            self.release_count += 1

    pool = object.__new__(GlobalParamsPoolMixin)
    meta = _CountingMetaManager()
    pool.global_params_meta_manager = meta
    pool.http_server = _FakeHttpServer()
    pool.transfer_engine = SimpleNamespace(
        get_session_id=lambda: "test-session")
    pool.ip = "127.0.0.1"
    pool.port = 19090
    pool.role_name = "test-role"

    matched, callback = pool._global_params_search_and_copy(
        [page_id], [1], "kv_cache", None, _full_tensor_map(layouts),
        layout_ids=["receiver"], sub_names_list=None,
    )
    assert matched == [page_id]
    assert meta.release_count == 0

    callback(None)
    callback(None)
    assert meta.release_count == 1


def test_remote_partial_eager_launch_defers_provider_release_until_settled(
    monkeypatch,
) -> None:
    first_layout = _layout("field_a", ("full",))
    second_layout = _layout("field_b", ("full",))
    layouts = [first_layout, second_layout]
    page_id = 8009

    class _TwoPeerMetaManager(_FakeMetaManager):
        def __init__(self):
            super().__init__(layouts, layouts, page_id)
            self.layouts = {
                "receiver": layouts,
                "source-a": [first_layout],
                "source-b": [second_layout],
            }
            self.release_count = 0

        def get_page_providers(self, **_kwargs):
            return {
                page_id: {
                    "lid": "source-a",
                    "ip_port": "127.0.0.1:19091",
                    "locked_provs": [
                        ("source-a", "127.0.0.1:19091"),
                        ("source-b", "127.0.0.1:19092"),
                    ],
                }
            }

        def release_page_provider_lock(self, **_kwargs):
            self.release_count += 1

    class _RunningLoop:
        @staticmethod
        def is_running():
            return True

    http_server = _FakeHttpServer()
    http_server.loop = _RunningLoop()
    first_task = Future()
    launch_count = 0

    def partial_launch(coro, _loop):
        nonlocal launch_count
        launch_count += 1
        coro.close()
        if launch_count == 1:
            return first_task
        raise RuntimeError("second eager launch failed")

    monkeypatch.setattr(
        asyncio, "run_coroutine_threadsafe", partial_launch)
    pool = object.__new__(GlobalParamsPoolMixin)
    meta = _TwoPeerMetaManager()
    pool.global_params_meta_manager = meta
    pool.http_server = http_server
    pool.transfer_engine = SimpleNamespace(
        get_session_id=lambda: "test-session")
    pool.ip = "127.0.0.1"
    pool.port = 19090
    pool.role_name = "test-role"

    with pytest.raises(RuntimeError, match="second eager launch failed"):
        pool._global_params_search_and_copy(
            [page_id], [1], "kv_cache", None, _full_tensor_map(layouts),
            layout_ids=["receiver"], sub_names_list=None,
        )

    assert launch_count == 2
    assert meta.release_count == 0
    first_task.set_result({"result": {"success": True, "result": 0}})
    assert meta.release_count == 1


def test_remote_callback_classification_error_still_releases_provider_lock_once() -> None:
    layouts = [_layout("kv_buffer_0", ("0", "1"))]
    page_id = 8003

    class _CountingMetaManager(_FakeMetaManager):
        def __init__(self):
            super().__init__(layouts, layouts, page_id)
            self.release_count = 0

        def release_page_provider_lock(self, **_kwargs):
            self.release_count += 1

    class _ExplodingResponse(dict):
        def get(self, *_args, **_kwargs):
            raise RuntimeError("classification exploded")

    class _MalformedResultHttpServer(_FakeHttpServer):
        def batch_copy_response(self, _request):
            # Force an exception inside result classification after transport
            # completion to prove the provider lease is released in finally.
            return _ExplodingResponse()

    pool = object.__new__(GlobalParamsPoolMixin)
    meta = _CountingMetaManager()
    pool.global_params_meta_manager = meta
    pool.http_server = _MalformedResultHttpServer()
    pool.transfer_engine = SimpleNamespace(
        get_session_id=lambda: "test-session")
    pool.ip = "127.0.0.1"
    pool.port = 19090
    pool.role_name = "test-role"

    _matched, callback = pool._global_params_search_and_copy(
        [page_id], [1], "kv_cache", None, _full_tensor_map(layouts),
        layout_ids=["receiver"], sub_names_list=None,
    )
    with pytest.raises(RuntimeError, match="classification exploded"):
        callback(None)

    assert meta.release_count == 1


def test_remote_provider_does_not_fall_back_to_lower_universal_tier() -> None:
    page_id = 9001
    l1_memory = _CpuPagedMemory("provider-l1", "kv_buffer_0", storage_level="l1")
    l2_memory = _CpuPagedMemory("provider-l2", "kv_buffer_0", storage_level="l2")
    l1 = _make_storage("provider-l1", [l1_memory], storage_level="l1")
    l2 = _make_storage("provider-l2", [l2_memory], storage_level="l2")
    _bind_page(l2, page_id, 1, valid_locations={0})
    manager = SlotsManager("provider", "l1", register_interval=0)
    manager.storages = [l1, l2]

    tensor_map, leases, task_id = manager.search_for_transfer(
        _search_info(("kv_buffer_0",), page_id))
    try:
        assert page_id not in tensor_map
    finally:
        manager.free_for_transfer(leases, task_id=task_id)


def test_remote_provider_rejects_partial_l1_residency() -> None:
    page_id = 9002
    memories = [
        _CpuPagedMemory("provider-a", "field_a", storage_level="l1"),
        _CpuPagedMemory("provider-b", "field_b", storage_level="l1"),
    ]
    l1 = _make_storage("provider-l1", memories, storage_level="l1")
    _bind_page(l1, page_id, 1, valid_locations={0})
    manager = SlotsManager("provider", "l1", register_interval=0)
    manager.storages = [l1]

    tensor_map, leases, task_id = manager.search_for_transfer(
        _search_info(("field_a", "field_b"), page_id))
    try:
        assert page_id not in tensor_map
    finally:
        manager.free_for_transfer(leases, task_id=task_id)


def test_remote_provider_accepts_exact_full_l1_residency() -> None:
    page_id = 9003
    memories = [
        _CpuPagedMemory("provider-a", "field_a", storage_level="l1"),
        _CpuPagedMemory("provider-b", "field_b", storage_level="l1"),
    ]
    l1 = _make_storage("provider-l1", memories, storage_level="l1")
    _bind_page(l1, page_id, 1, valid_locations={0, 1})
    manager = SlotsManager("provider", "l1", register_interval=0)
    manager.storages = [l1]

    tensor_map, leases, task_id = manager.search_for_transfer(
        _search_info(("field_a", "field_b"), page_id))
    try:
        assert set(tensor_map[page_id]) == {
            (("field_a",), _FULL, 0),
            (("field_b",), _FULL, 0),
        }
    finally:
        manager.free_for_transfer(leases, task_id=task_id)


def test_remote_schema_change_before_commit_retries_refreshed_schema() -> None:
    page_id = 9101
    req_id = "remote-schema-toctou"
    first = _CpuPagedMemory("receiver-a", "field_a", storage_level="l1")
    added = _CpuPagedMemory("receiver-b", "field_b", storage_level="l1")
    l1 = _make_storage("receiver", [first], storage_level="l1")
    first_layout_id = l1.get_group_layout_id()
    publications = []
    observations = []

    def remote_get(
        page_ids, slots, _name, paged_memory_info, tensor_map, **kwargs,
    ):
        observations.append({
            "layout_id": kwargs["layout_ids"][0],
            "fields": {key[0][0] for key in tensor_map},
            "paged_memory_info_count": len(paged_memory_info),
        })
        for tensor_list in tensor_map.values():
            for tensor in tensor_list:
                tensor.fill_(123)

        # Deterministic TOCTOU: the remote map and layout ID are already fixed
        # to [A], then B is registered before the completed copy is committed.
        if len(observations) == 1:
            l1.add_paged_memory(added)

        def completed(_stream):
            return None

        completed._omni_flow_unknown_page_ids = set()
        completed._omni_flow_known_failed_page_ids = set()
        return list(page_ids), completed

    manager = SlotsManager(
        "receiver",
        "l1",
        meta_server_can_evict_fn=lambda *args, **kwargs: [],
        meta_server_get_fn=remote_get,
        meta_server_public_fn=lambda **kwargs: publications.append(kwargs),
        register_interval=0,
    )
    manager.storages = [l1]

    matched, slots = manager.match_or_alloc(
        [page_id], req_id=req_id,
    )

    assert observations[0] == {
        "layout_id": first_layout_id,
        "fields": {"field_a"},
        "paged_memory_info_count": 1,
    }
    refreshed_layout_id = l1.get_group_layout_id()
    assert refreshed_layout_id != first_layout_id
    assert observations[1] == {
        "layout_id": refreshed_layout_id,
        "fields": {"field_a", "field_b"},
        "paged_memory_info_count": 2,
    }
    assert matched == [page_id]
    assert len(slots) == 1
    assert page_id in l1.page_id_to_slot
    assert len(publications) == 1
    assert all(not ref.loading_task_ids for ref in l1.slot_refs.values())
    assert torch.all(added.pages[slots[0]] == 123)
