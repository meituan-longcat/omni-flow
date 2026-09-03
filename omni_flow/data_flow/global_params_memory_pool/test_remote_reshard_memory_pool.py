"""Requester/provider CPU integration for two-phase remote TP resharding."""

import asyncio
from collections import defaultdict
import copy
import ctypes
import gc
import json
from types import SimpleNamespace
import threading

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
from omni_flow.data_flow.global_params_memory_pool.remote_copy_admission import (
    RemoteCopyAdmissionRegistry,
)
from omni_flow.data_flow.global_params_memory_pool.remote_reshard import (
    CodecDescriptorV1,
)
from omni_flow.data_flow.global_params_memory_pool.remote_staging_buffer import (
    RemoteStagingBufferPool,
)
from omni_flow.data_flow.global_params_memory_pool.transfer_scheduler import (
    TransferScheduler,
)
from omni_flow.data_flow.global_params_memory_pool.slots_manager import (
    SlotsManager,
)


NAME = "remote-reshard-integration"
PAGE_ID = 301
SLOT_ID = 2
SUB = ("kv",)
FULL = (PAGE_MEMORY_DEFAULT_KEY,)
TOKENS = 3
MID = (2,)
POST = (2,)
CHUNK_BYTES = 4096
SOURCE_LID = "source-layout"
RECEIVER_LID = "receiver-layout"
PROVIDER_IP = "10.0.0.1"
PROVIDER_PORT = 18000


def _layout(heads) -> LayoutMeta:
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
    values = torch.arange(
        TOKENS * MID[0] * POST[0], dtype=torch.float32
    ).reshape(TOKENS, *MID, *POST)
    return values + float(_head_number(label) * 1000)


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
    offset = sum((index + 1) * ord(char) for index, char in enumerate(
        semantic_name
    ))
    return (values + float(offset)).to(
        CodecDescriptorV1.l1_from_layout_meta(layout).torch_dtype
    )


def _physical(layout: LayoutMeta, *, fill=None) -> torch.Tensor:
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


def _assert_semantic(tensor: torch.Tensor, layout: LayoutMeta) -> None:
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


class _ProviderSlots:
    def __init__(self, source_layouts):
        self._transfer_scheduler = TransferScheduler()
        self.source_tensors = [_physical(layout) for layout in source_layouts]
        ranks_by_sub = defaultdict(int)
        self.source_map = {}
        for layout, tensor in zip(source_layouts, self.source_tensors):
            sub = _single_sub(layout)
            rank = ranks_by_sub[sub]
            ranks_by_sub[sub] += 1
            self.source_map[(sub, FULL, rank)] = tensor
        self.search_calls = []
        self.free_calls = []
        self.pinned = set()

    def search_for_transfer(self, search_info):
        self.search_calls.append(search_info)
        task_id = f"provider-source-{len(self.search_calls)}"
        self.pinned.add(task_id)
        return {PAGE_ID: dict(self.source_map)}, {"l1": [0]}, task_id

    def free_for_transfer(self, level_slots, task_id=None):
        self.free_calls.append((level_slots, task_id))
        self.pinned.remove(task_id)

    def close(self):
        self._transfer_scheduler.shutdown(wait=True)
        sender_pool = getattr(self, "sender_staging_pool", None)
        if sender_pool is not None:
            sender_pool.close()


class _CpuRdmaEngine:
    def __init__(self):
        self.calls = []

    def batch_transfer_sync(
        self,
        *,
        session_id,
        buffers,
        peer_buffer_addresses,
        lengths,
    ):
        self.calls.append({
            "session_id": session_id,
            "buffers": list(buffers),
            "peer_buffer_addresses": list(peer_buffer_addresses),
            "lengths": list(lengths),
        })
        for source, destination, length in zip(
            buffers, peer_buffer_addresses, lengths
        ):
            ctypes.memmove(int(destination), int(source), int(length))
        return 0


class _Meta:
    def __init__(self, source_layouts, target_layouts):
        self.layouts = {
            SOURCE_LID: list(source_layouts),
            RECEIVER_LID: list(target_layouts),
        }
        self.page_providers = {}
        self.release_calls = []

    def get_layout(self, *, param_name, layout_id):
        assert param_name == NAME
        return self.layouts.get(layout_id)

    def get_page_providers(
        self, *, param_name, page_ids, acquire_lock, layout_ids,
    ):
        assert param_name == NAME
        assert list(page_ids) == [PAGE_ID]
        assert acquire_lock is True
        assert list(layout_ids) == [RECEIVER_LID]
        return self.page_providers

    def release_page_provider_lock(self, *, param_name, page_providers):
        assert param_name == NAME
        assert page_providers is self.page_providers
        self.release_calls.append(True)


class _RequesterEngine:
    @staticmethod
    def get_session_id():
        return "requester-transfer-session"


class _LoopbackHttp:
    """RPC envelope which dispatches both phases to a provider MemoryPool."""

    def __init__(self, provider):
        self.providers = (
            dict(provider) if isinstance(provider, dict) else None
        )
        self.provider = (
            next(iter(self.providers.values()))
            if self.providers is not None else provider
        )
        self.loop = None
        self.requests = []

    async def send_request(self, **kwargs):
        self.requests.append(kwargs)
        await asyncio.sleep(0)
        provider = (
            self.providers[kwargs["host"]]
            if self.providers is not None else self.provider
        )
        request = kwargs["json_data"]
        method = request["method"]
        params = request["params"]
        if method == "prepare_batch_copy":
            result = GlobalParamsPoolMixin.prepare_batch_copy(
                provider,
                request["role_name"],
                request["instance_id"],
                **params,
            )
        elif method == "batch_copy":
            result = GlobalParamsPoolMixin.batch_copy(
                provider,
                request["role_name"],
                request["instance_id"],
                **params,
            )
        else:
            raise AssertionError(f"unexpected loopback method {method}")
        return {"result": {"success": True, "result": result}}


class _TamperSenderPhaseTwoHttp(_LoopbackHttp):
    async def send_request(self, **kwargs):
        request = kwargs["json_data"]
        if request["method"] == "batch_copy":
            kwargs = dict(kwargs)
            request = copy.deepcopy(request)
            page_info = request["params"]["page_info_map"][PAGE_ID]
            page_info["sender_reshard_request_id"] = "tampered-token-binding"
            kwargs["json_data"] = request
        return await super().send_request(**kwargs)


def _provider_harness(source_layouts, *, ip=PROVIDER_IP, pool_chunks=2):
    provider_slots = _ProviderSlots(source_layouts)
    provider_engine = _CpuRdmaEngine()
    provider = object.__new__(GlobalParamsPoolMixin)
    provider.ip = ip
    provider.port = PROVIDER_PORT
    provider.local_paged_mem_pool_lock = threading.Lock()
    provider.local_paged_mem_pool_dict = {NAME: provider_slots}
    provider._remote_copy_admissions = RemoteCopyAdmissionRegistry()
    provider.transfer_engine = provider_engine
    provider_staging_pool = RemoteStagingBufferPool(
        total_bytes=pool_chunks * CHUNK_BYTES,
        chunk_bytes=CHUNK_BYTES,
        devices=["cpu"],
    )
    provider.remote_staging_pool = provider_staging_pool
    provider_slots.sender_staging_pool = provider_staging_pool
    return provider, provider_slots, provider_engine


def _harness(source_layouts, target_layouts, *, pool_chunks=2):
    provider, provider_slots, provider_engine = _provider_harness(
        source_layouts, pool_chunks=pool_chunks
    )

    staging_pool = RemoteStagingBufferPool(
        total_bytes=pool_chunks * CHUNK_BYTES,
        chunk_bytes=CHUNK_BYTES,
        devices=["cpu"],
    )
    requester = object.__new__(GlobalParamsPoolMixin)
    requester.global_params_meta_manager = _Meta(
        source_layouts, target_layouts)
    requester.transfer_engine = _RequesterEngine()
    requester.ip = "10.0.0.2"
    requester.port = 18001
    requester.role_name = "requester"
    requester.remote_staging_pool = staging_pool
    requester.http_server = _LoopbackHttp(provider)

    target_tensors = [_physical(layout, fill=-777.0) for layout in target_layouts]
    tensor_map = defaultdict(list)
    for layout, tensor in zip(target_layouts, target_tensors):
        tensor_map[(_single_sub(layout), SLOT_ID, FULL)].append(tensor)
    tensor_map = dict(tensor_map)
    page_providers = {
        PAGE_ID: {
            "locked_provs": [
                (SOURCE_LID, f"{PROVIDER_IP}:{PROVIDER_PORT}"),
            ],
        },
    }
    requester.global_params_meta_manager.page_providers = page_providers
    return (
        requester,
        provider_slots,
        provider_engine,
        staging_pool,
        tensor_map,
        target_tensors,
        page_providers,
    )


def _prepare(requester, tensor_map, page_providers):
    meta = requester.global_params_meta_manager
    meta.page_providers = page_providers
    meta.release_calls = []
    matched, callback = GlobalParamsPoolMixin._global_params_search_and_copy(
        requester,
        [PAGE_ID],
        [SLOT_ID],
        NAME,
        None,
        tensor_map,
        layout_ids=[RECEIVER_LID],
        sub_names_list=None,
    )
    return matched, callback, meta.release_calls


@pytest.mark.parametrize(
    ("source_layouts", "target_layouts"),
    [
        (
            [_layout(["h2", "h0", "h3", "h1"])],
            [_layout(["h3", "h1"]), _layout(["h0", "h2"])],
        ),
        (
            [_layout(["h3", "h1"]), _layout(["h0", "h2"])],
            [_layout(["h1", "h2", "h0", "h3"])],
        ),
        (
            [_layout(["h3", "h1"]), _layout(["h0", "h2"])],
            [
                _layout(["h3"]), _layout(["h1"]),
                _layout(["h0"]), _layout(["h2"]),
            ],
        ),
    ],
    ids=("tp1-to-tp2", "tp2-to-tp1", "tp2-to-tp4"),
)
def test_two_phase_memory_pool_reshard_uses_staging_then_commits_semantics(
    source_layouts,
    target_layouts,
) -> None:
    """The requester advertises staging, provider copies, callback permutes to L1."""

    (
        requester,
        provider_slots,
        provider_engine,
        pool,
        tensor_map,
        target_tensors,
        page_providers,
    ) = _harness(source_layouts, target_layouts)
    backing = pool.buffers[0]
    staging_start = backing.data_ptr()
    staging_end = staging_start + backing.nbytes
    final_addresses = {tensor.data_ptr() for tensor in target_tensors}
    try:
        matched, callback, _release_count = _prepare(
            requester, tensor_map, page_providers)
        assert matched == [PAGE_ID]
        callback(None)
        assert matched == [PAGE_ID]
        assert callback._omni_flow_unknown_page_ids == set()
        assert callback._omni_flow_known_failed_page_ids == set()

        assert [
            request["json_data"]["method"]
            for request in requester.http_server.requests
        ] == ["prepare_batch_copy", "batch_copy"]
        prepare_params = requester.http_server.requests[0][
            "json_data"
        ]["params"]
        assert "page_info_map" not in prepare_params
        assert "data_ptr" not in repr(prepare_params["page_search_info"])
        assert "slot_id" not in repr(prepare_params["page_search_info"])

        descriptor = requester.http_server.requests[1][
            "json_data"
        ]["params"]["page_info_map"][PAGE_ID]
        sender_side = len(source_layouts) < len(target_layouts)
        assert descriptor["transfer_mode"] == (
            "sender_reshard_v1" if sender_side else "reshard_v1"
        )
        transfer_addresses = []
        provider_keys = set()
        for wire_key, tensor_info in descriptor["data_ptr"].items():
            logical = json.loads(wire_key)
            assert logical["kind"] == (
                "sender_reshard_target"
                if sender_side else "remote_reshard_shard"
            )
            assert "rank" not in logical
            transfer_addresses.append(int(tensor_info["data_ptr"]))
            if sender_side:
                assert int(tensor_info["data_ptr"]) in final_addresses
            else:
                assert staging_start <= int(tensor_info["data_ptr"]) < staging_end
                assert int(tensor_info["data_ptr"]) not in final_addresses
                provider_keys.add(_decode_data_ptr_key(
                    tensor_info["provider_key"]))
        prepare_info = prepare_params["page_search_info"][PAGE_ID]
        if sender_side:
            provider_keys = {
                _decode_data_ptr_key(value)
                for value in prepare_info["data_keys"]
            }
            assert "sender_reshard" in prepare_info
            sender_backing = provider_slots.sender_staging_pool.buffers[0]
            sender_start = sender_backing.data_ptr()
            sender_end = sender_start + sender_backing.nbytes
            assert all(
                sender_start <= address < sender_end
                for address in provider_engine.calls[0]["buffers"]
            )
        assert provider_keys == set(provider_slots.source_map)
        assert set(provider_slots.search_calls[0][PAGE_ID]["data_keys"]) == (
            provider_keys
        )
        assert provider_engine.calls[0]["peer_buffer_addresses"] == (
            transfer_addresses
        )

        for tensor, layout in zip(target_tensors, target_layouts):
            _assert_semantic(tensor, layout)
        assert provider_slots.pinned == set()
        assert len(provider_slots.free_calls) == 1
        snapshot = pool.snapshot()["devices"]["cpu"]
        assert snapshot["leased_chunks"] == 0
        assert snapshot["quarantined_chunks"] == 0
        sender_snapshot = provider_slots.sender_staging_pool.snapshot()[
            "devices"
        ]["cpu"]
        assert sender_snapshot["leased_chunks"] == 0
        assert sender_snapshot["quarantined_chunks"] == 0
    finally:
        provider_slots.close()
        pool.close()


def test_multi_peer_tp2_to_tp1_forces_receiver_side_before_dma() -> None:
    """Source atoms split across peers can never select sender permutation."""

    source_a = _layout(["h3", "h1"])
    source_b = _layout(["h0", "h2"])
    target_layouts = [_layout(["h1", "h2", "h0", "h3"])]
    (
        requester,
        original_slots,
        _original_engine,
        pool,
        tensor_map,
        target_tensors,
        _page_providers,
    ) = _harness([source_a, source_b], target_layouts)
    # Replace the single-peer helper with two independent provider processes;
    # each peer owns local TP rank zero for its own group layout.
    original_slots.close()
    provider_a, slots_a, engine_a = _provider_harness(
        [source_a], ip="10.0.0.1"
    )
    provider_b, slots_b, engine_b = _provider_harness(
        [source_b], ip="10.0.0.3"
    )
    requester.http_server = _LoopbackHttp({
        "10.0.0.1": provider_a,
        "10.0.0.3": provider_b,
    })
    source_lid_a = "source-layout-a"
    source_lid_b = "source-layout-b"
    requester.global_params_meta_manager.layouts = {
        source_lid_a: [source_a],
        source_lid_b: [source_b],
        RECEIVER_LID: target_layouts,
    }
    page_providers = {
        PAGE_ID: {
            "locked_provs": [
                (source_lid_a, "10.0.0.1:18000"),
                (source_lid_b, "10.0.0.3:18000"),
            ],
        },
    }
    try:
        matched, callback, _release_count = _prepare(
            requester, tensor_map, page_providers
        )
        assert matched == [PAGE_ID]
        callback(None)

        assert matched == [PAGE_ID]
        assert callback._omni_flow_unknown_page_ids == set()
        assert callback._omni_flow_known_failed_page_ids == set()
        phase_two = [
            request["json_data"]["params"]["page_info_map"][PAGE_ID]
            for request in requester.http_server.requests
            if request["json_data"]["method"] == "batch_copy"
        ]
        assert len(phase_two) == 2
        assert {
            descriptor["transfer_mode"] for descriptor in phase_two
        } == {"reshard_v1"}
        assert all(
            "sender_reshard" not in descriptor for descriptor in phase_two
        )
        assert len(engine_a.calls) == 1
        assert len(engine_b.calls) == 1
        for tensor, layout in zip(target_tensors, target_layouts):
            _assert_semantic(tensor, layout)
        assert slots_a.pinned == set()
        assert slots_b.pinned == set()
        assert len(slots_a.free_calls) == 1
        assert len(slots_b.free_calls) == 1
        snapshot = pool.snapshot()["devices"]["cpu"]
        assert snapshot["leased_chunks"] == 0
        assert snapshot["quarantined_chunks"] == 0
    finally:
        slots_a.close()
        slots_b.close()
        pool.close()


@pytest.mark.parametrize(
    ("source_layouts", "target_layouts"),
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
        ),
    ],
    ids=("mixed-dtype-tp1-to-tp2", "mixed-dtype-tp2-to-tp1"),
)
def test_two_phase_memory_pool_reshard_groups_mixed_dtypes_under_one_lease(
    source_layouts,
    target_layouts,
) -> None:
    """One remote page may atomically carry independently typed TP fields."""

    (
        requester,
        provider_slots,
        provider_engine,
        pool,
        tensor_map,
        target_tensors,
        page_providers,
    ) = _harness(source_layouts, target_layouts, pool_chunks=1)
    try:
        matched, callback, _release_count = _prepare(
            requester, tensor_map, page_providers)
        assert matched == [PAGE_ID]
        callback(None)

        assert callback._omni_flow_unknown_page_ids == set()
        assert callback._omni_flow_known_failed_page_ids == set()
        assert len(provider_engine.calls) == 1
        descriptor = requester.http_server.requests[1][
            "json_data"
        ]["params"]["page_info_map"][PAGE_ID]
        assert {
            CodecDescriptorV1.from_wire(tensor_info["codec"]).dtype
            for tensor_info in descriptor["data_ptr"].values()
        } == {"float32", "int32"}
        if descriptor.get("transfer_mode") != "sender_reshard_v1":
            assert {
                tensor_info["source_layout_id"]
                for tensor_info in descriptor["data_ptr"].values()
            } == {SOURCE_LID}
        prepare_info = requester.http_server.requests[0][
            "json_data"
        ]["params"]["page_search_info"][PAGE_ID]
        assert prepare_info["source_layout_ids"] == [SOURCE_LID]
        assert {
            _decode_data_ptr_key(value)
            for value in prepare_info["data_keys"]
        } == set(provider_slots.source_map)

        for tensor, layout in zip(target_tensors, target_layouts):
            _assert_semantic(tensor, layout)
        assert provider_slots.pinned == set()
        assert len(provider_slots.free_calls) == 1
        snapshot = pool.snapshot()["devices"]["cpu"]
        assert snapshot["leased_chunks"] == 0
        assert snapshot["quarantined_chunks"] == 0
    finally:
        provider_slots.close()
        pool.close()


class _SchemaOnlyStorage:
    storage_level = "l1"

    def __init__(self, current_layout_id):
        self.current_layout_id = current_layout_id
        self.search_calls = []

    def snapshot_layout_schema(self):
        return SimpleNamespace(
            valid_locations=frozenset({0, 1}),
            group_layout_id=self.current_layout_id,
            paged_memories=(object(), object()),
        )

    def search_for_transfer(
        self, page_ids, *, task_id, required_locations,
    ):
        self.search_calls.append((
            list(page_ids), task_id, set(required_locations)))
        return {}


class _LoopHandoffFailure:
    @property
    def loop(self):
        raise RuntimeError("injected RPC loop handoff failure")


class _CallbackLoopHandoffFailure:
    """Fallback loop is available during prepare but fails before gather."""

    def __init__(self, provider):
        self.provider = provider
        self.requests = []
        self.loop_reads = 0

    @property
    def loop(self):
        self.loop_reads += 1
        if self.loop_reads == 1:
            return None
        raise RuntimeError("injected callback loop handoff failure")

    async def send_request(self, **kwargs):
        return await _LoopbackHttp.send_request(self, **kwargs)


def test_provider_rejects_stale_source_layout_rank_reorder_before_lookup() -> None:
    """Equal keys/sizes cannot make a stale physical rank order transferable."""

    advertised_layouts = [
        _layout(["h0", "h2"]),
        _layout(["h1", "h3"]),
    ]
    reordered_layouts = list(reversed(advertised_layouts))
    advertised_layout_id = LayoutMeta.compute_group_layout_id(
        advertised_layouts)
    reordered_layout_id = LayoutMeta.compute_group_layout_id(reordered_layouts)
    assert advertised_layout_id != reordered_layout_id

    storage = _SchemaOnlyStorage(reordered_layout_id)
    slots_manager = SimpleNamespace(storages=[storage])
    tensor_map, level_slots, task_id = SlotsManager.search_for_transfer(
        slots_manager,
        {
            PAGE_ID: {
                "source_layout_ids": [advertised_layout_id],
                "sub_names_tuple": (SUB,),
                "sub_slice_tuple": FULL,
                # The key set is unchanged by reversing the two physical TP
                # ranks; only the bound ordered group layout can detect it.
                "data_keys": [(SUB, FULL, 0), (SUB, FULL, 1)],
            },
        },
        task_id="stale-rank-order",
    )

    assert dict(tensor_map) == {}
    assert dict(level_slots) == {}
    assert task_id == "stale-rank-order"
    assert storage.search_calls == [
        ([], "stale-rank-order", {0, 1}),
    ]


def test_failure_after_staging_bind_before_rpc_handoff_releases_lease() -> None:
    """A synchronous handoff failure owns no DMA and must recycle staging."""

    source_layouts = [_layout(["h0", "h1", "h2", "h3"])]
    target_layouts = [_layout(["h0", "h2"]), _layout(["h1", "h3"])]
    (
        requester,
        provider_slots,
        provider_engine,
        pool,
        tensor_map,
        target_tensors,
        page_providers,
    ) = _harness(source_layouts, target_layouts, pool_chunks=1)
    # Accessing ``loop`` happens after bind_remote_reshard_runtime reserved its
    # fixed lease, but before any coroutine/Future can be handed off.
    requester.http_server = _LoopHandoffFailure()
    try:
        with pytest.raises(RuntimeError, match="loop handoff failure"):
            _prepare(requester, tensor_map, page_providers)

        assert provider_slots.search_calls == []
        assert provider_engine.calls == []
        for tensor in target_tensors:
            torch.testing.assert_close(tensor, torch.full_like(tensor, -777.0))
        snapshot = pool.snapshot()["devices"]["cpu"]
        assert snapshot["free_chunks"] == 1
        assert snapshot["leased_chunks"] == 0
        assert snapshot["quarantined_chunks"] == 0
    finally:
        provider_slots.close()
        pool.close()


def test_fallback_callback_handoff_failure_releases_unlaunched_staging(
    recwarn,
) -> None:
    """A coroutine kept for fallback is not RDMA until callback launches it."""

    source_layouts = [_layout(["h0", "h1", "h2", "h3"])]
    target_layouts = [_layout(["h0", "h2"]), _layout(["h1", "h3"])]
    (
        requester,
        provider_slots,
        provider_engine,
        pool,
        tensor_map,
        target_tensors,
        page_providers,
    ) = _harness(source_layouts, target_layouts, pool_chunks=1)
    provider = requester.http_server.provider
    requester.http_server = _CallbackLoopHandoffFailure(provider)
    try:
        matched, callback, _release_count = _prepare(
            requester, tensor_map, page_providers)
        assert matched == [PAGE_ID]
        assert requester.http_server.requests == []

        with pytest.raises(RuntimeError, match="callback loop handoff failure"):
            callback(None)

        assert provider_slots.search_calls == []
        assert provider_engine.calls == []
        for tensor in target_tensors:
            torch.testing.assert_close(tensor, torch.full_like(tensor, -777.0))
        snapshot = pool.snapshot()["devices"]["cpu"]
        assert snapshot["free_chunks"] == 1
        assert snapshot["leased_chunks"] == 0
        assert snapshot["quarantined_chunks"] == 0
        # The callback owns the fallback coroutine objects.  Terminal cleanup
        # must close those which were never handed to an event loop.
        del callback
        gc.collect()
        assert not [
            warning
            for warning in recwarn
            if "was never awaited" in str(warning.message)
        ]
    finally:
        provider_slots.close()
        pool.close()


def test_sender_staging_capacity_exhaustion_is_known_miss_before_dma() -> None:
    """A full provider arena returns a definite miss without touching L1."""

    source_layouts = [_layout(["h0", "h1", "h2", "h3"])]
    target_layouts = [_layout(["h0", "h2"]), _layout(["h1", "h3"])]
    (
        requester,
        provider_slots,
        provider_engine,
        pool,
        tensor_map,
        target_tensors,
        page_providers,
    ) = _harness(source_layouts, target_layouts, pool_chunks=1)
    sender_pool = provider_slots.sender_staging_pool
    held = sender_pool.reserve(CHUNK_BYTES, device="cpu", timeout=0)
    try:
        matched, callback, _release_count = _prepare(
            requester, tensor_map, page_providers)
        assert matched == [PAGE_ID]
        callback(None)
        assert matched == [None]
        assert callback._omni_flow_known_failed_page_ids == {PAGE_ID}
        assert callback._omni_flow_unknown_page_ids == set()
        assert [
            request["json_data"]["method"]
            for request in requester.http_server.requests
        ] == ["prepare_batch_copy", "batch_copy"]
        assert len(provider_slots.search_calls) == 1
        assert provider_engine.calls == []
        for tensor in target_tensors:
            torch.testing.assert_close(tensor, torch.full_like(tensor, -777.0))
        snapshot = sender_pool.snapshot()["devices"]["cpu"]
        assert snapshot["leased_chunks"] == 1
        assert snapshot["quarantined_chunks"] == 0
    finally:
        sender_pool.release(held)
        provider_slots.close()
        pool.close()


def test_sender_phase_two_must_match_token_bound_placement_before_dma() -> None:
    source_layouts = [_layout(["h0", "h1", "h2", "h3"])]
    target_layouts = [_layout(["h0", "h2"]), _layout(["h1", "h3"])]
    (
        requester,
        provider_slots,
        provider_engine,
        pool,
        tensor_map,
        target_tensors,
        page_providers,
    ) = _harness(source_layouts, target_layouts, pool_chunks=1)
    requester.http_server = _TamperSenderPhaseTwoHttp(
        requester.http_server.provider
    )
    try:
        matched, callback, _release_count = _prepare(
            requester, tensor_map, page_providers
        )
        assert matched == [PAGE_ID]
        callback(None)

        assert matched == [None]
        assert callback._omni_flow_known_failed_page_ids == {PAGE_ID}
        assert callback._omni_flow_unknown_page_ids == set()
        assert provider_engine.calls == []
        assert provider_slots.pinned == set()
        assert len(provider_slots.free_calls) == 1
        assert requester.http_server.provider._remote_copy_admissions.snapshot()[
            "total"
        ] == 0
        for tensor in target_tensors:
            torch.testing.assert_close(
                tensor, torch.full_like(tensor, -777.0)
            )
        sender_snapshot = provider_slots.sender_staging_pool.snapshot()[
            "devices"
        ]["cpu"]
        assert sender_snapshot["leased_chunks"] == 0
        assert sender_snapshot["quarantined_chunks"] == 0
    finally:
        provider_slots.close()
        pool.close()
