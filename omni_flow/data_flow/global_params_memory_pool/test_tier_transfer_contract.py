"""CPU-only contract tests for cross-tier slot transfers.

The physical slot number is an address inside one storage tier.  It is not
part of a tensor component's logical identity.  These tests deliberately use
different source and destination slot numbers and exercise the public
``LevelStorage.offload`` / ``LevelStorage.match_and_upload`` APIs.

They also pin the transaction boundary: an incomplete or failed transfer must
not publish destination metadata, and all temporary I/O leases must be rolled
back.
"""

from __future__ import annotations

from collections import OrderedDict
from contextlib import ExitStack
import threading
import time
from unittest import mock

import pytest
import torch

from omni_flow.data_flow.global_params_memory_pool.layout_meta import LayoutMeta
from omni_flow.data_flow.global_params_memory_pool.paged_memory import (
    PAGE_MEMORY_DEFAULT_KEY,
)
from omni_flow.data_flow.global_params_memory_pool.slots_manager import (
    LevelStorage,
    SlotsManager,
    _LayoutTransferSpec,
    _TransferFenceError,
    _ZeroCopyLayoutConverter,
)
from omni_flow.data_flow.global_params_memory_pool.transfer_plan import (
    TensorEndpoint,
    TransferOp,
)


_SLOTS_MODULE = (
    "omni_flow.data_flow.global_params_memory_pool.slots_manager"
)


class _CpuPagedMemory:
    """Minimal PagedMemory duck type with deterministic CPU-backed pages."""

    def __init__(
        self,
        name: str,
        *,
        components=("layer0",),
        page_count: int = 6,
        page_size: int = 2,
        width: int = 3,
        dtype: torch.dtype = torch.float32,
        storage_level: str = "l2",
        slice_names=(PAGE_MEMORY_DEFAULT_KEY,),
    ) -> None:
        self.name = name
        self.device = "cpu"
        self.page_count = page_count
        self.storage_level = storage_level
        self.layout_meta = LayoutMeta(
            sub_names_list=[list(components)],
            page_size=page_size,
            mid_shape=(),
            slice_names_list=[list(slice_names)],
            post_shape=(width,),
            dtype=dtype,
            first_n_token_for_dummy_output=0,
            sliding_window_size=-1,
            device="cpu",
        )
        self.pages = {
            component: torch.zeros(
                (page_count, page_size, width), dtype=dtype
            )
            for component in components
        }

    def get_slice_tensor(
        self,
        sub_names_list,
        page_idx_list,
        slice_names_list,
        return_alloc_info=False,
    ):
        assert not return_alloc_info
        del sub_names_list, slice_names_list
        return {
            ((component,), slot, (PAGE_MEMORY_DEFAULT_KEY,)): [
                values[slot]
            ]
            for component, values in self.pages.items()
            for slot in page_idx_list
        }


def _make_storage(
    name: str,
    memory: _CpuPagedMemory,
    *,
    storage_level: str,
) -> LevelStorage:
    storage = LevelStorage(
        name=name,
        page_count=memory.page_count,
        page_size=memory.layout_meta.page_size,
        device="cpu",
        storage_level=storage_level,
        tinylfu_width=64,
        tinylfu_decay=100,
    )
    storage.add_paged_memory(memory)
    return storage


def _make_storage_with_memories(
    name: str,
    memories,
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
        tinylfu_width=64,
        tinylfu_decay=100,
    )
    for memory in memories:
        storage.add_paged_memory(memory)
    return storage


def _synchronous_cpu_copy(src_tensors, dst_tensors, stream=None) -> None:
    del stream
    assert len(src_tensors) == len(dst_tensors)
    for src, dst in zip(src_tensors, dst_tensors):
        dst.copy_(src)


def _cpu_transfer_patches(*, copy_impl=_synchronous_cpu_copy):
    """Keep these tests independent of CUDA availability on the test host."""
    stack = ExitStack()
    stack.enter_context(
        mock.patch(f"{_SLOTS_MODULE}.torch.cuda.is_available", return_value=False)
    )
    stack.enter_context(
        mock.patch(f"{_SLOTS_MODULE}.vectorized_copy_kernel", side_effect=copy_impl)
    )
    return stack


def _bind_page(storage: LevelStorage, page_id: int, slot_id: int) -> None:
    storage.free_slots.remove(slot_id)
    storage.publish([slot_id], [page_id])


def _reserve_unbound_slots(storage: LevelStorage, slot_ids) -> None:
    """Mirror slots returned by ``match_and_evict`` to an offload caller."""
    reserved = set(slot_ids)
    storage.free_slots = [
        slot_id for slot_id in storage.free_slots if slot_id not in reserved
    ]


def _assert_no_loading_lease(storage: LevelStorage, slot_id: int) -> None:
    assert storage.slot_refs[slot_id].loading_task_ids == set()


def _assert_no_uploading_lease(storage: LevelStorage, slot_id: int) -> None:
    assert storage.slot_refs[slot_id].uploading_task_ids == set()


def _executor_operation(
    page_id: int,
    source: torch.Tensor,
    destination: torch.Tensor,
) -> TransferOp:
    """Build the smallest valid operation needed by the private executor."""

    return TransferOp(
        page_id=page_id,
        # The executor uses this value only when formatting an error.
        component=f"component-{page_id}",
        source=TensorEndpoint(0, page_id, source, None),
        destination=TensorEndpoint(0, page_id, destination, None),
    )


def test_offload_matches_logical_components_when_slots_differ() -> None:
    src = _CpuPagedMemory("src", components=("layer0", "layer1"), storage_level="l1")
    dst = _CpuPagedMemory("dst", components=("layer0", "layer1"), storage_level="l2")
    dst_storage = _make_storage("dst", dst, storage_level="l2")
    src_slots = [5, 2]
    dst_slots = [1, 4]
    page_ids = [101, 202]
    _reserve_unbound_slots(dst_storage, dst_slots)

    for component_index, component in enumerate(src.pages):
        src.pages[component][src_slots[0]].fill_(10 + component_index)
        src.pages[component][src_slots[1]].fill_(20 + component_index)

    with _cpu_transfer_patches():
        callback = dst_storage.offload(
            page_ids=page_ids,
            slots=dst_slots,
            last_access_times=[1.0, 2.0],
            pre_paged_memories=[src],
            cur_slots=src_slots,
            stream=None,
            pre_storage=None,
        )

    # Bytes can be copied eagerly, but residency is not visible until commit.
    assert not (set(page_ids) & dst_storage.page_id_to_slot.keys())
    for slot_id in dst_slots:
        assert dst_storage.slot_refs[slot_id].page_id is None
        assert dst_storage.slot_refs[slot_id].loading_task_ids
    callback(None)

    assert dst_storage.page_id_to_slot == {101: 1, 202: 4}
    for component in src.pages:
        assert torch.equal(
            dst.pages[component][dst_slots[0]],
            src.pages[component][src_slots[0]],
        )
        assert torch.equal(
            dst.pages[component][dst_slots[1]],
            src.pages[component][src_slots[1]],
        )
    for slot_id in dst_slots:
        _assert_no_loading_lease(dst_storage, slot_id)


def test_upload_matches_logical_components_when_slots_differ() -> None:
    src = _CpuPagedMemory("l2", components=("layer0", "layer1"), storage_level="l2")
    dst = _CpuPagedMemory("l1", components=("layer0", "layer1"), storage_level="l1")
    src_storage = _make_storage("l2", src, storage_level="l2")
    page_id = 303
    src_slot = 4
    dst_slot = 1
    _bind_page(src_storage, page_id, src_slot)

    for component_index, component in enumerate(src.pages):
        src.pages[component][src_slot].fill_(30 + component_index)

    with _cpu_transfer_patches():
        matched, callback = src_storage.match_and_upload(
            page_ids=[page_id],
            slots=[dst_slot],
            l1_paged_memories=[dst],
            stream=None,
            l1_storage=None,
        )

    assert matched == [page_id]
    assert callback is not None
    assert src_storage.slot_refs[src_slot].uploading_task_ids
    callback(None)

    for component in src.pages:
        assert torch.equal(
            dst.pages[component][dst_slot],
            src.pages[component][src_slot],
        )
    assert src_storage.page_id_to_slot == {page_id: src_slot}
    _assert_no_uploading_lease(src_storage, src_slot)


def test_upload_waits_for_transient_lower_tier_page_instead_of_missing() -> None:
    """A concurrent offload/loading lease is a dependency, not a cache miss."""

    src = _CpuPagedMemory("transient-l2", storage_level="l2")
    dst = _CpuPagedMemory("transient-l1", storage_level="l1")
    src_storage = _make_storage("transient-l2", src, storage_level="l2")
    page_id, src_slot, dst_slot = 404, 3, 1
    _bind_page(src_storage, page_id, src_slot)
    src.pages["layer0"][src_slot].fill_(44)
    transient_task = "concurrent-l1-to-l2"
    with src_storage._slot_available_cond:
        src_storage.slot_refs[src_slot].loading_task_ids.add(transient_task)

    result = {}
    started = threading.Event()

    def upload() -> None:
        started.set()
        result["value"] = src_storage.match_and_upload(
            page_ids=[page_id],
            slots=[dst_slot],
            l1_paged_memories=[dst],
            stream=None,
            l1_storage=None,
            blocking=True,
            timeout=1.0,
        )

    worker = threading.Thread(target=upload)
    with _cpu_transfer_patches():
        worker.start()
        assert started.wait(timeout=1)
        time.sleep(0.03)
        assert worker.is_alive()
        with src_storage._slot_available_cond:
            src_storage.slot_refs[src_slot].loading_task_ids.discard(
                transient_task)
            src_storage._slot_available_cond.notify_all()
        worker.join(timeout=1)
        assert not worker.is_alive()

    matched, callback = result["value"]
    assert matched == [page_id]
    assert callback is not None
    callback(None)
    assert torch.equal(
        dst.pages["layer0"][dst_slot], src.pages["layer0"][src_slot])


def test_nonblocking_upload_reports_transient_page_instead_of_falling_through() -> None:
    src = _CpuPagedMemory("transient-nonblocking", storage_level="l2")
    dst = _CpuPagedMemory("transient-target", storage_level="l1")
    storage = _make_storage("transient-nonblocking", src, storage_level="l2")
    page_id, src_slot = 405, 2
    _bind_page(storage, page_id, src_slot)
    with storage._slot_available_cond:
        storage.slot_refs[src_slot].offloading_task_ids.add("moving-to-l3")

    with pytest.raises(RuntimeError, match="transferring"):
        storage.match_and_upload(
            page_ids=[page_id],
            slots=[1],
            l1_paged_memories=[dst],
            stream=None,
            l1_storage=None,
            blocking=False,
            timeout=0,
        )
    assert not storage.slot_refs[src_slot].uploading_task_ids


def test_offload_pairs_paged_memories_by_identity_not_registration_order() -> None:
    src_layer0 = _CpuPagedMemory("src-layer0", components=("layer0",), storage_level="l1")
    src_layer1 = _CpuPagedMemory("src-layer1", components=("layer1",), storage_level="l1")
    # Deliberately reverse destination registration order.
    dst_layer1 = _CpuPagedMemory("dst-layer1", components=("layer1",), storage_level="l2")
    dst_layer0 = _CpuPagedMemory("dst-layer0", components=("layer0",), storage_level="l2")
    src_storage = _make_storage_with_memories(
        "src", [src_layer0, src_layer1], storage_level="l1"
    )
    dst_storage = _make_storage_with_memories(
        "dst", [dst_layer1, dst_layer0], storage_level="l2"
    )
    page_id = 707
    src_slot = 5
    dst_slot = 1
    _bind_page(src_storage, page_id, src_slot)
    src_storage.slot_valid_locations[src_slot] = {0, 1}
    _reserve_unbound_slots(dst_storage, [dst_slot])
    src_layer0.pages["layer0"][src_slot].fill_(70)
    src_layer1.pages["layer1"][src_slot].fill_(71)

    with _cpu_transfer_patches():
        callback = dst_storage.offload(
            page_ids=[page_id],
            slots=[dst_slot],
            last_access_times=[1.0],
            pre_paged_memories=src_storage.paged_memory_list,
            cur_slots=[src_slot],
            stream=None,
            pre_storage=src_storage,
        )
    callback(None)

    assert torch.equal(
        dst_layer0.pages["layer0"][dst_slot],
        src_layer0.pages["layer0"][src_slot],
    )
    assert torch.equal(
        dst_layer1.pages["layer1"][dst_slot],
        src_layer1.pages["layer1"][src_slot],
    )


def test_tp_slice_shards_do_not_fold_during_offload_or_upload() -> None:
    """The same field split by head schema remains two logical TP shards."""

    field = "kv_buffer_0"
    src_heads01 = _CpuPagedMemory(
        "src-heads01", components=(field,), storage_level="l1",
        slice_names=("h0", "h1"),
    )
    src_heads23 = _CpuPagedMemory(
        "src-heads23", components=(field,), storage_level="l1",
        slice_names=("h2", "h3"),
    )
    # Reverse registration at the lower tier. Pairing by list position would
    # swap the two shards while still producing shape-compatible tensors.
    lower_heads23 = _CpuPagedMemory(
        "lower-heads23", components=(field,), storage_level="l2",
        slice_names=("h2", "h3"),
    )
    lower_heads01 = _CpuPagedMemory(
        "lower-heads01", components=(field,), storage_level="l2",
        slice_names=("h0", "h1"),
    )
    restored_heads01 = _CpuPagedMemory(
        "restored-heads01", components=(field,), storage_level="l1",
        slice_names=("h0", "h1"),
    )
    restored_heads23 = _CpuPagedMemory(
        "restored-heads23", components=(field,), storage_level="l1",
        slice_names=("h2", "h3"),
    )
    lower = _make_storage_with_memories(
        "lower", [lower_heads23, lower_heads01], storage_level="l2")

    page_id = 750
    source_slot = 5
    lower_slot = 1
    restored_slot = 4
    src_heads01.pages[field][source_slot].fill_(11)
    src_heads23.pages[field][source_slot].fill_(23)
    _reserve_unbound_slots(lower, [lower_slot])

    with _cpu_transfer_patches():
        offload_done = lower.offload(
            page_ids=[page_id],
            slots=[lower_slot],
            last_access_times=[1.0],
            pre_paged_memories=[src_heads01, src_heads23],
            cur_slots=[source_slot],
            stream=None,
            pre_storage=None,
        )
        offload_done(None)

        matched, upload_done = lower.match_and_upload(
            page_ids=[page_id],
            slots=[restored_slot],
            l1_paged_memories=[restored_heads01, restored_heads23],
            stream=None,
            l1_storage=None,
        )
        assert matched == [page_id]
        assert upload_done is not None
        upload_done(None)

    assert torch.equal(
        lower_heads01.pages[field][lower_slot],
        src_heads01.pages[field][source_slot],
    )
    assert torch.equal(
        lower_heads23.pages[field][lower_slot],
        src_heads23.pages[field][source_slot],
    )
    assert torch.equal(
        restored_heads01.pages[field][restored_slot],
        src_heads01.pages[field][source_slot],
    )
    assert torch.equal(
        restored_heads23.pages[field][restored_slot],
        src_heads23.pages[field][source_slot],
    )


def test_offload_uses_only_valid_pd_replica_and_ignores_poison_copy() -> None:
    poison = _CpuPagedMemory("replica-poison", storage_level="l1")
    owner = _CpuPagedMemory("replica-owner", storage_level="l1")
    dst = _CpuPagedMemory("dst", storage_level="l2")
    src_storage = _make_storage_with_memories(
        "src", [poison, owner], storage_level="l1"
    )
    dst_storage = _make_storage("dst", dst, storage_level="l2")
    page_id = 808
    src_slot = 4
    dst_slot = 1
    _bind_page(src_storage, page_id, src_slot)
    # Both memories have the same logical identity, but only index 1 owns
    # valid bytes for this slot.
    src_storage.slot_valid_locations[src_slot] = {1}
    _reserve_unbound_slots(dst_storage, [dst_slot])
    poison.pages["layer0"][src_slot].fill_(-999)
    owner.pages["layer0"][src_slot].fill_(88)

    with _cpu_transfer_patches():
        callback = dst_storage.offload(
            page_ids=[page_id],
            slots=[dst_slot],
            last_access_times=[1.0],
            pre_paged_memories=src_storage.paged_memory_list,
            cur_slots=[src_slot],
            stream=None,
            pre_storage=src_storage,
        )
    callback(None)

    assert torch.equal(
        dst.pages["layer0"][dst_slot],
        owner.pages["layer0"][src_slot],
    )
    assert not torch.equal(
        dst.pages["layer0"][dst_slot],
        poison.pages["layer0"][src_slot],
    )


def test_upload_broadcasts_one_logical_shard_to_all_pd_replicas() -> None:
    src = _CpuPagedMemory("l2", storage_level="l2")
    dst_replica0 = _CpuPagedMemory("l1-replica0", storage_level="l1")
    dst_replica1 = _CpuPagedMemory("l1-replica1", storage_level="l1")
    src_storage = _make_storage("l2", src, storage_level="l2")
    dst_storage = _make_storage_with_memories(
        "l1", [dst_replica0, dst_replica1], storage_level="l1"
    )
    page_id = 909
    src_slot = 5
    dst_slot = 2
    _bind_page(src_storage, page_id, src_slot)
    _reserve_unbound_slots(dst_storage, [dst_slot])
    src.pages["layer0"][src_slot].fill_(99)
    dst_replica0.pages["layer0"][dst_slot].fill_(-1)
    dst_replica1.pages["layer0"][dst_slot].fill_(-2)

    with _cpu_transfer_patches():
        matched, callback = src_storage.match_and_upload(
            page_ids=[page_id],
            slots=[dst_slot],
            l1_paged_memories=dst_storage.paged_memory_list,
            stream=None,
            l1_storage=dst_storage,
        )
    assert matched == [page_id]
    assert callback is not None
    callback(None)

    expected = src.pages["layer0"][src_slot]
    assert torch.equal(dst_replica0.pages["layer0"][dst_slot], expected)
    assert torch.equal(dst_replica1.pages["layer0"][dst_slot], expected)


def test_l1_full_reuses_evicted_slot_for_l2_upload_hit() -> None:
    l1_memory = _CpuPagedMemory(
        "l1", page_count=2, storage_level="l1")
    l2_memory = _CpuPagedMemory(
        "l2", page_count=4, storage_level="l2")
    l1 = _make_storage("l1", l1_memory, storage_level="l1")
    l2 = _make_storage("l2", l2_memory, storage_level="l2")
    manager = SlotsManager(
        "kv", "l1", register_interval=0,
        meta_server_can_evict_fn=(
            lambda _name, page_ids, count, **_kwargs: list(page_ids[:count])
        ),
        meta_server_public_fn=lambda **_kwargs: None,
    )
    manager.storages = [l1, l2]

    requested_page = 1000
    resident_pages = (10, 20)
    for slot_id, page_id in enumerate(resident_pages):
        _bind_page(l1, page_id, slot_id)
        l1.slot_valid_locations[slot_id] = {0}
        l1_memory.pages["layer0"][slot_id].fill_(page_id)
    requested_l2_slot = 0
    _bind_page(l2, requested_page, requested_l2_slot)
    l2_memory.pages["layer0"][requested_l2_slot].fill_(123)
    expected = l2_memory.pages["layer0"][requested_l2_slot].clone()

    with _cpu_transfer_patches():
        matched, slots = manager.match_or_alloc(
            [requested_page], req_id="request-l1-full", blocking=False)

    assert matched == [requested_page]
    assert len(slots) == 1
    uploaded_slot = slots[0]
    assert uploaded_slot in (0, 1)
    assert l1.page_id_to_slot[requested_page] == uploaded_slot
    assert l1.slot_refs[uploaded_slot].compute_ref_ids == {"request-l1-full"}
    assert torch.equal(l1_memory.pages["layer0"][uploaded_slot], expected)

    evicted = set(resident_pages) - set(l1.page_id_to_slot)
    assert len(evicted) == 1
    (evicted_page,) = tuple(evicted)
    assert evicted_page in l2.page_id_to_slot


def test_l2_full_cascades_victim_to_l3_before_reusing_both_tiers() -> None:
    l1_memory = _CpuPagedMemory(
        "l1", page_count=1, storage_level="l1")
    l2_memory = _CpuPagedMemory(
        "l2", page_count=2, storage_level="l2")
    l3_memory = _CpuPagedMemory(
        "l3", page_count=3, storage_level="l3")
    l1 = _make_storage("l1", l1_memory, storage_level="l1")
    l2 = _make_storage("l2", l2_memory, storage_level="l2")
    l3 = _make_storage("l3", l3_memory, storage_level="l3")
    manager = SlotsManager(
        "kv", "l1", register_interval=0,
        meta_server_can_evict_fn=(
            lambda _name, page_ids, count, **_kwargs: list(page_ids[:count])
        ),
        meta_server_public_fn=lambda **_kwargs: None,
    )
    manager.storages = [l1, l2, l3]

    l1_page = 11
    requested_page = 1000
    l2_victim_page = 22
    _bind_page(l1, l1_page, 0)
    l1.slot_valid_locations[0] = {0}
    l1_memory.pages["layer0"][0].fill_(11)
    expected_l1_page = l1_memory.pages["layer0"][0].clone()

    _bind_page(l2, requested_page, 0)
    _bind_page(l2, l2_victim_page, 1)
    l2_memory.pages["layer0"][0].fill_(100)
    l2_memory.pages["layer0"][1].fill_(22)
    expected_requested = l2_memory.pages["layer0"][0].clone()
    expected_l2_victim = l2_memory.pages["layer0"][1].clone()

    with _cpu_transfer_patches():
        matched, slots = manager.match_or_alloc(
            [requested_page], req_id="request-three-tier", blocking=False)

    assert matched == [requested_page]
    assert slots == [0]
    assert l1.page_id_to_slot == {requested_page: 0}
    assert torch.equal(l1_memory.pages["layer0"][0], expected_requested)

    # The requested L2 page is protected from eviction.  Its peer is moved to
    # L3, and that released L2 slot receives the evicted L1 page.
    assert requested_page in l2.page_id_to_slot
    assert l1_page in l2.page_id_to_slot
    assert l2_victim_page not in l2.page_id_to_slot
    l1_page_l2_slot = l2.page_id_to_slot[l1_page]
    assert torch.equal(
        l2_memory.pages["layer0"][l1_page_l2_slot], expected_l1_page)

    assert l3.page_id_to_slot.keys() >= {l2_victim_page}
    victim_l3_slot = l3.page_id_to_slot[l2_victim_page]
    assert torch.equal(
        l3_memory.pages["layer0"][victim_l3_slot], expected_l2_victim)


@pytest.mark.parametrize(
    ("dst_components", "dst_width", "dst_dtype"),
    [
        (("layer0",), 3, torch.float32),  # layer1 is missing
        (("layer0", "layer1"), 4, torch.float32),  # shape mismatch
        (("layer0", "layer1"), 3, torch.float16),  # dtype mismatch
    ],
    ids=("missing-component", "shape-mismatch", "dtype-mismatch"),
)
def test_offload_validation_is_fail_fast_and_does_not_publish_dirty_page(
    dst_components,
    dst_width,
    dst_dtype,
) -> None:
    src = _CpuPagedMemory("src", components=("layer0", "layer1"), storage_level="l1")
    dst = _CpuPagedMemory(
        "dst",
        components=dst_components,
        width=dst_width,
        dtype=dst_dtype,
        storage_level="l2",
    )
    dst_storage = _make_storage("dst", dst, storage_level="l2")
    page_id = 404
    src_slot = 5
    dst_slot = 1
    _reserve_unbound_slots(dst_storage, [dst_slot])
    src.pages["layer0"][src_slot].fill_(41)
    src.pages["layer1"][src_slot].fill_(42)
    before = {
        component: values[dst_slot].clone()
        for component, values in dst.pages.items()
    }
    copy_spy = mock.Mock(side_effect=_synchronous_cpu_copy)

    with _cpu_transfer_patches(copy_impl=copy_spy):
        with pytest.raises(RuntimeError):
            dst_storage.offload(
                page_ids=[page_id],
                slots=[dst_slot],
                last_access_times=[1.0],
                pre_paged_memories=[src],
                cur_slots=[src_slot],
                stream=None,
                pre_storage=None,
            )

    # Validation covers the complete plan before the first byte is copied.
    copy_spy.assert_not_called()
    assert page_id not in dst_storage.page_id_to_slot
    assert dst_storage.slot_refs[dst_slot].page_id is None
    _assert_no_loading_lease(dst_storage, dst_slot)
    for component, tensor_before in before.items():
        assert torch.equal(dst.pages[component][dst_slot], tensor_before)


def test_offload_copy_failure_rolls_back_destination_metadata() -> None:
    src = _CpuPagedMemory("src", storage_level="l1")
    dst = _CpuPagedMemory("dst", storage_level="l2")
    dst_storage = _make_storage("dst", dst, storage_level="l2")
    page_id = 505
    src_slot = 5
    dst_slot = 2
    _reserve_unbound_slots(dst_storage, [dst_slot])

    def fail_copy(*args, **kwargs):
        raise RuntimeError("copy exploded")

    with _cpu_transfer_patches(copy_impl=fail_copy):
        with pytest.raises(RuntimeError, match="copy exploded"):
            dst_storage.offload(
                page_ids=[page_id],
                slots=[dst_slot],
                last_access_times=[1.0],
                pre_paged_memories=[src],
                cur_slots=[src_slot],
                stream=None,
                pre_storage=None,
            )

    assert page_id not in dst_storage.page_id_to_slot
    assert dst_storage.slot_refs[dst_slot].page_id is None
    _assert_no_loading_lease(dst_storage, dst_slot)


@pytest.mark.parametrize("failure", ["missing-component", "copy-error"])
def test_upload_failure_preserves_source_and_releases_upload_lease(failure) -> None:
    src = _CpuPagedMemory("l2", components=("layer0", "layer1"), storage_level="l2")
    dst_components = ("layer0",) if failure == "missing-component" else (
        "layer0",
        "layer1",
    )
    dst = _CpuPagedMemory("l1", components=dst_components, storage_level="l1")
    src_storage = _make_storage("l2", src, storage_level="l2")
    page_id = 606
    src_slot = 4
    dst_slot = 0
    _bind_page(src_storage, page_id, src_slot)

    if failure == "copy-error":
        def copy_impl(*args, **kwargs):
            raise RuntimeError("upload copy exploded")
    else:
        copy_impl = _synchronous_cpu_copy

    with _cpu_transfer_patches(copy_impl=copy_impl):
        with pytest.raises(RuntimeError):
            src_storage.match_and_upload(
                page_ids=[page_id],
                slots=[dst_slot],
                l1_paged_memories=[dst],
                stream=None,
                l1_storage=None,
            )

    assert src_storage.page_id_to_slot == {page_id: src_slot}
    assert src_storage.slot_refs[src_slot].page_id == page_id
    _assert_no_uploading_lease(src_storage, src_slot)


def test_local_upload_keeps_target_loading_until_atomic_commit() -> None:
    src = _CpuPagedMemory("l2", components=("layer0", "layer1"), storage_level="l2")
    dst = _CpuPagedMemory("l1", components=("layer0", "layer1"), storage_level="l1")
    src_storage = _make_storage("l2", src, storage_level="l2")
    l1_storage = _make_storage("l1", dst, storage_level="l1")
    page_id = 707
    src_slot = 4
    dst_slot = 1
    req_id = "local-upload-owner"
    _bind_page(src_storage, page_id, src_slot)
    _reserve_unbound_slots(l1_storage, [dst_slot])
    l1_storage.occupy_slots([dst_slot], time.time(), req_id=req_id)

    with _cpu_transfer_patches():
        matched, callback = src_storage.match_and_upload(
            page_ids=[page_id],
            slots=[dst_slot],
            l1_paged_memories=l1_storage.paged_memory_list,
            stream=None,
            l1_storage=l1_storage,
            req_id=req_id,
        )

    assert matched == [page_id]
    assert callback is not None
    callback(None)
    task_id = callback._omni_flow_loading_task_id

    # Copy completion releases the source, but publication remains protected.
    _assert_no_uploading_lease(src_storage, src_slot)
    assert l1_storage.slot_refs[dst_slot].loading_task_ids == {task_id}
    assert page_id not in l1_storage.page_id_to_slot

    actual = l1_storage.commit_uploaded_slots(
        [dst_slot], [page_id], time.time(), req_id=req_id,
        loading_task_id=task_id,
        valid_locations=callback._omni_flow_destination_locations,
    )
    assert actual == [dst_slot]
    assert l1_storage.page_id_to_slot[page_id] == dst_slot
    _assert_no_loading_lease(l1_storage, dst_slot)


def test_upload_commit_reuses_concurrent_canonical_and_reclaims_private_target(
) -> None:
    """A canonical winner must replace, and reclaim, the private upload slot."""

    src = _CpuPagedMemory("l2", storage_level="l2")
    dst = _CpuPagedMemory("l1", storage_level="l1")
    src_storage = _make_storage("l2", src, storage_level="l2")
    l1_storage = _make_storage("l1", dst, storage_level="l1")
    page_id = 709
    src_slot = 5
    private_slot = 1
    canonical_slot = 3
    req_id = "canonical-race-owner"
    _bind_page(src_storage, page_id, src_slot)
    _reserve_unbound_slots(l1_storage, [private_slot])
    l1_storage.occupy_slots([private_slot], time.time(), req_id=req_id)
    src.pages["layer0"][src_slot].fill_(17)

    with _cpu_transfer_patches():
        matched, callback = src_storage.match_and_upload(
            page_ids=[page_id],
            slots=[private_slot],
            l1_paged_memories=l1_storage.paged_memory_list,
            stream=None,
            l1_storage=l1_storage,
            req_id=req_id,
        )
    assert matched == [page_id]
    assert callback is not None
    callback(None)
    task_id = callback._omni_flow_loading_task_id

    # Another producer publishes the same content-addressed page before this
    # private upload reaches its metadata commit.
    dst.pages["layer0"][canonical_slot].fill_(91)
    _bind_page(l1_storage, page_id, canonical_slot)

    actual = l1_storage.commit_uploaded_slots(
        [private_slot],
        [page_id],
        time.time(),
        req_id=req_id,
        loading_task_id=task_id,
        valid_locations=callback._omni_flow_destination_locations,
    )

    assert actual == [canonical_slot]
    assert l1_storage.page_id_to_slot == {page_id: canonical_slot}
    assert l1_storage.slot_refs[canonical_slot].compute_ref_ids == {req_id}
    assert torch.all(dst.pages["layer0"][canonical_slot] == 91)
    private_ref = l1_storage.slot_refs[private_slot]
    assert private_ref.page_id is None
    assert not private_ref.compute_ref_ids
    assert private_ref.can_evict()
    assert l1_storage.free_slots.count(private_slot) == 1
    assert private_slot not in l1_storage.slot_valid_locations
    _assert_no_uploading_lease(src_storage, src_slot)


def test_upload_commit_reuses_canonical_while_it_is_being_offloaded() -> None:
    """Offload only reads L1; acquiring a compute ref keeps it canonical."""

    dst = _CpuPagedMemory("l1", storage_level="l1")
    l1_storage = _make_storage("l1", dst, storage_level="l1")
    page_id = 710
    private_slot = 1
    canonical_slot = 3
    req_id = "canonical-offload-owner"
    task_id = "concurrent-offload"
    _reserve_unbound_slots(l1_storage, [private_slot])
    l1_storage.occupy_slots([private_slot], time.time(), req_id=req_id)
    l1_storage.slot_refs[private_slot].loading_task_ids.add("private-upload")
    _bind_page(l1_storage, page_id, canonical_slot)
    l1_storage.slot_refs[canonical_slot].offloading_task_ids.add(task_id)

    actual = l1_storage.commit_uploaded_slots(
        [private_slot], [page_id], time.time(), req_id=req_id,
        loading_task_id="private-upload",
    )

    assert actual == [canonical_slot]
    canonical_ref = l1_storage.slot_refs[canonical_slot]
    assert canonical_ref.page_id == page_id
    assert canonical_ref.compute_ref_ids == {req_id}
    assert canonical_ref.offloading_task_ids == {task_id}
    assert l1_storage.free_slots.count(private_slot) == 1


def test_offload_fence_error_quarantines_both_endpoints_without_publish(
) -> None:
    src = _CpuPagedMemory("l1", storage_level="l1")
    dst = _CpuPagedMemory("l2", storage_level="l2")
    src_storage = _make_storage("l1", src, storage_level="l1")
    dst_storage = _make_storage("l2", dst, storage_level="l2")
    page_id = 710
    src_slot = 5
    dst_slot = 1
    _bind_page(src_storage, page_id, src_slot)
    _reserve_unbound_slots(dst_storage, [dst_slot])

    with mock.patch.object(
        dst_storage,
        "_execute_transfer_plan",
        side_effect=_TransferFenceError("indeterminate offload fence"),
    ):
        with pytest.raises(_TransferFenceError, match="indeterminate offload"):
            dst_storage.offload(
                page_ids=[page_id],
                slots=[dst_slot],
                last_access_times=[1.0],
                pre_paged_memories=src_storage.paged_memory_list,
                cur_slots=[src_slot],
                stream=None,
                pre_storage=src_storage,
            )

    assert src_storage.page_id_to_slot == {page_id: src_slot}
    assert src_storage.slot_refs[src_slot].page_id == page_id
    source_leases = src_storage.slot_refs[src_slot].offloading_task_ids
    assert len(source_leases) == 1
    assert next(iter(source_leases)).startswith("quarantine-")
    assert not src_storage.slot_refs[src_slot].can_evict()

    assert page_id not in dst_storage.page_id_to_slot
    destination_ref = dst_storage.slot_refs[dst_slot]
    assert destination_ref.page_id is None
    assert len(destination_ref.loading_task_ids) == 1
    assert not destination_ref.can_evict()
    assert dst_slot not in dst_storage.free_slots
    assert dst_slot not in dst_storage.slot_valid_locations


def test_manager_fence_unknown_withdraws_provider_and_keeps_l1_quarantined(
) -> None:
    """Unknown D2H completion cannot leave a stale remotely-routable cprov."""

    l1_memory = _CpuPagedMemory("unknown-l1", page_count=1, storage_level="l1")
    l2_memory = _CpuPagedMemory("unknown-l2", page_count=2, storage_level="l2")
    l1 = _make_storage("unknown-l1", l1_memory, storage_level="l1")
    l2 = _make_storage("unknown-l2", l2_memory, storage_level="l2")
    page_id = 712
    _bind_page(l1, page_id, 0)
    l1.slot_valid_locations[0] = {0}
    absent_calls = []
    present_calls = []

    def ensure_absent(_name, page_ids, _count, **_kwargs):
        absent_calls.append(list(page_ids))
        return list(page_ids)

    manager = SlotsManager(
        "unknown-provider",
        "l1",
        meta_server_can_evict_fn=ensure_absent,
        meta_server_public_fn=lambda **kwargs: present_calls.append(kwargs),
        offload_metadata_strict=True,
        recomputable=True,
        register_interval=0,
        transfer_batch_window_ms=0,
    )
    manager.storages = [l1, l2]
    manager._offload_stream = None
    try:
        with mock.patch.object(
            l2,
            "_execute_transfer_plan",
            side_effect=_TransferFenceError("unknown physical completion"),
        ):
            with pytest.raises(
                _TransferFenceError, match="unknown physical completion",
            ):
                manager._offload(
                    page_ids=[], alloc_num=1, blocking=False,
                    req_id="unknown-offload-owner",
                )

        assert absent_calls == [[page_id]]
        assert present_calls == []
        assert l1.page_id_to_slot[page_id] == 0
        # The metadata reconciliation marker is ACKed and removed, but the
        # independent completion-unknown quarantine must retain the address.
        leases = l1.slot_refs[0].offloading_task_ids
        assert len(leases) == 1
        assert next(iter(leases)).startswith("quarantine-")
        assert 0 not in l1.free_slots
        assert page_id not in l2.page_id_to_slot
    finally:
        manager.stop(require_metadata_drained=True)


def test_running_timeout_drains_real_copy_and_preserves_committed_lower_page(
) -> None:
    """A waiter timeout cannot roll back bytes whose physical copy committed."""

    l1_memory = _CpuPagedMemory("late-l1", page_count=1, storage_level="l1")
    l2_memory = _CpuPagedMemory("late-l2", page_count=2, storage_level="l2")
    l1 = _make_storage("late-l1", l1_memory, storage_level="l1")
    l2 = _make_storage("late-l2", l2_memory, storage_level="l2")
    page_id = 713
    _bind_page(l1, page_id, 0)
    l1.slot_valid_locations[0] = {0}
    l1_memory.pages["layer0"][0].fill_(73)
    copy_started = threading.Event()
    allow_copy = threading.Event()
    caller_done = threading.Event()
    errors = []
    absent_calls = []

    manager = SlotsManager(
        "late-provider",
        "l1",
        meta_server_can_evict_fn=(
            lambda _name, page_ids, _count, **_kwargs: (
                absent_calls.append(list(page_ids)) or list(page_ids)
            )
        ),
        meta_server_public_fn=lambda **_kwargs: None,
        offload_metadata_strict=True,
        recomputable=True,
        register_interval=0,
        transfer_batch_window_ms=0,
    )
    manager.storages = [l1, l2]
    manager._offload_stream = None
    original_execute = l2._execute_transfer_plan

    def slow_execute(*args, **kwargs):
        copy_started.set()
        assert allow_copy.wait(timeout=3)
        return original_execute(*args, **kwargs)

    def request_capacity() -> None:
        try:
            manager._offload(
                page_ids=[], alloc_num=1, blocking=True, timeout=0.03,
                req_id="late-offload-owner",
            )
        except BaseException as exc:
            errors.append(exc)
        finally:
            caller_done.set()

    caller = threading.Thread(target=request_capacity)
    try:
        with _cpu_transfer_patches(), mock.patch.object(
            l2, "_execute_transfer_plan", side_effect=slow_execute,
        ):
            caller.start()
            assert copy_started.wait(timeout=2)
            time.sleep(0.08)
            assert caller.is_alive()
            assert not caller_done.is_set()
            allow_copy.set()
            caller.join(timeout=3)
            assert not caller.is_alive()

        assert len(errors) == 1
        assert "Timeout waiting" in str(errors[0])
        assert absent_calls == [[page_id]]
        assert page_id not in l1.page_id_to_slot
        assert page_id in l2.page_id_to_slot
        l2_slot = l2.page_id_to_slot[page_id]
        assert torch.equal(
            l2_memory.pages["layer0"][l2_slot].reshape(-1),
            # L2 universal layout has the same scalar content here.
            torch.full_like(
                l2_memory.pages["layer0"][l2_slot].reshape(-1), 73),
        )
        # Request ownership is rolled back only after the physical future
        # drains, so the reclaimed L1 address is safely returned to free.
        assert l1.free_slots == [0]
        assert not l1.slot_refs[0].compute_ref_ids
    finally:
        allow_copy.set()
        caller.join(timeout=3)
        manager.stop(require_metadata_drained=True)


def test_upload_fence_error_preserves_source_and_target_leases_without_publish(
) -> None:
    src = _CpuPagedMemory("l2", storage_level="l2")
    dst = _CpuPagedMemory("l1", storage_level="l1")
    src_storage = _make_storage("l2", src, storage_level="l2")
    l1_storage = _make_storage("l1", dst, storage_level="l1")
    page_id = 711
    src_slot = 4
    dst_slot = 1
    req_id = "fenced-upload-owner"
    _bind_page(src_storage, page_id, src_slot)
    _reserve_unbound_slots(l1_storage, [dst_slot])
    l1_storage.occupy_slots([dst_slot], time.time(), req_id=req_id)

    with mock.patch.object(
        src_storage,
        "_execute_transfer_plan",
        side_effect=_TransferFenceError("indeterminate upload fence"),
    ):
        with pytest.raises(_TransferFenceError, match="indeterminate upload"):
            src_storage.match_and_upload(
                page_ids=[page_id],
                slots=[dst_slot],
                l1_paged_memories=l1_storage.paged_memory_list,
                stream=None,
                l1_storage=l1_storage,
                req_id=req_id,
            )

    assert src_storage.page_id_to_slot == {page_id: src_slot}
    source_ref = src_storage.slot_refs[src_slot]
    assert source_ref.page_id == page_id
    assert len(source_ref.uploading_task_ids) == 1
    assert not source_ref.can_evict()

    assert page_id not in l1_storage.page_id_to_slot
    target_ref = l1_storage.slot_refs[dst_slot]
    assert target_ref.page_id is None
    assert target_ref.compute_ref_ids == {req_id}
    assert len(target_ref.loading_task_ids) == 1
    assert not target_ref.can_evict()
    assert dst_slot not in l1_storage.free_slots
    assert dst_slot not in l1_storage.slot_valid_locations


def test_completed_upload_lease_reclaims_cancelled_unbound_target() -> None:
    src = _CpuPagedMemory("l2", storage_level="l2")
    dst = _CpuPagedMemory("l1", storage_level="l1")
    src_storage = _make_storage("l2", src, storage_level="l2")
    l1_storage = _make_storage("l1", dst, storage_level="l1")
    page_id = 708
    src_slot = 4
    dst_slot = 1
    req_id = "cancelled-upload-owner"
    _bind_page(src_storage, page_id, src_slot)
    _reserve_unbound_slots(l1_storage, [dst_slot])
    l1_storage.occupy_slots([dst_slot], time.time(), req_id=req_id)

    with _cpu_transfer_patches():
        _matched, callback = src_storage.match_and_upload(
            [page_id], [dst_slot], l1_storage.paged_memory_list, None,
            l1_storage=l1_storage, req_id=req_id,
        )
    assert callback is not None
    callback(None)
    task_id = callback._omni_flow_loading_task_id

    # Cancellation may remove the compute ref before the completed-transfer
    # callback reaches commit.  The loading lease prevents early reuse; its
    # definite-completion rollback then returns the idle orphan exactly once.
    l1_storage.free_compute_refs([dst_slot], req_id)
    assert dst_slot not in l1_storage.free_slots
    l1_storage.release_upload_target_leases([dst_slot], task_id)
    assert dst_slot in l1_storage.free_slots
    assert not l1_storage.slot_refs[dst_slot].compute_ref_ids
    _assert_no_loading_lease(l1_storage, dst_slot)


def test_match_or_alloc_rolls_back_only_refs_added_by_this_call() -> None:
    memory = _CpuPagedMemory("l1", page_count=4, storage_level="l1")
    storage = _make_storage("l1", memory, storage_level="l1")
    manager = SlotsManager(
        "journal", "l1", meta_server_can_evict_fn=lambda *args, **kwargs: [],
        meta_server_public_fn=lambda **_kwargs: None,
        register_interval=0,
    )
    manager.storages = [storage]
    manager._upload_stream = None
    manager._offload_stream = None
    req_id = "existing-owner"
    _bind_page(storage, 801, 0)
    _bind_page(storage, 802, 1)
    storage.slot_refs[0].compute_ref_ids.add(req_id)  # predates this call

    with mock.patch(
        f"{_SLOTS_MODULE}.PagedMemory.gen_page_memory_map",
        side_effect=RuntimeError("late tensor-map failure"),
    ):
        with pytest.raises(RuntimeError, match="late tensor-map failure"):
            manager.match_or_alloc(
                [801, 802], alloc_num=1, return_tensor=True, req_id=req_id,
            )

    assert req_id in storage.slot_refs[0].compute_ref_ids
    assert req_id not in storage.slot_refs[1].compute_ref_ids
    assert req_id not in storage.slot_refs[2].compute_ref_ids
    assert 2 in storage.free_slots
    assert storage.page_id_to_slot == {801: 0, 802: 1}


def test_offload_planning_failure_rolls_back_all_prior_tier_acquisitions() -> None:
    l1_memory = _CpuPagedMemory("l1", page_count=3, storage_level="l1")
    l2_memory = _CpuPagedMemory("l2", page_count=2, storage_level="l2")
    l3_memory = _CpuPagedMemory("l3", page_count=2, storage_level="l3")
    l1 = _make_storage("l1", l1_memory, storage_level="l1")
    l2 = _make_storage("l2", l2_memory, storage_level="l2")
    l3 = _make_storage("l3", l3_memory, storage_level="l3")
    for page_id, slot_id in zip((901, 902, 903), range(3)):
        _bind_page(l1, page_id, slot_id)
    _bind_page(l2, 990, 1)  # slot 0 remains the fresh L2 reservation

    manager = SlotsManager(
        "cascade-journal", "l1", recomputable=True, register_interval=0,
    )
    manager.storages = [l1, l2, l3]
    manager._upload_stream = None
    manager._offload_stream = None
    l3.match_and_evict = mock.Mock(
        side_effect=RuntimeError("late-tier planning failure"))

    with pytest.raises(RuntimeError, match="late-tier planning failure"):
        manager._offload(
            page_ids=[901], alloc_num=2, blocking=False,
            req_id="planning-owner",
        )

    assert "planning-owner" not in l1.slot_refs[0].compute_ref_ids
    assert all(not ref.offloading_task_ids for ref in l1.slot_refs.values())
    assert all(not ref.offloading_task_ids for ref in l2.slot_refs.values())
    assert 0 in l2.free_slots
    assert l2.page_id_to_slot == {990: 1}


def test_offload_meta_reply_loss_restores_resident_provider() -> None:
    """A destructive planning callback cannot orphan a resident page.

    The injected eviction raises after representing a Redis-side commit with
    a lost reply.  Compensation was registered before that call, so rollback
    reconciles local residency and republishes the provider.
    """

    memory = _CpuPagedMemory("l1", page_count=2, storage_level="l1")
    storage = _make_storage("l1", memory, storage_level="l1")
    page_id = 991
    _bind_page(storage, page_id, 0)
    evictions = []
    publications = []

    def destructive_evict(
        param_name, page_ids, count, layout_ids=None,
    ):
        evictions.append((
            param_name, list(page_ids), count, list(layout_ids or []),
        ))
        raise RuntimeError("eviction reply lost after commit")

    def publish_provider(**kwargs):
        publications.append(dict(kwargs))

    manager = SlotsManager(
        "meta-compensation",
        "l1",
        meta_server_can_evict_fn=destructive_evict,
        meta_server_public_fn=publish_provider,
        recomputable=True,
        register_interval=0,
        transfer_batch_window_ms=0,
    )
    manager.storages = [storage]
    manager._offload_stream = None

    def fail_during_planning(*_args, **kwargs):
        kwargs["meta_server_can_evict_fn"](
            manager.name, [page_id], 1,
        )

    storage.match_and_evict = fail_during_planning
    try:
        with pytest.raises(RuntimeError, match="reply lost"):
            manager._offload(
                page_ids=[], alloc_num=1, blocking=False,
                req_id="meta-compensation-owner",
            )
    finally:
        manager.stop()

    layout_id = storage.get_group_layout_id()
    assert evictions == [(
        manager.name, [page_id], 1, [layout_id],
    )]
    assert publications == [{
        "param_name": manager.name,
        "layout_id": layout_id,
        "page_ids": [page_id],
    }]
    assert storage.page_id_to_slot[page_id] == 0


def test_strict_provider_ack_holds_l1_until_late_absent_then_present() -> None:
    """An unknown SREM cannot expose the L1 address to the allocator.

    The compensating SADD is ordered behind the late SREM.  Its ACK is the
    only event which releases the extra metadata-reconciliation marker.
    """

    memory = _CpuPagedMemory("l1", page_count=2, storage_level="l1")
    storage = _make_storage("l1", memory, storage_level="l1")
    page_id = 992
    slot_id = 0
    _bind_page(storage, page_id, slot_id)
    storage.slot_valid_locations[slot_id] = {0}
    absent_started = threading.Event()
    allow_absent_ack = threading.Event()
    operations = []

    def ensure_absent(_name, page_ids, _count, **_kwargs):
        operations.append("absent-start")
        absent_started.set()
        assert allow_absent_ack.wait(timeout=5.0)
        operations.append("absent-ack")
        return list(page_ids)

    def ensure_present(**_kwargs):
        operations.append("present-ack")

    manager = SlotsManager(
        "strict-late-ack",
        "l1",
        meta_server_can_evict_fn=ensure_absent,
        meta_server_public_fn=ensure_present,
        offload_metadata_strict=True,
        offload_metadata_reconcile_timeout_s=0.02,
        register_interval=0,
        transfer_batch_window_ms=0,
    )
    manager.storages = [storage]
    layout_id = storage.get_group_layout_id()
    manager._pin_l1_provider_metadata_leases(
        page_ids=[page_id], slots=[slot_id], layout_id=layout_id)

    try:
        with pytest.raises(TimeoutError, match="reconciliation timed out"):
            manager._ensure_l1_provider_absent_before_reuse(
                page_ids=[page_id], layout_ids=[layout_id])
        assert absent_started.is_set()
        assert storage.page_id_to_slot[page_id] == slot_id
        assert storage.slot_refs[slot_id].offloading_task_ids
        assert slot_id not in storage.free_slots

        # The first restore wait also expires, but its mandatory desired state
        # stays queued behind the in-flight absent operation.
        with pytest.raises(TimeoutError, match="reconciliation timed out"):
            manager._restore_evicted_provider_metadata(
                param_name=manager.name,
                page_ids=[page_id],
                layout_ids=[layout_id],
            )
        assert storage.slot_refs[slot_id].offloading_task_ids

        allow_absent_ack.set()
        deadline = time.monotonic() + 5.0
        while (storage.slot_refs[slot_id].offloading_task_ids
               and time.monotonic() < deadline):
            time.sleep(0.005)

        assert operations[:2] == ["absent-start", "absent-ack"]
        # The timed-out synchronous compensation and its coalesced outbox
        # fallback may both issue an idempotent SADD.  Neither may overtake the
        # ambiguous SREM, and at least one must ACK before lease release.
        assert operations[2:]
        assert set(operations[2:]) == {"present-ack"}
        assert not storage.slot_refs[slot_id].offloading_task_ids
        assert storage.page_id_to_slot[page_id] == slot_id
    finally:
        allow_absent_ack.set()
        manager.stop(require_metadata_drained=True)


def test_strict_lease_entries_are_not_dropped_by_bounded_outbox() -> None:
    manager = object.__new__(SlotsManager)
    manager.name = "strict-outbox"
    manager._provider_metadata_condition = threading.Condition()
    manager._provider_metadata_outbox = OrderedDict()
    manager._provider_metadata_outbox_cap = 1
    manager._provider_metadata_stopping = False
    manager._provider_metadata_l1_leases = {
        ("layout", 1): (object(), 0, "lease-1"),
        ("layout", 2): (object(), 1, "lease-2"),
    }

    assert manager._enqueue_provider_metadata(
        param_name="kv", page_ids=[1], layout_ids=["layout"],
        desired_present=True,
    )
    assert manager._enqueue_provider_metadata(
        param_name="kv", page_ids=[2], layout_ids=["layout"],
        desired_present=True,
    )
    assert list(manager._provider_metadata_outbox) == [
        ("kv", "layout", 1),
        ("kv", "layout", 2),
    ]


def test_require_metadata_drain_retries_after_control_plane_recovery() -> None:
    """A failed strict teardown must leave its worker and lease recoverable."""

    memory = _CpuPagedMemory("drain-retry", page_count=2, storage_level="l1")
    storage = _make_storage("drain-retry", memory, storage_level="l1")
    page_id = 998
    slot_id = 0
    _bind_page(storage, page_id, slot_id)
    storage.slot_valid_locations[slot_id] = {0}
    control_plane_up = threading.Event()
    failed_attempt = threading.Event()
    successful_publications = []

    def publish_provider(**kwargs):
        if not control_plane_up.is_set():
            failed_attempt.set()
            raise RuntimeError("injected Redis outage")
        successful_publications.append(dict(kwargs))

    manager = SlotsManager(
        "metadata-drain-retry",
        "l1",
        meta_server_can_evict_fn=(
            lambda _name, page_ids, _count, **_kwargs: list(page_ids)
        ),
        meta_server_public_fn=publish_provider,
        offload_metadata_strict=True,
        offload_metadata_reconcile_timeout_s=0.02,
        register_interval=0.01,
        transfer_batch_window_ms=0,
    )
    manager.storages = [storage]
    layout_id = storage.get_group_layout_id()
    manager._pin_l1_provider_metadata_leases(
        page_ids=[page_id], slots=[slot_id], layout_id=layout_id)
    assert manager._enqueue_provider_metadata(
        param_name=manager.name,
        page_ids=[page_id],
        layout_ids=[layout_id],
        desired_present=False,
    )

    try:
        assert failed_attempt.wait(timeout=2.0)
        with pytest.raises(TimeoutError, match="refusing to release"):
            manager.stop(require_metadata_drained=True)

        pending = manager._provider_metadata_pending_state()
        assert pending["leases"] == 1
        assert pending["markers"] == 1
        assert pending["outbox"] + pending["inflight"] >= 1
        assert manager._provider_metadata_draining
        assert manager._provider_metadata_thread is not None
        assert manager._provider_metadata_thread.is_alive()
        assert storage.page_id_to_slot[page_id] == slot_id
        assert slot_id not in storage.free_slots

        # DRAINING keeps internal retries admitted.  Once the control plane
        # recovers, a second strict stop observes the ACK, releases the marker,
        # and reaches the terminal state.
        control_plane_up.set()
        manager.stop(require_metadata_drained=True)
        assert manager._provider_metadata_thread is None
        assert manager._provider_metadata_pending_state() == {
            "calls": 0,
            "outbox": 0,
            "inflight": 0,
            "leases": 0,
            "markers": 0,
        }
        assert successful_publications
        assert not storage.slot_refs[slot_id].offloading_task_ids
        manager.stop(require_metadata_drained=True)
    finally:
        control_plane_up.set()
        if manager._provider_metadata_thread is not None:
            manager.stop()


def test_require_metadata_drain_rejects_orphan_physical_marker() -> None:
    """Queue counters alone cannot authorize dynamic raw-buffer teardown."""

    memory = _CpuPagedMemory("orphan-marker", page_count=1, storage_level="l1")
    storage = _make_storage("orphan-marker", memory, storage_level="l1")
    manager = SlotsManager(
        "orphan-marker", "l1",
        offload_metadata_reconcile_timeout_s=0.01,
        register_interval=0,
        transfer_batch_window_ms=0,
    )
    manager.storages = [storage]
    storage.slot_refs[0].offloading_task_ids.add(
        "metadata-reconcile-injected-orphan")
    try:
        with pytest.raises(RuntimeError, match="unresolved state"):
            manager.stop(require_metadata_drained=True)
        assert manager._provider_metadata_marker_count() == 1

        storage.slot_refs[0].offloading_task_ids.clear()
        manager.stop(require_metadata_drained=True)
        assert manager._provider_metadata_marker_count() == 0
    finally:
        if manager._provider_metadata_thread is not None:
            manager.stop()


def test_offload_metadata_config_prefers_explicit_values_over_environment() -> None:
    env = {
        "OMNI_FLOW_OFFLOAD_TIMEOUT_S": "0.02",
        "OMNI_FLOW_UPLOAD_TIMEOUT_S": "0.4",
        "OMNI_FLOW_OFFLOAD_METADATA_STRICT": "false",
        "OMNI_FLOW_OFFLOAD_METADATA_RECONCILE_TIMEOUT_S": "0.25",
    }
    with mock.patch.dict("os.environ", env, clear=False):
        inherited = SlotsManager(
            "metadata-env", "l1", recomputable=True, register_interval=0,
        )
        explicit = SlotsManager(
            "metadata-explicit",
            "l1",
            offload_timeout_s=0.03,
            upload_timeout_s=0.6,
            offload_metadata_strict=True,
            recomputable=False,
            offload_metadata_reconcile_timeout_s=0.75,
            register_interval=0,
        )
    try:
        assert inherited.offload_metadata_strict is False
        assert inherited.recomputable is True
        assert inherited.offload_timeout_s == 0.02
        assert inherited.upload_timeout_s == 0.4
        assert inherited.offload_metadata_reconcile_timeout_s == 0.25
        assert explicit.offload_metadata_strict is True
        assert explicit.recomputable is False
        assert explicit.offload_timeout_s == 0.03
        assert explicit.upload_timeout_s == 0.6
        assert explicit.offload_metadata_reconcile_timeout_s == 0.75
    finally:
        inherited.stop()
        explicit.stop()


def test_offload_metadata_config_defaults_and_invalid_combination() -> None:
    with mock.patch.dict("os.environ", {}, clear=True):
        manager = SlotsManager("metadata-defaults", "l1", register_interval=0)
        try:
            assert manager.offload_timeout_s == 0.1
            assert manager.upload_timeout_s == 0.5
            assert manager.offload_metadata_strict is True
            assert manager.recomputable is False
        finally:
            manager.stop()

        with pytest.raises(
            ValueError,
            match="recomputable=false requires",
        ):
            SlotsManager(
                "metadata-invalid",
                "l1",
                offload_metadata_strict=False,
                recomputable=False,
                register_interval=0,
            )

def test_strict_success_withdraws_l1_only_after_lower_copy_is_committed() -> None:
    l1_memory = _CpuPagedMemory("l1", page_count=1, storage_level="l1")
    l2_memory = _CpuPagedMemory("l2", page_count=2, storage_level="l2")
    l1 = _make_storage("l1", l1_memory, storage_level="l1")
    l2 = _make_storage("l2", l2_memory, storage_level="l2")
    page_id = 993
    _bind_page(l1, page_id, 0)
    l1.slot_valid_locations[0] = {0}
    l1_memory.pages["layer0"][0].fill_(42)
    publications = []

    def ensure_absent(_name, page_ids, _count, **_kwargs):
        # The provider is withdrawn only after destination copy/fence/commit.
        assert page_ids == [page_id]
        assert page_id in l2.page_id_to_slot
        return list(page_ids)

    manager = SlotsManager(
        "strict-success",
        "l1",
        meta_server_can_evict_fn=ensure_absent,
        meta_server_public_fn=lambda **kwargs: publications.append(kwargs),
        offload_metadata_strict=True,
        recomputable=True,
        register_interval=0,
        transfer_batch_window_ms=0,
    )
    manager.storages = [l1, l2]
    manager._offload_stream = None
    try:
        with _cpu_transfer_patches():
            slots, missing = manager._offload(
                page_ids=[], alloc_num=1, blocking=False,
                req_id="strict-capacity",
            )
        assert missing == {}
        assert slots == [0]
        assert page_id not in l1.page_id_to_slot
        assert page_id in l2.page_id_to_slot
        assert l1.slot_refs[0].compute_ref_ids == {"strict-capacity"}
        assert publications == []
    finally:
        manager.stop(require_metadata_drained=True)


def test_strict_ack_second_wave_rejection_compensates_first_wave() -> None:
    """A rejected later ACK wave must restore earlier provider removals."""

    page_ids = list(range(10_000, 10_129))
    l1_memory = _CpuPagedMemory(
        "strict-wave-l1", page_count=len(page_ids), storage_level="l1")
    l2_memory = _CpuPagedMemory(
        "strict-wave-l2", page_count=len(page_ids), storage_level="l2")
    l1 = _make_storage("strict-wave-l1", l1_memory, storage_level="l1")
    l2 = _make_storage("strict-wave-l2", l2_memory, storage_level="l2")
    for slot_id, page_id in enumerate(page_ids):
        _bind_page(l1, page_id, slot_id)
        l1.slot_valid_locations[slot_id] = {0}

    provider_pages = set(page_ids)
    absent_calls = []
    publications = []

    def ensure_absent(_name, batch, count, **kwargs):
        batch = list(batch)
        absent_calls.append((batch, count, dict(kwargs)))
        assert kwargs.get("all_or_none") is True
        if len(absent_calls) == 2:
            return []
        provider_pages.difference_update(batch)
        return batch

    def ensure_present(**kwargs):
        publications.append(dict(kwargs))
        provider_pages.update(kwargs["page_ids"])

    manager = SlotsManager(
        "strict-wave-compensation",
        "l1",
        meta_server_can_evict_fn=ensure_absent,
        meta_server_public_fn=ensure_present,
        offload_metadata_strict=True,
        recomputable=True,
        offload_metadata_batch_max_pages=128,
        register_interval=0,
        transfer_batch_window_ms=0,
    )
    manager.storages = [l1, l2]
    manager._offload_stream = None
    try:
        with _cpu_transfer_patches(), pytest.raises(
            RuntimeError, match="rejected pages",
        ):
            manager._offload(
                page_ids=[], alloc_num=len(page_ids), blocking=False,
                req_id="strict-wave-owner",
            )

        assert [len(call[0]) for call in absent_calls] == [128, 1]
        assert all(call[1] == len(call[0]) for call in absent_calls)
        assert publications
        assert set(publications[-1]["page_ids"]) == set(page_ids)
        assert provider_pages == set(page_ids)
        assert l1.page_id_to_slot == {
            page_id: slot_id for slot_id, page_id in enumerate(page_ids)
        }
        assert all(
            not ref.offloading_task_ids for ref in l1.slot_refs.values()
        )
        assert not any(
            ref.compute_ref_ids for ref in l1.slot_refs.values()
        )
    finally:
        manager.stop(require_metadata_drained=True)


def test_non_strict_reconcile_never_publishes_lower_only_page() -> None:
    l1_memory = _CpuPagedMemory("l1", page_count=2, storage_level="l1")
    l2_memory = _CpuPagedMemory("l2", page_count=2, storage_level="l2")
    l1 = _make_storage("l1", l1_memory, storage_level="l1")
    l2 = _make_storage("l2", l2_memory, storage_level="l2")
    page_id = 994
    _bind_page(l2, page_id, 0)
    absent = []
    published = []

    manager = SlotsManager(
        "non-strict-lower-only",
        "l1",
        meta_server_can_evict_fn=(
            lambda _name, page_ids, _count, **_kwargs:
            absent.extend(page_ids) or list(page_ids)
        ),
        meta_server_public_fn=lambda **kwargs: published.append(kwargs),
        offload_metadata_strict=False,
        recomputable=True,
        register_interval=0,
    )
    manager.storages = [l1, l2]
    layout_id = l1.get_group_layout_id()
    try:
        assert manager._process_provider_metadata_outbox([
            ((manager.name, layout_id, page_id), True),
        ])
        assert absent == [page_id]
        assert published == []
    finally:
        manager.stop(require_metadata_drained=True)


def test_publish_retry_skips_l1_page_while_offload_marker_is_held() -> None:
    memory = _CpuPagedMemory("l1", page_count=2, storage_level="l1")
    storage = _make_storage("l1", memory, storage_level="l1")
    page_id = 995
    _bind_page(storage, page_id, 0)
    storage.slot_valid_locations[0] = {0}
    storage.slot_refs[0].offloading_task_ids.add("physical-offload")
    calls = []
    manager = SlotsManager(
        "retry-order",
        "l1",
        meta_server_can_evict_fn=(
            lambda _name, page_ids, _count, **_kwargs: list(page_ids)
        ),
        meta_server_public_fn=lambda **kwargs: calls.append(kwargs),
        register_interval=0,
    )
    manager.storages = [storage]
    manager._publish_retry_queue.append(({
        "param_name": manager.name,
        "layout_id": storage.get_group_layout_id(),
        "page_ids": [page_id],
    }, 3, None))
    try:
        manager._retry_failed_publications()
        assert calls == []
        assert len(manager._publish_retry_queue) == 0
    finally:
        storage.slot_refs[0].offloading_task_ids.clear()
        manager.stop(require_metadata_drained=True)


def test_schema_loss_reconciles_pinned_page_to_absent_then_releases_lease() -> None:
    memory = _CpuPagedMemory("l1", page_count=2, storage_level="l1")
    storage = _make_storage("l1", memory, storage_level="l1")
    page_id = 996
    _bind_page(storage, page_id, 0)
    storage.slot_valid_locations[0] = {0}
    absent = []
    manager = SlotsManager(
        "schema-loss",
        "l1",
        meta_server_can_evict_fn=(
            lambda _name, page_ids, _count, **_kwargs:
            absent.extend(page_ids) or list(page_ids)
        ),
        meta_server_public_fn=lambda **_kwargs: None,
        register_interval=0,
    )
    manager.storages = [storage]
    layout_id = storage.get_group_layout_id()
    manager._pin_l1_provider_metadata_leases(
        page_ids=[page_id], slots=[0], layout_id=layout_id)
    storage.slot_valid_locations.clear()
    try:
        manager._restore_evicted_provider_metadata(
            param_name=manager.name,
            page_ids=[page_id],
            layout_ids=[layout_id],
        )
        assert absent == [page_id]
        assert not storage.slot_refs[0].offloading_task_ids
    finally:
        manager.stop(require_metadata_drained=True)


def test_remote_fill_leases_before_launch_and_ignores_return_field_filter() -> None:
    memory = _CpuPagedMemory(
        "l1", components=("layer0", "layer1"), page_count=3,
        storage_level="l1",
    )
    storage = _make_storage("l1", memory, storage_level="l1")
    storage.group_layout_id = "layout"
    provider_publications = []
    manager = SlotsManager(
        "remote-full-fill", "l1", register_interval=0,
        meta_server_public_fn=lambda **kwargs: provider_publications.append(
            dict(kwargs)),
    )
    manager.storages = [storage]
    manager._upload_stream = None
    manager._offload_stream = None
    req_id = "remote-owner"
    page_id = 1001

    def fake_offload(page_ids, alloc_num=0, **kwargs):
        assert page_ids == [page_id]
        with storage._lock:
            existing = storage.page_id_to_slot.get(page_id)
            if existing is not None:
                storage.slot_refs[existing].compute_ref_ids.add(
                    kwargs["req_id"])
                return [existing], {}
        _reserve_unbound_slots(storage, [0])
        storage.occupy_slots([0], time.time(), req_id=kwargs["req_id"])
        return [0], {page_id: 0}

    def remote_get(page_ids, slots, _name, _info, tensor_map, **kwargs):
        assert page_ids == [page_id]
        assert slots == [0]
        assert storage.slot_refs[0].loading_task_ids
        assert kwargs["sub_names_list"] is None
        components = {key[0] for key in tensor_map}
        assert components == {("layer0",), ("layer1",)}
        return [page_id], None

    manager._offload = fake_offload
    manager.meta_server_get_fn = remote_get
    matched, slots = manager.match_or_alloc(
        [page_id], sub_names_list=[["layer0"]], req_id=req_id,
    )

    assert matched == [page_id]
    assert slots == [0]
    assert storage.page_id_to_slot[page_id] == 0
    _assert_no_loading_lease(storage, 0)
    # A pulled replica becomes a peer provider for future/multi-turn reads,
    # but this provider-only publication must not carry a session mutation or
    # an on-success notification callback.  Otherwise P and D can repeatedly
    # notify each other for the same replicated page.
    assert provider_publications == [{
        "param_name": manager.name,
        "layout_id": "layout",
        "page_ids": [page_id],
    }]


def test_remote_definite_miss_releases_loading_lease_before_reallocation() -> None:
    memory = _CpuPagedMemory("l1", page_count=3, storage_level="l1")
    storage = _make_storage("l1", memory, storage_level="l1")
    storage.group_layout_id = "layout"
    manager = SlotsManager("remote-known-miss", "l1", register_interval=0)
    manager.storages = [storage]
    manager._upload_stream = None
    manager._offload_stream = None
    req_id = "known-miss-owner"
    page_id = 1002
    offload_calls = 0
    first_target = None
    first_owner_req_id = None

    def fake_offload(page_ids, alloc_num=0, **kwargs):
        nonlocal offload_calls, first_target, first_owner_req_id
        offload_calls += 1
        if offload_calls == 2:
            # The first remote target definitely missed.  Before the allocator
            # reuses it for suffix capacity, both its I/O lease and the first
            # transaction's internal owner pin must already be gone.
            assert first_target is not None
            assert first_target in storage.free_slots
            first_ref = storage.slot_refs[first_target]
            assert not first_ref.loading_task_ids
            assert not first_ref.offloading_task_ids
            assert first_owner_req_id not in first_ref.compute_ref_ids
            assert first_ref.page_id is None
        slot = storage.free_slots[0]
        if offload_calls == 1:
            first_target = slot
            first_owner_req_id = kwargs["req_id"]
        _reserve_unbound_slots(storage, [slot])
        storage.occupy_slots([slot], time.time(), req_id=kwargs["req_id"])
        if page_ids:
            return [slot], {page_ids[0]: 0}
        return [slot] * alloc_num, {}

    def remote_get(*_args, **_kwargs):
        def completed_known_miss(_stream):
            return None

        return [None], completed_known_miss

    manager._offload = fake_offload
    manager.meta_server_get_fn = remote_get
    matched, slots = manager.match_or_alloc([page_id], req_id=req_id)

    assert matched == []
    assert len(slots) == 1
    assert offload_calls >= 2
    assert page_id not in storage.page_id_to_slot
    for slot_id in storage.slot_refs:
        _assert_no_loading_lease(storage, slot_id)
    assert req_id in storage.slot_refs[slots[0]].compute_ref_ids


def test_remote_target_reservation_failure_closes_presence_and_call_journal() -> None:
    memory = _CpuPagedMemory("l1", page_count=3, storage_level="l1")
    storage = _make_storage("l1", memory, storage_level="l1")
    storage.group_layout_id = "layout"
    manager = SlotsManager("remote-reserve-failure", "l1", register_interval=0)
    manager.storages = [storage]
    manager._upload_stream = None
    manager._offload_stream = None
    req_id = "reserve-failure-owner"
    page_id = 1003

    def fake_offload(page_ids, alloc_num=0, **kwargs):
        assert page_ids == [page_id]
        _reserve_unbound_slots(storage, [0])
        storage.occupy_slots([0], time.time(), req_id=kwargs["req_id"])
        return [0], {page_id: 0}

    manager._offload = fake_offload
    manager.meta_server_get_fn = mock.Mock(
        side_effect=AssertionError("remote get must not launch"))
    with mock.patch.object(
        storage, "reserve_upload_targets",
        side_effect=RuntimeError("target reservation lost"),
    ):
        with pytest.raises(RuntimeError, match="target reservation lost"):
            manager.match_or_alloc([page_id], req_id=req_id)

    assert page_id not in manager._upload_in_flight
    manager.meta_server_get_fn.assert_not_called()
    assert req_id not in storage.slot_refs[0].compute_ref_ids
    assert not storage.slot_refs[0].loading_task_ids
    assert 0 in storage.free_slots


def test_remote_tensor_map_failure_rolls_back_without_quarantining_target() -> None:
    memory = _CpuPagedMemory("l1", page_count=3, storage_level="l1")
    storage = _make_storage("l1", memory, storage_level="l1")
    storage.group_layout_id = "layout"
    manager = SlotsManager("remote-map-failure", "l1", register_interval=0)
    manager.storages = [storage]
    manager._upload_stream = None
    manager._offload_stream = None
    req_id = "map-failure-owner"
    page_id = 1004

    def fake_offload(page_ids, alloc_num=0, **kwargs):
        assert page_ids == [page_id]
        _reserve_unbound_slots(storage, [0])
        storage.occupy_slots([0], time.time(), req_id=kwargs["req_id"])
        return [0], {page_id: 0}

    manager._offload = fake_offload
    manager.meta_server_get_fn = mock.Mock(
        side_effect=AssertionError("remote get must not launch"))
    with mock.patch(
        f"{_SLOTS_MODULE}.PagedMemory.gen_page_memory_map",
        side_effect=RuntimeError("invalid local tensor map"),
    ):
        with pytest.raises(RuntimeError, match="invalid local tensor map"):
            manager.match_or_alloc([page_id], req_id=req_id)

    assert page_id not in manager._upload_in_flight
    manager.meta_server_get_fn.assert_not_called()
    assert req_id not in storage.slot_refs[0].compute_ref_ids
    assert not storage.slot_refs[0].loading_task_ids
    assert 0 in storage.free_slots


def test_incoming_rollback_preserves_concurrently_republished_old_page() -> None:
    memory = _CpuPagedMemory("l2", page_count=3, storage_level="l2")
    storage = _make_storage("l2", memory, storage_level="l2")
    old_page_id = 1101
    dirty_slot = 0
    canonical_slot = 1
    _bind_page(storage, old_page_id, dirty_slot)
    storage.slot_refs[dirty_slot].offloading_task_ids.add("evict-old")

    snapshots = storage._reserve_incoming_slots(
        [dirty_slot], [2.0], "incoming-write")
    assert old_page_id not in storage.page_id_to_slot

    # While the incoming write is in flight, another producer publishes the
    # immutable old page into a different canonical slot.
    _bind_page(storage, old_page_id, canonical_slot)
    storage._rollback_incoming_slots(snapshots, "incoming-write")

    assert storage.page_id_to_slot[old_page_id] == canonical_slot
    assert storage.slot_refs[canonical_slot].page_id == old_page_id
    assert old_page_id in storage._multi_lru
    assert dirty_slot in storage.free_slots
    assert storage.slot_refs[dirty_slot].page_id is None


def test_same_req_failure_rolls_back_before_following_success_acquires_pin() -> None:
    memory = _CpuPagedMemory("l1", page_count=3, storage_level="l1")
    storage = _make_storage("l1", memory, storage_level="l1")
    manager = SlotsManager(
        "same-req-serialization", "l1",
        meta_server_can_evict_fn=lambda *args, **kwargs: [],
        meta_server_public_fn=lambda **_kwargs: None,
        register_interval=0,
    )
    manager.storages = [storage]
    manager._upload_stream = None
    manager._offload_stream = None
    page_id = 1201
    req_id = "shared-request"
    _bind_page(storage, page_id, 0)

    first_in_return = threading.Event()
    allow_first_failure = threading.Event()
    second_done = threading.Event()
    outcomes = {}

    def fail_first_tensor_map(*_args, **_kwargs):
        first_in_return.set()
        assert allow_first_failure.wait(timeout=5.0)
        raise RuntimeError("first transaction fails late")

    def first_call():
        try:
            manager.match_or_alloc(
                [page_id], return_tensor=True, req_id=req_id)
        except Exception as exc:
            outcomes["first_error"] = exc

    def second_call():
        outcomes["second"] = manager.match_or_alloc(
            [page_id], req_id=req_id)
        second_done.set()

    with mock.patch(
        f"{_SLOTS_MODULE}.PagedMemory.gen_page_memory_map",
        side_effect=fail_first_tensor_map,
    ):
        first = threading.Thread(target=first_call)
        second = threading.Thread(target=second_call)
        first.start()
        assert first_in_return.wait(timeout=5.0)
        second.start()
        # Same-req B must not observe A's temporary set membership as if it
        # were a pre-existing pin.
        assert not second_done.wait(timeout=0.1)
        allow_first_failure.set()
        first.join(timeout=5.0)
        second.join(timeout=5.0)

    assert not first.is_alive()
    assert not second.is_alive()
    assert isinstance(outcomes.get("first_error"), RuntimeError)
    assert outcomes["second"] == ([page_id], [0])
    assert req_id in storage.slot_refs[0].compute_ref_ids


def test_different_req_transactions_are_not_globally_serialized() -> None:
    manager = SlotsManager("different-req-parallel", "l1", register_interval=0)
    both_entered = threading.Event()
    release = threading.Event()
    active = 0
    max_active = 0
    state_lock = threading.Lock()
    errors = []

    def fake_impl(**_kwargs):
        nonlocal active, max_active
        with state_lock:
            active += 1
            max_active = max(max_active, active)
            if active == 2:
                both_entered.set()
        try:
            assert release.wait(timeout=5.0)
            return [], []
        finally:
            with state_lock:
                active -= 1

    manager._match_or_alloc_impl = fake_impl

    def invoke(req_id):
        try:
            manager.match_or_alloc([], req_id=req_id)
        except Exception as exc:
            errors.append(exc)

    first = threading.Thread(target=invoke, args=("request-a",))
    second = threading.Thread(target=invoke, args=("request-b",))
    first.start()
    second.start()
    try:
        assert both_entered.wait(timeout=5.0)
    finally:
        release.set()
    first.join(timeout=5.0)
    second.join(timeout=5.0)

    assert not first.is_alive()
    assert not second.is_alive()
    assert errors == []
    assert max_active == 2


def test_executor_batches_homogeneous_direct_operations_once() -> None:
    """Many Qwen KV components with one signature require one launch."""

    memory = _CpuPagedMemory("executor-direct", storage_level="l2")
    storage = _make_storage("executor-direct", memory, storage_level="l2")
    sources = [torch.full((8,), float(index)) for index in range(4)]
    destinations = [torch.zeros_like(source) for source in sources]
    prepared = [
        (_executor_operation(index, source, destination), None)
        for index, (source, destination) in enumerate(
            zip(sources, destinations)
        )
    ]

    with mock.patch(
        f"{_SLOTS_MODULE}.vectorized_copy_kernel",
        side_effect=_synchronous_cpu_copy,
    ) as batched_copy:
        storage._execute_transfer_plan(
            prepared, direction="offload", stream=None,
        )

    assert batched_copy.call_count == 1
    actual_sources, actual_destinations = batched_copy.call_args.args[:2]
    assert [id(tensor) for tensor in actual_sources] == [
        id(tensor) for tensor in sources
    ]
    assert [id(tensor) for tensor in actual_destinations] == [
        id(tensor) for tensor in destinations
    ]
    for source, destination in zip(sources, destinations):
        assert torch.equal(source, destination)


def test_executor_separates_heterogeneous_direct_operation_buckets() -> None:
    """dtype and byte-size differences must never share a vectorized launch."""

    memory = _CpuPagedMemory("executor-heterogeneous", storage_level="l2")
    storage = _make_storage(
        "executor-heterogeneous", memory, storage_level="l2",
    )
    # The first two operations are homogeneous.  The third has the same byte
    # count but a different dtype, while the fourth has a different byte count.
    sources = [
        torch.arange(2, dtype=torch.float32),
        torch.arange(2, dtype=torch.float32) + 10,
        torch.arange(4, dtype=torch.float16),
        torch.arange(3, dtype=torch.float32),
    ]
    destinations = [torch.zeros_like(source) for source in sources]
    prepared = [
        (_executor_operation(index, source, destination), None)
        for index, (source, destination) in enumerate(
            zip(sources, destinations)
        )
    ]
    launches = []

    def record_copy(src_tensors, dst_tensors, stream=None):
        launches.append((list(src_tensors), list(dst_tensors), stream))
        _synchronous_cpu_copy(src_tensors, dst_tensors, stream=stream)

    with mock.patch(
        f"{_SLOTS_MODULE}.vectorized_copy_kernel", side_effect=record_copy,
    ):
        storage._execute_transfer_plan(
            prepared, direction="offload", stream=None,
        )

    assert sorted(len(src_tensors) for src_tensors, _, _ in launches) == [1, 1, 2]
    assert len(launches) == 3
    for src_tensors, dst_tensors, _stream in launches:
        signatures = {
            (tensor.dtype, tensor.nbytes) for tensor in src_tensors
        }
        assert len(signatures) == 1
        assert [
            (tensor.dtype, tensor.nbytes) for tensor in dst_tensors
        ] == [
            (tensor.dtype, tensor.nbytes) for tensor in src_tensors
        ]
    for source, destination in zip(sources, destinations):
        assert torch.equal(source, destination)


def _executor_layout_spec(
    *, num_outer: int = 2, num_heads: int = 3,
) -> _LayoutTransferSpec:
    page_size = 2
    head_dim = 4
    return _LayoutTransferSpec(
        page_size=page_size,
        mid_shape=(num_outer,),
        slice_shape=(num_heads,),
        post_shape=(head_dim,),
        num_outer=num_outer,
        num_heads=num_heads,
        head_dim=head_dim,
        l1_shape=(page_size, num_outer, num_heads, head_dim),
    )


def test_layout_batch_cpu_fallback_roundtrips_every_pair() -> None:
    """The batch API must preserve the single-pair codec on its CPU path."""

    spec = _executor_layout_spec()
    numel = spec.page_size * spec.num_outer * spec.num_heads * spec.head_dim
    sources = [
        torch.arange(numel, dtype=torch.float32).reshape(spec.l1_shape),
        (torch.arange(numel, dtype=torch.float32) + 1000).reshape(
            spec.l1_shape
        ),
    ]
    universal = [
        torch.empty(
            spec.num_heads,
            1,
            spec.num_outer,
            spec.page_size,
            spec.head_dim,
        )
        for _ in sources
    ]

    assert _ZeroCopyLayoutConverter.block_to_universal_batch(
        list(zip(sources, universal)), spec, None,
    )
    for source, destination in zip(sources, universal):
        expected = source.reshape(
            spec.page_size,
            spec.num_outer,
            spec.num_heads,
            spec.head_dim,
        ).permute(2, 1, 0, 3).unsqueeze(1).contiguous()
        assert torch.equal(destination, expected)

    restored = [torch.empty_like(source) for source in sources]
    assert _ZeroCopyLayoutConverter.universal_to_block_batch(
        list(zip(universal, restored)), spec, None,
    )
    for source, destination in zip(sources, restored):
        assert torch.equal(destination, source)


def test_executor_batches_homogeneous_layout_operations_once() -> None:
    """Executor grouping, rather than the fallback loop, owns launch count."""

    memory = _CpuPagedMemory("executor-layout", storage_level="l2")
    storage = _make_storage("executor-layout", memory, storage_level="l2")
    spec = _executor_layout_spec()
    numel = spec.page_size * spec.num_outer * spec.num_heads * spec.head_dim
    sources = [
        torch.full(spec.l1_shape, float(index)) for index in range(3)
    ]
    destinations = [torch.empty(numel) for _ in sources]
    prepared = [
        (_executor_operation(index, source, destination), spec)
        for index, (source, destination) in enumerate(
            zip(sources, destinations)
        )
    ]

    with mock.patch.object(
        _ZeroCopyLayoutConverter,
        "block_to_universal_batch",
        return_value=True,
    ) as batch_convert:
        storage._execute_transfer_plan(
            prepared, direction="offload", stream=None,
        )

    assert batch_convert.call_count == 1
    pairs = batch_convert.call_args.args[0]
    assert [id(source) for source, _ in pairs] == [
        id(source) for source in sources
    ]
    assert [id(destination) for _, destination in pairs] == [
        id(destination) for destination in destinations
    ]
    assert batch_convert.call_args.args[1] == spec


def test_executor_fences_cuda_stream_when_batched_copy_raises() -> None:
    """Batching must not weaken the copy-error/fence transaction boundary."""

    class FakeCudaStream:
        def __init__(self):
            self.device = torch.device("cuda", 0)
            self.synchronize_calls = 0

        def synchronize(self):
            self.synchronize_calls += 1

    memory = _CpuPagedMemory("executor-fence", storage_level="l2")
    storage = _make_storage("executor-fence", memory, storage_level="l2")
    source = torch.ones(4)
    destination = torch.zeros_like(source)
    prepared = [(_executor_operation(1, source, destination), None)]
    supplied_stream = FakeCudaStream()

    with mock.patch(
        f"{_SLOTS_MODULE}.torch.cuda.Stream", FakeCudaStream,
    ), mock.patch(
        f"{_SLOTS_MODULE}.torch.cuda.stream",
        side_effect=lambda _stream: ExitStack(),
    ), mock.patch.object(
        storage, "_cuda_device_index", return_value=0,
    ), mock.patch(
        f"{_SLOTS_MODULE}.vectorized_copy_kernel",
        side_effect=RuntimeError("batched copy exploded"),
    ):
        with pytest.raises(RuntimeError, match="batched copy exploded"):
            storage._execute_transfer_plan(
                prepared, direction="offload", stream=supplied_stream,
            )

    assert supplied_stream.synchronize_calls == 1
