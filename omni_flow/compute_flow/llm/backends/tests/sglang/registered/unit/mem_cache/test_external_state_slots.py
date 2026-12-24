"""Numerical slot projection from real original native prepared state.

No Python ComponentPlacement/activation object is a request authority. Invalid
wire/duplicate placement validation is exercised on the original Rust workers.
"""
import copy
import pytest
import torch
from omni_flow.compute_flow.llm.backends.sglang.slots import ExternalStateSlotAllocator
from omni_flow.compute_flow.llm.backends.tests.native_checkpoint_batch_fixture import NativeCheckpointFixture
from omni_flow.compute_flow.llm.backends.tests.native_held_checkpoint_fixture import (
    NativeHeldCheckpointFixture, actual_hybrid_request_pool)
from sglang.srt.managers.schedule_batch import ReqKvInfo
from omni_flow.compute_flow.llm.backends.sglang.native_driver_binding import bind_numerical_slot_release


def test_unprepared_python_receipt_has_no_local_allocation_fallback():
    from types import SimpleNamespace
    allocator = ExternalStateSlotAllocator(size=8, device="cpu")
    fake = SimpleNamespace(input_extra_infos={"omni_flow": {"native_component_placements": [["not authority"]]}})
    with pytest.raises(TypeError, match="original NativePreparedRequest"):
        allocator.request_slots(fake)
    with pytest.raises(TypeError, match="original NativePreparedRequest"):
        allocator.preserves_request_state(fake)
    with pytest.raises(RuntimeError, match="native per-request grant"):
        allocator.alloc(1)
    assert not hasattr(allocator, "free_slots")


@pytest.mark.parametrize("tracking,lazy", [(1, False), (2, False), (2, True)])
def test_actual_native_state_and_tracking_geometry_feed_real_hybrid_pool(tracking, lazy):
    from sglang.srt.mem_cache.static_kv_storage import acquire_rows
    with NativeHeldCheckpointFixture() as fixture:
        fixture.state_workspace_slots = tracking
        pool = actual_hybrid_request_pool(tracking=tracking, lazy=lazy)
        fixture.scheduler.bind_numerical_slots(bind_numerical_slot_release(pool))
        info, resident = fixture.writer(prefill=64)
        info.update(max_new_tokens=0,
            native_input_views=fixture.current({"feature": torch.ones(64, 2)}))
        request = fixture.admit(info)
        request.kv = ReqKvInfo()
        assert acquire_rows(pool, pool.state, [request]) is not None
        request.kv.kv_allocated_len = 1
        granted, workspace = pool.mamba_allocator.request_slots(request, tracking_slots=tracking)
        assert granted.tolist() == [resident]
        assert workspace.numel() == tracking and len(set(workspace.tolist())) == tracking
        assert resident not in workspace.tolist()
        assert int(request.kv.mamba_pool_idx) == resident
        assert request.kv.mamba_ping_pong_track_buffer.tolist() == (
            [int(workspace[0]), -1] if lazy else workspace.tolist())
        # Mutable old metadata is neither read nor granted authority.
        request.input_extra_infos["omni_flow"]["native_component_placements"] = [["poisoned legacy DTO"]]
        again, _ = pool.mamba_allocator.request_slots(request, tracking_slots=tracking)
        assert again.tolist() == [resident]
        if lazy:
            from sglang.srt.managers.schedule_batch import ScheduleBatch
            from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage
            from types import SimpleNamespace
            alloc = SimpleNamespace(state=pool.state, state_slots=pool.mamba_allocator, storage=None)
            alloc.storage = StaticKVStorage(pool, alloc)
            batch = object.__new__(ScheduleBatch)
            batch.req_to_token_pool = pool
            batch.token_to_kv_pool_allocator = alloc
            batch.reqs = [request]
            batch.seq_lens_cpu = torch.tensor([64])
            batch.tree_cache = None
            batch.mamba_lazy_prealloc_at_boundary(torch.tensor([True]))
            assert request.kv.mamba_ping_pong_track_buffer.tolist() == workspace.tolist()
        fixture.forward_inputs(request, resident, 0, 64, kernel=lambda batch: None)
        fixture.finish(request)
        assert request.kv.mamba_pool_idx is None and request.kv.req_pool_idx is None
        assert sorted(pool.free_slots) == [1, 2, 3, 4]
        for method in (request.native_prepared_request.state_slots,
                       request.native_prepared_request.preserves_resource_group):
            with pytest.raises(Exception, match="closed|prepared|admission"):
                method("linear_state")


def test_tracking_mismatch_and_wrong_group_do_not_consume_numerical_row():
    from sglang.srt.mem_cache.static_kv_storage import acquire_rows
    with NativeHeldCheckpointFixture() as fixture:
        info, resident = fixture.writer(prefill=64)
        info["max_new_tokens"] = 0
        request = fixture.admit(info)
        pool = actual_hybrid_request_pool(tracking=2)  # original native grant has only one workspace
        request.kv = ReqKvInfo()
        free = list(pool.free_slots)
        with pytest.raises(ValueError, match="tracking geometry"):
            acquire_rows(pool, pool.state, [request])
        assert pool.free_slots == free and request.kv.req_pool_idx is None
        with pytest.raises(Exception, match="group|placements"):
            request.native_prepared_request.state_slots("unbound-group")
        # The rejected test pool allocated no numerical row. This integration
        # then uses the fixture's explicit model-plane-only topology to drain.
        del request.kv
        fixture.forward_inputs(request, resident, 0, 64, kernel=lambda batch: None)
        fixture.finish(request)


@pytest.mark.parametrize("change", ["duplicate_group", "wrong_kind", "missing_group"])
def test_native_writer_schema_rejection_does_not_allocate_scheduler_state(change):
    with NativeCheckpointFixture() as fixture:
        info, _ = fixture.writer(prefill=64)
        groups = info["native_forward_handoff"]["groups"]
        index = next(index for index, group in enumerate(groups)
            if group["resource_group"]["kind"] == "state_slots")
        if change == "duplicate_group":
            groups.append(copy.deepcopy(groups[index]))
        elif change == "wrong_kind":
            groups[index]["resource_group"]["kind"] = "token_pages"
        else:
            fixture.cancelled_producer_tickets.add(groups[index]["handoff"]["ticket"])
            del groups[index]
        info["max_new_tokens"] = 0
        request = fixture.admit(info)
        assert request not in fixture.engine.ready
        assert request in fixture.engine.delivered and fixture.control.active_requests == 0
        assert len(fixture.engine.failure_outputs) == 1
        assert "native_state_checkpoint" not in request.output_extra_info


def test_hybrid_allocator_keeps_composite_kvcache_and_native_full_geometry():
    from types import SimpleNamespace
    from omni_flow.compute_flow.llm.backends.sglang.slots import create_external_allocator
    from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool
    pool = object.__new__(HybridLinearKVPool)
    pool.size, pool.page_size, pool.dtype, pool.device = 32, 4, torch.float32, "cpu"
    pool.full_kv_pool = SimpleNamespace(size=32, page_size=4,
        external_physical_token_capacity=36, external_reserved_tokens=4)
    pool.mamba_pool = SimpleNamespace(external_state_slot_capacity=11)
    allocator = create_external_allocator(pool)
    assert allocator.get_kvcache() is pool
    assert allocator.physical_token_capacity == 36 and allocator.reserved_tokens == 4
    pool.mamba_pool = SimpleNamespace()
    with pytest.raises(ValueError, match="mapped native state"):
        create_external_allocator(pool)
