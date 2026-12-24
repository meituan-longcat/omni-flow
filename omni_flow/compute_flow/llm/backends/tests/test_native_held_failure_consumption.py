"""Real Host held-session activation reuse after a failed numerical input row."""
import copy
import pytest
import torch
from .native_held_checkpoint_fixture import NativeHeldCheckpointFixture, actual_hybrid_request_pool


def test_actual_held_cursor_and_checkpoint_survive_failed_next_activation():
    with NativeHeldCheckpointFixture() as fixture:
        from omni_flow.compute_flow.llm.backends.sglang.native_driver_binding import bind_numerical_slot_release
        from sglang.srt.managers.schedule_batch import ReqKvInfo
        from sglang.srt.mem_cache.static_kv_storage import acquire_rows
        pool = actual_hybrid_request_pool(tracking=1)
        fixture.scheduler.bind_numerical_slots(bind_numerical_slot_release(pool))
        info, resident = fixture.writer(prefill=64)
        first_wire, first_checkpoint = fixture.checkpoint_output()
        info.update(first_checkpoint, max_new_tokens=0,
            native_input_views=fixture.current({"feature": torch.full((64, 2), 7.)}))
        first = fixture.admit(info)
        assert first in fixture.engine.ready
        first.kv = ReqKvInfo()
        assert acquire_rows(pool, pool.state, [first]) is not None
        assert int(first.kv.mamba_pool_idx) == resident
        first.kv.kv_allocated_len = 1
        first.output_ids, first.finished_len = [], None
        expected = {}
        def initialize(batch):
            for ordinal, (name, plane) in enumerate(fixture.planes.items()):
                plane[resident].fill_(ordinal + 3)
                expected[name] = plane[resident].clone()
        first_batch, _ = fixture.forward_inputs(first, resident, 0, 64, kernel=initialize)
        assert first.native_prepared_request.accepted_end == 64
        fixture.finish(first)
        assert first.output_extra_info["native_state_checkpoint"]["end"] == 64
        assert first.kv.is_kv_released and first.kv.req_pool_idx is None
        with pytest.raises(Exception, match="closed|prepared|admission"):
            first.native_prepared_request.preserves_resource_group("linear_state")
        guards = [fixture.client.held_forward_worker(ticket, 0) for ticket in fixture.held_tickets]
        assert all(guard is not None and guard.cursor == 64 and not guard.recorded for guard in guards)
        assert all(not grant.closed for guard in guards for grant in guard.grants)
        snapshot = fixture.read_output(first_wire)
        assert snapshot["__endpoint__"][0].tolist() == [64, 0]
        for name in fixture.field_names:
            torch.testing.assert_close(snapshot[name][0], expected[name], rtol=0, atol=0)

        failed_wire, failed_checkpoint = fixture.checkpoint_output()
        again = copy.deepcopy(info)
        again.update(failed_checkpoint, prefix_len=64, prefill_len=65,
            native_input_views=fixture.current({"feature": torch.full((65, 2), 8.)}))
        failed = fixture.admit(again)
        assert failed in fixture.engine.ready
        failed.kv = ReqKvInfo()
        assert acquire_rows(pool, pool.state, [failed]) is not None
        assert int(failed.kv.mamba_pool_idx) == resident
        failed.kv.kv_allocated_len = 1
        assert not failed.kv.mamba_needs_clear, "original held activation must preserve real numerical state"
        failed.output_ids, failed.finished_len = [], None
        # The retained ORIGINAL guard is currently mounted by the second
        # request. A competing activation on that same owner cannot enter.
        for guard in guards:
            with pytest.raises(Exception, match="mounted|idle"):
                guard.begin_activation(64)
        def selected_input_failure(**kwargs):
            kwargs["buffers"]["feature"].fill_(11)
            raise ValueError("actual selected input failed after its Host numerical write")
        def dummy_kernel(batch):
            for plane in fixture.planes.values():
                plane[resident].fill_(123)
        failed_batch, _ = fixture.forward_inputs(failed, resident, 64, 1,
            kernel=dummy_kernel, hook=selected_input_failure)
        handle = failed_batch._omni_numerical_invocation
        handle.bind_result_iteration(2)
        assert handle.consume_input_outcome([failed], 2).failed_rows == [0]
        assert failed.output_ids == []
        assert failed.native_prepared_request.accepted_end == 64
        fixture.wait(lambda: failed in fixture.engine.delivered)
        assert "native_state_checkpoint" not in failed.output_extra_info
        assert len(fixture.engine.failure_outputs) == 1
        assert failed.kv.is_kv_released and failed.kv.req_pool_idx is None
        assert fixture.engine.failure_outputs[0].rid == failed.rid
        assert all(guard.cursor == 64 and not guard.recorded for guard in guards)
        assert all(not grant.closed for guard in guards for grant in guard.grants)

        # Reuse the SAME held owner in a third real activation. Restore only
        # the last successful exact checkpoint, never the failed dummy result.
        third_wire, third_checkpoint = fixture.checkpoint_output()
        continuation = copy.deepcopy(again)
        continuation.update(third_checkpoint,
            # Each activation owns a distinct input reader. The failed
            # activation has correctly revoked its original export.
            native_input_views=fixture.current({"feature": torch.full((65, 2), 8.)}),
            native_state_restore=fixture.restore_descriptor(first_wire, 64, 0))
        third = fixture.admit(continuation)
        assert third in fixture.engine.ready
        third.kv = ReqKvInfo()
        assert acquire_rows(pool, pool.state, [third]) is not None
        assert int(third.kv.mamba_pool_idx) == resident
        third.kv.kv_allocated_len = 1
        assert not third.kv.mamba_needs_clear, "original held activation must preserve real numerical state"
        third.output_ids, third.finished_len = [], None
        seen = []
        def after_restore(batch):
            for name, plane in fixture.planes.items():
                torch.testing.assert_close(plane[resident], expected[name], rtol=0, atol=0)
                plane[resident].fill_(19)
            seen.append(True)
        third_batch, _ = fixture.forward_inputs(third, resident, 64, 1, kernel=after_restore)
        assert seen == [True]
        fixture.finish(third)
        assert third.native_prepared_request.accepted_end == 65
        assert third.output_extra_info["native_state_checkpoint"]["end"] == 65
        assert all(guard.cursor == 65 and not guard.recorded for guard in guards)
        saved = fixture.read_output(third_wire)
        # The admitted two-row terminal ring selects end % 2; consume the
        # exact row advertised by the real completion instead of assuming 0.
        saved_row = third.output_extra_info["native_state_checkpoint"]["row"]
        assert saved_row == 65 % third_checkpoint["native_state_checkpoint_terminal_slots"]
        assert saved["__endpoint__"][saved_row].tolist() == [65, saved_row]
        for name in fixture.field_names:
            assert torch.all(saved[name][saved_row] == 19).item()
        assert fixture.control.active_requests == 0
        assert third.kv.is_kv_released and third.kv.req_pool_idx is None
        assert sorted(pool.free_slots) == [1, 2, 3, 4]
        del first_batch, failed_batch, third_batch, handle
        # Fixture exit closes the original worker-session endpoints and then
        # original producers/leases/model pools. Native health must be zero.
