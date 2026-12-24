"""Actual native Host output publication/terminal and numerical callback wire.

The deleted Python output-agreement/event/finish helpers are not test subjects.
Original PG TP2 tests are below; this file must not silently skip when the
explicit torch-collective verification build is unavailable.
"""
from types import SimpleNamespace
import pytest
import torch
from omni_flow.compute_flow.llm.backends.sglang.request_bridge import merge_callback_outputs
from omni_flow.compute_flow.llm.backends.tests.native_request_batch_fixture import NativeBatchFixture

def test_callback_coalescing_keeps_every_native_bundle_without_mutating_inputs():
    first = {"output_extra_info": {"native_output_rows": [{"start": 0, "end": 3}]}}
    last = {"output_extra_info": {"native_output_rows": [{"start": 3, "end": 7}], "proof": "last"}}
    combined = merge_callback_outputs([first, last], last)
    assert combined["output_extra_info"]["native_output_rows"] == [
        {"start": 0, "end": 3}, {"start": 3, "end": 7}]
    assert combined["output_extra_info"]["proof"] == "last"
    assert last["output_extra_info"]["native_output_rows"] == [{"start": 3, "end": 7}]




@pytest.mark.parametrize("dtype", [torch.uint8, torch.int64, torch.float32])
def test_original_output_receipt_preserves_dtype_range_and_consumes_frontier_once(dtype):
    with NativeBatchFixture() as fixture:
        expected = torch.arange(6, dtype=dtype).reshape(3, 2)
        wire = fixture.outputs({"feature": torch.empty(3, 2, dtype=dtype)})
        request = fixture.admit(dict(prefill_len=1, max_new_tokens=3, native_output_stream=wire))
        for step in range(3):
            fixture.forward([request], [(step, 1)], {},
                sample=(torch.tensor([step + 11]), {"feature": expected[step:step + 1]}))
            request.output_ids = list(range(11, step + 12))
            fixture.scheduler.publish_outputs([request])
            packets = request.output_extra_info["native_output_rows"]
            assert [(packet["start"], packet["end"]) for packet in packets] == [(step, step + 1)]
            fixture.scheduler.publish_outputs([request])
            assert "native_output_rows" not in request.output_extra_info
        fixture.finish(request)
        actual = fixture.read_output(wire)["feature"]
        assert actual.dtype == dtype
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert fixture.control.active_requests == 0


@pytest.mark.parametrize("change", ["format", "duplicate_names", "missing_rank", "negative_max_rows"])
def test_output_schema_rejection_joins_original_terminal_without_writer_import(change):
    import json
    with NativeBatchFixture() as fixture:
        value = json.loads(fixture.outputs({"feature": torch.empty(2, 2)}))
        if change == "format":
            value["format"] = "packed_v1"
        elif change == "duplicate_names":
            value["names"] *= 2
        elif change == "missing_rank":
            value["allocations_by_rank"] = []
        else:
            value["max_rows"] = -1
        request = fixture.admit(dict(prefill_len=1, max_new_tokens=1,
            native_output_stream=json.dumps(value)))
        assert request not in fixture.engine.ready
        assert request in fixture.engine.delivered
        assert fixture.control.active_requests == 0
        assert len(fixture.engine.failure_outputs) == 1
        assert "native_output_rows" not in request.output_extra_info


def test_failed_output_row_has_no_packet_and_healthy_source_offset_is_preserved():
    with NativeBatchFixture() as fixture:
        currents = fixture.currents({"feature": torch.ones(1, 2)}, count=2)
        wires = [fixture.outputs({"feature": torch.empty(2, 2)}) for _ in range(2)]
        requests = fixture.admit_many([(dict(prefill_len=1, max_new_tokens=1,
            native_input_views=currents[index],
            native_output_stream=wire), [index + 1], None)
            for index, wire in enumerate(wires)])
        fixture.require_ready(requests)
        def hook(**kwargs):
            if kwargs["req"] is requests[0]:
                raise ValueError("actual selected input hook failed")
        fixture.forward(requests, [(0, 1)] * 2, {"feature": torch.empty(2, 2)},
            prefill=hook, sample=(torch.tensor([11, 22]),
                {"feature": torch.tensor([[3., 3.], [4., 4.]])}))
        fixture.scheduler.publish_outputs(requests)
        assert "native_output_rows" not in requests[0].output_extra_info
        assert requests[0].native_prepared_request.accepted_end == 0
        packet, = requests[1].output_extra_info["native_output_rows"]
        assert (packet["start"], packet["end"]) == (0, 1)
        for request in requests:
            fixture.finish(request)
        assert requests[0].output_extra_info.get("native_state_checkpoint") is None
        assert len(fixture.engine.failure_outputs) == 1
        actual = fixture.read_output(wires[1])["feature"]
        torch.testing.assert_close(actual[0], torch.tensor([4., 4.]), rtol=0, atol=0)
        # Unwritten producer bytes are unspecified, not an invented zero/sentinel.
        # Absence of a packet + original accepted_end=0 is the bad-row assertion.


@pytest.mark.parametrize("cancelled", [False, True])
def test_real_numerical_slot_is_not_reusable_until_original_terminal_and_delivery(cancelled):
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
    from sglang.srt.managers.schedule_batch import ReqKvInfo
    from omni_flow.compute_flow.llm.backends.sglang.native_driver_binding import bind_numerical_slot_release
    with NativeBatchFixture() as fixture:
        pool = ReqToTokenPool(2, 8, "cpu", False)
        fixture.scheduler.bind_numerical_slots(bind_numerical_slot_release(pool))
        request = fixture.admit(dict(prefill_len=1, max_new_tokens=0,
            native_input_views=fixture.current({"value": torch.tensor([[7.]])})))
        request.kv = ReqKvInfo()
        assert pool.alloc([request]) is not None
        row = request.kv.req_pool_idx
        request.kv.kv_allocated_len = 1
        batch, _ = fixture.forward([request], [(0, 1)], {"value": torch.empty(1, 1)}, auto_finish=False)
        from sglang.srt.managers.io_struct import AbortReq
        if cancelled:
            fixture.scheduler.abort(AbortReq(rid=request.rid), set())
        else:
            request.finished_reason = {"type": "length"}
            fixture.scheduler.ready_outputs([request])
        fixture.scheduler.poll()
        assert fixture.control.active_requests == 1
        assert row not in pool.free_slots and request.kv.holds_kv
        assert not fixture.engine.delivered
        # This releases the numerical scope, NOT an invented completion event.
        # Its native pending operations and original terminal still have to join.
        del batch._omni_numerical_invocation
        del batch
        import gc
        gc.collect()
        fixture.wait(lambda: request in fixture.engine.delivered)
        assert fixture.control.active_requests == 0
        assert pool.free_slots.count(row) == 1
        assert request.kv.req_pool_idx is None and request.kv.is_kv_released
        fixture.scheduler.poll()
        assert pool.free_slots.count(row) == 1


def test_numerical_slot_override_requires_actual_explicit_declaration():
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
    from omni_flow.compute_flow.llm.backends.sglang.native_driver_binding import bind_numerical_slot_release
    from sglang.srt.integration.numerical_slot_release import numerical_slot_method
    class Undeclared(ReqToTokenPool):
        def free(self, request):
            super().free(request)
    with pytest.raises((TypeError, AttributeError), match="declar|omni_numerical_slot"):
        bind_numerical_slot_release(Undeclared(1, 4, "cpu", False))
    class Declared(ReqToTokenPool):
        @numerical_slot_method
        def free(self, request):
            super().free(request)
    assert bind_numerical_slot_release(Declared(1, 4, "cpu", False)) is not None


def test_numerical_cleanup_exception_keeps_original_entry_unknown_without_replaying_send():
    import sys
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
    from sglang.srt.managers.schedule_batch import ReqKvInfo
    from omni_flow.compute_flow.llm.backends.sglang.native_driver_binding import bind_numerical_slot_release
    from sglang.srt.integration.numerical_slot_release import numerical_slot_method
    class FailingPool(ReqToTokenPool):
        @numerical_slot_method
        def free(self, request):
            self.attempts += 1
            raise ValueError("actual declared numerical recycling failed")
    fixture = NativeBatchFixture()
    fixture.__enter__()
    try:
        pool = FailingPool(1, 4, "cpu", False)
        pool.attempts = 0
        fixture.scheduler.bind_numerical_slots(bind_numerical_slot_release(pool))
        request = fixture.admit(dict(prefill_len=1, max_new_tokens=0))
        request.kv = ReqKvInfo()
        assert pool.alloc([request]) is not None
        request.kv.kv_allocated_len = 1
        with pytest.raises(Exception, match="recycl|unconfirmed|confirmed"):
            fixture.finish(request)
        assert fixture.control.active_requests == 1 and pool.attempts == 1
        assert request.kv.holds_kv
        with pytest.raises(Exception, match="drain|retire"):
            fixture.scheduler.close()
        with pytest.raises(Exception):
            fixture.scheduler.poll()
        assert pool.attempts == 1
    finally:
        # Deliberately Unknown owner is isolated; never fake an ACK/retirement
        # to satisfy normal success teardown. Private daemon scope ends here.
        fixture.engine.close_test_sockets()
        fixture._fixture.__exit__(*sys.exc_info())


def _original_pg_worker(rank, store, mode, report):
    import datetime
    import json
    import sys
    import torch.distributed as dist
    from pathlib import Path
    from sglang.srt.managers.io_struct import AbortReq
    from sglang.srt.managers.schedule_batch import ReqKvInfo
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
    from sglang.srt.integration.numerical_slot_release import numerical_slot_method
    from omni_flow.compute_flow.llm.backends.tests.native_batch_collective_fixture import NativeCollectiveBatchFixture
    dist.init_process_group("gloo", init_method="file://" + store, rank=rank,
        world_size=2, timeout=datetime.timedelta(seconds=45))
    class Pool(ReqToTokenPool):
        @numerical_slot_method
        def free(self, request):
            self.attempts += 1
            if mode == "cleanup-failure" and rank == 1:
                raise ValueError("peer declared numerical cleanup failure")
            super().free(request)
    pool = Pool(4, 8, "cpu", False)
    pool.attempts = 0
    fixture = NativeCollectiveBatchFixture(rank, dist.group.WORLD, numerical_pool=pool)
    entered = False
    unknown = False
    try:
        fixture.__enter__()
        entered = True
        wires = [fixture.outputs({"feature": torch.empty(2, 2)}) for _ in range(2)] if rank == 0 else [None, None]
        currents = fixture.currents({"feature": torch.tensor([[3., 4.]])}, count=2)
        metadata = [dict(prefill_len=1, max_new_tokens=1,
            native_input_views=current) for current in currents]
        for values, wire in zip(metadata, wires):
            if wire is not None:
                values["native_output_stream"] = wire
        requests = fixture.admit_many([(values, [index + 1], None) for index, values in enumerate(metadata)])
        fixture.require_ready(requests)
        for request in requests:
            request.kv = ReqKvInfo()
        assert pool.alloc(requests) is not None
        for request in requests:
            request.kv.kv_allocated_len = 1
        def hook(**kwargs):
            kwargs["buffers"]["feature"][kwargs["buffer_offset"]].fill_(9)
            if mode == "input-failure" and rank == 1 and kwargs["req"] is requests[0]:
                raise ValueError("rank-one confirmed selected input failure")
        buffers = {"feature": torch.empty(2, 2)}
        batch, _ = fixture.forward(requests, [(0, 1)] * 2, buffers, prefill=hook,
            sample=(torch.tensor([11, 22]), {"feature": torch.tensor([[3., 3.], [4., 4.]])}))
        fixture.scheduler.publish_outputs(requests)
        if rank == 0:
            for index, request in enumerate(requests):
                if mode == "input-failure" and index == 0:
                    assert "native_output_rows" not in request.output_extra_info
                else:
                    packet, = request.output_extra_info["native_output_rows"]
                    assert (packet["start"], packet["end"]) == (0, 1)
        else:
            assert all("native_output_rows" not in request.output_extra_info for request in requests)
        if mode == "input-failure":
            # rank0 is locally healthy. It still receives the peer's actual
            # confirmed row failure from the original PG before kernel/sample.
            batch._omni_numerical_invocation.bind_result_iteration(11)
            outcome = batch._omni_numerical_invocation.consume_input_outcome(requests, 11)
            assert outcome.failed_rows == [0]
            assert requests[0].native_prepared_request.accepted_end == 0
            assert requests[1].native_prepared_request.accepted_end == 1
            torch.testing.assert_close(buffers["feature"], torch.tensor([[0., 0.], [9., 9.]]))
        elif mode == "cleanup-failure":
            # One real terminal cohort, not per-request collective calls.
            for request in requests:
                request.finished_reason = {"type": "length"}
            fixture.scheduler.ready_outputs(requests)
            with pytest.raises(Exception, match="recycl|confirmed|confirmation|cleanup|unconfirmed"):
                fixture.wait(lambda: fixture.control.active_requests == 0)
            unknown = True
            assert fixture.control.active_requests == 2
            assert pool.attempts >= 1
            # A second original checkpoint sequence cannot replay either the
            # already accepted frame or numerical cleanup after peer Unknown.
            attempts = pool.attempts
            with pytest.raises(Exception):
                fixture.scheduler.poll()
            assert pool.attempts == attempts
            Path(report).write_text(json.dumps(dict(rank=rank, retained=2,
                attempts=attempts, original_group=True)))
            return
        # Close a single ordered cohort on every rank. Nonemitter rank1 does
        # not invent a local reply; only rank0 receives actual native AbortReq.
        for request in requests:
            fixture.scheduler.abort(AbortReq(rid=request.rid), set())
        fixture.wait(lambda: fixture.control.active_requests == 0)
        if rank == 0:
            fixture.engine.observe_failure_outputs(requests)
            assert len(fixture.engine.failure_outputs) == 2
            assert {frame.rid for frame in fixture.engine.failure_outputs} == {request.rid for request in requests}
        else:
            assert not fixture.engine.failure_outputs
        assert pool.attempts == 2
        assert all(not request.kv.holds_kv for request in requests)
        if rank == 0:
            for index, wire in enumerate(wires):
                if mode == "input-failure" and index == 0:
                    continue
                actual = fixture.read_output(wire)["feature"]
                torch.testing.assert_close(actual[0], torch.full((2,), 3. + index), rtol=0, atol=0)
        assert all("native_state_checkpoint" not in request.output_extra_info for request in requests)
        Path(report).write_text(json.dumps(dict(rank=rank, retained=0,
            attempts=pool.attempts, original_group=True)))
    finally:
        if entered:
            if unknown:
                # Preserve Unknown without fake ACK/retire, in isolated ranks.
                fixture.engine.close_test_sockets()
                fixture._fixture.__exit__(*sys.exc_info())
            else:
                fixture.__exit__(*sys.exc_info())
        dist.destroy_process_group()


@pytest.mark.parametrize("mode", ["success", "input-failure", "cleanup-failure"])
def test_original_native_tp2_publication_terminal_and_cleanup_cohort(tmp_path, mode):
    """Requires matched --features torch-collective, never downgrade to TP1."""
    import multiprocessing
    import json
    import time
    context = multiprocessing.get_context("spawn")
    processes = [context.Process(target=_original_pg_worker,
        args=(rank, str(tmp_path / "original-cpu-group"), mode,
            str(tmp_path / f"rank-{rank}.json"))) for rank in range(2)]
    try:
        for process in processes:
            process.start()
        deadline = time.monotonic() + 150
        for process in processes:
            process.join(max(0, deadline - time.monotonic()))
        assert [process.exitcode for process in processes] == [0, 0], "original TP2 ranks diverged/failed; inspect child errors"
        rows = [json.loads((tmp_path / f"rank-{rank}.json").read_text()) for rank in range(2)]
        assert all(row["original_group"] for row in rows)
        assert [row["retained"] for row in rows] == ([2, 2] if mode == "cleanup-failure" else [0, 0])
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join()
