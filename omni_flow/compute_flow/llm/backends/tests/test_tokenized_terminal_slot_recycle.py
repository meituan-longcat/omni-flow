"""Real DTO/Req ownership with the production numerical pool release binding.

No Tokenized DTO gains a fictitious Req.kv. The original native Entry's borrow
projection alone determines whether a numerical row ever existed. Actual native
sender acceptance and original request retirement still precede fixture drain.
"""
import pytest

from .native_request_batch_fixture import NativeBatchFixture
from .test_native_transport_cleanup import transport, numerical
from omni_flow.compute_flow.llm.backends.sglang.native_driver_binding import bind_numerical_slot_release
from sglang.srt.managers.io_struct import AbortReq
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.test.test_utils import published_topology


@pytest.mark.parametrize("outcome", ["preparation_refusal", "reject_before_req", "cancel_before_req"])
def test_real_tokenized_rejection_has_no_numerical_slot_and_drains_original_entry(outcome):
    with published_topology(device="cpu"), NativeBatchFixture() as fixture:
        pool = ReqToTokenPool(1, 8, "cpu", False)
        fixture.scheduler.bind_numerical_slots(bind_numerical_slot_release(pool))
        before = (list(pool.free_slots), pool.req_generation.clone())
        value = transport(fixture, mm_inputs=None, invalid=outcome == "preparation_refusal")
        assert not hasattr(value, "kv")
        if outcome == "preparation_refusal":
            assert value not in fixture.engine.ready
            assert value in fixture.engine.delivered
            assert "prefill_len" in fixture.engine.failure_outputs[0].finished_reason["message"]
        else:
            assert value in fixture.engine.ready
            if outcome == "reject_before_req":
                fixture.scheduler.reject(value, AbortReq(rid=value.rid, finished_reason={
                    "type": "abort", "status_code": 422, "message": "original before-Req refusal"}))
            else:
                fixture.scheduler.abort(AbortReq(rid=value.rid), set())
            fixture.wait(lambda: value in fixture.engine.delivered)
        assert len(fixture.engine.failure_outputs) == 1
        reply = fixture.engine.failure_outputs[0]
        assert reply.rid == value.rid
        if outcome == "reject_before_req":
            assert reply.finished_reason["status_code"] == 422
            assert reply.finished_reason["message"] == "original before-Req refusal"
        elif outcome == "cancel_before_req":
            assert reply.finished_reason["status_code"] == 499
        assert pool.free_slots == before[0]
        assert (pool.req_generation == before[1]).all()
        assert not hasattr(value, "kv")
        assert fixture.control.active_requests == 0
        fixture.scheduler.poll()
        fixture.engine.observe_failure_outputs(fixture.requests)
        assert len(fixture.engine.failure_outputs) == 1
        fixture.scheduler.close()
        fixture.control.close()
        assert fixture.progress.retained_count == 0


def test_actual_borrowed_req_recycles_its_real_slot_without_touching_transport_schema():
    with published_topology(device="cpu"), NativeBatchFixture() as fixture:
        pool = ReqToTokenPool(1, 8, "cpu", False)
        fixture.scheduler.bind_numerical_slots(bind_numerical_slot_release(pool))
        value = transport(fixture, mm_inputs=None)
        assert value in fixture.engine.ready and not hasattr(value, "kv")
        request = numerical(fixture, value)  # actual SG Req, actual native borrow
        row, = pool.alloc([request])
        request.kv.kv_allocated_len = 1
        assert pool.available_size() == 0 and request.kv.holds_kv
        fixture.scheduler.abort(AbortReq(rid=request.rid), set())
        fixture.wait(lambda: value in fixture.engine.delivered)
        assert fixture.control.active_requests == 0
        assert pool.free_slots.count(row) == 1
        assert request.kv.is_kv_released and request.kv.req_pool_idx is None
        assert not hasattr(value, "kv")
        fixture.scheduler.poll()
        assert pool.free_slots.count(row) == 1
        fixture.scheduler.close()
        fixture.control.close()
        assert fixture.progress.retained_count == 0
