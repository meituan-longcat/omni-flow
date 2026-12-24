"""Actual native Entry preparation; no deleted Python resource callbacks.

TP2 preparation/publication failure agreement lives in the actual original-PG
fixture gates in mm/test_output_stream.py and mm/test_native_forward_cancellation.py.
"""
from types import SimpleNamespace
import pytest
import torch
from omni_flow.compute_flow.llm.backends.tests.native_request_batch_fixture import (
    NativeBatchFixture,
    NumericalRequest,
)


def test_actual_ready_projection_is_original_and_close_refuses_live_entry():
    with NativeBatchFixture() as fixture:
        current = fixture.current({"feature": torch.tensor([[3., 5.]])})
        request = fixture.admit(dict(prefill_len=1, max_new_tokens=0, native_input_views=current))
        prepared = request.native_prepared_request
        assert fixture.engine.ready == [request] and fixture.control.active_requests == 1
        with pytest.raises(Exception, match="drain|retire|request"):
            fixture.control.close()
        buffer = {"feature": torch.empty(1, 2)}
        fixture.forward([request], [(0, 1)], buffer)
        assert request.native_prepared_request is prepared
        torch.testing.assert_close(buffer["feature"], torch.tensor([[3., 5.]]), rtol=0, atol=0)
        fixture.finish(request)
        assert fixture.control.active_requests == 0


def test_selected_input_failure_does_not_discard_independent_ready_peer():
    with NativeBatchFixture() as fixture:
        sparse_feature = {
            "rows": 2,
            "dtype": "float32",
            "post_shape": [2],
            "segments": [{"offset": 0, "tensor": torch.full((2, 2), 7.)}],
        }
        bad, actual = fixture.currents({"feature": sparse_feature}, count=2)
        bad["feature"]["rows"] = 1
        requests = fixture.admit_many([
            (dict(prefill_len=2, max_new_tokens=0, native_input_views=bad), [1, 2], None),
            (dict(prefill_len=2, max_new_tokens=0, native_input_views=actual), [3, 4], None)])
        buffer = {"feature": torch.full((4, 2), float("nan"))}
        batch, _ = fixture.forward(requests, [(0, 2)] * 2, buffer)
        handle = batch._omni_numerical_invocation
        handle.bind_result_iteration(1)
        assert handle.consume_input_outcome(requests, 1).failed_rows == [0]
        assert requests[0].native_prepared_request.accepted_end == 0
        assert requests[1].native_prepared_request.accepted_end == 2
        torch.testing.assert_close(buffer["feature"], torch.tensor([[0., 0.]] * 2 + [[7., 7.]] * 2))
        fixture.wait(lambda: requests[0] in fixture.engine.delivered)
        fixture.finish(requests[1])
        assert fixture.control.active_requests == 0


def test_shared_input_content_has_independent_original_reader_terminals():
    with NativeBatchFixture() as fixture:
        descriptors = fixture.currents({"feature": torch.full((2, 2), 7.)}, count=2)
        capabilities = [descriptor["feature"]["native_tmp"]["capability"]
                        for descriptor in descriptors]
        assert capabilities[0]["request"] == capabilities[1]["request"]
        assert capabilities[0]["operation"] != capabilities[1]["operation"]
        requests = fixture.admit_many([
            (dict(prefill_len=2, max_new_tokens=0, native_input_views=descriptor), [1, 2], None)
            for descriptor in descriptors])
        buffer = {"feature": torch.empty(4, 2)}
        fixture.forward(requests, [(0, 2)] * 2, buffer)
        torch.testing.assert_close(buffer["feature"], torch.full((4, 2), 7.))
        fixture.finish(requests[0])
        # The other original Entry, claim and reader remain usable after the
        # first exact export has revoked and physically drained independently.
        assert fixture.control.active_requests == 1
        assert requests[1] not in fixture.engine.delivered
        assert requests[1].native_prepared_request.accepted_end == 2
        fixture.finish(requests[1])
        assert fixture.control.active_requests == 0


def test_same_input_reader_cannot_revoke_another_live_original_entry():
    import copy
    with NativeBatchFixture() as fixture:
        descriptor = fixture.current({"feature": torch.full((2, 2), 7.)})
        metadata = dict(prefill_len=2, max_new_tokens=0, native_input_views=descriptor)
        first = fixture.admit(metadata)
        target = {"feature": torch.empty(2, 2)}
        fixture.forward([first], [(0, 2)], target)
        duplicate = fixture.admit(copy.deepcopy(metadata))
        assert duplicate not in fixture.engine.ready
        assert duplicate in fixture.engine.delivered
        assert "retained forward is active" in str(duplicate.finished_reason)
        # The refusal owns no claim or reader release authority. Its original
        # rejection/retirement completes while the first request remains live.
        assert fixture.control.active_requests == 1
        assert first not in fixture.engine.delivered
        torch.testing.assert_close(target["feature"], torch.full((2, 2), 7.))
        fixture.finish(first)
        assert fixture.control.active_requests == 0


def test_abort_before_ready_observation_joins_original_preparation_receipt():
    from sglang.srt.managers.io_struct import AbortReq
    with NativeBatchFixture() as fixture:
        request = NumericalRequest(rid="cancel-before-ready", origin_input_ids=[1],
            input_extra_infos={"omni_flow": dict(prefill_len=1, max_new_tokens=0)},
            session_id=None, session_params=None, finished_reason=None,
            finished_output=False, output_extra_info={}, return_logprob=False)
        fixture.requests.append(request)
        fixture.scheduler.admit_batch([request])
        fixture.scheduler.abort(AbortReq(rid=request.rid), set())
        fixture.wait(lambda: request in fixture.engine.delivered)
        assert request not in fixture.engine.ready
        assert len(fixture.engine.failure_outputs) == 1
        assert "native_state_checkpoint" not in request.output_extra_info
        assert fixture.control.active_requests == 0


@pytest.mark.parametrize("name", ["plan_request", "bind_prepared_request",
    "record_native_request_completion", "_close_request_plan", "_complete_request_close",
    "patch_req_info", "patch_req_info_async", "close_native_requests", "close_native_requests_async"])
def test_legacy_python_resource_callbacks_are_explicitly_rejected_at_startup(name):
    from omni_flow.compute_flow.llm.backends.sglang.request_bridge import validate_preparation_contract
    from omni_flow.compute_flow.llm.backends.sglang.request_cache import RequestCache
    class Override(RequestCache):
        pass
    setattr(Override, name, lambda *args: (_ for _ in ()).throw(AssertionError("must not execute")))
    with pytest.raises(TypeError, match="native|override|callback|contract"):
        validate_preparation_contract(object.__new__(Override))
