"""SG overlap output eligibility over the actual original generation owner."""
from types import SimpleNamespace as NS

import pytest
from omni_flow.compute_flow.llm.backends.tests.native_request_batch_fixture import NativeBatchFixture
from omni_flow.compute_flow.llm.backends.tests.test_native_transport_cleanup import transport, numerical
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.schedule_batch import FINISH_LENGTH, Req
from sglang.srt.managers.scheduler_components.output_streamer import SchedulerOutputStreamer
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.test_utils import published_topology


def streamer(fixture, *, is_generation=True):
    frames = []
    def accepted(payload):
        frames.append(payload)
        # Numerical egress observation only. Actual MM/Entry physical retirement
        # is asserted separately after the original scheduler finishes polling.
        for value in fixture.requests:
            if value.rid in payload.rids:
                assert value not in fixture.engine.delivered
                fixture.engine.delivered.append(value)
    value = SchedulerOutputStreamer(send_to_detokenizer=NS(send_output=accepted), tree_cache=None,
        server_args=NS(enable_lmcache=False), is_generation=is_generation,
        spec_algorithm=SpeculativeAlgorithm.NONE,
        disaggregation_mode=DisaggregationMode.NULL,
        enable_hicache_storage=lambda: False,
        skip_tokenizer_init=False,
        rust_server=None, request_bridge=fixture.scheduler)
    fixture.engine.output_streamer = value
    return value, frames


def test_retired_successful_req_in_overlap_result_is_not_located_or_emitted_twice():
    with published_topology(device="cpu"), NativeBatchFixture() as fixture:
        output, frames = streamer(fixture)
        value = transport(fixture, mm_inputs=None)
        request = numerical(fixture, value)
        request.finished_reason = FINISH_LENGTH(0)
        assert not request.finished_output
        # Finished but not emitted must enter the real original terminal fence.
        output.stream_output([request], False)
        assert frames == [] and not request.finished_output
        fixture.wait(lambda: value in fixture.engine.delivered)
        assert fixture.control.active_requests == 0
        assert request.finished_output and len(frames) == 1
        # SG overlap result_queue can retain this exact Req for an overshoot
        # tick after its original Entry and numerical slot have retired.
        output.stream_output([request], False)
        output.stream_output([request], False)
        assert len(frames) == 1 and fixture.control.active_requests == 0


def test_unknown_unfinished_req_remains_a_hard_original_projection_failure():
    with published_topology(device="cpu"), NativeBatchFixture() as fixture:
        output, frames = streamer(fixture)
        request = Req("unknown", "", [1], SamplingParams())
        assert not request.finished() and not request.finished_output
        with pytest.raises(RuntimeError, match="exact original Entry projection"):
            output.stream_output([request], False)
        assert frames == [] and fixture.control.active_requests == 0


def test_generation_skip_req_does_not_enter_native_output_selection():
    with published_topology(device="cpu"), NativeBatchFixture() as fixture:
        output, frames = streamer(fixture)
        request = Req("skipped", "", [1], SamplingParams())
        output.stream_output([request], False, skip_req=request)
        assert frames == [] and fixture.control.active_requests == 0


def test_embedding_does_not_adopt_generation_finished_output_filter():
    with published_topology(device="cpu"), NativeBatchFixture() as fixture:
        output, frames = streamer(fixture, is_generation=False)
        request = Req("unknown-embedding", "", [1], SamplingParams())
        request.finished_reason = FINISH_LENGTH(0)
        request.finished_output = True
        with pytest.raises(RuntimeError, match="exact original Entry projection"):
            output.stream_output([request], False)
        assert frames == [] and fixture.control.active_requests == 0


@pytest.mark.parametrize("terminal", ["cancel", "reject"])
def test_failed_terminal_req_in_overlap_result_is_not_emitted_again(terminal):
    from sglang.srt.managers.io_struct import AbortReq
    from sglang.srt.managers.schedule_batch import FINISH_ABORT

    with published_topology(device="cpu"), NativeBatchFixture() as fixture:
        output, frames = streamer(fixture)
        value = transport(fixture, mm_inputs=None)
        request = numerical(fixture, value)
        request.finished_reason = FINISH_ABORT()
        if terminal == "cancel":
            fixture.scheduler.abort(AbortReq(rid=request.rid), set())
        else:
            fixture.scheduler.reject(request, AbortReq(rid=request.rid))
        def observed_failure():
            if value not in fixture.engine.delivered:
                return False
            # Exercise the overlap tail as soon as the actual failure frame
            # arrives, including before the sender's original owner retires.
            output.stream_output([request], False)
            return True

        fixture.wait(observed_failure)
        assert len(fixture.engine.failure_outputs) == 1
        assert fixture.control.active_requests == 0
        assert request.finished_output
        # An overlap batch retains the numerical Req after its terminal abort
        # has been accepted. It must not locate a retired Entry or send tokens.
        output.stream_output([request], False)
        output.stream_output([request], False)
        assert frames == []
        assert len(fixture.engine.failure_outputs) == 1
