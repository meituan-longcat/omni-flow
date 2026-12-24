"""Bound numerical sources use the original admitted Host-MM output producers."""
from types import SimpleNamespace as NS
import gc

import pytest
import torch

from .native_request_batch_fixture import NativeBatchFixture
from omni_flow.data_flow.client.sequence.identity import SEQUENCE_INPUT_EMBS_KEY as EMB


def forward(fixture, requests, widths, hidden):
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    output = NS(logits_output=NS(hidden_states=hidden))
    driver = fixture.native.NativeNumericalDriver(fixture.scheduler,
        lambda batch: output, lambda batch: None, None, 0, "cpu", 64, False,
        output_bindings=[("hidden_states", ["logits_output", "hidden_states"],
                          True, "hidden_states")])
    batch = NS(reqs=requests, forward_mode=ForwardMode.EXTEND,
        extend_prefix_lens_cpu=[0] * len(requests), extend_seq_lens_cpu=widths,
        seq_lens_cpu=torch.tensor(widths), encoder_lens_cpu=None,
        encoder_cached=None, request_cache_input=None)
    result = driver.forward(batch, (), {})
    batch._omni_numerical_invocation.finish_without_sample(None)
    return result


def error_graph(error):
    pending, seen = [error], set()
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        pending.extend(getattr(current, "exceptions", ()))
        pending.extend((current.__cause__, current.__context__))


def test_model_local_last_hidden_is_preserved_without_output_producer():
    with NativeBatchFixture() as fixture:
        request = fixture.admit(dict(prefill_len=3))
        hidden = torch.tensor([[41., 42.]])
        result = forward(fixture, [request], [3], hidden)
        assert result.logits_output.hidden_states is hidden
        torch.testing.assert_close(hidden, torch.tensor([[41., 42.]]))
        fixture.finish(request)
        assert fixture.control.active_requests == 0


@pytest.mark.parametrize("partial_cohort", [False, True])
def test_requested_forward_output_rejects_last_only_layout_and_drains(partial_cohort):
    with NativeBatchFixture() as fixture:
        wire = fixture.outputs({"hidden_states": torch.empty(8, 2)})
        metadata = [dict(prefill_len=3)] if partial_cohort else []
        metadata.append(dict(prefill_len=2 if partial_cohort else 3,
                             native_auxiliary_output_stream=wire))
        requests = [fixture.admit(row) for row in metadata]
        hidden = torch.arange(len(requests) * 2, dtype=torch.float32).reshape(len(requests), 2)
        with pytest.raises(Exception) as captured:
            forward(fixture, requests, [row["prefill_len"] for row in metadata], hidden)
        assert any("numerical output is neither dense nor uniformly padded" in str(error)
                   for error in error_graph(captured.value))
        del captured
        for request in requests:
            fixture.finish(request, cancelled=True)
        assert fixture.control.active_requests == 0


@pytest.mark.parametrize("padded", [False, True])
def test_partial_cohort_exports_only_admitted_rows_with_original_offsets(padded):
    with NativeBatchFixture() as fixture:
        wire = fixture.outputs({"hidden_states": torch.empty(8, 2)})
        first = fixture.admit(dict(prefill_len=3))
        second = fixture.admit(dict(prefill_len=2, native_auxiliary_output_stream=wire))
        hidden = torch.arange((8 if padded else 5) * 2, dtype=torch.float32).reshape(-1, 2)
        result = forward(fixture, [first, second], [3, 2], hidden)
        assert result.logits_output.hidden_states is hidden
        fixture.finish(first)
        fixture.finish(second)
        actual = fixture.read_output(wire)["hidden_states"]
        offset = 4 if padded else 3
        torch.testing.assert_close(actual[:2], hidden[offset:offset + 2])
        assert fixture.control.active_requests == 0


def _forward_bound_outputs_with_inputs(fixture, requests, widths, hidden, *, fail_input=None, bind_outputs=True, auto_finish=True):
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    buffers = {EMB: torch.empty(sum(widths), 2)}
    def input_hook(**kwargs):
        kwargs["buffers"][EMB][kwargs["buffer_offset"]].fill_(7)
        if kwargs["req"] is fail_input:
            raise TimeoutError("confirmed original Host input hook failure")
    output = NS(logits_output=NS(hidden_states=hidden))
    def kernel(batch):
        return output
    driver = fixture.native.NativeNumericalDriver(fixture.scheduler,
        kernel, lambda batch: None, None, 0, "cpu", 64, False,
        input_names=[EMB], allocate_inputs=lambda rows: buffers, fill_prefill=input_hook,
        output_bindings=[("hidden_states", ["logits_output", "hidden_states"], True, "hidden_states")] if bind_outputs else [])
    batch = NS(reqs=requests, forward_mode=ForwardMode.EXTEND,
        extend_prefix_lens_cpu=[0] * len(requests), extend_seq_lens_cpu=widths,
        seq_lens_cpu=torch.tensor(widths), encoder_lens_cpu=None,
        encoder_cached=None, request_cache_input=buffers)
    result = driver.forward(batch, (), {})
    if auto_finish:
        batch._omni_numerical_invocation.finish_without_sample(None)
        return result
    return batch, result


def _admitted_bound_output_pair(fixture, producer_index):
    widths = [3, 2]
    wire = fixture.outputs({"hidden_states": torch.empty(8, 2)})
    requests = []
    for index, width in enumerate(widths):
        metadata = dict(prefill_len=width,
            native_input_views=fixture.current({EMB: torch.ones(width, 2)}))
        if index == producer_index:
            metadata["native_auxiliary_output_stream"] = wire
        requests.append(fixture.admit(metadata))
    fixture.require_ready(requests)
    return requests, widths, wire


def _assert_failed_input_and_drain(fixture, requests):
    assert requests[0].native_prepared_request.accepted_end == 0
    assert requests[1].native_prepared_request.accepted_end == 2
    fixture.finish(requests[0])
    assert [frame.rid for frame in fixture.engine.failure_outputs] == [requests[0].rid]
    fixture.finish(requests[1])
    assert fixture.control.active_requests == 0
    # The original scheduler RPC owner remains active until fixture.__exit__.
    # Its canonical teardown closes that owner before asserting retained=0,
    # then checks the real MM has no Tmp or quarantined pages.


def test_failed_only_producer_does_not_require_healthy_local_hidden_rows():
    with NativeBatchFixture() as fixture:
        requests, widths, _ = _admitted_bound_output_pair(fixture, producer_index=0)
        hidden = torch.tensor([[11., 12.], [21., 22.]])
        result = _forward_bound_outputs_with_inputs(fixture, requests, widths, hidden, fail_input=requests[0])
        assert result.logits_output.hidden_states is hidden
        _assert_failed_input_and_drain(fixture, requests)


@pytest.mark.parametrize("padded", [False, True])
def test_failed_leading_row_preserves_healthy_producer_original_offsets(padded):
    with NativeBatchFixture() as fixture:
        requests, widths, wire = _admitted_bound_output_pair(fixture, producer_index=1)
        hidden = torch.arange((8 if padded else 5) * 2, dtype=torch.float32).reshape(-1, 2)
        result = _forward_bound_outputs_with_inputs(fixture, requests, widths, hidden, fail_input=requests[0])
        assert result.logits_output.hidden_states is hidden
        _assert_failed_input_and_drain(fixture, requests)
        actual = fixture.read_output(wire)["hidden_states"]
        offset = 4 if padded else 3
        torch.testing.assert_close(actual[:2], hidden[offset:offset + 2], rtol=0, atol=0)


@pytest.mark.parametrize("bind_outputs", [False, True])
def test_cancelled_active_producer_is_not_converted_to_healthy_local_output(bind_outputs):
    from sglang.srt.managers.io_struct import AbortReq
    with NativeBatchFixture() as fixture:
        wire = fixture.outputs({"hidden_states": torch.empty(8, 2)})
        request = fixture.admit(dict(prefill_len=3,
            native_input_views=fixture.current({EMB: torch.ones(3, 2)}),
            native_auxiliary_output_stream=wire))
        fixture.require_ready([request])
        hidden = torch.arange(6, dtype=torch.float32).reshape(3, 2)
        batch, result = _forward_bound_outputs_with_inputs(fixture, [request], [3], hidden,
            bind_outputs=bind_outputs, auto_finish=False)
        assert result.logits_output.hidden_states is hidden
        assert request.native_prepared_request.accepted_end == 3
        # Real scheduler cancellation occurs between numerical calls, while
        # the original invocation still owns its physical consumer scope.
        # Numerical callbacks cannot themselves dispatch request cleanup.
        fixture.scheduler.abort(AbortReq(rid=request.rid, abort_all=False), set())
        fixture.scheduler.poll()
        assert fixture.control.active_requests == 1
        assert not fixture.engine.delivered and not fixture.engine.failure_outputs
        del batch._omni_numerical_invocation
        del batch
        gc.collect()
        fixture.wait(lambda: request in fixture.engine.delivered)
        assert request.native_prepared_request.accepted_end == 3
        assert [frame.rid for frame in fixture.engine.failure_outputs] == [request.rid]
        assert fixture.control.active_requests == 0
        fixture.scheduler.poll()
        fixture.engine.observe_failure_outputs(fixture.requests)
        assert [frame.rid for frame in fixture.engine.failure_outputs] == [request.rid]
