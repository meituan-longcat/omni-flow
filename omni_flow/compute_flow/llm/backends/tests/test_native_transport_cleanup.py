"""Original SG transport DTO/Req cleanup through real native generation Entries.

The native cleanup and SG objects are production implementations. FaultProxy
injects a release error to test propagation/retention; it is not a GPU grant or
physical completion proof. Unknown owners are isolated in a spawned process.
"""
from array import array
import json
import multiprocessing
import sys

import pytest
import torch

from omni_flow.compute_flow.llm.backends.tests.native_request_batch_fixture import NativeBatchFixture
from sglang.srt.managers.io_struct import AbortReq, TokenizedGenerateReqInput
from sglang.srt.managers.req_types import MultimodalProcessorOutput
from sglang.srt.managers.schedule_batch import (
    Modality, MultimodalDataItem, MultimodalInputs, Req,
)
from sglang.srt.multimodal.transport.cuda_ipc import (
    CUDA_IPC_FEATURE_COPY_EVENT_KEY, RETAINED_CUDA_IPC_FEATURE_PROXY_KEY,
    CudaIpcTensorTransportProxy,
)
from sglang.srt.sampling.sampling_params import SamplingParams


class FaultProxy(CudaIpcTensorTransportProxy):
    """Transport release fault only; no fake native allocation/fence."""
    def __init__(self, error):
        self.total_consumer_count = 1
        self.error = error
        self.attempts = 0

    @property
    def _consumer_acknowledged(self):
        # Fault at the production Rust proxy-field boundary, before any CUDA
        # command. Overriding a removed Python release callback cannot test it.
        self.attempts += 1
        raise self.error

    def release_without_reconstruction(self, consumer_count=1):
        self.attempts += 1
        raise self.error


def leaves(error):
    children = getattr(error, "exceptions", ())
    return [leaf for child in children for leaf in leaves(child)] if children else [error]


def transport(fixture, *, mm_inputs, invalid=False):
    current = fixture.current({"value": torch.tensor([[3.]])})
    info = dict(prefill_len=1, max_new_tokens=0, native_input_views=current)
    if invalid:
        info["prefill_len"] = -1  # original RequestPlan schema refusal
    value = TokenizedGenerateReqInput(
        rid="actual-tokenized", input_text="", input_ids=array("q", [1]),
        input_embeds=None, mm_inputs=mm_inputs, token_type_ids=None,
        sampling_params=SamplingParams(), return_logprob=False,
        logprob_start_len=0, top_logprobs_num=0, token_ids_logprob=None, stream=False,
        input_extra_infos={"omni_flow": info})
    value.finished_reason = None
    value.finished_output = False
    value.output_extra_info = {}
    fixture.requests.append(value)
    fixture.scheduler.admit_batch([value])
    fixture.wait(lambda: value in fixture.engine.ready or value in fixture.engine.delivered)
    return value


def numerical(fixture, value):
    request = Req(value.rid, "", value.input_ids, value.sampling_params,
                  input_extra_infos=value.input_extra_infos)
    fixture.scheduler.borrow(request, value)
    assert not hasattr(request, "mm_inputs")
    assert request.native_prepared_request is value.native_prepared_request
    return request


@pytest.mark.parametrize("outcome", ["abort", "reject", "preparation_refusal"])
def test_original_tokenized_transport_cleanup_is_paired_with_actual_numerical_req(outcome):
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.test.test_utils import published_topology
    with published_topology(device="cpu"), NativeBatchFixture() as fixture:
        current_item = MultimodalDataItem(modality=Modality.IMAGE, feature=torch.ones(1))
        value = transport(fixture, mm_inputs=MultimodalProcessorOutput(mm_items=[current_item]),
                          invalid=outcome == "preparation_refusal")
        if outcome == "preparation_refusal":
            assert value not in fixture.engine.ready
        else:
            assert value in fixture.engine.ready
            request = numerical(fixture, value)
            # Session history is a different numerical owner. Its cleanup may
            # not be guessed from Req or substituted for this turn's transport.
            historical = FaultProxy(AssertionError("historical session transport was released"))
            request.multimodal_inputs = MultimodalInputs(mm_items=[
                MultimodalDataItem(modality=Modality.IMAGE, feature=historical)])
            if outcome == "abort":
                fixture.scheduler.abort(AbortReq(rid=request.rid), set())
            else:
                fixture.scheduler.reject(request, AbortReq(rid=request.rid))
            fixture.wait(lambda: value in fixture.engine.delivered)
            assert historical.attempts == 0
        assert len(fixture.engine.failure_outputs) == 1
        assert fixture.control.active_requests == 0
        # The startup-bound service root intentionally survives request retirement.
        # Its actual close receipt, not output delivery, authorizes root release.
        fixture.scheduler.close()
        fixture.control.close()
        assert fixture.progress.retained_count == 0


def test_actual_feature_cleanup_propagates_original_error_and_retains_failed_references():
    error = OSError("original transport release failure")
    proxy = FaultProxy(error)
    source, ready = torch.ones(1), object()
    failed = MultimodalDataItem(modality=Modality.IMAGE, feature=source,
        model_specific_data={RETAINED_CUDA_IPC_FEATURE_PROXY_KEY: proxy,
                             CUDA_IPC_FEATURE_COPY_EVENT_KEY: ready})
    healthy = MultimodalDataItem(modality=Modality.IMAGE, feature=torch.ones(1))
    with pytest.raises(BaseExceptionGroup) as caught:
        MultimodalInputs(mm_items=[failed, healthy]).release_features()
    assert leaves(caught.value) == [error]
    assert failed.feature is source and healthy.feature is None
    assert failed.model_specific_data[RETAINED_CUDA_IPC_FEATURE_PROXY_KEY] is proxy
    assert failed.model_specific_data[CUDA_IPC_FEATURE_COPY_EVENT_KEY] is ready
    assert proxy.attempts == 1  # the retained alias is not released twice


def _unknown_cleanup_worker(report):
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.test.test_utils import published_topology
    with published_topology(device="cpu"):
        fixture = NativeBatchFixture()
        fixture.__enter__()
        try:
            proxy = FaultProxy(OSError("original transport release is unconfirmed"))
            value = transport(fixture, mm_inputs=MultimodalProcessorOutput(mm_items=[
                MultimodalDataItem(modality=Modality.IMAGE, feature=proxy)]))
            request = numerical(fixture, value)
            fixture.scheduler.abort(AbortReq(rid=request.rid), set())
            with pytest.raises(Exception, match="not confirmed|unconfirmed"):
                fixture.wait(lambda: value in fixture.engine.delivered)
            assert fixture.control.active_requests == 1 and proxy.attempts == 1
            assert not fixture.engine.failure_outputs and not fixture.engine.delivered
            with pytest.raises(Exception):
                fixture.scheduler.poll()
            assert proxy.attempts == 1
            with pytest.raises(Exception, match="drain|retire"):
                fixture.scheduler.close()
            from pathlib import Path
            Path(report).write_text(json.dumps(dict(retained=1, attempts=1, frames=0)))
        finally:
            # Deliberately Unknown original Entry: no invented ACK or force
            # retirement. Only this isolated process/private daemon ends.
            fixture.engine.close_test_sockets()
            fixture._fixture.__exit__(*sys.exc_info())


def test_actual_cleanup_failure_retains_original_entry_and_prevents_abort_frame(tmp_path):
    report = tmp_path / "transport-unknown.json"
    process = multiprocessing.get_context("spawn").Process(
        target=_unknown_cleanup_worker, args=(str(report),))
    try:
        process.start()
        process.join(60)
        assert process.exitcode == 0, "original transport cleanup worker failed or stalled"
        assert json.loads(report.read_text()) == dict(retained=1, attempts=1, frames=0)
    finally:
        if process.is_alive():
            process.terminate()
        process.join()
