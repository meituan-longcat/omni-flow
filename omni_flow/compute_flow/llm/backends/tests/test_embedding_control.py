"""Numerical ABI and response-transfer boundary tests.

Original MM phase/copy/close/cancel gates run in test_native_resources:
- test_native_embedding_transaction_owns_phases_outputs_and_failure_cleanup
- test_framework_embedding_roundtrip_canonical_specs_and_failed_request_cleanup
Unknown receipts, lost notifications and refusal to retire live work are tested
on the original NativeEmbeddingControl Entry in embedding_control.rs. These
numerical/transport fixtures do not simulate or certify MM completion.
"""
from contextlib import nullcontext
from types import SimpleNamespace as NS
import pytest

from omni_flow.compute_flow.llm.backends.sglang.async_rpc import (
    AsyncSchedulerRpc, compute_prepared_embedding,
)


def numerical_scheduler(callback, device="cpu", context=None):
    return NS(forward_stream_ctx=context or nullcontext(),
              tp_worker=NS(model_runner=NS(request_cache=NS(
                  run_device=device, embedding_tensors=callback))))


def test_numerical_callback_receives_no_resource_grant_or_phase():
    import torch
    values = {"embs": torch.ones(2, 3)}
    observed = []
    def compute(rid, rows, aux):
        observed.append((rid, rows, aux))
        return values
    request = NS(rid="r", input_ids_list=[[1, 2]], aux_info={"numerical": 7})
    output, stream, failure = compute_prepared_embedding(numerical_scheduler(compute), request)
    assert output is values and stream == 0 and failure is None
    assert observed == [("r", [[1, 2]], {"numerical": 7})]


def test_numerical_error_is_reported_without_manufacturing_physical_completion():
    def compute(rid, rows, aux):
        if rid == "bad":
            raise ValueError("invalid numerical shape")
        return {}
    scheduler = numerical_scheduler(compute)
    output, stream, failure = compute_prepared_embedding(scheduler, NS(rid="bad", input_ids_list=[], aux_info={}))
    assert output == {} and stream == 0 and "invalid numerical shape" in failure
    assert compute_prepared_embedding(scheduler, NS(rid="good", input_ids_list=[], aux_info={})) == ({}, 0, None)
    # NativeEmbeddingControl, not this callback, decides when failure is safe
    # to publish after the actual numerical stream and parent grant drain.


def test_completion_captures_forward_stream_before_restoring_current_stream(monkeypatch):
    import torch
    current = [17]
    class ForwardContext:
        def __enter__(self):
            current[0] = 29
        def __exit__(self, *args):
            current[0] = 17
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: NS(cuda_stream=current[0]))
    scheduler = numerical_scheduler(lambda *args: {}, "cuda:0", ForwardContext())
    assert compute_prepared_embedding(scheduler, NS(rid="r", input_ids_list=[], aux_info={})) == ({}, 29, None)
    assert current[0] == 17


def test_stream_observation_failure_cannot_become_a_settled_numerical_reply(monkeypatch):
    import torch
    def fail(device):
        raise RuntimeError("CUDA stream observation lost")
    monkeypatch.setattr(torch.cuda, "current_stream", fail)
    with pytest.raises(RuntimeError, match="stream observation lost"):
        compute_prepared_embedding(numerical_scheduler(lambda *args: {}, "cuda:0"),
                                   NS(rid="r", input_ids_list=[], aux_info={}))


def test_embedding_consumer_delegates_to_original_native_receipt_owner():
    # This is only the thin caller boundary; real receipt/physical gates remain
    # Rust/MM tests. No Python send/retire loop may reappear here.
    callback = object()
    events = []
    rpc = AsyncSchedulerRpc.__new__(AsyncSchedulerRpc)
    rpc._native_owner = NS(poll=lambda: events.append(callback))
    rpc._embedding_numerics = callback
    rpc.poll()
    assert events == [callback]


def test_native_transport_error_propagates_without_python_ack_or_compute_replay():
    failure = RuntimeError("original sender acceptance unconfirmed")
    def deliver():
        raise failure
    rpc = AsyncSchedulerRpc.__new__(AsyncSchedulerRpc)
    rpc._native_owner = NS(poll=deliver)
    rpc._embedding_numerics = lambda *_: pytest.fail("Python delivery must not replay compute")
    for _ in range(2):
        with pytest.raises(RuntimeError) as caught:
            rpc.poll()
        assert caught.value is failure


def test_embedding_progress_binds_the_original_native_loop_type():
    import omni_flow_data_flow_v2_native as native
    with pytest.raises(TypeError):
        native.NativeEmbeddingControl(progress=NS(wait_for_progress=lambda **kwargs: None))
    original = native.NativeAsyncLoop()
    control = native.NativeEmbeddingControl(progress=original)
    control.close()
    original.close()
