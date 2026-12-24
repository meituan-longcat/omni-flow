"""Real original Entry/Host-MM failure isolation and SG numerical consumption.

The few Mock objects below stand for SG metrics/grammar/logprob collaborators,
never MM grants, events, publish/terminal receipts or ownership. Real CUDA
fence-loss coverage remains in the dedicated GPU gates.
"""
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
import torch
from omni_flow.data_flow.client.sequence.identity import SEQUENCE_INPUT_EMBS_KEY as EMB
from omni_flow.compute_flow.llm.backends.tests.native_request_batch_fixture import NativeBatchFixture

@pytest.mark.parametrize('failed_rid', ['first', 'second'])
def test_input_failure_aborts_whole_atomic_group_without_touching_other_rows(failed_rid):
    from omni_flow.compute_flow.llm.backends.tests.native_request_batch_fixture import NativeBatchFixture
    with NativeBatchFixture() as fixture:
        sparse_emb = {
            "rows": 2,
            "dtype": "float32",
            "post_shape": [2],
            "segments": [{"offset": 0, "tensor": torch.full((2, 2), 7.)}],
        }
        descriptors = fixture.currents({EMB: sparse_emb}, count=3)
        metadata = []
        for name, descriptor in zip(("first", "second", "other"), descriptors, strict=True):
            if name == failed_rid:
                # A real original descriptor whose selected logical interval
                # fails before import/IO; no mocked NotFound/fence is involved.
                descriptor[EMB]["rows"] = 1
            metadata.append(dict(prefill_len=2, max_new_tokens=0, native_input_views=descriptor))
        requests = fixture.admit_many([(metadata[0], [1, 2], "pair"),
            (metadata[1], [3, 4], "pair"), (metadata[2], [5, 6], None)])
        target = {EMB: torch.full((6, 2), float("nan"))}
        fixture.forward(requests, [(0, 2)] * 3, target)
        torch.testing.assert_close(target[EMB], torch.tensor([[0., 0.]] * 4 + [[7., 7.]] * 2))
        for request in requests[:2]:
            assert request.native_prepared_request.accepted_end == 0
        assert requests[2].native_prepared_request.accepted_end == 2
        for request in requests:
            fixture.finish(request)
        assert all(request.finished() for request in requests)
        assert fixture.control.active_requests == 0


def test_programming_errors_are_not_hidden():
    from omni_flow.compute_flow.llm.backends.tests.native_request_batch_fixture import NativeBatchFixture
    def bad_kernel(batch, *args, **kwargs):
        raise ValueError("bad shape from numerical kernel")
    def leaves(error):
        children = getattr(error, "exceptions", ())
        return [leaf for child in children for leaf in leaves(child)] if children else [error]
    with NativeBatchFixture() as fixture:
        request = fixture.admit(dict(prefill_len=1, max_new_tokens=0))
        with pytest.raises(BaseException) as caught:
            fixture.forward([request], [(0, 1)], {}, kernel=bad_kernel)
        assert any(isinstance(error, ValueError) and "bad shape" in str(error)
                   for error in leaves(caught.value))
        # A shared numerical failure cannot be reclassified as a healthy row.
        assert request.native_prepared_request.accepted_end == 0
        fixture.finish(request, cancelled=True)
        assert fixture.control.active_requests == 0


@pytest.fixture
def processor_topology():
    from sglang.test.test_utils import published_topology
    with published_topology(device="cpu"):
        yield


def result_processor(overlap, *, tree_cache=None):
    from contextlib import nullcontext
    from sglang.srt.managers.scheduler_components.batch_result_processor import SchedulerBatchResultProcessor
    from sglang.srt.managers.scheduler_components.request_list import KeyedReqList, ListKind
    from sglang.test.scheduler_test_utils import release_only_retirer
    metrics = Mock()
    metrics.num_generated_tokens = metrics.forward_ct_decode = 0
    if tree_cache is None:
        tree_cache = SimpleNamespace(
            lease_checkpoint_state_slots=lambda reqs: nullcontext(),
            supports_mamba=lambda: False,
            request_mamba_only=False,
        )
    return SchedulerBatchResultProcessor(
        is_generation=True, disaggregation_mode=None,
        model_config=SimpleNamespace(think_end_ids=None, self_opened_think_start_ids=None),
        token_to_kv_pool_allocator=Mock(), tree_cache=tree_cache, hisparse_coordinator=None,
        req_to_token_pool=None, kv_weight_version_tracker=None,
        decode_offload_manager=None, metrics_collector=Mock(),
        metrics_reporter=metrics, draft_worker=None, model_worker=Mock(),
        logprob_result_processor=None, output_streamer=Mock(), beam_coordinator=Mock(),
        request_retirer=release_only_retirer(tree_cache=tree_cache),
        abort_request=Mock(),
        still_in_batch=(lambda req: not req.finished()) if overlap else (lambda req: True),
        prefill_launched_reqs=KeyedReqList(ListKind.PREFILL_LAUNCHED))


def result_request(rid):
    req = SimpleNamespace(rid=rid, finished_reason=None)
    req.finished = lambda: req.finished_reason is not None
    req.output_ids = []
    req.finished_len = None
    req.to_finish = None
    req.discard_output_reason = None
    req.is_retracted = req.return_logprob = req.return_hidden_states = False
    req.return_sampling_mask = req.return_routed_experts = False
    req.grammar = req.beam_group = req.session = req.multimodal_inputs = None
    req.inflight_middle_chunks = 0
    req.require_reasoning = False
    req.customized_info = None
    req.owner_list = None
    req.cache_request_handle = None
    req.lifecycle = SimpleNamespace(record=lambda *args, **kwargs: None)
    req.time_stats = Mock()
    req.get_group_specs = lambda: (None, None)
    req.request_finish = lambda reason: setattr(req, "finished_reason", reason)
    req.update_finish_state = Mock()
    req.kv = SimpleNamespace(
        mamba_ping_pong_track_buffer=None,
        kv_committed_len=0,
        holds_kv=False,
        is_kv_released=True,
        holds_mamba=False,
        retraction_backup=None,
        commit_decode=lambda count: None,
    )
    return req



def enrich_numerical_request(request):
    """Supply SG numerical fields on the SAME actual native admitted object."""
    numerical = result_request(request.rid)
    for name, value in vars(numerical).items():
        if name not in {"rid", "finished", "finished_reason"}:
            setattr(request, name, value)
    return request


@pytest.mark.parametrize("phase,speculative", [("prefill", False), ("decode", False), ("decode", True)])
@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("grouped", [False, True])
def test_actual_failed_rows_never_consume_dummy_tokens(phase, overlap, grouped,
        speculative, processor_topology, monkeypatch):
    from sglang.srt.integration.request_runtime import consume_request_result
    from sglang.srt.managers.utils import GenerationBatchResult
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.model_executor.forward_batch_info import ForwardMode, CaptureHiddenMode
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
    from sglang.srt.managers.scheduler_components import batch_result_processor as module
    count = 3 if grouped else 2
    with NativeBatchFixture() as fixture:
        currents = fixture.currents({EMB: torch.ones(1, 2)}, count=count)
        requests = fixture.admit_many([(dict(prefill_len=1, max_new_tokens=3,
            native_input_views=currents[index]),
            [index + 1], "pair" if grouped and index < 2 else None)
            for index in range(count)])
        fixture.require_ready(requests)
        for request in requests:
            enrich_numerical_request(request)
        if phase == "decode":
            fixture.forward(requests, [(0, 1)] * count, {EMB: torch.empty(count, 2)})
        def hook(**kwargs):
            kwargs["buffers"][EMB][kwargs["buffer_offset"]].fill_(7)
            if kwargs["req"] is requests[0]:
                raise TimeoutError("confirmed numerical input failure after real Host write")
        begin = int(phase == "decode")
        native_batch, _ = fixture.forward(requests, [(begin, 1)] * count,
            {EMB: torch.empty(count, 2)}, **{phase: hook})
        result = GenerationBatchResult(logits_output=LogitsProcessorOutput(next_token_logits=None),
            next_token_ids=torch.arange(11, 11 + count), output_tensor_dict={},
            extend_input_len_per_req=[1] * count, extend_logprob_start_len_per_req=[0] * count)
        result._omni_numerical_invocation = native_batch._omni_numerical_invocation
        result._omni_numerical_invocation.bind_result_iteration(17)
        spec = speculative and phase == "decode"
        if spec:
            result.next_token_ids = torch.arange(11, 11 + 2 * count)
            result.accept_lens = torch.full((count,), 2)
            result.speculative_output_stride = 2
            result.grammar_advanced = True
            for request in requests:
                request.spec_verify_ct = request.spec_num_correct_drafts = 0
                request.update_spec_correct_drafts_histogram = Mock()
        batch = SimpleNamespace(reqs=requests, forward_iter=17, return_logprob=False,
            return_hidden_states=False, return_hidden_states_mode=CaptureHiddenMode.NULL,
            forward_mode=ForwardMode.EXTEND if phase == "prefill" else ForwardMode.DECODE,
            spec_algorithm=SpeculativeAlgorithm.EAGLE3 if spec else SpeculativeAlgorithm.NONE,
            spec_info=None, decoding_reqs=None, prefill_stats=None, dp_cooperation_info=None,
            chunked_req=None, mamba_track_mask_cpu=None, batch_size=lambda: count)
        # Numerical prefix bookkeeping only. No MM publication, event or release
        # is mocked: those are still owned/drained by the actual native Entry.
        from omni_flow.compute_flow.llm.backends.sglang.external_prefix_cache import (
            ExternalPrefixCache,
        )
        processor = result_processor(overlap,
            tree_cache=ExternalPrefixCache.__new__(ExternalPrefixCache))
        monkeypatch.setattr(module, "checkpoint_kv_cache", lambda req, cache: cache.checkpoint(req, up_to=0))
        consume_request_result(SimpleNamespace(), batch, result)
        failed = 2 if grouped else 1
        assert result._omni_numerical_consumption.failed_rows == list(range(failed))
        if phase == "prefill":
            processor.process_batch_result_prefill(batch, result)
        else:
            processor.process_batch_result_decode(batch, result)
        assert all(request.output_ids == [] for request in requests[:failed])
        expected = [11 + 2 * (count - 1), 12 + 2 * (count - 1)] if spec else [10 + count]
        assert requests[-1].output_ids == expected, "healthy row must keep its ORIGINAL source offset"
        assert all(request.native_prepared_request.accepted_end == begin for request in requests[:failed])
        assert requests[-1].native_prepared_request.accepted_end == begin + 1
        fixture.wait(lambda: all(request in fixture.engine.delivered for request in requests[:failed]))
        # Independent requests complete MM IO independently; socket arrival is
        # not a cross-request ordering contract. Preserve exact multiplicity.
        assert sorted(frame.rid for frame in fixture.engine.failure_outputs) == sorted(
            request.rid for request in requests[:failed])
        fixture.finish(requests[-1])
        assert fixture.control.active_requests == 0


def test_outcome_checks_complete_original_row_order_before_mutation():
    with NativeBatchFixture() as fixture:
        requests = fixture.admit_many([(dict(prefill_len=1, max_new_tokens=0), [1], None),
                                       (dict(prefill_len=1, max_new_tokens=0), [2], None)])
        batch, _ = fixture.forward(requests, [(0, 1)] * 2, {})
        outcome = batch._omni_numerical_invocation
        outcome.bind_result_iteration(11)
        with pytest.raises(ValueError, match="iteration"):
            outcome.consume_input_outcome(requests, 12)
        with pytest.raises(ValueError, match="another result iteration"):
            outcome.bind_result_iteration(12)
        with pytest.raises(ValueError, match="order/identity"):
            outcome.consume_input_outcome(list(reversed(requests)), 11)
        assert all(request.finished_reason is None for request in requests)
        with pytest.raises(ValueError, match="cohort size"):
            outcome.consume_input_outcome(requests[:1], 11)
        assert outcome.consume_input_outcome(requests, 11).failed_rows == []
        with pytest.raises(ValueError, match="already consumed"):
            outcome.consume_input_outcome(requests, 11)
        for request in requests:
            fixture.finish(request)


def test_cancellation_waits_for_actual_active_invocation_before_terminal():
    from sglang.srt.managers.io_struct import AbortReq
    with NativeBatchFixture() as fixture:
        request = fixture.admit(dict(prefill_len=1, max_new_tokens=0))
        batch, _ = fixture.forward([request], [(0, 1)], {}, auto_finish=False)
        fixture.scheduler.abort(AbortReq(rid=request.rid), set())
        fixture.scheduler.poll()
        assert fixture.control.active_requests == 1
        assert not fixture.engine.delivered and not fixture.engine.failure_outputs
        # Cancelled compute cannot submit a new publication. Dropping the last
        # numerical shell returns its preinstalled operations to the ORIGINAL
        # terminal; only its actual receipt below establishes completion.
        del batch._omni_numerical_invocation
        del batch
        import gc
        gc.collect()
        fixture.wait(lambda: request in fixture.engine.delivered)
        assert len(fixture.engine.failure_outputs) == 1
        fixture.scheduler.poll()
        fixture.engine.observe_failure_outputs(fixture.requests)
        assert len(fixture.engine.failure_outputs) == 1
        assert fixture.control.active_requests == 0

@pytest.mark.parametrize('overlap', [False, True])
@pytest.mark.parametrize('finish_kind', ['eos', 'length'])
def test_speculative_finished_request_cleanup(overlap, finish_kind, monkeypatch, processor_topology):
    from sglang.srt.managers.schedule_batch import FINISH_LENGTH, FINISH_MATCHED_TOKEN
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
    from sglang.srt.managers.utils import GenerationBatchResult
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.managers.scheduler_components import request_retirer as retirer_module
    release = Mock()
    monkeypatch.setattr(retirer_module, 'release_kv_cache', release)
    processor = result_processor(overlap)
    req = result_request('speculative')
    req.kv.holds_kv = True
    req.kv.is_kv_released = False
    reason = FINISH_MATCHED_TOKEN(22) if finish_kind == 'eos' else FINISH_LENGTH(2)
    req.multimodal_inputs = Mock()
    req.spec_verify_ct = req.spec_num_correct_drafts = 0
    req.update_spec_correct_drafts_histogram = Mock()
    def finish(count):
        req.finished_reason = reason
        req.finished_len = len(req.output_ids)
    req.update_finish_state = finish
    if overlap:
        # A delayed result observes a request completed by the preceding tick.
        req.output_ids = [11, 22]
        req.finished_reason = reason
        req.finished_len = 2
    batch = SimpleNamespace(reqs=[req], return_logprob=False,
        spec_algorithm=SpeculativeAlgorithm.EAGLE3, mamba_track_mask_cpu=None,
        batch_size=lambda: 1)
    result = GenerationBatchResult(logits_output=LogitsProcessorOutput(next_token_logits=None),
        next_token_ids=torch.tensor([11, 22]), accept_lens=torch.tensor([2]),
        speculative_output_stride=2, output_tensor_dict={}, grammar_advanced=True)
    processor.process_batch_result_decode(batch, result)
    assert req.output_ids == [11, 22]
    if overlap:
        release.assert_not_called()
        req.time_stats.set_completion_time.assert_not_called()
        req.multimodal_inputs.release_features.assert_not_called()
    else:
        release.assert_called_once_with(req, processor.tree_cache, checkpoint=True)
        req.time_stats.set_completion_time.assert_called_once_with()
        req.multimodal_inputs.release_features.assert_called_once_with()
    expected_stream = [] if overlap else batch.reqs
    processor.output_streamer.stream_output.assert_called_once_with(expected_stream, False)




def test_actual_native_result_requires_handle_and_iteration_before_copy_wait():
    from sglang.srt.integration.request_runtime import consume_request_result
    class UnexpectedCopy:
        def synchronize(self):
            raise AssertionError("invalid result reached numerical copy wait")
    with NativeBatchFixture() as fixture:
        request = fixture.admit(dict(prefill_len=1, max_new_tokens=0))
        batch, _ = fixture.forward([request], [(0, 1)], {})
        result = SimpleNamespace(copy_done=UnexpectedCopy())
        with pytest.raises(ValueError, match="missing its original invocation"):
            consume_request_result(fixture.engine, batch, result)
        result._omni_numerical_invocation = batch._omni_numerical_invocation
        # Neither missing nor None is an iteration, and no default 0 is allowed.
        for invalid in (None, -1):
            batch.forward_iter = invalid
            with pytest.raises((TypeError, ValueError, OverflowError)):
                fixture.native.NativeNumericalInvocation.bind_result(batch, result)
        del batch.forward_iter
        with pytest.raises(AttributeError, match="forward_iter"):
            fixture.native.NativeNumericalInvocation.bind_result(batch, result)
        batch.forward_iter = 7
        fixture.native.NativeNumericalInvocation.bind_result(batch, result)
        fixture.native.NativeNumericalInvocation.bind_result(batch, result)
        del result.copy_done
        consume_request_result(fixture.engine, batch, result)
        assert result._omni_numerical_consumption.failed_rows == []
        with pytest.raises(ValueError, match="already consumed"):
            consume_request_result(fixture.engine, batch, result)
        fixture.finish(request)
