"""Regression tests for hardened SGLang overlap schedule native driver/sampler."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from omni_flow.compute_flow.llm.backends.sglang.request_cache import (
    FeedbackFutureMap,
    RequestCache,
)
from omni_flow.compute_flow.llm.backends.tests.native_request_batch_fixture import (
    NativeBatchFixture,
)
from omni_flow.compute_flow.llm.request_tensors import FeedbackTensorSpec
from omni_flow.data_flow.client.sequence.identity import SEQUENCE_INPUT_IDS_KEY
from sglang.srt.integration.request_runtime import consume_request_result
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import ForwardMode


def _run_native_step(
    fixture: NativeBatchFixture,
    requests,
    ranges,
    buffers,
    *,
    tokens,
    fields,
    enable_overlap_sampler: bool = False,
    overlap_feedback: bool = False,
    overlap_feedback_names=None,
    deferrable_overlap: bool = False,
    delayed_sample: bool = False,
    forward_mode: ForwardMode = ForwardMode.EXTEND,
    resource_input_names=None,
    prefill_hook=None,
    decode_hook=None,
):
    batch = SimpleNamespace(
        reqs=list(requests),
        forward_mode=forward_mode,
        extend_prefix_lens_cpu=[begin for begin, _ in ranges],
        extend_seq_lens_cpu=[count for _, count in ranges],
        encoder_lens_cpu=None,
        encoder_cached=None,
        request_cache_input=buffers,
        seq_lens_cpu=torch.tensor([begin + count for begin, count in ranges]),
        forward_iter=1,
    )
    if deferrable_overlap:
        batch._omni_overlap_sample_deferrable = True
    if delayed_sample:
        batch._omni_delayed_sample = True
    input_names = [key for key in buffers if not key.startswith("_omni_")]
    driver = fixture.native.NativeNumericalDriver(
        fixture.scheduler,
        lambda b, *args, **kwargs: b.request_cache_input,
        lambda b: None,
        None,
        0,
        "cpu",
        64,
        False,
        input_names=input_names,
        allocate_inputs=lambda rows: buffers,
        fill_prefill=prefill_hook,
        fill_decode=decode_hook,
        resource_input_names=resource_input_names,
        overlap_feedback=overlap_feedback,
        overlap_feedback_names=list(overlap_feedback_names or ()),
    )
    driver.forward(batch, (), {})
    sampler = fixture.native.NativeNumericalSampler(
        lambda *args: tokens,
        None,
        custom=lambda *args: (tokens, fields),
        enable_overlap=enable_overlap_sampler,
    )
    sampled_tokens, sampled_fields = sampler.run(
        batch._omni_numerical_invocation, None, batch
    )
    return batch, sampled_tokens, sampled_fields


def test_generation_batch_result_copy_to_cpu_preserves_non_tensor_metadata():
    class _DummyEvent:
        def __init__(self):
            self.recorded = False

        def record(self):
            self.recorded = True

    result = GenerationBatchResult(
        next_token_ids=torch.tensor([7, 9], dtype=torch.int64),
        output_tensor_dict={
            "feature": torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
            "meta": [{"tag": "a"}, {"tag": "b"}],
        },
    )
    result.copy_done = _DummyEvent()
    result.copy_to_cpu(return_logprob=False, return_hidden_states=False)
    assert result.copy_done.recorded
    assert result.output_tensor_dict["meta"] == [{"tag": "a"}, {"tag": "b"}]
    torch.testing.assert_close(
        result.output_tensor_dict["feature"],
        torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
    )


def test_deferred_overlap_sample_commits_via_consume_and_preserves_metadata():
    with NativeBatchFixture() as fixture:
        expected = torch.tensor([[1.5, 2.5], [3.5, 4.5]], dtype=torch.float32)
        wire = fixture.outputs({"feature": torch.empty(2, 2, dtype=torch.float32)})
        request = fixture.admit(
            dict(prefill_len=1, max_new_tokens=2, native_output_stream=wire)
        )
        for step in range(2):
            batch, sampled_tokens, sampled_fields = _run_native_step(
                fixture,
                [request],
                [(step, 1)],
                {},
                tokens=torch.tensor([11 + step]),
                fields={
                    "feature": expected[step : step + 1],
                    "step_tag": [f"s{step}"],
                },
                enable_overlap_sampler=True,
                deferrable_overlap=True,
            )
            # Before consume_request_result, the primary sample has NOT been
            # copied/notified yet; terminal drain would remain gated by
            # pending_overlap_samples.
            fixture.scheduler.publish_outputs([request])
            assert "native_output_rows" not in request.output_extra_info

            result = SimpleNamespace(
                _omni_numerical_invocation=batch._omni_numerical_invocation,
                next_token_ids=sampled_tokens,
                output_tensor_dict=sampled_fields,
                copy_done=SimpleNamespace(synchronize=lambda: None),
            )
            batch.forward_iter = step + 1
            fixture.native.NativeNumericalInvocation.bind_result(batch, result)
            consume_request_result(fixture.engine, batch, result)

            request.output_ids = list(range(11, 12 + step))
            fixture.scheduler.publish_outputs([request])
            packets = request.output_extra_info["native_output_rows"]
            assert [(p["start"], p["end"]) for p in packets] == [(step, step + 1)]
            assert request.customized_info.get("step_tag") is None
            assert request.request_customized_info["step_tag"] == f"s{step}"

        fixture.finish(request)
        actual = fixture.read_output(wire)["feature"]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert fixture.control.active_requests == 0


def test_deferred_overlap_sample_supports_real_pipelined_step_n_plus_1_before_consume_n():
    with NativeBatchFixture() as fixture:
        expected = torch.tensor(
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=torch.float32
        )
        wire = fixture.outputs({"feature": torch.empty(3, 2, dtype=torch.float32)})
        request = fixture.admit(
            dict(prefill_len=1, max_new_tokens=3, native_output_stream=wire)
        )
        # Real SGLang event_loop_overlap order:
        # run(step 0) -> run(step 1) -> consume(step 0) -> run(step 2) -> consume(step 1) -> consume(step 2)
        batch0, tok0, fld0 = _run_native_step(
            fixture,
            [request],
            [(0, 1)],
            {},
            tokens=torch.tensor([100]),
            fields={"feature": expected[0:1], "step_tag": ["p0"]},
            enable_overlap_sampler=True,
            deferrable_overlap=True,
        )
        batch1, tok1, fld1 = _run_native_step(
            fixture,
            [request],
            [(1, 1)],
            {},
            tokens=torch.tensor([101]),
            fields={"feature": expected[1:2], "step_tag": ["p1"]},
            enable_overlap_sampler=True,
            deferrable_overlap=True,
            forward_mode=ForwardMode.DECODE,
        )
        # Consume step 0 while step 1 is still pending
        res0 = SimpleNamespace(
            _omni_numerical_invocation=batch0._omni_numerical_invocation,
            next_token_ids=tok0,
            output_tensor_dict=fld0,
            copy_done=SimpleNamespace(synchronize=lambda: None),
        )
        batch0.forward_iter = 1
        fixture.native.NativeNumericalInvocation.bind_result(batch0, res0)
        consume_request_result(fixture.engine, batch0, res0)
        request.output_ids = [100]
        fixture.scheduler.publish_outputs([request])
        assert [(p["start"], p["end"]) for p in request.output_extra_info["native_output_rows"]] == [(0, 1)]
        assert request.request_customized_info["step_tag"] == "p0"

        # Run step 2 while step 1 is still pending
        batch2, tok2, fld2 = _run_native_step(
            fixture,
            [request],
            [(2, 1)],
            {},
            tokens=torch.tensor([102]),
            fields={"feature": expected[2:3], "step_tag": ["p2"]},
            enable_overlap_sampler=True,
            deferrable_overlap=True,
            forward_mode=ForwardMode.DECODE,
        )

        # Consume step 1 then step 2 in FIFO order
        for step, (batch_i, tok_i, fld_i, tag) in enumerate(
            [(batch1, tok1, fld1, "p1"), (batch2, tok2, fld2, "p2")], start=1
        ):
            res_i = SimpleNamespace(
                _omni_numerical_invocation=batch_i._omni_numerical_invocation,
                next_token_ids=tok_i,
                output_tensor_dict=fld_i,
                copy_done=SimpleNamespace(synchronize=lambda: None),
            )
            batch_i.forward_iter = step + 1
            fixture.native.NativeNumericalInvocation.bind_result(batch_i, res_i)
            consume_request_result(fixture.engine, batch_i, res_i)
            request.output_ids = list(range(100, 101 + step))
            fixture.scheduler.publish_outputs([request])
            assert [
                (p["start"], p["end"])
                for p in request.output_extra_info["native_output_rows"]
            ] == [(step, step + 1)]
            assert request.request_customized_info["step_tag"] == tag

        fixture.finish(request)
        torch.testing.assert_close(fixture.read_output(wire)["feature"], expected, rtol=0, atol=0)
        assert fixture.control.active_requests == 0


def test_deferred_sample_missing_tokens_fails_closed_and_releases_pending_count():
    with NativeBatchFixture() as fixture:
        wire = fixture.outputs({"feature": torch.empty(2, 2, dtype=torch.float32)})
        request = fixture.admit(
            dict(prefill_len=1, max_new_tokens=2, native_output_stream=wire)
        )
        batch, _, _ = _run_native_step(
            fixture,
            [request],
            [(0, 1)],
            {},
            tokens=torch.tensor([11]),
            fields={"feature": torch.ones(1, 2, dtype=torch.float32)},
            enable_overlap_sampler=True,
            deferrable_overlap=True,
        )
        bad_result = SimpleNamespace(
            _omni_numerical_invocation=batch._omni_numerical_invocation,
            next_token_ids=None,
            output_tensor_dict=None,
            copy_done=SimpleNamespace(synchronize=lambda: None),
        )
        batch.forward_iter = 1
        fixture.native.NativeNumericalInvocation.bind_result(batch, bad_result)
        with pytest.raises(ValueError, match="deferred sample tokens"):
            consume_request_result(fixture.engine, batch, bad_result)
        fixture.finish(request, cancelled=True)
        assert fixture.control.active_requests == 0


def test_delayed_sample_path_commits_immediately_without_deferral_race():
    with NativeBatchFixture() as fixture:
        expected = torch.tensor([[9.0, 10.0]], dtype=torch.float32)
        wire = fixture.outputs({"feature": torch.empty(2, 2, dtype=torch.float32)})
        request = fixture.admit(
            dict(prefill_len=1, max_new_tokens=2, native_output_stream=wire)
        )
        batch, sampled_tokens, sampled_fields = _run_native_step(
            fixture,
            [request],
            [(0, 1)],
            {},
            tokens=torch.tensor([21]),
            fields={"feature": expected},
            enable_overlap_sampler=True,
            deferrable_overlap=True,
            delayed_sample=True,
        )
        request.output_ids = [21]
        fixture.scheduler.publish_outputs([request])
        packets = request.output_extra_info["native_output_rows"]
        assert [(p["start"], p["end"]) for p in packets] == [(0, 1)]
        fixture.finish(request)
        torch.testing.assert_close(
            fixture.read_output(wire)["feature"][:1], expected, rtol=0, atol=0
        )
        assert fixture.control.active_requests == 0


def test_deferred_sample_validates_schema_before_publication_agreement():
    with NativeBatchFixture() as fixture:
        wire = fixture.outputs({"feature": torch.empty(2, 2, dtype=torch.float32)})
        request = fixture.admit(
            dict(prefill_len=1, max_new_tokens=2, native_output_stream=wire)
        )
        with pytest.raises(ExceptionGroup) as exc_info:
            _run_native_step(
                fixture,
                [request],
                [(0, 1)],
                {},
                tokens=torch.tensor([31]),
                fields={"feature": torch.ones(1, 5, dtype=torch.float32)},
                enable_overlap_sampler=True,
                deferrable_overlap=True,
            )
        assert any(
            "schema" in str(sub) or "layout" in str(sub)
            for sub in exc_info.value.exceptions
        )
        fixture.finish(request, cancelled=True)
        assert fixture.control.active_requests == 0


def test_deferred_sample_commit_fails_closed_if_projection_borrowed():
    with NativeBatchFixture() as fixture:
        expected = torch.tensor([[5.0, 6.0]], dtype=torch.float32)
        wire = fixture.outputs({"feature": torch.empty(2, 2, dtype=torch.float32)})
        request = fixture.admit(
            dict(prefill_len=1, max_new_tokens=2, native_output_stream=wire)
        )
        batch_n, sampled_tokens, sampled_fields = _run_native_step(
            fixture,
            [request],
            [(0, 1)],
            {},
            tokens=torch.tensor([41]),
            fields={"feature": expected},
            enable_overlap_sampler=True,
            deferrable_overlap=True,
        )
        # Simulate an overlapping next batch holding the projection borrow
        # without finishing (e.g., if a caller mis-wired delayed sample).
        batch_next = SimpleNamespace(
            reqs=[request],
            forward_mode=ForwardMode.DECODE,
            extend_prefix_lens_cpu=[1],
            extend_seq_lens_cpu=[1],
            encoder_lens_cpu=None,
            encoder_cached=None,
            request_cache_input={},
            seq_lens_cpu=torch.tensor([2]),
        )
        driver = fixture.native.NativeNumericalDriver(
            fixture.scheduler,
            lambda b, *args, **kwargs: None,
            lambda b: None,
            None,
            0,
            "cpu",
            64,
            False,
        )
        driver.forward(batch_next, (), {})
        result = SimpleNamespace(
            _omni_numerical_invocation=batch_n._omni_numerical_invocation,
            next_token_ids=sampled_tokens,
            output_tensor_dict=sampled_fields,
            copy_done=SimpleNamespace(synchronize=lambda: None),
        )
        batch_n.forward_iter = 1
        fixture.native.NativeNumericalInvocation.bind_result(batch_n, result)
        with pytest.raises(Exception, match="borrowed|retired|Busy"):
            consume_request_result(fixture.engine, batch_n, result)
        with pytest.raises(ExceptionGroup):
            batch_next._omni_numerical_invocation.finish_without_sample(None)
        fixture.finish(request, cancelled=True)
        assert fixture.control.active_requests == 0


def test_overlap_feedback_skips_only_future_resolved_decode_rows_and_restores_retracted_extend():
    with NativeBatchFixture() as fixture:
        written_step0 = torch.tensor([[7.0, 8.0]], dtype=torch.float32)
        written_step1 = torch.tensor([[17.0, 18.0]], dtype=torch.float32)
        gpu_resolved = torch.tensor([[77.0, 88.0]], dtype=torch.float32)
        wire = fixture.outputs({"feedback": torch.empty(4, 2, dtype=torch.float32)})
        request = fixture.admit(
            dict(prefill_len=1, max_new_tokens=4, native_output_stream=wire)
        )

        # Step 0 prefill + sample commits feedback row 0 into Host SHM.
        _run_native_step(
            fixture,
            [request],
            [(0, 1)],
            {},
            tokens=torch.tensor([5]),
            fields={"feedback": written_step0},
            enable_overlap_sampler=False,
        )

        # Step 1 decode with FutureMap resolution marker present: must preserve
        # GPU-resolved value and skip Host SHM restore.
        decode_buffers = {
            "feedback": gpu_resolved.clone(),
            "_omni_future_resolved": (0, 1, ("feedback",)),
        }
        _run_native_step(
            fixture,
            [request],
            [(1, 1)],
            decode_buffers,
            tokens=torch.tensor([6]),
            fields={"feedback": written_step1},
            overlap_feedback=True,
            forward_mode=ForwardMode.DECODE,
        )
        torch.testing.assert_close(decode_buffers["feedback"], gpu_resolved)
        assert "_omni_future_resolved" not in decode_buffers

        # Non-whitelisted field must still restore from Host SHM even if a
        # marker exists for another field.
        non_whitelisted_buffers = {
            "feedback": torch.full((1, 2), -123.0, dtype=torch.float32),
            "_omni_future_resolved": (0, 1, ("feedback",)),
        }
        _run_native_step(
            fixture,
            [request],
            [(2, 1)],
            non_whitelisted_buffers,
            tokens=torch.tensor([6]),
            fields={"feedback": torch.tensor([[27.0, 28.0]], dtype=torch.float32)},
            overlap_feedback=True,
            overlap_feedback_names=("other_field",),
            forward_mode=ForwardMode.DECODE,
        )
        torch.testing.assert_close(non_whitelisted_buffers["feedback"], written_step1)
        assert "_omni_future_resolved" not in non_whitelisted_buffers

        # Step 2 retracted EXTEND recomputing multiple generated rows (no
        # FutureMap marker, and count == 2): even with overlap_feedback=True,
        # Host SHM restore MUST run and populate both rows accurately.
        retract_buffers = {
            "feedback": torch.full((3, 2), -999.0, dtype=torch.float32),
        }
        _run_native_step(
            fixture,
            [request],
            [(1, 3)],
            retract_buffers,
            tokens=torch.tensor([7]),
            fields={"feedback": torch.zeros(1, 2, dtype=torch.float32)},
            overlap_feedback=True,
            overlap_feedback_names=("feedback",),
            forward_mode=ForwardMode.EXTEND,
        )
        torch.testing.assert_close(
            retract_buffers["feedback"],
            torch.cat(
                [
                    written_step0,
                    written_step1,
                    torch.tensor([[27.0, 28.0]], dtype=torch.float32),
                ],
                dim=0,
            ),
        )
        fixture.finish(request)
        assert fixture.control.active_requests == 0


def test_resolve_request_cache_futures_marks_exact_resolved_slice_for_mixed_batch():
    feedback_spec = FeedbackTensorSpec("feedback", torch.float32, 1, fill_value=-1)
    history_spec = FeedbackTensorSpec(SEQUENCE_INPUT_IDS_KEY, torch.int32, 1, fill_value=0)
    relay = FeedbackFutureMap(16, "cpu", (feedback_spec,))
    relay.store(torch.tensor([3, 5], dtype=torch.int64), {"feedback": torch.tensor([[303.0], [505.0]])})
    native_tokens = torch.zeros(16, dtype=torch.int64)
    native_tokens[3] = 33
    native_tokens[5] = 55

    cache = RequestCache.__new__(RequestCache)
    cache.input_tensor_specs = (feedback_spec, history_spec)
    cache.feedback_specs = (feedback_spec,)
    cache.feedback_future_map = relay
    cache.native_future_map = SimpleNamespace(output_tokens_buf=native_tokens)
    cache.model = SimpleNamespace()
    cache.run_device = torch.device("cpu")

    batch = SimpleNamespace(
        input_ids=None,
        prefill_input_ids_cpu=torch.tensor([101, 102]),
        mix_running_indices=torch.tensor([3, 5]),
        forward_mode=ForwardMode.MIXED,
        request_cache_input={
            "feedback": torch.zeros(4, 1),
            SEQUENCE_INPUT_IDS_KEY: torch.zeros(4, 1, dtype=torch.int32),
        },
    )
    resolved = cache.resolve_request_cache_futures(batch)
    assert resolved["_omni_future_resolved"] == (
        2,
        4,
        ("feedback", SEQUENCE_INPUT_IDS_KEY),
    )


def test_trailing_deferred_overlap_sample_skips_closed_row_without_poisoning_peers():
    with NativeBatchFixture() as fixture:
        wire_a = fixture.outputs({"feature": torch.empty(3, 2, dtype=torch.float32)})
        wire_b = fixture.outputs({"feature": torch.empty(3, 2, dtype=torch.float32)})
        req_a = fixture.admit(dict(prefill_len=1, max_new_tokens=3, native_output_stream=wire_a))
        req_b = fixture.admit(dict(prefill_len=1, max_new_tokens=3, native_output_stream=wire_b))

        # Step 0 runs for both requests, Step 1 launches in overlap before Step 0 finishes.
        step0_feat = torch.tensor([[1.0, 2.0], [10.0, 20.0]], dtype=torch.float32)
        step1_feat = torch.tensor([[3.0, 4.0], [30.0, 40.0]], dtype=torch.float32)
        batch0, tok0, fld0 = _run_native_step(
            fixture,
            [req_a, req_b],
            [(0, 1), (0, 1)],
            {},
            tokens=torch.tensor([100, 200]),
            fields={"feature": step0_feat},
            enable_overlap_sampler=True,
            deferrable_overlap=True,
        )
        batch1, tok1, fld1 = _run_native_step(
            fixture,
            [req_a, req_b],
            [(1, 1), (1, 1)],
            {},
            tokens=torch.tensor([101, 201]),
            fields={"feature": step1_feat},
            enable_overlap_sampler=True,
            deferrable_overlap=True,
            forward_mode=ForwardMode.DECODE,
        )

        # Consume step 0 for both requests.
        res0 = SimpleNamespace(
            _omni_numerical_invocation=batch0._omni_numerical_invocation,
            next_token_ids=tok0,
            output_tensor_dict=fld0,
            copy_done=SimpleNamespace(synchronize=lambda: None),
        )
        batch0.forward_iter = 1
        fixture.native.NativeNumericalInvocation.bind_result(batch0, res0)
        consume_request_result(fixture.engine, batch0, res0)

        # req_b finishes on step 0 (EOS), entering Phase::Closing and closing compute
        # admission while trailing overlap step 1 is still pending in flight.
        req_b.output_ids = [200]
        req_b.finished_reason = {"type": "stop"}
        assert fixture.scheduler.ready_outputs([req_b]) == []

        # Consuming trailing step 1 must skip req_b cleanly and still commit req_a.
        res1 = SimpleNamespace(
            _omni_numerical_invocation=batch1._omni_numerical_invocation,
            next_token_ids=tok1,
            output_tensor_dict=fld1,
            copy_done=SimpleNamespace(synchronize=lambda: None),
        )
        batch1.forward_iter = 2
        fixture.native.NativeNumericalInvocation.bind_result(batch1, res1)
        consume_request_result(fixture.engine, batch1, res1)

        fixture.wait(lambda: req_b in fixture.engine.delivered)
        fixture.finish(req_a)
        torch.testing.assert_close(
            fixture.read_output(wire_a)["feature"][:2],
            torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32),
            rtol=0,
            atol=0,
        )
        # req_b must only contain step 0 (not a phantom trailing step 1 row).
        torch.testing.assert_close(
            fixture.read_output(wire_b)["feature"][:1],
            torch.tensor([[10.0, 20.0]], dtype=torch.float32),
            rtol=0,
            atol=0,
        )
        assert fixture.control.active_requests == 0


def test_verify_filters_unsubscribed_forward_rows_hidden_states():
    with NativeBatchFixture() as fixture:
        req = fixture.admit(dict(prefill_len=1, max_new_tokens=4))
        batch = SimpleNamespace(
            reqs=[req],
            forward_mode=ForwardMode.TARGET_VERIFY,
            spec_info=SimpleNamespace(draft_token_num=2),
            extend_prefix_lens_cpu=[0],
            extend_seq_lens_cpu=[2],
            encoder_lens_cpu=None,
            encoder_cached=None,
            request_cache_input={},
            seq_lens_cpu=torch.tensor([1]),
            forward_iter=1,
        )
        hidden = torch.randn(2, 4, dtype=torch.float32)
        driver = fixture.native.NativeNumericalDriver(
            fixture.scheduler,
            lambda b, *args, **kwargs: SimpleNamespace(
                logits_output=SimpleNamespace(hidden_states=hidden, customized_info=None)
            ),
            lambda b: None,
            None,
            0,
            "cpu",
            64,
            False,
            output_bindings=[
                ("hidden_states", ["logits_output", "hidden_states"], True, "hidden_states"),
                ("*", ["logits_output", "customized_info"], False, "customized_info"),
            ],
        )
        driver.forward(batch, (), {})
        # Unsubscribed forward_rows hidden_states was filtered during verify capture,
        # so finish_without_sample completes cleanly without retaining pending outputs.
        batch._omni_numerical_invocation.finish_without_sample(None)
        fixture.finish(req)
        assert fixture.control.active_requests == 0
