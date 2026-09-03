"""CPU-only correctness tests for request-cache schedule buffers.

These tests intentionally exercise the tensor ownership and validation layer
without constructing an SGLang engine.  The feedback relay receives the same
``FutureIndices`` allocated by SGLang's scheduler; it must not maintain a
second circular-buffer cursor.  CUDA Graph input staging is tested with plain
CPU tensors because its important contract is fixed-address initialization,
not graph execution itself.
"""

from __future__ import annotations

from contextlib import nullcontext
from types import MethodType, SimpleNamespace

import pytest
import torch

from omni_flow.compute_flow.llm.request_cache import (
    FeedbackFutureMap,
    FeedbackTensorSpec,
    RequestCache,
    RequestCacheInitInfo,
    resolve_run_device,
    stage_cuda_graph_inputs,
)
from omni_flow.compute_flow.utils.gen_page_ids import HISTORY_INPUT_IDS_KEY
from sglang.srt.managers.overlap_utils import FutureIndices
from sglang.srt.model_executor.forward_batch_info import ForwardMode


def _specs():
    return (
        FeedbackTensorSpec(
            name="feedback",
            dtype=torch.float32,
            dim=2,
            fill_value=-5,
        ),
        FeedbackTensorSpec(
            name="overlay_mask",
            dtype=torch.bool,
            dim=1,
            fill_value=False,
        ),
    )


def _indices(start: int, rows: int) -> FutureIndices:
    """Build the native object produced by ``FutureMap.alloc_future_indices``."""
    return FutureIndices(
        indices=torch.arange(start, start + rows, dtype=torch.int64),
        interval=slice(start, start + rows),
    )


def _gather(*indices: int) -> torch.Tensor:
    """Build the captured native future-slot tensor used by resolve."""
    return torch.tensor(indices, dtype=torch.int64)


def _producer(feedback, mask):
    return {
        "feedback": torch.tensor(feedback, dtype=torch.float32),
        "overlay_mask": torch.tensor(mask, dtype=torch.bool).view(-1, 1),
    }


def _clone_dict(values):
    return {key: value.clone() for key, value in values.items()}


def _assert_tensor_dict_equal(actual, expected):
    assert actual.keys() == expected.keys()
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key])


def test_resolve_run_device_uses_sglang_worker_index():
    assert resolve_run_device("cuda", 0) == torch.device("cuda:0")
    assert resolve_run_device("cuda", 3) == torch.device("cuda:3")
    assert resolve_run_device("cuda:2", 0) == torch.device("cuda:2")
    assert resolve_run_device("cpu", 0) == torch.device("cpu")


class TestFeedbackFutureMap:
    def test_store_uses_native_interval_and_resolve_uses_native_indices(self):
        relay = FeedbackFutureMap(
            future_buffer_len=16,
            device=torch.device("cpu"),
            specs=_specs(),
        )

        relay.store(
            _indices(5, 3),
            _producer(
                [[10, 11], [20, 21], [30, 31]],
                [False, True, False],
            ),
        )

        # A filtered/reordered next batch must be indexed by the scheduler's
        # slots, not by request object order or an OmniFlow-local counter.
        resolved = relay.resolve(_gather(7, 5))
        torch.testing.assert_close(
            resolved["feedback"],
            torch.tensor([[30, 31], [10, 11]], dtype=torch.float32),
        )
        assert resolved["overlay_mask"].tolist() == [[False], [False]]

        # Store to an earlier slot after the first store.  This behaviorally
        # verifies placement is entirely supplied by native FutureIndices.
        relay.store(_indices(2, 1), _producer([[99, 100]], [True]))
        assert relay.resolve(_gather(2))["feedback"].tolist() == [[99, 100]]
        assert relay.resolve(_gather(6))["feedback"].tolist() == [[20, 21]]
        assert not hasattr(relay, "alloc_future_indices")
        assert not hasattr(relay, "future_ct")

    def test_store_copies_a_reusable_producer_view(self):
        relay = FeedbackFutureMap(16, "cpu", _specs())
        static_feedback = torch.tensor(
            [[1, 2], [3, 4], [90, 91]], dtype=torch.float32
        )
        static_mask = torch.tensor([[True], [False], [True]])

        relay.store(
            _indices(3, 2),
            {
                "feedback": static_feedback[:2],
                "overlay_mask": static_mask[:2],
            },
        )
        static_feedback[:2].fill_(777)
        static_mask[:2].logical_not_()

        resolved = relay.resolve(_gather(3, 4))
        torch.testing.assert_close(
            resolved["feedback"],
            torch.tensor([[1, 2], [3, 4]], dtype=torch.float32),
        )
        assert resolved["overlay_mask"].tolist() == [[True], [False]]

    def test_resolve_returns_batch_owned_gathers(self):
        relay = FeedbackFutureMap(16, "cpu", _specs())
        relay.store(_indices(3, 2), _producer([[1, 2], [3, 4]], [True, False]))

        batch_a = relay.resolve(_gather(3, 4))
        batch_b = relay.resolve(_gather(4, 3))
        for key in batch_a:
            assert (
                batch_a[key].untyped_storage().data_ptr()
                != batch_b[key].untyped_storage().data_ptr()
            )

        # A consumer may keep its gather alive while the relay serves another
        # batch.  Mutating one gather must affect neither the map nor batch B.
        batch_a["feedback"].fill_(1234)
        assert batch_b["feedback"].tolist() == [[3, 4], [1, 2]]
        assert relay.resolve(_gather(3, 4))["feedback"].tolist() == [
            [1, 2],
            [3, 4],
        ]

    def test_resolve_accepts_raw_indices_tensor_used_by_runtime(self):
        relay = FeedbackFutureMap(16, "cpu", _specs())
        relay.store(_indices(3, 2), _producer([[1, 2], [3, 4]], [True, False]))

        resolved = relay.resolve(torch.tensor([4, 3], dtype=torch.int64))

        assert resolved["feedback"].tolist() == [[3, 4], [1, 2]]

    def test_missing_required_field_is_transactional(self):
        relay = FeedbackFutureMap(16, "cpu", _specs())
        target = _indices(4, 2)
        relay.store(target, _producer([[1, 2], [3, 4]], [True, False]))
        before = _clone_dict(relay.resolve(_gather(4, 5)))

        with pytest.raises(ValueError, match="overlay_mask"):
            relay.store(
                target,
                {"feedback": torch.full((2, 2), 99, dtype=torch.float32)},
            )

        _assert_tensor_dict_equal(relay.resolve(_gather(4, 5)), before)

    @pytest.mark.parametrize(
        ("invalid", "message"),
        [
            (torch.ones((2, 3), dtype=torch.float32), "feedback"),
            (torch.ones((1, 2), dtype=torch.float32), "feedback"),
            (torch.ones((2, 2), dtype=torch.float64), "feedback"),
        ],
        ids=("tail-shape", "row-count", "dtype"),
    )
    def test_shape_and_dtype_validation_is_transactional(self, invalid, message):
        relay = FeedbackFutureMap(16, "cpu", _specs())
        target = _indices(4, 2)
        relay.store(target, _producer([[1, 2], [3, 4]], [True, False]))
        before = _clone_dict(relay.resolve(_gather(4, 5)))

        with pytest.raises(ValueError, match=message):
            relay.store(
                target,
                {
                    "feedback": invalid,
                    "overlay_mask": torch.ones((2, 1), dtype=torch.bool),
                },
            )

        _assert_tensor_dict_equal(relay.resolve(_gather(4, 5)), before)

class TestCudaGraphInputStaging:
    def test_every_replay_initializes_active_and_padding_rows(self):
        specs = _specs()
        dst = {
            "feedback": torch.full((4, 2), 91, dtype=torch.float32),
            "overlay_mask": torch.ones((4, 1), dtype=torch.bool),
        }
        pointers = {
            key: value.untyped_storage().data_ptr() for key, value in dst.items()
        }

        stage_cuda_graph_inputs(
            dst,
            _producer(
                [[10, 11], [20, 21], [30, 31], [40, 41]],
                [True, True, True, True],
            ),
            raw_rows=4,
            capture_rows=4,
            specs=specs,
        )
        stage_cuda_graph_inputs(
            dst,
            _producer([[70, 71]], [True]),
            raw_rows=1,
            capture_rows=4,
            specs=specs,
        )

        assert dst["feedback"].tolist() == [
            [70, 71],
            [-5, -5],
            [-5, -5],
            [-5, -5],
        ]
        assert dst["overlay_mask"].tolist() == [
            [True],
            [False],
            [False],
            [False],
        ]
        assert {
            key: value.untyped_storage().data_ptr() for key, value in dst.items()
        } == pointers

    def test_missing_required_key_fails_before_any_graph_buffer_write(self):
        dst = {
            "feedback": torch.full((4, 2), 91, dtype=torch.float32),
            "overlay_mask": torch.ones((4, 1), dtype=torch.bool),
        }
        before = _clone_dict(dst)

        with pytest.raises(ValueError, match="overlay_mask"):
            stage_cuda_graph_inputs(
                dst,
                {"feedback": torch.full((2, 2), 17, dtype=torch.float32)},
                raw_rows=2,
                capture_rows=4,
                specs=_specs(),
            )

        _assert_tensor_dict_equal(dst, before)

    @pytest.mark.parametrize(
        "invalid",
        [
            torch.ones((2, 3), dtype=torch.float32),
            torch.ones((1, 2), dtype=torch.float32),
            torch.ones((2, 2), dtype=torch.float64),
        ],
        ids=("tail-shape", "row-count", "dtype"),
    )
    def test_invalid_source_fails_before_any_graph_buffer_write(self, invalid):
        dst = {
            "feedback": torch.full((4, 2), 91, dtype=torch.float32),
            "overlay_mask": torch.ones((4, 1), dtype=torch.bool),
        }
        before = _clone_dict(dst)

        with pytest.raises(ValueError, match="feedback"):
            stage_cuda_graph_inputs(
                dst,
                {
                    "feedback": invalid,
                    "overlay_mask": torch.ones((2, 1), dtype=torch.bool),
                },
                raw_rows=2,
                capture_rows=4,
                specs=_specs(),
            )

        _assert_tensor_dict_equal(dst, before)

class TestRequestCacheRuntimeSeams:
    def test_canonical_schema_builds_initialized_batch_storage(self):
        cache = RequestCache.__new__(RequestCache)
        cache.model = SimpleNamespace(
            _init_model_forward_input_buffers=lambda: {
                "derived_state": (1, torch.int64, -1)
            }
        )
        cache.model_input_specs = cache._model_input_specs()
        cache.input_cache_init_info_list = (
            RequestCacheInitInfo("feedback", torch.float32, 2),
        )
        cache.configured_input_defaults = {"feedback": 7}
        cache.input_tensor_specs = cache._input_specs()
        cache.run_device = torch.device("cpu")

        buffers = cache._allocate_batch_input_buffers(2)

        assert buffers["feedback"].tolist() == [[7.0, 7.0], [7.0, 7.0]]
        assert buffers["derived_state"].tolist() == [[-1], [-1]]

    def test_decode_preparation_allocates_storage_owned_by_each_batch(self):
        cache = RequestCache.__new__(RequestCache)
        cache.input_tensor_specs = _specs()
        cache.run_device = torch.device("cpu")
        batch_a = SimpleNamespace(
            input_ids=torch.tensor([-3, -4], dtype=torch.int64),
            forward_mode=ForwardMode.DECODE,
        )
        batch_b = SimpleNamespace(
            input_ids=torch.tensor([-5], dtype=torch.int64),
            forward_mode=ForwardMode.DECODE,
        )

        prepared_a = cache.prepare_request_cache_inputs(batch_a)
        prepared_b = cache.prepare_request_cache_inputs(batch_b)

        for key in prepared_a:
            assert (
                prepared_a[key].untyped_storage().data_ptr()
                != prepared_b[key].untyped_storage().data_ptr()
            )
        prepared_b["feedback"].fill_(999)
        assert prepared_a["feedback"].tolist() == [[-5, -5], [-5, -5]]
        assert batch_a.request_cache_input is prepared_a
        assert batch_b.request_cache_input is prepared_b

    def test_overlap_and_non_overlap_decode_prepare_identical_feedback(self):
        spec = FeedbackTensorSpec("feedback", torch.float32, 2)
        cache = RequestCache.__new__(RequestCache)
        cache.input_tensor_specs = (spec,)
        cache.input_keys = ["feedback"]
        cache.model = SimpleNamespace()
        cache.run_device = torch.device("cpu")
        cache.attn_tp_rank = 0
        cache.attn_tp_size = 1
        cache.multimodal_pad_token_ids = ()
        expected = torch.tensor([[7.0, 8.0]])
        req = SimpleNamespace(
            rid="request",
            input_extra_infos={
                "omni_flow": {
                    "session_id": "session",
                    "prefill_len": 3,
                    "output_tensors": {"feedback": expected.clone()},
                }
            },
        )

        sync_batch = SimpleNamespace()
        sync_inputs = cache.read_from_request_cache(
            sync_batch,
            bs=1,
            prefix_lens=[3],
            extend_lens=[1],
            reqs=[req],
        )

        cache.feedback_specs = (spec,)
        cache.feedback_future_map = FeedbackFutureMap(16, "cpu", (spec,))
        cache.feedback_future_map.store(
            _indices(4, 1), {"feedback": expected.clone()}
        )
        cache.native_future_map = SimpleNamespace(
            token_ids_buf=torch.zeros(16, dtype=torch.int64)
        )
        overlap_batch = SimpleNamespace(
            input_ids=torch.tensor([-4], dtype=torch.int64),
            forward_mode=ForwardMode.DECODE,
            reqs=[req],
            seq_lens_cpu=torch.tensor([4]),
        )
        cache.prepare_request_cache_inputs(overlap_batch)
        overlap_inputs = cache.resolve_request_cache_futures(overlap_batch)

        _assert_tensor_dict_equal(overlap_inputs, sync_inputs)
        assert overlap_inputs["feedback"].tolist() == [[7.0, 8.0]]

    def test_mixed_batch_overlays_only_rows_holding_native_future_ids(self):
        feedback_spec = FeedbackTensorSpec(
            "feedback", torch.float32, 1, fill_value=-1
        )
        history_spec = FeedbackTensorSpec(
            HISTORY_INPUT_IDS_KEY, torch.int32, 1, fill_value=0
        )
        mask_spec = FeedbackTensorSpec(
            "overlay_mask", torch.bool, 1, fill_value=False
        )
        relay = FeedbackFutureMap(16, "cpu", (feedback_spec,))
        relay.store(
            _indices(3, 1), {"feedback": torch.tensor([[303.0]])}
        )
        relay.store(
            _indices(5, 1), {"feedback": torch.tensor([[505.0]])}
        )
        native_tokens = torch.zeros(16, dtype=torch.int64)
        native_tokens[3] = 33
        native_tokens[5] = 55

        cache = RequestCache.__new__(RequestCache)
        cache.input_tensor_specs = (feedback_spec, history_spec, mask_spec)
        cache.feedback_specs = (feedback_spec,)
        cache.feedback_future_map = relay
        cache.native_future_map = SimpleNamespace(token_ids_buf=native_tokens)
        cache.model = SimpleNamespace()
        cache.run_device = torch.device("cpu")
        original = {
            "feedback": torch.tensor([[101.0], [102.0], [103.0], [104.0]]),
            HISTORY_INPUT_IDS_KEY: torch.tensor(
                [[11], [12], [13], [14]], dtype=torch.int32
            ),
            "overlay_mask": torch.tensor(
                [[True], [False], [True], [False]], dtype=torch.bool
            ),
        }
        batch = SimpleNamespace(
            # Positive rows are ordinary MIXED-prefill inputs. Negative rows
            # refer to native SGLang future slots produced by a prior batch.
            input_ids=torch.tensor([101, -3, 102, -5], dtype=torch.int64),
            forward_mode=ForwardMode.MIXED,
            request_cache_input=original,
        )

        resolved = cache.resolve_request_cache_futures(batch)

        assert resolved["feedback"].tolist() == [
            [101.0],
            [303.0],
            [103.0],
            [505.0],
        ]
        assert resolved[HISTORY_INPUT_IDS_KEY].tolist() == [[11], [33], [13], [55]]
        # A non-feedback, schedule-prepared model input must be untouched.
        assert resolved["overlay_mask"].tolist() == [
            [True],
            [False],
            [True],
            [False],
        ]

    def test_idle_zero_row_batch_never_resolves_feedback(self):
        class _NeverResolve:
            def resolve(self, _indices):
                raise AssertionError("IDLE must not read feedback future slots")

        cache = RequestCache.__new__(RequestCache)
        cache.input_tensor_specs = _specs()
        cache.feedback_specs = (_specs()[0],)
        cache.feedback_future_map = _NeverResolve()
        cache.native_future_map = SimpleNamespace(
            token_ids_buf=torch.zeros(8, dtype=torch.int64)
        )
        cache.model = SimpleNamespace()
        cache.run_device = torch.device("cpu")
        batch = SimpleNamespace(
            input_ids=torch.empty(0, dtype=torch.int64),
            forward_mode=ForwardMode.IDLE,
        )

        prepared = cache.prepare_request_cache_inputs(batch)
        resolved = cache.resolve_request_cache_futures(batch)

        assert resolved is prepared
        assert resolved["feedback"].shape == (0, 2)
        assert resolved["overlay_mask"].shape == (0, 1)

    def test_runtime_graph_replay_copies_batch_input_into_fixed_storage(self):
        cache = RequestCache.__new__(RequestCache)
        cache.input_tensor_specs = _specs()
        cache.cuda_graph_input_buffers = {
            "feedback": torch.full((4, 2), 91, dtype=torch.float32),
            "overlay_mask": torch.ones((4, 1), dtype=torch.bool),
        }
        graph_pointers = {
            key: value.untyped_storage().data_ptr()
            for key, value in cache.cuda_graph_input_buffers.items()
        }
        source_a = _producer([[10, 11], [20, 21]], [True, False])
        source_a_snapshot = _clone_dict(source_a)
        batch_a = SimpleNamespace(request_cache_input=source_a)

        staged_a = cache.cuda_graph_replay(
            batch_a, 4, 2, [], [], [], enable_overlap=True
        )
        _assert_tensor_dict_equal(source_a, source_a_snapshot)
        source_a["feedback"].fill_(777)
        source_a["overlay_mask"].logical_not_()

        assert staged_a["feedback"].tolist() == [
            [10, 11],
            [20, 21],
            [-5, -5],
            [-5, -5],
        ]
        assert staged_a["overlay_mask"].tolist() == [
            [True],
            [False],
            [False],
            [False],
        ]
        for key in staged_a:
            assert staged_a[key].untyped_storage().data_ptr() == graph_pointers[key]
            assert (
                staged_a[key].untyped_storage().data_ptr()
                != source_a[key].untyped_storage().data_ptr()
            )

        source_b = _producer([[70, 71]], [True])
        batch_b = SimpleNamespace(request_cache_input=source_b)
        staged_b = cache.cuda_graph_replay(
            batch_b, 4, 1, [], [], [], enable_overlap=True
        )

        assert staged_b["feedback"].tolist() == [
            [70, 71],
            [-5, -5],
            [-5, -5],
            [-5, -5],
        ]
        assert staged_b["overlay_mask"].tolist() == [
            [True],
            [False],
            [False],
            [False],
        ]
        assert {
            key: value.untyped_storage().data_ptr()
            for key, value in staged_b.items()
        } == graph_pointers
        # The graph owns only its fixed destination. It never mutates either
        # batch's staging allocation.
        assert source_b["feedback"].tolist() == [[70, 71]]

    def test_runtime_future_store_owns_graph_reused_sample_output(self):
        spec = FeedbackTensorSpec("feedback", torch.float32, 2)
        cache = RequestCache.__new__(RequestCache)
        cache.feedback_specs = (spec,)
        cache.feedback_future_map = FeedbackFutureMap(16, "cpu", (spec,))
        static_output = torch.tensor([[1.0, 2.0], [3.0, 4.0], [90.0, 91.0]])
        result = SimpleNamespace(
            output_tensor_dict={"feedback": static_output[:2]},
        )

        cache.store_request_cache_futures(_indices(3, 2), result)
        static_output[:2].fill_(888)

        assert cache.feedback_future_map.resolve(_gather(3, 4))[
            "feedback"
        ].tolist() == [[1.0, 2.0], [3.0, 4.0]]


class TestSchedulerFeedbackStoreOrder:
    @staticmethod
    def _scheduler_harness(events):
        class _NativeFutureMap:
            def store_to_map(self, future_indices, batch_result):
                events.append("native-store")

        class _ModelRunner:
            def store_request_cache_futures(self, future_indices, batch_result):
                events.append("feedback-store")

        return SimpleNamespace(
            future_map=_NativeFutureMap(),
            tp_worker=SimpleNamespace(model_runner=_ModelRunner()),
        )

    def test_normal_sample_stores_native_and_feedback_before_cpu_relay(self):
        from sglang.srt.managers.scheduler import Scheduler

        events = []
        scheduler = self._scheduler_harness(events)
        future_indices = _indices(3, 1)
        result = SimpleNamespace()

        Scheduler.store_batch_result_in_overlap(
            scheduler, future_indices, result
        )
        events.append("cpu-relay")

        assert events == ["native-store", "feedback-store", "cpu-relay"]

    def test_delayed_sample_stores_native_and_feedback_before_cpu_relay(self):
        from sglang.srt.managers.scheduler import Scheduler

        events = []
        scheduler = self._scheduler_harness(events)
        scheduler.forward_stream_ctx = nullcontext()
        scheduler.schedule_stream = object()
        scheduler.forward_stream = SimpleNamespace(
            wait_stream=lambda stream: events.append("stream-wait")
        )
        scheduler.cur_batch = SimpleNamespace(return_logprob=False)
        scheduler.store_batch_result_in_overlap = MethodType(
            Scheduler.store_batch_result_in_overlap, scheduler
        )
        result = SimpleNamespace(
            future_indices=_indices(7, 1),
            delay_sample_func=None,
            logits_output=SimpleNamespace(next_token_logits=torch.ones(1)),
        )

        def _sample():
            events.append("sample")
            return result

        def _copy_to_cpu(*, return_logprob):
            assert return_logprob is False
            events.append("cpu-relay")

        result.delay_sample_func = _sample
        result.copy_to_cpu = _copy_to_cpu

        Scheduler.launch_batch_sample_if_needed(scheduler, result)

        assert events == [
            "stream-wait",
            "sample",
            "native-store",
            "feedback-store",
            "cpu-relay",
        ]
        assert result.delay_sample_func is None
        assert result.logits_output.next_token_logits is None


class TestSchedulerFeedbackResolveOrder:
    def test_custom_resolve_observes_future_ids_before_native_inplace_resolve(self):
        from sglang.srt.managers.scheduler import Scheduler

        class _StopForward(Exception):
            pass

        events = []
        worker_batch = SimpleNamespace(
            input_ids=torch.tensor([-3], dtype=torch.int64),
            seq_lens=torch.tensor([1]),
            sampling_info=SimpleNamespace(
                copy_for_forward=lambda: SimpleNamespace()
            ),
        )

        class _FutureMap:
            def alloc_future_indices(self, rows):
                assert rows == 1
                return _indices(3, 1)

            def resolve_future(self, batch):
                assert batch.input_ids.tolist() == [-3]
                events.append("native-resolve")
                batch.input_ids.fill_(103)

        class _ModelRunner:
            def prepare_request_cache_inputs(self, batch):
                events.append("prepare")

            def resolve_request_cache_futures(self, batch):
                assert batch.input_ids.tolist() == [-3]
                events.append("feedback-resolve")

        class _ModelWorker:
            def forward_batch_generation(self, batch):
                assert batch.input_ids.tolist() == [103]
                events.append("forward")
                raise _StopForward

        scheduler = SimpleNamespace(
            forward_ct=0,
            _profile_batch_predicate=lambda batch: None,
            forward_sleep_time=None,
            is_generation=True,
            spec_algorithm=SimpleNamespace(is_none=lambda: True),
            enable_overlap=True,
            record_batch_in_overlap=lambda batch: None,
            future_map=_FutureMap(),
            tp_worker=SimpleNamespace(model_runner=_ModelRunner()),
            forward_stream_ctx=nullcontext(),
            record_bubble_metrics=lambda batch: nullcontext(),
            forward_stream=SimpleNamespace(wait_stream=lambda stream: None),
            schedule_stream=object(),
            record_forward_metrics=lambda batch: nullcontext(),
            model_worker=_ModelWorker(),
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            is_prebuilt=False,
            get_model_worker_batch=lambda: worker_batch,
        )

        with pytest.raises(_StopForward):
            Scheduler.run_batch(scheduler, batch)

        assert events == [
            "prepare",
            "feedback-resolve",
            "native-resolve",
            "forward",
        ]
