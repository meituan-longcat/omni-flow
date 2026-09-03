"""RequestCache chunk-wise post-forward KV publish tests."""

import os
import queue
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from omni_flow.compute_flow.llm.request_cache import RequestCache


class _FakeParamsManager:
    def __init__(self):
        self.full_calls = []

    def publish_global_params(
        self, name, session_id, req_id, page_ids, slots, prefix_len, end_len,
        retain_session_mapping=True,
    ):
        self.full_calls.append((
            name, session_id, req_id, tuple(page_ids), tuple(slots),
            prefix_len, end_len, retain_session_mapping,
        ))


def _make_rc(cp_size=1, cp_rank=0, page_size=4):
    rc = object.__new__(RequestCache)
    rc.enable_request_cache = 2
    rc.page_size = page_size
    rc.attn_cp_size = cp_size
    rc.attn_cp_rank = cp_rank
    rc.params_manager = _FakeParamsManager()
    return rc


class _Req:
    def __init__(self, rid="rid1", prefill_len=12, page_ids=None, slots=None):
        self.rid = rid
        self.is_chunked = 1
        self.input_extra_infos = {"omni_flow": {
            "session_id": "s",
            "slots": slots or [100, 101, 102],
            "page_ids": page_ids or [10, 11, 12],
            "prefill_len": prefill_len,
        }}


class _ForwardMode:
    def is_extend(self, include_draft_extend_v2=False):
        return True


class _ForwardBatch:
    def __init__(self, req):
        self.forward_mode = _ForwardMode()
        self.extend_prefix_lens_cpu = [0]
        self.extend_seq_lens_cpu = [4]
        self.reqs = [req]


class _EnvMixin:
    def setUp(self):
        self._old_enable = os.environ.get("OMNI_FLOW_ENABLE_CHUNKWISE_KV_PUBLISH")
        self._old_legacy_enable = os.environ.get("OMNI_FLOW_ENABLE_LAYERWISE_KV_PUBLISH")
        self._old_mode = os.environ.get("OMNI_FLOW_KV_PUBLISH_MODE")
        os.environ["OMNI_FLOW_ENABLE_CHUNKWISE_KV_PUBLISH"] = "1"
        os.environ["OMNI_FLOW_KV_PUBLISH_MODE"] = "chunk"

    def tearDown(self):
        for key, value in (
            ("OMNI_FLOW_ENABLE_CHUNKWISE_KV_PUBLISH", self._old_enable),
            ("OMNI_FLOW_ENABLE_LAYERWISE_KV_PUBLISH", self._old_legacy_enable),
            ("OMNI_FLOW_KV_PUBLISH_MODE", self._old_mode),
        ):
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


class TestChunkPageRange(unittest.TestCase):
    def test_only_newly_completed_pages(self):
        rc = _make_rc(page_size=4)
        self.assertEqual(rc._chunk_page_range(0, 3, 12), (0, 0))
        self.assertEqual(rc._chunk_page_range(0, 4, 12), (0, 1))
        self.assertEqual(rc._chunk_page_range(3, 5, 12), (0, 2))
        self.assertEqual(rc._chunk_page_range(8, 10, 12), (2, 3))


class TestChunkProductionWiring(_EnvMixin, unittest.TestCase):
    def test_finish_forward_records_final_input_stream_use(self):
        rc = _make_rc()
        rc.record_request_cache_input_stream = mock.Mock()
        batch = _ForwardBatch(_Req(prefill_len=3))

        rc.finish_forward(batch)

        rc.record_request_cache_input_stream.assert_called_once_with(batch)

    def test_sample_records_later_input_stream_use(self):
        rc = _make_rc()
        rc.record_request_cache_input_stream = mock.Mock()
        rc._validate_sample_output_tensors = mock.Mock()
        batch = object()
        ids = object()
        outputs = object()

        result = rc.write_to_request_cache_sample(
            batch, 1, ids, outputs, enable_overlap=True,
        )

        rc.record_request_cache_input_stream.assert_called_once_with(batch)
        self.assertEqual(result, (ids, outputs))

    def test_ready_event_uses_current_accelerator_device_module(self):
        rc = _make_rc()
        rc.run_device = torch.device("xpu:0")
        stream = object()
        event = mock.Mock()
        device_module = SimpleNamespace(
            is_available=lambda: True,
            Event=lambda **_kwargs: event,
            current_stream=mock.Mock(return_value=stream),
        )

        with mock.patch.object(
            torch, "get_device_module", return_value=device_module
        ) as get_device_module:
            result = rc._record_kv_ready_event()

        self.assertIs(result, event)
        get_device_module.assert_called_once_with(torch.device("xpu:0"))
        device_module.current_stream.assert_called_once_with(torch.device("xpu:0"))
        event.record.assert_called_once_with(stream)

    def test_unavailable_accelerator_does_not_publish_without_a_fence(self):
        rc = _make_rc()
        rc.run_device = torch.device("xpu:0")
        device_module = SimpleNamespace(is_available=lambda: False)

        with mock.patch.object(
            torch, "get_device_module", return_value=device_module
        ), self.assertRaisesRegex(RuntimeError, "device is unavailable"):
            rc._record_kv_ready_event()

    def test_worker_waits_for_forward_stream_before_publishing(self):
        rc = _make_rc()
        order = []

        class _ReadyEvent:
            def synchronize(self):
                order.append("forward-complete")

        original = rc.params_manager.publish_global_params

        def observed_publish(*args, **kwargs):
            order.append("publish")
            original(*args, **kwargs)

        rc.params_manager.publish_global_params = observed_publish
        rc.enqueue_kv_chunk_publish(
            "s", "rid1", [10], [100], 0, 4,
            ready_event=_ReadyEvent(),
        )
        rc._kv_publish_queue.join()
        rc.stop_kv_publish_worker()

        self.assertEqual(order, ["forward-complete", "publish"])

    def test_finish_forward_attaches_recorded_ready_event(self):
        rc = _make_rc()
        ready_event = object()
        captured = []
        rc._record_kv_ready_event = lambda: ready_event
        rc.enqueue_kv_chunk_publish = lambda *args, **kwargs: captured.append(
            kwargs.get("ready_event")
        )

        rc.finish_forward(_ForwardBatch(_Req(prefill_len=4)))

        self.assertEqual(captured, [ready_event])

    def test_extend_forward_publishes_plain_model_prefill(self):
        rc = _make_rc()
        req = _Req(prefill_len=4)

        rc.finish_forward(_ForwardBatch(req))
        rc._kv_publish_queue.join()
        rc.stop_kv_publish_worker()

        self.assertEqual(
            [call[3] for call in rc.params_manager.full_calls], [(10,)]
        )

    def test_each_completed_chunk_publishes_only_new_full_pages(self):
        rc = _make_rc()
        req = _Req()

        rc._finish_kv_publish_for_forward([0], [4], [req])
        rc._finish_kv_publish_for_forward([4], [4], [req])
        rc._finish_kv_publish_for_forward([8], [4], [req])
        rc._kv_publish_queue.join()
        rc.stop_kv_publish_worker()

        self.assertEqual(
            [call[3] for call in rc.params_manager.full_calls],
            [(10,), (11,), (12,)],
        )
        self.assertEqual(
            [(call[5], call[6]) for call in rc.params_manager.full_calls],
            [(0, 4), (4, 8), (8, 12)],
        )
        self.assertTrue(all(call[7] is False for call in rc.params_manager.full_calls))

    def test_duplicate_range_is_idempotent_but_next_range_is_published(self):
        rc = _make_rc()
        req = _Req(prefill_len=8)
        rc._finish_kv_publish_for_forward([0], [4], [req])
        rc._finish_kv_publish_for_forward([0], [4], [req])
        rc._finish_kv_publish_for_forward([4], [4], [req])
        rc._kv_publish_queue.join()
        rc.stop_kv_publish_worker()
        self.assertEqual(
            [call[3] for call in rc.params_manager.full_calls],
            [(10,), (11,)],
        )

    def test_idempotency_is_scoped_by_rid_and_range(self):
        rc = _make_rc()
        req1 = _Req(rid="r1", prefill_len=4)
        req2 = _Req(rid="r2", prefill_len=4)
        rc._finish_kv_publish_for_forward([0, 0], [4, 4], [req1, req2])
        rc._kv_publish_queue.join()
        rc.stop_kv_publish_worker()
        self.assertEqual(
            [call[2] for call in rc.params_manager.full_calls], ["r1", "r2"]
        )

    def test_partial_page_is_not_published(self):
        rc = _make_rc()
        rc._finish_kv_publish_for_forward([0], [3], [_Req(prefill_len=3)])
        self.assertFalse(hasattr(rc, "_kv_publish_queue"))
        self.assertEqual(rc.params_manager.full_calls, [])

    def test_cp_filters_pages_and_matching_slots(self):
        rc = _make_rc(cp_size=2, cp_rank=1)
        req = _Req(
            prefill_len=16,
            page_ids=[10, 11, 12, 13],
            slots=[100, 101, 102, 103],
        )
        rc._finish_kv_publish_for_forward([0], [16], [req])
        rc._kv_publish_queue.join()
        rc.stop_kv_publish_worker()
        call = rc.params_manager.full_calls[0]
        self.assertEqual(call[3], (11, 13))
        self.assertEqual(call[4], (101, 103))
        self.assertEqual((call[5], call[6]), (0, 16))

    def test_empty_output_keys_do_not_affect_forward_publish(self):
        rc = _make_rc()
        rc.output_keys = []
        req = _Req(prefill_len=4)

        rc.finish_forward(_ForwardBatch(req))
        rc._kv_publish_queue.join()
        rc.stop_kv_publish_worker()

        self.assertEqual([call[3] for call in rc.params_manager.full_calls], [(10,)])

    def test_disabled_gate_does_not_start_worker(self):
        os.environ["OMNI_FLOW_ENABLE_CHUNKWISE_KV_PUBLISH"] = "0"
        rc = _make_rc()
        rc._finish_kv_publish_for_forward([0], [4], [_Req(prefill_len=4)])
        self.assertFalse(hasattr(rc, "_kv_publish_queue"))
        self.assertEqual(rc.params_manager.full_calls, [])


class TestPublishModeFallback(_EnvMixin, unittest.TestCase):
    def test_default_mode_is_chunk(self):
        os.environ.pop("OMNI_FLOW_KV_PUBLISH_MODE", None)
        self.assertEqual(RequestCache._kv_publish_mode(), "chunk")

    def test_legacy_layer_warns_and_falls_back_to_chunk(self):
        os.environ["OMNI_FLOW_KV_PUBLISH_MODE"] = "layer"
        with mock.patch(
            "omni_flow.compute_flow.llm.request_cache.logger.warning"
        ) as warning:
            self.assertEqual(RequestCache._kv_publish_mode(), "chunk")
        warning.assert_called_once()
        self.assertIn("no longer supported", warning.call_args.args[0])

        rc = _make_rc()
        req = _Req(prefill_len=4)
        with mock.patch("omni_flow.compute_flow.llm.request_cache.logger.warning"):
            rc._finish_kv_publish_for_forward([0], [4], [req])
        rc._kv_publish_queue.join()
        rc.stop_kv_publish_worker()
        self.assertEqual([call[3] for call in rc.params_manager.full_calls], [(10,)])

    def test_unknown_mode_warns_and_falls_back_to_chunk(self):
        os.environ["OMNI_FLOW_KV_PUBLISH_MODE"] = "bogus"
        with mock.patch(
            "omni_flow.compute_flow.llm.request_cache.logger.warning"
        ) as warning:
            self.assertEqual(RequestCache._kv_publish_mode(), "chunk")
        warning.assert_called_once()
        self.assertIn("Unsupported", warning.call_args.args[0])


class TestRequestCleanup(_EnvMixin, unittest.TestCase):
    def test_cleanup_waits_for_chunk_task_and_removes_events(self):
        rc = _make_rc()
        release = threading.Event()
        original = rc.params_manager.publish_global_params

        def blocking_publish(*args, **kwargs):
            release.wait(timeout=1)
            original(*args, **kwargs)

        rc.params_manager.publish_global_params = blocking_publish
        rc.enqueue_kv_chunk_publish("s", "rid1", [10], [100], 0, 4)
        waiter = threading.Thread(target=rc.cancel_kv_publish_sync, args=("rid1",))
        waiter.start()
        self.assertTrue(waiter.is_alive())
        release.set()
        waiter.join(timeout=1)
        rc.stop_kv_publish_worker()
        self.assertFalse(waiter.is_alive())
        self.assertNotIn("rid1", rc._kv_publish_events)

    def test_radix_release_hook_waits_before_returning(self):
        rc = _make_rc()
        release = threading.Event()
        original = rc.params_manager.publish_global_params

        def blocking_publish(*args, **kwargs):
            release.wait(timeout=1)
            original(*args, **kwargs)

        rc.params_manager.publish_global_params = blocking_publish
        rc.enqueue_kv_chunk_publish("s", "rid1", [10], [100], 0, 4)
        waiter = threading.Thread(
            target=rc.publish_finished_req, args=(_Req(rid="rid1"), 4)
        )
        waiter.start()
        self.assertTrue(waiter.is_alive())
        release.set()
        waiter.join(timeout=1)
        rc.stop_kv_publish_worker()
        self.assertFalse(waiter.is_alive())

    def test_timeout_blocks_slot_release(self):
        rc = _make_rc()
        rc._kv_publish_events = {"rid1": [threading.Event()]}
        rc._kv_cancel_wait_timeout = 0.001
        with self.assertRaisesRegex(TimeoutError, "before slot release"):
            rc.publish_finished_req(_Req(rid="rid1"), 4)
        self.assertIn("rid1", rc._kv_publish_events)

    def test_unfinished_chunk_does_not_wait(self):
        rc = _make_rc()
        rc._kv_publish_events = {"rid1": [threading.Event()]}
        rc.publish_unfinished_req(_Req(rid="rid1"), 4)
        self.assertIn("rid1", rc._kv_publish_events)


class TestWorkerStop(unittest.TestCase):
    def test_worker_stops_after_queued_chunk(self):
        rc = _make_rc()
        rc.enqueue_kv_chunk_publish("s", "rid1", [10], [100], 0, 4)
        rc._kv_publish_queue.join()
        rc.stop_kv_publish_worker()
        self.assertIsNone(rc._kv_publish_thread)
        self.assertEqual(len(rc.params_manager.full_calls), 1)

    def test_timeout_keeps_live_thread_reference(self):
        rc = _make_rc()

        class _StuckThread:
            def join(self, timeout=None):
                self.timeout = timeout

            def is_alive(self):
                return True

        thread = _StuckThread()
        rc._kv_publish_thread = thread
        rc._kv_publish_stop = threading.Event()
        rc._kv_publish_queue = queue.Queue()
        with self.assertRaisesRegex(TimeoutError, "did not stop"):
            rc.stop_kv_publish_worker(timeout=0.01)
        self.assertIs(rc._kv_publish_thread, thread)
        self.assertTrue(rc._kv_publish_stop.is_set())


if __name__ == "__main__":
    unittest.main(verbosity=2)
