"""Native forward ownership and accelerator completion contracts."""
import os
import unittest
from unittest import mock
from omni_flow.compute_flow.llm.backends.sglang.request_cache import RequestCache


def _make_rc():
    return object.__new__(RequestCache)


class _Req:
    def __init__(self, prefill_len=0):
        self.rid = "request"


class _ForwardBatch:
    def __init__(self, req):
        self.reqs = [req]


class TestForwardOwnership(unittest.TestCase):
    def test_native_forward_is_the_only_publisher(self):
        rc = _make_rc()
        rc.record_request_cache_input_stream = mock.Mock()
        rc.finish_native_forward = mock.Mock()
        batch = _ForwardBatch(_Req())
        batch.native_sequence_writes = []
        with mock.patch.dict(os.environ, {"OMNI_FLOW_ENABLE_CHUNKWISE_KV_PUBLISH": "1"}):
            rc.finish_forward(batch)
        rc.record_request_cache_input_stream.assert_called_once_with(batch)
        rc.finish_native_forward.assert_not_called()

    def test_finish_forward_records_final_input_stream_use(self):
        rc = _make_rc()
        rc.record_request_cache_input_stream = mock.Mock()
        batch = _ForwardBatch(_Req(prefill_len=3))

        rc.finish_forward(batch)

        rc.record_request_cache_input_stream.assert_called_once_with(batch)

    def test_sample_records_later_input_stream_use(self):
        rc = _make_rc()
        rc.output_cache_init_info_list = []
        rc.record_request_cache_input_stream = mock.Mock()
        rc._validate_sample_output_tensors = mock.Mock()
        batch = object()
        ids = object()
        outputs = {}

        result = rc.write_to_request_cache_sample(
            batch, 1, ids, outputs, enable_overlap=True,
        )

        rc.record_request_cache_input_stream.assert_called_once_with(batch)
        self.assertEqual(result, (ids, outputs))

    def test_python_ready_event_hook_is_not_a_resource_completion_authority(self):
        # Physical publication/fences are exercised by test_native_page_forward
        # against the original MM and retained grants. This is only the removed
        # Python-hook contract; it does not pretend a mock event proves IO.
        self.assertFalse(hasattr(RequestCache, "_record_kv_ready_event"))
        rc = _make_rc()
        rc.record_request_cache_input_stream = mock.Mock()
        rc._record_kv_ready_event = mock.Mock(side_effect=AssertionError(
            "retired Python event hook must not be invoked"))
        rc.finish_forward(_ForwardBatch(_Req()))
        rc._record_kv_ready_event.assert_not_called()
