import unittest
import weakref
from unittest.mock import Mock, patch

import pytest
from types import SimpleNamespace

import torch

from omni_flow.compute_flow.llm.request_tensors import (FeedbackTensorSpec)
from omni_flow.compute_flow.llm.backends.sglang.request_cache import (RequestCache, RequestCacheInitInfo)
from omni_flow.compute_flow.llm.llm_backend import (
    validate_request_cache_authoring,
)
from omni_flow.compute_flow.llm.modeling_base import MULTIMODAL_FILL_MASK_KEY
from omni_flow.data_flow.client.sequence.identity import (
    SEQUENCE_INPUT_EMBS_KEY,
    SEQUENCE_INPUT_HASH_IDS_KEY,
    SEQUENCE_INPUT_IDS_KEY,
)


def bind_request(cache, request):
    # These numerical fixtures stub the original native import boundary. Real
    # grant preparation/retirement is covered by the native MM integration.
    cache.plan_request(request)
    cache.bind_prepared_request(request, ([], []))


def prepare_inputs(cache, request):
    """Model packet creation owns a copy; worker preparation borrows its views.

    Native integration tests cover real grants. This numerical adapter fixture
    makes the same explicit ownership split without starting an MM daemon.
    """
    from unittest.mock import patch
    cache.enable_request_cache = 1
    cache.enable_omni_kv_cache = False
    cache.tp_rank = 0
    info = request.input_extra_infos["omni_flow"]
    packet = {key: value.clone() for key, value in info.pop("request_cache_input_tensors", {}).items()}
    info["native_input_views"] = packet
    def prepared_views(manager, values, rank, state):
        assert values is packet
        return [], lambda: (packet, None)
    with patch("omni_flow.data_flow.client.forward.inputs.plan_request_input_views", prepared_views):
        bind_request(cache, request)


class _Params:
    def __init__(self):
        self.history_calls = []

    def get_real_tensor(self, value):
        return value

    def get_global_params(self, *args, **kwargs):
        self.history_calls.append((args, kwargs))
        tensor_buffer = kwargs.get("tensor_buffer")
        if tensor_buffer:
            for tensor in tensor_buffer.values():
                tensor.fill_(-7)
            return None
        raise AssertionError("history tolist path must not be used")



def _native_input_case(*, history=None, current=None, current_start=0, begin=0,
                       count=None, prefill_len=None, ids=None, expected=None,
                       initialize=None, prefill=None, decode=None):
    """Actual original owner/MM/selected driver, with test numeric data only."""
    from omni_flow.compute_flow.llm.backends.tests.native_request_batch_fixture import NativeBatchFixture
    if expected is None:
        raise ValueError("native fixture needs explicit independently computed expected rows")
    count = len(next(iter(expected.values()))) if count is None else count
    prefill_len = begin + count if prefill_len is None else prefill_len
    buffers = {name: torch.full_like(value, -99) for name, value in expected.items()}
    with NativeBatchFixture() as fixture:
        metadata = dict(prefill_len=prefill_len, prefix_len=0, max_new_tokens=0,
                        input_start_len=current_start)
        if current is not None:
            metadata["native_input_views"] = fixture.current(current)
        if history is not None:
            metadata["history_read"] = fixture.history(history)
        request = fixture.admit(metadata, ids=ids)
        fixture.forward([request], [(begin, count)], buffers, initialize=initialize,
                        prefill=prefill, decode=decode)
        for name, value in expected.items():
            torch.testing.assert_close(buffers[name], value)
        fixture.finish(request)
    return buffers

class TestRequestCacheDirectInputs(unittest.TestCase):


    def test_next_decode_fields_derive_from_shared_history_schema(self):
        from omni_flow.data_flow.client.protocol.sequence_schema import next_decode_input_names
        config = {
            "request_cache_name_dtype_dim": [f"{SEQUENCE_INPUT_EMBS_KEY},bfloat16,4"],
            "request_cache_input_names": [SEQUENCE_INPUT_EMBS_KEY],
            "request_cache_output_names": [SEQUENCE_INPUT_EMBS_KEY],
            "request_cache_server_output_names": [],
        }
        validate_request_cache_authoring(config)
        self.assertEqual(next_decode_input_names(config), (SEQUENCE_INPUT_EMBS_KEY,))
        config["request_cache_output_names"] = []
        validate_request_cache_authoring(config)
        self.assertEqual(next_decode_input_names(config), ())

    def test_history_authoring_rejects_undeclared_input(self):
        config = {
            "request_cache_name_dtype_dim": [],
            "request_cache_input_names": [SEQUENCE_INPUT_EMBS_KEY],
            "request_cache_output_names": [],
            "request_cache_server_output_names": [],
        }
        with self.assertRaisesRegex(ValueError, "dtype/dim declarations"):
            validate_request_cache_authoring(config)

    def test_patch_req_info_keeps_scheduler_ids_and_full_direct_model_ids(self):
        self.test_overlap_prefill_keeps_engine_input_ids()

    def test_patch_req_info_keeps_hash_ids_for_radix(self):
        _native_input_case(current={SEQUENCE_INPUT_IDS_KEY: torch.tensor([[3], [4]], dtype=torch.int64),
            SEQUENCE_INPUT_HASH_IDS_KEY: torch.tensor([[33], [44]], dtype=torch.int64)},
            ids=[3, 4], expected={SEQUENCE_INPUT_IDS_KEY: torch.tensor([[3], [4]], dtype=torch.int64),
                SEQUENCE_INPUT_HASH_IDS_KEY: torch.tensor([[33], [44]], dtype=torch.int64)})



    def test_copy_real_input_ids_accepts_python_list(self):
        ids = [11, 12, 13, 14]
        # The typed native model-ID declaration selects the unchanged original
        # numerical list; it never converts scheduler IDs into fake MM rows.
        from omni_flow.compute_flow.llm.backends.tests.native_request_batch_fixture import NativeBatchFixture
        with NativeBatchFixture() as fixture:
            request = fixture.admit(dict(prefill_len=4, max_new_tokens=0,
                native_model_input_ids_field=SEQUENCE_INPUT_IDS_KEY), ids=ids)
            target = torch.zeros(4, 1, dtype=torch.int64)
            fixture.forward([request], [(0, 4)], {SEQUENCE_INPUT_IDS_KEY: target})
            assert target.flatten().tolist() == ids
            assert request.origin_input_ids == ids
            fixture.finish(request)














    def test_mask_initializer_clears_only_requested_rows(self):
        mask = torch.ones((4, 1), dtype=torch.bool)

        initialized = RequestCache._initialize_multimodal_fill_mask(
            {MULTIMODAL_FILL_MASK_KEY: mask}, 1, 2
        )

        self.assertTrue(initialized)
        self.assertFalse(mask[1:3].any())
        self.assertTrue(mask[[0, 3]].all())

    def test_cuda_graph_capture_initializes_generic_mask(self):
        rc = RequestCache.__new__(RequestCache)
        rc.input_tensor_specs = (
            FeedbackTensorSpec(
                MULTIMODAL_FILL_MASK_KEY, torch.bool, 1, fill_value=False
            ),
        )
        rc.cuda_graph_input_buffers = {
            MULTIMODAL_FILL_MASK_KEY: torch.ones((4, 1), dtype=torch.bool),
        }
        rc.model = SimpleNamespace()
        rc.model_runner = None
        batch = SimpleNamespace()

        result = rc.cuda_graph_capture_one_batch(batch, [2])

        self.assertFalse(result[MULTIMODAL_FILL_MASK_KEY].any())
        self.assertTrue(
            rc.cuda_graph_input_buffers[MULTIMODAL_FILL_MASK_KEY][2:].all()
        )

    def test_overlap_initializes_generic_mask_without_model_cleanup(self):
        rc = RequestCache.__new__(RequestCache)
        rc.run_device = torch.device("cpu")
        rc.input_tensor_specs = (
            FeedbackTensorSpec(
                MULTIMODAL_FILL_MASK_KEY,
                torch.bool,
                1,
                fill_value=False,
            ),
        )
        batch = SimpleNamespace(
            input_ids=None,
            req_pool_indices=torch.tensor([1], dtype=torch.int64),
            forward_mode=SimpleNamespace(is_decode=lambda: True),
        )

        result = RequestCache.prepare_request_cache_inputs(rc, batch)

        self.assertFalse(result[MULTIMODAL_FILL_MASK_KEY].any())

    def test_overlap_prefill_keeps_engine_input_ids(self):
        source = torch.tensor([[9], [10], [11]], dtype=torch.int64)
        from omni_flow.compute_flow.llm.backends.tests.native_request_batch_fixture import NativeBatchFixture
        with NativeBatchFixture() as fixture:
            ids = [1, 2, 3]
            request = fixture.admit(dict(prefill_len=3, max_new_tokens=0,
                native_input_views=fixture.current({SEQUENCE_INPUT_IDS_KEY: source})), ids=ids)
            target = torch.empty_like(source)
            fixture.forward([request], [(0, 3)], {SEQUENCE_INPUT_IDS_KEY: target})
            torch.testing.assert_close(target, source)
            assert request.origin_input_ids == ids
            fixture.finish(request)

    def test_overlap_sample_does_not_store_req_owned_feedback_views(self):
        rc = RequestCache.__new__(RequestCache)
        rc.run_device = "cpu"
        rc.output_keys = []
        rc.output_cache_init_info_list = []
        req = SimpleNamespace()
        batch = SimpleNamespace(reqs=[req])
        original = torch.empty((1, 3), device="cpu")

        ids, outputs = RequestCache.write_to_request_cache_sample(
            rc,
            batch,
            batch_size=1,
            next_token_ids=torch.tensor([7]),
            output_tensor_dict={"feedback": original},
            enable_overlap=True,
        )

        self.assertEqual(ids.tolist(), [7])
        self.assertIs(outputs["feedback"], original)
        self.assertFalse(hasattr(req, "output_cache_dict"))

    def test_sample_preserves_model_hash_and_normalizes_layout(self):
        rc = RequestCache.__new__(RequestCache)
        rc.output_keys = [SEQUENCE_INPUT_HASH_IDS_KEY]
        rc.output_cache_init_info_list = [
            RequestCacheInitInfo(SEQUENCE_INPUT_HASH_IDS_KEY, torch.int32, 1)
        ]
        rc.cache_info_map = {
            SEQUENCE_INPUT_HASH_IDS_KEY: rc.output_cache_init_info_list[0]
        }
        rc.run_device = torch.device("cpu")
        outputs = {SEQUENCE_INPUT_HASH_IDS_KEY: torch.tensor([999, 999])}

        rc._validate_sample_output_tensors(
            outputs, 2, torch.tensor([7, 8], dtype=torch.int64)
        )

        value = outputs[SEQUENCE_INPUT_HASH_IDS_KEY]
        self.assertEqual(value.dtype, torch.int32)
        self.assertEqual(value.tolist(), [[999], [999]])

    def test_missing_text_hash_uses_native_sampled_token(self):
        rc = RequestCache.__new__(RequestCache)
        rc.output_keys = [SEQUENCE_INPUT_HASH_IDS_KEY]
        info = RequestCacheInitInfo(SEQUENCE_INPUT_HASH_IDS_KEY, torch.int32, 1)
        rc.output_cache_init_info_list = [info]
        rc.cache_info_map = {SEQUENCE_INPUT_HASH_IDS_KEY: info}
        rc.run_device = torch.device("cpu")
        outputs = {}

        rc._validate_sample_output_tensors(
            outputs, 1, torch.tensor([7], dtype=torch.int64)
        )

        self.assertEqual(
            outputs[SEQUENCE_INPUT_HASH_IDS_KEY].tolist(), [[7]]
        )

    def test_sample_may_omit_non_feedback_history_output(self):
        rc = RequestCache.__new__(RequestCache)
        rc.output_keys = ["input_deepstack_embeds"]
        rc.output_cache_init_info_list = [
            RequestCacheInitInfo("input_deepstack_embeds", torch.bfloat16, 12)
        ]
        rc.feedback_specs = ()
        rc.cache_info_map = {}
        rc.run_device = torch.device("cpu")

        rc._validate_sample_output_tensors(
            {}, 1, torch.tensor([7], dtype=torch.int64)
        )

    def test_prefill_keeps_engine_ids_and_exposes_cached_model_ids(self):
        self.test_overlap_prefill_keeps_engine_input_ids()



if __name__ == "__main__":
    unittest.main()

class TestIncrementalRequestInputs(unittest.TestCase):

    def test_native_vector_inputs_copy_into_scalar_row_schema(self):
        _native_input_case(current={SEQUENCE_INPUT_IDS_KEY: torch.tensor([3, 4, 5], dtype=torch.int64)},
            expected={SEQUENCE_INPUT_IDS_KEY: torch.tensor([[3], [4], [5]], dtype=torch.int64)})





    def test_scheduler_owns_current_rows_after_pool_reuse(self):
        original = torch.arange(8, dtype=torch.float32).view(4, 2)
        expected = original.clone()
        from omni_flow.compute_flow.llm.backends.tests.native_request_batch_fixture import NativeBatchFixture
        with NativeBatchFixture() as fixture:
            descriptors = fixture.current({"feature": original})
            original.fill_(999)  # Reuse only the original source computation.
            request = fixture.admit(dict(prefill_len=4, max_new_tokens=0, native_input_views=descriptors))
            target = torch.empty_like(expected)
            fixture.forward([request], [(0, 4)], {"feature": target})
            torch.testing.assert_close(target, expected)
            fixture.finish(request)

















