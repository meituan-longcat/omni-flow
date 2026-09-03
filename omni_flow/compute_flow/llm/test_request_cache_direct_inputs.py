import unittest
from types import SimpleNamespace

import torch

from omni_flow.compute_flow.llm.request_cache import (
    FeedbackTensorSpec,
    RequestCache,
    RequestCacheInitInfo,
)
from omni_flow.compute_flow.llm.sglang_backend import (
    validate_explicit_request_cache_feedback_names,
    validate_request_cache_feedback_authoring,
)
from omni_flow.compute_flow.llm.modeling_base import MULTIMODAL_FILL_MASK_KEY
from omni_flow.compute_flow.utils.gen_page_ids import (
    HISTORY_INPUT_EMBS_KEY,
    HISTORY_INPUT_HASH_IDS_KEY,
    HISTORY_INPUT_IDS_KEY,
)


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


class TestRequestCacheDirectInputs(unittest.TestCase):
    def test_feedback_authoring_requires_self_contained_schema(self):
        with self.assertRaisesRegex(ValueError, "self-contained schema"):
            validate_request_cache_feedback_authoring(
                {"request_cache_feedback_names": [HISTORY_INPUT_EMBS_KEY]}
            )

    def test_typed_schema_requires_explicit_feedback_role(self):
        config = {
            "request_cache_name_dtype_dim": [
                f"{HISTORY_INPUT_EMBS_KEY},bfloat16,4"
            ],
            "request_cache_input_names": [HISTORY_INPUT_EMBS_KEY],
            "request_cache_output_names": [HISTORY_INPUT_EMBS_KEY],
            "request_cache_server_output_names": [],
        }
        validate_request_cache_feedback_authoring(config)
        with self.assertRaisesRegex(ValueError, "explicitly declared"):
            validate_explicit_request_cache_feedback_names(config)

        config["request_cache_feedback_names"] = []
        validate_request_cache_feedback_authoring(config)
        validate_explicit_request_cache_feedback_names(config)

    def test_feedback_authoring_rejects_dangling_field(self):
        config = {
            "request_cache_name_dtype_dim": [
                f"{HISTORY_INPUT_EMBS_KEY},bfloat16,4"
            ],
            "request_cache_input_names": [HISTORY_INPUT_EMBS_KEY],
            "request_cache_output_names": [],
            "request_cache_server_output_names": [],
            "request_cache_feedback_names": [HISTORY_INPUT_EMBS_KEY],
        }
        with self.assertRaisesRegex(ValueError, "layout, input, and output"):
            validate_request_cache_feedback_authoring(config)

    def test_patch_req_info_keeps_scheduler_ids_and_full_direct_model_ids(self):
        rc = RequestCache.__new__(RequestCache)
        rc.params_manager = _Params()
        rc.input_keys = [HISTORY_INPUT_IDS_KEY]
        direct_ids = torch.tensor([11, 12, 13, 14], dtype=torch.int32)
        req = SimpleNamespace(
            rid="r",
            input_ids=[101, 102, 103, 104],
            input_extra_infos={"omni_flow": {
                "session_id": "s", "prefix_len": 0, "extend_len": 4,
                "prefill_len": 4, "max_new_tokens": 1,
                "request_cache_input_tensors": {HISTORY_INPUT_IDS_KEY: direct_ids},
            }},
        )
        rc.patch_req_info(req)
        self.assertEqual(req.input_ids, [101, 102, 103, 104])
        torch.testing.assert_close(
            req.input_extra_infos["omni_flow"]["request_cache_input_tensors"]
            [HISTORY_INPUT_IDS_KEY],
            direct_ids,
        )
        self.assertEqual(rc.params_manager.history_calls, [])

    def test_patch_req_info_keeps_hash_ids_for_radix(self):
        rc = RequestCache.__new__(RequestCache)
        rc.params_manager = _Params()
        rc.input_keys = [HISTORY_INPUT_IDS_KEY]
        direct_ids = torch.tensor(
            [11, 12, 13, 14, 21, 22], dtype=torch.int32
        )
        req = SimpleNamespace(
            rid="r",
            input_ids=[101, 102, 103, 104, 105, 106],
            input_extra_infos={"omni_flow": {
                "session_id": "s", "prefix_len": 0, "extend_len": 6,
                "prefill_len": 6, "max_new_tokens": 1,
                "request_cache_input_tensors": {
                    HISTORY_INPUT_IDS_KEY: direct_ids,
                },
            }},
        )

        rc.patch_req_info(req)

        self.assertEqual(req.input_ids, [101, 102, 103, 104, 105, 106])
        torch.testing.assert_close(
            req.input_extra_infos["omni_flow"]["request_cache_input_tensors"]
            [HISTORY_INPUT_IDS_KEY],
            direct_ids,
        )

    def test_copy_inputs_falls_back_per_missing_field(self):
        rc = RequestCache.__new__(RequestCache)
        rc.params_manager = _Params()
        rc.input_cache_init_info_list = [
            RequestCacheInitInfo(HISTORY_INPUT_EMBS_KEY, torch.float32, 2),
            RequestCacheInitInfo(HISTORY_INPUT_HASH_IDS_KEY, torch.int32, 1),
        ]
        full_emb = torch.arange(10, dtype=torch.float32).view(5, 2)
        buffers = {
            HISTORY_INPUT_EMBS_KEY: torch.empty((3, 2)),
            HISTORY_INPUT_HASH_IDS_KEY: torch.empty((3, 1), dtype=torch.int32),
        }
        rc._copy_request_inputs(
            omni_flow_info={"request_cache_input_tensors": {
                HISTORY_INPUT_EMBS_KEY: full_emb,
            }},
            session_id="s", rid="r", to_tensor_dict=buffers,
            from_offset=1, to_offset=0, length=3,
        )
        torch.testing.assert_close(buffers[HISTORY_INPUT_EMBS_KEY], full_emb[1:4])
        self.assertTrue(torch.equal(
            buffers[HISTORY_INPUT_HASH_IDS_KEY],
            torch.full((3, 1), -7, dtype=torch.int32),
        ))
        self.assertEqual(len(rc.params_manager.history_calls), 1)
        _, kwargs = rc.params_manager.history_calls[0]
        self.assertEqual(
            kwargs["sub_names_list"], [[HISTORY_INPUT_HASH_IDS_KEY]]
        )
        self.assertEqual(
            set(kwargs["tensor_buffer"]), {HISTORY_INPUT_HASH_IDS_KEY}
        )

    def test_history_buffer_read_uses_one_alternative_layout_axis(self):
        rc = RequestCache.__new__(RequestCache)
        rc.params_manager = _Params()
        rc.input_cache_init_info_list = [
            RequestCacheInitInfo(HISTORY_INPUT_IDS_KEY, torch.int32, 1),
            RequestCacheInitInfo(HISTORY_INPUT_EMBS_KEY, torch.float32, 2),
        ]
        buffers = {
            HISTORY_INPUT_IDS_KEY: torch.empty((2, 1), dtype=torch.int32),
            HISTORY_INPUT_EMBS_KEY: torch.empty((2, 2)),
        }

        rc._copy_request_inputs(
            omni_flow_info={},
            session_id="s", rid="r", to_tensor_dict=buffers,
            from_offset=3, to_offset=0, length=2,
        )

        _, kwargs = rc.params_manager.history_calls[0]
        # MemoryManager interprets outer list entries as Cartesian dimensions.
        # Independent history fields therefore share one inner alternatives
        # list; [[ids], [embs]] would request the nonexistent tuple (ids, embs).
        self.assertEqual(
            kwargs["sub_names_list"],
            [[HISTORY_INPUT_IDS_KEY, HISTORY_INPUT_EMBS_KEY]],
        )
        self.assertEqual(set(kwargs["tensor_buffer"]), set(buffers))

    def test_copy_real_input_ids_accepts_python_list(self):
        rc = RequestCache.__new__(RequestCache)
        rc.params_manager = _Params()
        rc.input_cache_init_info_list = [
            RequestCacheInitInfo(HISTORY_INPUT_IDS_KEY, torch.int32, 1),
        ]
        destination = torch.empty((3, 1), dtype=torch.int32)

        rc._copy_request_inputs(
            omni_flow_info={"request_cache_input_tensors": {
                HISTORY_INPUT_IDS_KEY: [10, 11, 12],
            }},
            session_id="s", rid="r",
            to_tensor_dict={HISTORY_INPUT_IDS_KEY: destination},
            from_offset=0, to_offset=0, length=3,
        )

        self.assertEqual(destination.view(-1).tolist(), [10, 11, 12])

    def test_patch_rejects_non_full_tensor(self):
        rc = RequestCache.__new__(RequestCache)
        rc.params_manager = _Params()
        rc.input_keys = [HISTORY_INPUT_IDS_KEY]
        req = SimpleNamespace(
            rid="r",
            input_extra_infos={"omni_flow": {
                "session_id": "s", "prefix_len": 0, "extend_len": 4,
                "prefill_len": 4, "max_new_tokens": 1,
                "request_cache_input_tensors": {
                    HISTORY_INPUT_IDS_KEY: torch.tensor([12, 13], dtype=torch.int32),
                },
            }},
        )
        with self.assertRaisesRegex(ValueError, "must be a full tensor"):
            rc.patch_req_info(req)

    def test_prefill_only_writeback_skips_missing_model_outputs(self):
        rc = RequestCache.__new__(RequestCache)
        rc.output_keys = [HISTORY_INPUT_EMBS_KEY]
        output_ids = torch.tensor([0], dtype=torch.int64)

        returned_ids, returned_outputs = rc.write_to_request_cache(
            bs=1,
            prefix_lens=[3],
            extend_lens=[1],
            reqs=[SimpleNamespace()],
            output_ids=output_ids,
            output_tensor_dict=None,
        )

        self.assertIs(returned_ids, output_ids)
        self.assertIsNone(returned_outputs)

    def test_writeback_copies_only_configured_destination_keys(self):
        rc = RequestCache.__new__(RequestCache)
        rc.output_keys = [HISTORY_INPUT_EMBS_KEY]
        rc.attn_tp_size = 1
        rc.attn_tp_rank = 0
        rc.run_device = torch.device("cpu")
        embedding_buffer = torch.zeros((4, 2), dtype=torch.float32)
        req = SimpleNamespace(
            rid="r",
            is_chunked=0,
            input_extra_infos={"omni_flow": {
                "session_id": "s",
                "prefill_len": 3,
                "req_time": 1.0,
                "output_tensors": {
                    HISTORY_INPUT_EMBS_KEY: embedding_buffer,
                },
            }},
        )
        output_ids = torch.tensor([77], dtype=torch.int64)
        model_outputs = {
            HISTORY_INPUT_EMBS_KEY: torch.tensor([[1.5, 2.5]]),
            HISTORY_INPUT_HASH_IDS_KEY: torch.tensor([[77]], dtype=torch.int32),
        }

        returned_ids, returned_outputs = rc.write_to_request_cache(
            bs=1,
            prefix_lens=[3],
            extend_lens=[1],
            reqs=[req],
            output_ids=output_ids,
            output_tensor_dict=model_outputs,
        )

        self.assertIs(returned_ids, output_ids)
        self.assertIs(returned_outputs, model_outputs)
        torch.testing.assert_close(
            embedding_buffer[0], torch.tensor([1.5, 2.5])
        )

    def test_overlap_writeback_uses_the_pre_sample_sequence_boundary(self):
        rc = RequestCache.__new__(RequestCache)
        rc.output_keys = [HISTORY_INPUT_IDS_KEY, HISTORY_INPUT_EMBS_KEY]
        rc.attn_tp_size = 1
        rc.attn_tp_rank = 0
        rc.run_device = torch.device("cpu")
        ids_buffer = torch.full((1, 1), -1, dtype=torch.int32)
        embedding_buffer = torch.zeros((1, 2), dtype=torch.float32)
        req = SimpleNamespace(
            rid="r",
            is_chunked=1,
            input_extra_infos={"omni_flow": {
                "session_id": "s",
                "prefill_len": 3,
                "req_time": 1.0,
                "output_tensors": {
                    HISTORY_INPUT_IDS_KEY: ids_buffer,
                    HISTORY_INPUT_EMBS_KEY: embedding_buffer,
                },
            }},
        )
        # The result-queue snapshot keeps the pre-sample boundary even though
        # the live overlap batch has already advanced independently. The first
        # output therefore belongs to row zero of a one-row buffer.
        batch = SimpleNamespace(
            reqs=[req],
            seq_lens_cpu=torch.tensor([3]),
        )

        rc.write_to_request_cache_overlap(
            batch,
            torch.tensor([128062], dtype=torch.int64),
            {
                HISTORY_INPUT_EMBS_KEY: torch.tensor([[1.5, 2.5]]),
            },
        )

        torch.testing.assert_close(
            embedding_buffer[0], torch.tensor([1.5, 2.5])
        )
        self.assertEqual(ids_buffer.item(), 128062)

    def test_overlap_writeback_skips_intermediate_prefill_sample(self):
        rc = RequestCache.__new__(RequestCache)
        rc.output_keys = [HISTORY_INPUT_IDS_KEY]
        rc.attn_tp_size = 1
        rc.attn_tp_rank = 0
        rc.run_device = torch.device("cpu")
        ids_buffer = torch.full((2, 1), -1, dtype=torch.int32)
        req = SimpleNamespace(
            rid="r",
            is_chunked=1,
            input_extra_infos={"omni_flow": {
                "session_id": "s",
                "prefill_len": 10,
                "req_time": 1.0,
                "output_tensors": {HISTORY_INPUT_IDS_KEY: ids_buffer},
            }},
        )
        batch = SimpleNamespace(
            reqs=[req],
            seq_lens_cpu=torch.tensor([5]),
        )

        rc.write_to_request_cache_overlap(
            batch,
            torch.tensor([999], dtype=torch.int64),
            {},
        )

        self.assertEqual(ids_buffer.view(-1).tolist(), [-1, -1])

    def test_overlap_writeback_ignores_stale_chunk_counter_during_decode(self):
        rc = RequestCache.__new__(RequestCache)
        rc.output_keys = [HISTORY_INPUT_IDS_KEY]
        rc.attn_tp_size = 1
        rc.attn_tp_rank = 0
        rc.run_device = torch.device("cpu")
        ids_buffer = torch.full((2, 1), -1, dtype=torch.int32)
        req = SimpleNamespace(
            rid="r",
            is_chunked=1,
            input_extra_infos={"omni_flow": {
                "session_id": "s",
                "prefill_len": 10,
                "req_time": 1.0,
                "output_tensors": {HISTORY_INPUT_IDS_KEY: ids_buffer},
            }},
        )
        batch = SimpleNamespace(
            reqs=[req],
            seq_lens_cpu=torch.tensor([11]),
        )

        rc.write_to_request_cache_overlap(
            batch,
            torch.tensor([128062], dtype=torch.int64),
            {},
        )

        self.assertEqual(ids_buffer.view(-1).tolist(), [-1, 128062])

    def test_intermediate_prefill_keeps_later_batch_source_offset(self):
        rc = RequestCache.__new__(RequestCache)
        rc.output_keys = [HISTORY_INPUT_IDS_KEY]
        rc.attn_tp_size = 1
        rc.attn_tp_rank = 0
        rc.run_device = torch.device("cpu")
        first_buffer = torch.full((1, 1), -1, dtype=torch.int32)
        second_buffer = torch.full((1, 1), -1, dtype=torch.int32)

        def req(session_id, prefill_len, output_buffer):
            return SimpleNamespace(
                rid=session_id,
                is_chunked=1,
                input_extra_infos={"omni_flow": {
                    "session_id": session_id,
                    "prefill_len": prefill_len,
                    "req_time": 1.0,
                    "output_tensors": {
                        HISTORY_INPUT_IDS_KEY: output_buffer,
                    },
                }},
            )

        rc.write_to_request_cache_overlap(
            SimpleNamespace(
                reqs=[
                    req("intermediate", 10, first_buffer),
                    req("final", 7, second_buffer),
                ],
                seq_lens_cpu=torch.tensor([5, 7]),
            ),
            torch.tensor([999, 128062], dtype=torch.int64),
            {},
        )

        self.assertEqual(first_buffer.item(), -1)
        self.assertEqual(second_buffer.item(), 128062)

    def test_overlap_writeback_skips_a_finished_speculative_result(self):
        rc = RequestCache.__new__(RequestCache)
        rc.output_keys = [HISTORY_INPUT_EMBS_KEY]
        rc.attn_tp_size = 1
        rc.attn_tp_rank = 0
        rc.run_device = torch.device("cpu")
        embedding_buffer = torch.tensor([[4.0, 5.0]])
        req = SimpleNamespace(
            rid="finished",
            is_chunked=0,
            is_retracted=False,
            finished=lambda: True,
            input_extra_infos={"omni_flow": {
                "session_id": "s",
                "prefill_len": 3,
                "req_time": 1.0,
                "output_tensors": {
                    HISTORY_INPUT_EMBS_KEY: embedding_buffer,
                },
            }},
        )

        rc.write_to_request_cache_overlap(
            SimpleNamespace(
                reqs=[req],
                # A speculative decode has advanced beyond the one-row budget.
                seq_lens_cpu=torch.tensor([4]),
            ),
            torch.tensor([88], dtype=torch.int64),
            {HISTORY_INPUT_EMBS_KEY: torch.tensor([[8.0, 9.0]])},
        )

        torch.testing.assert_close(
            embedding_buffer, torch.tensor([[4.0, 5.0]])
        )

    def test_non_overlap_writeback_keeps_its_existing_finished_semantics(self):
        rc = RequestCache.__new__(RequestCache)
        rc.output_keys = [HISTORY_INPUT_EMBS_KEY]
        rc.attn_tp_size = 1
        rc.attn_tp_rank = 0
        rc.run_device = torch.device("cpu")
        embedding_buffer = torch.zeros((1, 2), dtype=torch.float32)
        req = SimpleNamespace(
            rid="direct",
            is_chunked=0,
            is_retracted=False,
            # Non-overlap sampling writes synchronously before the scheduler
            # applies the terminal result. The generic method must therefore
            # preserve its original behavior even if a synthetic caller hands
            # it an already-finished request.
            finished=lambda: True,
            input_extra_infos={"omni_flow": {
                "session_id": "s",
                "prefill_len": 3,
                "req_time": 1.0,
                "output_tensors": {
                    HISTORY_INPUT_EMBS_KEY: embedding_buffer,
                },
            }},
        )

        rc.write_to_request_cache(
            1,
            [3],
            [1],
            [req],
            torch.tensor([77], dtype=torch.int64),
            {HISTORY_INPUT_EMBS_KEY: torch.tensor([[1.5, 2.5]])},
        )

        torch.testing.assert_close(
            embedding_buffer[0], torch.tensor([1.5, 2.5])
        )

    def test_overlap_writeback_skips_a_retracted_result(self):
        req = SimpleNamespace(is_retracted=True, finished=lambda: False)
        self.assertTrue(RequestCache._is_inactive_overlap_request(req))

    def test_overlap_writeback_keeps_source_offsets_in_a_mixed_batch(self):
        rc = RequestCache.__new__(RequestCache)
        rc.output_keys = [HISTORY_INPUT_EMBS_KEY]
        rc.attn_tp_size = 1
        rc.attn_tp_rank = 0
        rc.run_device = torch.device("cpu")
        finished_buffer = torch.tensor([[4.0, 5.0]])
        active_buffer = torch.zeros((2, 2), dtype=torch.float32)

        def make_req(rid, buffer, is_finished):
            return SimpleNamespace(
                rid=rid,
                is_chunked=0,
                is_retracted=False,
                finished=lambda: is_finished,
                input_extra_infos={"omni_flow": {
                    "session_id": rid,
                    "prefill_len": 3,
                    "req_time": 1.0,
                    "output_tensors": {
                        HISTORY_INPUT_EMBS_KEY: buffer,
                    },
                }},
            )

        rc.write_to_request_cache_overlap(
            SimpleNamespace(
                reqs=[
                    make_req("finished", finished_buffer, True),
                    make_req("active", active_buffer, False),
                ],
                seq_lens_cpu=torch.tensor([4, 4]),
            ),
            torch.tensor([88, 99], dtype=torch.int64),
            {
                HISTORY_INPUT_EMBS_KEY: torch.tensor(
                    [[8.0, 9.0], [1.5, 2.5]]
                )
            },
        )

        torch.testing.assert_close(
            finished_buffer, torch.tensor([[4.0, 5.0]])
        )
        torch.testing.assert_close(
            active_buffer[1], torch.tensor([1.5, 2.5])
        )

    def test_decode_allows_input_only_embedding_buffer(self):
        rc = RequestCache.__new__(RequestCache)
        rc.input_keys = [HISTORY_INPUT_EMBS_KEY]
        rc.run_device = torch.device("cpu")
        rc.input_tensor_specs = (
            FeedbackTensorSpec(HISTORY_INPUT_EMBS_KEY, torch.float32, 2),
            FeedbackTensorSpec(
                MULTIMODAL_FILL_MASK_KEY, torch.bool, 1, fill_value=False
            ),
        )
        rc.model = SimpleNamespace()
        rc.multimodal_pad_token_ids = (134,)
        rc.attn_tp_size = 1
        rc.attn_tp_rank = 0
        req = SimpleNamespace(
            rid="r",
            input_extra_infos={"omni_flow": {
                "session_id": "s",
                "prefill_len": 3,
                "output_tensors": {},
            }},
        )
        batch = SimpleNamespace()

        result = rc.read_from_request_cache(
            batch,
            bs=1,
            prefix_lens=[3],
            extend_lens=[1],
            reqs=[req],
        )

        self.assertIn(HISTORY_INPUT_EMBS_KEY, result)
        self.assertFalse(result["multimodal_fill_mask"].view(-1)[0].item())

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
            input_ids=torch.tensor([-1]),
            forward_mode=SimpleNamespace(is_decode=lambda: True),
        )

        result = RequestCache.prepare_request_cache_inputs(rc, batch)

        self.assertFalse(result[MULTIMODAL_FILL_MASK_KEY].any())

    def test_overlap_prefill_keeps_engine_input_ids(self):
        tmp = SimpleNamespace(
            request_cache_input={
                HISTORY_INPUT_IDS_KEY: torch.tensor([[101], [202]], dtype=torch.int32)
            }
        )
        rc = SimpleNamespace(
            init_new_for_preprocess=lambda batch: tmp,
            read_from_request_cache_wrapper=lambda batch: None,
        )
        worker_batch = SimpleNamespace(
            input_ids=torch.tensor([7, 8], dtype=torch.int64)
        )

        RequestCache.read_from_request_cache_overlap(rc, worker_batch)

        self.assertEqual(worker_batch.input_ids.tolist(), [7, 8])
        self.assertIs(worker_batch.request_cache_input, tmp.request_cache_input)

    def test_overlap_sample_does_not_store_req_owned_feedback_views(self):
        rc = RequestCache.__new__(RequestCache)
        rc.output_keys = []
        rc.output_cache_init_info_list = []
        req = SimpleNamespace()
        batch = SimpleNamespace(reqs=[req])
        original = torch.empty((1, 3), device="meta")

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
        rc.output_keys = [HISTORY_INPUT_HASH_IDS_KEY]
        rc.output_cache_init_info_list = [
            RequestCacheInitInfo(HISTORY_INPUT_HASH_IDS_KEY, torch.int32, 1)
        ]
        rc.cache_info_map = {
            HISTORY_INPUT_HASH_IDS_KEY: rc.output_cache_init_info_list[0]
        }
        rc.run_device = torch.device("cpu")
        outputs = {HISTORY_INPUT_HASH_IDS_KEY: torch.tensor([999, 999])}

        rc._validate_sample_output_tensors(
            outputs, 2, torch.tensor([7, 8], dtype=torch.int64)
        )

        value = outputs[HISTORY_INPUT_HASH_IDS_KEY]
        self.assertEqual(value.dtype, torch.int32)
        self.assertEqual(value.tolist(), [[999], [999]])

    def test_missing_text_hash_uses_native_sampled_token(self):
        rc = RequestCache.__new__(RequestCache)
        rc.output_keys = [HISTORY_INPUT_HASH_IDS_KEY]
        info = RequestCacheInitInfo(HISTORY_INPUT_HASH_IDS_KEY, torch.int32, 1)
        rc.output_cache_init_info_list = [info]
        rc.cache_info_map = {HISTORY_INPUT_HASH_IDS_KEY: info}
        rc.run_device = torch.device("cpu")
        outputs = {}

        rc._validate_sample_output_tensors(
            outputs, 1, torch.tensor([7], dtype=torch.int64)
        )

        self.assertEqual(
            outputs[HISTORY_INPUT_HASH_IDS_KEY].tolist(), [[7]]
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
        rc = RequestCache.__new__(RequestCache)
        rc.params_manager = _Params()
        rc.input_keys = [HISTORY_INPUT_IDS_KEY]
        rc.input_cache_init_info_list = [
            RequestCacheInitInfo(HISTORY_INPUT_IDS_KEY, torch.int32, 1),
        ]
        rc.run_device = torch.device("cpu")
        rc.input_tensor_specs = (
            FeedbackTensorSpec(HISTORY_INPUT_IDS_KEY, torch.int32, 1),
        )
        rc.model = SimpleNamespace()
        rc.multimodal_pad_token_ids = ()
        rc.attn_tp_size = 1
        rc.attn_tp_rank = 0
        req = SimpleNamespace(
            rid="r",
            input_extra_infos={"omni_flow": {
                "session_id": "s",
                "prefill_len": 3,
                "output_tensors": {},
                "request_cache_input_tensors": {
                    HISTORY_INPUT_IDS_KEY: torch.tensor([11, 12, 13]),
                },
            }},
        )
        batch = SimpleNamespace(input_ids=torch.tensor([101, 102, 103]))

        result = rc.read_from_request_cache(
            batch,
            bs=1,
            prefix_lens=[0],
            extend_lens=[3],
            reqs=[req],
        )

        self.assertEqual(batch.input_ids.tolist(), [101, 102, 103])
        self.assertEqual(
            result[HISTORY_INPUT_IDS_KEY].view(-1).tolist(), [11, 12, 13]
        )

    def test_prefill_mask_is_derived_from_direct_input_ids(self):
        rc = RequestCache.__new__(RequestCache)
        rc.params_manager = _Params()
        rc.multimodal_pad_token_ids = (134,)
        mask = torch.zeros((4, 1), dtype=torch.bool)
        direct_ids = torch.tensor([99, 134, 134, 100], dtype=torch.int32)

        filled = rc._fill_multimodal_mask_from_history(
            omni_flow_info={"request_cache_input_tensors": {
                HISTORY_INPUT_IDS_KEY: direct_ids,
            }},
            session_id="s",
            rid="r",
            buffers={MULTIMODAL_FILL_MASK_KEY: mask},
            history_offset=0,
            buffer_offset=0,
            length=4,
        )

        self.assertTrue(filled)
        self.assertEqual(mask.view(-1).tolist(), [False, True, True, False])
        self.assertEqual(rc.params_manager.history_calls, [])


if __name__ == "__main__":
    unittest.main()
