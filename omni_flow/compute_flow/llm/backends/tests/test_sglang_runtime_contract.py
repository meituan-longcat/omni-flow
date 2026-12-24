import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from unittest import mock

from omni_flow.compute_flow.llm import llm_backend as sglang_backend
from omni_flow.compute_flow.llm.backends.sglang import runtime as sglang_runtime
_SGLANG_BOOTSTRAP = sglang_runtime.bootstrap_bundled_sglang(
    "omni_flow.compute_flow.llm.backends.sglang.request_cache",
)
from omni_flow.compute_flow.llm.backends.sglang import runtime_contract as sglang_runtime_contract
from omni_flow.compute_flow.llm.backends.sglang.initialization import apply_replica_dist_init_addr
from omni_flow.compute_flow.llm.backends.sglang.initialization import (
    refresh_single_node_dist_init_addr,
)
from sglang.srt.entrypoints.engine import Engine
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.scheduler_pp_mixin import (
    PPBatchMetadata,
    SchedulerPPMixin,
)
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.integration.auxiliary_outputs import (
    _collect_compact_prefill_hidden_state,
    _has_active_compact_hidden_state_transport,
    _validate_compact_prefill_hidden_state_layout,
)
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor import model_runner as model_runner_module
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.server_args import ServerArgs


@contextmanager
def _rendezvous_port_block(count=1, *, occupied_offset=None):
    """Establish the complete port-block precondition for real socket tests."""
    import socket
    for _ in range(64):
        with ExitStack() as cleanup:
            sockets = []
            try:
                first = cleanup.enter_context(socket.socket())
                first.bind(("", 0))
                port = first.getsockname()[1]
                sockets.append(first)
                if port + count > 65536:
                    continue
                for offset in range(1, count):
                    probe = cleanup.enter_context(socket.socket())
                    probe.bind(("", port + offset))
                    sockets.append(probe)
            except OSError:
                continue
            for offset, probe in enumerate(sockets):
                if offset != occupied_offset:
                    probe.close()
            # Keep tested-code failures outside the fixture retry boundary.
            yield port
            return
    raise RuntimeError("unable to reserve a test rendezvous port block")


class TestSglangRuntimeContract(unittest.TestCase):
    def test_startup_resource_plans_use_engine_dp_labels_with_local_admission(self):
        class PlannedCheckpoint(Exception):
            pass

        def empty_steps(*args, **kwargs):
            yield from ()

        for engine_dp, rank in ((1, 0), (2, 0), (2, 1)):
            for history in (False, True):
                with self.subTest(engine_dp=engine_dp, rank=rank, history=history):
                    expected = rank if engine_dp > 1 else None
                    selected = []

                    def participants(actual):
                        self.assertEqual(actual, expected)
                        selected.append(actual)
                        return (rank,)

                    def checkpoint(actual):
                        self.assertEqual(actual, expected)
                        raise PlannedCheckpoint

                    backend = object.__new__(sglang_backend.LlmBackend)
                    backend.dp_size = 1
                    backend._local_dp_routes = (rank,)
                    backend._has_kv_cache, backend._has_history_info = True, history
                    backend._state_checkpoint_storage = {}
                    backend.config = {}
                    backend.memory_manager = SimpleNamespace(_native_client=SimpleNamespace(sequence=lambda _: None))
                    backend._engine_adapter = SimpleNamespace(data_parallel_size=engine_dp,
                        kv_replica_participants=participants, native_resource_policy=lambda _: {},
                        checkpoint_terminal_slots=1, checkpoint_output_plan=checkpoint)
                    provider = SimpleNamespace(_ensure_kv_steps=empty_steps,
                        _history_native_steps=empty_steps,
                        _request_kv_config=lambda _: dict(kv={}, kv_page_size=128),
                        resource_layouts_for_replica=lambda _: [])
                    with mock.patch.object(sglang_backend, 'sequence_io', return_value=SimpleNamespace(provider=provider)):
                        with self.assertRaises(PlannedCheckpoint):
                            backend._install_native_generate()
                    self.assertTrue(selected)

    def test_request_dp_mapping_rejects_nonserving_nodes_and_maps_remote_dp(self):
        backend = object.__new__(sglang_backend.LlmBackend)
        backend._engine_adapter = SimpleNamespace(data_parallel_size=2)
        backend._local_dp_routes = (1,)
        for local_rank in (0, None):
            self.assertEqual(backend._request_global_dp_rank(
                SimpleNamespace(dp_room=local_rank)), 1)
        for local_rank in (1, -1, True, "0"):
            with self.assertRaisesRegex(ValueError, "not served"):
                backend._request_global_dp_rank(SimpleNamespace(dp_room=local_rank))
        backend._local_dp_routes = ()
        backend._engine_adapter.data_parallel_size = 1
        with self.assertRaisesRegex(ValueError, "not served"):
            backend._request_global_dp_rank(SimpleNamespace(dp_room=0))
        backend._local_dp_routes = (0,)
        self.assertIsNone(backend._request_global_dp_rank(SimpleNamespace(dp_room=0)))

    def test_custom_tensor_and_numpy_outputs_share_prepared_buffers(self):
        import numpy as np
        import torch

        for value in (torch.arange(6, dtype=torch.float32).reshape(2, 3),
                      np.arange(6, dtype=np.float32).reshape(2, 3)):
            request = SimpleNamespace(customized_info=None, output_ids=[1, 2], finished_len=None)
            output = SimpleNamespace(customized_info={"features": value})
            for index in range(2):
                SchedulerBatchResultProcessor._maybe_collect_customized_info(None, index, request, output)
            collected = [torch.as_tensor(item) for item in request.customized_info["features"]]
            torch.testing.assert_close(torch.stack(collected), torch.arange(6.).reshape(2, 3))
            # Native prepared requests skip Python postprocessor collection.
            native_req = SimpleNamespace(customized_info=None, output_ids=[1], finished_len=None,
                native_prepared_request=object())
            SchedulerBatchResultProcessor._maybe_collect_customized_info(None, 0, native_req, output)
            self.assertIsNone(native_req.customized_info)

    def test_optional_routed_experts_use_only_declared_prepared_buffers(self):
        import torch
        import sglang.srt.managers.scheduler_components.batch_result_processor as module
        request = SimpleNamespace(rid="r0", return_routed_experts=False, routed_experts=None,
            kv=SimpleNamespace(req_pool_idx=0), seqlen=4, cached_tokens=0,
            origin_input_ids=[1, 2, 3, 4], output_ids_through_stop=[], routed_experts_start_len=0)
        scheduler = SimpleNamespace(req_to_token_pool=None)
        capturer = mock.Mock()
        capturer.has_host_cache = True
        capturer.get_topk.return_value = None
        with mock.patch.object(module, "get_global_experts_capturer", return_value=capturer):
            SchedulerBatchResultProcessor._maybe_collect_routed_experts(scheduler, request)
            self.assertIsNone(request.routed_experts)
            request.return_routed_experts = True
            values = torch.arange(12, dtype=torch.int32).reshape(3, 2, 2)
            capturer.get_topk.return_value = values
            SchedulerBatchResultProcessor._maybe_collect_routed_experts(scheduler, request)
            torch.testing.assert_close(request.routed_experts, values)
            native_req = SimpleNamespace(rid="r1", return_routed_experts=True, routed_experts=None,
                native_prepared_request=object())
            SchedulerBatchResultProcessor._maybe_collect_routed_experts(scheduler, native_req)
            self.assertIsNone(native_req.routed_experts)

    # Optional-output alignment now runs against the real .21 accumulator in
    # test_migration_auxiliary_outputs.TestPreparedOutputs.test_stream_payload_aligns_optional_fields_and_preserves_compact_chunks.

    def test_cfg_prefill_capacity_boundary_retains_only_complete_groups(self):
        from sglang.srt.integration.request_groups import admission_units

        def req(key):
            return SimpleNamespace(get_group_specs=lambda: (key, 2), priority=0)
        complete = [req(("call", "image-0")), req(("call", "image-0"))]
        incomplete = req(("call", "image-1"))
        units, invalid = admission_units([*complete, incomplete])
        self.assertEqual(units, [tuple(complete)])
        self.assertEqual(invalid, {})

    def test_cfg_terminal_state_propagates_to_unfinished_sibling(self):
        finish_reason = object()

        class _Req:
            def __init__(self, finished_reason=None):
                self.finished_reason = finished_reason
                self.to_finish = None

            def get_group_specs(self):
                return "image-0", 2

            def finished(self):
                return self.finished_reason is not None

        finished = _Req(finish_reason)
        sibling = _Req()

        from sglang.srt.integration.request_groups import propagate_group_finish
        for req in (finished, sibling):
            req.output_ids = []
            req.finished_len = None
            req.grammar = None
        propagate_group_finish([finished, sibling])
        self.assertIs(sibling.finished_reason, finish_reason)

    def test_decode_retraction_keeps_cfg_siblings_together(self):
        class _Req:
            def __init__(self, name=None):
                self.name = name
                self.beam_group = None
                self.output_ids = []
                self.origin_input_ids = [1]
                self.sampling_params = SimpleNamespace(max_new_tokens=8)

            def get_group_specs(self):
                return (self.name, 2) if self.name is not None else (None, None)

        singleton = _Req()
        siblings = [_Req("image-0"), _Req("image-0")]
        released = []
        batch = SimpleNamespace(
            reqs=[singleton, *siblings],
            check_decode_mem=lambda selected_indices=None: True,
            release_req=lambda idx, _remaining, _retirer=None: (released.append(idx) or True),
            _get_decode_retraction_order=lambda reqs: list(range(len(reqs))),
            filter_batch=mock.Mock(),
        )

        from sglang.srt.managers import schedule_batch as sb_mod
        with mock.patch.object(
            sb_mod,
            "get_disagg",
            return_value=SimpleNamespace(
                disaggregation_decode_retraction_backup="none",
                disaggregation_mode="null",
            ),
        ):
            retracted, _ratio, aborted = ScheduleBatch.retract_decode(batch, request_retirer=None)

        self.assertEqual(retracted, list(reversed(siblings)))
        self.assertEqual(released, [2, 1])
        batch.filter_batch.assert_called_once_with(keep_indices=[0])
        self.assertEqual(aborted, [])

    def test_extend_filter_keeps_cfg_request_and_flattened_token_fields_aligned(self):
        torch = __import__("torch")
        batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_extend=lambda: True),
            device=torch.device("cpu"),
            reqs=[object(), object(), object()],
            prefix_lens=[5, 6, 7],
            extend_lens=[2, 3, 1],
            extend_num_tokens=6,
            extend_logprob_start_lens=[1, 1, 0],
            input_ids=torch.tensor([10, 11, 20, 21, 22, 30]),
            out_cache_loc=torch.tensor([40, 41, 50, 51, 52, 60]),
            input_embeds=torch.arange(12).reshape(6, 2),
            token_type_ids=torch.tensor([1, 1, 2, 2, 2, 3]),
            extend_input_logprob_token_ids=torch.tensor([100, 101, 102, 103]),
            dimensions=[128, 256, 512],
        )

        ScheduleBatch._filter_extend_fields(
            batch, [0, 2], torch.tensor([0, 2])
        )

        self.assertEqual(batch.prefix_lens, [5, 7])
        self.assertEqual(batch.extend_lens, [2, 1])
        self.assertEqual(batch.extend_num_tokens, 3)
        self.assertEqual(batch.extend_logprob_start_lens, [1, 0])
        self.assertEqual(batch.input_ids.tolist(), [10, 11, 30])
        self.assertEqual(batch.out_cache_loc.tolist(), [40, 41, 60])
        self.assertEqual(batch.input_embeds.tolist(), [[0, 1], [2, 3], [10, 11]])
        self.assertEqual(batch.token_type_ids.tolist(), [1, 1, 3])
        self.assertEqual(batch.extend_input_logprob_token_ids.tolist(), [100, 103])
        self.assertEqual(batch.dimensions, [128, 512])

    def test_sampling_hook_state_is_owned_by_each_request(self):
        from array import array
        from sglang.srt.managers.schedule_batch import Req
        from sglang.srt.sampling.sampling_params import SamplingParams
        metadata = {"shared": {"value": 1}}
        requests = [Req(str(i), "", array("q", [1]), SamplingParams(),
                        input_extra_infos=metadata) for i in range(2)]
        requests[0].state_info_dict["hook"] = {"step": 3}
        self.assertEqual(requests[1].state_info_dict, {})
        self.assertEqual(metadata, {"shared": {"value": 1}})

    def test_extend_filter_cuda_batch_with_host_logprob_ids(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest("requires CUDA batch with CPU logprob staging")
        for logprob_device in ("cpu", "cuda"):
            for selected, expected in (([2, 0], [103, 100]), ([], [])):
                with self.subTest(device=logprob_device, selected=selected):
                    batch = SimpleNamespace(
                        forward_mode=SimpleNamespace(is_extend=lambda: True),
                        device=torch.device("cuda"),
                        reqs=[object(), object(), object()],
                        prefix_lens=[5, 6, 7], extend_lens=[2, 3, 1],
                        extend_num_tokens=6, extend_logprob_start_lens=[1, 1, 0],
                        input_ids=torch.tensor([10, 11, 20, 21, 22, 30], device="cuda"),
                        extend_input_logprob_token_ids=torch.tensor(
                            [100, 101, 102, 103], device=logprob_device),
                    )
                    ScheduleBatch._filter_extend_fields(
                        batch, selected, torch.tensor(selected, device="cuda", dtype=torch.int64))
                    self.assertEqual(batch.extend_input_logprob_token_ids.tolist(), expected)
                    self.assertEqual(batch.extend_input_logprob_token_ids.device.type, logprob_device)
                    self.assertEqual(batch.input_ids.tolist(), [30, 10, 11] if selected else [])

    def test_extend_filter_ignores_merged_transition_metadata(self):
        torch = __import__("torch")
        batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_extend=lambda: True),
            device=torch.device("cpu"),
            reqs=[object(), object(), object()],
            # Only the most recently completed EXTEND sub-batch retains these
            # fields after it has been merged into the running batch.
            prefix_lens=[5],
            extend_lens=[2],
            extend_num_tokens=2,
        )

        ScheduleBatch._filter_extend_fields(
            batch, [0, 2], torch.tensor([0, 2])
        )

        self.assertEqual(batch.prefix_lens, [5])
        self.assertEqual(batch.extend_lens, [2])
        self.assertEqual(batch.extend_num_tokens, 2)

    def test_encoder_filter_keeps_request_and_cache_location_metadata_aligned(self):
        torch = __import__("torch")
        batch = SimpleNamespace(
            device=torch.device("cpu"),
            encoder_lens=torch.tensor([2, 3, 1]),
            encoder_lens_cpu=[2, 3, 1],
            encoder_cached=[False, True, False],
            # Only uncached encoder rows have output cache locations.
            encoder_out_cache_loc=torch.tensor([10, 11, 30]),
        )

        ScheduleBatch._filter_encoder_decoder_fields(
            batch, [1, 2], torch.tensor([1, 2])
        )

        self.assertEqual(batch.encoder_lens.tolist(), [3, 1])
        self.assertEqual(batch.encoder_lens_cpu, [3, 1])
        self.assertEqual(batch.encoder_cached, [True, False])
        self.assertEqual(batch.encoder_out_cache_loc.tolist(), [30])

    def test_encoder_merge_keeps_cache_status_aligned_for_followup_filter(self):
        torch = __import__("torch")

        def make_batch(lens, cached):
            reqs = [SimpleNamespace(finished=lambda: False) for _ in lens]
            sampling_info = SimpleNamespace(merge_batch=lambda other: None)
            return SimpleNamespace(
                model_config=SimpleNamespace(is_encoder_decoder=True),
                beam_tail=None,
                maybe_wait_verify_done=lambda: None,
                sampling_info=sampling_info,
                encoder_lens=torch.tensor(lens),
                encoder_lens_cpu=list(lens),
                encoder_cached=list(cached),
                req_pool_indices=torch.arange(len(lens)),
                req_pool_indices_cpu=torch.arange(len(lens)),
                input_ids=None,
                return_hidden_states_mode=__import__("sglang.srt.model_executor.forward_batch_info", fromlist=["CaptureHiddenMode"]).CaptureHiddenMode.NULL,
                seq_lens=torch.tensor(lens),
                seq_lens_cpu=torch.tensor(lens),
                orig_seq_lens=torch.tensor(lens),
                out_cache_loc=None,
                seq_lens_sum=sum(lens),
                output_ids=None,
                mamba_track_indices=None,
                mamba_track_mask=None,
                mamba_track_seqlens=None,
                return_logprob=False,
                top_logprobs_nums=None,
                token_ids_logprobs=None,
                reqs=reqs,
                multimodal_inputs=None,
                has_stream=False,
                has_grammar=False,
                return_hidden_states=False,
                is_prefill_only=False,
                spec_info=None,
            )

        running = make_batch([2, 3], [True, True])
        completed_prefill = make_batch([4, 5], [False, False])

        ScheduleBatch.merge_batch(running, completed_prefill)

        self.assertEqual(running.encoder_lens_cpu, [2, 3, 4, 5])
        # The appended prefill has completed its forward, so its stale False
        # flags must become True at the transition into the running batch.
        self.assertEqual(running.encoder_cached, [True, True, True, True])
        # This is the production crash sequence: filtering the merged running
        # batch previously indexed a two-element cache list with index 2.
        running.device = torch.device("cpu")
        running.encoder_out_cache_loc = torch.tensor([], dtype=torch.int64)
        ScheduleBatch._filter_encoder_decoder_fields(
            running, [0, 2], torch.tensor([0, 2])
        )
        self.assertEqual(running.encoder_lens_cpu, [2, 4])
        self.assertEqual(running.encoder_cached, [True, True])

    def test_kv_only_runner_finishes_request_cache_forward(self):
        from sglang.srt.integration.request_runtime import request_forward_lifecycle
        driver = mock.Mock(forward=mock.Mock(side_effect=lambda b, a, kw: b))
        cache = SimpleNamespace(_native_numerical_driver=driver)
        runner = SimpleNamespace(request_cache=cache, server_args=SimpleNamespace(enable_omni_kv_cache=True),
            _maybe_execute_deferred_mamba_cow_and_clear=mock.Mock())
        batch = SimpleNamespace(forward_mode=SimpleNamespace(is_idle=lambda: False))
        wrapped = request_forward_lifecycle(lambda runner, value: value)
        self.assertIs(wrapped(runner, batch), batch)
        driver.forward.assert_called_once_with(batch, (), {})

    def test_failed_forward_records_inputs_without_publishing(self):
        from sglang.srt.integration.request_runtime import request_forward_lifecycle
        driver = mock.Mock(forward=mock.Mock(side_effect=RuntimeError("forward failed")))
        cache = SimpleNamespace(_native_numerical_driver=driver)
        runner = SimpleNamespace(request_cache=cache, server_args=SimpleNamespace(enable_omni_kv_cache=True),
            _maybe_execute_deferred_mamba_cow_and_clear=mock.Mock())
        batch = SimpleNamespace(forward_mode=SimpleNamespace(is_idle=lambda: False))
        wrapped = request_forward_lifecycle(mock.Mock(side_effect=RuntimeError("forward failed")))
        with self.assertRaisesRegex(RuntimeError, "forward failed"):
            wrapped(runner, batch)
        driver.forward.assert_called_once_with(batch, (), {})

    def test_failed_model_sample_records_input_stream(self):
        from sglang.srt.integration.request_runtime import sample_generation
        cache = mock.Mock()
        runner = SimpleNamespace(request_cache=cache, sample=mock.Mock(), model=SimpleNamespace(
            sample=mock.Mock(side_effect=RuntimeError("sample failed"))))
        batch = object()
        with self.assertRaisesRegex(RuntimeError, "original numerical invocation"):
            sample_generation(runner, object(), batch)

    def test_last_hidden_state_without_compact_consumer_is_not_full_layout(self):
        """Ordinary requests may carry LAST state for model-internal use."""

        tagged_but_not_returned = SimpleNamespace(
            input_extra_infos={"_omni_compact_hidden_state_transport": True},
            return_hidden_states=False,
        )
        native = SimpleNamespace(input_extra_infos={}, return_hidden_states=False)
        self.assertFalse(
            _has_active_compact_hidden_state_transport(
                (tagged_but_not_returned, native)
            )
        )

        tagged_but_not_returned.return_hidden_states = True
        self.assertTrue(
            _has_active_compact_hidden_state_transport(
                (tagged_but_not_returned, native)
            )
        )

    def test_overlap_hidden_state_collection_uses_immutable_extend_lengths(self):
        first = SimpleNamespace(
            input_extra_infos={"_omni_compact_hidden_state_transport": True},
            return_hidden_states=True,
            hidden_states=[],
            native_prepared_request=object(),
            # Simulate the scheduler already advancing this live request while
            # the preceding batch result is waiting for CPU output processing.
            extend_input_len=99,
        )
        second = SimpleNamespace(
            input_extra_infos={"_omni_compact_hidden_state_transport": True},
            return_hidden_states=True,
            hidden_states=[],
            native_prepared_request=object(),
            extend_input_len=77,
        )
        output = __import__("torch").arange(12).reshape(6, 2)

        offset = _collect_compact_prefill_hidden_state(first, output, 0, 3)
        offset = _collect_compact_prefill_hidden_state(second, output, offset, 2)

        self.assertEqual(offset, 5)
        unbound = SimpleNamespace(
            input_extra_infos={"_omni_compact_hidden_state_transport": True},
            return_hidden_states=True,
            hidden_states=[],
            extend_input_len=3,
        )
        with self.assertRaisesRegex(RuntimeError, "native numerical output binding"):
            _collect_compact_prefill_hidden_state(unbound, output, 0, 3)

    def test_compact_overlap_hidden_state_rejects_missing_length_snapshot(self):
        request = SimpleNamespace(
            input_extra_infos={"_omni_compact_hidden_state_transport": True},
            return_hidden_states=True,
            hidden_states=[],
            extend_input_len=4,
        )

        with self.assertRaisesRegex(RuntimeError, "immutable.*length snapshot"):
            _collect_compact_prefill_hidden_state(
                request, __import__("torch").zeros(4, 2), 0, None
            )

    def test_compact_hidden_state_rejects_missing_or_truncated_tensor(self):
        """Reject corrupt compact output while its batch boundary is known.

        A missing FULL capture used to produce an empty response, while an
        oversized immutable length was silently truncated by tensor slicing.
        Deferring either error loses the offending batch and can make a later
        bridge-shape failure look unrelated to SGLang output processing.
        """

        request = SimpleNamespace(
            input_extra_infos={"_omni_compact_hidden_state_transport": True},
            return_hidden_states=True,
            hidden_states=[],
            extend_input_len=3,
        )
        torch = __import__("torch")

        with self.assertRaisesRegex(RuntimeError, "no hidden-state tensor"):
            _collect_compact_prefill_hidden_state(request, None, 0, 3)
        with self.assertRaisesRegex(RuntimeError, "shorter.*extend-length"):
            _collect_compact_prefill_hidden_state(
                request, torch.zeros(2, 4), 0, 3
            )
        with self.assertRaisesRegex(RuntimeError, "non-negative"):
            _collect_compact_prefill_hidden_state(
                request, torch.zeros(2, 4), 0, -1
            )

        self.assertEqual(request.hidden_states, [])

    def test_compact_hidden_state_supports_uniform_padded_batch_layout(self):
        """The collector skips static padding using the validated row stride."""

        compact = SimpleNamespace(
            input_extra_infos={"_omni_compact_hidden_state_transport": True},
            return_hidden_states=True,
        )
        native = SimpleNamespace(
            input_extra_infos={},
            return_hidden_states=False,
        )
        torch = __import__("torch")

        # Two logical lengths (3, 2) occupy eight physical rows when a static
        # CUDA graph pads each request block to a stride of four. The second
        # request must start at row four rather than consume row-three padding.
        padded = torch.arange(8).reshape(8, 1)
        stride = _validate_compact_prefill_hidden_state_layout(
            (compact, native), padded, (3, 2)
        )
        self.assertEqual(stride, 4)
        second = SimpleNamespace(
            input_extra_infos={
                "_omni_compact_hidden_state_transport": True
            },
            return_hidden_states=True,
            hidden_states=[],
            native_prepared_request=object(),
            extend_input_len=2,
        )
        offset = _collect_compact_prefill_hidden_state(
            second,
            padded,
            4,
            2,
            row_stride=stride,
        )
        self.assertEqual(offset, 8)

        self.assertIsNone(
            _validate_compact_prefill_hidden_state_layout(
                (compact, native), torch.zeros(5, 4), (3, 2)
            )
        )

    def test_pp_hidden_only_output_transports_tensor_and_lengths(self):
        """Last and first PP ranks preserve the compact split contract."""

        torch = __import__("torch")
        hidden = torch.arange(20).reshape(5, 4)
        next_tokens = torch.tensor([7, 8])
        result = GenerationBatchResult(
            logits_output=LogitsProcessorOutput(
                next_token_logits=None,
                hidden_states=hidden,
            ),
            next_token_ids=next_tokens,
            extend_input_len_per_req=[3, 2],
        )
        batch = SimpleNamespace(
            return_logprob=False,
            return_hidden_states=True,
            output_ids=None,
            reqs=[SimpleNamespace(rid="a"), SimpleNamespace(rid="b")],
        )

        scheduler = object.__new__(SchedulerPPMixin)
        scheduler.pp_group = SimpleNamespace(is_first_rank=False)
        scheduler.future_map = mock.Mock()
        batch.spec_algorithm = SimpleNamespace(is_dspark=lambda: False, is_dflash=lambda: False)
        batch.req_pool_indices = __import__("torch").tensor([0, 1])
        payload = scheduler._pp_prepare_tensor_dict(result, batch)
        self.assertIs(payload["hidden_states"], hidden)
        self.assertEqual(payload["extend_input_len_per_req"], [3, 2])

        received = SchedulerPPMixin._pp_prep_batch_result(
            scheduler,
            batch,
            PPBatchMetadata(can_run_cuda_graph=False),
            PPProxyTensors(payload),
        )
        self.assertIs(received.logits_output.hidden_states, hidden)
        self.assertEqual(received.extend_input_len_per_req, [3, 2])
        self.assertTrue(torch.equal(received.next_token_ids, next_tokens))
        scheduler.future_map.stash.assert_called_once()
        self.assertTrue(torch.equal(scheduler.future_map.stash.call_args.args[1].bonus_tokens, next_tokens))

    def test_pp_logprob_output_reattaches_transported_hidden_tensor(self):
        """Hidden transport composes with the existing PP logprob envelope."""

        torch = __import__("torch")
        hidden = torch.arange(12).reshape(3, 4)
        logits = LogitsProcessorOutput(next_token_logits=None)
        batch = SimpleNamespace(
            return_logprob=True,
            return_hidden_states=True,
            output_ids=None,
            reqs=[SimpleNamespace(rid="a")],
        )
        payload = PPProxyTensors({
            "next_token_ids": torch.tensor([9]),
            "hidden_states": hidden,
            "extend_input_len_per_req": [3],
        })

        scheduler = object.__new__(SchedulerPPMixin)
        scheduler.pp_group = SimpleNamespace(is_first_rank=False)
        scheduler.future_map = mock.Mock()
        batch.spec_algorithm = SimpleNamespace(is_dspark=lambda: False, is_dflash=lambda: False)
        batch.req_pool_indices = torch.tensor([0])
        with mock.patch(
            "sglang.srt.managers.scheduler_pp_mixin."
            "get_logprob_from_pp_outputs",
            return_value=(logits, [3], [0]),
        ):
            received = SchedulerPPMixin._pp_prep_batch_result(
                scheduler,
                batch,
                PPBatchMetadata(can_run_cuda_graph=True),
                payload,
            )

        self.assertIs(received.logits_output, logits)
        self.assertIs(received.logits_output.hidden_states, hidden)
        self.assertEqual(received.extend_input_len_per_req, [3])
        self.assertEqual(received.extend_logprob_start_len_per_req, [0])

    def test_backend_exception_exposes_actionable_detail(self):
        error = sglang_backend.SglangBackendException(
            "error", {"__backend_msg": "native SGLang context validation failed"}
        )
        self.assertEqual(
            str(error), "error: native SGLang context validation failed"
        )

    @staticmethod
    def _rendezvous_args(**values):
        defaults = dict(nnodes=1, dp_size=1, attn_dp_size=1,
                        ep_join_mode=None, enable_dp_attention=False,
                        dist_init_addr=None)
        defaults.update(values)
        return SimpleNamespace(**defaults)

    def test_single_node_engine_refreshes_occupied_launcher_port(self):
        with __import__("socket").socket() as occupied:
            occupied.bind(("127.0.0.1", 0))
            port = occupied.getsockname()[1]
            args = self._rendezvous_args(
                nnodes=1, dist_init_addr=f"127.0.0.1:{port}",
            )

            address = refresh_single_node_dist_init_addr(args)

        self.assertEqual(args.dist_init_addr, address)
        self.assertTrue(address.startswith("127.0.0.1:"))
        self.assertNotEqual(address, f"127.0.0.1:{port}")
        refreshed_port = int(address.rsplit(":", 1)[1])
        with __import__("socket").socket() as probe:
            probe.bind(("127.0.0.1", refreshed_port))

    def test_single_node_engine_keeps_available_launcher_port(self):
        with _rendezvous_port_block(1) as port:
            args = self._rendezvous_args(
                nnodes=1, dist_init_addr=f"127.0.0.1:{port}",
            )

            address = refresh_single_node_dist_init_addr(args)

            self.assertEqual(address, f"127.0.0.1:{port}")
            self.assertEqual(args.dist_init_addr, address)

    def test_single_node_engine_detects_port_occupied_on_another_interface(self):
        with __import__("socket").socket() as occupied:
            occupied.bind(("127.0.0.1", 0))
            port = occupied.getsockname()[1]
            args = self._rendezvous_args(
                nnodes=1, dist_init_addr=f"127.0.0.2:{port}",
            )

            address = refresh_single_node_dist_init_addr(args)

        self.assertEqual(args.dist_init_addr, address)
        self.assertTrue(address.startswith("127.0.0.1:"))
        self.assertNotEqual(address, f"127.0.0.2:{port}")

    def test_multinode_engine_keeps_configured_rendezvous(self):
        args = self._rendezvous_args(
            nnodes=2, dist_init_addr="10.0.0.1:4000",
        )

        self.assertIsNone(refresh_single_node_dist_init_addr(args))
        self.assertEqual(args.dist_init_addr, "10.0.0.1:4000")

    def test_independent_dp_uses_controller_rendezvous_ports(self):
        args = self._rendezvous_args(nnodes=1, dp_size=2, enable_dp_attention=False,
                               dist_init_addr="127.0.0.1:4000")
        self.assertIsNone(refresh_single_node_dist_init_addr(args))
        self.assertIsNone(args.dist_init_addr)

    def test_attention_dp_keeps_one_world_rendezvous(self):
        with _rendezvous_port_block(7) as port:
            args = self._rendezvous_args(nnodes=1, dp_size=1, attn_dp_size=2, enable_dp_attention=False,
                                   dist_init_addr=f"127.0.0.1:{port}")
            self.assertEqual(refresh_single_node_dist_init_addr(args), args.dist_init_addr)
            self.assertEqual(args.dist_init_addr, f"127.0.0.1:{port}")

    def test_attention_dp_refreshes_free_base_with_occupied_rpc_port(self):
        import socket
        with _rendezvous_port_block(7, occupied_offset=3) as port:
            args = self._rendezvous_args(nnodes=1, dp_size=1, attn_dp_size=2, enable_dp_attention=False,
                                   dist_init_addr=f"127.0.0.1:{port}")
            address = refresh_single_node_dist_init_addr(args)
            self.assertNotEqual(address, f"127.0.0.1:{port}")
            from contextlib import ExitStack
            port = int(address.rsplit(":", 1)[1])
            with ExitStack() as probes:
                for current in range(port, port + 7):
                    probe = probes.enter_context(socket.socket())
                    probe.bind(("", current))

    def test_attention_dp_refreshes_overflowing_derived_port_block(self):
        args = self._rendezvous_args(nnodes=1, dp_size=1, attn_dp_size=2, enable_dp_attention=False,
                               dist_init_addr="127.0.0.1:65534")
        address = refresh_single_node_dist_init_addr(args)
        self.assertLessEqual(int(address.rsplit(":", 1)[1]) + 6, 65535)

    def test_attention_dp_port_probe_honors_resolved_overrides(self):
        with _rendezvous_port_block(7, occupied_offset=3) as port:
            args = self._rendezvous_args(
                _resolved_overrides=[("parallel_resolution", {"attn_dp_size": 2})],
                dist_init_addr=f"127.0.0.1:{port}")
            address = refresh_single_node_dist_init_addr(args)
            self.assertNotEqual(address, f"127.0.0.1:{port}")

    def test_scale_joiner_retains_externally_owned_rendezvous(self):
        args = self._rendezvous_args(ep_join_mode="scale",
                                    dist_init_addr="10.0.0.1:4000")
        self.assertIsNone(refresh_single_node_dist_init_addr(args))
        self.assertEqual(args.dist_init_addr, "10.0.0.1:4000")

    def test_single_node_replicas_use_distinct_launcher_owned_ports(self):
        first = {"nnodes": 1, "dist_init_addr": "127.0.0.1:4000"}
        second = {"nnodes": 1, "dist_init_addr": "127.0.0.1:4000"}

        apply_replica_dist_init_addr(
            first, master_addr="10.0.0.9", master_port=41001
        )
        apply_replica_dist_init_addr(
            second, master_addr="10.0.0.9", master_port=41002
        )

        self.assertEqual(first["dist_init_addr"], "10.0.0.9:41001")
        self.assertEqual(second["dist_init_addr"], "10.0.0.9:41002")

    def test_multinode_dist_init_uses_the_same_launch_owned_rendezvous(self):
        params = {"nnodes": 2, "dist_init_addr": "10.0.0.1:4000"}
        apply_replica_dist_init_addr(
            params, master_addr="10.0.0.9", master_port=41001
        )
        self.assertEqual(params["dist_init_addr"], "10.0.0.9:41001")

    def test_multinode_launch_identity_reaches_each_engine_and_rejects_wrong_capacity(self):
        from omni_flow.compute_flow.llm.backends.sglang.initialization import SglangStartup
        for rank in range(2):
            params = dict(nnodes=str(2), node_rank=0, dist_init_addr="127.0.0.1:4000")
            SglangStartup.prepare_backend_params(params, master_addr="10.0.0.9", master_port=41001,
                node_rank=rank, node_world_size=2)
            self.assertEqual((params['node_rank'], params['nnodes'], params['dist_init_addr']),
                             (rank, 2, '10.0.0.9:41001'))
            self.assertIs(params['enable_dp_attention_local_control_broadcast'], True)
        for rank, world in ((0, 1), (0, 2), (1, 2)):
            params = {}
            SglangStartup.prepare_backend_params(params, master_addr='10.0.0.9', master_port=41001,
                node_rank=rank, node_world_size=world)
            self.assertEqual((params['node_rank'], params['nnodes'], params['dist_init_addr']),
                             (rank, world, '10.0.0.9:41001'))
        for value in (True, 2.0, '2.0', 'unexpanded'):
            with self.assertRaises(ValueError):
                SglangStartup.prepare_backend_params(dict(nnodes=value), master_addr='10.0.0.9',
                    master_port=41001, node_rank=0, node_world_size=2)
        for rank, world in ((2, 2), (-1, 2), (True, 2), (0, 0)):
            with self.assertRaisesRegex(ValueError, 'node rank'):
                SglangStartup.prepare_backend_params(dict(nnodes=2), master_addr='10.0.0.9',
                    master_port=41001, node_rank=rank, node_world_size=world)
        with self.assertRaisesRegex(ValueError, 'allocated node count'):
            SglangStartup.prepare_backend_params(dict(nnodes=1), master_addr='10.0.0.9',
                master_port=41001, node_rank=0, node_world_size=2)
        with self.assertRaisesRegex(ValueError, 'launch-owned rendezvous'):
            SglangStartup.prepare_backend_params(dict(nnodes=2), master_addr=None,
                master_port=None, node_rank=0, node_world_size=2)

    def test_project_sglang_is_first_for_parent_and_spawned_children(self):
        # Exercise bootstrap now: pytest collection and other tests can mutate
        # sys.path after the module-level bootstrap ran.
        state = sglang_runtime.bootstrap_bundled_sglang(
            "omni_flow.compute_flow.llm.backends.sglang.request_cache",
        )
        bundled = os.path.abspath(state.bundled_python_path)
        project_root = os.path.abspath(state.project_root)

        # Test runners may insert the test module directory at index zero
        # after imports.  The bundled path must remain present, while the
        # inherited environment (which controls multiprocessing spawn) must
        # keep it at index zero.
        current_paths = [os.path.abspath(entry or os.curdir) for entry in sys.path]
        self.assertIn(bundled, current_paths)
        self.assertIn(project_root, current_paths)
        self.assertLess(current_paths.index(bundled), current_paths.index(project_root))
        inherited = os.environ["PYTHONPATH"].split(os.pathsep)
        self.assertEqual(
            os.path.abspath(inherited[0]),
            bundled,
        )
        self.assertEqual(os.path.abspath(inherited[1]), project_root)
        origins = sglang_runtime.validate_sglang_import_origins(
            state,
            server_args_cls=ServerArgs,
            engine_cls=Engine,
        )
        for origin in origins.values():
            self.assertEqual(
                os.path.commonpath([bundled, os.path.abspath(origin)]),
                bundled,
            )

    def test_prepend_import_path_is_ordered_and_idempotent(self):
        old_sys_path = list(sys.path)
        old_pythonpath = os.environ.get("PYTHONPATH")
        candidate = os.path.join(
            _SGLANG_BOOTSTRAP.bundled_python_path,
            ".",
        )
        normalized = os.path.abspath(candidate)
        try:
            sys.path.extend([normalized, candidate])
            os.environ["PYTHONPATH"] = os.pathsep.join(
                [candidate, "/tmp/example", normalized]
            )

            sglang_runtime.prepend_import_path(candidate)
            sglang_runtime.prepend_import_path(candidate)

            self.assertEqual(os.path.abspath(sys.path[0]), normalized)
            self.assertEqual(
                sum(
                    os.path.abspath(entry or os.curdir) == normalized
                    for entry in sys.path
                ),
                1,
            )
            inherited = os.environ["PYTHONPATH"].split(os.pathsep)
            self.assertEqual(os.path.abspath(inherited[0]), normalized)
            self.assertEqual(
                sum(os.path.abspath(entry) == normalized for entry in inherited),
                1,
            )
        finally:
            sys.path[:] = old_sys_path
            if old_pythonpath is None:
                os.environ.pop("PYTHONPATH", None)
            else:
                os.environ["PYTHONPATH"] = old_pythonpath

    def test_disabled_capabilities_do_not_import_adapter_or_memory_pool(self):
        with mock.patch.object(
            sglang_runtime_contract.importlib,
            "import_module",
            side_effect=AssertionError("capability validation imported a module"),
        ):
            origins = sglang_runtime_contract.validate_sglang_runtime_contract(
                _SGLANG_BOOTSTRAP,
                server_args=ServerArgs,
                engine_cls=Engine,
                require_request_cache=False,
                require_external_kv=False,
            )

        self.assertEqual(set(origins), {"server_args", "engine"})

    def test_enabled_contract_validates_selected_adapter_and_memory_pool(self):
        state = _SGLANG_BOOTSTRAP
        if state.selector_conflict is not None:
            # Raw SGLang tests may intentionally import the shim before the
            # Omni role selects its adapter. The production contract must fail
            # fast in that interpreter; success is covered in the isolated
            # role process below.
            with self.assertRaisesRegex(RuntimeError, "selection errors"):
                sglang_runtime_contract.validate_sglang_runtime_contract(
                    state,
                    server_args=ServerArgs,
                    engine_cls=Engine,
                    require_request_cache=True,
                    require_external_kv=True,
                )
            return

        origins = sglang_runtime_contract.validate_sglang_runtime_contract(
            state,
            server_args=ServerArgs,
            engine_cls=Engine,
            require_request_cache=True,
            require_external_kv=True,
            required_request_cache_methods=(
                "init_buffer",
                "finish_forward",
            ),
        )

        self.assertIn("request_cache_adapter", origins)
        self.assertIn("request_cache_shim", origins)
        self.assertIn("memory_pool", origins)

    def test_missing_patched_server_args_fields_fail_fast(self):
        upstream_server_args = type(
            "UpstreamServerArgs",
            (),
            {
                "__module__": ServerArgs.__module__,
                "__dataclass_fields__": {},
            },
        )

        with self.assertRaisesRegex(
            RuntimeError,
            r"missing ServerArgs fields=.*enable_omni_kv_cache",
        ) as raised:
            sglang_runtime_contract.validate_sglang_runtime_contract(
                _SGLANG_BOOTSTRAP,
                server_args=upstream_server_args,
                engine_cls=Engine,
                require_request_cache=True,
                require_external_kv=True,
            )

        message = str(raised.exception)
        self.assertIn("expected bundled tree", message)
        self.assertIn("memory_pool", message)

    def test_preloaded_system_sglang_is_rejected_in_fresh_process(self):
        script = textwrap.dedent(
            """
            import sys
            import types

            fake = types.ModuleType("sglang")
            fake.__file__ = "/tmp/system-site-packages/sglang/__init__.py"
            fake.__path__ = ["/tmp/system-site-packages/sglang"]
            sys.modules["sglang"] = fake

            from omni_flow.compute_flow.llm.backends.sglang.runtime import (
                bootstrap_bundled_sglang,
            )

            try:
                bootstrap_bundled_sglang("example.request_cache")
            except RuntimeError as exc:
                assert "mixed SGLang runtime" in str(exc), str(exc)
            else:
                raise AssertionError("system SGLang was not rejected")
            """
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=_SGLANG_BOOTSTRAP.project_root,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr or result.stdout)

    def test_cached_wrong_adapter_is_deferred_until_capability_check(self):
        script = textwrap.dedent(
            """
            import sys

            from omni_flow.compute_flow.llm.backends.sglang.runtime import (
                bootstrap_bundled_sglang,
            )

            llm_state = bootstrap_bundled_sglang(
                "omni_flow.compute_flow.llm.backends.sglang.request_cache"
            )
            from omni_flow.compute_flow.llm.backends.sglang.runtime_contract import validate_sglang_runtime_contract
            from sglang.srt.entrypoints.engine import Engine
            from sglang.srt.server_args import ServerArgs
            import sglang.srt.mem_cache.request_cache

            forward_state = bootstrap_bundled_sglang(
                "omni_flow.compute_flow.llm.backends.sglang.external_forward_cache"
            )
            assert forward_state.selector_conflict is not None

            try:
                validate_sglang_runtime_contract(
                    forward_state,
                    server_args=ServerArgs,
                    engine_cls=Engine,
                    require_request_cache=False,
                    require_external_kv=True,
                    require_external_forward=True,
                )
            except RuntimeError as exc:
                assert "cached" in str(exc), str(exc)
            else:
                raise AssertionError("cached wrong adapter was not rejected")
            """
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=_SGLANG_BOOTSTRAP.project_root,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr or result.stdout)

    def test_external_forward_selects_capable_adapter_in_fresh_process(self):
        script = textwrap.dedent(
            """
            from omni_flow.compute_flow.llm.backends.sglang import external_forward as external_forward
            from omni_flow.compute_flow.llm.backends.sglang.runtime_contract import validate_sglang_runtime_contract
            from sglang.srt.entrypoints.engine import Engine
            from sglang.srt.server_args import ServerArgs

            state = external_forward._SGLANG_BOOTSTRAP
            assert state.request_cache_module == (
                "omni_flow.compute_flow.llm.backends.sglang.external_forward_cache"
            )
            origins = validate_sglang_runtime_contract(
                state,
                server_args=ServerArgs,
                engine_cls=Engine,
                require_request_cache=False,
                require_external_kv=True,
                require_external_forward=True,
            )
            assert "request_cache_adapter" in origins
            assert "memory_pool" in origins

            from unittest.mock import patch
            with patch.object(ServerArgs, "__post_init__", return_value=None):
                native_kv_args = ServerArgs(model_path="/unused-contract-fixture")
            native_kv_args.enable_request_cache = False
            native_kv_args.enable_omni_kv_cache = False
            try:
                validate_sglang_runtime_contract(
                    state,
                    server_args=native_kv_args,
                    engine_cls=Engine,
                    require_request_cache=False,
                    require_external_kv=False,
                    require_external_forward=True,
                )
            except RuntimeError as exc:
                assert "external forward requires" in str(exc), str(exc)
            else:
                raise AssertionError(
                    "inactive external forward were not rejected"
                )
            """
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=_SGLANG_BOOTSTRAP.project_root,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr or result.stdout)

    def test_spawned_child_imports_bundled_sglang_and_selected_adapter(self):
        state = _SGLANG_BOOTSTRAP
        child_code = textwrap.dedent(
            f"""
            import importlib
            import os

            import sglang

            expected_bundle = {state.bundled_python_path!r}
            expected_root = {state.project_root!r}
            sglang_origin = os.path.abspath(sglang.__file__)
            assert os.path.commonpath(
                [expected_bundle, sglang_origin]
            ) == expected_bundle, sglang_origin

            shim = importlib.import_module(
                "sglang.srt.mem_cache.request_cache"
            )
            adapter = importlib.import_module(
                {state.request_cache_module!r}
            )
            assert shim.RequestCache is adapter.RequestCache

            inherited = os.environ["PYTHONPATH"].split(os.pathsep)
            assert os.path.abspath(inherited[0]) == expected_bundle
            assert os.path.abspath(inherited[1]) == expected_root
            """
        )
        launcher = textwrap.dedent(
            f"""
            import multiprocessing as mp

            child_code = {child_code!r}
            if __name__ == "__main__":
                process = mp.get_context("spawn").Process(
                    target=exec,
                    args=(child_code,),
                )
                process.start()
                process.join(30)
                if process.is_alive():
                    process.terminate()
                    process.join(5)
                    raise RuntimeError("spawned import probe timed out")
                if process.exitcode != 0:
                    raise RuntimeError(
                        f"spawned import probe exited {{process.exitcode}}"
                    )
            """
        )
        with tempfile.TemporaryDirectory(prefix="omni-spawn-runtime-") as cwd:
            child_env = os.environ.copy()
            child_env[sglang_runtime.REQUEST_CACHE_MODULE_ENV] = (
                state.request_cache_module
            )
            child_env[sglang_runtime.REQUEST_CACHE_CLASS_ENV] = (
                state.request_cache_class
            )
            inherited_paths = [
                entry
                for entry in child_env.get("PYTHONPATH", "").split(os.pathsep)
                if entry
                and os.path.abspath(entry) not in {
                    os.path.abspath(state.bundled_python_path),
                    os.path.abspath(state.project_root),
                }
            ]
            child_env["PYTHONPATH"] = os.pathsep.join(
                [
                    state.bundled_python_path,
                    state.project_root,
                    *inherited_paths,
                ]
            )
            result = subprocess.run(
                [sys.executable, "-c", launcher],
                cwd=cwd,
                env=child_env,
                text=True,
                capture_output=True,
                check=False,
                timeout=45,
            )
        self.assertEqual(result.returncode, 0, result.stderr or result.stdout)



class TestLegacyRuntimeTools(unittest.TestCase):
    def test_affinity_stays_inside_launcher_partition(self):
        import psutil
        from sglang.srt.utils import common, process as sglang_process
        process = psutil.Process()
        original = process.cpu_affinity()
        allowed = original[::2]
        if len(allowed) < 4:
            self.skipTest("requires several permitted CPUs")
        assignments = []
        try:
            with mock.patch.object(sglang_process, "get_parallel", return_value=SimpleNamespace(
                    pp_size=1, tp_size=2, nnodes=1)):
                for rank in range(2):
                    process.cpu_affinity(allowed)
                    sglang_process.set_gpu_proc_affinity(rank)
                    assignments.append(set(process.cpu_affinity()))
            self.assertTrue(all(assignments))
            self.assertEqual(assignments[0] | assignments[1], set(allowed))
            self.assertFalse(assignments[0] & assignments[1])
        finally:
            process.cpu_affinity(original)

    def test_affinity_oversubscription_keeps_a_permitted_cpu(self):
        import psutil
        from sglang.srt.utils import common, process as sglang_process
        process = psutil.Process()
        original = process.cpu_affinity()
        try:
            process.cpu_affinity(original[:1])
            with mock.patch.object(sglang_process, "get_parallel", return_value=SimpleNamespace(
                    pp_size=1, tp_size=8, nnodes=1)):
                sglang_process.set_gpu_proc_affinity(7)
            self.assertEqual(process.cpu_affinity(), original[:1])
        finally:
            process.cpu_affinity(original)

    def test_diffusion_interrupt_stops_at_step_boundary_and_finishes_residency(self):
        from contextlib import nullcontext
        import torch
        from sglang.multimodal_gen.runtime.pipelines_core.stages import denoising
        for initial, stop_after_step, expected in ((True, False, 0), (False, True, 1), (False, False, 3)):
            with self.subTest(initial=initial, stop_after_step=stop_after_step):
                stage = object.__new__(denoising.DenoisingStage)
                stage.interrupt = initial
                executed, finished = [], []
                stage._before_denoising_loop = lambda *args: None
                stage._apply_nvtx_gate = lambda *args: False
                stage.progress_bar = lambda **kwargs: nullcontext(SimpleNamespace(update=lambda: None))
                stage._prepare_step_state = lambda ctx, batch, args, index, *rest: index
                def compute(ctx, step, batch, args):
                    executed.append(step)
                    stage.interrupt = stop_after_step
                stage._run_denoising_step = compute
                stage._finish_active_component_use = lambda: finished.append(True)
                ctx = SimpleNamespace(timesteps=torch.tensor([3, 2, 1]), extra={},
                    scheduler=SimpleNamespace(order=1), is_warmup=True,
                    target_dtype=torch.float32, autocast_enabled=False,
                    num_inference_steps=3, num_warmup_steps=0)
                batch = SimpleNamespace(metrics=None, perf_dump_path=None, rollout=False)
                with mock.patch.object(denoising, "precision_autocast_context", lambda *a, **kw: nullcontext()), \
                     mock.patch.object(denoising, "maybe_nvtx_range", lambda *a, **kw: nullcontext()), \
                     mock.patch.object(denoising, "StageProfiler", lambda *a, **kw: nullcontext()):
                    stage._run_denoising_loop(ctx, batch, SimpleNamespace(disable_autocast=True),
                                             collect_trajectory=False)
                self.assertEqual(len(executed), expected)
                self.assertEqual(finished, [True])

    def test_release_tag_uses_current_branch_before_unrelated_newer_release(self):
        from pathlib import Path
        script = Path(__file__).resolve().parents[5] / "sglang/scripts/release/get_version_tag.py"
        with tempfile.TemporaryDirectory() as directory:
            def git(*args):
                return subprocess.run(["git", *args], cwd=directory, check=True,
                                      capture_output=True, text=True)
            def commit(message):
                git("-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                    "commit", "--allow-empty", "-m", message)
            def tag():
                result = subprocess.run([sys.executable, "-S", str(script), "--tag-only"],
                    cwd=directory, capture_output=True, text=True, check=True)
                return result.stdout.strip()
            git("init", "-q", "-b", "main")
            commit("base")
            git("tag", "v0.5.10.post1")
            git("checkout", "-q", "-b", "future")
            commit("future")
            git("tag", "v99.0.0")
            git("checkout", "-q", "main")
            self.assertEqual(tag(), "v0.5.10.post1")
            commit("main development")
            self.assertEqual(tag(), "v0.5.10.post1")
            git("tag", "v0.5.22")
            self.assertEqual(tag(), "v0.5.22")


if __name__ == "__main__":
    unittest.main()
