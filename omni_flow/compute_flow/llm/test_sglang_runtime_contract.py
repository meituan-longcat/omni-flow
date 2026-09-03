import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from types import SimpleNamespace
from unittest import mock

from omni_flow.compute_flow.llm import sglang_backend
from omni_flow.compute_flow.utils import sglang_runtime
from omni_flow.compute_flow.utils.sglang_init import (
    refresh_single_node_dist_init_addr,
)
from sglang.srt.entrypoints.engine import Engine
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.scheduler_pp_mixin import (
    PPBatchMetadata,
    SchedulerPPMixin,
)
from sglang.srt.managers.scheduler_output_processor_mixin import (
    SchedulerOutputProcessorMixin,
    _append_aligned_optional_output,
    _collect_compact_prefill_hidden_state,
    _has_active_compact_hidden_state_transport,
    _validate_compact_prefill_hidden_state_layout,
)
from sglang.srt.managers.schedule_batch import (
    ScheduleBatch,
    filter_incomplete_groups,
)
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor import model_runner as model_runner_module
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.server_args import ServerArgs


class TestSglangRuntimeContract(unittest.TestCase):
    def test_mixed_optional_outputs_remain_aligned_with_request_ids(self):
        hidden = object()

        values = _append_aligned_optional_output(
            None, enabled=False, value=None, output_count=1
        )
        self.assertIsNone(values)
        values = _append_aligned_optional_output(
            values, enabled=True, value=hidden, output_count=2
        )
        values = _append_aligned_optional_output(
            values, enabled=False, value=None, output_count=3
        )

        self.assertEqual(values, [None, hidden, None])

    def test_cfg_prefill_capacity_boundary_retains_only_complete_groups(self):
        class _Req:
            def __init__(self, name, size):
                self.name = name
                self.size = size

            def get_group_specs(self):
                return self.name, self.size

        complete = [_Req("image-0", 2), _Req("image-0", 2)]
        incomplete = _Req("image-1", 2)
        requests = [*complete, incomplete]

        with mock.patch(
            "sglang.srt.managers.schedule_batch.get_tensor_model_parallel_rank",
            return_value=0,
        ):
            keep = filter_incomplete_groups(
                requests, list(range(len(requests)))
            )

        self.assertEqual(keep, [0, 1])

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

        SchedulerOutputProcessorMixin.propagate_group_terminal_state(
            None, [finished, sibling]
        )

        self.assertIs(sibling.to_finish, finish_reason)

    def test_decode_retraction_keeps_cfg_siblings_together(self):
        class _Req:
            def __init__(self, name=None):
                self.name = name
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
            release_req=lambda idx, _remaining, _args: released.append(idx),
            filter_batch=mock.Mock(),
        )

        retracted, _ratio, aborted = ScheduleBatch.retract_decode(
            batch, SimpleNamespace(speculative_algorithm=True)
        )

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
                maybe_wait_verify_done=lambda: None,
                sampling_info=sampling_info,
                encoder_lens=torch.tensor(lens),
                encoder_lens_cpu=list(lens),
                encoder_cached=list(cached),
                req_pool_indices=torch.arange(len(lens)),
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
        runner = object.__new__(model_runner_module.ModelRunner)
        runner.server_args = SimpleNamespace(
            enable_request_cache=False,
            enable_omni_kv_cache=True,
        )
        cache = SimpleNamespace(finish_forward=mock.Mock())
        cache_class = SimpleNamespace(get_instance=mock.Mock(return_value=cache))
        batch = object()

        with mock.patch.object(
            model_runner_module,
            "RequestCache",
            cache_class,
        ):
            runner.finish_request_cache_forward(batch)

        cache.finish_forward.assert_called_once_with(batch)

    def test_failed_forward_records_inputs_without_publishing(self):
        runner = object.__new__(model_runner_module.ModelRunner)
        runner.forward_pass_id = 0
        runner._forward_raw = mock.Mock(side_effect=RuntimeError("forward failed"))
        runner.record_request_cache_input_stream = mock.Mock()
        runner.finish_request_cache_forward = mock.Mock()
        recorder = mock.Mock()
        recorder.with_forward_pass.return_value = mock.MagicMock()
        batch = object()

        with mock.patch.object(
            model_runner_module,
            "get_global_expert_distribution_recorder",
            return_value=recorder,
        ), self.assertRaisesRegex(RuntimeError, "forward failed"):
            runner.forward(batch)

        runner.record_request_cache_input_stream.assert_called_once_with(batch)
        runner.finish_request_cache_forward.assert_not_called()

    def test_failed_model_sample_records_input_stream(self):
        runner = object.__new__(model_runner_module.ModelRunner)
        runner.model_emb_base_loop = True
        runner.model = SimpleNamespace(
            sample=mock.Mock(side_effect=RuntimeError("sample failed"))
        )
        runner.sample_inner = mock.Mock()
        runner.record_request_cache_input_stream = mock.Mock()
        batch = object()

        with self.assertRaisesRegex(RuntimeError, "sample failed"):
            runner.sample(object(), batch)

        runner.record_request_cache_input_stream.assert_called_once_with(batch)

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
            # Simulate the scheduler already advancing this live request while
            # the preceding batch result is waiting for CPU output processing.
            extend_input_len=99,
        )
        second = SimpleNamespace(
            input_extra_infos={"_omni_compact_hidden_state_transport": True},
            return_hidden_states=True,
            hidden_states=[],
            extend_input_len=77,
        )
        output = __import__("torch").arange(12).reshape(6, 2)

        offset = _collect_compact_prefill_hidden_state(first, output, 0, 3)
        offset = _collect_compact_prefill_hidden_state(second, output, offset, 2)

        self.assertEqual(offset, 5)
        self.assertTrue(
            __import__("torch").equal(first.hidden_states[0], output[:3])
        )
        self.assertTrue(
            __import__("torch").equal(second.hidden_states[0], output[3:5])
        )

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
        self.assertTrue(torch.equal(second.hidden_states[0], padded[4:6]))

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
        )

        payload = SchedulerPPMixin._pp_prepare_tensor_dict(None, result, batch)
        self.assertIs(payload["hidden_states"], hidden)
        self.assertEqual(payload["extend_input_len_per_req"], [3, 2])

        received = SchedulerPPMixin._pp_prep_batch_result(
            None,
            batch,
            PPBatchMetadata(can_run_cuda_graph=False),
            PPProxyTensors(payload),
        )
        self.assertIs(received.logits_output.hidden_states, hidden)
        self.assertEqual(received.extend_input_len_per_req, [3, 2])
        self.assertTrue(torch.equal(received.next_token_ids, next_tokens))
        self.assertTrue(torch.equal(batch.output_ids, next_tokens))

    def test_pp_logprob_output_reattaches_transported_hidden_tensor(self):
        """Hidden transport composes with the existing PP logprob envelope."""

        torch = __import__("torch")
        hidden = torch.arange(12).reshape(3, 4)
        logits = LogitsProcessorOutput(next_token_logits=None)
        batch = SimpleNamespace(
            return_logprob=True,
            return_hidden_states=True,
            output_ids=None,
        )
        payload = PPProxyTensors({
            "next_token_ids": torch.tensor([9]),
            "hidden_states": hidden,
            "extend_input_len_per_req": [3],
        })

        with mock.patch(
            "sglang.srt.managers.scheduler_pp_mixin."
            "get_logprob_from_pp_outputs",
            return_value=(logits, [3], [0]),
        ):
            received = SchedulerPPMixin._pp_prep_batch_result(
                None,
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

    def test_single_node_engine_refreshes_occupied_launcher_port(self):
        with __import__("socket").socket() as occupied:
            occupied.bind(("127.0.0.1", 0))
            port = occupied.getsockname()[1]
            args = SimpleNamespace(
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
        with __import__("socket").socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        args = SimpleNamespace(
            nnodes=1, dist_init_addr=f"127.0.0.1:{port}",
        )

        address = refresh_single_node_dist_init_addr(args)

        self.assertEqual(address, f"127.0.0.1:{port}")
        self.assertEqual(args.dist_init_addr, address)

    def test_single_node_engine_detects_port_occupied_on_another_interface(self):
        with __import__("socket").socket() as occupied:
            occupied.bind(("127.0.0.1", 0))
            port = occupied.getsockname()[1]
            args = SimpleNamespace(
                nnodes=1, dist_init_addr=f"127.0.0.2:{port}",
            )

            address = refresh_single_node_dist_init_addr(args)

        self.assertEqual(args.dist_init_addr, address)
        self.assertTrue(address.startswith("127.0.0.1:"))
        self.assertNotEqual(address, f"127.0.0.2:{port}")

    def test_multinode_engine_keeps_configured_rendezvous(self):
        args = SimpleNamespace(
            nnodes=2, dist_init_addr="10.0.0.1:4000",
        )

        self.assertIsNone(refresh_single_node_dist_init_addr(args))
        self.assertEqual(args.dist_init_addr, "10.0.0.1:4000")

    def test_single_node_replicas_use_distinct_launcher_owned_ports(self):
        first = {"nnodes": 1, "dist_init_addr": "127.0.0.1:4000"}
        second = {"nnodes": 1, "dist_init_addr": "127.0.0.1:4000"}

        sglang_backend._apply_replica_dist_init_addr(
            first, master_addr="10.0.0.9", master_port=41001
        )
        sglang_backend._apply_replica_dist_init_addr(
            second, master_addr="10.0.0.9", master_port=41002
        )

        self.assertEqual(first["dist_init_addr"], "10.0.0.9:41001")
        self.assertEqual(second["dist_init_addr"], "10.0.0.9:41002")

    def test_multinode_dist_init_remains_owned_by_multinode_config(self):
        params = {"nnodes": 2, "dist_init_addr": "10.0.0.1:4000"}
        sglang_backend._apply_replica_dist_init_addr(
            params, master_addr="10.0.0.9", master_port=41001
        )
        self.assertEqual(params["dist_init_addr"], "10.0.0.1:4000")

    def test_project_sglang_is_first_for_parent_and_spawned_children(self):
        state = sglang_backend._SGLANG_BOOTSTRAP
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
            sglang_backend._SGLANG_BOOTSTRAP.bundled_python_path,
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
            sglang_runtime.importlib,
            "import_module",
            side_effect=AssertionError("capability validation imported a module"),
        ):
            origins = sglang_runtime.validate_sglang_runtime_contract(
                sglang_backend._SGLANG_BOOTSTRAP,
                server_args=ServerArgs,
                engine_cls=Engine,
                require_request_cache=False,
                require_external_kv=False,
            )

        self.assertEqual(set(origins), {"server_args", "engine"})

    def test_enabled_contract_validates_selected_adapter_and_memory_pool(self):
        state = sglang_backend._SGLANG_BOOTSTRAP
        if state.selector_conflict is not None:
            # Raw SGLang tests may intentionally import the shim before the
            # Omni role selects its adapter. The production contract must fail
            # fast in that interpreter; success is covered in the isolated
            # role process below.
            with self.assertRaisesRegex(RuntimeError, "selection errors"):
                sglang_runtime.validate_sglang_runtime_contract(
                    state,
                    server_args=ServerArgs,
                    engine_cls=Engine,
                    require_request_cache=True,
                    require_external_kv=True,
                )
            return

        origins = sglang_runtime.validate_sglang_runtime_contract(
            state,
            server_args=ServerArgs,
            engine_cls=Engine,
            require_request_cache=True,
            require_external_kv=True,
            required_request_cache_methods=(
                "init_buffer",
                "patch_req_info",
                "read_from_request_cache_wrapper",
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
            sglang_runtime.validate_sglang_runtime_contract(
                sglang_backend._SGLANG_BOOTSTRAP,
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

            from omni_flow.compute_flow.utils.sglang_runtime import (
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
            cwd=sglang_backend._SGLANG_BOOTSTRAP.project_root,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr or result.stdout)

    def test_cached_wrong_adapter_is_deferred_until_capability_check(self):
        script = textwrap.dedent(
            """
            import sys

            from omni_flow.compute_flow.utils.sglang_runtime import (
                bootstrap_bundled_sglang,
                validate_sglang_runtime_contract,
            )

            llm_state = bootstrap_bundled_sglang(
                "omni_flow.compute_flow.llm.request_cache"
            )
            from sglang.srt.entrypoints.engine import Engine
            from sglang.srt.server_args import ServerArgs
            import sglang.srt.mem_cache.request_cache

            diffusion_state = bootstrap_bundled_sglang(
                "omni_flow.compute_flow.diffusion.request_cache"
            )
            assert diffusion_state.selector_conflict is not None

            try:
                validate_sglang_runtime_contract(
                    diffusion_state,
                    server_args=ServerArgs,
                    engine_cls=Engine,
                    require_request_cache=False,
                    require_external_kv=True,
                    require_diffusion_hooks=True,
                )
            except RuntimeError as exc:
                assert "cached" in str(exc), str(exc)
            else:
                raise AssertionError("cached wrong adapter was not rejected")
            """
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=sglang_backend._SGLANG_BOOTSTRAP.project_root,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr or result.stdout)

    def test_diffusion_backend_selects_capable_adapter_in_fresh_process(self):
        script = textwrap.dedent(
            """
            from omni_flow.compute_flow.diffusion import sglang_backend
            from omni_flow.compute_flow.utils.sglang_runtime import (
                validate_sglang_runtime_contract,
            )
            from sglang.srt.entrypoints.engine import Engine
            from sglang.srt.server_args import ServerArgs

            state = sglang_backend._SGLANG_BOOTSTRAP
            assert state.request_cache_module == (
                "omni_flow.compute_flow.diffusion.request_cache"
            )
            origins = validate_sglang_runtime_contract(
                state,
                server_args=ServerArgs,
                engine_cls=Engine,
                require_request_cache=False,
                require_external_kv=True,
                require_diffusion_hooks=True,
            )
            assert "request_cache_adapter" in origins
            assert "memory_pool" in origins

            native_kv_args = object.__new__(ServerArgs)
            native_kv_args.enable_request_cache = False
            native_kv_args.enable_omni_kv_cache = False
            try:
                validate_sglang_runtime_contract(
                    state,
                    server_args=native_kv_args,
                    engine_cls=Engine,
                    require_request_cache=False,
                    require_external_kv=False,
                    require_diffusion_hooks=True,
                )
            except RuntimeError as exc:
                assert "diffusion hooks require" in str(exc), str(exc)
            else:
                raise AssertionError(
                    "inactive diffusion hooks were not rejected"
                )
            """
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=sglang_backend._SGLANG_BOOTSTRAP.project_root,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr or result.stdout)

    def test_spawned_child_imports_bundled_sglang_and_selected_adapter(self):
        state = sglang_backend._SGLANG_BOOTSTRAP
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


if __name__ == "__main__":
    unittest.main()
