"""Unit tests for decoupled SchedulerRuntimeHooks, GroupDPRouter, and helpers."""

from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from sglang.srt.integration.auxiliary_outputs import (
    should_store_prefill_hidden_state,
    validate_legacy_customized_tensor,
)
from sglang.srt.integration.group_dp_affinity import GroupDPRouter
from sglang.srt.integration.group_scheduler import (
    partition_preempted_units,
    select_preemptible_units,
)
from sglang.srt.integration.prefill_ranges import (
    has_chunk_constraints,
    request_chunk_limit,
)
from sglang.srt.integration.runtime_hooks import (
    SchedulerRuntimeHooks,
    filter_ready_stream_reqs,
    publish_stream_outputs,
)


class TestRuntimeHooks(unittest.TestCase):
    def test_resolve_ipc_rpc_params_dpa2_disables_duplicate_dealer(self):
        adapter = SimpleNamespace(bind_transport_socket=MagicMock())
        port_args = SimpleNamespace(external_frontend_dp_ranks=None)

        scheduler_rank0 = SimpleNamespace(server_args=SimpleNamespace())
        parallel_dp0_tp0 = SimpleNamespace(tp_size=2, tp_rank=0, pp_rank=0)
        with patch(
            "sglang.srt.integration.runtime_hooks.resolve_async_rpc_adapter",
            return_value=adapter,
        ):
            factory, rpc_rank_zero, rpc_stage = SchedulerRuntimeHooks(
                scheduler_rank0
            ).resolve_ipc_rpc_params(port_args, parallel_dp0_tp0)
        self.assertIs(factory, adapter.bind_transport_socket)
        self.assertFalse(rpc_rank_zero)
        self.assertEqual(rpc_stage, 0)

        scheduler_rank1 = SimpleNamespace(server_args=SimpleNamespace())
        parallel_dp1_tp1 = SimpleNamespace(tp_size=2, tp_rank=1, pp_rank=0)
        with patch(
            "sglang.srt.integration.runtime_hooks.resolve_async_rpc_adapter",
            return_value=adapter,
        ):
            factory, rpc_rank_zero, rpc_stage = SchedulerRuntimeHooks(
                scheduler_rank1
            ).resolve_ipc_rpc_params(port_args, parallel_dp1_tp1)
        self.assertIs(factory, adapter.bind_transport_socket)
        self.assertFalse(rpc_rank_zero)
        self.assertIsNone(rpc_stage)

    def test_resolve_ipc_rpc_params_vanilla_preserves_none(self):
        port_args = SimpleNamespace(external_frontend_dp_ranks=None)
        scheduler = SimpleNamespace(server_args=SimpleNamespace())
        parallel = SimpleNamespace(tp_size=2, tp_rank=0, pp_rank=0)
        with patch(
            "sglang.srt.integration.runtime_hooks.resolve_async_rpc_adapter",
            return_value=None,
        ):
            factory, rpc_rank_zero, rpc_stage = SchedulerRuntimeHooks(
                scheduler
            ).resolve_ipc_rpc_params(port_args, parallel)
        self.assertIsNone(factory)
        self.assertIsNone(rpc_rank_zero)
        self.assertIsNone(rpc_stage)

    def test_group_dp_router_pins_existing_and_rejects_unavailable(self):
        router = GroupDPRouter(timeout=30, capacity=4)
        rejected = []
        controller = SimpleNamespace(
            workers=[object(), None],
            _active_workers=[0],
            _reject_unavailable_dp_route=lambda req, msg: rejected.append((req.rid, msg)),
        )
        first = SimpleNamespace(
            rid="r1",
            session_id="s1",
            session_params=None,
            routed_dp_rank=None,
            input_extra_infos={"group_name": "g1", "group_size": 2},
            native_input_extra_infos=None,
            omni_admission_error=None,
        )
        rank, existing = router.resolve_target(controller, first)
        self.assertIsNone(rank)
        self.assertFalse(existing)
        router.record_dispatch(first, 0)

        sibling = SimpleNamespace(
            rid="r2",
            session_id="s1",
            session_params=None,
            routed_dp_rank=None,
            input_extra_infos={"group_name": "g1", "group_size": 2},
            native_input_extra_infos=None,
            omni_admission_error=None,
        )
        rank, existing = router.resolve_target(controller, sibling)
        self.assertEqual(rank, 0)
        self.assertTrue(existing)

        unavailable = SimpleNamespace(
            rid="r3",
            session_id=None,
            session_params=None,
            routed_dp_rank=1,
            input_extra_infos=None,
            native_input_extra_infos=None,
            omni_admission_error=None,
        )
        rank, existing = router.resolve_target(controller, unavailable)
        self.assertEqual(rank, -1)
        self.assertFalse(existing)
        self.assertEqual(len(rejected), 1)
        self.assertEqual(rejected[0][0], "r3")

    def test_prefill_chunk_helpers(self):
        req = SimpleNamespace(prefix_len=20, prefill_checkpoint_stride=16)
        self.assertTrue(has_chunk_constraints(req))
        self.assertEqual(request_chunk_limit(req, None), 12)
        self.assertEqual(request_chunk_limit(req, 8), 8)
        self.assertEqual(request_chunk_limit(req, 32), 12)

        plain = SimpleNamespace(prefix_len=20)
        self.assertFalse(has_chunk_constraints(plain))
        self.assertEqual(request_chunk_limit(plain, 64), 64)

    def test_preemption_helpers_respect_atomic_units(self):
        def make_req(rid, priority, group=None):
            class StubReq:
                def __init__(self):
                    self.rid = rid
                    self.priority = priority
                    self.to_finish = None

                def get_group_specs(self):
                    return (group, 2) if group else (None, None)

            return StubReq()

        incoming = make_req("hi", priority=1)
        member_a = make_req("a", priority=10, group=("s", "g"))
        member_b = make_req("b", priority=10, group=("s", "g"))
        solo = make_req("solo", priority=10)

        selected, remaining = select_preemptible_units(
            incoming,
            [member_a, member_b, solo],
            priority_sign=1,
            threshold=0,
            min_tokens_to_remove=15,
            token_offset_fn=lambda _: 10,
        )
        self.assertEqual([r.rid for r in selected], ["a", "b"])
        self.assertEqual(remaining, -5)

        requeue, abort = partition_preempted_units(
            [member_a, member_b, solo],
            {member_a: True, member_b: False, solo: True},
            tree_cache=None,
            backup_backend="none",
        )
        self.assertEqual([r.rid for r in requeue], ["solo"])
        self.assertEqual([r.rid for r in abort], ["a", "b"])
        self.assertIsNotNone(member_a.to_finish)
        self.assertIsNotNone(member_b.to_finish)

    def test_stream_output_and_auxiliary_helpers(self):
        live = SimpleNamespace(
            rid="live", finished=lambda: False, finished_output=False
        )
        overshoot = SimpleNamespace(
            rid="done", finished=lambda: True, finished_output=True
        )
        skipped = SimpleNamespace(
            rid="skip", finished=lambda: False, finished_output=False
        )
        bridge = MagicMock()
        bridge.ready_outputs.side_effect = lambda reqs: list(reqs)

        filtered = filter_ready_stream_reqs(
            bridge, [live, overshoot, skipped], is_generation=True, skip_req=skipped
        )
        self.assertEqual(filtered, [live])
        published = publish_stream_outputs(bridge, [live])
        self.assertEqual(published, [live])
        bridge.publish_outputs.assert_called_once_with([live])

        req_omni = SimpleNamespace(input_extra_infos={"omni_flow": {"k": 1}})
        with self.assertRaisesRegex(RuntimeError, "native numerical source binding"):
            validate_legacy_customized_tensor(req_omni, object())

        full_mode = SimpleNamespace(is_full=lambda: True)
        req_full = SimpleNamespace(
            input_extra_infos={},
            return_hidden_states=True,
            finished=lambda: False,
            is_retracted=False,
        )
        self.assertTrue(
            should_store_prefill_hidden_state(
                req_full,
                capture_hidden_mode=full_mode,
                should_commit_output=False,
                discard_finish_reason=None,
            )
        )
        self.assertFalse(
            should_store_prefill_hidden_state(
                req_full,
                capture_hidden_mode=full_mode,
                should_commit_output=True,
                discard_finish_reason="abort",
            )
        )

    def test_validate_sampling_history_ok_and_abort(self):
        retired = []
        scheduler = SimpleNamespace(
            model_config=SimpleNamespace(vocab_size=32),
            retire_unadmitted_request=lambda req: retired.append(req),
        )
        hooks = SchedulerRuntimeHooks(scheduler)
        valid_req = SimpleNamespace(
            rid="ok",
            input_extra_infos={},
            sampling_params=SimpleNamespace(),
            finished_reason=None,
            to_finish=None,
            grammar=None,
            queue_time_start=None,
            time_stats=SimpleNamespace(set_completion_time=lambda: None),
        )
        with patch(
            "sglang.srt.sampling.sampling_params.get_request_sampling_history_range",
            return_value=None,
        ):
            self.assertTrue(hooks.validate_sampling_history(valid_req))
        self.assertEqual(retired, [])

        bad_req = SimpleNamespace(
            rid="bad",
            input_extra_infos={},
            sampling_params=SimpleNamespace(),
            finished_reason=None,
            to_finish=None,
            grammar=object(),
            return_logprob=False,
            queue_time_start=None,
            time_stats=SimpleNamespace(set_completion_time=lambda: None),
        )
        bad_req.finish_outside_step = lambda reason: setattr(bad_req, "finished_reason", reason)
        with patch(
            "sglang.srt.sampling.sampling_params.get_request_sampling_history_range",
            side_effect=ValueError("bad sampling range"),
        ):
            self.assertFalse(hooks.validate_sampling_history(bad_req))
        self.assertIsNone(bad_req.grammar)
        self.assertIsNotNone(bad_req.finished_reason)
        self.assertEqual(retired, [bad_req])


if __name__ == "__main__":
    unittest.main()
