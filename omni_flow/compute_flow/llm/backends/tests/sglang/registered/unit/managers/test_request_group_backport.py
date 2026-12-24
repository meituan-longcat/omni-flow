"""Regression coverage for CFG fixes backported without the 0.5.18 runtime."""

from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from sglang.srt.managers.data_parallel_controller import (
    DataParallelController,
    DPBudget,
    LoadBalanceMethod,
)
from sglang.srt.integration.request_groups import (
    admission_units,
    expired_incomplete_groups,
    group_specs,
)
from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.integration.request_groups import propagate_group_finish
from sglang.srt.integration.group_scheduler import abort_queued_group
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers import data_parallel_controller as dpc
from sglang.srt.managers import io_struct


@pytest.fixture(autouse=True)
def runtime_context():
    publish(ServerArgs(model_path="dummy"), role="test")
    yield
    reset_context()



def request(rid, scope="call", name="cfg", size=2, priority=0):
    extra = (
        {}
        if name is None
        else {
            "group_name": name,
            "group_size": size,
            "group_scope": scope,
        }
    )
    req = SimpleNamespace(
        rid=rid,
        input_extra_infos=extra,
        session_id=None,
        session=None,
        session_params=None,
        routed_dp_rank=None,
        priority=priority,
        output_ids=[1],
        origin_input_ids=[1],
        sampling_params=SimpleNamespace(max_new_tokens=10),
        time_stats=SimpleNamespace(wait_queue_entry_time=1.0),
        finished_reason=None,
        to_finish=None,
        finished_len=None,
        weight_version_events=[],
        beam_group=None,
        grammar=None,
        input_ids=[1, 2, 3],
        kv=SimpleNamespace(holds_kv=False, holds_mamba=False),
    )
    req.get_group_specs = lambda: group_specs(req.input_extra_infos, req.session_id)
    req.finished = lambda: req.finished_reason is not None
    def _request_finish(reason):
        req.finished_reason = reason
    req.request_finish = _request_finish
    return req


def test_same_name_different_scopes_are_independent():
    a, b = request("a"), request("b", scope="other")
    assert Req.get_group_specs(a) != Req.get_group_specs(b)
    assert admission_units([a, b]) == ([], {})


def test_cross_session_siblings_share_explicit_scope():
    a, b = request("a"), request("b")
    a.session_id, b.session_id = "primary", "sibling"
    a.session = SimpleNamespace(session_id="primary")
    b.session = SimpleNamespace(session_id="sibling")
    assert Req.get_group_specs(a) == Req.get_group_specs(b)


@pytest.mark.parametrize(
    "extra",
    [
        {"group_name": "cfg"},
        {"group_size": 2},
        {"group_name": "cfg", "group_size": True},
        {"group_name": "cfg", "group_size": 2, "group_scope": ""},
        {"group_name": "cfg", "group_size": 2},
    ],
)
def test_invalid_metadata_rejected(extra):
    from sglang.srt.integration.group_dp_affinity import GroupDPAffinityMixin
    with pytest.raises(ValueError):
        group_specs(extra)
    # Routing must leave malformed metadata for the scheduler to reject.
    assert GroupDPAffinityMixin._group_dispatch_spec(
        SimpleNamespace(input_extra_infos=extra)) is None


def test_admission_preserves_first_member_position():
    single, a, b = request("single", name=None), request("a"), request("b")
    assert admission_units([single, a, b]) == ([(single,), (a, b)], {})
    assert admission_units([a, single, b]) == ([(a, b), (single,)], {})


@pytest.mark.parametrize("change", ["priority", "size", "overfull"])
def test_invalid_groups_are_rejected_as_a_unit(change):
    members = [request("a"), request("b")]
    if change == "priority":
        members[1].priority = 1
    elif change == "size":
        members[1].input_extra_infos["group_size"] = 3
    else:
        members.append(request("c"))
    units, invalid = admission_units(members)
    assert not units
    assert set(invalid) == {("call", "cfg")}


def test_timeout_counts_both_waiting_and_grammar_members():
    a, b = request("a"), request("b")
    assert expired_incomplete_groups([a], now=32, timeout=30) == {("call", "cfg")}
    assert not expired_incomplete_groups([a, b], now=32, timeout=30)


@pytest.mark.parametrize("reverse", [False, True])
def test_terminal_reason_finishes_every_sibling_without_another_forward(reverse):
    a, b, other = request("a"), request("b"), request("other", scope="other")
    terminal = object()
    a.finished_reason = terminal
    reqs = [b, a, other] if reverse else [a, b, other]
    propagate_group_finish(reqs)
    assert b.finished_reason is terminal
    assert b.to_finish is None
    assert b.finished_len == 1
    assert other.finished_reason is None


def test_final_group_oom_aborts_all_members_without_empty_pop():
    batch = ScheduleBatch.__new__(ScheduleBatch)
    batch.reqs = [request("a"), request("b")]
    batch.check_decode_mem = MagicMock(return_value=False)
    batch.release_req = MagicMock()
    batch.filter_batch = lambda *, keep_indices: setattr(
        batch, "reqs", [batch.reqs[i] for i in keep_indices]
    )
    retracted, _, aborted = batch.retract_decode(MagicMock())
    assert not retracted
    assert {req.rid for req in aborted} == {"a", "b"}
    assert batch.release_req.call_count == 2
    assert batch.reqs == []


@pytest.mark.parametrize(
    "method",
    ["round_robin_scheduler", "total_requests_scheduler", "total_tokens_scheduler"],
)
@pytest.mark.parametrize("explicit_rank", [None, 0, 1])
def test_dp_routing_pins_siblings_and_accounts_load(method, monkeypatch, explicit_rank):
    controller = DataParallelController.__new__(DataParallelController)
    controller.workers = [MagicMock(), MagicMock()]
    controller.status = [True, True]
    controller._active_workers = [0, 1]
    monkeypatch.setattr(io_struct, "_USE_PICKLE_IPC", True)
    controller.round_robin_counter = 0
    controller.dp_budget = DPBudget(2)
    controller.load_balance_method = {
        "round_robin_scheduler": LoadBalanceMethod.ROUND_ROBIN,
        "total_requests_scheduler": LoadBalanceMethod.TOTAL_REQUESTS,
        "total_tokens_scheduler": LoadBalanceMethod.TOTAL_TOKENS,
    }[method]
    controller.group_affinity_timeout = 30
    controller.group_affinity_capacity = 1
    a, b = request("a"), request("b")
    getattr(controller, method)(a)
    b.routed_dp_rank = explicit_rank  # A conflict must reject, never move resources.
    getattr(controller, method)(b)
    assert controller.workers[0].send_pyobj.call_count == 2
    controller.workers[1].send_pyobj.assert_not_called()
    assert bool(b.omni_admission_error) == (explicit_rank == 1)
    assert bool(controller._group_dp_affinity) == (explicit_rank == 1)
    if method != "round_robin_scheduler":
        assert controller.dp_budget.total_requests == [2, 0]
    if method == "total_tokens_scheduler":
        assert controller.dp_budget.total_tokens == [6, 0]


def test_affinity_capacity_preserves_existing_groups():
    from sglang.srt.integration.group_dp_affinity import GroupDPAffinityMixin

    controller = GroupDPAffinityMixin()
    controller.group_affinity_timeout = 30
    controller.group_affinity_capacity = 1
    a, other = request("a"), request("other", scope="other")
    controller._record_group_dispatch(a, 0)
    assert controller._group_capacity_error(other)
    assert controller._existing_group_target(request("b")) == 0


def test_expired_affinity_rejects_late_sibling_before_key_reuse(monkeypatch):
    from sglang.srt.integration import group_dp_affinity
    from sglang.srt.integration.group_dp_affinity import GroupDPAffinityMixin

    now = 10.0
    monkeypatch.setattr(group_dp_affinity.time, "monotonic", lambda: now)
    controller = GroupDPAffinityMixin()
    controller.group_affinity_timeout = 30
    controller.group_affinity_capacity = 2
    controller._record_group_dispatch(request("a"), 0)

    now = 40.1
    late = request("b")
    assert "routing expired" in controller._group_capacity_error(late)
    assert controller._existing_group_target(late) is None
    assert ("call", "cfg") in controller._group_dp_affinity


def test_disabled_scheduler_timeout_keeps_affinity_until_group_completes():
    from sglang.srt.integration.group_dp_affinity import GroupDPAffinityMixin

    controller = GroupDPAffinityMixin()
    controller.group_affinity_timeout = 0
    controller.group_affinity_capacity = 2
    controller._record_group_dispatch(request("a"), 0)
    assert controller._existing_group_target(request("b")) == 0


def scheduler_stub(**overrides):
    scheduler = SimpleNamespace(
        max_queued_requests=0, waiting_queue=[],
        grammar_manager=SimpleNamespace(grammar_queue=[], abort_requests=MagicMock()),
        enable_priority_scheduling=False,
        _release_aborted_request=MagicMock(),
        beam_coordinator=SimpleNamespace(retire_group=MagicMock()),
        disaggregation_mode=DisaggregationMode.NULL,
        _reject_prepared_request=MagicMock(),
        _send_request_rejection=MagicMock(),
        collect_inflight_reqs=lambda: [], chunked_req=None,
        request_bridge=None, mm_receiver=None, dllm_config=None,
        tree_cache=MagicMock(),
    )
    vars(scheduler).update(overrides)
    return scheduler


def test_conflicting_explicit_replica_rejected_before_resource_admission():
    from contextlib import ExitStack
    from sglang.srt.integration.group_dp_affinity import GroupDPAffinityMixin

    controller = GroupDPAffinityMixin()
    controller.group_affinity_timeout, controller.group_affinity_capacity = 30, 1
    controller._record_group_dispatch(request("a"), 0)
    conflicting = request("b")
    conflicting.routed_dp_rank = 1
    assert controller._existing_group_target(conflicting) == 0
    bridge = MagicMock()
    scheduler = scheduler_stub(chunked_prefill_size=None, request_bridge=bridge)
    with ExitStack() as cleanup:
        Scheduler._handle_generate_request(scheduler, conflicting, cleanup)
    scheduler._reject_prepared_request.assert_called_once_with(
        conflicting, conflicting.omni_admission_error, 400)
    bridge.admit.assert_not_called()
    # Rejection must not count as successful group dispatch or discard affinity.
    controller._record_group_dispatch(conflicting, 0)
    assert controller._existing_group_target(request("c")) == 0


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("missing_socket", [False, True])
def test_unavailable_dp_route_sends_only_rejection(grouped, missing_socket, monkeypatch):
    from contextlib import ExitStack

    monkeypatch.setattr(io_struct, "_USE_PICKLE_IPC", True)
    controller = DataParallelController.__new__(DataParallelController)
    unavailable, available = MagicMock(), MagicMock()
    controller.workers = [None if missing_socket else unavailable, available]
    controller._active_workers = [0, 1] if missing_socket else [1]
    controller.group_affinity_timeout, controller.group_affinity_capacity = 30, 1
    if grouped:
        controller._record_group_dispatch(request("a"), 0)
    req = request("b", name="cfg" if grouped else None)
    req.routed_dp_rank = 0
    # Bootstrap routing must not fall through to its now-unavailable target.
    req.bootstrap_room = 0
    controller.follow_bootstrap_room_scheduler(req)
    unavailable.send_pyobj.assert_not_called()
    available.send_pyobj.assert_called_once()
    assert available.send_pyobj.call_args.args == (req,)
    assert req.routed_dp_rank == 0
    assert req.omni_admission_error
    bridge = MagicMock()
    scheduler = scheduler_stub(chunked_prefill_size=None, request_bridge=bridge)
    with ExitStack() as cleanup:
        Scheduler._handle_generate_request(scheduler, req, cleanup)
    scheduler._reject_prepared_request.assert_called_once_with(
        req, req.omni_admission_error, 400)
    bridge.admit.assert_not_called()
    if grouped:
        assert controller._existing_group_target(request("c")) == 0


def test_queue_limit_includes_sibling_still_compiling_grammar():
    compiling, incoming = request("a"), request("b")
    compiling.grammar = Future()
    scheduler = scheduler_stub()
    scheduler.grammar_manager.grammar_queue = [compiling]
    assert Scheduler._abort_on_queued_limit(scheduler, incoming)
    assert compiling.grammar.cancelled()
    assert scheduler.grammar_manager.grammar_queue == []
    assert [call.args[0] for call in scheduler._reject_prepared_request.call_args_list] == [compiling, incoming]


def test_abort_queued_group_cancels_grammar_future_once():
    compiling = request("a")
    compiling.grammar = Future()
    scheduler = scheduler_stub()
    scheduler.grammar_manager.grammar_queue = [compiling]
    abort_queued_group(scheduler, [compiling], "abort", 503)
    assert compiling.grammar.cancelled()
    assert scheduler.grammar_manager.grammar_queue == []
    scheduler._reject_prepared_request.assert_called_once_with(compiling, "abort", 503)


@pytest.mark.parametrize('method', ['round_robin_scheduler', 'total_requests_scheduler', 'total_tokens_scheduler', 'follow_bootstrap_room_scheduler'])
@pytest.mark.parametrize('explicit_rank', [0, 1])
def test_dp_msgpack_preserves_group_metadata_and_rejection(method, monkeypatch, explicit_rank):
    from array import array
    from sglang.srt.sampling.sampling_params import SamplingParams

    monkeypatch.setattr(io_struct, '_USE_PICKLE_IPC', False)
    controller = DataParallelController.__new__(DataParallelController)
    controller.workers = [MagicMock(), MagicMock()]
    controller.status, controller._active_workers = [True, True], [0, 1]
    controller.round_robin_counter = 0
    controller.dp_budget = DPBudget(2)
    controller.load_balance_method = LoadBalanceMethod[method.removesuffix('_scheduler').upper()]
    controller.group_affinity_timeout, controller.group_affinity_capacity = 30, 1
    def wire_req(rid, scope='call'):
        req = io_struct.TokenizedGenerateReqInput(
            rid=rid, input_text=None, input_ids=array('q', [1, 2]), input_embeds=None,
            mm_inputs=None, token_type_ids=None, sampling_params=SamplingParams(),
            return_logprob=False, logprob_start_len=-1, top_logprobs_num=0,
            token_ids_logprob=None, stream=False, bootstrap_room=0,
            input_extra_infos={'group_name': 'g', 'group_scope': scope, 'group_size': 2},
        )
        req.wrap_pickle_fields()
        return req
    a, b = wire_req('a'), wire_req('b')
    getattr(controller, method)(a)
    # Fill affinity capacity with a partial group, then reject a different group.
    other = wire_req('other', 'other')
    getattr(controller, method)(other)
    assert other.omni_admission_error and len(controller._group_dp_affinity) == 1
    b.routed_dp_rank = explicit_rank
    getattr(controller, method)(b)
    decoded = [io_struct.msgpack_decode(call.args[0]) for worker in controller.workers for call in worker.send.call_args_list]
    by_rid = {obj.rid: obj for obj in decoded}
    assert by_rid['other'].omni_admission_error
    assert io_struct.unwrap_from_pickle(by_rid['b'].input_extra_infos) == io_struct.unwrap_from_pickle(a.input_extra_infos)
    assert [io_struct.msgpack_decode(call.args[0]).rid for call in controller.workers[0].send.call_args_list].count('b') == 1
    assert bool(by_rid['b'].omni_admission_error) == (explicit_rank == 1)
    assert bool(controller._group_dp_affinity) == (explicit_rank == 1)


def test_priority_eviction_rejects_complete_existing_group():
    a, b, incoming = request('a', priority=3), request('b', priority=3), request('new', name=None, priority=0)
    scheduler = scheduler_stub(max_queued_requests=2, waiting_queue=[a, b],
                               enable_priority_scheduling=True, schedule_low_priority_values_first=True)
    assert not Scheduler._abort_on_queued_limit(scheduler, incoming)
    assert scheduler.waiting_queue == []
    assert {call.args[0].rid for call in scheduler._reject_prepared_request.call_args_list} == {'a', 'b'}


@pytest.mark.parametrize('source', ['prealloc', 'transfer', 'retracted'])
def test_disagg_decode_cancellation_finds_group_in_each_queue(source, monkeypatch):
    from sglang.srt.disaggregation.decode import DecodePreallocQueue, DecodeTransferQueue
    from sglang.srt.managers.scheduler_components.request_list import IndexedReqList, ListKind

    a, b = request('a'), request('b')
    a.tokenizer_ipc_name = b.tokenizer_ipc_name = None
    a.owner_list = b.owner_list = None
    wrapped_a = SimpleNamespace(req=a, kv_receiver=MagicMock(), host_staged=False)
    wrapped_b = SimpleNamespace(req=b, kv_receiver=MagicMock(), host_staged=False)
    prealloc_q = object.__new__(DecodePreallocQueue)
    transfer_q = object.__new__(DecodeTransferQueue)
    aborted_retracted = []
    retirer = SimpleNamespace(abort=lambda req, **kwargs: (retracted_list._leave([req]), aborted_retracted.append(req)))
    prealloc_list = IndexedReqList(ListKind.PD_PREALLOC, abort=prealloc_q._abort_prealloc, req_of=lambda x: x.req)
    retracted_list = IndexedReqList(ListKind.PD_RETRACTED, abort=prealloc_q._abort_retracted)
    held_list = IndexedReqList(ListKind.PD_HELD, abort=prealloc_q._abort_held)
    transfer_list = IndexedReqList(ListKind.PD_RECEIVING, abort=transfer_q._abort_receiving, req_of=lambda x: x.req)
    releasing_list = IndexedReqList(ListKind.PD_RELEASING)
    prealloc_q.queue = prealloc_list
    prealloc_q.retracted_queue = retracted_list
    prealloc_q.held_rebootstrap_reqs = held_list
    transfer_q.queue = transfer_list
    transfer_q._deferred_releases = releasing_list
    if source == 'prealloc':
        prealloc_list._join([wrapped_a])
    elif source == 'transfer':
        transfer_list._join([wrapped_a])
    else:
        retracted_list._join([a])
    transfer_list._join([wrapped_b])
    scheduler = scheduler_stub(disaggregation_mode=DisaggregationMode.DECODE,
        request_retirer=retirer,
        disagg_decode_prealloc_queue=prealloc_q,
        disagg_decode_transfer_queue=transfer_q)
    prealloc_q.scheduler = scheduler
    transfer_q.scheduler = scheduler
    scheduler.request_lists = lambda: {
        **prealloc_q.request_lists(),
        **transfer_q.request_lists(),
    }
    Scheduler.abort_request(scheduler, io_struct.AbortReq(rid='a'))
    wrapped_b.kv_receiver.abort.assert_called_once()
    if source == 'retracted':
        assert list(scheduler.disagg_decode_prealloc_queue.retracted_queue) == []
        assert aborted_retracted == [a]
    else:
        wrapped_a.kv_receiver.abort.assert_called_once()


def test_disagg_prefill_cancellation_finds_bootstrap_sibling():
    from sglang.srt.disaggregation.prefill import PrefillBootstrapQueue
    from sglang.srt.managers.scheduler_components.request_list import IndexedReqList, ListKind
    a, b = request('a'), request('b')
    a.owner_list = b.owner_list = None
    a.disagg_kv_sender, b.disagg_kv_sender = MagicMock(), MagicMock()
    boot_q = object.__new__(PrefillBootstrapQueue)
    boot_list = IndexedReqList(ListKind.PD_BOOTSTRAP, abort=boot_q._abort)
    boot_q.queue = boot_list
    boot_list._join([a])
    scheduler = scheduler_stub(disaggregation_mode=DisaggregationMode.PREFILL,
        disagg_prefill_bootstrap_queue=boot_q)
    transfer_list = IndexedReqList(
        ListKind.PD_SENDING,
        abort=lambda recv_req: Scheduler._abort_prefill_transfer(scheduler, recv_req),
    )
    transfer_list._join([b])
    scheduler.disagg_prefill_transfer_queue = transfer_list
    scheduler.request_lists = lambda: {
        ListKind.PD_BOOTSTRAP: boot_list,
        ListKind.PD_SENDING: transfer_list,
    }
    Scheduler.abort_request(scheduler, io_struct.AbortReq(rid='a'))
    a.disagg_kv_sender.abort.assert_called_once()
    b.disagg_kv_sender.abort.assert_called_once()


def test_group_queue_overflow_rejects_incoming_siblings_before_priority_eviction():
    resident = request('resident', name=None, priority=9)
    a, b = request('a'), request('b')
    scheduler = scheduler_stub(max_queued_requests=2, waiting_queue=[resident, a],
                               enable_priority_scheduling=True, schedule_low_priority_values_first=True)
    assert Scheduler._abort_on_queued_limit(scheduler, b)
    assert scheduler.waiting_queue == [resident]
    assert {call.args[0].rid for call in scheduler._reject_prepared_request.call_args_list} == {'a', 'b'}


def test_terminal_propagation_preserves_member_abort_and_committed_length():
    a, b = request('a'), request('b')
    a.finished_reason, b.to_finish = object(), object()
    own_abort = b.to_finish
    b.finished_len = 0
    propagate_group_finish([a, b])
    assert b.finished_reason is own_abort and b.finished_len == 0


@pytest.mark.parametrize("scope,session_id,session_param,expected", [
    ("explicit", "session", "params", ("explicit", "cfg")),
    (None, "session", "params", ("session", "cfg")),
    (None, None, "params", ("params", "cfg")),
])
@pytest.mark.parametrize("size", [1, 2])
def test_dp_group_scope_precedence_and_singleton_policy(scope, session_id, session_param, expected, size):
    from sglang.srt.integration.group_dp_affinity import GroupDPAffinityMixin
    req = request("member", scope=scope, size=size)
    req.session_id = session_id
    req.session_params = SimpleNamespace(id=session_param)
    original = dict(req.input_extra_infos)
    result = GroupDPAffinityMixin._group_dispatch_spec(req)
    assert result == ((expected, size) if size > 1 else None)
    assert req.input_extra_infos == original
