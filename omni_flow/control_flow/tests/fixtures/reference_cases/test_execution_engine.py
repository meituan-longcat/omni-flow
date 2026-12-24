from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, patch

from omni_flow.control_flow.execution import ControlFlowEngine
from omni_flow.control_flow.execution import current_forward_invocation
from omni_flow.control_flow.execution.coordinator import NodeExecutionCoordinator
from omni_flow.control_flow.graph.compiler import compile_graph
from omni_flow.control_flow.graph.graph_parser import (
    Dependency,
    Graph,
    GraphCallNode,
    InterfaceNode,
    LoadBalanceInfo,
)
from omni_flow.control_flow.protocol import (
    ActivationOutcome,
    LeaseSeal,
    LeaseSealBatch,
    RequestKey,
    ResultKind,
    TerminalStatus,
)
from omni_flow.control_flow.transport import InMemoryTransport
from omni_flow.control_flow import timeline
from omni_flow.control_flow.timeline.recorder import TimelineRecorder


def dep(source: str, source_field: str, target: str) -> Dependency:
    return Dependency(source=source, source_output=source_field, local_name=target)


def external(name: str) -> Dependency:
    marker = f'Placeholder(name="{name}")'
    return Dependency(source=marker, local_name=marker)


def n(name: str) -> str:
    return f"worker.interface.{name}"


ROOT = "entry.graph_call.run"


def iface(name: str, *groups, abc=None, slb=False) -> InterfaceNode:
    return InterfaceNode(
        role="worker",
        interface_name=name,
        inputs_or=[list(group) for group in groups],
        activate_by_count=dict(abc or {}),
        load_balance=(
            LoadBalanceInfo("SessionLoadBalance", {"keep_sequential_order": True})
            if slb else None
        ),
    )


def make_plan(*interfaces: InterfaceNode, waits=(), finishes=()):
    call = GraphCallNode(
        role="entry",
        call_name="run",
        inputs_or=[[external("request")]],
        wait_outputs_or=[list(group) for group in waits],
        finish_flags_or=[list(group) for group in finishes],
    )
    graph = Graph(
        roles=["entry", "worker"],
        interface_nodes={item.full_name: item for item in interfaces},
        graph_call_nodes={call.full_name: call},
        all_nodes=[call, *interfaces],
    )
    return compile_graph(graph)


def run(coro):
    return asyncio.run(asyncio.wait_for(coro, 3.0))


async def _linear():
    a = iface("a", [dep(ROOT, "request", "request")])
    b = iface("b", [dep(n("a"), "a_out", "a_out")])
    plan = make_plan(a, b, waits=([dep(n("b"), "answer", "answer")],))
    seen = []
    engine = ControlFlowEngine(
        plan,
        {
            n("a"): lambda value: {"a_out": value["request"] + 1},
            n("b"): lambda value: seen.append(value) or {"answer": value["a_out"] * 2},
        },
    )
    handle = await engine.start_graph_call(RequestKey("s", "linear"), ROOT, {"request": 4})
    results = await handle.wait()
    assert seen == [{"a_out": 5}]
    assert [item.kind for item in results] == [ResultKind.WAIT, ResultKind.SYSTEM_FINISH]
    assert results[0].data == {"answer": 10}
    assert results[-1].terminal_status is TerminalStatus.SUCCEEDED


def test_linear_graph_is_driven_from_an_empty_path_to_one_system_finish():
    run(_linear())


def test_legacy_one_argument_mark_terminal_hook_keeps_terminal_cleanup():
    class LegacyTerminalHookTransport(InMemoryTransport):
        # This was the valid optional-hook signature before fbb1934b.
        def mark_terminal(self, request):
            super().mark_terminal(request)

    async def scenario():
        worker = iface("legacy_terminal", [
            dep(ROOT, "request", "request")
        ])
        plan = make_plan(
            worker,
            waits=([dep(n("legacy_terminal"), "answer", "answer")],),
        )
        transport = LegacyTerminalHookTransport()
        finalizers = []
        engine = ControlFlowEngine(
            plan,
            {
                n("legacy_terminal"): lambda value: {
                    "answer": value["request"]
                }
            },
            transport=transport,
        )
        request = RequestKey("legacy-transport", "terminal-hook")
        handle = await engine.start_graph_call(
            request,
            ROOT,
            {"request": 1},
            pre_finish_finalizers=(lambda: finalizers.append(request),),
        )

        results = await asyncio.wait_for(handle.wait(), 1.0)
        assert results[-1].kind is ResultKind.SYSTEM_FINISH
        await handle.drain()
        assert finalizers == [request]
        await engine.close()

    run(scenario())


def test_coordinator_completion_is_scoped_to_its_bound_request():
    async def scenario():
        request = RequestKey("coordinator", "request")
        runtime = AsyncMock()
        runtime.complete_activation.return_value = ()
        context = AsyncMock()
        context.request = request
        coordinator = NodeExecutionCoordinator(context, n("coordinator"), runtime)
        coordinator._run_actions = AsyncMock()

        await coordinator.complete(
            "activation-id",
            ActivationOutcome.CANCELLED,
            "request fenced",
        )

        runtime.complete_activation.assert_awaited_once_with(
            "activation-id",
            ActivationOutcome.CANCELLED,
            "request fenced",
            expected_request=request,
        )
        coordinator._run_actions.assert_awaited_once_with(())

    run(scenario())


async def _shared_runtime_preserves_request_dynamic_paths():
    select = iface("select", [dep(ROOT, "request", "request")])
    left = iface("left", [dep(n("select"), "left", "value")])
    right = iface("right", [dep(n("select"), "right", "value")])
    plan = make_plan(
        select,
        left,
        right,
        waits=(
            [dep(n("left"), "answer", "answer")],
            [dep(n("right"), "answer", "answer")],
        ),
    )
    calls: list[tuple[str, str]] = []
    both_entered = asyncio.Event()
    release = asyncio.Event()

    def choose(payload):
        side, value = payload["request"]
        return {side: value}

    def visit(side):
        async def forward(payload):
            calls.append((side, payload["value"]))
            if len(calls) == 2:
                both_entered.set()
            await release.wait()
            return {"answer": f"{side}:{payload['value']}"}
        return forward

    engine = ControlFlowEngine(
        plan,
        {
            n("select"): choose,
            n("left"): visit("left"),
            n("right"): visit("right"),
        },
    )
    left_handle, right_handle = await asyncio.gather(
        engine.start_graph_call(
            RequestKey("dynamic-left", "request"), ROOT, {"request": ("left", "A")}
        ),
        engine.start_graph_call(
            RequestKey("dynamic-right", "request"), ROOT, {"request": ("right", "B")}
        ),
    )
    left_context = left_handle._context
    right_context = right_handle._context

    # The executor is shared, but each request activates only its selected
    # branch.  Static handlers for the other branch remain state-free.
    for node in (n("select"), n("left"), n("right")):
        assert (
            left_context.coordinators[node].runtime
            is right_context.coordinators[node].runtime
        )

    await asyncio.wait_for(both_entered.wait(), 1.0)
    try:
        assert n("left") in left_context._started_coordinators
        assert n("right") in right_context._started_coordinators
    finally:
        release.set()

    left_results, right_results = await asyncio.gather(
        left_handle.wait(), right_handle.wait()
    )
    assert sorted(calls) == [("left", "A"), ("right", "B")]
    assert [item.data for item in left_results if item.kind is ResultKind.WAIT] == [
        {"answer": "left:A"}
    ]
    assert [item.data for item in right_results if item.kind is ResultKind.WAIT] == [
        {"answer": "right:B"}
    ]
    await asyncio.gather(left_context._finish_task, right_context._finish_task)
    await engine.shutdown()


def test_shared_runtime_preserves_request_dynamic_paths():
    run(_shared_runtime_preserves_request_dynamic_paths())


async def _shared_runtime_acquire_rolls_back_if_binding_construction_fails():
    step = iface("binding_failure", [dep(ROOT, "request", "request")])
    plan = make_plan(step)
    engine = ControlFlowEngine(plan, {n("binding_failure"): lambda _: None})
    with patch(
        "omni_flow.control_flow.execution.engine.NodeExecutionCoordinator",
        side_effect=RuntimeError("binding construction failed"),
    ):
        try:
            await engine.start_graph_call(
                RequestKey("binding-failure", "request"),
                ROOT,
                {"request": "value"},
            )
        except RuntimeError as exc:
            assert "binding construction failed" in str(exc)
        else:
            raise AssertionError("binding construction unexpectedly succeeded")
    assert engine._runtime_pool
    assert all(entry.users == 0 for entry in engine._runtime_pool.values())
    await engine.shutdown()


def test_shared_runtime_acquire_rolls_back_if_binding_construction_fails():
    run(_shared_runtime_acquire_rolls_back_if_binding_construction_fails())


async def _shared_runtime_isolates_failure_and_future_requests():
    step = iface("shared_failure", [dep(ROOT, "request", "request")])
    plan = make_plan(step, waits=([dep(n("shared_failure"), "answer", "answer")],))

    def forward(payload):
        if payload["request"] == "fail":
            raise RuntimeError("isolated failure")
        return {"answer": payload["request"]}

    engine = ControlFlowEngine(plan, {n("shared_failure"): forward})
    failed, peer = await asyncio.gather(
        engine.start_graph_call(
            RequestKey("failure-a", "request"), ROOT, {"request": "fail"}
        ),
        engine.start_graph_call(
            RequestKey("failure-b", "request"), ROOT, {"request": "peer"}
        ),
    )
    shared = failed._context.coordinators[n("shared_failure")].runtime
    assert shared is peer._context.coordinators[n("shared_failure")].runtime

    failed_results, peer_results = await asyncio.gather(failed.wait(), peer.wait())
    assert failed_results[-1].kind is ResultKind.ERROR
    assert "isolated failure" in failed_results[-1].error
    assert [item.data for item in peer_results if item.kind is ResultKind.WAIT] == [
        {"answer": "peer"}
    ]
    await asyncio.gather(
        failed._context._finish_task, peer._context._finish_task
    )
    assert shared._task is not None and not shared._task.done()

    later = await engine.start_graph_call(
        RequestKey("failure-c", "request"), ROOT, {"request": "later"}
    )
    assert later._context.coordinators[n("shared_failure")].runtime is shared
    later_results = await later.wait()
    assert [item.data for item in later_results if item.kind is ResultKind.WAIT] == [
        {"answer": "later"}
    ]
    await later._context._finish_task
    await engine.shutdown()
    assert shared._task is not None and shared._task.done()
    # Shutdown is idempotent and terminal: a stopped engine must not silently
    # recreate process-lifetime reducers for a later request.
    await engine.shutdown()
    try:
        await engine.start_graph_call(
            RequestKey("failure-after-shutdown", "request"),
            ROOT,
            {"request": "too-late"},
        )
    except RuntimeError as exc:
        assert "shut down" in str(exc)
    else:
        raise AssertionError("engine accepted a graph call after shutdown")


def test_shared_runtime_isolates_failure_and_future_requests():
    run(_shared_runtime_isolates_failure_and_future_requests())


async def _shared_runtime_cancel_does_not_cancel_peer():
    step = iface("shared_cancel", [dep(ROOT, "request", "request")])
    plan = make_plan(step, waits=([dep(n("shared_cancel"), "answer", "answer")],))
    blocked = asyncio.Event()

    async def forward(payload):
        if payload["request"] == "blocked":
            blocked.set()
            await asyncio.Event().wait()
        return {"answer": payload["request"]}

    engine = ControlFlowEngine(plan, {n("shared_cancel"): forward})
    victim, peer = await asyncio.gather(
        engine.start_graph_call(
            RequestKey("cancel-a", "request"), ROOT, {"request": "blocked"}
        ),
        engine.start_graph_call(
            RequestKey("cancel-b", "request"), ROOT, {"request": "peer"}
        ),
    )
    await asyncio.wait_for(blocked.wait(), 1.0)
    shared = victim._context.coordinators[n("shared_cancel")].runtime
    await victim.cancel("test cancellation")
    victim_results, peer_results = await asyncio.gather(victim.wait(), peer.wait())
    assert victim_results[-1].kind is ResultKind.ERROR
    assert victim_results[-1].data["cancelled"] is True
    assert [item.data for item in peer_results if item.kind is ResultKind.WAIT] == [
        {"answer": "peer"}
    ]
    await asyncio.gather(
        victim._context._finish_task, peer._context._finish_task
    )
    assert shared._task is not None and not shared._task.done()
    await engine.shutdown()
    assert shared._task.done()


def test_shared_runtime_cancel_does_not_cancel_peer():
    run(_shared_runtime_cancel_does_not_cancel_peer())


async def _cancel_probe_blocks_forward_before_activation_business():
    step = iface("step", [dep(ROOT, "request", "request")])
    plan = make_plan(step)
    calls = []
    probes = []

    def probe(request):
        probes.append(request)
        return True

    engine = ControlFlowEngine(
        plan,
        {n("step"): lambda value: calls.append(value) or {}},
        cancel_probe_fn=probe,
    )
    request = RequestKey("cancelled-session", "cancelled-gc")
    handle = await engine.start_graph_call(request, ROOT, {"request": 1})
    results = await handle.wait()
    assert probes == [request]
    assert calls == []
    assert results[-1].kind is ResultKind.ERROR
    assert results[-1].data["cancelled"] is True


def test_cancel_tombstone_probe_blocks_business_before_forward():
    run(_cancel_probe_blocks_forward_before_activation_business())


async def _cancel_probe_failure_is_fail_closed():
    step = iface("step", [dep(ROOT, "request", "request")])
    plan = make_plan(step)
    calls = []

    def unavailable(_request):
        raise ConnectionError("redis unavailable")

    engine = ControlFlowEngine(
        plan,
        {n("step"): lambda value: calls.append(value) or {}},
        cancel_probe_fn=unavailable,
    )
    handle = await engine.start_graph_call(
        RequestKey("session", "redis-failure"), ROOT, {"request": 1}
    )
    results = await handle.wait()
    assert calls == []
    assert results[-1].kind is ResultKind.ERROR
    assert "cancel tombstone lookup failed" in results[-1].error


def test_cancel_tombstone_probe_failure_does_not_run_business():
    run(_cancel_probe_failure_is_fail_closed())


async def _first_frame():
    release = asyncio.Event()
    downstream = asyncio.Event()

    async def generate(_):
        yield {"piece": 1}
        await release.wait()
        yield {"piece": 2}

    def consume(value):
        downstream.set()
        return {"answer": value["piece"]}

    a = iface("a", [dep(ROOT, "request", "request")])
    b = iface("b", [dep(n("a"), "piece", "piece")])
    plan = make_plan(a, b, waits=([dep(n("b"), "answer", "answer")],))
    engine = ControlFlowEngine(plan, {n("a"): generate, n("b"): consume})
    handle = await engine.start_graph_call(RequestKey("s", "first"), ROOT, {"request": 1})
    await asyncio.wait_for(downstream.wait(), 0.5)
    assert not handle.results or handle.results[0].data == {"answer": 1}
    release.set()
    results = await handle.wait()
    assert [item.kind for item in results].count(ResultKind.SYSTEM_FINISH) == 1


def test_first_generator_frame_is_sent_before_requesting_the_second():
    run(_first_frame())


async def _request_timeline_execution_path():
    request = RequestKey("timeline-session", "timeline-gc")
    trace_id = "timeline-session:timeline-gc"
    recorder = TimelineRecorder("worker")
    timeline.set_recorder(recorder)
    recorder.begin_profile_session("profile")
    try:
        a = iface("a", [dep(ROOT, "request", "request")])
        b = iface("b", [dep(n("a"), "piece", "piece")])
        plan = make_plan(
            a, b, waits=([dep(n("b"), "answer", "answer")],)
        )

        async def generate(value):
            await asyncio.sleep(0)
            yield {"piece": value["request"]}

        engine = ControlFlowEngine(
            plan,
            {
                n("a"): generate,
                n("b"): lambda value: {"answer": value["piece"] * 2},
            },
        )
        handle = await engine.start_graph_call(
            request,
            ROOT,
            {"request": 3},
            user_meta={
                "_tl_request_trace_id": trace_id,
                "_tl_request_id": "business-request",
            },
        )
        await handle.wait()

        dumped = recorder.request_trace(trace_id)
        assert dumped is not None
        assert dumped["session_id"] == request.session_id
        assert dumped["request_id"] == "business-request"
        spans = [
            span for span in dumped["spans"]
            if span["span_key"]["node"] in {n("a"), n("b")}
        ]
        assert {span["span_key"]["node"] for span in spans} == {n("a"), n("b")}
        tags = {
            span["span_key"]["node"]: [event["tag"] for event in span["events"]]
            for span in spans
        }
        assert tags[n("a")][0:4] == [
            "_start", "_dep_ready", "_activate", "_iface_begin",
        ]
        assert "_yield" in tags[n("a")]
        assert "_send_begin" in tags[n("a")]
        assert "_send_done" in tags[n("a")]
        assert tags[n("a")][-2:] == ["_iface_end", "_end"]
        first_span = next(
            span for span in spans if span["span_key"]["node"] == n("a")
        )
        value_names = {name for name, _value in first_span["values"]}
        assert "first_generator_ready_queue_wait_ms" in value_names
        assert "first_frame_transport_round_trip_ms" in value_names
        assert first_span["remote_send_wall"] is not None
        assert first_span["arrive_wall"] is not None
    finally:
        recorder.end_profile_session("profile")
        recorder.stop()
        timeline.config.set_enabled(False)
        timeline.config.set_request_trace_enabled(False)


def test_request_timeline_is_wired_through_real_execution_and_transport():
    run(_request_timeline_execution_path())


async def _diamond():
    left = iface("left", [dep(ROOT, "request", "request")])
    right = iface("right", [dep(ROOT, "request", "request")])
    join = iface(
        "join",
        [dep(n("left"), "left", "left"), dep(n("right"), "right", "right")],
    )
    plan = make_plan(left, right, join, waits=([dep(n("join"), "answer", "answer")],))
    calls = []
    engine = ControlFlowEngine(plan, {
        n("left"): lambda value: {"left": value["request"] + 1},
        n("right"): lambda value: {"right": value["request"] + 2},
        n("join"): lambda value: calls.append(value) or {"answer": value["left"] + value["right"]},
    })
    handle = await engine.start_graph_call(RequestKey("s", "diamond"), ROOT, {"request": 3})
    results = await handle.wait()
    assert calls == [{"left": 4, "right": 5}]
    assert results[0].data == {"answer": 9}


def test_prefix_diamond_automatically_declares_and_seals_root_leases():
    run(_diamond())


async def _nested_multi_activation_slot():
    d = iface("d", [dep(ROOT, "request", "request")])
    h = iface("h", [dep(n("d"), "d", "d")])
    k = iface("k", [dep(ROOT, "request", "request")])
    join = iface(
        "join",
        [dep(n("h"), "h", "h"), dep(n("k"), "k", "k")],
    )
    plan = make_plan(d, h, k, join, waits=([dep(n("join"), "answer", "answer")],))

    def split(value):
        return ({"d": value["request"]}, {"d": value["request"] + 1})

    received = []
    engine = ControlFlowEngine(plan, {
        n("d"): split,
        n("h"): lambda value: {"h": value["d"]},
        n("k"): lambda value: {"k": value["request"] * 10},
        n("join"): lambda value: received.append(value) or {"answer": sum(value["h"]) + value["k"]},
    })
    handle = await engine.start_graph_call(RequestKey("s", "nested"), ROOT, {"request": 2})
    results = await handle.wait()
    assert received == [{"h": [2, 3], "k": 20}]
    assert results[0].data == {"answer": 25}


def test_nested_lease_keeps_two_inner_activations_in_one_outer_slot():
    run(_nested_multi_activation_slot())


async def _overlapping():
    b = iface("b", [dep(ROOT, "request", "request")])
    c = iface("c", [dep(ROOT, "request", "request")])
    d = iface("d", [dep(n("b"), "b", "b"), dep(n("c"), "c", "c")])
    e = iface("e", [dep(n("c"), "c", "c")])
    f = iface("f", [dep(n("d"), "d", "d"), dep(n("e"), "e", "e")])
    plan = make_plan(b, c, d, e, f, waits=([dep(n("f"), "answer", "answer")],))
    calls = []
    engine = ControlFlowEngine(plan, {
        n("b"): lambda _: {"b": 2},
        n("c"): lambda _: {"c": 3},
        n("d"): lambda value: {"d": value["b"] + value["c"]},
        n("e"): lambda value: {"e": value["c"] * 2},
        n("f"): lambda value: calls.append(value) or {"answer": value["d"] + value["e"]},
    })
    handle = await engine.start_graph_call(RequestKey("s", "overlap"), ROOT, {"request": 1})
    results = await handle.wait()
    assert calls == [{"d": 5, "e": 6}]
    assert results[0].data == {"answer": 11}


def test_overlapping_diamonds_share_the_compiled_outer_occurrence():
    run(_overlapping())


async def _slb():
    source = iface("source", [dep(ROOT, "request", "request")])
    ordered = iface("ordered", [dep(n("source"), "value", "value")], slb=True)
    plan = make_plan(source, ordered, waits=([dep(n("ordered"), "answer", "answer")],))
    release = asyncio.Event()
    entered_zero = asyncio.Event()
    order = []

    async def consume(value):
        order.append(value["value"])
        if value["value"] == 0:
            entered_zero.set()
            await release.wait()
        return {"answer": value["value"]}

    engine = ControlFlowEngine(plan, {
        n("source"): lambda _: ({"value": 0}, {"value": 1}),
        n("ordered"): consume,
    })
    handle = await engine.start_graph_call(RequestKey("s", "slb"), ROOT, {"request": 1})
    await entered_zero.wait()
    await asyncio.sleep(0)
    assert order == [0]
    release.set()
    await handle.wait()
    assert order == [0, 1]


def test_slb_c1_ready_early_waits_for_c0_activation_settlement():
    run(_slb())


def test_same_source_target_prefix_and_direct_groups_have_independent_order_lanes():
    source = iface("source", [dep(ROOT, "request", "request")])
    sibling = iface("sibling", [dep(ROOT, "request", "request")])
    sink = iface(
        "sink",
        [
            dep(n("source"), "prefix_a", "prefix_a"),
            dep(n("sibling"), "prefix_b", "prefix_b"),
        ],
        [
            dep(n("source"), "direct_x", "direct_x"),
            dep(n("source"), "direct_y", "direct_y"),
        ],
        slb=True,
    )
    engine = ControlFlowEngine(make_plan(source, sibling, sink), {})

    routes = [
        route
        for route in engine.routes_from(n("source"))
        if route.target_node == n("sink")
    ]
    lanes_by_group = {route.group_id: route.order_lane_id for route in routes}

    assert set(lanes_by_group) == {"input_0", "input_1"}
    assert lanes_by_group["input_0"] != lanes_by_group["input_1"]
    assert lanes_by_group == {
        "input_0": f'{n("source")}->{n("sink")}#input_0',
        "input_1": f'{n("source")}->{n("sink")}#input_1',
    }


async def _direct_group_does_not_wait_for_parallel_prefix_group():
    release_sibling = asyncio.Event()
    direct_entered = asyncio.Event()
    sink_inputs = []

    async def sibling(_):
        await release_sibling.wait()
        return {"prefix_c": 3}

    def consume(value):
        sink_inputs.append(value)
        if {"direct_x", "direct_y"} <= value.keys():
            direct_entered.set()
        return {"answer": len(sink_inputs)}

    source = iface("source", [dep(ROOT, "request", "request")])
    other = iface("sibling", [dep(ROOT, "request", "request")])
    sink = iface(
        "sink",
        [
            dep(n("source"), "prefix_a", "prefix_a"),
            dep(n("source"), "prefix_b", "prefix_b"),
            dep(n("sibling"), "prefix_c", "prefix_c"),
        ],
        [
            dep(n("source"), "direct_x", "direct_x"),
            dep(n("source"), "direct_y", "direct_y"),
        ],
        slb=True,
    )
    plan = make_plan(
        source,
        other,
        sink,
        waits=([dep(n("sink"), "answer", "answer")],),
    )
    engine = ControlFlowEngine(plan, {
        n("source"): lambda _: (
            {"prefix_a": 1},
            {"prefix_b": 2, "direct_x": 10, "direct_y": 20},
        ),
        n("sibling"): sibling,
        n("sink"): consume,
    })
    handle = await engine.start_graph_call(
        RequestKey("s", "independent-groups"), ROOT, {"request": 1}
    )

    # The direct group is complete on source frame 1.  It must run while the
    # prefix group is still missing its sibling contribution.
    await asyncio.wait_for(direct_entered.wait(), 0.5)
    assert sink_inputs == [{"direct_x": 10, "direct_y": 20}]

    release_sibling.set()
    results = await handle.wait()
    assert sink_inputs == [
        {"direct_x": 10, "direct_y": 20},
        {"prefix_a": 1, "prefix_b": 2, "prefix_c": 3},
    ]
    assert results[-1].terminal_status is TerminalStatus.SUCCEEDED


def test_direct_group_activation_does_not_wait_for_same_target_prefix_group():
    run(_direct_group_does_not_wait_for_parallel_prefix_group())


async def _abc_across_occurrences_empty_lcp():
    left = iface("left", [dep(ROOT, "request", "request")])
    right = iface("right", [dep(ROOT, "request", "request")])
    abc = iface(
        "abc",
        [dep(n("left"), "x", "x")],
        [dep(n("right"), "y", "y")],
        abc={"x": 2, "y": 2},
    )
    plan = make_plan(left, right, abc, waits=([dep(n("abc"), "answer", "answer")],))
    bases = []

    def merge(value):
        bases.append(current_forward_invocation().base_path)
        return {"answer": sum(value["x"]) + sum(value["y"])}

    engine = ControlFlowEngine(plan, {
        n("left"): lambda value: {"x": value["request"]},
        n("right"): lambda value: {"y": value["request"] * 10},
        n("abc"): merge,
    })
    handle = await engine.start_graph_call(
        RequestKey("s", "abc"), ROOT, ({"request": 1}, {"request": 2})
    )
    results = await handle.wait()
    assert bases == [()]
    assert results[0].data == {"answer": 33}


def test_abc_accumulates_across_root_occurrences_and_can_fold_to_empty_path():
    run(_abc_across_occurrences_empty_lcp())


async def _failure_and_cancel():
    broken = iface("broken", [dep(ROOT, "request", "request")])
    plan = make_plan(broken)

    def fail(_):
        raise ValueError("boom")

    failed_engine = ControlFlowEngine(plan, {n("broken"): fail})
    failed = await failed_engine.start_graph_call(
        RequestKey("s", "failed"), ROOT, {"request": 1}
    )
    failed_results = await failed.wait()
    assert [item.kind for item in failed_results] == [ResultKind.ERROR]
    assert failed_results[0].error == "ValueError: boom"
    assert failed_results[0].data["exception_type"] == "ValueError"
    assert failed_results[0].data["message"] == "boom"
    assert "ValueError: boom" in failed_results[0].data["traceback"]
    assert not any(
        item.kind is ResultKind.SYSTEM_FINISH for item in failed_results
    )

    entered = asyncio.Event()

    async def block(_):
        entered.set()
        await asyncio.Event().wait()

    cancel_engine = ControlFlowEngine(plan, {n("broken"): block})
    cancelled = await cancel_engine.start_graph_call(
        RequestKey("s", "cancelled"), ROOT, {"request": 1}
    )
    await entered.wait()
    await cancelled.cancel("stop")
    cancelled_results = await cancelled.wait()
    assert [item.kind for item in cancelled_results] == [ResultKind.ERROR]
    assert cancelled_results[0].error == "stop"
    assert cancelled_results[0].data["cancelled"] is True
    assert not any(
        item.kind is ResultKind.SYSTEM_FINISH for item in cancelled_results
    )


def test_error_and_cancel_end_without_system_finish():
    run(_failure_and_cancel())


async def _impossible(zero_data: bool):
    left = iface("left", [dep(ROOT, "request", "request")])
    right = iface("right", [dep(ROOT, "request", "request")])
    join = iface(
        "join",
        [dep(n("left"), "left", "left"), dep(n("right"), "right", "right")],
    )
    plan = make_plan(left, right, join, waits=([dep(n("join"), "answer", "answer")],))
    engine = ControlFlowEngine(plan, {
        n("left"): (lambda _: None) if zero_data else (lambda _: {"left": 1}),
        n("right"): lambda _: None,
        n("join"): lambda value: {"answer": value},
    })
    handle = await engine.start_graph_call(
        RequestKey("s", f"impossible-{zero_data}"), ROOT, {"request": 1}
    )
    results = await handle.wait()
    assert [item.kind for item in results] == [ResultKind.SYSTEM_FINISH]
    assert handle._context._open_leases == {}


def test_prefix_zero_data_impossible_closes_all_framework_leases():
    run(_impossible(True))


def test_prefix_partial_data_impossible_closes_all_framework_leases():
    run(_impossible(False))


async def _cancel_nested_lease():
    class ObserveFenceOrderingTransport(InMemoryTransport):
        def __init__(self):
            super().__init__()
            self.closing = False
            self.business_seal_closing_states = []

        def begin_closing(self, request):
            self.closing = True
            return super().begin_closing(request)

        async def send_lease(self, event, *, target_node=None, **kwargs):
            seal_count = (
                1 if isinstance(event, LeaseSeal)
                else len(event.seals) if isinstance(event, LeaseSealBatch)
                else 0
            )
            self.business_seal_closing_states.extend(
                [self.closing] * seal_count
            )
            return await super().send_lease(
                event, target_node=target_node, **kwargs
            )

    release = asyncio.Event()
    entered = asyncio.Event()
    transport = ObserveFenceOrderingTransport()

    async def left(_):
        entered.set()
        await release.wait()
        return {"left": 1}

    l = iface("left", [dep(ROOT, "request", "request")])
    r = iface("right", [dep(ROOT, "request", "request")])
    join = iface(
        "join",
        [dep(n("left"), "left", "left"), dep(n("right"), "right", "right")],
    )
    plan = make_plan(l, r, join)
    engine = ControlFlowEngine(plan, {
        n("left"): left,
        n("right"): lambda _: {"right": 2},
        n("join"): lambda value: value,
    }, transport=transport)
    handle = await engine.start_graph_call(
        RequestKey("s", "cancel-lease"), ROOT, {"request": 1}
    )
    await entered.wait()
    await handle.cancel("stop nested")
    assert handle.results[-1].kind is ResultKind.ERROR
    assert handle.results[-1].data["cancelled"] is True
    assert sum(
        item.kind is ResultKind.SYSTEM_FINISH for item in handle.results
    ) == 0
    assert transport.business_seal_closing_states
    assert transport.business_seal_closing_states == [
        False
    ] * len(transport.business_seal_closing_states)
    assert handle._context._open_leases == {}
    await handle.drain()
    assert handle._context._finish_task.done()
    assert handle._context._heavy_drain_task.done()


def test_cancel_fence_closes_nested_leases_and_does_not_duplicate_system_finish():
    run(_cancel_nested_lease())
