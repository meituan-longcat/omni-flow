from __future__ import annotations

import asyncio

from omni_flow.control_flow.execution import ControlFlowEngine
from omni_flow.control_flow.execution import current_forward_invocation
from omni_flow.control_flow.protocol import RequestKey, ResultKind, TerminalStatus

from ._harness import ROOT, dependency, execute, interface, make_plan, node, run


def _business(results, kind):
    return [item.data for item in results if item.kind is kind]


async def _nested_and_overlapping() -> None:
    left = interface("left", [dependency(ROOT, "request", "request")])
    right = interface("right", [dependency(ROOT, "request", "request")])
    inner = interface(
        "inner",
        [
            dependency(node("left"), "left", "left"),
            dependency(node("right"), "right", "right"),
        ],
    )
    fanout = interface("fanout", [dependency(node("inner"), "inner", "inner")])
    shared = interface("shared", [dependency(node("inner"), "inner", "inner")])
    outer = interface(
        "outer",
        [
            dependency(node("fanout"), "fan", "fan"),
            dependency(node("shared"), "shared", "shared"),
        ],
    )
    plan = make_plan(
        left,
        right,
        inner,
        fanout,
        shared,
        outer,
        waits=([dependency(node("outer"), "answer", "answer")],),
    )
    inner_seen = []
    outer_seen = []
    _, handle, results = await execute(
        plan,
        {
            node("left"): lambda value: {"left": value["request"] + 1},
            node("right"): lambda value: {"right": value["request"] + 2},
            node("inner"): lambda value: inner_seen.append(dict(value))
            or {"inner": value["left"] + value["right"]},
            node("fanout"): lambda value: (
                {"fan": value["inner"]},
                {"fan": value["inner"] + 1},
            ),
            node("shared"): lambda value: {"shared": value["inner"] * 10},
            node("outer"): lambda value: outer_seen.append(dict(value))
            or {"answer": sum(value["fan"]) + value["shared"]},
        },
        inputs={"request": 2},
        gc_id="nested-overlap",
    )
    assert inner_seen == [{"left": 3, "right": 4}]
    assert outer_seen == [{"fan": [7, 8], "shared": 70}]
    assert _business(results, ResultKind.WAIT) == [{"answer": 85}]
    assert handle._context._open_leases == {}


def test_nested_and_overlapping_joins_fire_once_and_close_outer_leases():
    run(_nested_and_overlapping())


async def _multi_producer_sinks() -> None:
    left = interface("left", [dependency(ROOT, "request", "request")])
    right = interface("right", [dependency(ROOT, "request", "request")])
    plan = make_plan(
        left,
        right,
        waits=([
            dependency(node("left"), "left", "left"),
            dependency(node("right"), "right", "right"),
        ],),
        finishes=([
            dependency(node("left"), "left_done", "left_done"),
            dependency(node("right"), "right_done", "right_done"),
        ],),
    )
    _, _, results = await execute(
        plan,
        {
            node("left"): lambda value: {
                "left": value["request"],
                "left_done": True,
            },
            node("right"): lambda value: {
                "right": value["request"] + 1,
                "right_done": True,
            },
        },
        inputs={"request": 4},
        gc_id="sinks",
    )
    assert _business(results, ResultKind.WAIT) == [{"left": 4, "right": 5}]
    assert _business(results, ResultKind.BUSINESS_FINISH) == [
        {"left_done": True, "right_done": True}
    ]
    assert results[-1].kind is ResultKind.SYSTEM_FINISH
    assert sum(item.kind is ResultKind.SYSTEM_FINISH for item in results) == 1


def test_multi_producer_wait_and_finish_sinks_preserve_business_results():
    run(_multi_producer_sinks())


async def _multi_producer_sink_one_branch_empty() -> None:
    left = interface("left", [dependency(ROOT, "request", "request")])
    right = interface("right", [dependency(ROOT, "request", "request")])
    plan = make_plan(
        left,
        right,
        waits=([dependency(node("left"), "left", "left"),
                dependency(node("right"), "right", "right")],),
    )
    _, handle, results = await execute(
        plan,
        {
            node("left"): lambda _: {"left": 1},
            node("right"): lambda _: None,
        },
        inputs={"request": 1},
        gc_id="sink-empty",
    )
    assert _business(results, ResultKind.WAIT) == []
    assert results[-1].terminal_status is TerminalStatus.SUCCEEDED
    assert handle._context._open_leases == {}


def test_multi_producer_sink_closes_as_impossible_when_one_branch_is_empty():
    run(_multi_producer_sink_one_branch_empty())


async def _multi_producer_sink_error_and_cancel() -> None:
    left = interface("left", [dependency(ROOT, "request", "request")])
    right = interface("right", [dependency(ROOT, "request", "request")])
    plan = make_plan(
        left,
        right,
        waits=([dependency(node("left"), "left", "left"),
                dependency(node("right"), "right", "right")],),
    )

    def fail(_):
        raise RuntimeError("sink branch failed")

    failed_engine = ControlFlowEngine(
        plan,
        {node("left"): lambda _: {"left": 1}, node("right"): fail},
    )
    failed = await failed_engine.start_graph_call(
        RequestKey("session", "sink-error"), ROOT, {"request": 1}
    )
    failed_results = await failed.wait()
    assert failed_results[-1].kind is ResultKind.ERROR
    assert sum(item.kind is ResultKind.SYSTEM_FINISH for item in failed_results) == 0

    entered = asyncio.Event()

    async def block(_):
        entered.set()
        await asyncio.Event().wait()

    cancel_engine = ControlFlowEngine(
        plan,
        {node("left"): lambda _: {"left": 1}, node("right"): block},
    )
    cancelled = await cancel_engine.start_graph_call(
        RequestKey("session", "sink-cancel"), ROOT, {"request": 1}
    )
    await entered.wait()
    await cancelled.cancel("cancel sink")
    cancelled_results = await cancelled.wait()
    assert cancelled_results[-1].kind is ResultKind.ERROR
    assert cancelled_results[-1].data["cancelled"] is True
    assert sum(item.kind is ResultKind.SYSTEM_FINISH for item in cancelled_results) == 0


def test_multi_producer_sink_error_and_cancel_release_all_closure_state():
    run(_multi_producer_sink_error_and_cancel())


async def _abc_dynamic_cross_group() -> None:
    count_dep = dependency(node("left"), "count", "count")
    left = interface("left", [dependency(ROOT, "request", "request")])
    right = interface("right", [dependency(ROOT, "request", "request")])
    merge = interface(
        "merge",
        [
            dependency(node("left"), "x", "x"),
            count_dep,
        ],
        [dependency(node("right"), "y", "y")],
        abc={"x": count_dep, "y": 2},
    )
    plan = make_plan(
        left,
        right,
        merge,
        waits=([dependency(node("merge"), "answer", "answer")],),
    )
    merge_calls = []
    _, _, results = await execute(
        plan,
        {
            node("left"): lambda value: {
                "x": value["request"],
                "count": 2,
            },
            node("right"): lambda value: {"y": value["request"] * 10},
            node("merge"): lambda value: merge_calls.append(dict(value))
            or {"answer": sum(value["x"]) + sum(value["y"])},
        },
        inputs=({"request": 1}, {"request": 2}, {"request": 3}),
        gc_id="abc-dynamic",
    )
    assert merge_calls == [{"x": [1, 2], "y": [10, 20], "count": [2, 2]}]
    assert _business(results, ResultKind.WAIT) == [{"answer": 33}]


def test_abc_dynamic_threshold_crosses_groups_and_occurrences_then_fires_once():
    run(_abc_dynamic_cross_group())


async def _cancel_mid_yield() -> None:
    import threading
    release = asyncio.Event()
    first_seen = threading.Event()
    sink_calls = []

    async def source(_):
        yield {"value": 0}
        await release.wait()
        yield {"value": 1}

    def sink(value):
        sink_calls.append(value["value"])
        first_seen.set()
        return {"answer": value["value"]}

    producer = interface("producer", [dependency(ROOT, "request", "request")])
    consumer = interface(
        "consumer", [dependency(node("producer"), "value", "value")]
    )
    plan = make_plan(
        producer,
        consumer,
        waits=([dependency(node("consumer"), "answer", "answer")],),
    )
    engine = ControlFlowEngine(
        plan, {node("producer"): source, node("consumer"): sink}
    )
    handle = await engine.start_graph_call(
        RequestKey("session", "cancel-mid-yield"), ROOT, {"request": 1}
    )
    await asyncio.wait_for(asyncio.to_thread(first_seen.wait, 1), 2)
    assert first_seen.is_set()
    await handle.cancel("stop")
    release.set()
    results = await handle.wait()
    assert sink_calls == [0]
    assert results[-1].kind is ResultKind.ERROR
    assert results[-1].data["cancelled"] is True
    assert sum(item.kind is ResultKind.SYSTEM_FINISH for item in results) == 0


def test_cancel_during_multi_yield_fences_later_frames_and_finishes_once():
    run(_cancel_mid_yield())


async def _empty_failure_and_recovery() -> None:
    step = interface("step", [dependency(ROOT, "mode", "mode")])
    plan = make_plan(
        step,
        input_fields=("mode",),
        waits=([dependency(node("step"), "answer", "answer")],),
    )

    def forward(value):
        if value["mode"] == "empty":
            return None
        if value["mode"] == "fail":
            raise RuntimeError("expected boom")
        return {"answer": value["mode"]}

    engine = ControlFlowEngine(plan, {node("step"): forward})
    outcomes = []
    for gc_id, mode in (("empty", "empty"), ("failed", "fail"), ("ok", "ok")):
        handle = await engine.start_graph_call(
            RequestKey("same-session", gc_id),
            ROOT,
            {"mode": mode},
            cancel_pre_call=False,
        )
        results = await handle.wait()
        outcomes.append(
            TerminalStatus.FAILED
            if results[-1].kind is ResultKind.ERROR
            else results[-1].terminal_status
        )
        await handle.drain()
    assert outcomes == [
        TerminalStatus.SUCCEEDED,
        TerminalStatus.FAILED,
        TerminalStatus.SUCCEEDED,
    ]
    assert engine._contexts == {}


def test_empty_and_failed_gc_do_not_poison_next_gc_in_same_session():
    run(_empty_failure_and_recovery())


async def _cross_request_isolation() -> None:
    active = 0
    maximum = 0
    both_entered = asyncio.Event()
    release = asyncio.Event()
    seen = []

    async def forward(value):
        nonlocal active, maximum
        active += 1
        maximum = max(maximum, active)
        if active == 2:
            both_entered.set()
        await release.wait()
        seen.append((current_forward_invocation().request, value["request"]))
        active -= 1
        return {"answer": value["request"]}

    step = interface("step", [dependency(ROOT, "request", "request")])
    plan = make_plan(
        step,
        waits=([dependency(node("step"), "answer", "answer")],),
    )
    engine = ControlFlowEngine(plan, {node("step"): forward})
    first = await engine.start_graph_call(
        RequestKey("s-a", "same-id"), ROOT, {"request": "a"}
    )
    second = await engine.start_graph_call(
        RequestKey("s-b", "same-id"), ROOT, {"request": "b"}
    )
    await both_entered.wait()
    release.set()
    first_results, second_results = await asyncio.gather(first.wait(), second.wait())
    assert maximum == 2
    assert set(seen) == {
        (RequestKey("s-a", "same-id"), "a"),
        (RequestKey("s-b", "same-id"), "b"),
    }
    assert _business(first_results, ResultKind.WAIT) == [{"answer": "a"}]
    assert _business(second_results, ResultKind.WAIT) == [{"answer": "b"}]


def test_same_gc_id_in_two_sessions_remains_concurrent_and_isolated():
    run(_cross_request_isolation())


async def _finite_loop() -> None:
    step = interface(
        "step",
        [dependency(ROOT, "count", "count")],
        [dependency(node("step"), "next", "count")],
        slb=True,
    )
    plan = make_plan(
        step,
        input_fields=("count",),
        waits=([dependency(node("step"), "done", "done")],),
    )
    visits = []

    def forward(value):
        count = value["count"]
        visits.append(count)
        return {"next": count + 1} if count < 4 else {"done": count}

    _, _, results = await execute(
        plan,
        {node("step"): forward},
        inputs={"count": 0},
        gc_id="finite-loop",
    )
    assert visits == [0, 1, 2, 3, 4]
    assert _business(results, ResultKind.WAIT) == [{"done": 4}]
    assert results[-1].terminal_status is TerminalStatus.SUCCEEDED


def test_rooted_cycle_uses_an_explicit_business_bound_instead_of_infinite_echo():
    run(_finite_loop())


async def _nested_graph_call() -> None:
    step = interface("step", [dependency(ROOT, "request", "request")])
    plan = make_plan(
        step,
        waits=([dependency(node("step"), "answer", "answer")],),
    )
    engine = None
    child_finished = asyncio.Event()

    async def forward(value):
        if value["request"] == "child":
            child_finished.set()
            return {"answer": "child-answer"}
        assert engine is not None
        child = await engine.start_graph_call(
            RequestKey("child-session", "child-gc"),
            ROOT,
            {"request": "child"},
            cancel_pre_call=False,
        )
        child_results = await child.drain()
        assert _business(child_results, ResultKind.WAIT) == [
            {"answer": "child-answer"}
        ]
        return {"answer": "parent-after-child"}

    engine = ControlFlowEngine(plan, {node("step"): forward})
    parent = await engine.start_graph_call(
        RequestKey("parent-session", "parent-gc"), ROOT, {"request": "parent"}
    )
    parent_results = await parent.drain()
    assert child_finished.is_set()
    assert _business(parent_results, ResultKind.WAIT) == [
        {"answer": "parent-after-child"}
    ]
    assert engine._contexts == {}


def test_nested_graph_call_keeps_parent_and_child_request_state_isolated():
    run(_nested_graph_call())


async def _pressure() -> None:
    step = interface("step", [dependency(ROOT, "request", "request")])
    plan = make_plan(
        step,
        waits=([dependency(node("step"), "answer", "answer")],),
    )
    engine = ControlFlowEngine(
        plan, {node("step"): lambda value: {"answer": value["request"]}}
    )
    for index in range(30):
        handle = await engine.start_graph_call(
            RequestKey("serial", f"gc-{index}"),
            ROOT,
            {"request": index},
            cancel_pre_call=False,
        )
        assert _business(await handle.drain(), ResultKind.WAIT) == [
            {"answer": index}
        ]
    handles = await asyncio.gather(*(
        engine.start_graph_call(
            RequestKey(f"session-{index}", "gc"),
            ROOT,
            {"request": index},
            cancel_pre_call=False,
        )
        for index in range(10)
    ))
    concurrent = await asyncio.gather(*(handle.drain() for handle in handles))
    assert {
        result[0].data["answer"] for result in concurrent
    } == set(range(10))
    assert engine._contexts == {}


def test_sequential_and_cross_session_pressure_leaves_no_live_contexts():
    run(_pressure(), timeout=10.0)
