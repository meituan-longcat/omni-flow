from __future__ import annotations

import asyncio

from omni_flow.control_flow.execution import ControlFlowEngine
from omni_flow.control_flow.protocol import (
    ActivationOutcome,
    DataEvent,
    PathToken,
    RequestKey,
    ResultKind,
    TerminalStatus,
    make_delivery_id,
    make_event_id,
)
from omni_flow.control_flow.runtime import GraphLifecycle, NodeRuntime

from omni_flow.control_flow.tests.test_execution_engine import (
    ROOT,
    dep,
    iface,
    make_plan,
    n,
    run,
)


def _event(request: RequestKey, target: str) -> DataEvent:
    activation = "source-activation"
    event_id = make_event_id(activation, ROOT, 0)
    route_id = "source-route"
    delivery_id = make_delivery_id(
        event_id, route_id, target, "input_0", "input_0:0", 0
    )
    return DataEvent(
        request=request,
        event_id=event_id,
        delivery_id=delivery_id,
        activation_id=activation,
        source_node=ROOT,
        target_node=target,
        route_id=route_id,
        group_id="input_0",
        slot_id="input_0:0",
        path=(PathToken(ROOT, activation, 0, event_id),),
        payload={"request": 1},
        order_lane_id=f"{ROOT}->{target}",
        predecessor_delivery_id=None,
        order_event_id=event_id,
    )


async def _fence():
    node = iface("node", [dep(ROOT, "request", "request")])
    plan = make_plan(node)
    runtime = NodeRuntime(plan, n("node"))
    request = RequestKey("s", "fence")
    event = _event(request, n("node"))
    try:
        actions = await runtime.handle(event)
        assert len(actions) == 1
        await asyncio.gather(
            runtime.fence_request(request, ActivationOutcome.CANCELLED, "stop"),
            runtime.fence_request(request, ActivationOutcome.CANCELLED, "duplicate"),
        )
        assert runtime.running_activations == ()
        assert await runtime.handle(event) == ()
        await runtime.fence_request(request, ActivationOutcome.FAILED, "late conflict")
        assert await runtime.handle(event) == ()
    finally:
        await runtime.close()


def test_request_fence_is_owner_loop_serialized_idempotent_and_rejects_late_data():
    run(_fence())


async def _streaming():
    gate = asyncio.Event()

    async def source(_):
        yield {"value": 1}
        await gate.wait()
        yield {"value": 2}

    a = iface("a", [dep(ROOT, "request", "request")])
    sink = iface("sink", [dep(n("a"), "value", "value")])
    plan = make_plan(a, sink, waits=([dep(n("sink"), "answer", "answer")],))
    engine = ControlFlowEngine(plan, {
        n("a"): source,
        n("sink"): lambda value: {"answer": value["value"]},
    })
    handle = await engine.start_graph_call(
        RequestKey("s", "stream"), ROOT, {"request": 1}
    )
    iterator = handle.__aiter__()
    first = await asyncio.wait_for(anext(iterator), 0.5)
    assert first.kind is ResultKind.WAIT and first.data == {"answer": 1}
    gate.set()
    rest = [item async for item in iterator]
    assert [item.kind for item in rest] == [
        ResultKind.WAIT,
        ResultKind.SYSTEM_FINISH,
    ]


def test_handle_streams_results_before_system_finish_without_polling():
    run(_streaming())


async def _fifo_cancel_pre_call():
    entered = asyncio.Event()
    never = asyncio.Event()

    async def block(value):
        if value["request"] == 1:
            entered.set()
            await never.wait()
        return None

    cancelled_priors = []
    engine = None

    async def cancel_prior(request):
        cancelled_priors.append(request)
        await engine.cancel_gc(request, "cancel_pre_call")

    node = iface("node", [dep(ROOT, "request", "request")])
    engine = ControlFlowEngine(
        make_plan(node), {n("node"): block}, cancel_prior_fn=cancel_prior,
    )
    first = await engine.start_graph_call(
        RequestKey("same", "one"), ROOT, {"request": 1}, cancel_pre_call=False
    )
    await entered.wait()
    second = await engine.start_graph_call(
        RequestKey("same", "two"), ROOT, {"request": 2}, cancel_pre_call=True
    )
    first_results, second_results = await asyncio.gather(
        first.wait(), second.wait()
    )
    assert [item.kind for item in first_results] == [ResultKind.ERROR]
    assert first_results[-1].data["cancelled"] is True
    assert not any(
        item.kind is ResultKind.SYSTEM_FINISH for item in first_results
    )
    assert second_results[-1].terminal_status is TerminalStatus.SUCCEEDED
    assert cancelled_priors == [RequestKey("same", "one")]
    assert engine.gc_scheduler.queue_depth("same") == 0


def test_local_fifo_cancel_pre_call_admits_only_after_prior_gc_drains():
    run(_fifo_cancel_pre_call())


async def _cancel_immediately_after_context_start():
    never = asyncio.Event()

    async def block(value):
        if value["request"] == 1:
            await never.wait()

    node = iface("node", [dep(ROOT, "request", "request")])
    engine = ControlFlowEngine(make_plan(node), {n("node"): block})
    request = RequestKey("immediate-cancel-session", "first")

    # This cancellation intentionally runs in the same loop turn in which the
    # public handle is returned.  The source task must already own its activity
    # count; otherwise cancelling it before its first coroutine step leaks the
    # session scheduler head forever.
    handle = await engine.start_graph_call(
        request, ROOT, {"request": 1}, cancel_pre_call=False
    )
    receipt = await engine.cancel_gc(request, "cancel immediately")
    results = await asyncio.wait_for(handle.wait(), 0.5)

    assert receipt.target_gc_ids == (request.gc_id,)
    assert [item.kind for item in results] == [ResultKind.ERROR]
    assert results[-1].data["cancelled"] is True
    assert engine.gc_scheduler.queue_depth(request.session_id) == 0

    successor = await engine.start_graph_call(
        RequestKey(request.session_id, "successor"),
        ROOT,
        {"request": 2},
    )
    successor_results = await asyncio.wait_for(successor.wait(), 0.5)
    assert successor_results[-1].terminal_status is TerminalStatus.SUCCEEDED


def test_immediate_cancel_does_not_leak_source_activity_or_scheduler_head():
    run(_cancel_immediately_after_context_start())


async def _cancel_scheduler_only_orphan():
    node = iface("node", [dep(ROOT, "request", "request")])
    engine = ControlFlowEngine(
        make_plan(node), {n("node"): lambda value: {"answer": value}},
    )
    orphan = RequestKey("orphan-session", "orphan-gc")
    assert await engine.gc_scheduler.admit(
        orphan.session_id, orphan.gc_id
    ) is True
    assert engine.gc_scheduler.head_of(orphan.session_id) == orphan.gc_id

    receipt = await engine.cancel_gc(orphan, "retire scheduler orphan")

    assert receipt.target_gc_ids == (orphan.gc_id,)
    assert engine.gc_scheduler.queue_depth(orphan.session_id) == 0
    successor = await engine.start_graph_call(
        RequestKey(orphan.session_id, "successor"),
        ROOT,
        {"request": 1},
    )
    results = await asyncio.wait_for(successor.wait(), 0.5)
    assert results[-1].terminal_status is TerminalStatus.SUCCEEDED


def test_cancel_gc_retires_admitted_scheduler_entry_without_an_owner():
    run(_cancel_scheduler_only_orphan())


async def _cancel_session_scheduler_only_orphan():
    node = iface("node", [dep(ROOT, "request", "request")])
    engine = ControlFlowEngine(
        make_plan(node), {n("node"): lambda value: {"answer": value}},
    )
    orphan = RequestKey("orphan-session", "orphan-gc")
    assert await engine.gc_scheduler.admit(
        orphan.session_id, orphan.gc_id
    ) is True

    receipt = await engine.cancel_session(
        orphan.session_id, "retire session scheduler orphan"
    )

    assert receipt.target_gc_ids == (orphan.gc_id,)
    assert engine.gc_scheduler.queue_depth(orphan.session_id) == 0


def test_cancel_session_retires_admitted_scheduler_entries_without_owners():
    run(_cancel_session_scheduler_only_orphan())


async def _terminal_priority_and_first_error():
    failed_then_cancelled = GraphLifecycle(RequestKey("race", "fail-cancel"))
    assert failed_then_cancelled.fail(
        "ValueError: first",
        payload={
            "exception_type": "ValueError",
            "message": "first",
            "error_msg": "ValueError: first",
            "traceback": "first traceback",
        },
    )
    assert not failed_then_cancelled.fail(
        "RuntimeError: second", payload={"message": "second"}
    )
    assert failed_then_cancelled.cancel("user stopped")
    failed_then_cancelled.close_source()
    first = await failed_then_cancelled.wait_settled()
    assert first.terminal_status is TerminalStatus.CANCELLED
    assert [item.kind for item in failed_then_cancelled.results.results] == [
        ResultKind.ERROR,
    ]
    assert failed_then_cancelled.results.results[0].data["cancelled"] is True

    cancelled_then_failed = GraphLifecycle(RequestKey("race", "cancel-fail"))
    assert cancelled_then_failed.cancel("cancel first")
    assert not cancelled_then_failed.fail(
        "ValueError: late", payload={"message": "late"}
    )
    cancelled_then_failed.close_source()
    second = await cancelled_then_failed.wait_settled()
    assert second.terminal_status is TerminalStatus.CANCELLED
    assert cancelled_then_failed.results.results[0].error == "cancel first"

    empty_then_failed = GraphLifecycle(RequestKey("race", "empty-fail"))
    assert empty_then_failed.fix_terminal() is TerminalStatus.SUCCEEDED
    assert empty_then_failed.fail(
        "LookupError: late",
        payload={
            "exception_type": "LookupError",
            "message": "late",
            "error_msg": "LookupError: late",
            "traceback": "late traceback",
        },
    )
    empty_then_failed.close_source()
    third = await empty_then_failed.wait_settled()
    assert third.terminal_status is TerminalStatus.FAILED
    assert empty_then_failed.results.results[0].data["message"] == "late"


def test_terminal_priority_is_cancel_then_error_then_empty_or_normal():
    run(_terminal_priority_and_first_error())
