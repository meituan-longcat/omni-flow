from __future__ import annotations

import asyncio

import pytest

from omni_flow.control_flow import timeline
from omni_flow.control_flow.execution import ControlFlowEngine
from omni_flow.control_flow.protocol import RequestKey, ResultKind
from omni_flow.control_flow.timeline.recorder import TimelineRecorder

from ._harness import ROOT, dependency, interface, make_plan, node, run


@pytest.fixture
def captured_spans():
    previous = timeline.get_recorder()
    was_enabled = timeline.config.is_enabled()
    recorder = TimelineRecorder("worker")
    closed = []
    recorder.aggregator.submit = closed.append
    timeline.set_recorder(recorder)
    timeline.config.set_enabled(True)
    try:
        yield recorder, closed
    finally:
        timeline.config.set_enabled(was_enabled)
        timeline.set_recorder(previous)  # type: ignore[arg-type]


async def _normal_timeline(closed) -> None:
    producer = interface("producer", [dependency(ROOT, "request", "request")])
    sink = interface("sink", [dependency(node("producer"), "value", "value")])
    plan = make_plan(
        producer,
        sink,
        waits=([dependency(node("sink"), "answer", "answer")],),
    )

    def source(_):
        timeline.record("user.step")
        return ({"value": 1}, {"value": 2})

    engine = ControlFlowEngine(
        plan,
        {
            node("producer"): source,
            node("sink"): lambda value: {"answer": value["value"]},
        },
    )
    request = RequestKey("timeline-session", "timeline-gc")
    handle = await engine.start_graph_call(request, ROOT, {"request": 1})
    await handle.wait()

    spans = [span for span in closed if span.span_key.node == node("producer")]
    assert len(spans) == 1
    span = spans[0]
    assert span.span_key.request_key == request
    tags = [event.tag for event in span.events]
    assert tags[:3] == ["_start", "_dep_ready", "_activate"]
    assert tags.count("_iface_begin") == 1
    assert tags.count("_iface_end") == 1
    assert tags.count("user.step") == 1
    assert tags.count("_yield") == 2
    assert tags.count("_send_begin") == 2
    assert tags.count("_send_done") == 2
    assert tags.count("_end") == 1
    assert tags[-1] == "_end"


def test_real_engine_records_activation_yield_send_user_and_end(captured_spans):
    _, closed = captured_spans
    run(_normal_timeline(closed))


async def _error_cancel_timeline(recorder, closed) -> None:
    step = interface("step", [dependency(ROOT, "request", "request")])
    plan = make_plan(step)

    def fail(_):
        timeline.record("before.error")
        raise RuntimeError("timeline failure")

    failed_engine = ControlFlowEngine(plan, {node("step"): fail})
    failed = await failed_engine.start_graph_call(
        RequestKey("timeline", "failed"), ROOT, {"request": 1}
    )
    failed_results = await failed.wait()
    assert failed_results[-1].kind is ResultKind.ERROR
    assert not any(
        item.kind is ResultKind.SYSTEM_FINISH for item in failed_results
    )

    entered = asyncio.Event()

    async def block(_):
        timeline.record("before.cancel")
        entered.set()
        await asyncio.Event().wait()

    cancel_engine = ControlFlowEngine(plan, {node("step"): block})
    cancelled = await cancel_engine.start_graph_call(
        RequestKey("timeline", "cancelled"), ROOT, {"request": 1}
    )
    await entered.wait()
    await cancelled.cancel("timeline cancel")
    cancelled_results = await cancelled.wait()
    assert cancelled_results[-1].kind is ResultKind.ERROR
    assert cancelled_results[-1].data["cancelled"] is True
    assert not any(
        item.kind is ResultKind.SYSTEM_FINISH for item in cancelled_results
    )

    by_gc = {
        span.span_key.gc_id: span
        for span in closed
        if span.span_key.node == node("step")
    }
    assert set(by_gc) == {"failed", "cancelled"}
    for span in by_gc.values():
        tags = [event.tag for event in span.events]
        assert tags.count("_end") == 1
        assert tags[-1] == "_end"
    assert recorder._active == {}
    assert timeline.get_current_span() is None


def test_error_and_cancel_close_span_and_reset_context_exactly_once(captured_spans):
    recorder, closed = captured_spans
    run(_error_cancel_timeline(recorder, closed))


async def _nested_and_concurrent_contexts(closed) -> None:
    step = interface("step", [dependency(ROOT, "request", "request")])
    plan = make_plan(
        step,
        waits=([dependency(node("step"), "answer", "answer")],),
    )
    engine = None
    observed = []
    concurrent_entered = 0
    both = asyncio.Event()
    release = asyncio.Event()

    async def forward(value):
        nonlocal concurrent_entered
        key = timeline.get_current_span()
        assert key is not None
        observed.append(("enter", value["request"], key.request_key))
        if value["request"] == "parent":
            assert engine is not None
            child = await engine.start_graph_call(
                RequestKey("child", "nested"),
                ROOT,
                {"request": "child"},
                cancel_pre_call=False,
            )
            await child.wait()
            restored = timeline.get_current_span()
            observed.append(("restored", "parent", restored.request_key))
        elif value["request"] in {"a", "b"}:
            concurrent_entered += 1
            if concurrent_entered == 2:
                both.set()
            await release.wait()
        timeline.record(f"user.{value['request']}")
        return {"answer": value["request"]}

    engine = ControlFlowEngine(plan, {node("step"): forward})
    parent = await engine.start_graph_call(
        RequestKey("parent", "nested"), ROOT, {"request": "parent"}
    )
    await parent.wait()
    first = await engine.start_graph_call(
        RequestKey("session-a", "same"), ROOT, {"request": "a"}
    )
    second = await engine.start_graph_call(
        RequestKey("session-b", "same"), ROOT, {"request": "b"}
    )
    await both.wait()
    release.set()
    await asyncio.gather(first.wait(), second.wait())

    assert ("enter", "parent", RequestKey("parent", "nested")) in observed
    assert ("enter", "child", RequestKey("child", "nested")) in observed
    assert ("restored", "parent", RequestKey("parent", "nested")) in observed
    assert ("enter", "a", RequestKey("session-a", "same")) in observed
    assert ("enter", "b", RequestKey("session-b", "same")) in observed
    step_keys = {
        span.span_key.request_key
        for span in closed
        if span.span_key.node == node("step")
    }
    assert step_keys == {
        RequestKey("parent", "nested"),
        RequestKey("child", "nested"),
        RequestKey("session-a", "same"),
        RequestKey("session-b", "same"),
    }
    parent_span = next(
        span for span in closed
        if span.span_key.node == node("step")
        and span.span_key.request_key == RequestKey("parent", "nested")
    )
    parent_tags = [event.tag for event in parent_span.events]
    assert parent_tags.count("_yield") == 1
    assert parent_tags.count("_send_begin") == 1
    assert parent_tags.count("_send_done") == 1
    assert timeline.get_current_span() is None


def test_nested_and_concurrent_forwards_keep_request_scoped_timeline_context(captured_spans):
    _, closed = captured_spans
    run(_nested_and_concurrent_contexts(closed))
