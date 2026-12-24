"""Delivery acceptance must not inherit the downstream execution tree."""

from __future__ import annotations

import asyncio
from unittest.mock import patch

from omni_flow.control_flow.execution import ControlFlowEngine
from omni_flow.control_flow.protocol import RequestKey, ResultKind
from omni_flow.control_flow.tests.test_execution_engine import (
    ROOT,
    dep,
    iface,
    make_plan,
    n,
    run,
)


async def _reached(event: asyncio.Event, boundary: str) -> None:
    # The timeout is only a deadlock guard; ordering is proved by event gates.
    try:
        await asyncio.wait_for(event.wait(), 0.5)
    except TimeoutError:
        raise AssertionError(boundary) from None


def test_independent_modal_yields_are_admitted_while_first_encoder_is_running():
    async def scenario():
        image_started = asyncio.Event()
        audio_started = asyncio.Event()
        release_image = asyncio.Event()

        async def source(_):
            yield {"image": 1}
            yield {"audio": 2}

        async def image(value):
            image_started.set()
            await release_image.wait()
            return {"image_out": value["image"]}

        async def audio(value):
            audio_started.set()
            return {"audio_out": value["audio"]}

        plan = make_plan(
            iface("source", [dep(ROOT, "request", "request")]),
            iface("image", [dep(n("source"), "image", "image")]),
            iface("audio", [dep(n("source"), "audio", "audio")]),
        )
        engine = ControlFlowEngine(plan, {
            n("source"): source, n("image"): image, n("audio"): audio,
        })
        handle = await engine.start_graph_call(
            RequestKey("admission", "independent-modal-yields"), ROOT, {"request": 1}
        )
        try:
            await _reached(image_started, "first encoder was not scheduled")
            await _reached(
                audio_started,
                "second independent yield waited for the first encoder to finish",
            )
        finally:
            release_image.set()
            await handle.wait()

    run(scenario())


def test_exhausted_producer_does_not_finish_request_with_accepted_work_pending():
    async def scenario():
        exhausted = asyncio.Event()
        running = asyncio.Event()
        release = asyncio.Event()

        async def source(_):
            yield {"value": 1}
            exhausted.set()

        async def consume(value):
            running.set()
            await release.wait()
            return {"answer": value["value"]}

        plan = make_plan(
            iface("source", [dep(ROOT, "request", "request")]),
            iface("sink", [dep(n("source"), "value", "value")]),
            waits=([dep(n("sink"), "answer", "answer")],),
        )
        engine = ControlFlowEngine(plan, {n("source"): source, n("sink"): consume})
        handle = await engine.start_graph_call(
            RequestKey("admission", "pending-after-source"), ROOT, {"request": 1}
        )
        waiter = asyncio.create_task(handle.wait())
        try:
            await _reached(running, "consumer was not scheduled")
            await _reached(exhausted, "producer waited for accepted work to complete")
            assert not waiter.done()
            assert not any(item.kind is ResultKind.SYSTEM_FINISH for item in handle.results)
        finally:
            release.set()
            results = await waiter
        assert [item.kind for item in results] == [ResultKind.WAIT, ResultKind.SYSTEM_FINISH]

    run(scenario())


def test_failure_after_delivery_acceptance_reaches_original_request():
    async def scenario():
        accepted = asyncio.Event()
        running = asyncio.Event()
        release_failure = asyncio.Event()

        async def source(_):
            yield {"value": 1}
            accepted.set()

        async def broken(_):
            running.set()
            await release_failure.wait()
            raise ValueError("failure after admission")

        plan = make_plan(
            iface("source", [dep(ROOT, "request", "request")]),
            iface("broken", [dep(n("source"), "value", "value")]),
        )
        engine = ControlFlowEngine(plan, {n("source"): source, n("broken"): broken})
        handle = await engine.start_graph_call(
            RequestKey("admission", "late-failure"), ROOT, {"request": 1}
        )
        try:
            await _reached(running, "consumer was not scheduled")
            await _reached(accepted, "delivery was not accepted before consumer completion")
        finally:
            release_failure.set()
            results = await handle.wait()
        assert [item.kind for item in results] == [ResultKind.ERROR]
        assert results[0].data["exception_type"] == "ValueError"
        assert results[0].data["message"] == "failure after admission"

    run(scenario())


def test_admission_does_not_weaken_slb_activation_settled_order():
    async def scenario():
        exhausted = asyncio.Event()
        first_started = asyncio.Event()
        release_first = asyncio.Event()
        order = []

        async def source(_):
            yield {"value": 0}
            yield {"value": 1}
            exhausted.set()

        async def ordered(value):
            ordinal = value["value"]
            order.append(ordinal)
            if ordinal == 0:
                first_started.set()
                await release_first.wait()
            return {"answer": ordinal}

        plan = make_plan(
            iface("source", [dep(ROOT, "request", "request")]),
            iface("ordered", [dep(n("source"), "value", "value")], slb=True),
            waits=([dep(n("ordered"), "answer", "answer")],),
        )
        engine = ControlFlowEngine(plan, {n("source"): source, n("ordered"): ordered})
        handle = await engine.start_graph_call(
            RequestKey("admission", "slb-order"), ROOT, {"request": 1}
        )
        try:
            await _reached(first_started, "first ordered activation was not scheduled")
            await _reached(exhausted, "SLB ordering incorrectly blocked delivery acceptance")
            assert order == [0]
        finally:
            release_first.set()
            await handle.wait()
        assert order == [0, 1]

    run(scenario())


def test_activation_cancelled_before_first_step_does_not_leak_admission_activity():
    async def scenario():
        from omni_flow.control_flow.execution.engine import GraphCallContext

        entered = []
        plan = make_plan(iface("sink", [dep(ROOT, "request", "request")]))
        engine = ControlFlowEngine(plan, {n("sink"): lambda _: entered.append(True)})
        original = GraphCallContext.schedule

        def cancel_before_start(context, action, coordinator):
            task = original(context, action, coordinator)
            if task is not None:
                task.cancel()
            return task

        with patch.object(GraphCallContext, "schedule", cancel_before_start):
            handle = await engine.start_graph_call(
                RequestKey("admission", "prestart-cancel"), ROOT, {"request": 1}
            )
            await asyncio.wait_for(handle.wait(), 0.5)
        assert entered == []
        assert handle._context.lifecycle.activity.counts == {}
        assert handle._context._tasks == set()

    run(scenario())
