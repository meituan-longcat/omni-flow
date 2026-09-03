from __future__ import annotations

import asyncio

import pytest

from omni_flow.control_flow.protocol import (
    ActivationTerminalSettlement,
    DataEvent,
    RequestKey,
    TerminalOutcome,
    LeaseOutcome,
)
from omni_flow.control_flow.runtime import ForwardRoute, ForwardRunner


def route() -> ForwardRoute:
    return ForwardRoute("route", "target", "input_0", "slot", "lane", {"x": "value"})


def test_first_yield_is_emitted_while_generator_is_still_blocked():
    asyncio.run(_first_yield())


async def _first_yield():
    emitted = []
    release = asyncio.Event()

    async def generator():
        yield {"x": 1}
        await release.wait()
        yield {"x": 2}

    runner = ForwardRunner(lambda event: emitted.append(event))
    task = asyncio.create_task(
        runner.run(
            request=RequestKey("s", "g"),
            activation_id="activation",
            source_node="source",
            base_path=(),
            routes=(route(),),
            forward_result=generator(),
        )
    )
    for _ in range(10):
        if emitted:
            break
        await asyncio.sleep(0)
    assert len(emitted) == 1
    assert isinstance(emitted[0], DataEvent)
    assert not task.done()
    release.set()
    result = await asyncio.wait_for(task, 0.2)
    assert result.yield_count == 2
    assert emitted[1].predecessor_delivery_id == emitted[0].delivery_id


def test_zero_yield_uses_terminal_domain_and_keeps_empty_base_path():
    asyncio.run(_zero_yield())


async def _zero_yield():
    emitted = []
    result = await ForwardRunner(lambda event: emitted.append(event)).run(
        request=RequestKey("s", "g"),
        activation_id="activation",
        source_node="source",
        base_path=(),
        routes=(route(),),
        forward_result=None,
    )
    assert result.yield_count == 0
    assert len(emitted) == 1
    assert isinstance(emitted[0], ActivationTerminalSettlement)
    assert emitted[0].outcome is TerminalOutcome.EMPTY
    assert emitted[0].path == ()


def test_same_yield_facets_are_parallel_not_predecessors_of_each_other():
    async def scenario():
        emitted = []
        routes = (
            route(),
            ForwardRoute("route-2", "other", "input_0", "slot-2", "lane-2", {"x": "value"}),
        )
        await ForwardRunner(lambda item: emitted.append(item)).run(
            request=RequestKey("s", "parallel"),
            activation_id="activation",
            source_node="source",
            base_path=(),
            routes=routes,
            forward_result=({"x": 1}, {"x": 2}),
            initial_predecessors={"lane": "prior-1", "lane-2": "prior-2"},
        )
        assert [item.predecessor_delivery_id for item in emitted[:2]] == ["prior-1", "prior-2"]
        assert emitted[2].predecessor_delivery_id == emitted[0].delivery_id
        assert emitted[3].predecessor_delivery_id == emitted[1].delivery_id

    asyncio.run(scenario())


def test_error_before_first_yield_settles_terminal_without_token():
    asyncio.run(_error_before_first_yield())


async def _error_before_first_yield():
    emitted = []

    async def broken():
        if False:
            yield {}
        raise ValueError("boom")

    result = await ForwardRunner(lambda event: emitted.append(event)).run(
        request=RequestKey("s", "g"),
        activation_id="activation",
        source_node="source",
        base_path=(),
        routes=(route(),),
        forward_result=broken(),
    )
    assert isinstance(result.error, ValueError)
    assert emitted[0].outcome is TerminalOutcome.FAILED
    assert emitted[0].path == ()


def test_cancel_before_first_yield_has_cancelled_terminal_settlement():
    async def scenario():
        emitted = []

        async def cancelled():
            if False:
                yield {}
            raise asyncio.CancelledError("stop")

        result = await ForwardRunner(lambda item: emitted.append(item)).run(
            request=RequestKey("s", "cancel"),
            activation_id="activation",
            source_node="source",
            base_path=(),
            routes=(route(),),
            forward_result=cancelled(),
        )
        assert result.outcome is LeaseOutcome.CANCELLED
        assert isinstance(result.error, asyncio.CancelledError)
        assert emitted[0].outcome is TerminalOutcome.CANCELLED
        assert emitted[0].path == ()

    asyncio.run(scenario())


def test_error_after_a_sent_yield_does_not_misreport_zero_yield_terminal():
    async def scenario():
        emitted = []

        async def broken_after_data():
            yield {"x": 1}
            raise ValueError("later")

        result = await ForwardRunner(lambda item: emitted.append(item)).run(
            request=RequestKey("s", "later-error"),
            activation_id="activation",
            source_node="source",
            base_path=(),
            routes=(route(),),
            forward_result=broken_after_data(),
        )
        assert result.yield_count == 1
        assert isinstance(result.error, ValueError)
        assert len(emitted) == 1 and isinstance(emitted[0], DataEvent)

    asyncio.run(scenario())
