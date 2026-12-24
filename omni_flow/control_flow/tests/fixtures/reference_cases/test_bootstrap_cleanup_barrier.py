from __future__ import annotations

import asyncio

import pytest

from omni_flow.control_flow.protocol import (
    DataEvent,
    PathToken,
    RequestKey,
    make_delivery_id,
    make_event_id,
)
from omni_flow.control_flow.transport import HandlerSet, MessageFamily
from omni_flow.control_flow.transport.base import HandlerRegistry


def _event(node: str, ordinal: int = 0) -> DataEvent:
    request = RequestKey("bootstrap-barrier", "gc")
    activation = "activation"
    event_id = make_event_id(activation, "entry.source", ordinal)
    delivery_id = make_delivery_id(
        event_id, f"route-{node}", node, "group", "slot", 0
    )
    return DataEvent(
        request=request,
        event_id=event_id,
        delivery_id=delivery_id,
        activation_id=activation,
        source_node="entry.source",
        target_node=node,
        route_id=f"route-{node}",
        group_id="group",
        slot_id="slot",
        path=(PathToken("entry.source", activation, ordinal, event_id),),
        payload={"value": ordinal},
        order_lane_id=f"lane-{node}",
        predecessor_delivery_id=None,
        order_event_id=event_id,
    )


def test_same_request_different_nodes_share_one_bootstrap_then_validate_each_handler():
    async def scenario():
        registry = HandlerRegistry()
        left = _event("worker.left", 0)
        right = _event("worker.right", 1)
        calls = []
        received = []

        async def bootstrap(request, node_key, graph_id, origin):
            calls.append((request, node_key, graph_id, origin))
            await asyncio.sleep(0.02)
            for node in (left.target_node, right.target_node):
                registry.register(
                    request,
                    node,
                    HandlerSet(on_data=lambda event: received.append(event.target_node)),
                )

        registry.set_bootstrap(bootstrap)
        await asyncio.gather(
            registry.dispatch(
                left.request, left.target_node, MessageFamily.DATA, left,
                graph_id="graph-v1",
            ),
            registry.dispatch(
                right.request, right.target_node, MessageFamily.DATA, right,
                graph_id="graph-v1",
            ),
        )
        assert len(calls) == 1
        assert sorted(received) == [left.target_node, right.target_node]
        assert registry._bootstraps == {}

    asyncio.run(asyncio.wait_for(scenario(), 2.0))


def test_cleanup_cancels_never_finishing_bootstrap_and_ttl_prunes_generation():
    class Clock:
        now = 0.0

        def __call__(self):
            return self.now

    async def scenario():
        clock = Clock()
        registry = HandlerRegistry(
            terminal_ttl_s=1.0,
            monotonic=clock,
            bootstrap_timeout_s=30.0,
        )
        value = _event("worker.never")
        entered = asyncio.Event()
        never_set = asyncio.Event()

        async def bootstrap(request, node_key, graph_id, origin):
            entered.set()
            await never_set.wait()

        registry.set_bootstrap(bootstrap)
        dispatch = asyncio.create_task(
            registry.dispatch(
                value.request, value.target_node, MessageFamily.DATA, value,
                graph_id="graph-v1",
            )
        )
        await entered.wait()
        registry.cleanup_request(value.request)

        with pytest.raises(Exception, match="terminal"):
            await asyncio.wait_for(dispatch, 0.2)
        assert value.request not in registry._bootstraps
        assert registry.is_terminal(value.request)

        clock.now = 1.0
        assert not registry.is_terminal(value.request)
        assert value.request not in registry._generations
        assert not any(
            task.get_name().startswith("token-path-bootstrap:")
            for task in asyncio.all_tasks()
        )

    asyncio.run(asyncio.wait_for(scenario(), 2.0))


def test_completed_request_bootstrap_does_not_run_again_for_missing_node():
    async def scenario():
        registry = HandlerRegistry()
        left = _event("worker.left", 0)
        right = _event("worker.right", 1)
        calls = 0

        async def bootstrap(request, node_key, graph_id, origin):
            nonlocal calls
            calls += 1
            registry.register(request, left.target_node, HandlerSet(on_data=lambda _: None))

        registry.set_bootstrap(bootstrap)
        await registry.dispatch(
            left.request, left.target_node, MessageFamily.DATA, left,
            graph_id="graph-v1",
        )
        with pytest.raises(Exception, match="no handler"):
            await registry.dispatch(
                right.request, right.target_node, MessageFamily.DATA, right,
                graph_id="graph-v1",
            )
        assert calls == 1

    asyncio.run(asyncio.wait_for(scenario(), 2.0))


@pytest.mark.parametrize("close_with_terminal", [False, True])
def test_cleanup_or_terminal_during_bootstrap_fences_late_registration_and_all_waiters(
    close_with_terminal,
):
    async def scenario():
        registry = HandlerRegistry()
        left = _event("worker.left", 0)
        right = _event("worker.right", 1)
        entered = asyncio.Event()
        release = asyncio.Event()
        calls = 0

        async def bootstrap(request, node_key, graph_id, origin):
            nonlocal calls
            calls += 1
            entered.set()
            await release.wait()
            registry.register(request, left.target_node, HandlerSet(on_data=lambda _: None))
            registry.register(request, right.target_node, HandlerSet(on_data=lambda _: None))

        registry.set_bootstrap(bootstrap)
        tasks = [
            asyncio.create_task(
                registry.dispatch(
                    item.request, item.target_node, MessageFamily.DATA, item,
                    graph_id="graph-v1",
                )
            )
            for item in (left, right)
        ]
        await entered.wait()
        if close_with_terminal:
            registry.mark_terminal(left.request)
        else:
            registry.cleanup_request(left.request)
        release.set()
        outcomes = await asyncio.gather(*tasks, return_exceptions=True)

        assert calls == 1
        assert all("terminal" in str(outcome) for outcome in outcomes)
        assert registry._handlers == {}
        assert registry._bootstraps == {}
        assert registry.is_terminal(left.request)

        with pytest.raises(Exception, match="terminal"):
            await registry.dispatch(
                left.request, left.target_node, MessageFamily.DATA, left,
                graph_id="graph-v1",
            )
        assert calls == 1

    asyncio.run(asyncio.wait_for(scenario(), 2.0))


def test_cleanup_removes_handlers_registered_before_bootstrap_callback_returns():
    async def scenario():
        registry = HandlerRegistry()
        value = _event("worker.left")
        registered = asyncio.Event()
        release = asyncio.Event()

        async def bootstrap(request, node_key, graph_id, origin):
            registry.bind_graph(request, graph_id)
            registry.register(request, node_key, HandlerSet(on_data=lambda _: None))
            registered.set()
            await release.wait()

        registry.set_bootstrap(bootstrap)
        dispatch = asyncio.create_task(
            registry.dispatch(
                value.request, value.target_node, MessageFamily.DATA, value,
                graph_id="graph-v1",
            )
        )
        await registered.wait()
        registry.cleanup_request(value.request)
        release.set()
        with pytest.raises(Exception, match="terminal"):
            await dispatch
        assert registry._handlers == {}
        assert registry._graphs == {}
        assert registry._bootstraps == {}

    asyncio.run(asyncio.wait_for(scenario(), 2.0))


def test_cleanup_fences_direct_late_graph_binding_and_registration():
    async def scenario():
        registry = HandlerRegistry()
        value = _event("worker.left")
        registry.bind_graph(value.request, "graph-v1")
        registry.register(
            value.request, value.target_node, HandlerSet(on_data=lambda _: None)
        )
        registry.cleanup_request(value.request)

        with pytest.raises(Exception, match="terminal"):
            registry.bind_graph(value.request, "graph-v1")
        with pytest.raises(Exception, match="terminal"):
            registry.register(
                value.request, value.target_node, HandlerSet(on_data=lambda _: None)
            )
        assert value.request not in registry._graphs
        assert not any(key[0] == value.request for key in registry._handlers)

    asyncio.run(scenario())


def test_on_new_failure_rolls_back_replay_reservation_without_hanging_retry():
    async def scenario():
        registry = HandlerRegistry()
        value = _event("worker.left")
        registry.bind_graph(value.request, "graph-v1")
        applied = []
        registry.register(
            value.request,
            value.target_node,
            HandlerSet(on_data=lambda event: applied.append(event.message_id)),
        )

        def fail_commit():
            raise RuntimeError("map commit failed")

        for _ in range(2):
            with pytest.raises(RuntimeError, match="map commit failed"):
                await asyncio.wait_for(
                    registry.dispatch(
                        value.request,
                        value.target_node,
                        MessageFamily.DATA,
                        value,
                        graph_id="graph-v1",
                        on_new=fail_commit,
                    ),
                    0.2,
                )
        assert applied == []
        assert registry._delivery_flights == {}
        assert registry._finish_reservations == {}

    asyncio.run(asyncio.wait_for(scenario(), 2.0))
