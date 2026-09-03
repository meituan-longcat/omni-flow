from __future__ import annotations

import asyncio
import gc as python_gc
import os
import time
import weakref
from dataclasses import dataclass

import pytest

from omni_flow.control_flow.execution import ControlFlowEngine
from omni_flow.control_flow.protocol import (
    ProtocolInvariantError,
    RequestKey,
    ResultKind,
    TerminalStatus,
    make_result,
    make_system_finish,
)
from omni_flow.control_flow.transport import (
    CanonicalRouteCache,
    Endpoint,
    InMemoryTransport,
    LateBusinessMessage,
    MessageFamily,
)
from omni_flow.control_flow.transport.base import (
    HandlerRegistry,
    HandlerSet,
)
from omni_flow.control_flow.tests.test_execution_engine import (
    ROOT,
    dep,
    iface,
    make_plan,
    n,
)


class _Resolver:
    async def resolve_candidate(self, request, node_key, ordinal):
        return Endpoint(
            role=node_key.split(".", 1)[0],
            instance_id="local",
            boot_id="boot",
            ip="127.0.0.1",
            port=9000,
            dp_idx=ordinal,
        )


@dataclass(frozen=True)
class _RouteInstall:
    endpoint: Endpoint
    cancelled: bool = False


class _DirectInstaller:
    async def install_route(self, request, route, candidate):
        return _RouteInstall(candidate)


async def _exercise_lifecycle(iterations, *, terminal_cap=32):
    node = iface("resource_node", [dep(ROOT, "request", "request")])
    plan = make_plan(node, waits=([dep(n("resource_node"), "answer", "answer")],))
    route_cache = CanonicalRouteCache(_Resolver(), _DirectInstaller())
    transport = InMemoryTransport(history_max_entries=64)
    retained_cap = max(iterations, terminal_cap)
    transport.handlers = HandlerRegistry(
        terminal_ttl_s=3_600,
        max_terminal_tombstones=retained_cap,
        max_retained_requests=retained_cap,
        max_replay_records_per_request=64,
    )

    async def forward(value):
        await asyncio.sleep(0)
        return {"answer": value["request"]}

    engine = ControlFlowEngine(
        plan,
        {n("resource_node"): forward},
        transport=transport,
        route_cache=route_cache,
    )
    context_refs = []
    segment_live_contexts = []
    for index in range(iterations):
        request = RequestKey("soak-session", f"gc-{index}")
        handle = await engine.start_graph_call(
            request, ROOT, {"request": index}, cancel_pre_call=False
        )
        context = engine._contexts[request]
        context_refs.append(weakref.ref(context))
        if index % 2:
            await handle.cancel("soak-cancel")
        await asyncio.wait_for(handle.wait(), 2.0)
        await asyncio.wait_for(context._finish_task, 2.0)

        assert request not in engine._contexts
        assert not any(key[0] == request for key in transport.handlers._handlers)
        assert request not in transport.handlers._graphs
        assert not any(key[0] == request for key in transport.handlers._bootstraps)
        assert route_cache.peek(request, ROOT) is None
        assert route_cache.peek(request, n("resource_node")) is None
        assert transport.inflight_count(request) == 0
        assert not transport.pending_ids()
        for coordinator in context.coordinators.values():
            runtime = coordinator.runtime
            assert runtime._task is None or not runtime._task.done()
            assert runtime.running_activations == ()
            assert len(runtime.inbox) == 0
            assert runtime.leases._records == {}
            assert runtime.prefix_buckets.buckets == {}
            assert runtime.abc_buckets._buckets == {}
            assert runtime._prefix_events == {}
            assert runtime._abc_events == {}
        del context, handle

        if (index + 1) % terminal_cap == 0:
            await asyncio.sleep(0)
            python_gc.collect()
            segment_live_contexts.append(
                sum(reference() is not None for reference in context_refs)
            )
            assert len(transport.handlers._terminal) <= retained_cap

    python_gc.collect()
    live_contexts = sum(reference() is not None for reference in context_refs)
    residual = {
        "engine_contexts": len(engine._contexts),
        "live_context_objects": live_contexts,
        "handler_bindings": len(transport.handlers._handlers),
        "handler_graphs": len(transport.handlers._graphs),
        "handler_bootstraps": len(transport.handlers._bootstraps),
        "handler_terminal_tombstones": len(transport.handlers._terminal),
        "handler_replay_records": len(transport.handlers._replay),
        "handler_replay_flights": len(transport.handlers._replay_flights),
        "route_entries": len(route_cache._routes),
        "route_pending": len(route_cache._pending),
        "inflight": transport.inflight_count(),
        "diagnostic_history": len(transport.history),
        "diagnostic_history_dropped": transport.history_dropped,
    }
    print(f"RESOURCE iterations={iterations} residual={residual}")
    assert residual["engine_contexts"] == 0
    assert residual["live_context_objects"] <= 1
    assert residual["handler_bindings"] == 0
    assert residual["handler_graphs"] == 0
    assert residual["handler_bootstraps"] == 0
    assert residual["handler_terminal_tombstones"] <= retained_cap
    assert residual["handler_replay_records"] <= retained_cap * 66
    assert residual["handler_replay_flights"] == 0
    assert residual["route_entries"] == 0
    assert residual["route_pending"] == 0
    assert residual["inflight"] == 0
    assert residual["diagnostic_history"] <= 64
    assert residual["diagnostic_history_dropped"] > 0
    assert all(count <= 1 for count in segment_live_contexts)


class _Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


@pytest.mark.performance_fast
def test_terminal_fence_is_bounded_and_expires_without_retaining_handlers():
    async def exercise():
        clock = _Clock()
        registry = HandlerRegistry(
            terminal_ttl_s=5.0,
            max_terminal_tombstones=3,
            monotonic=clock,
        )
        requests = [RequestKey("terminal-session", f"gc-{index}") for index in range(5)]
        registry.register(requests[0], "node", HandlerSet(on_data=lambda _: None))

        for request in requests[:3]:
            registry.mark_terminal(request)
            registry.cleanup_request(request)
        for request in requests[3:]:
            with pytest.raises(Exception, match="budget"):
                registry.mark_terminal(request)

        assert len(registry._handlers) == 0
        assert len(registry._terminal) == 3
        assert all(registry.is_terminal(request) for request in requests[:3])
        assert not any(registry.is_terminal(request) for request in requests[3:])

        clock.now = 5.0
        assert not registry.is_terminal(requests[-1])
        assert len(registry._terminal) == 0

    asyncio.run(exercise())


@pytest.mark.performance_fast
def test_terminal_identity_replay_survives_retry_cap_and_ttl():
    async def exercise():
        clock = _Clock()
        registry = HandlerRegistry(
            terminal_ttl_s=5.0,
            max_terminal_tombstones=2,
            monotonic=clock,
        )
        first = RequestKey("terminal-message", "first")
        second = RequestKey("terminal-message", "second")
        third = RequestKey("terminal-message", "third")
        calls = []

        def register(request):
            registry.register(
                request,
                "entry.graph_call.run",
                HandlerSet(on_result=lambda event: calls.append(event) or "accepted"),
            )

        first_finish = make_system_finish(
            request=first, sequence=1, terminal_status=TerminalStatus.SUCCEEDED
        )
        register(first)
        assert await registry.dispatch(
            first, "entry.graph_call.run", MessageFamily.RESULT, first_finish,
            graph_id="graph",
        ) == "accepted"
        registry.cleanup_request(first)
        assert await registry.dispatch(
            first, "entry.graph_call.run", MessageFamily.RESULT, first_finish,
            graph_id="graph",
        ) == "accepted"
        assert len(calls) == 1

        changed_wire = make_system_finish(
            request=first, sequence=1, terminal_status=TerminalStatus.SUCCEEDED,
            error="changed wire",
        )
        assert await registry.dispatch(
            first, "entry.graph_call.run", MessageFamily.RESULT, changed_wire,
            graph_id="graph",
        ) == "accepted"
        assert len(calls) == 1
        with pytest.raises(ProtocolInvariantError, match="terminal"):
            await registry.dispatch(
                first, "entry.graph_call.run", MessageFamily.RESULT,
                make_system_finish(
                    request=first, sequence=2,
                    terminal_status=TerminalStatus.SUCCEEDED,
                ),
                graph_id="graph",
            )
        with pytest.raises(LateBusinessMessage, match="after terminal"):
            await registry.dispatch(
                first, "entry.graph_call.run", MessageFamily.RESULT,
                make_result(
                    request=first, sequence=3, kind=ResultKind.WAIT, data={"x": 1}
                ),
                graph_id="graph",
            )

        second_finish = make_system_finish(
            request=second, sequence=1, terminal_status=TerminalStatus.SUCCEEDED
        )
        register(second)
        await registry.dispatch(
            second, "entry.graph_call.run", MessageFamily.RESULT, second_finish,
            graph_id="graph",
        )
        registry.cleanup_request(second)
        with pytest.raises(Exception, match="budget"):
            register(third)
        assert len(registry._terminal) == 2

        clock.now = 5.0
        register(second)
        assert await registry.dispatch(
            second, "entry.graph_call.run", MessageFamily.RESULT, second_finish,
            graph_id="graph",
        ) == "accepted"
        assert len(calls) == 3

    asyncio.run(exercise())


@pytest.mark.performance_fast
def test_terminal_exact_hot_path_does_not_scale_with_retained_request_history():
    async def exercise():
        timings = []
        iterations = 3_000
        for retained in (1, 100, 1_000):
            registry = HandlerRegistry(
                max_terminal_tombstones=retained,
                max_retained_requests=retained,
                max_replay_records_per_request=1,
            )
            target = None
            finish = None
            for index in range(retained):
                target = RequestKey("history", f"gc-{index}")
                finish = make_system_finish(
                    request=target, sequence=1,
                    terminal_status=TerminalStatus.SUCCEEDED,
                )
                registry.register(
                    target, "entry.graph_call.run",
                    HandlerSet(on_result=lambda _: "accepted"),
                )
                await registry.dispatch(
                    target, "entry.graph_call.run", MessageFamily.RESULT, finish,
                    graph_id="graph",
                )
                registry.cleanup_request(target)
            started = time.perf_counter()
            for _ in range(iterations):
                assert await registry.dispatch(
                    target, "entry.graph_call.run", MessageFamily.RESULT, finish,
                    graph_id="graph",
                ) == "accepted"
            timings.append(time.perf_counter() - started)
        return timings

    timings = asyncio.run(exercise())
    assert max(timings) / min(timings) < 3.0, timings


@pytest.mark.performance_fast
def test_accepted_replay_is_bounded_and_expires_fail_closed_after_cleanup():
    async def exercise():
        clock = _Clock()
        registry = HandlerRegistry(
            terminal_ttl_s=30.0,
            replay_ttl_s=30.0,
            max_replay_records=15,
            max_replay_records_per_request=2,
            max_result_replay_records=15,
            max_result_replay_records_per_request=2,
            max_retained_requests=3,
            monotonic=clock,
        )
        node = "entry.graph_call.run"
        applied = []
        first_request = RequestKey("replay", "first")
        registry.bind_graph(first_request, "graph")
        registry.register(
            first_request,
            node,
            HandlerSet(on_result=lambda event: applied.append(event.message_id)),
        )
        replay_event = None
        first_event = None
        for sequence in range(2):
            event = make_result(
                request=first_request,
                sequence=sequence,
                kind=ResultKind.WAIT,
                data={"sequence": sequence},
            )
            replay_event = event
            first_event = first_event or event
            await registry.dispatch(
                first_request, node, MessageFamily.RESULT, event, graph_id="graph"
            )
        overflow = make_result(
            request=first_request,
            sequence=2,
            kind=ResultKind.WAIT,
            data={"sequence": 2},
        )
        with pytest.raises(Exception, match="budget"):
            await registry.dispatch(
                first_request, node, MessageFamily.RESULT, overflow, graph_id="graph"
            )
        await registry.dispatch(
            first_request,
            node,
            MessageFamily.RESULT,
            first_event,
            graph_id="graph",
        )
        assert len(applied) == 2
        assert len([key for key in registry._replay if key[0] == first_request]) == 2
        registry.cleanup_request(first_request)

        for gc_id in ("second", "third"):
            request = RequestKey("replay", gc_id)
            registry.bind_graph(request, "graph")
            registry.register(
                request,
                node,
                HandlerSet(on_result=lambda event: applied.append(event.message_id)),
            )
            event = make_result(
                request=request,
                sequence=0,
                kind=ResultKind.WAIT,
                data={"gc": gc_id},
            )
            await registry.dispatch(
                request, node, MessageFamily.RESULT, event, graph_id="graph"
            )
            registry.cleanup_request(request)
        assert len(registry._replay) == 4

        clock.now = 30.0
        with pytest.raises(Exception):
            await registry.dispatch(
                first_request,
                node,
                MessageFamily.RESULT,
                replay_event,
                graph_id="graph",
            )
        assert len(registry._replay) == 0
        assert len(applied) == 4

    asyncio.run(asyncio.wait_for(exercise(), 2.0))


@pytest.mark.performance_fast
def test_global_replay_capacity_never_sacrifices_existing_terminal_exact_ack():
    async def exercise():
        registry = HandlerRegistry(
            max_replay_records_per_request=1,
            max_terminal_tombstones=3,
            max_retained_requests=2,
            max_replay_records=8,
        )
        node = "entry.graph_call.run"
        applied = []
        first_request = RequestKey("global-replay", "first")
        first = make_result(
            request=first_request,
            sequence=0,
            kind=ResultKind.WAIT,
            data={"value": 1},
        )
        registry.bind_graph(first_request, "graph")
        registry.register(
            first_request, node,
            HandlerSet(on_result=lambda event: applied.append(event.message_id)),
        )
        await registry.dispatch(
            first_request, node, MessageFamily.RESULT, first, graph_id="graph"
        )
        registry.cleanup_request(first_request)

        accepted = [(first_request, first)]
        second_request = RequestKey("global-replay", "second")
        second = make_result(
            request=second_request,
            sequence=0,
            kind=ResultKind.WAIT,
            data={"value": 2},
        )
        registry.bind_graph(second_request, "graph")
        registry.register(
            second_request, node,
            HandlerSet(on_result=lambda event: applied.append(event.message_id)),
        )
        await registry.dispatch(
            second_request, node, MessageFamily.RESULT, second, graph_id="graph"
        )
        registry.cleanup_request(second_request)
        accepted.append((second_request, second))

        for gc_id in ("third",):
            request = RequestKey("global-replay", gc_id)
            event = make_result(
                request=request,
                sequence=0,
                kind=ResultKind.WAIT,
                data={"value": gc_id},
            )
            with pytest.raises(Exception, match="admission budget"):
                registry.bind_graph(request, "graph")
            assert request not in registry._graphs
            assert not any(
                key[0] == request for key in registry._handlers
            )

        for request, event in accepted:
            await registry.dispatch(
                request, node, MessageFamily.RESULT, event, graph_id="graph"
            )
        assert applied == [first.message_id, second.message_id]
        assert len(registry._replay) == 2

    asyncio.run(asyncio.wait_for(exercise(), 2.0))


@pytest.mark.performance_fast
def test_business_cap_still_reserves_error_and_system_finish_control_closure():
    async def exercise():
        registry = HandlerRegistry(
            max_retained_requests=1,
            max_replay_records=4,
            max_replay_records_per_request=1,
            max_result_replay_records=4,
            max_result_replay_records_per_request=1,
        )
        request = RequestKey("replay-cap", "control-closure")
        node = "entry.graph_call.run"
        applied = []
        registry.bind_graph(request, "graph")
        registry.register(
            request, node,
            HandlerSet(on_result=lambda message: applied.append(message.kind)),
        )
        business = make_result(
            request=request, sequence=0, kind=ResultKind.WAIT, data={"value": 1}
        )
        overflow = make_result(
            request=request, sequence=1, kind=ResultKind.WAIT, data={"value": 2}
        )
        error = make_result(
            request=request,
            sequence=2,
            kind=ResultKind.ERROR,
            data={},
            error="business cap reached",
        )
        finish = make_system_finish(
            request=request,
            sequence=3,
            terminal_status=TerminalStatus.FAILED,
            error="business cap reached",
        )

        await registry.dispatch(
            request, node, MessageFamily.RESULT, business, graph_id="graph"
        )
        with pytest.raises(Exception, match="budget"):
            await registry.dispatch(
                request, node, MessageFamily.RESULT, overflow, graph_id="graph"
            )
        await asyncio.wait_for(
            registry.dispatch(
                request, node, MessageFamily.RESULT, error, graph_id="graph"
            ),
            0.2,
        )
        await asyncio.wait_for(
            registry.dispatch(
                request, node, MessageFamily.RESULT, finish, graph_id="graph"
            ),
            0.2,
        )
        await registry.dispatch(
            request, node, MessageFamily.RESULT, finish, graph_id="graph"
        )
        assert applied == [ResultKind.WAIT, ResultKind.ERROR, ResultKind.SYSTEM_FINISH]
        assert len(registry._replay) == 3

    asyncio.run(asyncio.wait_for(exercise(), 2.0))


@pytest.mark.performance_fast
def test_rejected_unknown_frame_releases_orphan_request_admission():
    async def exercise():
        registry = HandlerRegistry(max_retained_requests=1)
        request = RequestKey("orphan", "bad-frame")
        message = make_result(
            request=request, sequence=0, kind=ResultKind.WAIT, data={"bad": True}
        )
        for _ in range(2):
            with pytest.raises(Exception, match="no handler"):
                await asyncio.wait_for(
                    registry.dispatch(
                        request,
                        "missing.node",
                        MessageFamily.RESULT,
                        message,
                        graph_id="graph",
                    ),
                    0.2,
                )
            assert request not in registry._admitted
            assert registry._replay_flights == {}

    asyncio.run(asyncio.wait_for(exercise(), 2.0))


@pytest.mark.performance_fast
def test_dispatch_exact_system_finish_retry_is_idempotent_after_ack_loss():
    async def exercise():
        registry = HandlerRegistry()
        request = RequestKey("terminal-dispatch", "ack-loss")
        node = "entry.graph_call.run"
        accepted = []
        registry.bind_graph(request, "graph")
        registry.register(
            request,
            node,
            HandlerSet(on_result=lambda message: accepted.append(message.result_id)),
        )
        finish = make_system_finish(
            request=request,
            sequence=1,
            terminal_status=TerminalStatus.SUCCEEDED,
        )

        first = await registry.dispatch(
            request, node, MessageFamily.RESULT, finish, graph_id="graph"
        )
        retry = await registry.dispatch(
            request, node, MessageFamily.RESULT, finish, graph_id="graph"
        )
        assert first is None and retry is None
        assert accepted == [finish.result_id]

        conflicting = make_system_finish(
            request=request,
            sequence=2,
            terminal_status=TerminalStatus.SUCCEEDED,
        )
        with pytest.raises(ProtocolInvariantError):
            await registry.dispatch(
                request, node, MessageFamily.RESULT, conflicting, graph_id="graph"
            )
        late_business = make_result(
            request=request,
            sequence=2,
            kind=ResultKind.WAIT,
            data={"answer": "late"},
        )
        with pytest.raises(LateBusinessMessage):
            await registry.dispatch(
                request, node, MessageFamily.RESULT, late_business, graph_id="graph"
            )

    asyncio.run(asyncio.wait_for(exercise(), 2.0))


@pytest.mark.performance_fast
def test_terminal_exact_retry_is_bound_to_original_graph_and_target():
    async def exercise():
        registry = HandlerRegistry()
        request = RequestKey("terminal-binding", "gc")
        node = "entry.graph_call.run"
        registry.bind_graph(request, "graph-a")
        registry.register(request, node, HandlerSet(on_result=lambda _: "accepted"))
        finish = make_system_finish(
            request=request,
            sequence=0,
            terminal_status=TerminalStatus.SUCCEEDED,
        )
        assert await registry.dispatch(
            request, node, MessageFamily.RESULT, finish, graph_id="graph-a"
        ) == "accepted"
        registry.cleanup_request(request)

        assert await registry.dispatch(
            request, node, MessageFamily.RESULT, finish, graph_id="graph-a"
        ) == "accepted"
        with pytest.raises(ProtocolInvariantError, match="conflict"):
            await registry.dispatch(
                request, node, MessageFamily.RESULT, finish, graph_id="graph-b"
            )
        with pytest.raises(ProtocolInvariantError, match="conflict"):
            await registry.dispatch(
                request, "entry.other", MessageFamily.RESULT, finish,
                graph_id="graph-a",
            )

    asyncio.run(asyncio.wait_for(exercise(), 2.0))


@pytest.mark.performance_fast
def test_concurrent_terminal_retry_cannot_join_another_graph_or_target_flight():
    async def exercise():
        registry = HandlerRegistry()
        request = RequestKey("terminal-binding", "inflight")
        node = "entry.graph_call.run"
        entered = asyncio.Event()
        release = asyncio.Event()

        async def receive(_):
            entered.set()
            await release.wait()
            return "accepted"

        registry.bind_graph(request, "graph-a")
        registry.register(request, node, HandlerSet(on_result=receive))
        finish = make_system_finish(
            request=request,
            sequence=0,
            terminal_status=TerminalStatus.SUCCEEDED,
        )
        owner = asyncio.create_task(
            registry.dispatch(
                request, node, MessageFamily.RESULT, finish, graph_id="graph-a"
            )
        )
        await entered.wait()
        exact = asyncio.create_task(
            registry.dispatch(
                request, node, MessageFamily.RESULT, finish, graph_id="graph-a"
            )
        )
        with pytest.raises(ProtocolInvariantError, match="conflict"):
            await registry.dispatch(
                request, node, MessageFamily.RESULT, finish, graph_id="graph-b"
            )
        with pytest.raises(ProtocolInvariantError, match="conflict"):
            await registry.dispatch(
                request, "entry.other", MessageFamily.RESULT, finish,
                graph_id="graph-a",
            )
        release.set()
        assert await owner == "accepted"
        assert await exact == "accepted"

    asyncio.run(asyncio.wait_for(exercise(), 2.0))


@pytest.mark.performance_fast
def test_missing_family_handler_fails_replay_flight_and_retry_never_hangs():
    async def exercise():
        registry = HandlerRegistry()
        request = RequestKey("replay", "missing-family")
        node = "entry.graph_call.run"
        registry.bind_graph(request, "graph")
        registry.register(request, node, HandlerSet(on_data=lambda _: None))
        result = make_result(
            request=request,
            sequence=0,
            kind=ResultKind.WAIT,
            data={"value": 1},
        )
        for _ in range(2):
            with pytest.raises(Exception, match="no result handler"):
                await asyncio.wait_for(
                    registry.dispatch(
                        request, node, MessageFamily.RESULT, result, graph_id="graph"
                    ),
                    0.2,
                )
        assert registry._replay_flights == {}

    asyncio.run(asyncio.wait_for(exercise(), 2.0))


@pytest.mark.performance_fast
def test_different_system_finish_ids_are_request_single_flight_and_first_wins():
    async def exercise():
        registry = HandlerRegistry()
        request = RequestKey("terminal", "two-finishes")
        node = "entry.graph_call.run"
        entered = asyncio.Event()
        release = asyncio.Event()
        applied = []

        async def receive(message):
            applied.append(message.message_id)
            entered.set()
            await release.wait()

        registry.bind_graph(request, "graph")
        registry.register(request, node, HandlerSet(on_result=receive))
        first = make_system_finish(
            request=request,
            sequence=0,
            terminal_status=TerminalStatus.SUCCEEDED,
        )
        conflict = make_system_finish(
            request=request,
            sequence=1,
            terminal_status=TerminalStatus.SUCCEEDED,
        )
        owner = asyncio.create_task(
            registry.dispatch(
                request, node, MessageFamily.RESULT, first, graph_id="graph"
            )
        )
        await entered.wait()
        with pytest.raises(ProtocolInvariantError, match="conflict"):
            await registry.dispatch(
                request, node, MessageFamily.RESULT, conflict, graph_id="graph"
            )
        release.set()
        await owner
        await registry.dispatch(
            request, node, MessageFamily.RESULT, first, graph_id="graph"
        )
        with pytest.raises(ProtocolInvariantError, match="conflict"):
            await registry.dispatch(
                request, node, MessageFamily.RESULT, conflict, graph_id="graph"
            )
        assert applied == [first.message_id]
        assert registry._finish_reservations == {}
        assert registry._replay_flights == {}

    asyncio.run(asyncio.wait_for(exercise(), 2.0))


@pytest.mark.performance_fast
def test_repeated_graph_call_cancel_has_no_linear_runtime_residue():
    asyncio.run(_exercise_lifecycle(100))


@pytest.mark.performance_slow
def test_graph_call_cancel_soak_has_no_linear_runtime_residue():
    iterations = int(os.environ.get("OMNI_FLOW_SOAK_GC_COUNT", "2000"))
    asyncio.run(_exercise_lifecycle(iterations))
