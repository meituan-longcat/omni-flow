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


async def _exercise_lifecycle(
    iterations, *, terminal_cap=32, collect_cycles=True, failures=False,
):
    node = iface("resource_node", [dep(ROOT, "request", "request")])
    plan = make_plan(node, waits=([dep(n("resource_node"), "answer", "answer")],))
    route_cache = CanonicalRouteCache(_Resolver(), _DirectInstaller())
    transport = InMemoryTransport(history_max_entries=64)
    retained_cap = max(iterations, terminal_cap)
    transport.handlers = HandlerRegistry(
        terminal_ttl_s=3_600,
    )

    async def forward(value):
        await asyncio.sleep(0)
        if failures and value["request"] % 3 == 2:
            raise RuntimeError("lifecycle failure probe")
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
        runtimes = tuple(item.runtime for item in context.coordinators.values())
        context_refs.append(weakref.ref(context))
        if index % (3 if failures else 2) == 1:
            await handle.cancel("soak-cancel")
        results = await asyncio.wait_for(handle.wait(), 2.0)
        if failures and index % 3 == 2:
            assert any(
                item.kind is ResultKind.ERROR
                and "lifecycle failure probe" in str(item.data)
                for item in results
            )
        await asyncio.wait_for(context._finish_task, 2.0)

        assert request not in engine._contexts
        assert not any(key[0] == request for key in transport.handlers._handlers)
        assert request not in transport.handlers._graphs
        assert not any(key[0] == request for key in transport.handlers._bootstraps)
        assert route_cache.peek(request, ROOT) is None
        assert route_cache.peek(request, n("resource_node")) is None
        assert transport.inflight_count(request) == 0
        assert not transport.pending_ids()
        for runtime in runtimes:
            assert runtime._task is None or not runtime._task.done()
            assert runtime.running_activations == ()
            assert not runtime.retains_request_data(request)
            assert runtime.leases._records == {}
            assert runtime.leases._request_ids == {}
            assert runtime.leases._root_ids == {}
            assert runtime.leases._roots == {}
            assert runtime.prefix_buckets.buckets == {}
            assert runtime.abc_buckets._buckets == {}
            assert runtime._requests == {}
            assert runtime.prefix_buckets._requests == {}
            assert runtime.prefix_buckets._collecting == {}
        del context, handle

        if (index + 1) % terminal_cap == 0:
            await asyncio.sleep(0)
            if collect_cycles:
                python_gc.collect()
            segment_live_contexts.append(
                sum(reference() is not None for reference in context_refs)
            )
            assert len(transport.handlers._terminal) <= retained_cap

    if collect_cycles:
        python_gc.collect()
    live_contexts = sum(reference() is not None for reference in context_refs)
    residual = {
        "engine_contexts": len(engine._contexts),
        "live_context_objects": live_contexts,
        "handler_bindings": len(transport.handlers._handlers),
        "handler_graphs": len(transport.handlers._graphs),
        "handler_bootstraps": len(transport.handlers._bootstraps),
        "handler_terminal_tombstones": len(transport.handlers._terminal),
        "handler_delivery_flights": len(transport.handlers._delivery_flights),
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
    assert residual["handler_delivery_flights"] == 0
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
            monotonic=clock,
        )
        requests = [RequestKey("terminal-session", f"gc-{index}") for index in range(5)]
        registry.register(requests[0], "node", HandlerSet(on_data=lambda _: None))

        for request in requests:
            registry.mark_terminal(request)
            registry.cleanup_request(request)

        assert len(registry._handlers) == 0
        assert len(registry._terminal) == len(requests)
        assert all(registry.is_terminal(request) for request in requests)

        clock.now = 5.0
        assert not registry.is_terminal(requests[-1])
        assert len(registry._terminal) == 0

    asyncio.run(exercise())


@pytest.mark.performance_fast
def test_rejected_unknown_frame_releases_orphan_request_admission():
    async def exercise():
        registry = HandlerRegistry()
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
            assert registry._delivery_flights == {}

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
        with pytest.raises(ProtocolInvariantError, match="terminal"):
            await registry.dispatch(
                request, node, MessageFamily.RESULT, finish, graph_id="graph"
            )
        assert first is None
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

        with pytest.raises(ProtocolInvariantError, match="terminal"):
            await registry.dispatch(
                request, node, MessageFamily.RESULT, finish, graph_id="graph-a"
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
        with pytest.raises(ProtocolInvariantError, match="already active"):
            await registry.dispatch(
                request, "entry.other", MessageFamily.RESULT, finish,
                graph_id="graph-a",
            )
        with pytest.raises(ProtocolInvariantError, match="already active"):
            await exact
        assert not owner.done()
        release.set()
        assert await owner == "accepted"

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
        assert registry._delivery_flights == {}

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
        with pytest.raises(ProtocolInvariantError, match="terminal"):
            await registry.dispatch(
                request, node, MessageFamily.RESULT, first, graph_id="graph"
            )
        with pytest.raises(ProtocolInvariantError, match="conflict"):
            await registry.dispatch(
                request, node, MessageFamily.RESULT, conflict, graph_id="graph"
            )
        assert applied == [first.message_id]
        assert registry._finish_reservations == {}
        assert registry._delivery_flights == {}

    asyncio.run(asyncio.wait_for(exercise(), 2.0))


@pytest.mark.performance_fast
def test_repeated_graph_call_cancel_has_no_linear_runtime_residue():
    asyncio.run(_exercise_lifecycle(100))


@pytest.mark.parametrize("failures", [False, True])
def test_retired_requests_release_without_cyclic_gc(failures, caplog):
    # Pytest's log capture deliberately retains exc_info and its request
    # frames. That external owner is outside the lifecycle under test.
    caplog.set_level(50, logger="omni_flow.control_flow.execution.engine")
    enabled = python_gc.isenabled()
    python_gc.disable()
    try:
        asyncio.run(_exercise_lifecycle(128, collect_cycles=False, failures=failures))
    finally:
        if enabled:
            python_gc.enable()


@pytest.mark.performance_slow
def test_graph_call_cancel_soak_has_no_linear_runtime_residue():
    iterations = int(os.environ.get("OMNI_FLOW_SOAK_GC_COUNT", "2000"))
    asyncio.run(_exercise_lifecycle(iterations))


def test_role_terminal_joins_cleanup_without_creating_cancelled_contexts(monkeypatch):
    from omni_flow.control_flow.execution.engine import GraphCallContext
    from omni_flow.control_flow.roles import RoleImpl
    from omni_flow.control_flow.roles.role import _GraphCallControl
    from omni_flow.control_flow.tests.test_roles_facade import _real_plan

    contexts = []
    original = GraphCallContext.__init__

    def track(context, *args, **kwargs):
        original(context, *args, **kwargs)
        contexts.append(weakref.ref(context))

    monkeypatch.setattr(GraphCallContext, "__init__", track)
    signals = []
    initialize_control = _GraphCallControl.__init__

    def track_control(control, *args, **kwargs):
        initialize_control(control, *args, **kwargs)
        signals.append(weakref.ref(control.cancel_requested))

    monkeypatch.setattr(_GraphCallControl, "__init__", track_control)

    class Worker(RoleImpl):
        async def double(self, meta, inputs):
            return {"answer": inputs["request"] * 2}

    async def run():
        role = Worker("worker", "", _compiled_plans={"run": _real_plan()}, _test_mode=True)
        try:
            for index in range(128):
                handle = await role.start_graph_call(
                    "run", "session", {"request": index}, gc_id=str(index),
                )
                async for result in handle:
                    result.release()
                del handle, result
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert all(reference() is None for reference in contexts)
            assert all(reference() is None for reference in signals)
        finally:
            await role.stop_async()

    enabled = python_gc.isenabled()
    python_gc.disable()
    try:
        asyncio.run(run())
    finally:
        if enabled:
            python_gc.enable()


def test_unregistered_materialization_handler_releases_owner_without_gc():
    from omni_flow.control_flow.transport import ZmqTransport
    from omni_flow.control_flow.tests.test_roles_facade import _metadata_role

    class Owner:
        async def receive(self, event):
            return event

        def mark_resource(self):
            pass

    registry = HandlerRegistry()
    transport = object.__new__(ZmqTransport)
    transport.register_handlers = registry.register
    role = _metadata_role()
    role.transport = transport
    role._install_inbound_materialization_handler()

    loop = asyncio.new_event_loop()
    enabled = python_gc.isenabled()
    python_gc.disable()
    try:
        owner = Owner()
        reference = weakref.ref(owner)
        request = RequestKey("materialization", "retired")
        transport.register_handlers(
            request, "node",
            HandlerSet(on_data=owner.receive, on_resource_activity=owner.mark_resource),
            loop=loop,
        )
        del owner
        assert reference() is not None
        registry.unregister(request, "node")
        assert reference() is None
    finally:
        loop.close()
        if enabled:
            python_gc.enable()
