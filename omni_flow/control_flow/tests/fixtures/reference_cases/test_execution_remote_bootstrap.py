from __future__ import annotations

import asyncio
import concurrent.futures
import functools
import os
import threading
import time
from unittest.mock import patch

import pytest

from omni_flow.control_flow.execution import ControlFlowEngine
from omni_flow.control_flow.execution.coordinator import NodeExecutionCoordinator
from omni_flow.control_flow.graph.compiler import compile_graph
from omni_flow.control_flow.graph.graph_parser import (
    Graph,
    GraphCallNode,
    InterfaceNode,
)
from omni_flow.control_flow.protocol import (
    DataEvent,
    LeaseOutcome,
    LeaseSeal,
    PathToken,
    ProtocolInvariantError,
    RequestKey,
    ResultEnvelope,
    ResultKind,
    TerminalStatus,
    make_delivery_id,
    make_event_id,
    make_lease_id,
    make_result,
    make_system_finish,
)
from omni_flow.control_flow.runtime.errors import RuntimeInvariantError
from omni_flow.control_flow.transport import (
    DeliveryFailed,
    Endpoint,
    HandlerSet,
    InMemoryTransport,
    LateBusinessMessage,
    MessageFamily,
    ZmqTransport,
)

from omni_flow.control_flow.tests.test_execution_engine import (
    ROOT,
    dep,
    external,
    iface,
    make_plan,
    n,
)


def async_test(function):
    @functools.wraps(function)
    def run():
        return asyncio.run(asyncio.wait_for(function(), 3.0))

    return run


class GateResultOwnerDispatchTransport(InMemoryTransport):
    """Pause before the unique result-owner handler is dispatched."""

    def __init__(self) -> None:
        super().__init__()
        self.business_entered = asyncio.Event()
        self.business_release = asyncio.Event()
        self.finish_entered = asyncio.Event()
        self.finish_release = asyncio.Event()

    async def send_result(self, event, *, target_node, **kwargs):
        if target_node == "__result_owner__":
            if event.kind is ResultKind.SYSTEM_FINISH:
                self.finish_entered.set()
                await self.finish_release.wait()
            else:
                self.business_entered.set()
                await self.business_release.wait()
        return await super().send_result(
            event, target_node=target_node, **kwargs
        )


class LoseFirstFinalAckTransport(InMemoryTransport):
    def __init__(self) -> None:
        super().__init__()
        self.final_attempts = []

    async def send_result(self, event, *, target_node, **kwargs):
        result = await super().send_result(
            event, target_node=target_node, **kwargs
        )
        if event.kind is ResultKind.SYSTEM_FINISH:
            self.final_attempts.append(event)
            if len(self.final_attempts) == 1:
                raise DeliveryFailed("final-ack-lost")
        return result


class LoseFirstErrorAckTransport(InMemoryTransport):
    def __init__(self) -> None:
        super().__init__()
        self.error_attempts = []

    async def send_result(self, event, *, target_node, **kwargs):
        result = await super().send_result(
            event, target_node=target_node, **kwargs
        )
        if event.kind is ResultKind.ERROR:
            self.error_attempts.append(event)
            if len(self.error_attempts) == 1:
                raise DeliveryFailed("error-ack-lost")
        return result


class GatePreFinishFlushTransport(InMemoryTransport):
    def __init__(self) -> None:
        super().__init__()
        self.flush_entered = asyncio.Event()
        self.flush_release = asyncio.Event()

    async def flush(self, request):
        self.flush_entered.set()
        await self.flush_release.wait()
        await super().flush(request)


class GateRetirementFlushTransport(GatePreFinishFlushTransport):
    pass


class GateWaitBeforeOwnerTransport(InMemoryTransport):
    def __init__(self) -> None:
        super().__init__()
        self.wait_entered = asyncio.Event()
        self.wait_release = asyncio.Event()
        self.error_committed = asyncio.Event()

    async def send_result(self, event, *, target_node, **kwargs):
        if event.kind is ResultKind.WAIT:
            self.wait_entered.set()
            await self.wait_release.wait()
        result = await super().send_result(
            event, target_node=target_node, **kwargs
        )
        if event.kind is ResultKind.ERROR:
            self.error_committed.set()
        return result


async def start_shared_graph(
    *,
    plan,
    forwards,
    request: RequestKey,
    transport: InMemoryTransport | None = None,
):
    """Run origin and remote contexts through one actual HandlerRegistry."""

    shared = transport or InMemoryTransport()
    remote = ControlFlowEngine(
        plan,
        forwards,
        transport=shared,
        graph_id="graph-v1",
        local_role="worker",
    )
    origin = ControlFlowEngine(
        plan,
        {},
        transport=shared,
        graph_id="graph-v1",
        local_role="entry",
    )
    bootstrapped = asyncio.Event()

    async def bootstrap(*args):
        await remote.bootstrap_remote_handler(*args)
        bootstrapped.set()

    shared.handlers.set_bootstrap(bootstrap)
    handle = await origin.start_graph_call(
        request, ROOT, {"request": 2}, cancel_pre_call=False
    )
    await asyncio.wait_for(bootstrapped.wait(), 1.0)
    remote_context = remote._contexts[request]
    return handle, remote, remote_context


async def run_shared_graph(
    *,
    plan,
    forwards,
    request: RequestKey,
    transport: InMemoryTransport | None = None,
):
    handle, remote, remote_context = await start_shared_graph(
        plan=plan,
        forwards=forwards,
        request=request,
        transport=transport,
    )
    results = await asyncio.wait_for(handle.wait(), 1.0)
    await handle._context._finish_task
    await asyncio.sleep(0)
    return results, handle._context, remote, remote_context


def assert_context_state_zero(context) -> None:
    assert context.lifecycle.activity.counts == {}, (
        context.lifecycle.activity.counts,
        tuple((task.get_name(), task.done()) for task in context._tasks),
    )
    assert context._open_leases == {}
    assert context._tasks == set()


_REMOTE_IDLE_TTL_ENV = "__OMNI_FLOW_REMOTE_CONTEXT_IDLE_TTL_SEC__"
_REMOTE_IDLE_TTL_SEC = 0.05
_REMOTE_HARD_ORPHAN_TTL_ENV = (
    "__OMNI_FLOW_REMOTE_CONTEXT_HARD_ORPHAN_TTL_SEC__"
)


async def wait_for_remote_retire(
    engine: ControlFlowEngine,
    request: RequestKey,
    *,
    timeout: float = 1.0,
) -> None:
    deadline = time.monotonic() + timeout
    while request in engine._contexts:
        if time.monotonic() >= deadline:
            raise AssertionError(f"remote context did not retire after idle TTL: {request!r}")
        await asyncio.sleep(0.005)


def one_worker_plan():
    node = iface("a", [dep(ROOT, "request", "request")])
    return make_plan(node), n("a")


@async_test
async def test_remote_contexts_share_lazy_node_runtimes_without_assuming_path():
    """Bindings cover dynamic paths; reducer state appears only on traffic."""

    left = iface("dynamic_left", [dep(ROOT, "request", "request")])
    right = iface("dynamic_right", [dep(ROOT, "request", "request")])
    plan = make_plan(left, right)
    engine = ControlFlowEngine(
        plan,
        {
            n("dynamic_left"): lambda _: None,
            n("dynamic_right"): lambda _: None,
        },
        graph_id="dynamic-graph",
        local_role="worker",
    )
    request_a = RequestKey("session", "dynamic-a")
    request_b = RequestKey("session", "dynamic-b")

    context_a = await engine.attach_remote_graph_call(
        request_a, n("dynamic_left"), "dynamic-graph"
    )
    context_b = await engine.attach_remote_graph_call(
        request_b, n("dynamic_right"), "dynamic-graph"
    )
    try:
        # Every possible local target has a lightweight request handler, so a
        # later dynamic branch does not require a second request bootstrap.
        assert set(context_a.coordinators) == {
            n("dynamic_left"), n("dynamic_right")
        }
        assert set(context_b.coordinators) == set(context_a.coordinators)

        # Execution facilities are shared per node across requests, but no
        # reducer task/state is created merely because a static node exists.
        for node in context_a.coordinators:
            runtime_a = context_a.coordinators[node].runtime
            runtime_b = context_b.coordinators[node].runtime
            assert runtime_a is runtime_b
            assert runtime_a._task is None
        assert context_a._started_coordinators == set()
        assert context_b._started_coordinators == set()
    finally:
        await engine._retire(context_a)
        await engine._retire(context_b)
    assert engine._runtime_pool
    assert all(entry.users == 0 for entry in engine._runtime_pool.values())
    await engine.shutdown()
    assert engine._runtime_pool == {}


def retirement_data(
    request: RequestKey,
    target_node: str,
    *,
    ordinal: int = 0,
    source_node: str = "entry.source",
    group_id: str = "group",
    slot_id: str = "slot",
) -> DataEvent:
    suffix = "" if ordinal == 0 else f"-{ordinal}"
    activation_id = f"retirement-activation{suffix}"
    event_id = make_event_id(activation_id, source_node, 0)
    delivery_id = make_delivery_id(
        event_id,
        "retirement-route",
        target_node,
        group_id,
        slot_id,
        0,
    )
    return DataEvent(
        request=request,
        event_id=event_id,
        delivery_id=delivery_id,
        activation_id=activation_id,
        source_node=source_node,
        target_node=target_node,
        route_id="retirement-route",
        group_id=group_id,
        slot_id=slot_id,
        path=(PathToken(source_node, activation_id, 0, event_id),),
        payload={"request": 1},
        order_lane_id=f"retirement-lane{suffix}",
        predecessor_delivery_id=None,
        order_event_id=event_id,
    )


@async_test
async def test_idle_resource_releaser_runs_once_per_local_idle_epoch():
    plan, worker = one_worker_plan()
    request = RequestKey("idle-resource", "epochs")
    releases = []
    engine = ControlFlowEngine(
        plan,
        {worker: lambda _: None},
        graph_id="graph-v1",
        local_role="worker",
    )
    context = await engine.attach_remote_graph_call(
        request,
        worker,
        "graph-v1",
        idle_resource_releaser=lambda: releases.append(request),
    )

    context._mark_resource_activity()
    context._acquire_activity("activation")
    context._mark_resource_activity()
    context._acquire_activity("activation")
    await context._release_activity("activation")
    assert releases == []
    await context._release_activity("activation")
    await context._wait_for_idle_release()
    assert releases == [request]

    # A later delivery creates a new local activity epoch and owns newly
    # allocated temporary buffers, so reaching idle must release again.
    context._mark_resource_activity()
    context._acquire_activity("activation")
    await context._release_activity("activation")
    await context._wait_for_idle_release()
    assert releases == [request, request]
    await engine.close_graph_call(request)


@async_test
@patch.dict("os.environ", {_REMOTE_IDLE_TTL_ENV: str(_REMOTE_IDLE_TTL_SEC)})
async def test_in_memory_remote_idle_retirement_creates_fresh_context_on_new_data():
    plan, worker = one_worker_plan()
    request = RequestKey("idle-rebootstrap", "in-memory-generation")
    transport = InMemoryTransport()
    received = []
    consumed = asyncio.Event()

    def consume(payload):
        received.append(payload)
        consumed.set()

    remote = ControlFlowEngine(
        plan,
        {worker: consume},
        transport=transport,
        graph_id="graph-v1",
        local_role="worker",
    )

    async def bootstrap(request_, node_key, graph_id, origin):
        await remote.bootstrap_remote_handler(
            request_, node_key, graph_id, origin
        )

    transport.set_bootstrap(bootstrap)
    transport.bind_graph(request, "graph-v1")
    from omni_flow.control_flow.runtime.activity import WorkLedger
    ledger = WorkLedger("source")
    transport.register_handlers(request, "__work_owner__", HandlerSet(
        on_work=lambda batch: ledger.apply(batch.message_id, opened=batch.opened, closed=batch.closed)
    ))
    target_group = plan.group_plan(worker, "input_0")
    target_slot = target_group.slots[0]

    first = retirement_data(
        request,
        worker,
        source_node=target_slot.source_node,
        group_id=target_group.port.group_id,
        slot_id=target_slot.slot_id,
    )
    ledger.apply("first", opened=(first.message_id,))
    await transport.send_data(first, work_id=first.message_id)
    first_context = remote._contexts[request]
    await consumed.wait()
    assert received == [first.payload]
    await wait_for_remote_retire(remote, request)

    # The new message id cannot be satisfied by exact replay.  It must cross
    # InMemoryTransport's shared-participant retirement boundary, run lazy
    # bootstrap in the next registration generation, and execute against a
    # genuinely new GraphCallContext rather than the closed first context.
    second = retirement_data(
        request,
        worker,
        ordinal=1,
        source_node=target_slot.source_node,
        group_id=target_group.port.group_id,
        slot_id=target_slot.slot_id,
    )
    consumed.clear()
    ledger.apply("second", opened=(second.message_id,))
    await transport.send_data(second, work_id=second.message_id)
    second_context = remote._contexts[request]
    await consumed.wait()
    assert second_context is not first_context
    assert received == [first.payload, second.payload]

    await wait_for_remote_retire(remote, request)
    ledger.apply("source-complete", closed=("source",))
    assert ledger.idle

    await remote.close_graph_call(request)
    await transport.cleanup_request(request)


@async_test
async def test_remote_cancel_publishes_status_without_waiting_for_system_finish():
    plan, worker = one_worker_plan()
    request = RequestKey("remote-cancel-status", "participant")
    transport = InMemoryTransport()
    received = []
    engine = ControlFlowEngine(
        plan,
        {worker: lambda payload: received.append(payload)},
        transport=transport,
        graph_id="graph-v1",
        local_role="worker",
    )
    await engine.attach_remote_graph_call(
        request, worker, "graph-v1"
    )

    # A remote participant has no finish task and never receives the owner's
    # SYSTEM_FINISH.  Its real cancel_gc -> GraphCallContext.cancel path must
    # nevertheless publish the immutable cancellation disposition locally.
    await engine.cancel_gc(request, "distributed user cancel")
    assert (
        transport.handlers._terminal_status_hints[request]
        is TerminalStatus.CANCELLED
    )
    assert not transport.handlers.is_terminal(request)

    ack = await transport.send_data(retirement_data(request, worker))
    assert ack is None
    assert received == []

    await engine.close_graph_call(request)
    await transport.cleanup_request(request)
    assert (
        transport.handlers._terminal[request].terminal_status
        is TerminalStatus.CANCELLED
    )


@async_test
async def test_idle_resource_release_waits_for_reducer_owned_values():
    plan, worker = one_worker_plan()
    request = RequestKey("idle-resource", "retained")
    releases = []
    engine = ControlFlowEngine(
        plan,
        {worker: lambda _: None},
        graph_id="graph-v1",
        local_role="worker",
    )
    context = await engine.attach_remote_graph_call(
        request,
        worker,
        "graph-v1",
        idle_resource_releaser=lambda: releases.append(request),
    )
    runtime = next(iter(context.coordinators.values())).runtime
    retained = True
    original = runtime.retains_request_data
    runtime.retains_request_data = lambda request_: (
        retained or original(request_)
    )

    context._mark_resource_activity()
    context._acquire_activity("activation")
    await context._release_activity("activation")
    assert releases == []

    retained = False
    await context._inbound_delivery_started()
    await context._inbound_delivery_finished()
    await context._wait_for_idle_release()
    assert releases == [request]
    await engine.close_graph_call(request)


@async_test
async def test_completed_release_failure_remains_visible_until_successful_retry():
    plan, worker = one_worker_plan()
    request = RequestKey("idle-resource", "failed-release")
    failing = True

    async def release():
        if failing:
            raise RuntimeError("MM release not acknowledged")

    engine = ControlFlowEngine(plan, {worker: lambda _: None}, graph_id="graph-v1", local_role="worker")
    context = await engine.attach_remote_graph_call(
        request, worker, "graph-v1", idle_resource_releaser=release,
    )
    try:
        context._mark_resource_activity()
        await context._maybe_release_idle_resources(wait=False)
        await context._idle_release_task
        assert context._idle_release_task is None
        assert context._idle_release_pending
        with pytest.raises(RuntimeError, match="MM release not acknowledged"):
            await context._wait_for_idle_release()
        with pytest.raises(RuntimeError, match="MM release not acknowledged"):
            await context._inbound_delivery_started()
        assert context._inbound_delivery_depth == 0
        from omni_flow.control_flow.protocol import WorkBatch
        with pytest.raises(RuntimeError, match="MM release not acknowledged"):
            await context._receive_work(WorkBatch(
                request, "failed-fence", terminal_status=TerminalStatus.CANCELLED,
                reason="cancelled",
            ))
        failing = False
        await context._receive_work(WorkBatch(
            request, "retried-fence", terminal_status=TerminalStatus.CANCELLED,
            reason="cancelled",
        ))
        assert context._idle_release_error is None
        assert not context._idle_release_pending
        await context._wait_for_idle_release()
    finally:
        failing = False
        await context._maybe_release_idle_resources()
        await engine.close()


@async_test
async def test_new_inbound_delivery_waits_for_async_idle_release():
    plan, worker = one_worker_plan()
    request = RequestKey("idle-resource", "ordered-async-release")
    release_started = asyncio.Event()
    release_allowed = asyncio.Event()
    release_count = 0

    async def release():
        nonlocal release_count
        release_count += 1
        release_started.set()
        await release_allowed.wait()

    engine = ControlFlowEngine(
        plan,
        {worker: lambda _: None},
        graph_id="graph-v1",
        local_role="worker",
    )
    context = await engine.attach_remote_graph_call(
        request,
        worker,
        "graph-v1",
        idle_resource_releaser=release,
    )
    context._mark_resource_activity()
    context._acquire_activity("activation")
    idle = asyncio.create_task(context._release_activity("activation"))
    await release_started.wait()

    inbound = asyncio.create_task(context._inbound_delivery_started())
    await asyncio.sleep(0)
    assert not inbound.done()
    assert context._inbound_delivery_depth == 0

    release_allowed.set()
    await idle
    await inbound
    assert context._inbound_delivery_depth == 1
    context._mark_resource_activity()
    await context._inbound_delivery_finished()
    await context._wait_for_idle_release()
    assert release_count == 2
    await engine.close_graph_call(request)


@async_test
async def test_cancelled_idle_waiter_does_not_cancel_release_barrier():
    plan, worker = one_worker_plan()
    request = RequestKey("idle-resource", "cancelled-release-waiter")
    release_started = asyncio.Event()
    release_allowed = asyncio.Event()

    async def release():
        release_started.set()
        await release_allowed.wait()

    engine = ControlFlowEngine(
        plan,
        {worker: lambda _: None},
        graph_id="graph-v1",
        local_role="worker",
    )
    context = await engine.attach_remote_graph_call(
        request,
        worker,
        "graph-v1",
        idle_resource_releaser=release,
    )
    context._mark_resource_activity()
    context._acquire_activity("activation")
    await context._release_activity("activation")
    await release_started.wait()
    waiter = asyncio.create_task(context._wait_for_idle_release())
    await asyncio.sleep(0)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter

    release_task = context._idle_release_task
    assert release_task is not None and not release_task.cancelled()
    inbound = asyncio.create_task(context._inbound_delivery_started())
    await asyncio.sleep(0)
    assert not inbound.done()

    release_allowed.set()
    await inbound
    assert release_task.done() and not release_task.cancelled()
    await context._inbound_delivery_finished()
    await engine.close_graph_call(request)


@async_test
async def test_cancelled_idle_waiter_needs_no_later_delivery_to_settle_release():
    plan, worker = one_worker_plan()
    request = RequestKey("idle-resource", "cancelled-release-no-followup")
    release_started = asyncio.Event()
    release_allowed = asyncio.Event()

    async def release():
        release_started.set()
        await release_allowed.wait()

    engine = ControlFlowEngine(
        plan,
        {worker: lambda _: None},
        graph_id="graph-v1",
        local_role="worker",
    )
    context = await engine.attach_remote_graph_call(
        request,
        worker,
        "graph-v1",
        idle_resource_releaser=release,
    )
    context._mark_resource_activity()
    context._acquire_activity("activation")
    await context._release_activity("activation")
    await release_started.wait()
    waiter = asyncio.create_task(context._wait_for_idle_release())
    await asyncio.sleep(0)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter

    release_task = context._idle_release_task
    assert release_task is not None
    release_allowed.set()
    await release_task
    await asyncio.sleep(0)

    assert context._idle_release_task is None
    assert context._idle_release_pending is False
    assert context._remote_idle_cleanup_handle is not None
    assert context._remote_hard_orphan_handle is not None
    await engine.close_graph_call(request)


@async_test
async def test_control_only_delivery_does_not_create_empty_release_epoch():
    plan, worker = one_worker_plan()
    request = RequestKey("idle-resource", "control-only")
    releases = []
    engine = ControlFlowEngine(
        plan,
        {worker: lambda _: None},
        graph_id="graph-v1",
        local_role="worker",
    )
    context = await engine.attach_remote_graph_call(
        request,
        worker,
        "graph-v1",
        idle_resource_releaser=lambda: releases.append(request),
    )

    await context._inbound_delivery_started()
    await context._inbound_delivery_finished()
    await context.schedule_control(asyncio.sleep(0))
    await asyncio.sleep(0)
    assert releases == []
    assert context._idle_release_task is None

    # Real resource acquisition must still trigger release after control work.
    context._mark_resource_activity()
    await context.schedule_control(asyncio.sleep(0))
    await context._wait_for_idle_release()
    assert releases == [request]
    await engine.close_graph_call(request)


@async_test
async def test_streamed_result_sinks_do_not_repeat_origin_resource_release():
    node = iface("stream", [dep(ROOT, "request", "request")])
    plan = make_plan(node, waits=([dep(n("stream"), "answer", "answer")],))
    request = RequestKey("idle-resource", "streamed-results")
    transport = InMemoryTransport()
    advance = asyncio.Queue()
    releases = []

    async def forward(_payload):
        for value in range(3):
            await advance.get()
            yield {"answer": value}

    remote = ControlFlowEngine(
        plan, {n("stream"): forward}, transport=transport,
        graph_id="graph-v1", local_role="worker",
    )
    origin = ControlFlowEngine(
        plan, {}, transport=transport,
        graph_id="graph-v1", local_role="entry",
    )
    transport.set_bootstrap(remote.bootstrap_remote_handler)
    handle = await origin.start_graph_call(
        request, ROOT, {"request": 1}, cancel_pre_call=False,
        idle_resource_releaser=lambda: releases.append(request),
    )
    try:
        context = handle._context
        # Let initial source dispatch and its conservative release finish.
        while not context._locally_quiescent():
            await asyncio.sleep(0)
        await context._wait_for_idle_release()
        initial_releases = len(releases)
        stream = handle.__aiter__()
        for value in range(3):
            advance.put_nowait(None)
            result = await anext(stream)
            assert result.kind is ResultKind.WAIT
            assert result.data == {"answer": value}
            while not context._locally_quiescent() and not context._finished.is_set():
                await asyncio.sleep(0)
            await context._wait_for_idle_release()
            assert len(releases) == initial_releases
        results = await handle.wait()
        assert results[-1].kind is ResultKind.SYSTEM_FINISH
    finally:
        await remote.close_graph_call(request)
        await origin.close_graph_call(request)


@async_test
async def test_hard_orphan_ttl_discards_retained_values_and_retires():
    plan, worker = one_worker_plan()
    request = RequestKey("idle-resource", "hard-orphan")
    releases = []
    engine = ControlFlowEngine(
        plan,
        {worker: lambda _: None},
        graph_id="graph-v1",
        local_role="worker",
    )
    context = await engine.attach_remote_graph_call(
        request,
        worker,
        "graph-v1",
        idle_resource_releaser=lambda: releases.append(request),
    )
    coordinator = next(iter(context.coordinators.values()))
    retained = True
    original_retains = coordinator.runtime.retains_request_data
    original_fence = coordinator.fence
    coordinator.runtime.retains_request_data = lambda request_: (
        retained or original_retains(request_)
    )

    async def fence(outcome, reason):
        nonlocal retained
        retained = False
        await original_fence(outcome, reason)

    coordinator.fence = fence
    context._mark_resource_activity()
    with patch.dict(os.environ, {
        _REMOTE_IDLE_TTL_ENV: "0.01",
        _REMOTE_HARD_ORPHAN_TTL_ENV: "0.03",
    }):
        await context._inbound_delivery_started()
        await context._inbound_delivery_finished()
        await asyncio.sleep(0.015)
        assert request in engine._contexts
        await wait_for_remote_retire(engine, request)

    assert releases == [request]


@async_test
async def test_hard_orphan_fences_new_business_before_local_closing():
    plan, worker = one_worker_plan()
    request = RequestKey("idle-resource", "hard-orphan-admission")
    transport = GateRetirementFlushTransport()
    worker_calls = []
    engine = ControlFlowEngine(
        plan,
        {worker: lambda payload: worker_calls.append(payload)},
        transport=transport,
        graph_id="graph-v1",
        local_role="worker",
    )
    context = await engine.attach_remote_graph_call(request, worker, "graph-v1")

    retire = asyncio.create_task(context._retire_remote_hard_orphan())
    await transport.flush_entered.wait()
    event = retirement_data(request, worker)
    pending = asyncio.create_task(transport.handlers.dispatch(
        request, worker, MessageFamily.DATA, event, graph_id="graph-v1"))
    await asyncio.sleep(.02)
    assert not pending.done()
    assert worker_calls == []

    transport.flush_release.set()
    await retire
    # This isolated remote fixture has no surviving origin to bootstrap again.
    with pytest.raises(DeliveryFailed, match="result origin no longer exists"):
        await asyncio.wait_for(pending, 1)
    assert worker_calls == []
    assert request not in engine._contexts


@async_test
async def test_explicit_remote_close_fences_ingress_before_detaching_context():
    plan, worker = one_worker_plan()
    request = RequestKey("remote-close", "ingress-linearization")
    transport = GateRetirementFlushTransport()
    worker_calls = []
    engine = ControlFlowEngine(
        plan,
        {worker: lambda payload: worker_calls.append(payload)},
        transport=transport,
        graph_id="graph-v1",
        local_role="worker",
    )
    await engine.attach_remote_graph_call(
        request, worker, "graph-v1"
    )

    closing = asyncio.create_task(engine.close_graph_call(request))
    await transport.flush_entered.wait()
    event = retirement_data(request, worker)
    pending = asyncio.create_task(transport.handlers.dispatch(
        request, worker, MessageFamily.DATA, event, graph_id="graph-v1"))
    await asyncio.sleep(.02)
    assert not pending.done()
    assert worker_calls == []

    transport.flush_release.set()
    await closing
    # This isolated remote fixture has no surviving origin to bootstrap again.
    with pytest.raises(DeliveryFailed, match="result origin no longer exists"):
        await asyncio.wait_for(pending, 1)
    assert worker_calls == []
    assert request not in engine._contexts


@async_test
async def test_idle_retirement_reopens_admission_if_quiescence_changes():
    plan, worker = one_worker_plan()
    request = RequestKey("idle-resource", "idle-retire-abort")
    transport = GateRetirementFlushTransport()
    engine = ControlFlowEngine(
        plan,
        {worker: lambda _: None},
        transport=transport,
        graph_id="graph-v1",
        local_role="worker",
    )
    context = await engine.attach_remote_graph_call(request, worker, "graph-v1")
    retained = False
    coordinator = next(iter(context.coordinators.values()))
    coordinator.runtime.retains_request_data = lambda request_: retained

    retire = asyncio.create_task(context._retire_remote_idle())
    await transport.flush_entered.wait()
    retained = True
    transport.flush_release.set()
    await retire

    assert request in engine._contexts
    assert context._closing is False
    assert context._remote_retiring is False
    assert request not in transport.handlers._terminal_closing
    assert request not in transport.handlers._retirement_leases
    retained = False
    await engine.close_graph_call(request)


@async_test
async def test_hard_orphan_ttl_never_retires_active_work():
    plan, worker = one_worker_plan()
    request = RequestKey("idle-resource", "hard-orphan-active")
    engine = ControlFlowEngine(
        plan,
        {worker: lambda _: None},
        graph_id="graph-v1",
        local_role="worker",
    )
    context = await engine.attach_remote_graph_call(
        request, worker, "graph-v1"
    )
    context._acquire_activity("activation")
    with patch.dict(os.environ, {
        _REMOTE_IDLE_TTL_ENV: "10",
        _REMOTE_HARD_ORPHAN_TTL_ENV: "0.02",
    }):
        context._maybe_schedule_remote_hard_orphan()
        await asyncio.sleep(0.04)
        assert request in engine._contexts

    await context._release_activity("activation")
    await engine.close_graph_call(request)


@async_test
async def test_remote_execution_releases_resources_before_context_retire():
    plan, worker = one_worker_plan()
    request = RequestKey("idle-resource", "remote-normal")
    transport = InMemoryTransport()
    releases = []
    remote = ControlFlowEngine(
        plan,
        {worker: lambda _payload: None},
        transport=transport,
        graph_id="graph-v1",
        local_role="worker",
    )
    origin = ControlFlowEngine(
        plan,
        {},
        transport=transport,
        graph_id="graph-v1",
        local_role="entry",
    )

    async def bootstrap(request_, node_key, graph_id, origin_):
        await remote.bootstrap_remote_handler(
            request_,
            node_key,
            graph_id,
            origin_,
            idle_resource_releaser=lambda: releases.append(request_),
        )

    transport.set_bootstrap(bootstrap)
    handle = await origin.start_graph_call(
        request, ROOT, {"request": 1}, cancel_pre_call=False
    )
    results = await asyncio.wait_for(handle.wait(), 1.0)
    assert results[-1].kind is ResultKind.SYSTEM_FINISH
    assert releases == [request]
    # Releasing heavy MM buffers is independent from the later context/handler
    # retirement boundary.
    assert request in remote._contexts
    await remote.close_graph_call(request)


@async_test
async def test_cancel_reaches_same_idle_resource_release_boundary():
    plan, worker = one_worker_plan()
    request = RequestKey("idle-resource", "cancel")
    entered = asyncio.Event()
    blocked = asyncio.Event()
    releases = []

    async def forward(_payload):
        entered.set()
        await blocked.wait()
        yield {"answer": 1}

    transport = InMemoryTransport()
    engine = ControlFlowEngine(plan, {worker: forward}, transport=transport)
    handle = await engine.start_graph_call(
        request,
        ROOT,
        {"request": 1},
        cancel_pre_call=False,
        idle_resource_releaser=lambda: releases.append(request),
    )
    try:
        await asyncio.wait_for(entered.wait(), 1.0)
        await handle.cancel("stop")
        results = await asyncio.wait_for(handle.wait(), 1.0)
        assert results[-1].kind is ResultKind.ERROR
        assert results[-1].data["cancelled"] is True
        assert releases == [request]
        # Cancellation settles with ERROR, not SYSTEM_FINISH, so this assertion
        # guards the authoritative GraphSettled.status -> tombstone handoff.
        assert (
            transport.handlers._terminal[request].terminal_status
            is TerminalStatus.CANCELLED
        )
        late_ack = await transport.send_data(
            retirement_data(request, worker)
        )
        assert late_ack is None
    finally:
        blocked.set()


@async_test
async def test_cancel_closes_yielded_forward_before_idle_resource_release():
    producer = iface("producer", [dep(ROOT, "request", "request")])
    consumer = iface(
        "consumer", [dep(n("producer"), "value", "value")]
    )
    plan = make_plan(producer, consumer)
    request = RequestKey("idle-resource", "close-yielded-forward")
    consumer_entered = asyncio.Event()
    consumer_blocked = asyncio.Event()
    close_started = asyncio.Event()
    close_release = asyncio.Event()
    order = []

    async def produce(_payload):
        try:
            yield {"value": 1}
            # Acceptance resumes the producer before the consumer finishes.
            # Keep it live so cancellation, not normal exhaustion, closes it.
            await asyncio.Event().wait()
        finally:
            close_started.set()
            await close_release.wait()
            order.append("producer_closed")

    async def consume(_payload):
        consumer_entered.set()
        await consumer_blocked.wait()

    engine = ControlFlowEngine(
        plan,
        {
            n("producer"): produce,
            n("consumer"): consume,
        },
    )
    handle = await engine.start_graph_call(
        request,
        ROOT,
        {"request": 1},
        cancel_pre_call=False,
        idle_resource_releaser=lambda: order.append("resource_released"),
    )
    await asyncio.wait_for(consumer_entered.wait(), 0.5)

    cancel_task = asyncio.create_task(handle.cancel("stop while routing"))
    await asyncio.wait_for(close_started.wait(), 0.5)
    assert not cancel_task.done()
    assert order == []

    # The source only waits for admission now; cancellation must protect the
    # actual producer activation's generator close, not its former ancestor.
    producer_task = next(
        task for task in handle._context._tasks
        if task.get_name().startswith(f"token-path-activation:{n('producer')}:")
    )
    producer_task.cancel()
    await asyncio.sleep(0)
    assert not producer_task.done()
    assert not cancel_task.done()
    assert order == []

    close_release.set()
    results = await asyncio.wait_for(cancel_task, 0.5)
    assert results[-1].kind is ResultKind.ERROR
    assert results[-1].data["cancelled"] is True
    await handle._context._finish_task
    assert order == ["producer_closed", "resource_released"]


@async_test
async def test_forward_error_reaches_same_idle_resource_release_boundary():
    plan, worker = one_worker_plan()
    request = RequestKey("idle-resource", "error")
    releases = []

    def fail(_payload):
        raise RuntimeError("boom")

    engine = ControlFlowEngine(plan, {worker: fail})
    handle = await engine.start_graph_call(
        request,
        ROOT,
        {"request": 1},
        cancel_pre_call=False,
        idle_resource_releaser=lambda: releases.append(request),
    )
    results = await asyncio.wait_for(handle.wait(), 1.0)
    assert results[-1].kind is ResultKind.ERROR
    assert results[-1].error == "RuntimeError: boom"
    assert releases == [request]


@async_test
async def test_two_remote_result_events_commit_once_at_owner_sequence():
    left_key = "left.interface.emit"
    right_key = "right.interface.emit"
    left = InterfaceNode(
        role="left",
        interface_name="emit",
        inputs_or=[[dep(ROOT, "request", "request")]],
    )
    right = InterfaceNode(
        role="right",
        interface_name="emit",
        inputs_or=[[dep(ROOT, "request", "request")]],
    )
    call = GraphCallNode(
        role="entry",
        call_name="run",
        inputs_or=[[external("request")]],
    )
    plan = compile_graph(Graph(
        roles=["entry", "left", "right"],
        interface_nodes={left_key: left, right_key: right},
        graph_call_nodes={ROOT: call},
        all_nodes=[call, left, right],
    ))
    request = RequestKey("session", "two-result-producers")
    transport = InMemoryTransport()
    release = asyncio.Event()
    entered = {"left": asyncio.Event(), "right": asyncio.Event()}
    remotes = {}
    handle = None

    async def hold(role, _):
        entered[role].set()
        await release.wait()
        return None

    for role, node_key in (("left", left_key), ("right", right_key)):
        remotes[role] = ControlFlowEngine(
            plan,
            {node_key: functools.partial(hold, role)},
            transport=transport,
            graph_id="graph-v1",
            local_role=role,
        )
    origin = ControlFlowEngine(
        plan,
        {},
        transport=transport,
        graph_id="graph-v1",
        local_role="entry",
    )

    async def bootstrap(request_, node_key, graph_id, origin_):
        role = node_key.split(".", 1)[0]
        await remotes[role].bootstrap_remote_handler(
            request_, node_key, graph_id, origin_
        )

    transport.handlers.set_bootstrap(bootstrap)
    try:
        handle = await origin.start_graph_call(
            request, ROOT, {"request": 1}, cancel_pre_call=False
        )
        await asyncio.gather(
            remotes["left"].attach_remote_graph_call(
                request, left_key, "graph-v1", graph_call=ROOT
            ),
            remotes["right"].attach_remote_graph_call(
                request, right_key, "graph-v1", graph_call=ROOT
            ),
        )
        await asyncio.wait_for(
            asyncio.gather(*(event.wait() for event in entered.values())),
            1.0,
        )
        left_context = remotes["left"]._contexts[request]
        right_context = remotes["right"]._contexts[request]

        right_event = await right_context._publish_result(
            ResultKind.WAIT,
            {"producer": "right"},
            identity=("test", "right"),
        )
        left_event = await left_context._publish_result(
            ResultKind.BUSINESS_FINISH,
            {"producer": "left"},
            identity=("test", "left"),
        )
        # Result sequencing owns semantic idempotency; transport keeps no replay cache.
        await transport.send_result(right_event, target_node="__result_owner__")
        conflict = ResultEnvelope(
            request=right_event.request,
            result_id=right_event.result_id,
            sequence=right_event.sequence,
            kind=right_event.kind,
            data={"producer": "conflict"},
            error=right_event.error,
        )
        with pytest.raises(ProtocolInvariantError, match="conflict"):
            await transport.send_result(conflict, target_node="__result_owner__")

        public = handle.results
        assert [(item.sequence, item.kind, dict(item.data)) for item in public] == [
            (0, ResultKind.WAIT, {"producer": "right"}),
            (1, ResultKind.BUSINESS_FINISH, {"producer": "left"}),
        ]
        assert left_context.lifecycle.results.results == ()
        assert right_context.lifecycle.results.results == ()

        release.set()
        results = await asyncio.wait_for(handle.wait(), 1.0)
        assert [item.sequence for item in results] == [0, 1, 2]
        assert results[-1].kind is ResultKind.SYSTEM_FINISH
        assert sum(
            item.kind is ResultKind.SYSTEM_FINISH for item in results
        ) == 1
    finally:
        release.set()
        if handle is not None and not handle._context._finished.is_set():
            await asyncio.wait_for(handle.wait(), 1.0)
        await asyncio.gather(*(
            remote.close_graph_call(request) for remote in remotes.values()
        ))

@async_test
async def test_result_stream_is_invisible_before_owner_handler_dispatch():
    node = iface("owner_gate", [dep(ROOT, "request", "request")])
    plan = make_plan(
        node,
        waits=([dep(n("owner_gate"), "answer", "answer")],),
    )
    request = RequestKey("session", "result-owner-dispatch-gate")
    transport = GateResultOwnerDispatchTransport()
    engine = ControlFlowEngine(
        plan,
        {n("owner_gate"): lambda _: {"answer": 7}},
        transport=transport,
    )
    handle = None
    first_task = None
    wait_task = None
    try:
        handle = await engine.start_graph_call(request, ROOT, {"request": 1})
        first_task = asyncio.create_task(anext(handle.__aiter__()))
        await asyncio.wait_for(transport.business_entered.wait(), 1.0)
        await asyncio.sleep(0)
        assert not first_task.done()
        assert handle.results == ()

        transport.business_release.set()
        first = await asyncio.wait_for(first_task, 1.0)
        assert first.kind is ResultKind.WAIT
        assert first.sequence == 0

        await asyncio.wait_for(transport.finish_entered.wait(), 1.0)
        wait_task = asyncio.create_task(handle.wait())
        await asyncio.sleep(0)
        assert not wait_task.done()
        assert not handle._context.lifecycle.results.finished
        assert [item.kind for item in handle.results] == [ResultKind.WAIT]
        # The graph outcome is already frozen even though SYSTEM_FINISH has not
        # reached its handler/ACK boundary.  Transport must know that status in
        # this interval without claiming final-message identity prematurely.
        assert (
            transport.handlers._terminal_status_hints[request]
            is TerminalStatus.SUCCEEDED
        )
        assert not transport.handlers.is_terminal(request)

        transport.finish_release.set()
        results = await asyncio.wait_for(wait_task, 1.0)
        assert [item.sequence for item in results] == [0, 1]
        assert results[-1].kind is ResultKind.SYSTEM_FINISH
    finally:
        transport.business_release.set()
        transport.finish_release.set()
        for task in (first_task, wait_task):
            if task is not None and not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)


@async_test
async def test_tail_finalizers_are_ordered_once_after_public_final():
    node = iface("finalizer_gate", [dep(ROOT, "request", "request")])
    plan = make_plan(node)
    request = RequestKey("session", "pre-finish-finalizer-gate")
    work_entered = asyncio.Event()
    work_release = asyncio.Event()
    finalizer_entered = asyncio.Event()
    finalizer_release = asyncio.Event()
    order = []

    async def work(_):
        work_entered.set()
        await work_release.wait()
        return None

    engine = ControlFlowEngine(plan, {n("finalizer_gate"): work})
    handle = await engine.start_graph_call(request, ROOT, {"request": 1})
    context = handle._context

    async def first_finalizer():
        order.append("first-enter")
        finalizer_entered.set()
        await finalizer_release.wait()
        order.append("first-exit")

    async def second_finalizer():
        order.append("second")

    context.register_pre_finish_finalizer(first_finalizer)
    context.register_pre_finish_finalizer(second_finalizer)
    extra_waiters = []
    try:
        await asyncio.wait_for(work_entered.wait(), 1.0)
        work_release.set()
        await asyncio.wait_for(finalizer_entered.wait(), 1.0)
        assert context.lifecycle.results.state == "FINISHED"
        assert context.lifecycle.results.finished
        assert handle.results[-1].kind is ResultKind.SYSTEM_FINISH
        assert context._started_coordinators == set()
        assert context._open_leases == {}
        assert context._registered_handler_nodes == {"__result_owner__"}
        with pytest.raises(RuntimeError, match="closed"):
            context.register_pre_finish_finalizer(lambda: None)

        extra_waiters = [
            asyncio.create_task(context.run_pre_finish_finalizers())
            for _ in range(2)
        ]
        await asyncio.sleep(0)
        assert order == ["first-enter"]
        finalizer_release.set()
        await asyncio.wait_for(
            asyncio.gather(*extra_waiters), 1.0
        )
        results = await asyncio.wait_for(handle.wait(), 1.0)
        assert order == ["first-enter", "first-exit", "second"]
        assert results[-1].kind is ResultKind.SYSTEM_FINISH
        assert results[-1].terminal_status is TerminalStatus.SUCCEEDED
    finally:
        work_release.set()
        finalizer_release.set()
        for task in extra_waiters:
            if not task.done():
                task.cancel()
        if extra_waiters:
            await asyncio.gather(*extra_waiters, return_exceptions=True)


@async_test
async def test_initial_finalizer_runs_after_instant_graph_public_final():
    plan, worker = one_worker_plan()
    request = RequestKey("session", "initial-finalizer-before-start")
    entered = asyncio.Event()
    release = asyncio.Event()

    async def initial_cleanup():
        entered.set()
        await release.wait()

    engine = ControlFlowEngine(plan, {worker: lambda _: None})
    handle = await engine.start_graph_call(
        request,
        ROOT,
        {"request": 1},
        pre_finish_finalizers=(initial_cleanup,),
    )
    wait_task = asyncio.create_task(handle.wait())
    try:
        await asyncio.wait_for(entered.wait(), 1.0)
        await asyncio.sleep(0)
        assert wait_task.done()
        assert not handle._context._finish_task.done()
        assert handle._context.lifecycle.results.state == "FINISHED"
        assert handle._context.lifecycle.results.finished
        assert handle.results[-1].kind is ResultKind.SYSTEM_FINISH
        with pytest.raises(RuntimeError, match="closed"):
            handle.register_pre_finish_finalizer(lambda: None)
        release.set()
        results = await asyncio.wait_for(wait_task, 1.0)
        await handle._context._finish_task
        assert [item.kind for item in results] == [ResultKind.SYSTEM_FINISH]
        assert results[-1].terminal_status is TerminalStatus.SUCCEEDED
    finally:
        release.set()
        if not wait_task.done():
            wait_task.cancel()
            await asyncio.gather(wait_task, return_exceptions=True)


@async_test
async def test_route_cache_cleanup_runs_after_final_publication():
    plan, worker = one_worker_plan()
    request = RequestKey("session", "route-cleanup-gate")
    cleanup_entered = asyncio.Event()
    cleanup_release = asyncio.Event()

    class GatedRoutes:
        async def resolve(self, *_args):
            return None

        async def cleanup_request(self, current):
            assert current == request
            cleanup_entered.set()
            await cleanup_release.wait()

    engine = ControlFlowEngine(
        plan,
        {worker: lambda _: None},
        route_cache=GatedRoutes(),
    )
    handle = await engine.start_graph_call(request, ROOT, {"request": 1})
    wait_task = asyncio.create_task(handle.wait())
    try:
        await asyncio.wait_for(cleanup_entered.wait(), 1.0)
        await asyncio.sleep(0)
        assert wait_task.done()
        assert not handle._context._finish_task.done()
        assert handle._context.lifecycle.results.state == "FINISHED"
        assert handle._context.lifecycle.results.finished
        assert handle.results[-1].kind is ResultKind.SYSTEM_FINISH
        cleanup_release.set()
        results = await asyncio.wait_for(wait_task, 1.0)
        await handle._context._finish_task
        assert results[-1].terminal_status is TerminalStatus.SUCCEEDED
    finally:
        cleanup_release.set()
        if not wait_task.done():
            wait_task.cancel()
            await asyncio.gather(wait_task, return_exceptions=True)


@async_test
async def test_route_cache_cleanup_error_does_not_rewrite_public_final():
    plan, worker = one_worker_plan()
    request = RequestKey("session", "route-cleanup-error")

    class BrokenRoutes:
        async def resolve(self, *_args):
            return None

        def cleanup_request(self, current):
            assert current == request
            raise RuntimeError("route-cleanup-boom")

    engine = ControlFlowEngine(
        plan,
        {worker: lambda _: None},
        route_cache=BrokenRoutes(),
    )
    handle = await engine.start_graph_call(request, ROOT, {"request": 1})
    context = handle._context
    results = await asyncio.wait_for(handle.wait(), 1.0)
    await context._finish_task
    assert [item.kind for item in results] == [ResultKind.SYSTEM_FINISH]
    assert results[0].terminal_status is TerminalStatus.SUCCEEDED
    assert context._finish_task is not None and context._finish_task.done()
    assert request not in engine._contexts


@async_test
async def test_finalizer_error_does_not_rewrite_public_final():
    node = iface("bad_finalizer", [dep(ROOT, "request", "request")])
    plan = make_plan(node)
    request = RequestKey("session", "bad-finalizer")
    started = asyncio.Event()
    release = asyncio.Event()

    async def work(_):
        started.set()
        await release.wait()
        return None

    engine = ControlFlowEngine(plan, {n("bad_finalizer"): work})
    handle = await engine.start_graph_call(request, ROOT, {"request": 1})

    async def bad_cleanup_one():
        raise RuntimeError("cleanup-one")

    async def bad_cleanup_two():
        raise RuntimeError("cleanup-two")

    handle._context.register_pre_finish_finalizer(bad_cleanup_one)
    handle._context.register_pre_finish_finalizer(bad_cleanup_two)
    await asyncio.wait_for(started.wait(), 1.0)
    release.set()
    results = await asyncio.wait_for(handle.wait(), 1.0)
    assert [item.kind for item in results] == [ResultKind.SYSTEM_FINISH]
    assert [item.sequence for item in results] == [0]
    assert results[0].terminal_status is TerminalStatus.SUCCEEDED


@async_test
async def test_business_failure_stays_primary_with_all_cleanup_diagnostics():
    node = iface("business_and_cleanup", [dep(ROOT, "request", "request")])
    plan = make_plan(node)
    request = RequestKey("session", "business-and-cleanup-failure")
    entered = asyncio.Event()
    release = asyncio.Event()

    async def fail(_):
        entered.set()
        await release.wait()
        raise RuntimeError("business-primary")

    engine = ControlFlowEngine(plan, {n("business_and_cleanup"): fail})
    handle = await engine.start_graph_call(request, ROOT, {"request": 1})

    async def cleanup_one():
        raise RuntimeError("cleanup-one")

    async def cleanup_two():
        raise RuntimeError("cleanup-two")

    handle._context.register_pre_finish_finalizer(cleanup_one)
    handle._context.register_pre_finish_finalizer(cleanup_two)
    await asyncio.wait_for(entered.wait(), 1.0)
    release.set()
    results = await asyncio.wait_for(handle.wait(), 1.0)
    assert [item.kind for item in results] == [ResultKind.ERROR]
    assert results[0].error == "RuntimeError: business-primary"
    assert results[0].data["exception_type"] == "RuntimeError"
    assert results[0].data["message"] == "business-primary"
    assert "business-primary" in results[0].data["traceback"]


@async_test
async def test_final_ack_loss_retries_same_frozen_envelope_once_public():
    node = iface("final_ack", [dep(ROOT, "request", "request")])
    plan = make_plan(node)
    request = RequestKey("session", "final-ack-loss")
    transport = LoseFirstFinalAckTransport()
    engine = ControlFlowEngine(
        plan,
        {n("final_ack"): lambda _: None},
        transport=transport,
    )
    handle = await engine.start_graph_call(request, ROOT, {"request": 1})
    results = await asyncio.wait_for(handle.wait(), 1.0)
    assert len(transport.final_attempts) == 1
    assert [item.kind for item in results] == [ResultKind.SYSTEM_FINISH]
    assert results[0] is transport.final_attempts[0]


@async_test
async def test_result_owner_rejects_unreserved_final_and_error():
    node = iface("owner_auth", [dep(ROOT, "request", "request")])
    plan = make_plan(node)
    request = RequestKey("session", "result-owner-authorization")
    entered = asyncio.Event()
    release = asyncio.Event()
    transport = InMemoryTransport()

    async def work(_):
        entered.set()
        await release.wait()
        return None

    engine = ControlFlowEngine(
        plan,
        {n("owner_auth"): work},
        transport=transport,
    )
    handle = await engine.start_graph_call(request, ROOT, {"request": 1})
    try:
        await asyncio.wait_for(entered.wait(), 1.0)
        forged_final = make_system_finish(
            request=request,
            sequence=0,
            terminal_status=TerminalStatus.SUCCEEDED,
        )
        with pytest.raises(ProtocolInvariantError, match="not reserved"):
            await transport.send_result(
                forged_final, target_node="__result_owner__"
            )
        forged_error = make_result(
            request=request,
            sequence=937,
            kind=ResultKind.ERROR,
            data={},
            error="forged-error",
        )
        await transport.send_result(
            forged_error, target_node="__result_owner__"
        )
        assert handle.results == ()
        assert handle._context.lifecycle.results.state == "OPEN"
        assert (
            handle._context.lifecycle.activity.terminal
            is TerminalStatus.FAILED
        )
    finally:
        release.set()
    results = await asyncio.wait_for(handle.wait(), 1.0)
    assert [item.kind for item in results] == [ResultKind.ERROR]
    assert results[-1].error == "forged-error"


@async_test
async def test_remote_error_ack_loss_retries_exact_and_remote_stream_stays_empty():
    bad = iface("error_ack", [dep(ROOT, "request", "request")])
    plan = make_plan(bad)
    request = RequestKey("session", "remote-error-ack-loss")
    transport = LoseFirstErrorAckTransport()

    def fail(_):
        raise RuntimeError("remote-boom")

    results, origin_context, remote, remote_context = await run_shared_graph(
        plan=plan,
        forwards={n("error_ack"): fail},
        request=request,
        transport=transport,
    )
    # The remote candidate and the owner's final ERROR are distinct events.
    # A lost ACK must not retransmit either event.
    assert len(transport.error_attempts) == 2
    assert transport.error_attempts[1] != transport.error_attempts[0]
    assert [item.kind for item in results] == [ResultKind.ERROR]
    assert sum(item.kind is ResultKind.ERROR for item in results) == 1
    assert results[0].error == "RuntimeError: remote-boom"
    assert results[0].data["exception_type"] == "RuntimeError"
    assert results[0].data["message"] == "remote-boom"
    assert "remote-boom" in results[0].data["traceback"]
    assert remote_context.lifecycle.results.results == ()
    with pytest.raises(RuntimeError, match="error-ack-lost"):
        await remote.close_graph_call(request)


@async_test
async def test_hard_failure_cancels_pre_dispatch_wait_without_late_result():
    result_node = iface("a_wait_result", [dep(ROOT, "request", "request")])
    bad = iface("z_wait_failure", [dep(ROOT, "request", "request")])
    plan = make_plan(
        result_node,
        bad,
        waits=([dep(n("a_wait_result"), "answer", "answer")],),
    )
    request = RequestKey("session", "cancel-pre-dispatch-wait")
    transport = GateWaitBeforeOwnerTransport()

    async def fail_after_wait_blocks(_):
        await transport.wait_entered.wait()
        raise RuntimeError("wait-sibling-boom")

    engine = ControlFlowEngine(
        plan,
        {
            n("a_wait_result"): lambda _: {"answer": 1},
            n("z_wait_failure"): fail_after_wait_blocks,
        },
        transport=transport,
    )
    handle = await engine.start_graph_call(request, ROOT, {"request": 1})
    try:
        await asyncio.wait_for(transport.wait_entered.wait(), 1.0)
        await asyncio.wait_for(transport.error_committed.wait(), 1.0)
        results = await asyncio.wait_for(handle.wait(), 1.0)
        assert [item.kind for item in results] == [ResultKind.ERROR]
        assert results[0].error == "RuntimeError: wait-sibling-boom"
    finally:
        transport.wait_release.set()


@async_test
async def test_flush_precedes_final_but_coordinator_cleanup_is_tail_work():
    node = iface("cleanup_barriers", [dep(ROOT, "request", "request")])
    plan = make_plan(node)
    request = RequestKey("session", "pre-finish-barriers")
    transport = GatePreFinishFlushTransport()
    work_entered = asyncio.Event()
    work_release = asyncio.Event()
    close_entered = asyncio.Event()
    close_release = asyncio.Event()

    async def work(_):
        work_entered.set()
        await work_release.wait()
        return None

    engine = ControlFlowEngine(
        plan,
        {n("cleanup_barriers"): work},
        transport=transport,
    )
    handle = await engine.start_graph_call(
        request, ROOT, {"request": 1}, cancel_pre_call=False
    )
    context = handle._context
    original_release = context._release_shared_runtimes

    async def gated_release():
        close_entered.set()
        await close_release.wait()
        await original_release()

    context._release_shared_runtimes = gated_release
    try:
        await asyncio.wait_for(work_entered.wait(), 1.0)
        work_release.set()

        await asyncio.wait_for(transport.flush_entered.wait(), 1.0)
        assert not context.lifecycle.results.finished
        transport.flush_release.set()

        await asyncio.wait_for(close_entered.wait(), 1.0)
        assert context.lifecycle.results.finished
        assert context.lifecycle.results.results[-1].kind is ResultKind.SYSTEM_FINISH
        close_release.set()

        results = await asyncio.wait_for(handle.wait(), 1.0)
        await context._finish_task
        assert results[-1].kind is ResultKind.SYSTEM_FINISH
        assert context._heavy_state_drained
        assert context._started_coordinators == set()
    finally:
        work_release.set()
        transport.flush_release.set()
        close_release.set()


@async_test
async def test_cancel_during_blocked_tail_finalizer_cannot_rewrite_final():
    node = iface("closing_cancel", [dep(ROOT, "request", "request")])
    plan = make_plan(node)
    request = RequestKey("session", "closing-cancel")
    work_entered = asyncio.Event()
    work_release = asyncio.Event()
    cleanup_entered = asyncio.Event()
    cleanup_release = asyncio.Event()

    async def work(_):
        work_entered.set()
        await work_release.wait()
        return None

    engine = ControlFlowEngine(plan, {n("closing_cancel"): work})
    handle = await engine.start_graph_call(request, ROOT, {"request": 1})

    async def cleanup():
        cleanup_entered.set()
        await cleanup_release.wait()

    handle._context.register_pre_finish_finalizer(cleanup)
    cancel_task = None
    try:
        await asyncio.wait_for(work_entered.wait(), 1.0)
        work_release.set()
        await asyncio.wait_for(cleanup_entered.wait(), 1.0)
        assert handle._context._heavy_state_drained
        cancel_task = asyncio.create_task(handle.cancel("cancel-in-closing"))
        await asyncio.sleep(0)
        assert cancel_task.done()
        assert not handle._context._finish_task.done()
        assert (
            handle._context.lifecycle.activity.terminal
            is TerminalStatus.SUCCEEDED
        )
        assert handle.results[-1].kind is ResultKind.SYSTEM_FINISH
        cleanup_release.set()
        results = await asyncio.wait_for(cancel_task, 1.0)
        await handle._context._finish_task
        assert [item.kind for item in results] == [ResultKind.SYSTEM_FINISH]
        assert results[-1].terminal_status is TerminalStatus.SUCCEEDED
    finally:
        work_release.set()
        cleanup_release.set()
        if cancel_task is not None and not cancel_task.done():
            cancel_task.cancel()
            await asyncio.gather(cancel_task, return_exceptions=True)

@async_test
async def test_heavy_tail_cleanup_attempts_every_active_runtime_without_rewriting_final():
    left = iface("cleanup_left", [dep(ROOT, "request", "request")])
    right = iface("cleanup_right", [dep(ROOT, "request", "request")])
    plan = make_plan(left, right)
    request = RequestKey("session", "cleanup-all-coordinators")
    entered = asyncio.Event()
    release = asyncio.Event()
    calls = []

    async def block(_):
        entered.set()
        await release.wait()
        return None

    engine = ControlFlowEngine(
        plan,
        {n("cleanup_left"): block, n("cleanup_right"): block},
    )
    handle = await engine.start_graph_call(request, ROOT, {"request": 1})
    context = handle._context
    for label, node_key in (
        ("cleanup-left-error", n("cleanup_left")),
        ("cleanup-right-error", n("cleanup_right")),
    ):
        runtime = context.coordinators[node_key].runtime
        original = runtime.discard_request
        failure_state = {"raised": False}

        async def discard_then_fail_once(
            target_request,
            *,
            current_label=label,
            current_original=original,
            current_state=failure_state,
        ):
            await current_original(target_request)
            if not current_state["raised"]:
                current_state["raised"] = True
                calls.append(current_label)
                raise RuntimeError(current_label)

        runtime.discard_request = discard_then_fail_once

    await asyncio.wait_for(entered.wait(), 1.0)
    release.set()
    results = await asyncio.wait_for(handle.wait(), 1.0)
    await context._finish_task
    assert calls == ["cleanup-left-error", "cleanup-right-error"]
    assert [item.kind for item in results] == [ResultKind.SYSTEM_FINISH]
    assert results[0].terminal_status is TerminalStatus.SUCCEEDED
    assert context._heavy_state_drained
    assert context._started_coordinators == set()
    assert request not in engine._contexts


@async_test
async def test_shared_transport_bootstraps_remote_without_a_second_source():
    plan, worker = one_worker_plan()
    request = RequestKey("session", "distributed")
    transport = InMemoryTransport()
    entered = asyncio.Event()
    release = asyncio.Event()

    async def forward(_):
        entered.set()
        await release.wait()
        return None

    remote = ControlFlowEngine(
        plan,
        {worker: forward},
        transport=transport,
        graph_id="graph-v1",
        local_role="worker",
    )
    origin = ControlFlowEngine(
        plan,
        {},
        transport=transport,
        graph_id="graph-v1",
        local_role="entry",
    )
    transport.handlers.set_bootstrap(remote.bootstrap_remote_handler)

    handle = await origin.start_graph_call(
        request, ROOT, {"request": 1}, cancel_pre_call=False
    )
    await asyncio.wait_for(entered.wait(), 1.0)
    context = remote._contexts[request]
    assert context.remote
    assert context._source_task is None
    assert context._finish_task is None
    assert set(context.coordinators) == {worker}
    assert transport.handlers.graph_id(request) == "graph-v1"
    assert (request, "__result_owner__") in transport.handlers._handlers

    release.set()
    await asyncio.wait_for(handle.wait(), 1.0)
    await remote.close_graph_call(request)


@async_test
@patch.dict("os.environ", {_REMOTE_IDLE_TTL_ENV: str(_REMOTE_IDLE_TTL_SEC)})
async def test_multi_yield_remote_stays_live_while_active_then_retires_after_idle_ttl():
    worker_node = iface("stream", [dep(ROOT, "request", "request")])
    plan = make_plan(
        worker_node,
        waits=([dep(n("stream"), "answer", "answer")],),
    )
    request = RequestKey("session", "remote-multi-yield-terminal")
    transport = InMemoryTransport()
    first_delivered = asyncio.Event()
    release_second = asyncio.Event()
    cleanup_ran = asyncio.Event()
    cleanup_calls = 0

    async def stream(_):
        yield {"answer": 1}
        first_delivered.set()
        await release_second.wait()
        yield {"answer": 2}

    async def cleanup():
        nonlocal cleanup_calls
        cleanup_calls += 1
        cleanup_ran.set()

    remote = ControlFlowEngine(
        plan,
        {n("stream"): stream},
        transport=transport,
        graph_id="graph-v1",
        local_role="worker",
    )
    origin = ControlFlowEngine(
        plan,
        {},
        transport=transport,
        graph_id="graph-v1",
        local_role="entry",
    )

    async def bootstrap(request_, node_key, graph_id, origin_):
        await remote.bootstrap_remote_handler(
            request_,
            node_key,
            graph_id,
            origin_,
            pre_finish_finalizers=(cleanup,),
        )

    transport.set_bootstrap(bootstrap)
    handle = await origin.start_graph_call(
        request, ROOT, {"request": 1}, cancel_pre_call=False
    )
    await asyncio.wait_for(first_delivered.wait(), 1.0)

    # The handler remains active while the async generator waits for its next
    # yield.  Crossing the configured idle TTL must not retire live work.
    await asyncio.sleep(_REMOTE_IDLE_TTL_SEC * 2)
    assert request in remote._contexts
    assert not cleanup_ran.is_set()
    assert [item.kind for item in handle.results] == [ResultKind.WAIT]

    release_second.set()
    results = await asyncio.wait_for(handle.wait(), 1.0)
    assert [item.kind for item in results] == [
        ResultKind.WAIT,
        ResultKind.WAIT,
        ResultKind.SYSTEM_FINISH,
    ]
    assert [item.data for item in results[:-1]] == [
        {"answer": 1},
        {"answer": 2},
    ]
    assert sum(
        item.kind is ResultKind.SYSTEM_FINISH for item in results
    ) == 1
    await asyncio.wait_for(cleanup_ran.wait(), 1.0)
    await wait_for_remote_retire(remote, request)
    assert cleanup_ran.is_set()
    assert cleanup_calls == 1
    assert request not in remote._contexts


@async_test
@patch.dict("os.environ", {_REMOTE_IDLE_TTL_ENV: str(_REMOTE_IDLE_TTL_SEC)})
async def test_remote_idle_ttl_cleanup_runs_once_without_terminal_protocol():
    plan, worker = one_worker_plan()
    request = RequestKey("session", "idle-ttl-cleanup")
    transport = InMemoryTransport()
    cleanup_ran = asyncio.Event()
    cleanup_calls = 0

    async def cleanup():
        nonlocal cleanup_calls
        cleanup_calls += 1
        cleanup_ran.set()

    remote = ControlFlowEngine(
        plan,
        {worker: lambda _: None},
        transport=transport,
        graph_id="graph-v1",
        local_role="worker",
    )
    origin = ControlFlowEngine(
        plan,
        {},
        transport=transport,
        graph_id="graph-v1",
        local_role="entry",
    )

    async def bootstrap(request_, node_key, graph_id, origin_):
        await remote.bootstrap_remote_handler(
            request_,
            node_key,
            graph_id,
            origin_,
            pre_finish_finalizers=(cleanup,),
        )

    transport.set_bootstrap(bootstrap)
    handle = await origin.start_graph_call(
        request, ROOT, {"request": 1}, cancel_pre_call=False
    )
    results = await asyncio.wait_for(handle.wait(), 1.0)

    assert [item.kind for item in results] == [ResultKind.SYSTEM_FINISH]
    assert results[-1].terminal_status is TerminalStatus.SUCCEEDED
    # Owner completion is independent from worker resource reclamation.
    assert cleanup_calls == 0
    assert request in remote._contexts
    await asyncio.wait_for(cleanup_ran.wait(), 1.0)
    await wait_for_remote_retire(remote, request)
    assert cleanup_calls == 1
    assert request not in remote._contexts


@async_test
async def test_cross_context_slow_prefix_closes_without_sender_business_activity():
    left = iface("left", [dep(ROOT, "request", "request")])
    right = iface("right", [dep(ROOT, "request", "request")])
    join = iface(
        "join",
        [dep(n("left"), "left", "left"), dep(n("right"), "right", "right")],
    )
    plan = make_plan(
        left,
        right,
        join,
        waits=([dep(n("join"), "answer", "answer")],),
    )
    request = RequestKey("session", "cross-context-prefix")
    transport = InMemoryTransport()
    slow_entered = asyncio.Event()
    release_slow = asyncio.Event()

    async def slow_right(value):
        slow_entered.set()
        await release_slow.wait()
        return {"right": value["request"] + 2}

    remote = ControlFlowEngine(
        plan,
        {
            n("left"): lambda value: {"left": value["request"] + 1},
            n("right"): slow_right,
            n("join"): lambda value: {"answer": value["left"] + value["right"]},
        },
        transport=transport,
        graph_id="graph-v1",
        local_role="worker",
    )
    origin = ControlFlowEngine(
        plan,
        {},
        transport=transport,
        graph_id="graph-v1",
        local_role="entry",
    )
    transport.handlers.set_bootstrap(remote.bootstrap_remote_handler)

    handle = await origin.start_graph_call(
        request, ROOT, {"request": 3}, cancel_pre_call=False
    )
    await asyncio.wait_for(slow_entered.wait(), 1.0)
    remote_context = remote._contexts[request]
    assert "lease" not in handle._context.lifecycle.activity.counts
    assert "lease" not in remote_context.lifecycle.activity.counts

    release_slow.set()
    results = await asyncio.wait_for(handle.wait(), 1.0)
    assert [item.kind for item in results] == [
        ResultKind.WAIT,
        ResultKind.SYSTEM_FINISH,
    ]
    assert results[0].data == {"answer": 9}
    assert results[-1].terminal_status is TerminalStatus.SUCCEEDED
    await handle._context._finish_task
    assert handle._context.lifecycle.activity.counts == {}

    await remote.close_graph_call(request)
    assert remote_context._open_leases == {}
    assert remote_context._tasks == set()


@async_test
async def test_cross_context_hard_failure_cancels_blocked_sibling_as_failed():
    bad = iface("bad", [dep(ROOT, "request", "request")])
    blocked = iface("blocked", [dep(ROOT, "request", "request")])
    plan = make_plan(bad, blocked)
    request = RequestKey("session", "hard-failure-sibling")
    transport = InMemoryTransport()
    blocked_entered = asyncio.Event()
    blocked_closed = asyncio.Event()

    async def fail_after_sibling_starts(_):
        await blocked_entered.wait()
        raise RuntimeError("boom-primary")

    async def wait_forever(_):
        blocked_entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            blocked_closed.set()

    remote = ControlFlowEngine(
        plan,
        {n("bad"): fail_after_sibling_starts, n("blocked"): wait_forever},
        transport=transport,
        graph_id="graph-v1",
        local_role="worker",
    )
    origin = ControlFlowEngine(
        plan,
        {},
        transport=transport,
        graph_id="graph-v1",
        local_role="entry",
    )
    remote_context_ready = asyncio.get_running_loop().create_future()

    async def bootstrap(*args):
        await remote.bootstrap_remote_handler(*args)
        if not remote_context_ready.done():
            remote_context_ready.set_result(remote._contexts[request])

    transport.handlers.set_bootstrap(bootstrap)

    handle = await origin.start_graph_call(
        request, ROOT, {"request": 1}, cancel_pre_call=False
    )
    remote_context = await asyncio.wait_for(remote_context_ready, 1.0)
    results = await asyncio.wait_for(handle.wait(), 1.0)
    await asyncio.wait_for(blocked_closed.wait(), 1.0)
    await handle._context._finish_task
    await asyncio.sleep(0)

    errors = [item for item in results if item.kind is ResultKind.ERROR]
    assert len(errors) == 1
    assert errors[0].error == "RuntimeError: boom-primary"
    assert results[-1].kind is ResultKind.ERROR
    assert errors[0].data["exception_type"] == "RuntimeError"
    assert "boom-primary" in errors[0].data["traceback"]
    assert handle._context.lifecycle.activity.counts == {}
    assert remote_context.lifecycle.activity.counts == {}
    assert remote_context._open_leases == {}
    assert remote_context._tasks == set()
    assert not [
        task
        for task in asyncio.all_tasks()
        if task is not asyncio.current_task()
        and not task.done()
        and request.gc_id in task.get_name()
    ]

    await remote.close_graph_call(request)


@async_test
async def test_nested_remote_failure_unwinds_ancestor_without_cancel_cycle():
    """A failed child must not cancel the activation awaiting that child.

    This is the production shape from the PD allocator timeout: the remote
    parent synchronously dispatches child activations, one child fails and a
    sibling is blocked.  Cancelling both the parent and child from the child's
    failure handler creates ``child -> gather -> parent -> delivery -> child``
    and asyncio recurses in ``Task.cancel`` instead of publishing ERROR.
    """

    parent = iface("parent", [dep(ROOT, "request", "request")])
    bad = iface("bad", [dep(n("parent"), "value", "value")])
    blocked = iface("blocked", [dep(n("parent"), "value", "value")])
    plan = make_plan(parent, bad, blocked)
    request = RequestKey("session", "nested-hard-failure")
    transport = InMemoryTransport()
    blocked_entered = asyncio.Event()
    blocked_closed = asyncio.Event()

    async def fail_after_sibling_starts(_):
        await blocked_entered.wait()
        raise RuntimeError("nested-boom")

    async def wait_forever(_):
        blocked_entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            blocked_closed.set()

    remote = ControlFlowEngine(
        plan,
        {
            n("parent"): lambda value: {"value": value["request"]},
            n("bad"): fail_after_sibling_starts,
            n("blocked"): wait_forever,
        },
        transport=transport,
        graph_id="graph-v1",
        local_role="worker",
    )
    origin = ControlFlowEngine(
        plan,
        {},
        transport=transport,
        graph_id="graph-v1",
        local_role="entry",
    )
    remote_context_ready = asyncio.get_running_loop().create_future()

    async def bootstrap(*args):
        await remote.bootstrap_remote_handler(*args)
        if not remote_context_ready.done():
            remote_context_ready.set_result(remote._contexts[request])

    transport.handlers.set_bootstrap(bootstrap)

    handle = await origin.start_graph_call(
        request, ROOT, {"request": 1}, cancel_pre_call=False
    )
    remote_context = await asyncio.wait_for(remote_context_ready, 1.0)
    results = await asyncio.wait_for(handle.wait(), 1.0)
    await asyncio.wait_for(blocked_closed.wait(), 1.0)
    await handle._context._finish_task
    await asyncio.sleep(0)

    assert [item.kind for item in results] == [ResultKind.ERROR]
    assert results[0].error == "RuntimeError: nested-boom"
    assert remote_context.lifecycle.activity.counts == {}
    assert remote_context._tasks == set()

    await remote.close_graph_call(request)

@async_test
async def test_shared_direct_two_hop_zero_and_impossible_all_close():
    cases = []

    direct = iface("direct", [dep(ROOT, "request", "request")])
    cases.append((
        "direct",
        make_plan(direct, waits=([dep(n("direct"), "answer", "answer")],)),
        {n("direct"): lambda value: {"answer": value["request"] + 1}},
        [ResultKind.WAIT, ResultKind.SYSTEM_FINISH],
    ))

    first = iface("first", [dep(ROOT, "request", "request")])
    second = iface("second", [dep(n("first"), "middle", "middle")])
    cases.append((
        "two-hop",
        make_plan(first, second, waits=([dep(n("second"), "answer", "answer")],)),
        {
            n("first"): lambda value: {"middle": value["request"] + 1},
            n("second"): lambda value: {"answer": value["middle"] * 2},
        },
        [ResultKind.WAIT, ResultKind.SYSTEM_FINISH],
    ))

    zero = iface("zero", [dep(ROOT, "request", "request")])
    cases.append((
        "zero",
        make_plan(zero),
        {n("zero"): lambda _: None},
        [ResultKind.SYSTEM_FINISH],
    ))

    left = iface("left_i", [dep(ROOT, "request", "request")])
    right = iface("right_i", [dep(ROOT, "request", "request")])
    join = iface(
        "join_i",
        [dep(n("left_i"), "left", "left"), dep(n("right_i"), "right", "right")],
    )
    cases.append((
        "impossible",
        make_plan(
            left,
            right,
            join,
            waits=([dep(n("join_i"), "answer", "answer")],),
        ),
        {
            n("left_i"): lambda _: {"left": 1},
            n("right_i"): lambda _: None,
            n("join_i"): lambda value: {"answer": value},
        },
        [ResultKind.SYSTEM_FINISH],
    ))

    for name, plan, forwards, expected_kinds in cases:
        request = RequestKey("matrix", name)
        results, origin_context, remote, remote_context = await run_shared_graph(
            plan=plan,
            forwards=forwards,
            request=request,
        )
        assert [item.kind for item in results] == expected_kinds
        assert results[-1].terminal_status is TerminalStatus.SUCCEEDED
        assert_context_state_zero(origin_context)
        assert_context_state_zero(remote_context)
        await remote.close_graph_call(request)
        assert remote_context._open_leases == {}


class FailNthRegistrationTransport(InMemoryTransport):
    def __init__(self, fail_at: int) -> None:
        super().__init__()
        self.fail_at = fail_at
        self.calls = 0

    def register_handlers(self, *args, **kwargs):
        self.calls += 1
        if self.calls == self.fail_at:
            raise RuntimeError("injected register failure")
        return super().register_handlers(*args, **kwargs)


@async_test
async def test_remote_registration_failure_rolls_back_every_index_and_can_retry():
    first = iface("a", [dep(ROOT, "request", "request")])
    second = iface("b", [dep(ROOT, "request", "request")])
    plan = make_plan(first, second)
    request = RequestKey("session", "rollback")
    transport = FailNthRegistrationTransport(fail_at=2)
    engine = ControlFlowEngine(
        plan,
        {n("a"): lambda _: None, n("b"): lambda _: None},
        transport=transport,
        graph_id="graph-v1",
        local_role="worker",
    )

    with pytest.raises(RuntimeError, match="injected register failure"):
        await engine.attach_remote_graph_call(request, n("a"), "graph-v1")
    handlers = transport.handlers
    assert request not in engine._contexts
    assert not handlers._handlers
    assert not handlers._handler_keys
    assert not handlers._graphs
    assert not handlers._admitted
    assert request not in handlers._retirement_leases

    transport.fail_at = -1
    context = await engine.attach_remote_graph_call(request, n("a"), "graph-v1")
    assert context is engine._contexts[request]
    await asyncio.wait_for(engine.close_graph_call(request), 1.0)
    assert not handlers._handlers
    assert not handlers._graphs
    assert not handlers._admitted


@async_test
async def test_origin_creation_single_flight_uses_request_identity_only():
    plan, worker = one_worker_plan()
    request = RequestKey("session", "single-flight")
    entered = asyncio.Event()
    release = asyncio.Event()
    calls = []

    async def forward(value):
        calls.append(value)
        entered.set()
        await release.wait()
        return None

    engine = ControlFlowEngine(plan, {worker: forward})
    first = asyncio.create_task(
        engine.start_graph_call(
            request,
            ROOT,
            {"request": [1]},
            user_meta={"trace": ["first"]},
        )
    )
    await asyncio.sleep(0)
    second = asyncio.create_task(
        engine.start_graph_call(
            request,
            ROOT,
            {"request": [999]},
            user_meta={"trace": ["second"]},
        )
    )
    left = right = None
    try:
        left, right = await asyncio.wait_for(
            asyncio.gather(first, second), 1.0
        )
        assert left._context is right._context

        # RequestKey is the ownership identity.  A later call with different
        # business content joins the same active context; payload comparison
        # and arbitrary-business-value fingerprinting are intentionally not
        # part of the baseline-compatible engine contract.
        third = await engine.start_graph_call(
            request,
            ROOT,
            {"request": [1234]},
            user_meta={"trace": ["third"]},
        )
        assert third._context is left._context
        await asyncio.wait_for(entered.wait(), 1.0)
        assert len(calls) == 1
    finally:
        # Never strand the source task when an assertion above fails; doing
        # so used to turn a stale assertion into a suite-wide hang.
        release.set()
        await asyncio.gather(first, second, return_exceptions=True)
        if left is not None:
            await asyncio.wait_for(left.wait(), 1.0)


def test_remote_creation_single_flight_is_cross_event_loop_safe():
    async def scenario():
        plan, worker = one_worker_plan()
        request = RequestKey("session", "cross-loop")
        transport = InMemoryTransport()
        rendezvous = threading.Barrier(2)
        engine = ControlFlowEngine(plan, {worker: lambda _: None},
            transport=transport, graph_id="graph-v1", local_role="worker")
        # Independent observers may use foreign loops, while the business
        # dispatcher owner must remain alive through physical shutdown.
        engine.bind_owner_loop(asyncio.get_running_loop())

        def attach():
            async def run():
                context = await asyncio.wait_for(
                    engine.attach_remote_graph_call(request, worker, "graph-v1"), 2)
                await asyncio.to_thread(rendezvous.wait, 2)
                return id(context)
            return asyncio.run(run())

        def observers():
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                return tuple(pool.map(lambda _: attach(), range(2)))

        try:
            ids = await asyncio.to_thread(observers)
            assert ids[0] == ids[1]
            assert len(engine._contexts) == 1
            await engine.close_graph_call(request)
            assert all(entry.users == 0 for entry in engine._runtime_pool.values())
        finally:
            await engine.shutdown()
    asyncio.run(scenario())


def test_started_remote_runtime_closes_from_foreign_event_loop():
    plan, worker = one_worker_plan()
    request = RequestKey("session", "cross-loop-started")
    transport = InMemoryTransport()
    engine = ControlFlowEngine(
        plan,
        {worker: lambda _: None},
        transport=transport,
        graph_id="graph-v1",
        local_role="worker",
    )
    owner_loop = asyncio.new_event_loop()
    owner_thread = threading.Thread(target=owner_loop.run_forever)
    owner_thread.start()
    try:
        async def attach_and_deliver():
            context = await engine.attach_remote_graph_call(
                request, worker, "graph-v1"
            )
            # Start the shared reducer on this owner loop. Its semantic state
            # may be empty; foreign-loop cleanup must still marshal every
            # reducer command back here.
            await context.coordinators[worker].runtime.start()
            return context

        context = asyncio.run_coroutine_threadsafe(
            attach_and_deliver(), owner_loop
        ).result(timeout=2.0)
        runtime = context.coordinators[worker].runtime
        assert runtime.owner_loop is owner_loop
        assert runtime._task is not None and not runtime._task.done()

        # close_graph_call is deliberately invoked from a different loop. The
        # entire context cleanup, not just refcount release, must be marshalled
        # back to owner_loop so discard/fence can reach the reducer.
        asyncio.run(engine.close_graph_call(request))
        assert not runtime.retains_request_data(request)
        assert all(entry.users == 0 for entry in engine._runtime_pool.values())
        asyncio.run(engine.shutdown())
        assert runtime._task.done()
    finally:
        owner_loop.call_soon_threadsafe(owner_loop.stop)
        owner_thread.join(timeout=2.0)
        owner_loop.close()


class FailNthZmqTransport(ZmqTransport):
    def __init__(self, fail_at: int) -> None:
        class Routes:
            async def resolve(self, *_args, **_kwargs):
                raise AssertionError("route resolution is not expected")

            def cleanup_request(self, _request):
                return 0

        super().__init__(
            object(),
            local_endpoint=Endpoint("worker", "worker-0", "boot-0"),
            route_cache=Routes(),
        )
        self.fail_at = fail_at
        self.calls = 0

    def register_handlers(self, *args, **kwargs):
        self.calls += 1
        if self.calls == self.fail_at:
            raise RuntimeError("injected zmq register failure")
        return super().register_handlers(*args, **kwargs)


@async_test
async def test_zmq_registration_rollback_cleans_transport_maps_before_retry():
    first = iface("a", [dep(ROOT, "request", "request")])
    second = iface("b", [dep(ROOT, "request", "request")])
    plan = make_plan(first, second)
    request = RequestKey("session", "zmq-rollback")
    transport = FailNthZmqTransport(2)
    engine = ControlFlowEngine(
        plan,
        {n("a"): lambda _: None, n("b"): lambda _: None},
        transport=transport,
        graph_id="graph-v1",
        local_role="worker",
    )

    with pytest.raises(RuntimeError, match="injected zmq register failure"):
        await engine.attach_remote_graph_call(request, n("a"), "graph-v1")
    assert not transport.handlers._handlers
    assert not transport.handlers._graphs
    assert not transport.handlers._admitted
    assert request not in transport.handlers._retirement_leases
    assert not transport._request_graphs
    assert not transport._request_graph_generations
    assert not transport._origins

    transport.fail_at = -1
    await engine.attach_remote_graph_call(request, n("a"), "graph-v1")
    await engine.close_graph_call(request)
    assert not transport._request_graphs
    assert not transport._request_graph_generations


@pytest.mark.parametrize("phase", ("bind", "coordinator", "register"))
def test_origin_start_is_transactional_for_every_setup_phase(monkeypatch, phase):
    plan, worker = one_worker_plan()
    request = RequestKey("transactional", phase)

    class FaultTransport(InMemoryTransport):
        def __init__(self):
            super().__init__()
            self.registrations = 0
            self.sent_results = 0

        def bind_graph(self, request, graph_id):
            if phase == "bind":
                raise RuntimeError("bind failed")
            return super().bind_graph(request, graph_id)

        def register_handlers(self, *args, **kwargs):
            self.registrations += 1
            if phase == "register" and self.registrations == 2:
                raise RuntimeError("register failed")
            return super().register_handlers(*args, **kwargs)

        async def send_result(self, *args, **kwargs):
            self.sent_results += 1
            return await super().send_result(*args, **kwargs)

    transport = FaultTransport()
    if phase == "coordinator":
        def fail_init(_self, *_args, **_kwargs):
            raise RuntimeError("coordinator failed")

        monkeypatch.setattr(NodeExecutionCoordinator, "__init__", fail_init)
    engine = ControlFlowEngine(
        plan,
        {worker: lambda _: None},
        transport=transport,
        graph_id="graph-v1",
        local_role="entry",
    )

    async def run():
        with pytest.raises(RuntimeError, match="failed"):
            await engine.start_graph_call(
                request, ROOT, {"request": 1}, cancel_pre_call=False
            )
        assert request not in engine._contexts
        assert request not in engine._context_flights
        assert not transport.handlers._handlers
        assert not transport.handlers._graphs
        assert transport.sent_results == 0

    asyncio.run(asyncio.wait_for(run(), 2.0))

@async_test
@patch.dict("os.environ", {_REMOTE_IDLE_TTL_ENV: str(_REMOTE_IDLE_TTL_SEC)})
async def test_remote_idle_cleanup_error_does_not_retroactively_fail_owner():
    plan, worker = one_worker_plan()
    request = RequestKey("participant-finalizer", "cleanup-error")
    transport = InMemoryTransport()

    async def cleanup():
        raise RuntimeError("remote-resource-boom")

    remote = ControlFlowEngine(
        plan,
        {worker: lambda _: None},
        transport=transport,
        graph_id="graph-v1",
        local_role="worker",
    )
    origin = ControlFlowEngine(
        plan,
        {},
        transport=transport,
        graph_id="graph-v1",
        local_role="entry",
    )

    async def bootstrap(request_, node_key, graph_id, origin_):
        await remote.bootstrap_remote_handler(
            request_, node_key, graph_id, origin_,
            pre_finish_finalizers=(cleanup,),
        )

    transport.set_bootstrap(bootstrap)
    handle = await origin.start_graph_call(
        request, ROOT, {"request": 1}, cancel_pre_call=False
    )
    results = await asyncio.wait_for(handle.wait(), 1.0)
    assert [item.kind for item in results] == [ResultKind.SYSTEM_FINISH]
    assert results[-1].terminal_status is TerminalStatus.SUCCEEDED
    await wait_for_remote_retire(remote, request)
    assert request not in remote._contexts

@async_test
@patch.dict("os.environ", {_REMOTE_IDLE_TTL_ENV: str(_REMOTE_IDLE_TTL_SEC)})
async def test_manual_remote_close_during_idle_cleanup_remains_idempotent():
    plan, worker = one_worker_plan()
    request = RequestKey("participant-finalizer", "manual-close-race")
    transport = InMemoryTransport()
    cleanup_entered = asyncio.Event()
    cleanup_release = asyncio.Event()
    cleanup_calls = 0

    async def cleanup():
        nonlocal cleanup_calls
        cleanup_calls += 1
        cleanup_entered.set()
        await cleanup_release.wait()

    remote = ControlFlowEngine(
        plan,
        {worker: lambda _: None},
        transport=transport,
        graph_id="graph-v1",
        local_role="worker",
    )
    origin = ControlFlowEngine(
        plan, {}, transport=transport,
        graph_id="graph-v1", local_role="entry",
    )

    async def bootstrap(request_, node_key, graph_id, origin_):
        await remote.bootstrap_remote_handler(
            request_, node_key, graph_id, origin_,
            pre_finish_finalizers=(cleanup,),
        )

    transport.set_bootstrap(bootstrap)
    handle = await origin.start_graph_call(
        request, ROOT, {"request": 1}, cancel_pre_call=False
    )
    results = await asyncio.wait_for(handle.wait(), 1.0)
    assert results[-1].terminal_status is TerminalStatus.SUCCEEDED
    await asyncio.wait_for(cleanup_entered.wait(), 1.0)
    close_task = asyncio.create_task(remote.close_graph_call(request))
    await asyncio.sleep(0)
    cleanup_release.set()
    await asyncio.wait_for(close_task, 1.0)
    await asyncio.sleep(0)
    assert cleanup_calls == 1
    assert request not in remote._contexts


def test_request_trace_survives_remote_bootstrap_and_later_metadata_changes():
    from dataclasses import replace
    from omni_flow.control_flow import timeline
    from omni_flow.control_flow.execution import current_forward_invocation
    from omni_flow.control_flow.timeline.recorder import TimelineRecorder

    async def scenario():
        request = RequestKey('trace-session', 'remote-trace')
        trace_meta = {'_tl_request_trace_id': 'trace-session:remote-trace',
                      '_tl_request_id': 'business-request'}
        recorder = TimelineRecorder('remote-test')
        timeline.set_recorder(recorder)
        recorder.begin_profile_session('remote-profile')
        seen, sent, contexts = [], [], []
        first_key, second_key = 'first.interface.emit', 'second.interface.consume'

        class RecordingTransport(InMemoryTransport):
            async def send_data(self, event, *, target_node, **kwargs):
                sent.append((event.source_node, dict(event.user_meta)))
                if event.source_node == first_key:
                    count = sum(source == first_key for source, _ in sent)
                    # Once registered, a later absent or conflicting identity
                    # must not erase/change the second participant's trace.
                    if count == 2:
                        event = replace(event, user_meta={})
                    elif count == 3:
                        event = replace(event, user_meta={
                            '_tl_request_trace_id': 'different-trace',
                            '_tl_request_id': 'different-request',
                        })
                return await super().send_data(event, target_node=target_node, **kwargs)

        async def emit(values):
            seen.append(dict(current_forward_invocation().user_meta))
            for offset in range(3):
                yield {'piece': values['request'] + offset}

        def consume(values):
            seen.append(dict(current_forward_invocation().user_meta))
            return {'answer': values['piece'] * 2}

        first = InterfaceNode(role='first', interface_name='emit',
                              inputs_or=[[dep(ROOT, 'request', 'request')]])
        second = InterfaceNode(role='second', interface_name='consume',
                               inputs_or=[[dep(first_key, 'piece', 'piece')]])
        call = GraphCallNode(role='entry', call_name='run',
                             inputs_or=[[external('request')]],
                             wait_outputs_or=[[dep(second_key, 'answer', 'answer')]])
        plan = compile_graph(Graph(
            roles=['entry', 'first', 'second'],
            interface_nodes={first_key: first, second_key: second},
            graph_call_nodes={ROOT: call}, all_nodes=[call, first, second],
        ))
        transport = RecordingTransport()
        remotes = {
            role: ControlFlowEngine(plan, {key: forward}, transport=transport,
                                    graph_id='trace-graph', local_role=role)
            for role, key, forward in [('first', first_key, emit),
                                       ('second', second_key, consume)]
        }
        origin = ControlFlowEngine(plan, {}, transport=transport,
                                   graph_id='trace-graph', local_role='entry')

        async def bootstrap(request_, node, graph_id, origin_):
            # One in-memory HandlerRegistry represents both remote processes;
            # attach their independent contexts in its request-wide bootstrap.
            for role, target in [('first', first_key), ('second', second_key)]:
                engine = remotes[role]
                await engine.bootstrap_remote_handler(request_, target, graph_id, origin_)
                context = engine.context_for_request(request_)
                assert context.user_meta == {}  # Same empty bootstrap as Role.
                contexts.append(context)

        transport.handlers.set_bootstrap(bootstrap)
        try:
            handle = await origin.start_graph_call(
                request, ROOT, {'request': 2}, cancel_pre_call=False,
                user_meta={**trace_meta, 'business': 'must-not-be-merged',
                           '_request_meta': {'ordinary': 'unchanged'}},
            )
            results = await handle.wait()
            assert [item.data['answer'] for item in results
                    if item.kind is ResultKind.WAIT] == [4, 6, 8]
            assert len(contexts) == 2
            assert seen == [trace_meta] * 4
            assert all(context.user_meta == trace_meta for context in contexts)
            assert all(meta == trace_meta for source, meta in sent
                       if source in {first_key, second_key})
            trace = recorder.request_trace(trace_meta['_tl_request_trace_id'])
            nodes = {span['span_key']['node'] for span in trace['spans']}
            assert {first_key, second_key} <= nodes
            assert trace['request_id'] == 'business-request'
            assert recorder.request_trace('different-trace') is None
        finally:
            recorder.end_profile_session('remote-profile')
            recorder.stop()
            timeline.config.set_enabled(False)
            timeline.config.set_request_trace_enabled(False)

    asyncio.run(asyncio.wait_for(scenario(), 3.0))
