"""Work ownership control messages do not share business delivery capacity."""

import asyncio
import contextvars
import gc
import weakref
from dataclasses import replace
from types import SimpleNamespace

import pytest

from omni_flow.control_flow.protocol import (
    ProtocolCodecError, ProtocolInvariantError, RequestKey, WorkBatch, TerminalStatus,
    event_from_wire, event_to_wire,
)
from omni_flow.control_flow.transport import (
    HandlerSet, InMemoryTransport, LateBusinessMessage, MessageFamily,
    ROUTE_CONTROL_FLOW_WORK, TransportWireCodec, CapabilityMismatch,
)
from omni_flow.control_flow.transport.base import HandlerRegistry
from omni_flow.control_flow.tests.test_transport_zmq import (
    DirectInstaller, Network, Resolver, Server,
)
from omni_flow.control_flow.transport import CanonicalRouteCache, Endpoint, ZmqTransport


@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("family", [MessageFamily.DATA, MessageFamily.SETTLEMENT, MessageFamily.LEASE])
def test_execution_delivery_requires_work_or_exact_local_owner(remote, family):
    from omni_flow.control_flow.protocol import LeaseOutcome, make_lease_seal
    from omni_flow.control_flow.transport import DeliveryFailed
    from omni_flow.control_flow.transport.base import LOCAL_DELIVERY_CONTEXT
    from omni_flow.control_flow.tests.test_transport_zmq import data, settlement

    async def run():
        event = data()
        if family is MessageFamily.SETTLEMENT:
            event = settlement(event)
        elif family is MessageFamily.LEASE:
            event = make_lease_seal(request=event.request, scope_id="scope",
                                    occurrence_key="occ", slot_id="slot", lease_id="lease",
                                    child_ids=(), outcome=LeaseOutcome.SUCCESS)
        for mode in ("missing", "foreign-local", "same-local", "work"):
            registry = HandlerRegistry()
            owner = SimpleNamespace(remote=remote)
            seen = []
            registry.bind_graph(event.request, "graph")
            registry.register(event.request, "node", HandlerSet(
                on_data=seen.append, on_settlement=seen.append, on_lease=seen.append,
                on_delivery_begin=lambda: seen.append("materialize"), owner_context=owner,
            ))
            token = LOCAL_DELIVERY_CONTEXT.set(owner if mode == "same-local" else object())
            try:
                delivery = registry.dispatch(event.request, "node", family, event,
                                             graph_id="graph", work_id="work" if mode == "work" else None)
                if mode in ("missing", "foreign-local"):
                    with pytest.raises(DeliveryFailed, match="work ownership"):
                        await delivery
                    assert seen == []
                else:
                    await delivery
                    assert seen == ["materialize", event]
            finally:
                LOCAL_DELIVERY_CONTEXT.reset(token)
    asyncio.run(run())


def test_execution_result_and_work_do_not_require_business_ownership():
    from omni_flow.control_flow.protocol import make_result, ResultKind

    async def run():
        request = RequestKey("control", "identity")
        registry = HandlerRegistry()
        seen = []
        registry.bind_graph(request, "graph")
        registry.register(request, "node", HandlerSet(
            owner_context=SimpleNamespace(remote=True), on_result=seen.append, on_work=seen.append,
        ))
        result = make_result(request=request, sequence=0, kind=ResultKind.ERROR, data={}, error="failure")
        work = WorkBatch(request, "work", closed=("input",))
        await registry.dispatch(request, "node", MessageFamily.RESULT, result, graph_id="graph")
        await registry.dispatch(request, "node", MessageFamily.WORK, work, graph_id="graph")
        assert seen == [result, work]
    asyncio.run(run())


def test_local_delivery_scope_does_not_escape_into_shared_handler_task():
    from omni_flow.control_flow.transport.base import LOCAL_DELIVERY_CONTEXT
    from omni_flow.control_flow.tests.test_transport_zmq import data

    class Owner:
        pass

    async def run():
        event = data()
        registry = HandlerRegistry()
        registry.bind_graph(event.request, "graph")
        owner = Owner()
        reference = weakref.ref(owner)
        stop = asyncio.Event()
        worker = None

        async def shared_worker():
            assert LOCAL_DELIVERY_CONTEXT.get() is None
            await stop.wait()

        def accept(_):
            nonlocal worker
            assert LOCAL_DELIVERY_CONTEXT.get() is None
            worker = asyncio.create_task(shared_worker())

        def begin():
            assert LOCAL_DELIVERY_CONTEXT.get() is None

        registry.register(event.request, "node", HandlerSet(
            on_data=accept, on_delivery_begin=begin, owner_context=owner,
        ))
        token = LOCAL_DELIVERY_CONTEXT.set(owner)
        try:
            await registry.dispatch(event.request, "node", MessageFamily.DATA, event, graph_id="graph")
            assert LOCAL_DELIVERY_CONTEXT.get() is owner
        finally:
            LOCAL_DELIVERY_CONTEXT.reset(token)
        registry.unregister(event.request, "node")
        del owner, token
        await asyncio.sleep(0)
        gc.collect()
        try:
            assert reference() is None
            assert not worker.done()
        finally:
            stop.set()
            await worker
    asyncio.run(run())


def test_shared_reducer_does_not_retain_initial_delivery_payload():
    from omni_flow.control_flow.runtime.node import NodeRuntime
    from contextvars import ContextVar
    delivery_context = ContextVar("test_delivery_payload")
    from omni_flow.control_flow.tests.test_execution_engine import ROOT, dep, iface, make_plan, n

    class Payload:
        pass

    async def run():
        plan = make_plan(iface("worker", [dep(ROOT, "request", "request")]))
        runtime = NodeRuntime(plan, n("worker"))
        payload = Payload()
        reference = weakref.ref(payload)
        token = delivery_context.set((payload, b"fingerprint"))
        try:
            await runtime.start()
        finally:
            delivery_context.reset(token)
        del payload, token
        await asyncio.sleep(0)
        gc.collect()
        try:
            assert reference() is None
            assert not runtime._task.done()
        finally:
            await runtime.close()
    asyncio.run(run())


@pytest.mark.parametrize("cancel_before_start", [False, True])
def test_finished_fence_does_not_retain_task_context_or_resend(cancel_before_start):
    from omni_flow.control_flow.execution.engine import GraphCallContext

    class Payload:
        pass

    async def run():
        calls = []
        async def send_work(event, **kwargs):
            calls.append(event)

        target = ("peer", "")
        context = SimpleNamespace(
            remote=False, request=RequestKey("fence", "retention"),
            _work_fences={target: None}, _cancel_reason="cancelled",
            lifecycle=SimpleNamespace(activity=SimpleNamespace(terminal=TerminalStatus.CANCELLED)),
            transport=SimpleNamespace(send_work=send_work),
        )
        payload = Payload()
        reference = weakref.ref(payload)
        current_payload = contextvars.ContextVar("fence_test_payload")
        token = current_payload.set(payload)
        try:
            GraphCallContext._start_remote_fences(context)
        finally:
            current_payload.reset(token)
        del payload
        if cancel_before_start:
            context._work_fences[target].cancel()
        for _ in range(3):
            await asyncio.sleep(0)
        gc.collect()
        assert reference() is None
        assert context._work_fences[target] is True
        GraphCallContext._start_remote_fences(context)
        await asyncio.sleep(0)
        assert len(calls) == (0 if cancel_before_start else 1)

    asyncio.run(run())


def test_work_codec_roundtrip_and_strict_fields():
    event = WorkBatch(RequestKey("s", "g"), "batch", ("child",), ("parent",))
    assert event_from_wire(event_to_wire(event)) == event
    assert replace(event, closed=("child",)).opened == ("child",)
    for field, value in (("opened", "child"), ("closed", [1]), ("opened", ["x", "x"])):
        wire = event_to_wire(event)
        wire[field] = value
        with pytest.raises(ProtocolCodecError):
            event_from_wire(wire)
    wire = event_to_wire(event)
    wire["extra"] = True
    with pytest.raises(ProtocolCodecError):
        event_from_wire(wire)
    with pytest.raises(ProtocolInvariantError):
        WorkBatch(event.request, "empty")
    fence = WorkBatch(event.request, "fence", terminal_status=TerminalStatus.CANCELLED,
                      reason="user cancelled")
    assert event_from_wire(event_to_wire(fence)) == fence
    for field in ("opened", "closed"):
        with pytest.raises(ProtocolInvariantError, match="cannot contain ownership"):
            replace(fence, **{field: ("child",)})
        wire = event_to_wire(fence)
        wire[field] = ["child"]
        with pytest.raises(ProtocolCodecError, match="cannot contain ownership"):
            event_from_wire(wire)
    with pytest.raises(ProtocolInvariantError):
        WorkBatch(event.request, "bad-fence", terminal_status=TerminalStatus.SUCCEEDED)


def test_completion_ack_transport_version_is_rejected():
    codec = TransportWireCodec()
    wire = codec.encode(WorkBatch(RequestKey("s", "g"), "batch", ("x",)),
                        family=MessageFamily.WORK, graph_id="graph", target_node="owner",
                        sender_boot_id="sender", target_boot_id="receiver")
    wire["transport_version"] = "token-path-transport/v1"
    with pytest.raises(CapabilityMismatch, match="unsupported transport version"):
        codec.decode(wire, local_boot_id="receiver")


def test_work_replay_closing_and_terminal():
    async def run():
        event = WorkBatch(RequestKey("s", "g"), "open", ("child",))
        transport = InMemoryTransport()
        seen = []
        transport.register_handlers(event.request, "__work_owner__", HandlerSet(on_work=seen.append))
        assert transport.handlers.has_handler(event.request, "__work_owner__", MessageFamily.WORK)
        await transport.send_work(event)
        await transport.send_work(event)
        assert seen == [event, event]
        transport.handlers.begin_closing(event.request)
        close = WorkBatch(event.request, "close", closed=("child",))
        await transport.send(close)
        assert seen == [event, event, close]
        transport.mark_terminal(event.request)
        with pytest.raises(LateBusinessMessage):
            await transport.send_work(WorkBatch(event.request, "late", closed=("other",)))
        await transport.flush(event.request)
    asyncio.run(run())




def test_zmq_work_routes_to_immutable_owner_and_replays():
    async def run():
        network = Network()
        owner = Endpoint("worker", "owner", "boot-owner", ip="127.0.0.1", port=9001)
        worker = Endpoint("worker", "worker", "boot-worker", ip="127.0.0.1", port=9002)
        resolver = Resolver({})  # Work must never use business-node route resolution.
        a = ZmqTransport(Server(network, 9001), local_endpoint=owner,
                         route_cache=CanonicalRouteCache(resolver, DirectInstaller()))
        b = ZmqTransport(Server(network, 9002), local_endpoint=worker,
                         route_cache=CanonicalRouteCache(resolver, DirectInstaller()))
        a.register_routes(run_in_worker=False)
        b.register_routes(run_in_worker=False)
        event = WorkBatch(RequestKey("s", "g"), "one", ("token",))
        a.bind_graph(event.request, "graph")
        b.bind_graph(event.request, "graph")
        b._origins[event.request] = owner
        seen = []
        a.register_handlers(event.request, "__work_owner__", HandlerSet(on_work=seen.append))
        await b.send_work(event)
        await b.send_work(event)
        assert seen == [event, event]
        assert resolver.calls == []
        assert all(call[2] == ROUTE_CONTROL_FLOW_WORK for call in network.calls)
        assert network.wires[0]["family"] == "work"
        await b.flush(event.request)
    asyncio.run(run())


def test_work_capacity_failure_reaches_terminal_without_waiting_for_lost_accounting():
    from omni_flow.control_flow.tests.test_delivery_admission_remote import _engines
    from omni_flow.control_flow.tests.test_execution_engine import ROOT, dep, iface, make_plan, n
    from omni_flow.control_flow.protocol import ResultKind

    async def run():
        plan = make_plan(iface("limited", [dep(ROOT, "request", "request")]))
        owner, remote, _ = _engines(plan, {n("limited"): lambda _: None})
        owner.max_work_items = 1  # Root fits, the first transferred work does not.
        request = RequestKey("work-capacity", "bounded-failure")
        handle = await owner.start_graph_call(request, ROOT, {"request": 1})
        try:
            results = await asyncio.wait_for(handle.wait(), 1)
            assert results[-1].kind is ResultKind.ERROR
            assert "capacity" in results[-1].error
            try:
                await asyncio.wait_for(handle.drain(), 1)
            except RuntimeError as exc:
                assert "remote resource drain unconfirmed" in str(exc)
        finally:
            await remote.close_graph_call(request)
    asyncio.run(run())


def test_remote_release_failure_reaches_owner_drain_without_settling_work():
    from omni_flow.control_flow.tests.test_delivery_admission_remote import _engines
    from omni_flow.control_flow.tests.test_execution_engine import ROOT, dep, iface, make_plan, n

    async def run():
        entered = asyncio.Event()

        async def forward(_):
            entered.set()
            await asyncio.Event().wait()

        async def release():
            raise RuntimeError("remote MM release not acknowledged")

        plan = make_plan(iface("blocked", [dep(ROOT, "request", "request")]))
        owner, remote, _ = _engines(plan, {n("blocked"): forward})
        request = RequestKey("release-failure", "remote-cancel")
        handle = await owner.start_graph_call(request, ROOT, {"request": 1})
        await entered.wait()
        context = remote._contexts[request]
        context._idle_resource_releaser = release
        try:
            await asyncio.wait_for(handle.cancel("cancelled"), 3)
            with pytest.raises(RuntimeError, match="remote resource drain unconfirmed"):
                await asyncio.wait_for(handle.drain(), 3)
            assert context._work_failed_batches
            assert not handle._context._work_ledger.idle
        finally:
            context._idle_resource_releaser = lambda: None
            await context._maybe_release_idle_resources()
            await remote.close()
            await owner.close()

    asyncio.run(run())


def test_remote_partial_abc_settles_work_but_retains_resources_until_orphan_cleanup():
    from omni_flow.control_flow.tests.test_delivery_admission_remote import _engines
    from omni_flow.control_flow.tests.test_execution_engine import ROOT, dep, iface, make_plan, n
    from omni_flow.control_flow.protocol import ResultKind

    async def run():
        calls, releases, late_errors = [], [], []
        plan = make_plan(iface("partial", [dep(ROOT, "request", "x")], abc={"x": 2}))
        owner, remote, _ = _engines(plan, {n("partial"): lambda value: calls.append(value)})
        request = RequestKey("partial-abc", "one-of-two")
        handle = await owner.start_graph_call(request, ROOT, {"request": 1})
        results = await asyncio.wait_for(handle.wait(), 1)
        assert [result.kind for result in results] == [ResultKind.SYSTEM_FINISH]
        assert not calls
        context = remote._contexts[request]
        if context._work_flush_task is not None:
            await asyncio.shield(context._work_flush_task)
        assert context._nodes_retaining_request_data() == {n("partial")}
        assert context._work_quiescent()
        assert not context._locally_quiescent()
        assert not context._work_inputs
        assert handle._context._work_ledger.idle

        # Model the resource epoch held by that partial input. Work completion
        # must not grant permission to free a reducer's retained allocation.
        context._idle_resource_releaser = lambda: releases.append(request)
        context._mark_resource_activity()
        await context._maybe_release_idle_resources()
        assert not releases

        async def report_error(*args, **kwargs):
            late_errors.append((args, kwargs))
        context._publish_error_candidate = report_error
        # Invoke the exact hard-TTL callback deterministically instead of
        # sleeping for a wall-clock timeout in the test.
        await asyncio.wait_for(context._retire_remote_hard_orphan(), 1)
        assert request not in remote._contexts
        assert releases == [request]
        assert not late_errors
        assert handle.results == results
        await handle.drain()
    asyncio.run(run())


def test_late_descendant_fence_failure_wakes_owner_already_waiting_for_work():
    import json
    from omni_flow.control_flow.execution import ControlFlowEngine
    from omni_flow.control_flow.runtime.activity import WorkLedger
    from omni_flow.control_flow.tests.test_execution_engine import ROOT, dep, iface, make_plan, n
    from omni_flow.control_flow.protocol import ResultKind
    from omni_flow.control_flow.transport import DeliveryFailed

    async def run():
        started, waiting = asyncio.Event(), asyncio.Event()
        quarantined = []
        async def forward(_):
            started.set()
            await asyncio.Event().wait()
        plan = make_plan(iface("source", [dep(ROOT, "request", "request")]))
        async def quarantine(*args):
            quarantined.append(args)
        engine = ControlFlowEngine(plan, {n("source"): forward},
                                   resource_uncertain_fn=quarantine)
        request = RequestKey("late-fence", "failed-descendant")
        handle = await engine.start_graph_call(request, ROOT, {"request": 1})
        await started.wait()
        context = handle._context
        context._work_ledger = WorkLedger("source")
        first = json.dumps(["accepted-peer", "", "peer", "first"])
        late = json.dumps(["late-peer", "", "peer", "late"])
        await context._receive_work(WorkBatch(request, "accepted", (first,)))
        original_wait = context._work_ledger.wait_idle
        async def observe_wait():
            waiting.set()
            await original_wait()
        context._work_ledger.wait_idle = observe_wait

        # The first peer confirms its local fence before its delayed work
        # manifest arrives. The newly discovered peer cannot confirm drain.
        async def send_work(event, *, target_node="__work_owner__", **kwargs):
            if target_node == "late-peer":
                raise DeliveryFailed("late peer unavailable")
            return None
        engine.transport.send_work = send_work
        cancelled = asyncio.create_task(handle.cancel("cancel with pending peer"))
        await asyncio.wait_for(waiting.wait(), 1)
        assert not cancelled.done()
        await context._receive_work(WorkBatch(request, "late-manifest", (late,), (first,)))
        results = await asyncio.wait_for(cancelled, 1)
        assert results[-1].kind is ResultKind.ERROR
        assert context._work_incomplete_event.is_set()
        assert context._resource_release_uncertain
        assert quarantined and "late peer unavailable" in quarantined[0][1]
        with pytest.raises(RuntimeError, match="remote resource drain unconfirmed"):
            await asyncio.wait_for(handle.drain(), 1)
    asyncio.run(run())
