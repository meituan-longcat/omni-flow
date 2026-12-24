"""Cancelled DATA must settle ownership even when no business handler runs."""

import asyncio
import threading
from dataclasses import replace

import pytest

from omni_flow.control_flow.execution import ControlFlowEngine
from omni_flow.control_flow.execution.engine import GraphCallContext
from omni_flow.control_flow.protocol import TerminalStatus, make_delivery_id
from omni_flow.control_flow.runtime.activity import WorkLedger
from omni_flow.control_flow.transport import (
    CanonicalRouteCache, Endpoint, HandlerSet, InMemoryTransport, ZmqTransport,
)
from omni_flow.control_flow.tests.test_execution_engine import ROOT, dep, iface, make_plan, n
from omni_flow.control_flow_rust.sdk.backpressure import CapacityRetryCancelled
from omni_flow.control_flow.tests.test_transport_zmq import (
    DirectInstaller, Network, Resolver, Server, data,
)


@pytest.mark.parametrize("topology", ["memory", "zmq-local", "zmq-remote"])
@pytest.mark.parametrize("during_bootstrap", [False, True])
def test_cancelled_delivery_closes_work_without_materializing(topology, during_bootstrap):
    async def run():
        event = data()
        ledger = WorkLedger("source")
        ledger.apply("publish", opened=("late-work",), closed=("source",))
        seen = []
        batches = []
        if topology == "memory":
            sender = receiver = InMemoryTransport()
            options = {}
        else:
            network = Network()
            owner = Endpoint("entry", "owner", "owner-boot", ip="127.0.0.1", port=19001)
            worker = owner if topology == "zmq-local" else Endpoint(
                "worker", "worker", "worker-boot", ip="127.0.0.1", port=19002)
            sender = ZmqTransport(Server(network, owner.port), local_endpoint=owner,
                route_cache=CanonicalRouteCache(Resolver({}), DirectInstaller()))
            receiver = sender if worker == owner else ZmqTransport(
                Server(network, worker.port), local_endpoint=worker,
                route_cache=CanonicalRouteCache(Resolver({}), DirectInstaller()))
            sender.register_routes()
            if receiver is not sender:
                receiver.register_routes()
            sender.bind_result_owner(event.request, owner)
            options = {"endpoint": worker, "graph_id": "graph"}
        sender.bind_graph(event.request, "graph")
        receiver.bind_graph(event.request, "graph")

        def settle(batch):
            batches.append(batch)
            ledger.apply(batch.message_id, opened=batch.opened, closed=batch.closed)

        sender.register_handlers(event.request, "__work_owner__", HandlerSet(on_work=settle))
        entered = asyncio.Event()
        release = asyncio.Event()

        async def bootstrap(request, node, graph, origin):
            entered.set()
            await release.wait()
            receiver.register_handlers(request, node, HandlerSet(
                on_data=seen.append, on_delivery_begin=lambda: seen.append("materialize")))

        if during_bootstrap:
            receiver.set_bootstrap(bootstrap)
        else:
            receiver.register_handlers(event.request, event.target_node, HandlerSet(
                on_data=seen.append, on_delivery_begin=lambda: seen.append("materialize")))
            receiver.mark_terminal_status(event.request, TerminalStatus.CANCELLED)
        pending = asyncio.create_task(sender.send_data(event, work_id="late-work", **options))
        if during_bootstrap:
            await entered.wait()
            receiver.mark_terminal_status(event.request, TerminalStatus.CANCELLED)
            release.set()
        await pending
        assert ledger.idle, "ACK discarded DATA but left its producer's work open"
        assert seen == []
        await sender.send_data(event, work_id="late-work", **options)
        assert ledger.idle
        # Transport has no completed-delivery cache. Repeated closure is still
        # idempotent in the authoritative WorkLedger, without materialization.
        assert len(batches) == 2
        assert batches[0].message_id == batches[1].message_id
        assert seen == []
        assert batches[0].closed == ("late-work",)
        assert not batches[0].opened

    asyncio.run(asyncio.wait_for(run(), 2))


def test_replayed_inflight_work_is_not_settled_before_its_handler_drains():
    async def run():
        event = data()
        transport = InMemoryTransport()
        entered, release = asyncio.Event(), asyncio.Event()
        ledger = WorkLedger("source")
        ledger.apply("publish", opened=("active-work",), closed=("source",))
        discarded = []
        transport.register_handlers(event.request, "__work_owner__", HandlerSet(on_work=discarded.append))

        async def consume(_):
            entered.set()
            await release.wait()
            ledger.apply("drained", closed=("active-work",))

        transport.register_handlers(event.request, event.target_node, HandlerSet(on_data=consume))
        original = asyncio.create_task(transport.send_data(event, work_id="active-work"))
        await entered.wait()
        transport.mark_terminal_status(event.request, TerminalStatus.CANCELLED)
        from omni_flow.control_flow.protocol import ProtocolInvariantError
        with pytest.raises(ProtocolInvariantError, match="already active"):
            await transport.send_data(event, work_id="active-work")
        assert not ledger.idle
        assert not discarded
        release.set()
        await original
        assert ledger.idle

    asyncio.run(asyncio.wait_for(run(), 2))


def test_discarded_work_settlement_failure_does_not_ack_and_can_retry():
    from omni_flow.control_flow.transport import DeliveryFailed

    async def run():
        event = data()
        transport = InMemoryTransport()
        batches = []
        transport.register_handlers(event.request, "__work_owner__", HandlerSet(on_work=batches.append))
        transport.mark_terminal_status(event.request, TerminalStatus.CANCELLED)
        send_work = transport.send_work

        async def unavailable(*args, **kwargs):
            raise DeliveryFailed("work owner unavailable")

        transport.send_work = unavailable
        with pytest.raises(DeliveryFailed, match="work owner unavailable"):
            await transport.send_data(event, work_id="late-work")
        assert not batches
        transport.send_work = send_work
        await transport.send_data(event, work_id="late-work")
        assert len(batches) == 1
        assert batches[0].closed == ("late-work",)

    asyncio.run(asyncio.wait_for(run(), 2))


@pytest.mark.parametrize("family", ["settlement", "lease"])
def test_closing_control_tail_also_settles_discarded_work(family):
    from omni_flow.control_flow.protocol import LeaseOutcome, make_lease_seal
    from omni_flow.control_flow.tests.test_transport_zmq import settlement

    async def run():
        event = data()
        tail = settlement(event) if family == "settlement" else make_lease_seal(
            request=event.request, scope_id="scope", occurrence_key="occ",
            slot_id="slot", lease_id="lease", child_ids=(), outcome=LeaseOutcome.CANCELLED)
        transport = InMemoryTransport()
        ledger = WorkLedger("source")
        ledger.apply("publish", opened=("tail-work",), closed=("source",))
        batches = []

        def close(batch):
            batches.append(batch)
            ledger.apply(batch.message_id, opened=batch.opened, closed=batch.closed)

        transport.register_handlers(event.request, "__work_owner__", HandlerSet(on_work=close))
        transport.begin_closing(event.request)
        method = transport.send_settlement if family == "settlement" else transport.send_lease
        for _ in range(2):
            await method(tail, target_node=event.target_node, work_id="tail-work")
        assert ledger.idle
        assert len(batches) == 2
        assert batches[0].message_id == batches[1].message_id

    asyncio.run(asyncio.wait_for(run(), 2))


@pytest.mark.parametrize("topology", ["memory", "zmq-local", "zmq-remote"])
@pytest.mark.parametrize("cleanup", [False, True])
def test_late_data_is_acked_when_work_owner_is_terminal(topology, cleanup):
    from omni_flow.control_flow.transport import MessageFamily

    async def run():
        event = data()
        seen = []
        if topology == "memory":
            sender = receiver = InMemoryTransport()

            async def deliver():
                return await sender.send_data(event, work_id="late-work")
        else:
            network = Network()
            owner = Endpoint("entry", "owner", "owner-boot", ip="127.0.0.1", port=19001)
            worker = owner if topology == "zmq-local" else Endpoint(
                "worker", "worker", "worker-boot", ip="127.0.0.1", port=19002)
            sender = ZmqTransport(Server(network, owner.port), local_endpoint=owner,
                route_cache=CanonicalRouteCache(Resolver({}), DirectInstaller()))
            receiver = sender if worker == owner else ZmqTransport(
                Server(network, worker.port), local_endpoint=worker,
                route_cache=CanonicalRouteCache(Resolver({}), DirectInstaller()))
            for transport in {sender, receiver}:
                transport.register_routes()

            async def deliver():
                # An in-flight delivery retains routing captured before cleanup.
                return await sender._send(
                    event, MessageFamily.DATA, event.target_node, worker,
                    origin=owner, graph_id="graph", work_id="late-work")

        for transport in {sender, receiver}:
            transport.bind_graph(event.request, "graph")
        sender.register_handlers(event.request, "__work_owner__", HandlerSet(on_work=seen.append))
        receiver.register_handlers(event.request, event.target_node, HandlerSet(on_data=seen.append))
        for transport in {sender, receiver}:
            transport.mark_terminal(event.request, terminal_status=TerminalStatus.CANCELLED)
            if cleanup:
                await transport.cleanup_request(event.request)

        for _ in range(2):
            assert await deliver() is None
        assert not seen
        for transport in {sender, receiver}:
            assert transport.inflight_count(event.request) == 0
            if cleanup:
                assert not transport.handlers._handlers
                if topology != "memory":
                    assert event.request not in transport._origins
                    assert event.request not in transport._request_graphs

    asyncio.run(asyncio.wait_for(run(), 2))


@pytest.mark.parametrize("fence", [False, True])
def test_terminal_work_owner_accepts_duplicate_fence_but_rejects_new_work(fence):
    from omni_flow.control_flow.protocol.events import WorkBatch
    from omni_flow.control_flow.transport import LateBusinessMessage

    async def run():
        event = data()
        transport = InMemoryTransport()
        transport.bind_graph(event.request, "graph")
        transport.mark_terminal(event.request, terminal_status=TerminalStatus.CANCELLED)
        batch = WorkBatch(event.request, "late-batch", **(
            {"terminal_status": TerminalStatus.CANCELLED, "reason": "late fence"}
            if fence else {"opened": ("new-work",), "closed": ("old-work",)}
        ))
        if fence:
            # Fences are idempotent control messages; accepting one must not
            # reopen the terminal request for business work.
            await transport.send_work(batch)
            assert transport.inflight_count(event.request) == 0
            batch = WorkBatch(event.request, 'after-fence', opened=('new-work',))
        with pytest.raises(LateBusinessMessage):
            await transport.send_work(batch)

    asyncio.run(asyncio.wait_for(run(), 2))


def _delivery_context(*, remote=False, releases=None, quarantined=None):
    event = data()
    plan = make_plan(iface("source", [dep(ROOT, "request", "request")]))
    async def quarantine(*args):
        if quarantined is not None:
            quarantined.append(args)
    engine = ControlFlowEngine(
        plan, {n("source"): lambda _: None},
        resource_uncertain_fn=quarantine,
    )
    context = GraphCallContext(
        engine, event.request, ROOT, {}, {}, remote=remote,
        idle_resource_releaser=lambda: releases.append(event.request) if releases is not None else None,
    )
    endpoint = Endpoint("peer", "peer", "peer-boot", ip="127.0.0.1", port=9001)

    async def resolve(*_):
        return endpoint

    context.transport.resolve_delivery_endpoint = resolve
    return context, event, endpoint


def _another_delivery(event, ordinal):
    return replace(event, broadcast_ordinal=ordinal, delivery_id=make_delivery_id(
        event.event_id, event.route_id, event.target_node, event.group_id, event.slot_id, ordinal,
    ))


def test_owner_can_fence_a_reader_before_quiescent_work_publication():
    async def run():
        context, event, endpoint = _delivery_context()
        reading, fenced, drained = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def send_data(message, **kwargs):
            reading.set()
            await drained.wait()
            return None

        async def send_work(message, **kwargs):
            assert message.terminal_status is TerminalStatus.CANCELLED
            fenced.set()
            await drained.wait()
            return None

        context.transport.send_work = send_work
        delivery = asyncio.create_task(context._send_owned(send_data, event, target_node="peer"))
        await reading.wait()
        assert context._work_outputs
        assert context._work_ledger._opened == {"source"}
        context.lifecycle.cancel("stop reader")
        context._fenced = True
        context._start_remote_fences()
        delivery.cancel()
        await asyncio.wait_for(fenced.wait(), 1)
        assert not delivery.done()
        assert not context._resource_release_uncertain
        drained.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(delivery, 1)
        await asyncio.gather(*(task for task in context._work_fences.values() if isinstance(task, asyncio.Task)))

    asyncio.run(run())


def test_remote_concurrent_deliveries_wait_for_one_destination_announcement():
    async def run():
        context, event, endpoint = _delivery_context(remote=True)
        announcing, registered = asyncio.Event(), asyncio.Event()
        announcements, sent = [], []

        async def send_work(message, **kwargs):
            announcements.append(message)
            announcing.set()
            await registered.wait()
            return None

        async def send_data(message, **kwargs):
            assert registered.is_set()
            sent.append(kwargs["work_id"])
            return None

        context.transport.send_work = send_work
        first = asyncio.create_task(context._send_owned(send_data, event, target_node="peer"))
        await announcing.wait()
        second = asyncio.create_task(context._send_owned(
            send_data, _another_delivery(event, 1), target_node="peer",
        ))
        await asyncio.sleep(0)
        assert sent == []
        registered.set()
        await asyncio.wait_for(asyncio.gather(first, second), 1)
        await context._send_owned(send_data, _another_delivery(event, 2), target_node="peer")
        assert len(announcements) == 1
        assert announcements[0].opened == (sent[0],)
        assert len(context._work_outputs) == 3
        assert list(context._work_announcements.values()) == [True]

    asyncio.run(run())


def test_owner_discovers_remote_next_hop_before_its_reader_finishes():
    async def run():
        owner, _, _ = _delivery_context()
        owner._work_ledger = WorkLedger("source")
        sender, event, endpoint = _delivery_context(remote=True)
        reading, fenced, drained = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def announce(message, **kwargs):
            await owner._receive_work(message)
            return None

        async def send_data(message, **kwargs):
            reading.set()
            await drained.wait()
            return None

        async def fence(message, **kwargs):
            assert message.terminal_status is TerminalStatus.CANCELLED
            fenced.set()
            await drained.wait()
            return None

        sender.transport.send_work = announce
        owner.transport.send_work = fence
        delivery = asyncio.create_task(sender._send_owned(send_data, event, target_node="peer"))
        await reading.wait()
        # The sender has not reached quiescence or received its DATA response.
        assert sender._work_outputs
        assert not delivery.done()
        owner.lifecycle.cancel("cancel the downstream reader")
        owner._fenced = True
        owner._start_remote_fences()
        delivery.cancel()
        await asyncio.wait_for(fenced.wait(), 1)
        assert not delivery.done()
        drained.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(delivery, 1)
        await asyncio.gather(*(task for task in owner._work_fences.values() if isinstance(task, asyncio.Task)))
        assert not sender._resource_release_uncertain

    asyncio.run(run())


def test_returning_data_to_graph_owner_needs_no_destination_announcement():
    async def run():
        context, event, endpoint = _delivery_context(remote=True)
        event = replace(event, target_node=ROOT, delivery_id=make_delivery_id(
            event.event_id, event.route_id, ROOT, event.group_id, event.slot_id, event.broadcast_ordinal,
        ))
        sent = []

        async def unexpected_announcement(*args, **kwargs):
            raise AssertionError("the owner already knows its graph-call destination")

        async def send_data(message, **kwargs):
            sent.append(kwargs["work_id"])
            return None

        context.transport.send_work = unexpected_announcement
        await context._send_owned(send_data, event, target_node=ROOT)
        assert len(sent) == 1
        assert context._work_outputs == set(sent)
        assert not context._work_announcements

    asyncio.run(run())


@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("pending", [False, True])
def test_cancelled_delivery_releases_only_after_reader_ownership_is_known(remote, pending):
    async def run():
        releases, quarantined = [], []
        context, event, endpoint = _delivery_context(remote=remote, releases=releases, quarantined=quarantined)

        async def send_work(message, **kwargs):
            return None

        async def cancelled(*args, **kwargs):
            raise CapacityRetryCancelled("response_wait" if pending else "role_busy", pending_delivery=pending)

        context.transport.send_work = send_work
        context._mark_resource_activity()
        with pytest.raises(CapacityRetryCancelled):
            await context._send_owned(cancelled, event, target_node="peer")
        await context._maybe_release_idle_resources()
        if pending:
            assert releases == []
            assert quarantined
            assert context._resource_release_uncertain
            assert context._work_outputs.isdisjoint(context._work_inputs)
        else:
            assert releases == [event.request]
            assert quarantined == []
            assert context._work_outputs <= context._work_inputs

    asyncio.run(run())


def test_cancelled_materialization_preserves_physical_drain_failure():
    from omni_flow.control_flow.tests.test_roles_facade import _MemoryManager, _data_event, _metadata_role
    from omni_flow.data_flow.client.types import TensorMeta
    from omni_flow.control_flow_rust.sdk.backpressure import ResourceDrainError

    async def run():
        entered, finish = threading.Event(), threading.Event()
        physical_error = ResourceDrainError("remote read did not stop")

        class Memory(_MemoryManager):
            def copy_output_to_input(self, *args, **kwargs):
                entered.set()
                assert finish.wait(2)
                raise physical_error

        role = _metadata_role(memory_manager=Memory())
        event = _data_event({"tensor": [TensorMeta(
            [8], "float16", "cuda:0", source={"name": "fixture", "endpoint": "local", "epoch": 1},
        )]})
        copy = asyncio.create_task(role._copy_inbound_tensor_meta(event))
        assert await asyncio.to_thread(entered.wait, 1)
        copy.cancel()
        await asyncio.sleep(0)
        assert not copy.done()
        finish.set()
        with pytest.raises(asyncio.CancelledError) as caught:
            await asyncio.wait_for(copy, 1)
        # The shared bridge preserves the observer's cancellation and attaches
        # the actual physical failure rather than losing either outcome.
        assert caught.value.__cause__ is physical_error
        assert copy.cancelled()
        assert not role._inbound_tensor_copy_flights

    asyncio.run(run())


@pytest.mark.parametrize("physical_unknown", [False, True])
def test_cross_loop_reader_cancellation_preserves_physical_failure(physical_unknown):
    from omni_flow.control_flow.protocol import make_system_finish
    from omni_flow.control_flow.transport import DeliveryFailed, MessageFamily
    from omni_flow.control_flow_rust.sdk.backpressure import ResourceDrainError

    owner_loop = asyncio.new_event_loop()
    ready = threading.Event()
    owner_loop.call_soon(ready.set)
    thread = threading.Thread(target=owner_loop.run_forever)
    thread.start()

    async def run():
        target = Endpoint("worker", "target", "target-boot", port=8302)
        origin = Endpoint("entry", "source", "source-boot", port=8301)
        receiver = ZmqTransport(
            Server(Network(), target.port), local_endpoint=target,
            route_cache=CanonicalRouteCache(Resolver({}), DirectInstaller()),
        )
        event = data()
        calls = []

        async def copy(_):
            assert asyncio.get_running_loop() is owner_loop
            calls.append(event.message_id)
            receiver.mark_terminal_status(event.request, terminal_status=TerminalStatus.CANCELLED)
            if physical_unknown:
                raise asyncio.CancelledError() from ResourceDrainError("physical copy still unknown")
            raise asyncio.CancelledError()

        receiver.register_handlers(
            event.request, "B", HandlerSet(on_data=copy, on_result=lambda _: None), loop=owner_loop,
        )
        wire = receiver.codec.encode(
            event, family=MessageFamily.DATA, graph_id="graph", target_node="B",
            sender_boot_id=origin.boot_id, target_boot_id=target.boot_id, origin=origin,
        )
        terminal = make_system_finish(
            request=event.request, sequence=0, terminal_status=TerminalStatus.CANCELLED, error="cancel",
        )
        fence = receiver.codec.encode(
            terminal, family=MessageFamily.RESULT, graph_id="graph", target_node="B",
            sender_boot_id=origin.boot_id, target_boot_id=target.boot_id, origin=origin,
        )
        for index, (body, family) in enumerate(((wire, MessageFamily.DATA), (wire, MessageFamily.DATA),
                             (fence, MessageFamily.RESULT))):
            if physical_unknown and index == 1:
                from omni_flow.control_flow.protocol import ProtocolInvariantError
                with pytest.raises(ProtocolInvariantError, match="already active"):
                    await receiver._receive_wire(body, family)
                assert len(receiver._pending_receives) == 1
            elif physical_unknown:
                with pytest.raises(DeliveryFailed, match="did not drain"):
                    await receiver._receive_wire(body, family)
                assert len(receiver._pending_receives) == 1
            else:
                assert await receiver._receive_wire(body, family) == {}
                assert not receiver._pending_receives
        assert calls == [event.message_id]

    try:
        assert ready.wait(1)
        asyncio.run(asyncio.wait_for(run(), 2))
    finally:
        owner_loop.call_soon_threadsafe(owner_loop.stop)
        thread.join(2)
        assert not thread.is_alive()
        owner_loop.close()


def test_local_delivery_timeout_keeps_reader_in_graph_lifecycle_until_drain():
    from omni_flow.control_flow.protocol import RequestKey
    from omni_flow.control_flow.tests.test_transport_zmq import local_zmq_transport

    async def run():
        transport, _, endpoint, _ = local_zmq_transport()
        transport.delivery_timeout = .02
        transport.route_cache = CanonicalRouteCache(
            Resolver({n('a'): endpoint, ROOT: endpoint}), DirectInstaller(),
        )
        entered, finish, released = asyncio.Event(), asyncio.Event(), asyncio.Event()
        quarantined = []
        quarantine_notified = asyncio.Event()

        async def quarantine(*args):
            quarantined.append(args)
            quarantine_notified.set()
        register = transport.register_handlers

        def register_delayed(request, node, handlers, **kwargs):
            if node == n('a'):
                on_data = handlers.on_data

                async def materialize(event):
                    entered.set()
                    await finish.wait()
                    return await on_data(event)

                handlers = replace(handlers, on_data=materialize)
            return register(request, node, handlers, **kwargs)

        transport.register_handlers = register_delayed
        plan = make_plan(iface('a', [dep(ROOT, 'request', 'request')]),
                         waits=([dep(n('a'), 'answer', 'answer')],))
        engine = ControlFlowEngine(
            plan, {n('a'): lambda value: {'answer': value['request']}}, transport=transport,
            resource_uncertain_fn=quarantine,
        )
        request = RequestKey('session', 'local-reader-timeout')
        handle = await engine.start_graph_call(
            request, ROOT, {'request': 1}, pre_finish_finalizers=(released.set,),
        )
        context = engine.context_for_request(request)
        try:
            await entered.wait()
            await context._work_incomplete_event.wait()
            await asyncio.wait_for(quarantine_notified.wait(), 1)
            assert context._resource_release_uncertain and quarantined
            assert context.lifecycle.activity.counts['inbound'] == 1
            assert context._inbound_delivery_depth == 1
            assert len(transport._pending_receives) == 1
            assert not released.is_set()
            assert not context._finish_task.done()
            finish.set()
            await handle.wait()
            await released.wait()
            assert context._inbound_delivery_depth == 0
            assert 'inbound' not in context.lifecycle.activity.counts
        finally:
            finish.set()
            await context._finish_task
            await engine.shutdown()

    asyncio.run(asyncio.wait_for(run(), 2))


@pytest.mark.parametrize('cancelled', [False, True])
def test_same_owner_delivery_failure_uses_shared_resource_quarantine(cancelled):
    from omni_flow.control_flow.transport import DeliveryFailed
    from omni_flow.control_flow_rust.sdk.backpressure import ResourceDrainError

    async def run():
        releases, quarantined = [], []
        context, event, endpoint = _delivery_context(releases=releases, quarantined=quarantined)
        context.transport.local_endpoint = endpoint
        context.transport.handlers.is_local_owner = lambda *args: True
        context._mark_resource_activity()

        async def fail(*args, **kwargs):
            if cancelled:
                raise CapacityRetryCancelled('delivery_wait', pending_delivery=True)
            raise DeliveryFailed('input resource acquisition failed') from ResourceDrainError('reader unknown')

        expected = CapacityRetryCancelled if cancelled else DeliveryFailed
        with pytest.raises(expected):
            await context._send_owned(fail, event, target_node='peer')
        assert context._resource_release_uncertain
        assert quarantined
        assert not context._work_outputs and not context._work_inputs
        await context._maybe_release_idle_resources()
        assert releases == []

    asyncio.run(run())


@pytest.mark.parametrize('outcome', ['success', 'failed', 'cancelled'])
def test_inbound_wait_for_previous_release_is_live_activity(outcome):
    async def run():
        context, _, _ = _delivery_context()
        entered, finish = asyncio.Event(), asyncio.Event()

        async def release_epoch():
            entered.set()
            await finish.wait()
            if outcome == 'failed':
                context._idle_release_error = 'release failed'

        context._idle_release_task = asyncio.create_task(release_epoch())
        await entered.wait()
        context.lifecycle.close_source()
        entering = asyncio.create_task(context._inbound_delivery_started())
        try:
            await asyncio.sleep(0)
            assert context.lifecycle.activity.counts == {'inbound': 1}
            assert context._inbound_delivery_depth == 0
            assert not context.lifecycle.activity.idle
            if outcome == 'cancelled':
                entering.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await entering
                assert not context._idle_release_task.done()
                assert context._inbound_delivery_depth == 0
                assert not context.lifecycle.activity.counts
                return
            finish.set()
            if outcome == 'failed':
                with pytest.raises(RuntimeError, match='release failed'):
                    await entering
                assert context._inbound_delivery_depth == 0
            else:
                await entering
                assert context._inbound_delivery_depth == 1
                await context._inbound_delivery_finished()
            assert not context.lifecycle.activity.counts
        finally:
            finish.set()
            await asyncio.gather(entering, context._idle_release_task, return_exceptions=True)

    asyncio.run(run())
