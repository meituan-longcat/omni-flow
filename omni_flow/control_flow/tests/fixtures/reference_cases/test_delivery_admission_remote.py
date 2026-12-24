"""Admission and completion must remain distinct across engine boundaries."""

from __future__ import annotations

import asyncio

from omni_flow.control_flow.execution import ControlFlowEngine
from omni_flow.control_flow.protocol import RequestKey, ResultKind
from omni_flow.control_flow.tests.test_delivery_admission import _reached
from omni_flow.control_flow.tests.test_execution_engine import (
    ROOT, dep, iface, make_plan, n, run,
)
from omni_flow.control_flow.tests.test_transport_zmq import (
    DirectInstaller, Network, Resolver, Server,
)
from omni_flow.control_flow.transport import CanonicalRouteCache, Endpoint, ZmqTransport


def _engines(plan, forwards):
    # Actual ZmqTransport codecs/handlers; only the socket is replaced by the
    # existing deterministic network harness. Engines own separate registries.
    network = Network()
    entry_endpoint = Endpoint("entry", "entry", "entry-boot", ip="127.0.0.1", port=7901)
    worker_endpoint = Endpoint("worker", "worker", "worker-boot", ip="127.0.0.1", port=7902)
    endpoints = {ROOT: entry_endpoint, **{key: worker_endpoint for key in forwards}}
    transports = [
        ZmqTransport(
            Server(network, endpoint.port),
            local_endpoint=endpoint,
            route_cache=CanonicalRouteCache(Resolver(endpoints), DirectInstaller()),
        )
        for endpoint in (entry_endpoint, worker_endpoint)
    ]
    for transport in transports:
        transport.register_routes()
    remote = ControlFlowEngine(
        plan, forwards, transport=transports[1], graph_id="admission-remote", local_role="worker",
    )
    origin = ControlFlowEngine(
        plan, {}, transport=transports[0], graph_id="admission-remote", local_role="entry",
    )
    transports[1].handlers.set_bootstrap(remote.bootstrap_remote_handler)
    return origin, remote, network


def test_remote_independent_modal_yields_do_not_wait_for_encoder_completion():
    async def scenario():
        image_started = asyncio.Event()
        audio_started = asyncio.Event()
        release_image = asyncio.Event()

        async def source(_):
            yield {"image": 1}
            yield {"audio": 2}

        async def image(_):
            image_started.set()
            await release_image.wait()

        async def audio(_):
            audio_started.set()

        plan = make_plan(
            iface("source", [dep(ROOT, "request", "request")]),
            iface("image", [dep(n("source"), "image", "image")]),
            iface("audio", [dep(n("source"), "audio", "audio")]),
        )
        origin, remote, network = _engines(plan, {
            n("source"): source, n("image"): image, n("audio"): audio,
        })
        request = RequestKey("admission-remote", "modal-yields")
        handle = await origin.start_graph_call(request, ROOT, {"request": 1})
        try:
            await _reached(image_started, "remote first encoder was not scheduled")
            await _reached(audio_started, "remote second yield waited for first encoder completion")
            assert network.calls
            assert remote._contexts[request].remote
        finally:
            release_image.set()
            await handle.wait()
            await remote.close_graph_call(request)

    run(scenario())


def test_owner_waits_for_accepted_remote_work_after_remote_producer_exhaustion():
    async def scenario():
        producer_exhausted = asyncio.Event()
        consumer_running = asyncio.Event()
        release_consumer = asyncio.Event()

        async def source(_):
            yield {"value": 1}
            producer_exhausted.set()

        async def consumer(value):
            consumer_running.set()
            await release_consumer.wait()
            return {"answer": value["value"]}

        plan = make_plan(
            iface("source", [dep(ROOT, "request", "request")]),
            iface("sink", [dep(n("source"), "value", "value")]),
            waits=([dep(n("sink"), "answer", "answer")],),
        )
        origin, remote, _ = _engines(plan, {n("source"): source, n("sink"): consumer})
        request = RequestKey("admission-remote", "owner-completion")
        handle = await origin.start_graph_call(request, ROOT, {"request": 1})
        waiter = asyncio.create_task(handle.wait())
        try:
            await _reached(consumer_running, "remote consumer was not scheduled")
            await _reached(producer_exhausted, "remote producer waited for accepted work completion")
            # Prove acceptance also unblocks the origin's source task.
            await asyncio.wait_for(asyncio.shield(handle._context._source_task), 0.5)
            assert not waiter.done()
            assert not any(item.kind is ResultKind.SYSTEM_FINISH for item in handle.results)
        finally:
            release_consumer.set()
            results = await waiter
            await remote.close_graph_call(request)
        assert [item.kind for item in results] == [ResultKind.WAIT, ResultKind.SYSTEM_FINISH]

    run(scenario())


def test_remote_failure_after_acceptance_is_not_lost_at_owner():
    async def scenario():
        accepted = asyncio.Event()
        release_failure = asyncio.Event()

        async def source(_):
            yield {"value": 1}
            accepted.set()

        async def broken(_):
            await release_failure.wait()
            raise ValueError("remote failure after acceptance")

        plan = make_plan(
            iface("source", [dep(ROOT, "request", "request")]),
            iface("broken", [dep(n("source"), "value", "value")]),
        )
        origin, remote, _ = _engines(plan, {n("source"): source, n("broken"): broken})
        request = RequestKey("admission-remote", "late-error")
        handle = await origin.start_graph_call(request, ROOT, {"request": 1})
        try:
            await _reached(accepted, "remote producer did not resume after receiver acceptance")
            await asyncio.wait_for(asyncio.shield(handle._context._source_task), 0.5)
        finally:
            release_failure.set()
            results = await handle.wait()
            await remote.close_graph_call(request)
        assert [item.kind for item in results] == [ResultKind.ERROR]
        assert results[0].data["exception_type"] == "ValueError"
        assert results[0].data["message"] == "remote failure after acceptance"

    run(scenario())


def test_owner_terminal_waits_for_remote_fanout_work_settlement():
    async def scenario():
        fast_finished = asyncio.Event()
        slow_started = asyncio.Event()
        release_slow = asyncio.Event()
        slow_finished = asyncio.Event()
        settlement_entered = asyncio.Event()
        release_settlement = asyncio.Event()

        async def fast(_):
            fast_finished.set()

        async def slow(_):
            slow_started.set()
            await release_slow.wait()
            slow_finished.set()

        plan = make_plan(
            iface("source", [dep(ROOT, "request", "request")]),
            iface("fast", [dep(n("source"), "value", "value")]),
            iface("slow", [dep(n("source"), "value", "value")]),
        )
        origin, remote, _ = _engines(plan, {
            n("source"): lambda _: {"value": 1}, n("fast"): fast, n("slow"): slow,
        })
        original_send_work = remote.transport.send_work

        async def gate_settlement(event, **kwargs):
            if slow_finished.is_set() and event.closed:
                settlement_entered.set()
                await release_settlement.wait()
            return await original_send_work(event, **kwargs)

        remote.transport.send_work = gate_settlement
        request = RequestKey("admission-remote", "fanout-settlement")
        handle = await origin.start_graph_call(request, ROOT, {"request": 1})
        waiter = asyncio.create_task(handle.wait())
        try:
            await _reached(fast_finished, "fast fanout branch did not run")
            await _reached(slow_started, "slow fanout branch did not run")
            await asyncio.wait_for(asyncio.shield(handle._context._source_task), 0.5)
            assert not waiter.done()
            release_slow.set()
            await _reached(settlement_entered, "remote completion did not publish work settlement")
            assert not waiter.done()
            assert not any(item.kind is ResultKind.SYSTEM_FINISH for item in handle.results)
        finally:
            release_slow.set()
            release_settlement.set()
            results = await waiter
            await remote.close_graph_call(request)
        assert [item.kind for item in results] == [ResultKind.SYSTEM_FINISH]

    run(scenario())
