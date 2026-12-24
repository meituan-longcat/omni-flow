from __future__ import annotations

import asyncio
import functools
import threading
from dataclasses import replace

import pytest
import torch

from omni_flow.data_flow.client.types import AllocationInfo

from omni_flow.control_flow.protocol.events import (
    DataEvent,
    LeaseOutcome,
    ProtocolInvariantError,
    ResultKind,
    TerminalStatus,
    make_result,
    make_lease_seal,
    make_system_finish,
)
from omni_flow.control_flow.protocol.ids import (
    PathToken,
    RequestKey,
    delivery_id,
    event_id,
)
from omni_flow.control_flow.roles.role import _AllocationInfoAdapter
from omni_flow.control_flow.transport import (
    FaultPlan,
    HandlerSet,
    InMemoryTransport,
    LateBusinessMessage,
    MessageFamily,
)
from omni_flow.control_flow.transport.base import HandlerRegistry, LOCAL_DELIVERY_CONTEXT


def async_test(function):
    @functools.wraps(function)
    def run(*args, **kwargs):
        return asyncio.run(function(*args, **kwargs))

    return run


def data(ordinal=0, *, group="group", slot="slot"):
    request = RequestKey("s", "g")
    activation = "activation"
    eid = event_id(activation, "A", ordinal)
    did = delivery_id(eid, "route", "B", group, slot, 0)
    return DataEvent(
        request=request,
        event_id=eid,
        delivery_id=did,
        activation_id=activation,
        source_node="A",
        target_node="B",
        route_id="route",
        group_id=group,
        slot_id=slot,
        path=(PathToken("A", activation, ordinal, eid),),
        payload={"value": ordinal},
        order_lane_id="lane",
        predecessor_delivery_id=None,
        order_event_id=f"order-{ordinal}",
    )


@async_test
async def test_in_memory_adapter_only_fingerprints_and_keeps_delivery_object():
    allocated = AllocationInfo("local", 4, 8, torch.float16, (2,))
    event = replace(data(), payload={"alloc": allocated})
    received = []
    transport = InMemoryTransport(adapters=(_AllocationInfoAdapter(),))
    transport.register_handlers(
        event.request, "B", HandlerSet(on_data=received.append)
    )

    await transport.send_data(event)

    assert received == [event]
    assert received[0].payload["alloc"] is allocated


@async_test
async def test_delivery_lifecycle_wraps_handler_and_closes_on_error():
    item = data()
    observed = []
    transport = InMemoryTransport()

    async def receive(_event):
        observed.append("handler")
        raise RuntimeError("copy failed")

    transport.register_handlers(
        item.request,
        "B",
        HandlerSet(
            on_data=receive,
            on_delivery_begin=lambda: observed.append("begin"),
            on_delivery_end=lambda: observed.append("end"),
        ),
    )

    with pytest.raises(RuntimeError, match="copy failed"):
        await transport.send_data(item)
    assert observed == ["begin", "handler", "end"]


@async_test
async def test_local_nested_tensor_skips_content_fingerprinting_and_stays_zero_copy():
    tensor = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    event = replace(
        data(), payload={"input_request": {"input_ids": tensor, "meta": {"x": 1}}}
    )
    received = []
    transport = InMemoryTransport(adapters=(_AllocationInfoAdapter(),))
    transport.register_handlers(
        event.request, "B", HandlerSet(on_data=received.append)
    )

    assert not hasattr(transport, 'semantic_fingerprint')
    await transport.send_data(event)
    assert received[0].payload["input_request"]["input_ids"] is tensor


@async_test
async def test_manual_transport_reorders_packets_and_flush_is_real_inflight_barrier():
    transport = InMemoryTransport(manual=True)
    request = RequestKey("s", "g")
    received = []
    transport.register_handlers(
        request, "B", HandlerSet(on_data=lambda event: received.append(event.event_id))
    )
    first, second = data(0), data(1)
    send_first = asyncio.create_task(transport.send_data(first))
    send_second = asyncio.create_task(transport.send_data(second))
    await asyncio.sleep(0)
    assert transport.pending_ids() == (first.delivery_id, second.delivery_id)
    barrier = asyncio.create_task(transport.flush(request))
    await asyncio.sleep(0)
    assert not barrier.done()

    assert await transport.release_pending([second.delivery_id, first.delivery_id]) is None
    assert [await send_first, await send_second]
    await barrier
    assert received == [second.event_id, first.event_id]
    assert transport.inflight_count(request) == 0


@pytest.mark.parametrize("cancel", [False, True])
@async_test
async def test_manual_engine_preserves_queued_owner_scope_and_cancel_cleanup(cancel):
    from omni_flow.control_flow.execution import ControlFlowEngine
    from omni_flow.control_flow.tests.test_execution_engine import (
        ROOT, dep, iface, make_plan, n,
    )

    transport = InMemoryTransport(manual=True)
    request = RequestKey("manual-owner", "cancel" if cancel else "success")
    entered = asyncio.Event()
    cancelled = asyncio.Event()
    stop_pump = asyncio.Event()

    async def forward(payload):
        assert LOCAL_DELIVERY_CONTEXT.get() is None
        entered.set()
        if cancel:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise
        return {"answer": payload["request"] + 1}

    plan = make_plan(
        iface("a", [dep(ROOT, "request", "request")]),
        waits=([dep(n("a"), "answer", "answer")],),
    )
    engine = ControlFlowEngine(plan, {n("a"): forward}, transport=transport)
    handle = await engine.start_graph_call(request, ROOT, {"request": 4})

    async def pump():
        while not stop_pump.is_set():
            assert LOCAL_DELIVERY_CONTEXT.get() is None
            if transport.pending_ids():
                await transport.release_pending()
                assert LOCAL_DELIVERY_CONTEXT.get() is None
            await asyncio.sleep(0)

    async def finish():
        await entered.wait()
        if cancel:
            await handle.cancel()
        results = await handle.wait()
        await handle.drain()
        assert cancelled.is_set() is cancel
        if cancel:
            assert results[-1].kind is ResultKind.ERROR
            assert results[-1].data["cancelled"] is True
        else:
            assert results[-1].terminal_status is TerminalStatus.SUCCEEDED
        assert transport.pending_ids() == ()
        assert transport.inflight_count(request) == 0

    pumping = asyncio.create_task(pump())
    finishing = asyncio.create_task(finish())
    try:
        # A release failure must surface instead of being hidden by a blocked
        # engine waiter; release_pending runs outside the sender's task scope.
        done, _ = await asyncio.wait(
            (pumping, finishing), timeout=2, return_when=asyncio.FIRST_COMPLETED,
        )
        assert done, "manual engine did not finish"
        for task in done:
            task.result()
        assert finishing.done()
    finally:
        stop_pump.set()
        await pumping
        transport.manual = False
        if transport.pending_ids():
            await transport.release_pending()
        if not finishing.done():
            finishing.cancel()
        await asyncio.gather(finishing, return_exceptions=True)
        await engine.close()




@async_test
async def test_diagnostic_history_is_a_bounded_read_only_ring_and_can_be_cleared():
    transport = InMemoryTransport(history_max_entries=3)
    request = RequestKey("s", "g")
    transport.register_handlers(request, "B", HandlerSet(on_data=lambda _: None))

    for ordinal in range(3):
        await transport.send_data(data(ordinal))

    assert transport.history_capacity == 3
    snapshot = transport.history
    assert isinstance(snapshot, list)
    assert [entry[2] for entry in transport.history] == [
        "delivered:0", "attempt", "delivered:0"
    ]
    assert transport.history_dropped == 3
    snapshot.clear()
    snapshot.append(("local-only", 0, "does-not-touch-ring"))
    assert len(transport.history) == 3

    transport.clear_history()
    assert transport.history == []
    assert transport.history_dropped == 0

    disabled = InMemoryTransport(history_max_entries=0)
    disabled.register_handlers(request, "B", HandlerSet(on_data=lambda _: None))
    await disabled.send_data(data(9))
    assert disabled.history == []
    assert disabled.history_dropped == 2

    for invalid in (-1, True, 1.5):
        with pytest.raises(ValueError):
            InMemoryTransport(history_max_entries=invalid)  # type: ignore[arg-type]


@async_test
async def test_parallel_facets_are_distinct_and_neither_is_inferred_as_predecessor():
    first = data(group="g1", slot="s1")
    second = data(group="g2", slot="s2")
    assert first.event_id == second.event_id
    assert first.delivery_id != second.delivery_id
    assert first.predecessor_delivery_id is None
    assert second.predecessor_delivery_id is None
    received = []
    transport = InMemoryTransport()
    transport.register_handlers(
        first.request, "B", HandlerSet(on_data=lambda event: received.append(event))
    )
    await asyncio.gather(transport.send_data(first), transport.send_data(second))
    assert {item.delivery_id for item in received} == {
        first.delivery_id, second.delivery_id
    }


@async_test
async def test_system_finish_marks_request_terminal_and_late_business_is_rejected():
    event = data()
    transport = InMemoryTransport()
    transport.register_handlers(
        event.request,
        "B",
        HandlerSet(on_data=lambda _: None, on_result=lambda _: None),
    )
    finish = make_system_finish(
        request=event.request,
        sequence=0,
        terminal_status=TerminalStatus.SUCCEEDED,
    )
    await transport.send_result(finish, target_node="B")
    with pytest.raises(LateBusinessMessage):
        await transport.send_data(event)
    await transport.cleanup_request(event.request)
    assert transport.inflight_count(event.request) == 0


@async_test
async def test_frozen_cancel_acks_data_before_final_ack_and_after_cleanup():
    first = data()
    second = data(1)
    received_data = []
    received_results = []
    transport = InMemoryTransport()
    transport.register_handlers(
        first.request,
        "B",
        HandlerSet(
            on_data=received_data.append,
            on_result=received_results.append,
        ),
    )
    transport.begin_closing(first.request)
    transport.mark_terminal_status(
        first.request, TerminalStatus.CANCELLED
    )
    finish = make_system_finish(
        request=first.request,
        sequence=0,
        terminal_status=TerminalStatus.CANCELLED,
        error="user_cancel",
    )

    # Model SYSTEM_FINISH waiting for its remote ACK.  Cancellation is already
    # immutable, but no terminal message identity/tombstone exists yet.  DATA
    # crossing this window must be ACKed without reaching the handler.
    closing_ack = await transport.send_data(first)
    assert closing_ack is None
    assert received_data == []
    assert not transport.handlers.is_terminal(first.request)

    with pytest.raises(ProtocolInvariantError, match="locally fixed outcome"):
        transport.mark_terminal_status(
            first.request, TerminalStatus.SUCCEEDED
        )

    await transport.send_result(finish, target_node="B")

    await transport.cleanup_request(first.request)
    assert (
        transport.handlers._terminal[first.request].terminal_status
        is TerminalStatus.CANCELLED
    )
    terminal_ack = await transport.send_data(second)
    replay_ack = await transport.send_data(second)
    assert terminal_ack is replay_ack is None
    assert received_data == []
    assert received_results == [finish]

    late_result = make_result(
        request=first.request,
        sequence=1,
        kind=ResultKind.WAIT,
        data={"late": True},
    )
    with pytest.raises(LateBusinessMessage):
        await transport.send_result(late_result, target_node="B")
    assert transport.handlers._delivery_flights == {}


@async_test
async def test_local_terminal_status_upgrade_is_immutable_and_acks_data_tail():
    event = data()
    second = data(1)
    received = []
    transport = InMemoryTransport()
    transport.handlers = HandlerRegistry(
    )
    transport.register_handlers(
        event.request,
        event.target_node,
        HandlerSet(on_data=received.append),
    )

    # The explicit terminal-cleanup API may be used after a status-only fence
    # or by small transports without that optional phase.  Once a tombstone has
    # a status, a contradictory cleanup must never rewrite it.
    transport.mark_terminal(
        event.request, terminal_status=TerminalStatus.CANCELLED
    )
    assert (
        transport.handlers._terminal[event.request].terminal_status
        is TerminalStatus.CANCELLED
    )
    with pytest.raises(ProtocolInvariantError, match="status conflicts"):
        transport.mark_terminal(
            event.request, terminal_status=TerminalStatus.FAILED
        )

    ack = await transport.send_data(event)
    second_ack = await transport.send_data(second)
    assert ack is None
    assert second_ack is None
    assert received == []


@async_test
async def test_remote_retirement_rebootstraps_new_in_memory_delivery():
    first = data()
    second = data(1)
    received = []
    bootstrap_calls = []
    transport = InMemoryTransport()
    owner_results = []
    transport.bind_graph(first.request, "rebootstrap-graph")
    transport.register_handlers(
        first.request,
        "__result_owner__",
        HandlerSet(on_result=owner_results.append),
    )

    async def bootstrap(request, node_key, graph_id, _origin):
        bootstrap_calls.append((request, node_key, graph_id))
        transport.bind_graph(request, graph_id)
        transport.register_handlers(
            request,
            node_key,
            HandlerSet(on_data=received.append),
        )

    transport.set_bootstrap(bootstrap)
    await transport.send_data(first)
    assert received == [first]
    assert len(bootstrap_calls) == 1

    # Model GraphCallContext.close(): handlers disappear first, then the
    # process-local transport state retires without making the distributed GC
    # terminal.  The second message has a new id, so only a fresh generation's
    # lazy bootstrap can accept it; exact replay of ``first`` is not enough.
    transport.unregister_handlers(first.request, first.target_node)
    retirement = transport.begin_retiring(first.request)
    await transport.cleanup_remote_request(first.request, retirement)
    # InMemoryTransport is shared by the simulated owner and participant, so
    # its immutable graph binding stays live even though the participant's
    # registration generation has advanced.
    assert (
        transport.handlers.graph_id(first.request)
        == "rebootstrap-graph"
    )
    assert transport.handlers.has_handler(
        first.request,
        "__result_owner__",
        MessageFamily.RESULT,
    )

    await transport.send_data(second)
    assert received == [first, second]
    assert len(bootstrap_calls) == 2


@async_test
async def test_cancelled_remote_retirement_preserves_graph_without_replay():
    event = data()
    received = []
    registry = HandlerRegistry()
    registry.bind_graph(event.request, "cancelled-remote-graph")
    registry.register(
        event.request,
        event.target_node,
        HandlerSet(on_data=received.append),
    )
    registry.mark_terminal_status(
        event.request, TerminalStatus.CANCELLED
    )

    # No business packet has been accepted, hence there is no replay record
    # from which transport dispatch could recover graph identity.  Retirement
    # must copy the still-live binding into the status-only tombstone before it
    # drops handlers/maps, otherwise late cancelled DATA fails graph routing
    # instead of receiving the required idempotent ACK.
    registry.unregister(event.request, event.target_node)
    registry.retire_request(event.request)
    tombstone = registry._terminal[event.request]
    assert tombstone.graph_id == "cancelled-remote-graph"

    result = await registry.dispatch(
        event.request,
        event.target_node,
        MessageFamily.DATA,
        event,
        graph_id="cancelled-remote-graph",
    )
    assert result is None
    assert received == []


@async_test
async def test_cancelled_terminal_acks_data_already_in_lazy_bootstrap():
    event = data()
    entered_bootstrap = asyncio.Event()
    keep_bootstrap_open = asyncio.Event()
    received_data = []
    received_results = []
    transport = InMemoryTransport()
    transport.register_handlers(
        event.request,
        "__result_owner__",
        HandlerSet(on_result=received_results.append),
    )

    async def bootstrap(request, node_key, _graph_id, _origin):
        assert request == event.request
        assert node_key == "B"
        entered_bootstrap.set()
        await keep_bootstrap_open.wait()
        transport.register_handlers(
            request,
            node_key,
            HandlerSet(on_data=received_data.append),
        )

    transport.set_bootstrap(bootstrap)
    pending_data = asyncio.create_task(transport.send_data(event))
    await entered_bootstrap.wait()

    finish = make_system_finish(
        request=event.request,
        sequence=0,
        terminal_status=TerminalStatus.CANCELLED,
        error="user_cancel",
    )
    await transport.send_result(finish, target_node="__result_owner__")

    ack = await pending_data
    assert ack is None
    assert received_data == []
    assert received_results == [finish]
    assert transport.handlers._delivery_flights == {}


@async_test
async def test_cancel_hint_wins_if_published_during_lazy_bootstrap():
    event = data()
    entered_bootstrap = asyncio.Event()
    keep_bootstrap_open = asyncio.Event()
    received = []
    transport = InMemoryTransport()
    transport.register_handlers(
        event.request,
        "__result_owner__",
        HandlerSet(on_result=lambda _: None),
    )

    async def bootstrap(request, node_key, _graph_id, _origin):
        entered_bootstrap.set()
        await keep_bootstrap_open.wait()
        transport.register_handlers(
            request,
            node_key,
            HandlerSet(on_data=received.append),
        )

    transport.set_bootstrap(bootstrap)
    pending = asyncio.create_task(transport.send_data(event))
    await entered_bootstrap.wait()

    # The status-only fence is the cancellation linearization point even
    # before SYSTEM_FINISH installs a full terminal tombstone.
    transport.mark_terminal_status(
        event.request, TerminalStatus.CANCELLED
    )
    keep_bootstrap_open.set()

    ack = await pending
    assert ack is None
    assert received == []
    assert transport.handlers._delivery_flights == {}


@async_test
async def test_participant_retirement_cannot_release_owner_closing_fence():
    event = data()
    received = []
    transport = InMemoryTransport()
    transport.register_handlers(
        event.request,
        event.target_node,
        HandlerSet(on_data=received.append),
    )

    transport.begin_closing(event.request)
    retirement = transport.begin_retiring(event.request)
    await transport.cleanup_remote_request(event.request, retirement)

    with pytest.raises(LateBusinessMessage, match="closing"):
        await transport.send_data(event)
    assert received == []


@async_test
async def test_retirement_leases_reopen_only_after_last_owner_releases():
    event = data()
    received = []
    transport = InMemoryTransport()
    transport.register_handlers(
        event.request,
        event.target_node,
        HandlerSet(on_data=received.append),
    )
    first = transport.begin_retiring(event.request)
    second = transport.begin_retiring(event.request)

    transport.cancel_retiring(event.request, first)
    pending = asyncio.create_task(transport.send_data(event))
    await asyncio.sleep(0.02)
    assert not pending.done()
    assert received == []

    transport.cancel_retiring(event.request, second)
    await asyncio.wait_for(pending, 1)
    assert received == [event]


@async_test
async def test_failed_terminal_still_rejects_late_data():
    event = data()
    transport = InMemoryTransport()
    transport.register_handlers(
        event.request,
        "B",
        HandlerSet(on_data=lambda _: None, on_result=lambda _: None),
    )
    finish = make_system_finish(
        request=event.request,
        sequence=0,
        terminal_status=TerminalStatus.FAILED,
        error="backend_failed",
    )

    await transport.send_result(finish, target_node="B")
    await transport.cleanup_request(event.request)
    with pytest.raises(LateBusinessMessage):
        await transport.send_data(event)
    assert transport.handlers._delivery_flights == {}


@async_test
async def test_system_finish_response_loss_retry_is_exact_and_does_not_reinvoke_handler():
    event = data()
    finish = make_system_finish(
        request=event.request,
        sequence=0,
        terminal_status=TerminalStatus.SUCCEEDED,
    )
    accepted = []
    transport = InMemoryTransport(
        fault_plan=FaultPlan(duplicate_deliveries={finish.message_id: 1})
    )
    transport.register_handlers(
        event.request,
        "B",
        HandlerSet(on_result=lambda message: accepted.append(message.message_id)),
    )

    with pytest.raises(Exception, match="terminal"):
        await transport.send_result(finish, target_node="B")
    assert accepted == [finish.message_id]
    await transport.cleanup_request(event.request)

    with pytest.raises(Exception, match="terminal"):
        await transport.send_result(finish, target_node="B")
    assert accepted == [finish.message_id]

    conflict = make_system_finish(
        request=event.request,
        sequence=1,
        terminal_status=TerminalStatus.SUCCEEDED,
    )
    with pytest.raises(Exception, match="conflict"):
        await transport.send_result(conflict, target_node="B")
    late = make_result(
        request=event.request,
        sequence=1,
        kind=ResultKind.WAIT,
        data={"late": True},
    )
    with pytest.raises(LateBusinessMessage):
        await transport.send_result(late, target_node="B")










def test_handler_runs_on_owner_loop_across_threads_without_polling():
    request = RequestKey("s", "g")
    event = data()
    ready = threading.Event()
    holder = {}

    def loop_thread():
        loop = asyncio.new_event_loop()
        holder["loop"] = loop
        asyncio.set_event_loop(loop)
        ready.set()
        loop.run_forever()
        loop.close()

    thread = threading.Thread(target=loop_thread)
    thread.start()
    assert ready.wait(1)
    owner = holder["loop"]
    seen = []
    transport = InMemoryTransport()

    async def receive(_):
        seen.append(asyncio.get_running_loop())

    transport.register_handlers(
        request, "B", HandlerSet(on_data=receive), loop=owner
    )
    try:
        asyncio.run(transport.send_data(event))
        assert seen == [owner]
    finally:
        owner.call_soon_threadsafe(owner.stop)
        thread.join(timeout=2)
    assert not thread.is_alive()


@async_test
async def test_registration_rollback_cannot_consume_a_sibling_retirement_lease():
    transport = InMemoryTransport()
    request = RequestKey("shared", "two-retirements")
    generation = transport.bind_graph(request, "graph")
    first = transport.begin_retiring(request)
    second = transport.begin_retiring(request)

    assert not transport.rollback_request_registration(
        request, "graph", generation, first
    )
    assert transport.handlers.graph_id(request) == "graph"
    pending = asyncio.create_task(transport.send_data(replace(data(), request=request)))
    await asyncio.sleep(0.02)
    assert not pending.done()

    await asyncio.wait_for(transport.cleanup_remote_request(request, first), 1)
    assert not pending.done()
    assert transport.rollback_request_registration(
        request, "graph", generation, second
    )
    assert transport.handlers.graph_id(request) is None
    with pytest.raises(Exception, match="handler|graph|bootstrap"):
        await asyncio.wait_for(pending, 1)
