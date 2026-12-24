"""Cancellation discovered by an activation must not join its own supervisor."""

import asyncio
from dataclasses import replace

import pytest

from omni_flow.control_flow.tests.test_execution_remote_bootstrap import retirement_data
from omni_flow.control_flow.tests.test_execution_engine import ROOT, dep, iface, make_plan, n
from omni_flow.control_flow.execution import ControlFlowEngine
from omni_flow.control_flow.protocol import RequestKey, TerminalStatus
from omni_flow.control_flow.runtime.activity import WorkLedger
from omni_flow.control_flow.transport import InMemoryTransport, HandlerSet

async def queued_cancel(with_sibling):
    worker = n('ordered')
    plan = make_plan(
        iface('ordered', [dep(ROOT, 'request', 'request')], slb=True),
        iface('sibling', [dep(ROOT, 'request', 'request')]),
    )
    entered, release = asyncio.Event(), asyncio.Event()
    sibling_entered, sibling_cancelled = asyncio.Event(), asyncio.Event()
    cancelled = False
    calls = []
    async def consume(value):
        calls.append(value)
        entered.set()
        await release.wait()

    async def sibling(_):
        sibling_entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            sibling_cancelled.set()

    transport = InMemoryTransport()
    engine = ControlFlowEngine(plan, {worker: consume, n('sibling'): sibling}, transport=transport,
        graph_id='graph-v1', local_role='worker', cancel_probe_fn=lambda _: cancelled)
    request = RequestKey('cancel-probe', 'queued-activation')
    transport.bind_graph(request, 'graph-v1')
    ledger = WorkLedger('source')
    transport.register_handlers(request, '__work_owner__', HandlerSet(
        on_work=lambda batch: ledger.apply(
            batch.message_id, opened=batch.opened, closed=batch.closed)))
    context = await engine.attach_remote_graph_call(request, worker, 'graph-v1')
    group = plan.group_plan(worker, 'input_0')
    slot = group.slots[0]
    first = retirement_data(request, worker, source_node=slot.source_node,
        group_id=group.port.group_id, slot_id=slot.slot_id)
    second = retirement_data(request, worker, ordinal=1, source_node=slot.source_node,
        group_id=group.port.group_id, slot_id=slot.slot_id)
    second = replace(second, order_lane_id=first.order_lane_id,
        predecessor_delivery_id=first.delivery_id)
    ledger.apply('ordered-inputs', opened=(first.message_id, second.message_id))
    await transport.send_data(first, work_id=first.message_id)
    await entered.wait()
    await transport.send_data(second, work_id=second.message_id)
    if with_sibling:
        sibling_group = plan.group_plan(n('sibling'), 'input_0')
        sibling_slot = sibling_group.slots[0]
        event = retirement_data(request, n('sibling'), ordinal=2,
            source_node=sibling_slot.source_node,
            group_id=sibling_group.port.group_id, slot_id=sibling_slot.slot_id)
        ledger.apply('sibling-input', opened=(event.message_id,))
        await transport.send_data(event, work_id=event.message_id)
        await sibling_entered.wait()
    assert len(calls) == 1
    ledger.apply('source-complete', closed=('source',))
    cancelled = True
    release.set()
    _, pending = await asyncio.wait(list(context._tasks), timeout=1)
    assert not pending, 'activation completing an SLB predecessor deadlocked on its own cancel fence'
    assert len(calls) == 1
    assert not context._activation_parents
    assert sibling_cancelled.is_set() == with_sibling
    assert context.lifecycle.activity.terminal is TerminalStatus.CANCELLED
    await asyncio.wait_for(ledger.wait_idle(), 1.0)
    await engine.close_graph_call(request)
    await engine.shutdown()


@pytest.mark.parametrize('with_sibling', [False, True])
def test_remote_cancel_probe_during_sequential_completion_does_not_join_its_supervisor(with_sibling):
    # On regression, asyncio.run's shutdown would join the same deadlocked
    # tasks and hide the bounded assertion failure behind an endless teardown.
    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(asyncio.wait_for(queued_cancel(with_sibling), 3.0))
    finally:
        loop.close()
