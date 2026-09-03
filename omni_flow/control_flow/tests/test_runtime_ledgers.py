from __future__ import annotations

import asyncio

import pytest

from omni_flow.control_flow.protocol import (
    ActivationOutcome,
    LeaseOutcome,
    ProtocolInvariantError,
    RequestKey,
    make_lease_id,
    make_lease_seal,
)
import omni_flow.control_flow.runtime.leases as leases_module
from omni_flow.control_flow.runtime import (
    ActivityLedger,
    GraphLifecycle,
    LeaseRegistry,
    LeaseState,
    Milestone,
    OrderBarrier,
    PredecessorLedger,
    ResultStream,
    RuntimeInvariantError,
)
from omni_flow.control_flow.protocol import ResultKind, TerminalStatus


def test_predecessor_chain_releases_only_explicit_stage_and_parallel_facets():
    ledger = PredecessorLedger[str]()
    assert not ledger.admit(
        delivery_id="d1",
        predecessor_delivery_id="d0",
        required=Milestone.CONTRIBUTION_COMMITTED,
        value="one",
    )
    assert not ledger.admit(
        delivery_id="d2",
        predecessor_delivery_id="d0",
        required=Milestone.CONTRIBUTION_COMMITTED,
        value="two",
    )
    assert ledger.mark("d0", Milestone.OBSERVED) == []
    assert ledger.mark("d0", Milestone.CONTRIBUTION_COMMITTED) == ["one", "two"]


def test_logical_order_barrier_waits_for_all_parallel_sink_groups():
    request = RequestKey("session", "logical-order")
    barrier = OrderBarrier()
    for group, delivery in (("input_0", "d0"), ("input_1", "d1")):
        barrier.register(
            request=request,
            node_key="worker.interface.sink",
            lane_id="PREFIX::root->worker.interface.sink",
            order_event_id="root-event-0",
            group_id=group,
            delivery_id=delivery,
            expected_groups=("input_0", "input_1"),
        )
    settlement, released = barrier.settle_group(
        request=request,
        node_key="worker.interface.sink",
        lane_id="PREFIX::root->worker.interface.sink",
        order_event_id="root-event-0",
        group_id="input_0",
        outcome=ActivationOutcome.DONE,
    )
    assert settlement is None and released == ()
    settlement, released = barrier.settle_group(
        request=request,
        node_key="worker.interface.sink",
        lane_id="PREFIX::root->worker.interface.sink",
        order_event_id="root-event-0",
        group_id="input_1",
        outcome=ActivationOutcome.SKIPPED,
    )
    assert settlement is not None
    assert settlement.order_event_id == "root-event-0"
    assert set(released) == {"d0", "d1"}
    assert len(barrier) == 0


def test_skipped_logical_order_event_releases_explicit_successor():
    request = RequestKey("session", "skip-release")
    barrier = OrderBarrier()
    gate = PredecessorLedger[str]()
    assert not gate.admit(
        delivery_id="next-activation",
        predecessor_delivery_id="root-event-0",
        required=Milestone.ACTIVATION_SETTLED,
        value="next",
    )
    barrier.register(
        request=request,
        node_key="worker.interface.sink",
        lane_id="PREFIX::root->worker.interface.sink",
        order_event_id="root-event-0",
        group_id="input_0",
        delivery_id="root-event-0",
        expected_groups=("input_0",),
    )
    settlement, released = barrier.settle_group(
        request=request,
        node_key="worker.interface.sink",
        lane_id="PREFIX::root->worker.interface.sink",
        order_event_id="root-event-0",
        group_id="input_0",
        outcome=ActivationOutcome.SKIPPED,
    )
    assert settlement is not None
    assert released == ("root-event-0",)
    assert gate.mark(released[0], Milestone.ACTIVATION_SETTLED) == ["next"]


def test_closing_predecessor_scope_with_unknown_id_is_a_protocol_error():
    ledger = PredecessorLedger[str]()
    ledger.admit(
        delivery_id="next",
        predecessor_delivery_id="never-declared",
        required=Milestone.CONTRIBUTION_COMMITTED,
        value="blocked",
    )
    with pytest.raises(RuntimeInvariantError, match="never-declared"):
        ledger.close()


def test_self_contained_lease_seal_resolves_for_both_arrival_orders():
    request = RequestKey("session", "gc")
    registry = LeaseRegistry()
    parent = make_lease_seal(
        request=request,
        scope_id="scope",
        occurrence_key="occ",
        slot_id="left",
        lease_id="parent",
        child_ids=("child",),
        outcome=LeaseOutcome.SUCCESS,
    )
    child = make_lease_seal(
        request=request,
        scope_id="scope",
        occurrence_key="occ",
        slot_id="left",
        lease_id="child",
        child_ids=(),
        outcome=LeaseOutcome.SUCCESS,
    )
    registry.seal(parent)
    assert registry.state("parent") is LeaseState.SEALED
    registry.seal(child)
    assert registry.state("parent") is LeaseState.RESOLVED
    # Exact retry remains idempotent.
    registry.seal(parent)
    assert registry.state("parent") is LeaseState.RESOLVED

    reverse = LeaseRegistry()
    reverse.seal(child)
    reverse.seal(parent)
    assert reverse.state("parent") is LeaseState.RESOLVED


def test_lease_scope_slot_index_avoids_read_path_id_derivation(monkeypatch):
    request = RequestKey("session", "indexed-root")
    registry = LeaseRegistry()
    root_id = make_lease_id(request, "scope", "occ", "slot", "root")
    registry.seal(make_lease_seal(
        request=request,
        scope_id="scope",
        occurrence_key="occ",
        slot_id="slot",
        lease_id=root_id,
        child_ids=(),
        outcome=LeaseOutcome.SUCCESS,
    ))

    calls = 0
    original = leases_module.make_lease_id

    def counted(*parts):
        nonlocal calls
        calls += 1
        return original(*parts)

    monkeypatch.setattr(leases_module, "make_lease_id", counted)
    assert registry.scope_slot_resolved("scope", "occ", "slot", request)
    assert registry.scope_slot_resolved("scope", "occ", "slot")
    assert calls == 0
    assert registry.discard_request(request) == 1
    assert not registry.scope_slot_resolved("scope", "occ", "slot", request)


def test_self_contained_seal_rejects_conflicting_child_set():
    request = RequestKey("session", "sealed-children")
    registry = LeaseRegistry()
    parent_seal = make_lease_seal(
        request=request,
        scope_id="scope",
        occurrence_key="occ",
        slot_id="slot",
        lease_id="parent",
        child_ids=("child",),
        outcome=LeaseOutcome.SUCCESS,
    )

    registry.seal(parent_seal)
    registry.seal(parent_seal)

    registry.seal(make_lease_seal(
        request=request,
        scope_id="scope",
        occurrence_key="occ",
        slot_id="slot",
        lease_id="child",
        child_ids=(),
        outcome=LeaseOutcome.SUCCESS,
    ))
    assert registry.state("parent") is LeaseState.RESOLVED

    with pytest.raises(ProtocolInvariantError, match="conflicting seal"):
        registry.seal(make_lease_seal(
            request=request,
            scope_id="scope",
            occurrence_key="occ",
            slot_id="slot",
            lease_id="parent",
            child_ids=("child", "late-child"),
            outcome=LeaseOutcome.SUCCESS,
        ))


def test_activity_and_result_completion_are_event_driven_and_finish_is_unique_last():
    asyncio.run(_activity_and_result_completion())


async def _activity_and_result_completion():
    activity = ActivityLedger()
    activity.acquire("activation")
    activity.close_source()
    waiter = asyncio.create_task(activity.wait_idle())
    await asyncio.sleep(0)
    assert not waiter.done()
    activity.release("activation")
    await asyncio.wait_for(waiter, 0.2)

    stream = ResultStream(RequestKey("s", "g"))
    stream.emit(ResultKind.WAIT, {"value": 1})
    first_finish = stream.finish(TerminalStatus.SUCCEEDED)
    assert stream.finish(TerminalStatus.SUCCEEDED) is first_finish
    assert stream.results[-1].kind is ResultKind.SYSTEM_FINISH
    assert sum(result.kind is ResultKind.SYSTEM_FINISH for result in stream.results) == 1


def test_graph_lifecycle_failure_ends_with_error_without_system_finish():
    async def scenario():
        lifecycle = GraphLifecycle(RequestKey("s", "failed"))
        lifecycle.fail("boom")
        lifecycle.close_source()
        settled = await asyncio.wait_for(lifecycle.wait_settled(), 0.2)
        assert settled.terminal_status is TerminalStatus.FAILED
        assert [item.kind for item in lifecycle.results.results] == [
            ResultKind.ERROR,
        ]
        assert lifecycle.results.results[0].error == "boom"
        assert not any(
            item.kind is ResultKind.SYSTEM_FINISH
            for item in lifecycle.results.results
        )
        assert await lifecycle.wait_settled() is settled

    asyncio.run(scenario())
