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


@pytest.mark.parametrize("failed", [False, True])
def test_result_waiters_only_complete_on_terminal_commit(failed):
    async def scenario():
        stream = ResultStream(RequestKey("s", "terminal"))
        waiters = [asyncio.create_task(stream.wait_finished()) for _ in range(2)]
        await asyncio.sleep(0)
        for index in range(10):
            stream.emit(ResultKind.WAIT, {"value": index})
        stream.begin_closing()
        if not failed:
            terminal = stream.reserve_finish(TerminalStatus.SUCCEEDED)
        await asyncio.sleep(0)
        assert all(not task.done() for task in waiters)
        waiters[0].cancel()
        await asyncio.gather(waiters[0], return_exceptions=True)
        if failed:
            from omni_flow.control_flow.protocol import make_result
            terminal = make_result(
                request=stream.request, sequence=10, kind=ResultKind.ERROR,
                data={}, error="failure",
            )
            stream.commit_terminal_error(terminal)
        else:
            stream.commit_finish(terminal)
        results = await asyncio.wait_for(waiters[1], 0.2)
        assert len(results) == 11
        assert [item.data["value"] for item in results[:-1]] == list(range(10))
        assert results[-1].kind is (ResultKind.ERROR if failed else ResultKind.SYSTEM_FINISH)
        assert await asyncio.wait_for(stream.wait_finished(), 0.2) == results

    asyncio.run(scenario())


def test_result_change_waiters_keep_independent_read_positions():
    async def scenario():
        stream = ResultStream(RequestKey("s", "stream"))
        first = asyncio.create_task(stream.wait_for_change(0))
        second = asyncio.create_task(stream.wait_for_change(1))
        await asyncio.sleep(0)
        stream.emit(ResultKind.WAIT, {"value": 0})
        await asyncio.wait_for(first, 0.2)
        assert not second.done()
        await asyncio.wait_for(stream.wait_for_change(0), 0.2)
        stream.emit(ResultKind.WAIT, {"value": 1})
        await asyncio.wait_for(second, 0.2)
        terminal = asyncio.create_task(stream.wait_for_change(2))
        await asyncio.sleep(0)
        assert not terminal.done()
        stream.finish(TerminalStatus.SUCCEEDED)
        await asyncio.wait_for(terminal, 0.2)

    asyncio.run(scenario())


def test_activity_without_waiters_needs_no_notification_event():
    async def scenario():
        activity = ActivityLedger()
        activity.acquire("activation")
        activity.close_source()
        activity.release("activation")
        await activity.wait_idle()
        assert activity._idle_event is None

    asyncio.run(scenario())


def test_activity_first_waiter_cancellation_allows_later_waiters():
    async def scenario():
        activity = ActivityLedger()
        first = asyncio.create_task(activity.wait_idle())
        await asyncio.sleep(0)
        assert activity._idle_event is not None
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        activity.acquire("activation")
        activity.close_source()
        second = asyncio.create_task(activity.wait_idle())
        await asyncio.sleep(0)
        assert not second.done()
        activity.release("activation")
        await asyncio.wait_for(second, 0.2)
        activity.acquire("delivery")
        third = asyncio.create_task(activity.wait_idle())
        await asyncio.sleep(0)
        assert not third.done()
        activity.release("delivery")
        await asyncio.wait_for(third, 0.2)

    asyncio.run(scenario())


def test_activity_waiters_recheck_idle_after_new_admission():
    async def scenario():
        activity = ActivityLedger()
        activity.acquire("activation")
        activity.close_source()
        waiters = [asyncio.create_task(activity.wait_idle()) for _ in range(2)]
        await asyncio.sleep(0)
        activity.release("activation")
        activity.acquire("delivery")
        await asyncio.sleep(0)
        assert all(not waiter.done() for waiter in waiters)
        waiters[0].cancel()
        await asyncio.gather(waiters[0], return_exceptions=True)
        activity.release("delivery")
        await asyncio.wait_for(waiters[1], 0.2)
        await asyncio.wait_for(activity.wait_idle(), 0.2)

    asyncio.run(scenario())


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


def test_graph_lifecycle_creates_results_only_when_needed():
    async def scenario():
        lifecycle = GraphLifecycle(RequestKey("s", "remote"))
        lifecycle.activity.acquire("activation")
        lifecycle.activity.release("activation")
        lifecycle.close_source()
        await lifecycle.wait_ready()
        assert "results" not in vars(lifecycle)
        stream = lifecycle.results
        assert lifecycle.results is stream
        settled = await lifecycle.wait_settled()
        assert stream.results == (settled.terminal_result,)
        other = GraphLifecycle(RequestKey("s", "other"))
        assert other.results is not stream
        replacement = ResultStream(other.request)
        other.results = replacement
        assert other.results is replacement

    asyncio.run(scenario())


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


def test_lease_discard_preserves_interleaved_requests_and_reusable_ids():
    registry = LeaseRegistry()
    requests = [RequestKey("session", name) for name in ("first", "other")]
    seals = []
    for request in requests:
        root = make_lease_id(request, "scope", "occ", "slot", "root")
        child = root + "-child"
        parent_seal = make_lease_seal(
            request=request, scope_id="scope", occurrence_key="occ", slot_id="slot",
            lease_id=root, child_ids=(child,), outcome=LeaseOutcome.SUCCESS,
        )
        child_seal = make_lease_seal(
            request=request, scope_id="scope", occurrence_key="occ", slot_id="slot",
            lease_id=child, child_ids=(), outcome=LeaseOutcome.SUCCESS,
        )
        seals.append((parent_seal, child_seal))
        # Child may be declared before its own seal arrives.
        registry.seal(parent_seal)
    assert registry.discard_request(requests[0]) == 2
    assert registry.discard_request(requests[0]) == 0
    registry.seal(seals[1][1])
    assert registry.scope_slot_resolved("scope", "occ", "slot", requests[1])
    # Reusing the discarded identities must not observe stale roots/children.
    registry.seal(seals[0][1])
    assert not registry.scope_slot_resolved("scope", "occ", "slot", requests[0])
    registry.seal(seals[0][0])
    assert registry.scope_slot_resolved("scope", "occ", "slot", requests[0])
    assert registry.discard_request(requests[1]) == 2
    assert registry.discard_request(requests[0]) == 2
    assert registry.unresolved() == ()


def test_order_barrier_request_cleanup_preserves_other_requests_without_scan():
    barrier = OrderBarrier()
    requests = [RequestKey("barrier", "a"), RequestKey("barrier", "b")]
    for request in requests:
        barrier.register(request=request, node_key="node", lane_id="lane",
                         order_event_id="order", group_id="group", delivery_id="delivery")

    class NoScan(dict):
        def __iter__(self):
            raise AssertionError("barrier cleanup scanned unrelated requests")

    barrier._records = NoScan(barrier._records)
    assert barrier.discard_request(requests[0]) == 1
    assert barrier.discard_request(requests[0]) == 0
    assert len(barrier) == 1
    result, _ = barrier.settle_group(
        request=requests[1], node_key="node", lane_id="lane", order_event_id="order",
        group_id="group", outcome=ActivationOutcome.DONE,
    )
    assert result is not None
    assert not barrier._records
