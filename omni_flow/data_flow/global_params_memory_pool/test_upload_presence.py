"""Contracts for the threadless typed upload-presence registry."""

import threading
import time

import pytest

from omni_flow.data_flow.global_params_memory_pool.transfer_scheduler import (
    TransferKey,
    TransferKind,
    TransferReason,
    TransferScheduler,
    TransferTask,
)
from omni_flow.data_flow.global_params_memory_pool.upload_presence import (
    PageKey,
    UploadCompletionOrderError,
    UploadOutcome,
    UploadOutcomeStatus,
    UploadPresenceRegistry,
    UploadPresenceState,
    UploadRegistryClosed,
    UploadWaiterDetached,
    UploadWaiterTimeout,
)


def _task(
    page_id,
    execute,
    *,
    reason=TransferReason.PRELOAD,
    lane="test-upload-presence",
):
    return TransferTask(
        key=TransferKey(
            page_id=page_id,
            src_tier="lower",
            dst_tier="l1",
            resource_lane=lane,
            namespace="test",
            name="kv",
        ),
        kind=TransferKind.UPLOAD,
        reason=reason,
        execute=execute,
        deduplicate=False,
    )


def test_page_key_normalizes_destination_components_and_schema_identity() -> None:
    first = PageKey(
        "kv", 7,
        destination_tier=" L1 ",
        layout_id="layout-a",
        layout_epoch=3,
        components=("v", "k", "v"),
    )
    second = PageKey(
        "kv", 7,
        destination_tier="l1",
        layout_id="layout-a",
        layout_epoch=3,
        components=("k", "v"),
    )

    assert first == second
    assert hash(first) == hash(second)
    assert first.components == ("k", "v")
    assert first != PageKey("kv", 7, layout_id="layout-b", layout_epoch=3)
    assert first != PageKey("kv", 7, layout_id="layout-a", layout_epoch=4)


@pytest.mark.parametrize(
    "outcome",
    [
        lambda key: UploadOutcome.ready_outcome(
            key, 3, valid_locations={0, 2}),
        UploadOutcome.known_miss,
        UploadOutcome.failed_safe,
        UploadOutcome.unknown_quarantined,
        UploadOutcome.stale_schema,
    ],
)
def test_all_required_terminal_outcomes_are_typed(outcome) -> None:
    key = PageKey("kv", 1)
    result = outcome(key)

    assert isinstance(result.status, UploadOutcomeStatus)
    assert result.key == key
    if result.ready:
        assert result.slot_id == 3
        assert result.valid_locations == frozenset({0, 2})
    else:
        assert result.slot_id is None


def test_concurrent_claims_create_one_owner_without_execution_resources() -> None:
    registry = UploadPresenceRegistry()
    key = PageKey("kv", 10)
    barrier = threading.Barrier(16)
    tickets = []
    tickets_lock = threading.Lock()

    def claim(index: int) -> None:
        barrier.wait(timeout=2)
        ticket = registry.claim(
            key,
            reason=(
                TransferReason.DEMAND
                if index % 2 else TransferReason.PRELOAD
            ),
            required_locations={index % 4},
        )
        with tickets_lock:
            tickets.append(ticket)

    threads = [threading.Thread(target=claim, args=(index,)) for index in range(16)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=2)

    assert all(not thread.is_alive() for thread in threads)
    assert len(tickets) == 16
    owners = [ticket for ticket in tickets if ticket.is_owner]
    assert len(owners) == 1
    assert len({id(ticket.flight) for ticket in tickets}) == 1
    flight = owners[0].flight
    assert flight is not None
    assert flight.waiter_count == 16
    assert flight.desired_reason is TransferReason.DEMAND
    assert flight.required_locations == frozenset(range(4))
    assert not hasattr(registry, "_workers")
    assert not hasattr(registry, "_queue")

    outcome = UploadOutcome.ready_outcome(
        key, 4, valid_locations=range(4),
    )
    registry.publish_terminal(owners[0], outcome)
    assert all(ticket.wait(timeout=1) is outcome for ticket in tickets)


def test_bound_preload_future_is_promoted_when_demand_joins() -> None:
    lane = "presence-promotion"
    scheduler = TransferScheduler(worker_counts={lane: 1})
    registry = UploadPresenceRegistry()
    blocker_started = threading.Event()
    release_blocker = threading.Event()
    order = []

    def blocker():
        blocker_started.set()
        assert release_blocker.wait(timeout=2)

    blocker_future = scheduler.submit(_task(
        "blocker", blocker, reason=TransferReason.DEMAND, lane=lane,
    ))
    assert blocker_started.wait(timeout=2)

    key_a = PageKey("kv", 11)
    preload_owner = registry.claim(key_a, reason=TransferReason.PRELOAD)
    future_a = scheduler.submit(_task(
        "a", lambda: order.append("a"), lane=lane,
    ))
    registry.bind_physical_future(preload_owner, future_a)
    future_b = scheduler.submit(_task(
        "b", lambda: order.append("b"), lane=lane,
    ))
    demand_waiter = registry.claim(key_a, reason=TransferReason.DEMAND)

    try:
        assert preload_owner.flight is demand_waiter.flight
        assert preload_owner.flight is not None
        assert preload_owner.flight.desired_reason is TransferReason.DEMAND
        release_blocker.set()
        blocker_future.result(timeout=2)
        future_a.result(timeout=2)
        future_b.result(timeout=2)
        outcome = UploadOutcome.ready_outcome(key_a, 6)
        registry.publish_terminal(preload_owner, outcome)
        assert demand_waiter.wait(timeout=1) is outcome
        assert preload_owner.wait(timeout=1) is outcome
    finally:
        release_blocker.set()
        scheduler.shutdown(wait=True)

    assert order == ["a", "b"]


def test_demand_that_joins_before_bind_promotes_future_at_bind() -> None:
    lane = "presence-promote-on-bind"
    scheduler = TransferScheduler(worker_counts={lane: 1})
    registry = UploadPresenceRegistry()
    blocker_started = threading.Event()
    release_blocker = threading.Event()
    order = []

    blocker_future = scheduler.submit(_task(
        "blocker",
        lambda: (
            blocker_started.set(),
            release_blocker.wait(timeout=2),
        ),
        reason=TransferReason.DEMAND,
        lane=lane,
    ))
    assert blocker_started.wait(timeout=2)
    key = PageKey("kv", 12)
    owner = registry.claim(key, reason=TransferReason.PRELOAD)
    registry.claim(key, reason=TransferReason.DEMAND)
    future_b = scheduler.submit(_task(
        "b", lambda: order.append("b"), lane=lane,
    ))
    future_a = scheduler.submit(_task(
        "a", lambda: order.append("a"), lane=lane,
    ))
    registry.bind_physical_future(owner, future_a)

    try:
        release_blocker.set()
        blocker_future.result(timeout=2)
        future_a.result(timeout=2)
        future_b.result(timeout=2)
    finally:
        release_blocker.set()
        scheduler.shutdown(wait=True)

    assert order == ["a", "b"]


def test_waiter_deadline_detaches_without_finishing_shared_flight() -> None:
    registry = UploadPresenceRegistry()
    key = PageKey("kv", 20)
    owner = registry.claim(key, reason=TransferReason.PRELOAD)
    demand = registry.claim(
        key,
        reason=TransferReason.DEMAND,
        deadline=time.monotonic() + 0.02,
    )

    with pytest.raises(UploadWaiterTimeout):
        demand.wait()
    assert demand.detached()
    assert owner.flight is not None
    assert owner.flight.state is UploadPresenceState.OPEN
    assert owner.flight.waiter_count == 1
    assert registry.get_flight(key) is owner.flight

    outcome = UploadOutcome.known_miss(key)
    registry.publish_terminal(owner, outcome)
    assert owner.wait(timeout=1) is outcome
    with pytest.raises(UploadWaiterTimeout):
        demand.wait()


def test_detach_never_cancels_bound_running_transfer_future() -> None:
    lane = "presence-running-detach"
    scheduler = TransferScheduler(worker_counts={lane: 1})
    registry = UploadPresenceRegistry()
    copy_started = threading.Event()
    release_copy = threading.Event()

    def copy():
        copy_started.set()
        assert release_copy.wait(timeout=2)

    key = PageKey("kv", 21)
    owner = registry.claim(key, reason=TransferReason.DEMAND)
    future = scheduler.submit(_task(
        key.page_id, copy, reason=TransferReason.DEMAND, lane=lane,
    ))
    registry.bind_physical_future(owner, future)
    assert copy_started.wait(timeout=2)
    assert owner.detach("request cancelled")
    assert future.running()
    assert not future.cancelled()

    try:
        release_copy.set()
        future.result(timeout=2)
        registry.publish_terminal(
            owner, UploadOutcome.ready_outcome(key, 7),
        )
    finally:
        release_copy.set()
        scheduler.shutdown(wait=True)

    with pytest.raises(UploadWaiterDetached):
        owner.wait()


def test_terminal_publication_rejects_running_physical_future() -> None:
    lane = "presence-completion-order"
    scheduler = TransferScheduler(worker_counts={lane: 1})
    registry = UploadPresenceRegistry()
    copy_started = threading.Event()
    release_copy = threading.Event()
    key = PageKey("kv", 22)
    owner = registry.claim(key, reason=TransferReason.DEMAND)

    def copy():
        copy_started.set()
        assert release_copy.wait(timeout=2)

    future = scheduler.submit(_task(
        key.page_id, copy, reason=TransferReason.DEMAND, lane=lane,
    ))
    registry.bind_physical_future(owner, future)
    assert copy_started.wait(timeout=2)
    outcome = UploadOutcome.ready_outcome(key, 8)

    try:
        with pytest.raises(UploadCompletionOrderError):
            registry.publish_terminal(owner, outcome)
        assert not owner.done()
        assert registry.get_flight(key) is owner.flight

        release_copy.set()
        future.result(timeout=2)
        # In production the caller commits/rolls back/quarantines here, before
        # making the logical terminal result visible.
        registry.publish_terminal(owner, outcome)
        assert owner.wait(timeout=1) is outcome
    finally:
        release_copy.set()
        scheduler.shutdown(wait=True)


def test_only_owner_can_publish_matching_terminal_once() -> None:
    registry = UploadPresenceRegistry()
    key = PageKey("kv", 23)
    owner = registry.claim(key, reason=TransferReason.PRELOAD)
    waiter = registry.claim(key, reason=TransferReason.DEMAND)

    with pytest.raises(PermissionError):
        registry.publish_terminal(waiter, UploadOutcome.known_miss(key))
    with pytest.raises(ValueError):
        registry.publish_terminal(
            owner, UploadOutcome.known_miss(PageKey("kv", 24)),
        )

    outcome = UploadOutcome.failed_safe(
        key, RuntimeError("copy rejected before launch"),
    )
    registry.publish_terminal(owner, outcome)
    assert waiter.wait(timeout=1) is outcome
    with pytest.raises(UploadCompletionOrderError):
        registry.publish_terminal(owner, outcome)


def test_close_starts_no_thread_and_does_not_fabricate_owner_outcome() -> None:
    before = {thread.ident for thread in threading.enumerate()}
    registry = UploadPresenceRegistry()
    after = {thread.ident for thread in threading.enumerate()}
    assert after == before

    key = PageKey("kv", 30)
    owner = registry.claim(key, reason=TransferReason.PRELOAD)
    registry.close()
    with pytest.raises(UploadRegistryClosed):
        registry.claim(PageKey("kv", 31), reason=TransferReason.DEMAND)

    assert not owner.done()
    outcome = UploadOutcome.unknown_quarantined(key)
    registry.publish_terminal(owner, outcome)
    assert owner.wait(timeout=1).status is UploadOutcomeStatus.UNKNOWN_QUARANTINED


def test_different_layout_epochs_never_join() -> None:
    registry = UploadPresenceRegistry()
    old = registry.claim(
        PageKey("kv", 40, layout_epoch=1),
        reason=TransferReason.PRELOAD,
    )
    new = registry.claim(
        PageKey("kv", 40, layout_epoch=2),
        reason=TransferReason.DEMAND,
    )

    assert old.is_owner
    assert new.is_owner
    assert old.flight is not new.flight
