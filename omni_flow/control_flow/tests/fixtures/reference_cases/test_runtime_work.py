"""Causal work accounting must not depend on synchronous delivery trees."""

import asyncio
from itertools import permutations

import pytest

from omni_flow.control_flow.runtime.activity import (
    WorkLedger,
    WorkLedgerCapacityError,
    WorkLedgerInvariantError,
)


def _state(ledger):
    return (
        ledger._opened.copy(), ledger._closed.copy(),
        ledger._pending.copy(), ledger._unknown_closed.copy(),
        ledger._records.copy(), ledger._idle_event.is_set(),
    )


def test_root_protects_initial_idle_and_atomic_handoff():
    ledger = WorkLedger("root")
    assert not ledger.idle
    ledger.apply("source-done", opened=("vision", "audio"), closed=("root",))
    assert ledger.root_closed
    assert ledger._pending == {"vision", "audio"}
    ledger.apply("vision-done", closed=("vision",))
    assert not ledger.idle
    ledger.apply("audio-done", closed=("audio",))
    assert ledger.idle


def test_unknown_completion_blocks_idle_until_registered():
    ledger = WorkLedger("root")
    ledger.apply("remote-done", closed=("remote",))
    ledger.apply("root-close", closed=(ledger.root_work_id,))
    assert not ledger.idle
    assert ledger._unknown_closed == {"remote"}
    ledger.apply("remote-spawn", opened=("remote",))
    assert ledger.idle


def test_all_cross_peer_completion_orders_preserve_causal_barrier():
    records = (
        ("root-to-a", ("a",), ("root",)),
        ("a-to-b", ("b",), ("a",)),
        ("b-done", (), ("b",)),
    )
    for order in permutations(records):
        ledger = WorkLedger("root")
        for index, record in enumerate(order):
            ledger.apply(*record)
            assert ledger.idle is (index == len(records) - 1)


def test_replays_and_reregistered_settled_work_do_not_resurrect():
    ledger = WorkLedger("root")
    assert ledger.apply("handoff", ("a", "a"), ("root",))
    assert not ledger.apply("handoff", ("a",), ("root", "root"))
    ledger.apply("done", closed=("a",))
    ledger.apply("duplicate-spawn", opened=("a",))
    assert ledger.idle
    with pytest.raises(WorkLedgerInvariantError):
        ledger.apply("handoff", ("b",), ("root",))
    assert ledger.idle


def test_join_and_reentrant_peer_work_has_no_parent_completion_wait():
    ledger = WorkLedger("root")
    ledger.apply("source", ("peer-a-input", "peer-b-input"), ("root",))
    ledger.apply("join-a", ("join-activation",), ("peer-a-input",))
    ledger.apply("join-b", ("join-activation",), ("peer-b-input",))
    assert ledger._pending == {"join-activation"}
    ledger.apply("return-to-a", ("peer-a-new-activation",), ("join-activation",))
    assert not ledger.idle
    ledger.apply("return-done", closed=("peer-a-new-activation",))
    assert ledger.idle


@pytest.mark.parametrize("limit", ["work", "records"])
def test_capacity_failure_is_atomic_and_exact_replays_still_work(limit):
    ledger = WorkLedger(
        "root", max_work_items=2 if limit == "work" else 10,
        max_records=1 if limit == "records" else 10,
    )
    ledger.apply("one", opened=("a",))
    before = _state(ledger)
    with pytest.raises(WorkLedgerCapacityError):
        ledger.apply("two", opened=("b",), closed=("root", "a"))
    assert _state(ledger) == before
    assert not ledger.apply("one", opened=("a",))


def test_unknown_completed_items_count_toward_capacity():
    ledger = WorkLedger("root", max_work_items=2)
    ledger.apply("early", closed=("a",))
    with pytest.raises(WorkLedgerCapacityError):
        ledger.apply("another", closed=("b",))
    ledger.apply("handoff", opened=("a",), closed=("root",))
    assert ledger.idle


def test_open_and_close_same_batch():
    ledger = WorkLedger("root")
    ledger.apply("immediate", opened=("a",), closed=("a", "root"))
    assert ledger.idle
    assert not ledger._unknown_closed


def test_wait_idle_wakes_all_waiters_and_cancellation_does_not_damage_ledger():
    async def scenario():
        ledger = WorkLedger("root")
        first = asyncio.create_task(ledger.wait_idle())
        second = asyncio.create_task(ledger.wait_idle())
        cancelled = asyncio.create_task(ledger.wait_idle())
        await asyncio.sleep(0)
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        ledger.apply("handoff", ("child",), ("root",))
        await asyncio.sleep(0)
        assert not first.done() and not second.done()
        ledger.apply("done", closed=("child",))
        await asyncio.wait_for(asyncio.gather(first, second), timeout=1)
        await ledger.wait_idle()

    asyncio.run(scenario())


@pytest.mark.parametrize("identity", ["", None, 1])
def test_invalid_ids_rejected_without_mutation(identity):
    ledger = WorkLedger("root")
    before = _state(ledger)
    with pytest.raises(ValueError):
        ledger.apply("record", opened=(identity,))
    assert _state(ledger) == before
