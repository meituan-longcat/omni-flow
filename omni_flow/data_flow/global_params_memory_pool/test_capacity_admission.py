"""CPU-only contracts for keyed physical-page admission."""

import asyncio

import pytest

from omni_flow.data_flow.global_params_memory_pool.capacity_admission import (
    KeyedPageAdmission,
    PageAdmissionDemand,
    PageAdmissionLease,
    PageAdmissionPoisonedError,
)


def test_demand_and_constructor_validate_the_public_contract() -> None:
    demand = PageAdmissionDemand(shared_keys=(11, 22), private_pages=3)
    assert demand.total_pages == 5
    normalized = PageAdmissionDemand(shared_keys=(11, 11, 22), private_pages=0)
    assert normalized == PageAdmissionDemand((11, 22), 0)
    assert normalized.total_pages == 2
    with pytest.raises(TypeError, match="integer IDs"):
        PageAdmissionDemand(shared_keys=(11, "22"), private_pages=0)
    with pytest.raises(TypeError, match="private_pages"):
        PageAdmissionDemand(shared_keys=(11,), private_pages=True)
    with pytest.raises(ValueError, match="non-negative"):
        PageAdmissionDemand(shared_keys=(11,), private_pages=-1)
    with pytest.raises(ValueError, match="positive"):
        KeyedPageAdmission(0)
    with pytest.raises(TypeError, match="total_pages"):
        KeyedPageAdmission(True)


def test_keyed_admission_is_atomic_fifo() -> None:
    async def scenario() -> None:
        admission = KeyedPageAdmission(3)
        owner = await admission.acquire_keyed((10,), 1)
        assert owner.charged_pages == 2

        head = asyncio.create_task(admission.acquire_keyed((20,), 1))
        tail = asyncio.create_task(admission.acquire_keyed((), 1))
        await asyncio.sleep(0)
        assert not head.done()
        assert not tail.done()
        assert admission.snapshot()["queued_requests"] == 2

        admission.release_keyed(owner)
        head_reservation = await asyncio.wait_for(head, 0.2)
        tail_reservation = await asyncio.wait_for(tail, 0.2)
        assert head_reservation.charged_pages == 2
        assert tail_reservation.charged_pages == 1
        assert admission.snapshot()["active_pages"] == 3

        admission.release_keyed(head_reservation)
        admission.release_keyed(tail_reservation)
        assert admission.snapshot() == {
            "total_pages": 3,
            "available_pages": 3,
            "active_pages": 0,
            "queued_requests": 0,
        }

    asyncio.run(scenario())


def test_shared_keys_reference_one_physical_page_per_identity() -> None:
    async def scenario() -> None:
        admission = KeyedPageAdmission(7)
        owner = await admission.acquire_keyed((11, 22, 33), 2)
        follower = await admission.acquire_keyed((11, 22, 33, 22), 2)
        assert owner.shared_keys == (11, 22, 33)
        assert follower.shared_keys == (11, 22, 33)
        assert owner.charged_pages == 5
        assert follower.charged_pages == 2
        assert admission.snapshot()["active_pages"] == 7

        third_task = asyncio.create_task(admission.acquire_keyed((11, 22, 33), 2))
        await asyncio.sleep(0)
        assert not third_task.done()

        # Only private pages return while another shared owner remains.  They
        # are enough to admit the queued identical-prefix request.
        admission.release_keyed(owner)
        third = await asyncio.wait_for(third_task, 0.2)
        assert third.charged_pages == 2
        assert admission.snapshot()["active_pages"] == 7

        admission.release_keyed(follower)
        assert admission.snapshot()["active_pages"] == 5
        admission.release_keyed(third)
        assert admission.snapshot()["available_pages"] == 7

    asyncio.run(scenario())


def test_oversized_demand_runs_exclusively_when_idle() -> None:
    async def scenario() -> None:
        admission = KeyedPageAdmission(3)
        oversized = await admission.acquire_keyed((1, 2, 3), 2)
        assert oversized.exclusive
        assert oversized.charged_pages == 3
        assert admission.snapshot()["available_pages"] == 0

        follower = asyncio.create_task(admission.acquire_keyed((1,), 0))
        await asyncio.sleep(0)
        assert not follower.done()
        admission.release_keyed(oversized)
        follower_reservation = await asyncio.wait_for(follower, 0.2)
        assert not follower_reservation.exclusive
        admission.release_keyed(follower_reservation)

    asyncio.run(scenario())


def test_owner_upgrade_waits_for_others_then_atomically_replaces_tokens() -> None:
    async def scenario() -> None:
        admission = KeyedPageAdmission(3)
        first_owner_token = await admission.acquire_keyed((1,), 0)
        second_owner_token = await admission.acquire_keyed((2,), 0)

        upgrade = asyncio.create_task(
            admission.upgrade_to_exclusive((first_owner_token,))
        )
        await asyncio.sleep(0)
        assert not upgrade.done()
        assert admission.snapshot()["queued_requests"] == 1

        admission.release_keyed(second_owner_token)
        exclusive = await asyncio.wait_for(upgrade, 0.2)
        assert exclusive.exclusive
        assert exclusive.charged_pages == 3
        assert admission.snapshot()["active_pages"] == 3

        # The atomic upgrade consumed the original token.  Releasing it must
        # fail without changing the new exclusive ownership.
        before = admission.snapshot()
        with pytest.raises(RuntimeError, match="already released"):
            admission.release_keyed(first_owner_token)
        assert admission.snapshot() == before
        admission.release_keyed(exclusive)
        assert admission.snapshot()["available_pages"] == 3

    asyncio.run(scenario())


def test_cancelled_waiter_is_removed_without_leaking_capacity() -> None:
    async def scenario() -> None:
        admission = KeyedPageAdmission(2)
        owner = await admission.acquire_keyed((), 2)
        waiter = asyncio.create_task(admission.acquire_keyed((7,), 0))
        await asyncio.sleep(0)
        assert admission.snapshot()["queued_requests"] == 1

        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        assert admission.snapshot()["queued_requests"] == 0
        assert admission.snapshot()["active_pages"] == 2

        admission.release_keyed(owner)
        assert admission.snapshot()["available_pages"] == 2

    asyncio.run(scenario())


def test_post_grant_cancellation_rolls_back_the_new_reservation() -> None:
    async def scenario() -> None:
        admission = KeyedPageAdmission(1)
        owner = await admission.acquire_keyed((), 1)
        waiter = asyncio.create_task(admission.acquire_keyed((99,), 0))
        await asyncio.sleep(0)

        # release_keyed grants synchronously.  Cancel before the task resumes
        # from its shielded concurrent Future to exercise grant rollback.
        admission.release_keyed(owner)
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        assert admission.snapshot() == {
            "total_pages": 1,
            "available_pages": 1,
            "active_pages": 0,
            "queued_requests": 0,
        }

    asyncio.run(scenario())


def test_poison_fails_current_and_future_waiters_with_original_cause() -> None:
    async def scenario() -> None:
        admission = KeyedPageAdmission(2)
        owner = await admission.acquire_keyed((), 2)
        waiter = asyncio.create_task(admission.acquire_keyed((7,), 0))
        await asyncio.sleep(0)

        root_cause = RuntimeError("lost MM ownership")
        admission.poison(root_cause)
        with pytest.raises(PageAdmissionPoisonedError) as current:
            await waiter
        assert current.value.__cause__ is root_cause
        assert admission.snapshot()["queued_requests"] == 0

        with pytest.raises(PageAdmissionPoisonedError) as future:
            await admission.acquire_keyed((8,), 0)
        assert future.value.__cause__ is root_cause

        # Poisoning fails closed for new work but does not corrupt release of
        # ownership which was already active.
        admission.release_keyed(owner)
        assert admission.snapshot()["available_pages"] == 2

    asyncio.run(scenario())


def test_concurrent_shared_requests_release_from_framework_threads() -> None:
    async def scenario() -> None:
        admission = KeyedPageAdmission(8)

        async def use_pages(index: int) -> None:
            reservation = await admission.acquire_keyed((index % 4,), 1)
            assert admission.snapshot()["active_pages"] <= 8
            await asyncio.sleep(0)
            # Framework cleanup is allowed to release outside the actor's
            # event-loop thread.  Concurrent Future wakeups must stay safe.
            await asyncio.to_thread(admission.release_keyed, reservation)

        await asyncio.wait_for(
            asyncio.gather(*(use_pages(index) for index in range(128))),
            timeout=5,
        )
        assert admission.snapshot() == {
            "total_pages": 8,
            "available_pages": 8,
            "active_pages": 0,
            "queued_requests": 0,
        }

    asyncio.run(scenario())


def test_reservation_identity_is_local_to_its_controller() -> None:
    async def scenario() -> None:
        first = KeyedPageAdmission(3)
        second = KeyedPageAdmission(3)
        first_reservation = await first.acquire_keyed((7,), 1)
        second_reservation = await second.acquire_keyed((7,), 1)

        # IDs and value fields intentionally coincide.  Controller ownership
        # is object-identity based, so an equal foreign token cannot release.
        assert first_reservation == second_reservation
        before = second.snapshot()
        with pytest.raises(RuntimeError, match="does not belong"):
            second.release_keyed(first_reservation)
        assert second.snapshot() == before

        first.release_keyed(first_reservation)
        second.release_keyed(second_reservation)

    asyncio.run(scenario())


def test_lease_reserve_to_grows_only_the_missing_delta() -> None:
    async def scenario() -> None:
        admission = KeyedPageAdmission(6)
        owner = PageAdmissionLease(admission)
        follower = PageAdmissionLease(admission)

        returned = await owner.reserve_to(PageAdmissionDemand((10, 20), 1))
        assert returned is owner
        await follower.reserve_to(PageAdmissionDemand((10,), 1))
        assert owner.charged_pages == 3
        assert follower.charged_pages == 1
        assert admission.snapshot()["active_pages"] == 4

        await owner.reserve_to(PageAdmissionDemand((10, 20, 30, 30), 2))
        assert owner.shared_keys == (10, 20, 30)
        assert owner.private_pages == 2
        assert owner.charged_pages == 5
        assert len(owner.reservations) == 2
        assert admission.snapshot()["active_pages"] == 6

        # reserve_to is monotonic until the lifecycle barrier releases the
        # whole lease; a smaller demand cannot return request ownership early.
        await owner.reserve_to(PageAdmissionDemand((10,), 0))
        assert owner.shared_keys == (10, 20, 30)
        assert owner.private_pages == 2
        assert owner.charged_pages == 5

        assert owner.release()
        assert admission.snapshot()["active_pages"] == 2
        assert follower.release()
        assert admission.snapshot()["available_pages"] == 6

    asyncio.run(scenario())


def test_lease_same_owner_growth_upgrades_exact_tokens_to_exclusive() -> None:
    async def scenario() -> None:
        admission = KeyedPageAdmission(3)
        owner = PageAdmissionLease(admission)
        other = PageAdmissionLease(admission)
        await owner.reserve_to(PageAdmissionDemand((1,), 0))
        await other.reserve_to(PageAdmissionDemand((2,), 0))
        old_owner_token = owner.reservations[0]

        upgrade = asyncio.create_task(
            owner.reserve_to(PageAdmissionDemand((1, 3, 4), 1))
        )
        await asyncio.sleep(0)
        assert owner.reserve_in_progress
        assert not upgrade.done()

        assert other.release()
        assert await asyncio.wait_for(upgrade, 0.2) is owner
        assert owner.exclusive
        assert owner.shared_keys == (1, 3, 4)
        assert owner.private_pages == 1
        assert owner.charged_pages == admission.total_pages
        assert len(owner.reservations) == 1
        assert owner.reservations[0] is not old_owner_token

        # The controller consumed the old exact identity during the atomic
        # upgrade; a stale release cannot alter exclusive ownership.
        before = admission.snapshot()
        with pytest.raises(RuntimeError, match="already released"):
            admission.release_keyed(old_owner_token)
        assert admission.snapshot() == before
        assert owner.release()
        assert admission.snapshot()["available_pages"] == 3

    asyncio.run(scenario())


def test_lease_transfer_moves_identity_and_stale_release_is_idempotent() -> None:
    async def scenario() -> None:
        admission = KeyedPageAdmission(5)
        source = PageAdmissionLease(admission)
        await source.reserve_to(PageAdmissionDemand((11,), 1))
        await source.reserve_to(PageAdmissionDemand((11, 22), 2))
        exact_tokens = source.reservations
        charged_pages = source.charged_pages

        target = PageAdmissionLease(admission)
        assert source.transfer_to(target) is target
        assert source.state == "moved"
        assert source.reservations == ()
        assert source.charged_pages == 0
        assert target.shared_keys == (11, 22)
        assert target.private_pages == 2
        assert target.charged_pages == charged_pages
        assert len(target.reservations) == len(exact_tokens)
        assert all(
            moved is original
            for moved, original in zip(target.reservations, exact_tokens)
        )

        # Framework cleanup of the predecessor must never double-release the
        # reservations transferred to a same-rid successor.
        assert source.release() is False
        assert admission.snapshot()["active_pages"] == 4
        assert target.release() is True
        assert target.release() is False
        assert admission.snapshot()["available_pages"] == 5

    asyncio.run(scenario())


def test_many_same_owner_rollovers_have_one_final_release() -> None:
    async def scenario() -> None:
        admission = KeyedPageAdmission(3)
        current = PageAdmissionLease(admission)
        await current.reserve_to(PageAdmissionDemand((7,), 1))
        stale = []
        for _ in range(128):
            predecessor = current
            current = predecessor.move()
            stale.append(predecessor)

        stale_results = await asyncio.gather(
            *(asyncio.to_thread(lease.release) for lease in stale)
        )
        assert stale_results == [False] * len(stale)
        assert admission.snapshot()["active_pages"] == 2
        assert current.release()
        assert admission.snapshot()["available_pages"] == 3

    asyncio.run(scenario())


def test_transfer_rejects_nonempty_or_foreign_target_without_mutation() -> None:
    async def scenario() -> None:
        admission = KeyedPageAdmission(4)
        source = PageAdmissionLease(admission)
        target = PageAdmissionLease(admission)
        await source.reserve_to(PageAdmissionDemand((1,), 0))
        await target.reserve_to(PageAdmissionDemand((2,), 0))
        source_token = source.reservations[0]
        target_token = target.reservations[0]
        before = admission.snapshot()

        with pytest.raises(RuntimeError, match="target must be empty"):
            source.transfer_to(target)
        assert source.reservations[0] is source_token
        assert target.reservations[0] is target_token
        assert admission.snapshot() == before

        foreign = PageAdmissionLease(KeyedPageAdmission(4))
        with pytest.raises(RuntimeError, match="across controllers"):
            source.transfer_to(foreign)
        assert admission.snapshot() == before
        assert source.release()
        assert target.release()

    asyncio.run(scenario())


def test_cancelled_lease_growth_retains_prior_owner_and_can_retry() -> None:
    async def scenario() -> None:
        admission = KeyedPageAdmission(2)
        owner = PageAdmissionLease(admission)
        blocker = PageAdmissionLease(admission)
        await owner.reserve_to(PageAdmissionDemand((), 1))
        original = owner.reservations[0]
        await blocker.reserve_to(PageAdmissionDemand((), 1))

        growth = asyncio.create_task(owner.reserve_to(PageAdmissionDemand((), 2)))
        await asyncio.sleep(0)
        assert owner.reserve_in_progress
        with pytest.raises(RuntimeError, match="reserve is in progress"):
            owner.release()

        growth.cancel()
        with pytest.raises(asyncio.CancelledError):
            await growth
        assert not owner.reserve_in_progress
        assert owner.reservations == (original,)
        assert owner.private_pages == 1
        assert owner.charged_pages == 1

        assert blocker.release()
        await owner.reserve_to(PageAdmissionDemand((), 2))
        assert owner.private_pages == 2
        assert owner.charged_pages == 2
        assert owner.release()
        assert admission.snapshot()["available_pages"] == 2

    asyncio.run(scenario())


def test_poisoned_lease_retains_quarantine_and_fails_waiters() -> None:
    async def scenario() -> None:
        admission = KeyedPageAdmission(2)
        owner = PageAdmissionLease(admission)
        waiter = PageAdmissionLease(admission)
        await owner.reserve_to(PageAdmissionDemand((1,), 1))
        exact_tokens = owner.reservations
        waiting = asyncio.create_task(waiter.reserve_to(PageAdmissionDemand((2,), 0)))
        await asyncio.sleep(0)
        assert not waiting.done()

        root_cause = RuntimeError("MM ownership cannot be proven")
        assert owner.poison(root_cause)
        assert owner.poison(RuntimeError("later error")) is False
        with pytest.raises(PageAdmissionPoisonedError) as failed:
            await waiting
        assert failed.value.__cause__ is root_cause

        assert owner.poisoned
        assert owner.poisoned_error is root_cause
        assert all(
            retained is exact
            for retained, exact in zip(owner.reservations, exact_tokens)
        )
        assert owner.release() is False
        assert admission.snapshot()["active_pages"] == 2
        with pytest.raises(PageAdmissionPoisonedError) as future:
            await PageAdmissionLease(admission).reserve_to(PageAdmissionDemand((3,), 0))
        assert future.value.__cause__ is root_cause

    asyncio.run(scenario())


def test_poison_during_pending_reserve_is_fail_closed() -> None:
    async def scenario() -> None:
        admission = KeyedPageAdmission(1)
        blocker = PageAdmissionLease(admission)
        pending_owner = PageAdmissionLease(admission)
        await blocker.reserve_to(PageAdmissionDemand((), 1))
        pending = asyncio.create_task(
            pending_owner.reserve_to(PageAdmissionDemand((7,), 0))
        )
        await asyncio.sleep(0)
        assert pending_owner.reserve_in_progress

        root_cause = RuntimeError("terminal state is unknown")
        assert pending_owner.poison(root_cause)
        with pytest.raises(PageAdmissionPoisonedError) as failed:
            await pending
        assert failed.value.__cause__ is root_cause
        assert pending_owner.poisoned
        assert pending_owner.release() is False

        # Existing, independently proven ownership can still be returned after
        # the controller has stopped admitting new work.
        assert blocker.release()
        assert admission.snapshot()["available_pages"] == 1

    asyncio.run(scenario())
