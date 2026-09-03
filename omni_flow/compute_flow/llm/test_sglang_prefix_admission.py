"""Concurrency contracts for weighted KV admission."""

import asyncio

import pytest

from omni_flow.compute_flow.llm.sglang_backend import (
    KVPhysicalCapacityError,
    KVPageAdmissionPoisonedError,
    SglangBackend,
    _GenerateLease,
    _HashPlan,
    _WeightedPageAdmission,
    gen_page_ids,
)
from omni_flow.compute_flow.llm.sglang_backend_test import (
    FakeEngine,
    FakeMemoryManager,
    make_backend,
)


def _plan(
    page_ids,
    *,
    matched=0,
    prefix_len=0,
    prefill_len=128,
    max_new_tokens=1,
    is_prefill_role=True,
    force_copy_last_page=False,
):
    return _HashPlan(
        engine_input_ids=list(range(prefill_len)),
        hash_ids=list(range(prefill_len)),
        prefix_len=prefix_len,
        extend_len=prefill_len - prefix_len,
        prefill_len=prefill_len,
        max_new_tokens=max_new_tokens,
        engine_prefix_len=prefix_len,
        engine_extend_len=prefill_len - prefix_len,
        is_prefill_role=is_prefill_role,
        enable_kv_publish=True,
        force_copy_last_page=force_copy_last_page,
        content_page_ids=tuple(page_ids),
        matched_content_pages=matched,
    )


def test_physical_cow_footprint_fails_before_admission_or_mm_allocation() -> None:
    async def scenario():
        memory_manager = FakeMemoryManager()
        backend = make_backend(
            memory_manager, FakeEngine([]),
            has_history=False, has_kv=True,
        )
        backend.page_count = 3
        backend.kv_capacity_tokens = 3 * 64
        plan = _plan(
            (11, 22, 33),
            matched=3,
            prefix_len=160,
            prefill_len=160,
            max_new_tokens=1,
            is_prefill_role=False,
        )
        demand = backend._page_admission_demand(plan, 64)
        assert demand.total_pages == 4  # 3 immutable pages + residual COW.

        admission_called = False

        def fail_if_admission_is_touched():
            nonlocal admission_called
            admission_called = True
            raise AssertionError("admission must not run past physical cap")

        backend._get_kv_page_admission = fail_if_admission_is_touched
        lease = _GenerateLease("session", "rid")
        with pytest.raises(
            KVPhysicalCapacityError,
            match=r"demand=4 pages.*page_count=3",
        ):
            await backend._reserve_kv_capacity(lease, plan)

        assert not admission_called
        assert lease.capacity_lease is None
        assert memory_manager._alloc_cache == {}

    asyncio.run(scenario())


def test_decode_uses_blocking_atomic_prefix_allocation() -> None:
    memory_manager = FakeMemoryManager()
    backend = make_backend(
        memory_manager, FakeEngine([]), has_history=False, has_kv=True,
    )
    backend.kv_allocation_timeout = 3.0
    hash_ids = list(range(65))
    page_id = gen_page_ids(hash_ids[:64], 64)[0]
    memory_manager.seed_kv_hit(page_id, 7)

    slots, _, matched, _, _, _ = backend._alloc_kv_slots(
        session_id="fan-in-session",
        rid="fan-in-request",
        hash_ids=hash_ids,
        prefix_len=64,
        prefill_len=65,
        max_new_tokens=1,
        is_prefill_role=False,
    )

    assert matched == 1
    assert len(slots) == 2
    assert memory_manager.readiness_calls == []
    assert len(memory_manager.allocation_requests) == 1
    request = memory_manager.allocation_requests[0]
    assert request["name"] == "kv_cache"
    assert request["session_id"] == "fan-in-session"
    assert request["blocking"] is True
    assert request["timeout"] == 3.0


def test_weighted_admission_is_atomic_fifo_and_double_release_is_non_mutating() -> None:
    async def scenario():
        admission = _WeightedPageAdmission(3)
        first = await admission.acquire_keyed((), 2)
        large = asyncio.create_task(admission.acquire_keyed((), 2))
        small = asyncio.create_task(admission.acquire_keyed((), 1))
        await asyncio.sleep(0)
        assert not large.done() and not small.done()

        admission.release_keyed(first)
        large_reservation = await asyncio.wait_for(large, 0.2)
        # Once the head is granted its remainder may admit the next waiter in
        # the same atomic drain; the small request never bypasses the head.
        small_reservation = await asyncio.wait_for(small, 0.2)
        assert admission.snapshot()["active_pages"] == 3
        admission.release_keyed(large_reservation)
        admission.release_keyed(small_reservation)
        assert admission.snapshot()["available_pages"] == 3

        with pytest.raises(RuntimeError, match="already released"):
            admission.release_keyed(small_reservation)
        assert admission.snapshot() == {
            "total_pages": 3,
            "available_pages": 3,
            "active_pages": 0,
            "queued_requests": 0,
        }

    asyncio.run(scenario())


def test_same_warm_prefix_shares_canonical_charge_but_not_private_pages() -> None:
    async def scenario():
        admission = _WeightedPageAdmission(7)
        owner = await admission.acquire_keyed((11, 22, 33), 2)
        follower = await asyncio.wait_for(
            admission.acquire_keyed((11, 22, 33), 2), 0.2,
        )
        assert owner.charged_pages == 5
        assert follower.charged_pages == 2
        assert admission.snapshot()["active_pages"] == 7

        third_task = asyncio.create_task(
            admission.acquire_keyed((11, 22, 33), 2)
        )
        await asyncio.sleep(0)
        assert not third_task.done()

        # Releasing the first request returns only its private pages because
        # the follower still references every canonical page.  Those two pages
        # admit the queued identical-prefix request immediately.
        admission.release_keyed(owner)
        third = await asyncio.wait_for(third_task, 0.2)
        assert third.charged_pages == 2
        assert admission.snapshot()["active_pages"] == 7

        admission.release_keyed(follower)
        assert admission.snapshot()["active_pages"] == 5
        admission.release_keyed(third)
        assert admission.snapshot()["available_pages"] == 7

    asyncio.run(scenario())


def test_different_warm_prefixes_do_not_share_capacity() -> None:
    async def scenario():
        admission = _WeightedPageAdmission(5)
        first = await admission.acquire_keyed((1, 2), 2)
        different = asyncio.create_task(
            admission.acquire_keyed((101, 202), 1)
        )
        await asyncio.sleep(0)
        assert not different.done()
        assert admission.snapshot()["active_pages"] == 4

        admission.release_keyed(first)
        second = await asyncio.wait_for(different, 0.2)
        assert second.charged_pages == 3
        admission.release_keyed(second)
        assert admission.snapshot()["available_pages"] == 5

    asyncio.run(scenario())


def test_keyed_release_refcount_and_double_release_are_safe() -> None:
    async def scenario():
        admission = _WeightedPageAdmission(5)
        first = await admission.acquire_keyed((7, 8), 1)
        second = await admission.acquire_keyed((7, 8), 1)
        assert admission.snapshot()["active_pages"] == 4

        admission.release_keyed(first)
        assert admission.snapshot()["active_pages"] == 3
        admission.release_keyed(second)
        assert admission.snapshot()["active_pages"] == 0
        before = admission.snapshot()
        with pytest.raises(RuntimeError, match="already released"):
            admission.release_keyed(second)
        assert admission.snapshot() == before

    asyncio.run(scenario())


def test_keyed_reservation_is_opaque_to_another_controller() -> None:
    async def scenario():
        first = _WeightedPageAdmission(3)
        second = _WeightedPageAdmission(3)
        first_reservation = await first.acquire_keyed((7,), 1)
        second_reservation = await second.acquire_keyed((7,), 1)
        # IDs and value fields intentionally coincide; controller ownership is
        # object-identity based so a foreign token cannot release capacity.
        assert first_reservation == second_reservation
        with pytest.raises(RuntimeError, match="does not belong"):
            second.release_keyed(first_reservation)
        assert second.snapshot()["active_pages"] == 2
        first.release_keyed(first_reservation)
        second.release_keyed(second_reservation)

    asyncio.run(scenario())


def test_same_rid_rollover_transfers_full_budget_and_growth_cannot_deadlock() -> None:
    async def scenario():
        backend = make_backend(
            FakeMemoryManager(), FakeEngine([]),
            has_history=False, has_kv=False,
        )
        backend._defer_generate_admission_until_tmp_release = True
        backend._kv_page_admission = _WeightedPageAdmission(3)

        first = await backend._acquire_generate_slot("session", "same-rid")
        initial = _plan(
            (), prefill_len=128, max_new_tokens=64,
            is_prefill_role=False,
        )
        await backend._reserve_kv_capacity(first, initial)
        assert first.capacity_lease.charged_pages == 3
        assert len(first.capacity_lease.reservations) == 1
        backend._mark_generate_backend_done(first)

        second = await asyncio.wait_for(
            backend._acquire_generate_slot("session", "same-rid"), 0.2,
        )
        assert first.capacity_lease.charged_pages == 0
        assert first.capacity_lease.state == "moved"
        assert second.capacity_lease.charged_pages == 3
        assert not first.capacity_lease.reservations
        assert len(second.capacity_lease.reservations) == 1

        # Required private pages greatly exceed the configured active budget.
        # The target is capped before subtracting the inherited reservation,
        # so this must be an immediate no-op rather than acquire(total-current)
        # clamping the delta back to the full budget and deadlocking.
        growth = _plan(
            tuple(range(100)), prefill_len=6400, max_new_tokens=64,
            is_prefill_role=False,
        )
        await asyncio.wait_for(
            backend._reserve_kv_capacity(second, growth), 0.2,
        )
        assert second.capacity_lease.charged_pages == 3
        assert second.capacity_lease.exclusive

        backend._mark_generate_backend_done(second)
        backend._mark_generate_framework_resources_released(
            "session", "same-rid",
        )
        assert backend._kv_page_admission.snapshot()["available_pages"] == 3

    asyncio.run(scenario())


def test_same_rid_oversized_growth_waits_for_other_owner_then_upgrades() -> None:
    async def scenario():
        backend = make_backend(
            FakeMemoryManager(), FakeEngine([]),
            has_history=False, has_kv=False,
        )
        admission = backend._kv_page_admission = _WeightedPageAdmission(3)
        lease = _GenerateLease("growing-session", "same-rid")
        one_page = _plan(
            (), prefill_len=1, max_new_tokens=0,
            is_prefill_role=True,
        )
        await backend._reserve_kv_capacity(lease, one_page)
        assert lease.capacity_lease.charged_pages == 1
        other = await admission.acquire_keyed((999,), 0)
        assert admission.snapshot()["active_pages"] == 2

        oversized = _plan(
            (), prefill_len=192, max_new_tokens=64,
            is_prefill_role=False,
        )
        growth = asyncio.create_task(
            backend._reserve_kv_capacity(lease, oversized)
        )
        await asyncio.sleep(0)
        assert not growth.done()
        assert admission.snapshot()["queued_requests"] == 1

        # Releasing the unrelated owner re-enters the FIFO drain.  The growth
        # waiter discounts its own retained reservation and atomically replaces
        # it with an exclusive full-budget token instead of waiting on itself.
        admission.release_keyed(other)
        await asyncio.wait_for(growth, 0.2)
        assert len(lease.capacity_lease.reservations) == 1
        assert lease.capacity_lease.exclusive
        assert admission.snapshot() == {
            "total_pages": 3,
            "available_pages": 0,
            "active_pages": 3,
            "queued_requests": 0,
        }
        assert lease.capacity_lease.release()
        assert admission.snapshot()["available_pages"] == 3

    asyncio.run(scenario())


def test_cancelled_post_grant_upgrade_restores_original_owner_token() -> None:
    async def scenario():
        admission = _WeightedPageAdmission(3)
        owner = await admission.acquire_keyed((1,), 0)
        other = await admission.acquire_keyed((2,), 0)
        upgrade = asyncio.create_task(
            admission.upgrade_to_exclusive((owner,))
        )
        await asyncio.sleep(0)
        assert not upgrade.done()

        # release_keyed grants the upgrade synchronously under the controller
        # lock.  Cancel before the task resumes from its shielded Future to
        # exercise the post-grant rollback transaction.
        admission.release_keyed(other)
        upgrade.cancel()
        with pytest.raises(asyncio.CancelledError):
            await upgrade
        assert admission.snapshot()["active_pages"] == 1
        admission.release_keyed(owner)
        assert admission.snapshot()["available_pages"] == 3

    asyncio.run(scenario())


def test_global_prefix_hit_is_not_mistaken_for_local_l1_residency() -> None:
    # Redis/provider matching identifies immutable keys but does not prove L1
    # residency.  The first request must still charge all three canonical
    # destination pages plus its aligned seam COW and decode output page.
    globally_warm = _plan(
        (11, 22, 33), matched=3, prefix_len=192, prefill_len=192,
        max_new_tokens=1, is_prefill_role=False,
        force_copy_last_page=True,
    )
    demand = SglangBackend._page_admission_demand(globally_warm, 64)
    assert demand.shared_keys == (11, 22, 33)
    assert demand.private_pages == 2
    assert demand.total_pages == 5


def test_aligned_and_partial_prefixes_charge_canonical_source_plus_cow() -> None:
    aligned = _plan(
        (11, 22, 33), matched=3, prefix_len=192, prefill_len=192,
        max_new_tokens=1, is_prefill_role=False,
        force_copy_last_page=True,
    )
    partial = _plan(
        (11, 22, 44), matched=3, prefix_len=160, prefill_len=160,
        max_new_tokens=1, is_prefill_role=False,
        force_copy_last_page=True,
    )
    aligned_demand = SglangBackend._page_admission_demand(aligned, 64)
    partial_demand = SglangBackend._page_admission_demand(partial, 64)

    # Aligned force-COW retains all 3 canonical source pages, demotes the last
    # logical prefix position to a COW slot, then needs a fourth decode slot.
    assert aligned_demand.shared_keys == (11, 22, 33)
    assert aligned_demand.private_pages == 2
    # A short canonical tail remains as the COW source; its private copy holds
    # the sampled/decode token, so 3 logical pages occupy 4 physical slots.
    assert partial_demand.shared_keys == (11, 22, 44)
    assert partial_demand.private_pages == 1
    assert partial_demand.total_pages == 4


def test_unknown_canonical_identity_falls_back_to_private_capacity() -> None:
    legacy_plan = _plan(
        (), matched=0, prefix_len=128, prefill_len=128,
        max_new_tokens=1, is_prefill_role=False,
    )
    demand = SglangBackend._page_admission_demand(legacy_plan, 64)
    assert demand.shared_keys == ()
    # Two unknown canonical prefix sources + one positional decode page.
    assert demand.private_pages == 3


def test_admission_counts_each_logical_slot_once() -> None:
    # The public allocator consumes one positional slot per logical page.  This
    # contract deliberately makes no claim about an untested attention-CP
    # topology; a future CP-specific physical budget needs an end-to-end MM
    # residency test rather than multiplying this static formula.
    plan = _plan(
        tuple(range(5)), prefill_len=256, max_new_tokens=64,
        is_prefill_role=False,
    )
    assert make_backend(
        FakeMemoryManager(), FakeEngine([]),
        has_history=False, has_kv=False,
    )._page_admission_demand(plan, 64).private_pages == 5


def test_backend_keyed_admission_charges_global_provider_on_first_local_use() -> None:
    async def scenario():
        backend = make_backend(
            FakeMemoryManager(), FakeEngine([]),
            has_history=False, has_kv=False,
        )
        backend._kv_page_admission = _WeightedPageAdmission(7)
        plan = _plan(
            (11, 22, 33), matched=3, prefix_len=192,
            prefill_len=192, max_new_tokens=1,
            is_prefill_role=False, force_copy_last_page=True,
        )
        first = _GenerateLease("first-session", "first")
        second = _GenerateLease("second-session", "second")

        await backend._reserve_kv_capacity(first, plan)
        # No local-L1 signal was consulted: the first global-provider request
        # reserves 3 possible REMOTE_COPY_TO destinations + 2 private slots.
        assert first.capacity_lease.charged_pages == 5
        assert backend._kv_page_admission.snapshot()["active_pages"] == 5
        await asyncio.wait_for(
            backend._reserve_kv_capacity(second, plan), 0.2,
        )
        assert second.capacity_lease.charged_pages == 2
        assert backend._kv_page_admission.snapshot()["active_pages"] == 7

        assert first.capacity_lease.release()
        assert second.capacity_lease.release()
        assert backend._kv_page_admission.snapshot()["available_pages"] == 7

    asyncio.run(scenario())


def test_poisoned_capacity_fails_current_and_future_waiters_fast() -> None:
    async def scenario():
        backend = make_backend(
            FakeMemoryManager(), FakeEngine([]),
            has_history=False, has_kv=False,
        )
        backend._kv_page_admission = _WeightedPageAdmission(3)
        lease = await backend._acquire_generate_slot("poison-session", "owner")
        await backend._reserve_kv_capacity(
            lease,
            _plan(
                (), prefill_len=65, max_new_tokens=0,
                is_prefill_role=True,
            ),
        )
        assert lease.capacity_lease.charged_pages == 2

        blocked_head = asyncio.create_task(
            backend._kv_page_admission.acquire_keyed((), 2))
        blocked_small = asyncio.create_task(
            backend._kv_page_admission.acquire_keyed((), 1))
        await asyncio.sleep(0)
        assert not blocked_head.done() and not blocked_small.done()

        root_error = RuntimeError("injected terminal ownership uncertainty")
        backend._poison_generate_lease(lease, root_error)
        for waiter in (blocked_head, blocked_small):
            with pytest.raises(
                KVPageAdmissionPoisonedError, match="restart",
            ) as raised:
                await asyncio.wait_for(waiter, 0.2)
            assert raised.value.__cause__ is root_error

        with pytest.raises(KVPageAdmissionPoisonedError, match="restart"):
            await asyncio.wait_for(
                backend._kv_page_admission.acquire_keyed((), 1), 0.2,
            )

    asyncio.run(scenario())


def test_keyed_capacity_poison_wakes_waiters_and_keeps_refs_quarantined() -> None:
    async def scenario():
        backend = make_backend(
            FakeMemoryManager(), FakeEngine([]),
            has_history=False, has_kv=False,
        )
        backend._kv_page_admission = _WeightedPageAdmission(6)
        lease = await backend._acquire_generate_slot(
            "poison-keyed-session", "owner",
        )
        plan = _plan(
            (11, 22, 33), matched=3, prefix_len=192,
            prefill_len=192, max_new_tokens=1,
            is_prefill_role=False, force_copy_last_page=True,
        )
        await backend._reserve_kv_capacity(lease, plan)
        assert lease.capacity_lease.reservations

        blocked = asyncio.create_task(
            backend._kv_page_admission.acquire_keyed((101, 202), 1)
        )
        await asyncio.sleep(0)
        assert not blocked.done()

        root_error = RuntimeError("injected keyed ownership uncertainty")
        backend._poison_generate_lease(lease, root_error)
        with pytest.raises(
            KVPageAdmissionPoisonedError, match="restart",
        ) as raised:
            await asyncio.wait_for(blocked, 0.2)
        assert raised.value.__cause__ is root_error
        with pytest.raises(KVPageAdmissionPoisonedError, match="restart"):
            await backend._kv_page_admission.acquire_keyed((11,), 0)

        # The poisoned lease and its canonical refs are deliberately retained;
        # capacity never becomes spuriously available after terminal ownership
        # became unknowable.
        assert backend._kv_page_admission.snapshot()["active_pages"] == 5

    asyncio.run(scenario())
