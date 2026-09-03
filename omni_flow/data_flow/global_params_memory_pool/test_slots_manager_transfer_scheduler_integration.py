"""CPU integration contracts for SlotsManager transfer admission.

These tests keep tensor movement fake, but deliberately retain the real
``SlotsManager`` upload presence registry, transfer scheduler, transaction
journal, and final residency validator.  The boundary under test is therefore
the allocator/scheduler integration rather than scheduler heap mechanics.
"""

from collections import Counter
import threading
import time
from types import SimpleNamespace
from unittest import mock

import pytest

from omni_flow.data_flow.global_params_memory_pool.layout_meta import LayoutMeta
from omni_flow.data_flow.global_params_memory_pool.paged_memory import PagedMemory
from omni_flow.data_flow.global_params_memory_pool.slots_manager import (
    LevelStorage,
    OffloadTimeoutError,
    SlotRef,
    SlotsManager,
    _RemoteUploadCompletionUnknownError,
    _is_safe_upload_timeout,
)
from omni_flow.data_flow.global_params_memory_pool.transfer_scheduler import (
    TransferDeadlineExceeded,
    TransferKey,
    TransferKind,
    TransferReason,
    TransferState,
    TransferTask,
)
from omni_flow.data_flow.global_params_memory_pool.upload_presence import (
    UploadOutcomeStatus,
    UploadRegistryClosed,
)


def _make_manager(name: str, **kwargs):
    # Most scheduler tests model ordinary KV, which is explicitly
    # recomputable in production graph definitions.
    kwargs.setdefault("recomputable", True)
    kwargs.setdefault(
        "meta_server_can_evict_fn",
        lambda _name, page_ids, count, **_ignored: list(page_ids[:count]),
    )
    kwargs.setdefault(
        "meta_server_public_fn",
        lambda **_ignored: None,
    )
    manager = SlotsManager(
        name,
        "l1",
        register_interval=0,
        transfer_batch_window_ms=0,
        **kwargs,
    )
    storage = LevelStorage(
        name=f"{name}-l1",
        page_count=8,
        page_size=4,
        device="cpu",
        storage_level="l1",
        tinylfu_width=64,
        tinylfu_decay=100,
    )
    # Use one tiny real layout so Redis-aware L1 tests exercise the production
    # bridge/layout precondition instead of relying on a synthetic hash for an
    # empty schema.
    storage.add_paged_memory(PagedMemory(
        name=f"{name}-memory",
        page_count=8,
        layout_meta=LayoutMeta(
            sub_names_list=[["kv"]],
            page_size=4,
            mid_shape=(1,),
            slice_names_list=[["value"]],
            post_shape=(1,),
            dtype="float32",
            first_n_token_for_dummy_output=0,
            sliding_window_size=0,
        ),
        storage_level="l1",
        device="cpu",
        use_shared_memory=False,
    ))
    manager.storages = [storage]
    return manager, storage


def _wait_until(predicate, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.002)
    return bool(predicate())


def _presence_flight(manager: SlotsManager, page_id: int):
    presence = manager._upload_presence
    with presence._condition:
        for key, flight in presence._flights.items():
            if key.page_id == page_id:
                return flight
    return None


def _bind_canonical_page(
    storage: LevelStorage,
    page_id: int,
    slot_id: int,
    *,
    valid_locations=(0,),
    compute_refs=(),
) -> None:
    with storage._lock:
        storage.free_slots = [slot for slot in storage.free_slots
                              if slot != slot_id]
        storage.page_id_is_none_slots.pop(slot_id, None)
        storage.slot_refs[slot_id] = SlotRef(
            slot_id=slot_id,
            page_id=page_id,
            compute_ref_ids=set(compute_refs),
            last_access_time=time.time(),
        )
        storage.page_id_to_slot[page_id] = slot_id
        storage.slot_valid_locations[slot_id] = set(valid_locations)
        storage._touch_page(page_id, time.time())


def test_upload_preload_demand_join_promotes_without_queued_slot_reservation():
    """A demand joins one queued preload and promotes that physical flight.

    The upload lane is deliberately occupied while two preload owners queue.
    Neither queued owner may reserve L1 state.  Demand then joins the second
    page; after admission it must execute before the older unrelated preload,
    and the joined page must have only one physical fill.
    """

    manager, storage = _make_manager("upload-presence-integration")
    scheduler = manager._transfer_scheduler
    blocker_started = threading.Event()
    release_blocker = threading.Event()
    physical_order = []
    results = {}
    errors = {}

    blocker = scheduler.submit(TransferTask(
        key=TransferKey(
            page_id="blocker",
            src_tier="lower",
            dst_tier="l1",
            resource_lane=f"{manager.name}:upload",
            namespace="test",
            name=manager.name,
        ),
        kind=TransferKind.UPLOAD,
        reason=TransferReason.DEMAND,
        execute=lambda: (
            blocker_started.set(),
            release_blocker.wait(timeout=3),
        ),
        deduplicate=False,
        batch_window_s=0,
    ))
    assert blocker_started.wait(timeout=2)

    slot_for_page = {101: 0, 202: 1}

    def fake_transaction(**call):
        page_id = call["page_ids"][0]
        req_id = call["req_id"]
        with storage._lock:
            slot_id = storage.page_id_to_slot.get(page_id)
            if slot_id is None:
                # This branch represents the sole physical upload/commit.
                physical_order.append(page_id)
                slot_id = slot_for_page[page_id]
                storage.free_slots.remove(slot_id)
                storage.page_id_is_none_slots.pop(slot_id, None)
                storage.slot_refs[slot_id] = SlotRef(
                    slot_id=slot_id,
                    page_id=page_id,
                    compute_ref_ids={req_id},
                    last_access_time=time.time(),
                )
                storage.page_id_to_slot[page_id] = slot_id
                storage.slot_valid_locations[slot_id] = {0}
                storage._touch_page(page_id, time.time())
            else:
                # A joined demand acquires the canonical row after the owner
                # publishes presence; it performs no second fill.
                storage.slot_refs[slot_id].compute_ref_ids.add(req_id)
        return [page_id], [slot_id]

    manager._execute_match_or_alloc_transaction = fake_transaction

    def invoke(label, page_id, reason):
        try:
            results[label] = manager.match_or_alloc(
                [page_id], req_id=label, transfer_reason=reason,
            )
        except BaseException as exc:  # surfaced after deterministic cleanup
            errors[label] = exc

    threads = []
    try:
        # Queue the unrelated preload first, then the page which demand will
        # join.  FIFO alone would produce [101, 202].
        threads.append(threading.Thread(
            target=invoke,
            args=("preload-old", 101, TransferReason.PRELOAD),
        ))
        threads[-1].start()
        assert _wait_until(
            lambda: (
                (flight := _presence_flight(manager, 101)) is not None
                and flight.physical_future is not None
                and flight.physical_future.state is TransferState.QUEUED
            )
        )

        threads.append(threading.Thread(
            target=invoke,
            args=("preload-promoted", 202, TransferReason.PRELOAD),
        ))
        threads[-1].start()
        assert _wait_until(
            lambda: (
                (flight := _presence_flight(manager, 202)) is not None
                and flight.physical_future is not None
                and flight.physical_future.state is TransferState.QUEUED
            )
        )

        threads.append(threading.Thread(
            target=invoke,
            args=("demand-join", 202, TransferReason.DEMAND),
        ))
        threads[-1].start()
        assert _wait_until(
            lambda: (
                (flight := _presence_flight(manager, 202)) is not None
                and flight.desired_reason is TransferReason.DEMAND
                and flight.physical_future is not None
                and flight.physical_future._flight.task.reason
                    is TransferReason.DEMAND
            )
        )

        # Admission contract: queue metadata contains only logical intent.
        # No free slot, compute reference, loading/offloading lease, mapping,
        # or tensor destination has been acquired yet.
        with storage._lock:
            assert storage.free_slots == list(range(storage.page_count))
            assert storage.page_id_to_slot == {}
            assert all(not ref.compute_ref_ids
                       for ref in storage.slot_refs.values())
            assert all(not ref.loading_task_ids
                       for ref in storage.slot_refs.values())
            assert all(not ref.offloading_task_ids
                       for ref in storage.slot_refs.values())

        release_blocker.set()
        blocker.result(timeout=2)
        for thread in threads:
            thread.join(timeout=3)
            assert not thread.is_alive()
    finally:
        release_blocker.set()
        for thread in threads:
            thread.join(timeout=3)
        manager.stop()

    assert errors == {}
    assert physical_order == [202, 101]
    assert Counter(physical_order)[202] == 1
    assert results["preload-promoted"] == ([202], [1])
    assert results["demand-join"] == ([202], [1])


def test_cross_owned_page_sets_submit_before_join_wait_and_copy_once():
    """[A, B] and [B, A] cannot wait on each other before owner submit.

    The claim barrier deterministically recreates the dangerous interleaving:
    request one owns A while request two owns B, then each joins the other's
    page.  Both calls must finish, and each owner-only transaction may fill
    only its one canonical page.
    """

    manager, storage = _make_manager("cross-owner-integration")
    claim_barrier = threading.Barrier(2)
    claim_counts = Counter()
    claim_counts_lock = threading.Lock()
    original_claim = manager._upload_presence.claim
    physical_copies = Counter()
    physical_lock = threading.Lock()
    results = {}
    errors = {}

    def synchronized_claim(key, **kwargs):
        ticket = original_claim(key, **kwargs)
        thread_id = threading.get_ident()
        with claim_counts_lock:
            claim_counts[thread_id] += 1
            first_claim = claim_counts[thread_id] == 1
        if first_claim:
            claim_barrier.wait(timeout=2)
        return ticket

    manager._upload_presence.claim = synchronized_claim
    slot_for_page = {301: 0, 302: 1}

    def fake_transaction(**call):
        slots = []
        with storage._lock:
            for page_id in call["page_ids"]:
                slot_id = storage.page_id_to_slot.get(page_id)
                if slot_id is None:
                    slot_id = slot_for_page[page_id]
                    with physical_lock:
                        physical_copies[page_id] += 1
                    storage.free_slots.remove(slot_id)
                    storage.page_id_is_none_slots.pop(slot_id, None)
                    storage.slot_refs[slot_id] = SlotRef(
                        slot_id=slot_id,
                        page_id=page_id,
                        compute_ref_ids={call["req_id"]},
                        last_access_time=time.time(),
                    )
                    storage.page_id_to_slot[page_id] = slot_id
                    storage.slot_valid_locations[slot_id] = {0}
                    storage._touch_page(page_id, time.time())
                else:
                    storage.slot_refs[slot_id].compute_ref_ids.add(
                        call["req_id"])
                slots.append(slot_id)
        return list(call["page_ids"]), slots

    manager._execute_match_or_alloc_transaction = fake_transaction

    def invoke(label, pages):
        try:
            results[label] = manager.match_or_alloc(
                pages,
                req_id=label,
                transfer_reason=TransferReason.DEMAND,
            )
        except BaseException as exc:
            errors[label] = exc

    first = threading.Thread(target=invoke, args=("request-ab", [301, 302]))
    second = threading.Thread(target=invoke, args=("request-ba", [302, 301]))
    try:
        first.start()
        second.start()
        first.join(timeout=3)
        second.join(timeout=3)
        assert not first.is_alive(), "[A, B] remained blocked on joined B"
        assert not second.is_alive(), "[B, A] remained blocked on joined A"
    finally:
        try:
            claim_barrier.abort()
        except threading.BrokenBarrierError:
            pass
        first.join(timeout=3)
        second.join(timeout=3)
        manager.stop()

    assert errors == {}
    assert physical_copies == Counter({301: 1, 302: 1})
    assert results["request-ab"] == ([301, 302], [0, 1])
    assert results["request-ba"] == ([302, 301], [1, 0])


def test_direct_multi_page_upload_uses_fixed_staging_capacity_waves():
    """The public API waves every owner fill, not only preload dispatch.

    The upload lane is held while ``match_or_alloc`` claims five pages.  This
    lets the test observe that all page-presence flights are bound to three
    physical futures before the caller waits on any of them.  Once released,
    each remote callback fits the fixed arena and the original request still
    crosses one final five-page residency barrier.
    """

    staging = SimpleNamespace(
        chunk_bytes=128,
        chunk_count=4,
        usable_bytes=512,
    )
    manager, storage = _make_manager(
        "direct-upload-wave-integration",
        remote_staging_pool=staging,
    )
    # One complete physical L1 page is 96 bytes.  Native + canonical staging
    # charges 192 bytes, rounded to two 128-byte chunks.  Four chunks therefore
    # admit exactly two pages per physical owner wave.
    storage.paged_memory_list = [SimpleNamespace(
        device="cpu",
        layout_meta=SimpleNamespace(
            sub_names_list=[["k", "v"]],
            slice_names_list=[["h0", "h1", "h2"]],
            page_size=4,
            mid_shape=(2,),
            post_shape=(1,),
            dtype="float16",
        ),
        sub_name_shape=(2,),
        slice_shape=(3,),
        element_size_bytes=2,
    )]
    storage.group_layout_id = "direct-upload-wave-layout"

    scheduler = manager._transfer_scheduler
    blocker_started = threading.Event()
    release_blocker = threading.Event()
    remote_calls = []
    validation_calls = []
    result = {}
    errors = {}

    blocker = scheduler.submit(TransferTask(
        key=TransferKey(
            page_id="direct-wave-blocker",
            src_tier="lower",
            dst_tier="l1",
            resource_lane=f"{manager.name}:upload",
            namespace="test",
            name=manager.name,
        ),
        kind=TransferKind.UPLOAD,
        reason=TransferReason.DEMAND,
        execute=lambda: (
            blocker_started.set(),
            release_blocker.wait(timeout=3),
        ),
        deduplicate=False,
        batch_window_s=0,
    ))
    assert blocker_started.wait(timeout=2)

    def remote_get(page_ids, _slots, *_args, **_kwargs):
        remote_calls.append(list(page_ids))
        return list(page_ids), None

    manager.meta_server_get_fn = remote_get
    original_validator = manager._validate_canonical_resident_pages

    def record_validation(page_ids, slot_ids, **kwargs):
        validation_calls.append(list(page_ids))
        return original_validator(page_ids, slot_ids, **kwargs)

    manager._validate_canonical_resident_pages = record_validation

    def invoke():
        try:
            result["value"] = manager.match_or_alloc(
                [1, 2, 3, 4, 5],
                req_id="direct-multi-page",
                transfer_reason=TransferReason.DEMAND,
            )
        except BaseException as exc:
            errors["value"] = exc

    caller = threading.Thread(target=invoke)
    try:
        with mock.patch(
            "omni_flow.data_flow.global_params_memory_pool.slots_manager."
            "PagedMemory.gen_page_memory_map",
            return_value={},
        ):
            caller.start()

            def every_page_bound_to_three_waves():
                presence = manager._upload_presence
                with presence._condition:
                    flights = [
                        flight for key, flight in presence._flights.items()
                        if key.page_id in {1, 2, 3, 4, 5}
                    ]
                    if (len(flights) != 5
                            or any(flight.physical_future is None
                                   for flight in flights)):
                        return False
                    physical = {
                        flight.physical_future.flight_id for flight in flights
                    }
                    return len(physical) == 3

            assert _wait_until(every_page_bound_to_three_waves)
            assert remote_calls == []

            presence = manager._upload_presence
            with presence._condition:
                tasks = {
                    flight.physical_future.flight_id:
                        flight.physical_future._flight.task
                    for key, flight in presence._flights.items()
                    if key.page_id in {1, 2, 3, 4, 5}
                }
            assert sorted(
                tuple(task.metadata["page_ids"])
                for task in tasks.values()
            ) == [(1, 2), (3, 4), (5,)]

            release_blocker.set()
            blocker.result(timeout=2)
            caller.join(timeout=5)
            assert not caller.is_alive()
    finally:
        release_blocker.set()
        caller.join(timeout=5)
        manager.stop()

    assert errors == {}
    assert remote_calls == [[1, 2], [3, 4], [5]]
    assert result["value"][0] == [1, 2, 3, 4, 5]
    assert validation_calls[-1] == [1, 2, 3, 4, 5]
    assert validation_calls.count([1, 2, 3, 4, 5]) == 1


def test_owner_wave_partial_submit_failure_keeps_bound_futures_authoritative():
    """A later submit failure closes only work which never got a future."""

    manager, storage = _make_manager(
        "partial-wave-submit-integration",
        # No schema means a conservative one-page physical wave.
        remote_staging_pool=SimpleNamespace(
            chunk_bytes=16, chunk_count=1, usable_bytes=16,
        ),
    )
    scheduler = manager._transfer_scheduler
    blocker_started = threading.Event()
    release_blocker = threading.Event()
    other_result = {}
    other_errors = {}
    terminal = []

    blocker = scheduler.submit(TransferTask(
        key=TransferKey(
            page_id="partial-submit-blocker",
            src_tier="lower",
            dst_tier="l1",
            resource_lane=f"{manager.name}:upload",
            namespace="test",
            name=manager.name,
        ),
        kind=TransferKind.UPLOAD,
        reason=TransferReason.DEMAND,
        execute=lambda: (
            blocker_started.set(),
            release_blocker.wait(timeout=3),
        ),
        deduplicate=False,
        batch_window_s=0,
    ))
    assert blocker_started.wait(timeout=2)

    slot_for_page = {1: 0, 3: 1}

    def fake_transaction(**call):
        slots = []
        with storage._lock:
            for page_id in call["page_ids"]:
                slot_id = storage.page_id_to_slot.get(page_id)
                if slot_id is None:
                    slot_id = slot_for_page[page_id]
                    storage.free_slots.remove(slot_id)
                    storage.page_id_is_none_slots.pop(slot_id, None)
                    storage.slot_refs[slot_id] = SlotRef(
                        slot_id=slot_id,
                        page_id=page_id,
                        compute_ref_ids={call["req_id"]},
                        last_access_time=time.time(),
                    )
                    storage.page_id_to_slot[page_id] = slot_id
                    storage.slot_valid_locations[slot_id] = {0}
                    storage._touch_page(page_id, time.time())
                else:
                    storage.slot_refs[slot_id].compute_ref_ids.add(
                        call["req_id"])
                slots.append(slot_id)
        return list(call["page_ids"]), slots

    manager._execute_match_or_alloc_transaction = fake_transaction
    presence = manager._upload_presence
    original_publish_terminal = presence.publish_terminal

    def record_terminal(ticket, outcome, **kwargs):
        terminal.append((ticket.key.page_id, outcome.status))
        return original_publish_terminal(ticket, outcome, **kwargs)

    presence.publish_terminal = record_terminal

    def run_other_owner():
        try:
            other_result["value"] = manager.match_or_alloc(
                [3], req_id="other-owner",
                transfer_reason=TransferReason.PRELOAD,
            )
        except BaseException as exc:
            other_errors["value"] = exc

    other = threading.Thread(target=run_other_owner)
    try:
        other.start()
        assert _wait_until(lambda: (
            (flight := _presence_flight(manager, 3)) is not None
            and flight.physical_future is not None
            and flight.physical_future.state is TransferState.QUEUED
        ))

        real_submit = scheduler.submit

        def fail_second_owner_wave(task):
            if tuple(task.metadata.get("page_ids", ())) == (2,):
                raise RuntimeError("synthetic second-wave submit failure")
            return real_submit(task)

        scheduler.submit = fail_second_owner_wave
        with pytest.raises(
            RuntimeError, match="synthetic second-wave submit failure",
        ):
            manager.match_or_alloc(
                [1, 2, 3],
                req_id="partial-submit-caller",
                transfer_reason=TransferReason.DEMAND,
            )

        # Page 1 already owns a bound future and must not be published early;
        # page 2 never got a future and is safely terminal; page 3's joined
        # waiter detached without cancelling the independent preload owner.
        page_one = _presence_flight(manager, 1)
        page_three = _presence_flight(manager, 3)
        assert page_one is not None
        assert page_one.state is not None
        assert page_one.outcome is None
        assert _presence_flight(manager, 2) is None
        assert (2, UploadOutcomeStatus.FAILED_SAFE) in terminal
        assert page_three is not None
        assert page_three.waiter_count == 1
        assert page_three.physical_future.shared_waiter_count == 1

        release_blocker.set()
        blocker.result(timeout=2)
        other.join(timeout=5)
        assert not other.is_alive()
        assert _wait_until(lambda: _presence_flight(manager, 1) is None)
    finally:
        release_blocker.set()
        other.join(timeout=5)
        manager.stop()

    assert other_errors == {}
    assert other_result["value"][0] == [3]
    assert storage.page_id_to_slot.get(1) == 0
    assert storage.page_id_to_slot.get(3) == 1
    assert 2 not in storage.page_id_to_slot


def test_preload_join_keeps_queued_flight_alive_after_demand_owner_timeout():
    """Demand expiry detaches one waiter; an unbounded preload still fills L1."""

    manager, storage = _make_manager("deadline-retain-integration")
    scheduler = manager._transfer_scheduler
    blocker_started = threading.Event()
    release_blocker = threading.Event()
    physical_started = threading.Event()
    physical_copies = Counter()
    physical_timeouts = []
    results = {}
    errors = {}

    blocker = scheduler.submit(TransferTask(
        key=TransferKey(
            page_id="blocker",
            src_tier="lower",
            dst_tier="l1",
            resource_lane=f"{manager.name}:upload",
            namespace="test",
            name=manager.name,
        ),
        kind=TransferKind.UPLOAD,
        reason=TransferReason.DEMAND,
        execute=lambda: (
            blocker_started.set(),
            release_blocker.wait(timeout=3),
        ),
        deduplicate=False,
        batch_window_s=0,
    ))
    assert blocker_started.wait(timeout=2)

    def fake_transaction(**call):
        page_id = call["page_ids"][0]
        physical_timeouts.append(call["timeout"])
        physical_started.set()
        with storage._lock:
            slot_id = storage.page_id_to_slot.get(page_id)
            if slot_id is None:
                physical_copies[page_id] += 1
                slot_id = 0
                storage.free_slots.remove(slot_id)
                storage.page_id_is_none_slots.pop(slot_id, None)
                storage.slot_refs[slot_id] = SlotRef(
                    slot_id=slot_id,
                    page_id=page_id,
                    compute_ref_ids={call["req_id"]},
                    last_access_time=time.time(),
                )
                storage.page_id_to_slot[page_id] = slot_id
                storage.slot_valid_locations[slot_id] = {0}
                storage._touch_page(page_id, time.time())
            else:
                storage.slot_refs[slot_id].compute_ref_ids.add(call["req_id"])
        return [page_id], [slot_id]

    manager._execute_match_or_alloc_transaction = fake_transaction

    def invoke(label, reason, timeout=None):
        try:
            results[label] = manager.match_or_alloc(
                [401],
                req_id=label,
                transfer_reason=reason,
                timeout=timeout,
            )
        except BaseException as exc:
            errors[label] = exc

    demand = threading.Thread(
        target=invoke,
        args=("short-demand", TransferReason.DEMAND, 0.20),
    )
    preload = threading.Thread(
        target=invoke,
        args=("unbounded-preload", TransferReason.PRELOAD),
    )
    try:
        demand.start()
        assert _wait_until(
            lambda: (
                (flight := _presence_flight(manager, 401)) is not None
                and flight.physical_future is not None
                and flight.physical_future.state is TransferState.QUEUED
            )
        )
        preload.start()
        assert _wait_until(
            lambda: (
                (flight := _presence_flight(manager, 401)) is not None
                and flight.waiter_count == 2
                and flight.physical_future is not None
                and flight.physical_future.shared_waiter_count == 2
            )
        )

        # Let only the demand deadline expire.  The lane remains occupied, so
        # no fake transfer can have started accidentally.
        demand.join(timeout=2)
        assert not demand.is_alive()
        assert "short-demand" in errors
        assert not physical_started.is_set()

        flight = _presence_flight(manager, 401)
        assert flight is not None
        assert flight.waiter_count == 1
        assert flight.physical_future is not None
        assert flight.physical_future.state is TransferState.QUEUED
        assert flight.physical_future.shared_waiter_count == 1
        assert flight.physical_future._flight.task.reason \
            is TransferReason.PRELOAD

        release_blocker.set()
        blocker.result(timeout=2)
        preload.join(timeout=3)
        assert not preload.is_alive()
    finally:
        release_blocker.set()
        demand.join(timeout=3)
        preload.join(timeout=3)
        manager.stop()

    assert "unbounded-preload" not in errors
    assert results["unbounded-preload"] == ([401], [0])
    assert physical_copies == Counter({401: 1})
    # First call is the shared physical owner; the second is the preload
    # caller's final canonical handoff transaction.
    assert physical_timeouts[0] == manager.upload_timeout_s


def test_late_preload_keeps_running_upload_after_demand_deadline():
    """A running fill uses the backend SLA, not its first waiter's deadline."""

    manager, storage = _make_manager(
        "running-deadline-retain-integration",
        upload_timeout_s=0.75,
    )
    physical_started = threading.Event()
    release_physical = threading.Event()
    physical_finished = threading.Event()
    physical_calls = 0
    physical_timeouts = []
    results = {}
    errors = {}

    def fake_transaction(**call):
        nonlocal physical_calls
        page_id = call["page_ids"][0]
        with storage._lock:
            slot_id = storage.page_id_to_slot.get(page_id)
        if slot_id is None:
            # This is the single shared cache-fill transaction.  Keep it
            # running past the demand deadline so PRELOAD truly joins late.
            physical_calls += 1
            physical_timeouts.append(call["timeout"])
            physical_started.set()
            assert release_physical.wait(timeout=3)
            with storage._lock:
                slot_id = storage.page_id_to_slot.get(page_id)
                if slot_id is None:
                    slot_id = 0
                    storage.free_slots.remove(slot_id)
                    storage.page_id_is_none_slots.pop(slot_id, None)
                    storage.slot_refs[slot_id] = SlotRef(
                        slot_id=slot_id,
                        page_id=page_id,
                        compute_ref_ids={call["req_id"]},
                        last_access_time=time.time(),
                    )
                    storage.page_id_to_slot[page_id] = slot_id
                    storage.slot_valid_locations[slot_id] = {0}
                    storage._touch_page(page_id, time.time())
            physical_finished.set()
        else:
            # The surviving preload's final handoff only pins the canonical
            # row; it is not another physical upload.
            with storage._lock:
                storage.slot_refs[slot_id].compute_ref_ids.add(call["req_id"])
        return [page_id], [slot_id]

    manager._execute_match_or_alloc_transaction = fake_transaction

    def invoke(label, reason, timeout=None):
        try:
            results[label] = manager.match_or_alloc(
                [402],
                req_id=label,
                transfer_reason=reason,
                timeout=timeout,
            )
        except BaseException as exc:
            errors[label] = exc

    demand = threading.Thread(
        target=invoke,
        args=("running-short-demand", TransferReason.DEMAND, 0.10),
    )
    preload = threading.Thread(
        target=invoke,
        args=("running-late-preload", TransferReason.PRELOAD),
    )
    try:
        demand.start()
        assert physical_started.wait(timeout=2)
        flight = _presence_flight(manager, 402)
        assert flight is not None
        assert flight.physical_future is not None
        assert flight.physical_future.running()

        preload.start()
        assert _wait_until(
            lambda: (
                (joined := _presence_flight(manager, 402)) is not None
                and joined.waiter_count == 2
                and joined.physical_future is not None
                and joined.physical_future.shared_waiter_count == 2
            )
        )

        demand.join(timeout=2)
        assert not demand.is_alive()
        assert "running-short-demand" in errors
        assert not physical_finished.is_set()
        assert preload.is_alive()

        flight = _presence_flight(manager, 402)
        assert flight is not None
        assert flight.waiter_count == 1
        assert flight.physical_future is not None
        assert flight.physical_future.running()
        assert flight.physical_future.shared_waiter_count == 1

        release_physical.set()
        preload.join(timeout=3)
        assert not preload.is_alive()
    finally:
        release_physical.set()
        demand.join(timeout=3)
        preload.join(timeout=3)
        manager.stop()

    assert "running-late-preload" not in errors
    assert results["running-late-preload"] == ([402], [0])
    assert physical_finished.is_set()
    assert physical_calls == 1
    assert physical_timeouts == [manager.upload_timeout_s]


def test_safe_upload_timeout_recomputes_only_for_recomputable_workload():
    """A fenced rollback is a miss only when the workload can rebuild it."""

    def run_case(recomputable: bool):
        manager, _storage = _make_manager(
            f"upload-timeout-recompute-{recomputable}",
            recomputable=recomputable,
        )
        calls = []

        def fake_transaction(**call):
            calls.append(call)
            if call["upload_context"] is not None:
                raise TransferDeadlineExceeded("physical upload SLA expired")
            assert call["known_missing_page_ids"] == {903}
            return [], [0]

        manager._execute_match_or_alloc_transaction = fake_transaction
        try:
            if recomputable:
                assert manager.match_or_alloc(
                    [903], req_id="recompute-request",
                ) == ([], [0])
                assert len(calls) == 2
            else:
                with pytest.raises(
                    TransferDeadlineExceeded,
                    match="physical upload SLA expired",
                ):
                    manager.match_or_alloc(
                        [903], req_id="non-recompute-request",
                    )
                assert len(calls) == 1
        finally:
            manager.stop()

    run_case(True)
    run_case(False)


def test_unknown_upload_completion_cannot_be_hidden_by_timeout_wrapper():
    """Any UNKNOWN cause keeps the transfer quarantined, even under timeout."""

    wrapped = TimeoutError("outer waiter timeout")
    wrapped.__cause__ = _RemoteUploadCompletionUnknownError(
        "remote writer completion is unknown"
    )
    assert not _is_safe_upload_timeout(wrapped)


def test_final_residency_validator_is_one_batch_rollback_barrier():
    """One invalid row rejects the batch and releases every acquired ref."""

    manager, storage = _make_manager("final-residency-integration")
    _bind_canonical_page(storage, 11, 0, valid_locations={0})
    _bind_canonical_page(storage, 22, 1, valid_locations=set())

    original_validator = manager._validate_canonical_resident_pages
    calls = []

    def record_batch(page_ids, slot_ids, **kwargs):
        calls.append((list(page_ids), list(slot_ids)))
        return original_validator(page_ids, slot_ids, **kwargs)

    manager._validate_canonical_resident_pages = record_batch
    try:
        with pytest.raises(RuntimeError, match="locations incomplete"):
            manager.match_or_alloc(
                [11, 22],
                req_id="batch-request",
                target_device_keys=[],
            )

        assert calls == [([11, 22], [0, 1])]
        with storage._lock:
            # Validation happens after match acquires both canonical rows, so
            # this assertion proves call-scoped rollback is all-or-nothing.
            assert "batch-request" not in storage.slot_refs[0].compute_ref_ids
            assert "batch-request" not in storage.slot_refs[1].compute_ref_ids
            assert storage.page_id_to_slot == {11: 0, 22: 1}

        # Once the final row is resident, the same whole-batch barrier passes.
        with storage._lock:
            storage.slot_valid_locations[1] = {0}
        calls.clear()
        assert manager.match_or_alloc(
            [11, 22], req_id="batch-request",
        ) == ([11, 22], [0, 1])
        assert calls == [([11, 22], [0, 1])]
    finally:
        manager.stop()


def test_running_offload_timeout_drains_physical_fence_before_returning():
    """A late running copy is fenced; timeout cannot make its slots reusable."""

    manager, _storage = _make_manager(
        "offload-timeout-integration", recomputable=False,
    )
    copy_started = threading.Event()
    release_copy = threading.Event()
    fence_complete = threading.Event()
    caller_done = threading.Event()
    observed = {}

    def blocking_offload_impl(
        self,
        page_ids,
        alloc_num=0,
        blocking=True,
        timeout=None,
        req_id="",
        acquisition_journal=None,
        transfer_context=None,
        start_tier_index=0,
    ):
        del self, page_ids, alloc_num, blocking, timeout, req_id
        del acquisition_journal, start_tier_index
        transfer_context.transition(TransferState.COPYING)
        copy_started.set()
        assert release_copy.wait(timeout=3)
        transfer_context.transition(TransferState.FENCING)
        fence_complete.set()
        return [], {}

    def call_offload():
        try:
            manager._offload([99], timeout=0.05, req_id="late-request")
        except BaseException as exc:
            observed["error"] = exc
            observed["cause"] = exc.__cause__
        finally:
            observed["fenced_when_returned"] = fence_complete.is_set()
            caller_done.set()

    caller = threading.Thread(target=call_offload)
    try:
        with mock.patch.object(
            SlotsManager, "_offload_impl", new=blocking_offload_impl,
        ):
            caller.start()
            assert copy_started.wait(timeout=2)
            # The waiter deadline has elapsed, but _offload must be blocked in
            # TransferFuture.drain until the physical executor fences.
            time.sleep(0.12)
            assert caller.is_alive()
            assert not caller_done.is_set()
            assert not fence_complete.is_set()

            release_copy.set()
            caller.join(timeout=3)
            assert not caller.is_alive()
    finally:
        release_copy.set()
        caller.join(timeout=3)
        manager.stop()

    assert isinstance(observed.get("error"), OffloadTimeoutError)
    assert "Timeout waiting" in str(observed["error"])
    assert observed["error"].expected_backpressure is False
    assert observed["fenced_when_returned"] is True


def test_non_recomputable_offload_timeout_is_expected_backpressure():
    manager, _storage = _make_manager(
        "offload-timeout-backpressure",
        recomputable=False,
    )
    started = threading.Event()
    release = threading.Event()
    blocker = manager._transfer_scheduler.submit(TransferTask(
        key=TransferKey(
            page_id="blocker",
            src_tier="l1",
            dst_tier="l2",
            resource_lane=f"{manager.name}:offload",
            namespace="test",
            name=manager.name,
        ),
        kind=TransferKind.OFFLOAD,
        reason=TransferReason.REQUEST,
        execute=lambda: (started.set(), release.wait(timeout=3)),
        deduplicate=False,
        batch_window_s=0,
    ))
    try:
        assert started.wait(timeout=2)
        with pytest.raises(OffloadTimeoutError) as captured:
            manager._offload(
                [], alloc_num=1, timeout=0.02, req_id="waiting-request",
            )
        assert captured.value.expected_backpressure is True
    finally:
        release.set()
        blocker.drain(timeout=2)
        manager.stop()


def test_offload_deadline_after_planning_stops_before_first_copy_launch():
    """Reservations are rollback-safe until the final pre-DMA deadline gate."""

    manager, l1 = _make_manager("offload-pre-copy-deadline")
    l2 = LevelStorage(
        name="offload-pre-copy-deadline-l2",
        page_count=8,
        page_size=4,
        device="cpu",
        storage_level="l2",
        tinylfu_width=64,
        tinylfu_decay=100,
    )
    manager.storages.append(l2)
    _bind_canonical_page(l1, 99, 0, valid_locations={0})
    marker = "planned-eviction"

    def plan_l1(*_args, **_kwargs):
        with l1._lock:
            l1.slot_refs[0].offloading_task_ids.add(marker)
        return ([], {}, [0], [99], [time.time()], {0: marker})

    def plan_l2(*_args, **_kwargs):
        # Expire only after all tier reservations have been planned.  The
        # pre-copy gate, rather than an earlier planning check, must stop DMA.
        time.sleep(0.03)
        return ([1], {99: 0}, [], [], [], {})

    l1.match_and_evict = plan_l1
    l2.match_and_evict = plan_l2
    l2.offload = mock.Mock(side_effect=AssertionError("copy launched"))
    context = SimpleNamespace(
        transition=lambda _state: None,
        stop_before_copy_requested=lambda: False,
    )
    try:
        with pytest.raises(
            TransferDeadlineExceeded, match="before copy launch",
        ):
            manager._offload_impl(
                page_ids=[],
                alloc_num=1,
                blocking=True,
                timeout=0.01,
                req_id="deadline-owner",
                transfer_context=context,
            )
        l2.offload.assert_not_called()
        assert not l1.slot_refs[0].offloading_task_ids
        assert l1.page_id_to_slot[99] == 0
    finally:
        manager.stop()


def test_l2_watermark_planning_inherits_l1_page_lineage():
    """A lower-tier-only cascade must not withdraw a still-resident L1 page."""

    manager, l1 = _make_manager("watermark-higher-lineage")
    l2 = LevelStorage(
        name="watermark-higher-lineage-l2",
        page_count=8,
        page_size=4,
        device="cpu",
        storage_level="l2",
        tinylfu_width=64,
        tinylfu_decay=100,
    )
    manager.storages.append(l2)
    _bind_canonical_page(l1, 707, 0, valid_locations={0})
    observed = {}

    def plan_l2(*_args, **kwargs):
        observed["prefer"] = set(kwargs.get("prefer_evict_page_ids") or ())
        return ([], {}, [], [], [], {})

    l2.match_and_evict = plan_l2
    try:
        assert manager._offload_impl(
            page_ids=[], alloc_num=0, blocking=False,
            req_id="watermark", start_tier_index=1,
        ) == ([], {})
    finally:
        manager.stop()
    assert observed["prefer"] == {707}


def test_configured_offload_timeout_caps_a_larger_request_budget():
    """The offload SLA is independent from the enclosing RPC deadline."""

    manager, _storage = _make_manager(
        "offload-policy-timeout-integration",
        offload_timeout_s=0.25,
    )
    observed = {}

    def capture_timeout(
        self,
        page_ids,
        alloc_num=0,
        blocking=True,
        timeout=None,
        req_id="",
        acquisition_journal=None,
        transfer_context=None,
        start_tier_index=0,
    ):
        del self, page_ids, alloc_num, blocking, req_id
        del acquisition_journal, transfer_context, start_tier_index
        observed["timeout"] = timeout
        return [], {}

    try:
        with mock.patch.object(
            SlotsManager, "_offload_impl", new=capture_timeout,
        ):
            assert manager._offload(
                [], timeout=30.0, req_id="request-budget",
            ) == ([], {})
    finally:
        manager.stop()

    assert 0 < observed["timeout"] <= 0.25


def test_slots_manager_has_independent_windows_for_all_transfer_kinds():
    """OFFLOAD, UPLOAD and REMOTE_COPY_TO each honor their own wave window."""

    manager, _storage = _make_manager(
        "batch-window-integration",
        offload_batch_window_ms=1.25,
        upload_batch_window_ms=2.5,
        remote_copy_batch_window_ms=7.75,
        watermark_trigger_free_ratio=0.12,
        watermark_target_free_ratio=0.28,
        watermark_interval_s=0.5,
        watermark_max_slots_per_task=17,
    )
    expected = {
        TransferKind.OFFLOAD: 0.00125,
        TransferKind.UPLOAD: 0.0025,
        TransferKind.REMOTE_COPY_TO: 0.00775,
    }
    try:
        assert manager.transfer_batch_windows == pytest.approx(expected)
        controller = manager.start_watermark_offload()
        assert controller.policy.trigger_free_ratio == pytest.approx(0.12)
        assert controller.policy.target_free_ratio == pytest.approx(0.28)
        assert controller.policy.interval_s == pytest.approx(0.5)
        assert controller.policy.max_slots_per_task == 17
        for kind, window_s in expected.items():
            task = TransferTask(
                key=TransferKey(
                    page_id=kind.value,
                    src_tier="src",
                    dst_tier="dst",
                    resource_lane=f"{manager.name}:{kind.value}",
                    namespace="test",
                    name=manager.name,
                ),
                kind=kind,
                reason=(
                    TransferReason.WATERMARK
                    if kind is TransferKind.OFFLOAD
                    else TransferReason.PRELOAD
                ),
                execute=lambda: None,
            )
            assert manager._transfer_scheduler._batch_window(task) \
                == pytest.approx(window_s)
    finally:
        manager.stop()


def test_watermark_runtime_gate_requires_strict_two_sided_metadata():
    manager, _storage = _make_manager(
        "unsafe-watermark-runtime",
        offload_metadata_strict=False,
    )
    try:
        with pytest.raises(RuntimeError, match="offload_metadata_strict=true"):
            manager.start_watermark_offload()
    finally:
        manager.stop()

    # A workload-level alternate-provider policy fails closed if a custom
    # executor has no two-sided provider metadata bridge.
    manager, l1 = _make_manager(
        "missing-alternate-provider-bridge-runtime",
        offload_metadata_strict=True,
        recomputable=False,
    )
    l2 = LevelStorage(
        name="missing-alternate-provider-bridge-runtime-l2",
        page_count=8,
        page_size=4,
        device="cpu",
        storage_level="l2",
        tinylfu_width=64,
        tinylfu_decay=100,
    )
    manager.storages.append(l2)
    manager._meta_server_public_fn = None
    context = SimpleNamespace(
        task=SimpleNamespace(
            reason=TransferReason.WATERMARK,
            metadata={},
        ),
    )
    try:
        with pytest.raises(RuntimeError, match="complete provider"):
            manager._offload_impl(
                [],
                alloc_num=1,
                blocking=False,
                req_id="unsafe-custom-watermark",
                transfer_context=context,
            )
        assert len(l1.free_slots) == l1.total_slots
    finally:
        manager.stop()

    manager = SlotsManager(
        "one-sided-watermark-runtime",
        "l1",
        meta_server_can_evict_fn=(
            lambda _name, page_ids, count, **_ignored:
            list(page_ids[:count])
        ),
        offload_metadata_strict=True,
        register_interval=0,
        transfer_batch_window_ms=0,
    )
    try:
        with pytest.raises(RuntimeError, match="provider republish callback"):
            manager.start_watermark_offload()
    finally:
        manager.stop()


def test_request_l1_offload_rejects_partial_provider_metadata_bridge():
    """No Redis-aware request may reclaim L1 with a one-sided bridge."""

    def assert_rejected(name, *, withdraw, publish, empty_layout=False):
        manager, l1 = _make_manager(
            name,
            meta_server_can_evict_fn=withdraw,
            meta_server_public_fn=publish,
            offload_metadata_strict=True,
        )
        if empty_layout:
            l1.paged_memory_list = []
            l1.group_layout_id = None
        try:
            with pytest.raises(RuntimeError, match="complete provider"):
                manager._offload_impl(
                    [], alloc_num=1, blocking=False, req_id=name,
                )
            assert len(l1.free_slots) == l1.total_slots
            if isinstance(withdraw, mock.Mock):
                withdraw.assert_not_called()
            if isinstance(publish, mock.Mock):
                publish.assert_not_called()
        finally:
            manager.stop()

    assert_rejected(
        "request-withdraw-only",
        withdraw=mock.Mock(return_value=[]),
        publish=None,
    )
    assert_rejected(
        "request-publish-only",
        withdraw=None,
        publish=mock.Mock(),
    )
    assert_rejected(
        "request-empty-layout",
        withdraw=mock.Mock(return_value=[]),
        publish=mock.Mock(),
        empty_layout=True,
    )

    # A local-only pool does not trip the new bridge guard. Its pre-existing
    # deepest-tier contract still requires an eviction arbiter callback.
    manager, l1 = _make_manager(
        "request-local-only",
        meta_server_can_evict_fn=None,
        meta_server_public_fn=None,
        offload_metadata_strict=True,
    )
    try:
        with pytest.raises(AssertionError, match="is_last=True requires"):
            manager._offload_impl(
                [], alloc_num=1, blocking=False, req_id="local-only",
            )
    finally:
        manager.stop()


def test_watermark_scans_past_unique_lru_and_rechecks_before_commit():
    """Cold unique pages cannot starve one partial redundant candidate."""

    metadata_calls = []
    eligible_page = 107

    def metadata(_name, page_ids, count, **kwargs):
        metadata_calls.append((list(page_ids), count, dict(kwargs)))
        if kwargs.get("validate_only"):
            return [eligible_page] if eligible_page in page_ids else []
        return list(page_ids[:count])

    manager, l1 = _make_manager(
        "watermark-alternate-scan",
        meta_server_can_evict_fn=metadata,
        offload_metadata_strict=True,
        recomputable=False,
    )
    l2 = LevelStorage(
        name="watermark-alternate-scan-l2",
        page_count=8,
        page_size=4,
        device="cpu",
        storage_level="l2",
        tinylfu_width=64,
        tinylfu_decay=100,
    )
    manager.storages.append(l2)
    for slot_id, page_id in enumerate(range(100, 108)):
        _bind_canonical_page(l1, page_id, slot_id)

    def fake_offload(
        page_ids,
        slots,
        last_access_times,
        _pre_paged_memories,
        _cur_slots,
        _stream,
        **_kwargs,
    ):
        def commit(_wait_stream):
            with l2._slot_available_cond:
                for page_id, slot_id, access_time in zip(
                        page_ids, slots, last_access_times):
                    ref = l2.slot_refs[slot_id]
                    ref.page_id = page_id
                    ref.last_access_time = access_time
                    l2.page_id_to_slot[page_id] = slot_id
                    l2.page_id_is_none_slots.pop(slot_id, None)
                    l2._touch_page(page_id, access_time)
                l2._slot_available_cond.notify_all()

        return commit

    l2.offload = fake_offload

    # Ask for two slots while only one page is redundant.  Maintenance should
    # commit that one-page partial result instead of failing the whole task.
    task = manager._build_watermark_task("l1", desired_free_slots=2)
    try:
        future = manager._transfer_scheduler.submit(task)
        future.result(timeout=3)
    finally:
        manager.stop()

    assert eligible_page not in l1.page_id_to_slot, (
        metadata_calls, task.metadata, l1.page_id_to_slot)
    assert set(range(100, 107)).issubset(l1.page_id_to_slot)
    assert task.metadata["watermark_provider_candidates"] == 8
    assert task.metadata["watermark_provider_eligible"] == 1
    assert task.metadata["watermark_provider_skipped"] == 7
    validate_calls = [
        call for call in metadata_calls if call[2].get("validate_only")
    ]
    commit_calls = [
        call for call in metadata_calls
        if call[2].get("require_alternate_provider")
        and not call[2].get("validate_only")
    ]
    assert len(validate_calls) == 1
    assert validate_calls[0][0] == list(range(100, 108))
    assert commit_calls
    assert commit_calls[-1][0] == [eligible_page]
    assert commit_calls[-1][2].get("all_or_none") is True


def test_watermark_never_fast_frees_unique_l1_backed_in_l2():
    """Lower-tier durability is not an alternate remote L1 provider."""

    def unique_provider(_name, page_ids, _count, **kwargs):
        if kwargs.get("validate_only"):
            return []
        raise AssertionError("unique provider must not reach destructive ACK")

    manager, l1 = _make_manager(
        "watermark-lower-only-is-not-provider",
        meta_server_can_evict_fn=unique_provider,
        offload_metadata_strict=True,
        recomputable=False,
    )
    l2 = LevelStorage(
        name="watermark-lower-only-is-not-provider-l2",
        page_count=8,
        page_size=4,
        device="cpu",
        storage_level="l2",
        tinylfu_width=64,
        tinylfu_decay=100,
    )
    manager.storages.append(l2)
    for slot_id, page_id in enumerate(range(200, 208)):
        _bind_canonical_page(l1, page_id, slot_id)
    _bind_canonical_page(l2, 200, 0)

    # The internal candidate contract itself must route lower-backed pages to
    # watermark validation instead of the ordinary no-copy fast-free list.
    with l1._lock:
        free_pages, guarded_pages = l1._evict_candidates_ordered(
            1,
            excluded_page_ids=set(),
            prefer_evict_page_ids={200},
            scan_all=True,
        )
    assert free_pages == []
    assert 200 in guarded_pages

    task = manager._build_watermark_task("l1", desired_free_slots=1)
    try:
        future = manager._transfer_scheduler.submit(task)
        assert future.result(timeout=3) == ([], {})
    finally:
        manager.stop()

    assert l1.page_id_to_slot[200] == 0
    assert l2.page_id_to_slot[200] == 0
    assert task.metadata["watermark_provider_eligible"] == 0
    assert task.metadata["watermark_provider_skipped"] == 8
    assert task.metadata["watermark_made_progress"] is False


def test_unique_provider_ticks_back_off_without_failures_or_lane_leaks():
    validate_calls = 0

    def unique_provider(_name, _page_ids, _count, **kwargs):
        nonlocal validate_calls
        if kwargs.get("validate_only"):
            validate_calls += 1
            return []
        raise AssertionError("unique provider must not reach destructive ACK")

    manager, l1 = _make_manager(
        "watermark-unique-backoff",
        meta_server_can_evict_fn=unique_provider,
        offload_metadata_strict=True,
        recomputable=False,
    )
    l2 = LevelStorage(
        name="watermark-unique-backoff-l2",
        page_count=8,
        page_size=4,
        device="cpu",
        storage_level="l2",
        tinylfu_width=64,
        tinylfu_decay=100,
    )
    manager.storages.append(l2)
    for slot_id, page_id in enumerate(range(300, 308)):
        _bind_canonical_page(l1, page_id, slot_id)

    try:
        manager.start_watermark_offload(
            trigger_free_ratio=0.10,
            target_free_ratio=0.20,
            interval_s=0.01,
            max_slots_per_task=2,
        )
        assert _wait_until(lambda: validate_calls >= 1)
        assert _wait_until(
            lambda: manager._transfer_scheduler.snapshot()["flights"] == 0)
        # The 1s no-progress backoff must absorb many 10ms controller ticks.
        time.sleep(0.12)
        snapshot = manager._transfer_scheduler.snapshot()
        assert validate_calls == 1
        assert snapshot["flights"] == 0
        assert snapshot["states"] == {}
        assert set(l1.page_id_to_slot) == set(range(300, 308))
        assert not l2.page_id_to_slot
        assert all(
            not ref.offloading_task_ids
            for ref in l1.slot_refs.values()
        )
    finally:
        manager.stop()


def test_relaxed_watermark_withdraws_without_alternate_provider_probe():
    """Recomputable workloads still withdraw Redis metadata before reuse."""

    metadata_calls = []

    def metadata(_name, page_ids, count, **kwargs):
        metadata_calls.append((list(page_ids), count, dict(kwargs)))
        return list(page_ids[:count])

    manager, l1 = _make_manager(
        "watermark-relaxed-provider",
        meta_server_can_evict_fn=metadata,
        offload_metadata_strict=True,
        recomputable=True,
    )
    l2 = LevelStorage(
        name="watermark-relaxed-provider-l2",
        page_count=8,
        page_size=4,
        device="cpu",
        storage_level="l2",
        tinylfu_width=64,
        tinylfu_decay=100,
    )
    manager.storages.append(l2)
    _bind_canonical_page(l1, 350, 0)

    def fake_offload(
        page_ids,
        slots,
        last_access_times,
        _pre_paged_memories,
        _cur_slots,
        _stream,
        **_kwargs,
    ):
        def commit(_wait_stream):
            with l2._slot_available_cond:
                for page_id, slot_id, access_time in zip(
                        page_ids, slots, last_access_times):
                    ref = l2.slot_refs[slot_id]
                    ref.page_id = page_id
                    ref.last_access_time = access_time
                    l2.page_id_to_slot[page_id] = slot_id
                    l2.page_id_is_none_slots.pop(slot_id, None)
                    l2._touch_page(page_id, access_time)
                l2._slot_available_cond.notify_all()

        return commit

    l2.offload = fake_offload
    task = manager._build_watermark_task("l1", desired_free_slots=1)
    try:
        manager._transfer_scheduler.submit(task).result(timeout=3)
    finally:
        manager.stop()

    assert 350 not in l1.page_id_to_slot
    assert 350 in l2.page_id_to_slot
    assert metadata_calls
    assert all(not call[2].get("validate_only") for call in metadata_calls)
    assert all(
        not call[2].get("require_alternate_provider")
        for call in metadata_calls
    )
    assert metadata_calls[-1][2].get("all_or_none") is True


def test_request_offload_rechecks_alternate_provider_after_copy():
    metadata_calls = []

    def metadata(_name, page_ids, count, **kwargs):
        metadata_calls.append((list(page_ids), count, dict(kwargs)))
        return list(page_ids[:count])

    manager, l1 = _make_manager(
        "request-alternate-provider",
        meta_server_can_evict_fn=metadata,
        offload_timeout_s=1,
        offload_metadata_strict=True,
        recomputable=False,
    )
    l2 = LevelStorage(
        name="request-alternate-provider-l2",
        page_count=8,
        page_size=4,
        device="cpu",
        storage_level="l2",
        tinylfu_width=64,
        tinylfu_decay=100,
    )
    manager.storages.append(l2)
    for slot_id, page_id in enumerate(range(351, 359)):
        _bind_canonical_page(l1, page_id, slot_id)

    def fake_offload(
        page_ids,
        slots,
        last_access_times,
        _pre_paged_memories,
        _cur_slots,
        _stream,
        **_kwargs,
    ):
        def commit(_wait_stream):
            with l2._slot_available_cond:
                for page_id, slot_id, access_time in zip(
                        page_ids, slots, last_access_times):
                    ref = l2.slot_refs[slot_id]
                    ref.page_id = page_id
                    ref.last_access_time = access_time
                    l2.page_id_to_slot[page_id] = slot_id
                    l2.page_id_is_none_slots.pop(slot_id, None)
                    l2._touch_page(page_id, access_time)
                l2._slot_available_cond.notify_all()

        return commit

    l2.offload = fake_offload
    try:
        slots, missing = manager._offload(
            [], alloc_num=1, timeout=1, req_id="foreground-request",
        )
    finally:
        manager.stop()

    assert slots == [0]
    assert missing == {}
    assert 351 not in l1.page_id_to_slot
    assert set(range(352, 359)).issubset(l1.page_id_to_slot)
    assert 351 in l2.page_id_to_slot
    validate_calls = [
        call for call in metadata_calls if call[2].get("validate_only")
    ]
    commit_calls = [
        call for call in metadata_calls
        if call[2].get("require_alternate_provider")
        and not call[2].get("validate_only")
    ]
    assert len(validate_calls) == 1
    assert validate_calls[0][0] == list(range(351, 359))
    assert len(commit_calls) == 1
    assert commit_calls[0][0] == [351]
    assert commit_calls[0][2].get("all_or_none") is True


def test_watermark_validate_only_rechecks_slot_identity_after_unlocked_probe():
    """A page/slot ABA during Redis validation must not offload new bytes."""

    storage = LevelStorage(
        name="watermark-validate-aba-l1",
        page_count=1,
        page_size=4,
        device="cpu",
        storage_level="l1",
        tinylfu_width=64,
        tinylfu_decay=100,
    )
    _bind_canonical_page(storage, 400, 0)

    def validate(_name, page_ids, _count):
        assert page_ids == [400]
        # _evict_and_wait releases its condition around this callback.  Mimic
        # another allocator recycling the same physical slot for a new page
        # before the metadata response arrives.
        with storage._slot_available_cond:
            del storage.page_id_to_slot[400]
            storage._multi_lru.remove(400)
            storage.slot_refs[0] = SlotRef(
                slot_id=0,
                page_id=401,
                last_access_time=time.time(),
            )
            storage.page_id_to_slot[401] = 0
            storage._touch_page(401, time.time())
        return [400]

    setattr(validate, "_provider_validate_only", True)
    with storage._slot_available_cond:
        result = storage._evict_and_wait(
            1,
            blocking=False,
            meta_server_can_evict_fn=validate,
            allow_partial=True,
        )

    assert result == ([], [], [], {})
    assert storage.page_id_to_slot == {401: 0}
    assert storage.slot_refs[0].page_id == 401
    assert not storage.slot_refs[0].offloading_task_ids


def test_watermark_task_demotes_deficit_after_accounting_for_existing_free_slots():
    """Watermark deficit is victims-to-free, not allocator alloc_num."""

    manager, l1 = _make_manager("watermark-reservation-integration")
    l2 = LevelStorage(
        name="watermark-reservation-integration-l2",
        page_count=8,
        page_size=4,
        device="cpu",
        storage_level="l2",
        tinylfu_width=64,
        tinylfu_decay=100,
    )
    manager.storages.append(l2)
    # Leave two existing free slots and six evictable canonical rows.
    for slot_id, page_id in zip(range(2, 8), range(100, 106)):
        _bind_canonical_page(l1, page_id, slot_id)
    observed = {}

    def fake_impl(_self, **kwargs):
        observed.update(kwargs)
        return ([], {})

    task = manager._build_watermark_task("l1", desired_free_slots=3)
    context = SimpleNamespace(
        task=task,
        transition=lambda _state: None,
    )
    try:
        with mock.patch.object(SlotsManager, "_offload_impl", new=fake_impl):
            assert task.execute(context) == ([], {})
    finally:
        manager.stop()

    # Watermark passes a victim count.  Existing free slots are not part of
    # its synthetic allocation and remain available to foreground requests.
    assert observed["alloc_num"] == 3
    assert observed["start_tier_index"] == 0


def test_watermark_keeps_existing_free_slots_visible_during_validation():
    """Victim planning must not quarantine unrelated free capacity."""

    validation_started = threading.Event()
    release_validation = threading.Event()
    metadata_calls = []

    def metadata(_name, page_ids, count, **kwargs):
        metadata_calls.append((list(page_ids), count, dict(kwargs)))
        if kwargs.get("validate_only"):
            validation_started.set()
            assert release_validation.wait(timeout=3)
        return list(page_ids[:count])

    manager, l1 = _make_manager(
        "watermark-victim-only-integration",
        meta_server_can_evict_fn=metadata,
        offload_metadata_strict=True,
        recomputable=False,
    )
    l2 = LevelStorage(
        name="watermark-victim-only-integration-l2",
        page_count=8,
        page_size=4,
        device="cpu",
        storage_level="l2",
        tinylfu_width=64,
        tinylfu_decay=100,
    )
    manager.storages.append(l2)
    # Two slots start free; the six remaining rows are redundant, evictable
    # L1 providers.  The requested three demotions target free=5.
    for slot_id, page_id in zip(range(2, 8), range(600, 606)):
        _bind_canonical_page(l1, page_id, slot_id)

    def fake_offload(
        page_ids,
        slots,
        last_access_times,
        _pre_paged_memories,
        _cur_slots,
        _stream,
        **_kwargs,
    ):
        def commit(_wait_stream):
            with l2._slot_available_cond:
                for page_id, slot_id, access_time in zip(
                        page_ids, slots, last_access_times):
                    ref = l2.slot_refs[slot_id]
                    ref.page_id = page_id
                    ref.last_access_time = access_time
                    l2.page_id_to_slot[page_id] = slot_id
                    l2.page_id_is_none_slots.pop(slot_id, None)
                    l2._touch_page(page_id, access_time)
                l2._slot_available_cond.notify_all()

        return commit

    l2.offload = fake_offload
    task = manager._build_watermark_task("l1", desired_free_slots=3)
    future = manager._transfer_scheduler.submit(task)
    try:
        assert validation_started.wait(timeout=2)

        # The Redis callback is blocked outside the storage condition.  A
        # real foreground allocation must still acquire one of the two slots
        # that was free before watermark planning began.
        foreground = l1.match_and_evict(
            [],
            1,
            [],
            True,
            False,
            time.time(),
            "foreground-during-watermark",
            blocking=False,
        )
        assert foreground[0][0] in {0, 1}
        assert len(l1.free_slots) == 1
        l1.free_compute_refs(
            foreground[0], "foreground-during-watermark")
        assert set(l1.free_slots) == {0, 1}

        release_validation.set()
        future.result(timeout=3)
    finally:
        release_validation.set()
        manager.stop()

    # Only the requested deficit was demoted; the two original free slots
    # were never owned by the maintenance request.
    assert len(l1.free_slots) == 5
    assert len(l1.page_id_to_slot) == 3
    assert len(l2.page_id_to_slot) == 3
    validate_calls = [
        call for call in metadata_calls if call[2].get("validate_only")
    ]
    commit_calls = [
        call for call in metadata_calls
        if call[2].get("require_alternate_provider")
        and not call[2].get("validate_only")
    ]
    assert len(validate_calls) == 1
    assert len(commit_calls) == 1
    assert len(commit_calls[0][0]) == 3


def test_queued_watermark_skips_when_free_capacity_reaches_original_target():
    """An admitted maintenance task re-samples water level before mutation."""

    manager, l1 = _make_manager("watermark-stale-deficit-integration")
    l2 = LevelStorage(
        name="watermark-stale-deficit-integration-l2",
        page_count=8,
        page_size=4,
        device="cpu",
        storage_level="l2",
        tinylfu_width=64,
        tinylfu_decay=100,
    )
    manager.storages.append(l2)
    # Build-time water level: free=2, desired deficit=3, absolute target=5.
    for slot_id, page_id in zip(range(2, 8), range(500, 506)):
        _bind_canonical_page(l1, page_id, slot_id)
    initial = manager._watermark_snapshot("l1")
    assert initial.free_slots == 2

    scheduler = manager._transfer_scheduler
    blocker_started = threading.Event()
    release_blocker = threading.Event()
    blocker = scheduler.submit(TransferTask(
        key=TransferKey(
            page_id="watermark-blocker",
            src_tier="l1",
            dst_tier="l2",
            resource_lane=f"{manager.name}:offload",
            namespace="test",
            name=manager.name,
        ),
        kind=TransferKind.OFFLOAD,
        reason=TransferReason.DEMAND,
        execute=lambda: (
            blocker_started.set(),
            release_blocker.wait(timeout=3),
        ),
        deduplicate=False,
        batch_window_s=0,
    ))
    assert blocker_started.wait(timeout=2)

    task = manager._build_watermark_task("l1", desired_free_slots=3)
    watermark = scheduler.submit(task)
    assert _wait_until(lambda: watermark.state is TransferState.QUEUED)

    # Foreground releases satisfy the original free=5 target while the
    # watermark intent is still queued.  The worker must not demote three more
    # pages based on the stale build-time deficit.
    with l1._lock:
        for slot_id in (2, 3, 4):
            page_id = l1.slot_refs[slot_id].page_id
            l1.page_id_to_slot.pop(page_id, None)
            l1.slot_refs[slot_id] = SlotRef(slot_id=slot_id)
            l1.page_id_is_none_slots[slot_id] = None
            l1.slot_valid_locations.pop(slot_id, None)
            l1._multi_lru.remove(page_id)
            l1.free_slots.append(slot_id)
    assert manager._watermark_snapshot("l1").free_slots == 5

    offload_impl = mock.Mock(return_value=([], {}))
    try:
        with mock.patch.object(
            SlotsManager, "_offload_impl", new=offload_impl,
        ):
            release_blocker.set()
            blocker.result(timeout=2)
            assert watermark.result(timeout=2) == ([], {})
    finally:
        release_blocker.set()
        manager.stop()

    offload_impl.assert_not_called()


def test_close_before_claim_releases_mixed_hit_preflight_pin():
    """A stopped presence registry cannot strand an already-pinned L1 hit."""

    manager, storage = _make_manager("claim-close-cleanup-integration")
    _bind_canonical_page(
        storage, 10, 0, valid_locations={0}, compute_refs={"baseline"},
    )
    manager._upload_presence.close()
    try:
        with pytest.raises(UploadRegistryClosed):
            manager.match_or_alloc([10, 20], req_id="closing-request")

        with storage._lock:
            assert storage.slot_refs[0].compute_ref_ids == {"baseline"}
            assert all(
                not any(ref_id.startswith("__upload_preflight__:")
                        for ref_id in ref.compute_ref_ids)
                for ref in storage.slot_refs.values()
            )
        assert _presence_flight(manager, 20) is None
    finally:
        manager.stop()


def test_partial_local_replica_bypasses_upload_presence_and_releases_pin():
    """A canonical L1 page fills its peer replica in the native transaction."""

    manager, storage = _make_manager("partial-local-replica-fast-path")
    storage.data_identity_groups = lambda: [[0, 1]]
    _bind_canonical_page(
        storage, 10, 0, valid_locations={0}, compute_refs={"baseline"},
    )
    manager._resolve_device_indices = lambda _keys: {1}
    manager._upload_presence.claim = mock.Mock(
        side_effect=AssertionError("local replica fill must not claim upload presence")
    )

    def native_transaction(**call):
        with storage._lock:
            ref_ids = storage.slot_refs[0].compute_ref_ids
            assert "baseline" in ref_ids
            assert any(
                ref_id.startswith("__upload_preflight__:") for ref_id in ref_ids
            )
        return list(call["page_ids"]), [0]

    manager._execute_match_or_alloc_transaction = mock.Mock(
        side_effect=native_transaction
    )
    try:
        assert manager.match_or_alloc(
            [10], req_id="reader", target_device_keys=["device:1"]
        ) == ([10], [0])
        manager._upload_presence.claim.assert_not_called()
        manager._execute_match_or_alloc_transaction.assert_called_once()
        with storage._lock:
            assert storage.slot_refs[0].compute_ref_ids == {"baseline"}
    finally:
        manager.stop()


def test_partial_tp_shard_keeps_upload_admission():
    """A missing non-equivalent shard is an upload, not a local replica fill."""

    manager, storage = _make_manager("partial-tp-shard-upload-path")
    storage.data_identity_groups = lambda: [[0], [1]]
    _bind_canonical_page(
        storage, 10, 0, valid_locations={0}, compute_refs={"baseline"},
    )
    manager._resolve_device_indices = lambda _keys: {1}
    manager._upload_presence.claim = mock.Mock(
        side_effect=RuntimeError("upload presence reached")
    )
    try:
        with pytest.raises(RuntimeError, match="upload presence reached"):
            manager.match_or_alloc(
                [10], req_id="reader", target_device_keys=["device:1"]
            )
        manager._upload_presence.claim.assert_called_once()
        with storage._lock:
            assert storage.slot_refs[0].compute_ref_ids == {"baseline"}
    finally:
        manager.stop()


def test_ready_revalidation_failure_releases_residency_preflight_pin():
    """A layout change after residency pinning cannot strand the pin."""

    manager, storage = _make_manager("ready-revalidation-pin-cleanup")
    calls = 0

    def fake_transaction(**call):
        nonlocal calls
        calls += 1
        page_id = call["page_ids"][0]
        if calls == 1:
            _bind_canonical_page(
                storage,
                page_id,
                0,
                valid_locations={0},
                compute_refs={call["req_id"]},
            )
        else:
            with storage._lock:
                assert not any(
                    ref_id.startswith("__upload_preflight__:")
                    for ref in storage.slot_refs.values()
                    for ref_id in ref.compute_ref_ids
                )
        return [page_id], [0]

    original_ensure = manager._ensure_slots_resident

    def pin_then_change_layout(*args, **kwargs):
        result = original_ensure(*args, **kwargs)
        if result:
            with storage._lock:
                storage._layout_schema_epoch += 1
        return result

    manager._execute_match_or_alloc_transaction = fake_transaction
    manager._ensure_slots_resident = pin_then_change_layout
    try:
        assert manager.match_or_alloc([501], req_id="caller") == ([501], [0])
        assert calls == 2
        with storage._lock:
            assert all(
                not any(
                    ref_id.startswith("__upload_preflight__:")
                    for ref_id in ref.compute_ref_ids
                )
                for ref in storage.slot_refs.values()
            )
    finally:
        manager.stop()


def test_partial_claim_failure_terminalizes_owner_and_wakes_external_joiner():
    """A batch claim failure closes earlier owners before propagating error."""

    manager, storage = _make_manager("partial-claim-cleanup-integration")
    _bind_canonical_page(
        storage, 10, 0, valid_locations={0}, compute_refs={"baseline"},
    )
    presence = manager._upload_presence
    original_claim = presence.claim
    observed = {}
    claim_count = 0

    def fail_second_claim(key, **kwargs):
        nonlocal claim_count
        claim_count += 1
        if claim_count == 2:
            raise UploadRegistryClosed("closed during batch claim")
        owner = original_claim(key, **kwargs)
        observed["owner"] = owner
        observed["external_joiner"] = original_claim(
            key,
            reason=TransferReason.PRELOAD,
            deadline=None,
            required_locations=kwargs["required_locations"],
        )
        return owner

    presence.claim = fail_second_claim
    try:
        with pytest.raises(
            UploadRegistryClosed, match="closed during batch claim",
        ) as raised:
            manager.match_or_alloc(
                [10, 21, 22], req_id="partial-claim-request",
            )

        outcome = observed["external_joiner"].wait(timeout=0.2)
        assert outcome.status is UploadOutcomeStatus.FAILED_SAFE
        assert outcome.error is raised.value
        assert observed["owner"].wait(timeout=0.2) is outcome
        assert _presence_flight(manager, 21) is None
        assert _presence_flight(manager, 22) is None
        with storage._lock:
            assert storage.slot_refs[0].compute_ref_ids == {"baseline"}
            assert all(
                not any(ref_id.startswith("__upload_preflight__:")
                        for ref_id in ref.compute_ref_ids)
                for ref in storage.slot_refs.values()
            )
    finally:
        manager.stop()


def test_scheduler_shutdown_submit_failure_closes_every_owner_and_pin():
    """Submit rejection terminalizes all claims without allocator residue."""

    manager, storage = _make_manager("submit-shutdown-cleanup-integration")
    _bind_canonical_page(
        storage, 10, 0, valid_locations={0}, compute_refs={"baseline"},
    )
    presence = manager._upload_presence
    original_claim = presence.claim
    owners = []
    external_joiners = []

    def record_owner_and_joiner(key, **kwargs):
        owner = original_claim(key, **kwargs)
        owners.append(owner)
        external_joiners.append(original_claim(
            key,
            reason=TransferReason.PRELOAD,
            deadline=None,
            required_locations=kwargs["required_locations"],
        ))
        return owner

    presence.claim = record_owner_and_joiner
    manager._transfer_scheduler.shutdown(wait=True)
    try:
        with pytest.raises(RuntimeError, match="shutting down") as raised:
            manager.match_or_alloc(
                [10, 31, 32], req_id="submit-shutdown-request",
            )

        assert len(owners) == 2
        assert len(external_joiners) == 2
        for page_id, owner, joiner in zip(
            (31, 32), owners, external_joiners,
        ):
            outcome = joiner.wait(timeout=0.2)
            assert outcome.status is UploadOutcomeStatus.FAILED_SAFE
            assert outcome.error is raised.value
            assert owner.wait(timeout=0.2) is outcome
            assert _presence_flight(manager, page_id) is None

        with storage._lock:
            assert storage.slot_refs[0].compute_ref_ids == {"baseline"}
            assert all(
                not any(
                    ref_id.startswith("__upload_preflight__:")
                    or ref_id.startswith("__upload_owner__:")
                    for ref_id in ref.compute_ref_ids
                )
                for ref in storage.slot_refs.values()
            )
        assert manager._upload_in_flight == {}
    finally:
        manager.stop()
