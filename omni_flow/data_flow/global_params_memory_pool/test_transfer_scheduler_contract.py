"""CPU-only contracts for the unified global-parameter transfer scheduler.

These tests deliberately exercise scheduling rather than tensor movement.  A
real OFFLOAD/UPLOAD/REMOTE_COPY_TO executor can therefore reuse the same
coalescing, deadline, dependency and lane semantics without requiring CUDA in
the scheduler test suite.
"""

from concurrent.futures import CancelledError, Future
import threading
import time

import pytest

from omni_flow.data_flow.global_params_memory_pool.transfer_scheduler import (
    TransferDeadlineExceeded,
    TransferKey,
    TransferKind,
    TransferReason,
    TransferScheduler,
    TransferState,
    TransferTask,
    WatermarkOffloadController,
    WatermarkPolicy,
    WatermarkSnapshot,
)


_NAMESPACE = "global-params"
_NAME = "request-cache"


def _key(
    page_id: int,
    source_tier: str,
    destination_tier: str,
    resource_lane: str,
) -> TransferKey:
    return TransferKey(
        namespace=_NAMESPACE,
        name=_NAME,
        page_id=page_id,
        src_tier=source_tier,
        dst_tier=destination_tier,
        schema_epoch=7,
        resource_lane=resource_lane,
    )


def _task(
    *,
    key: TransferKey,
    kind: TransferKind,
    reason: TransferReason,
    execute,
    deadline=None,
    dependencies=(),
    coalesce_key=None,
) -> TransferTask:
    return TransferTask(
        key=key,
        kind=kind,
        reason=reason,
        execute=execute,
        deadline=deadline,
        dependencies=dependencies,
        coalesce_key=coalesce_key,
        deduplicate=True,
        metadata={"test": True},
    )


def _shutdown(scheduler: TransferScheduler, *events: threading.Event) -> None:
    # Always release deliberately blocked callbacks before joining workers.
    for event in events:
        event.set()
    scheduler.shutdown(wait=True)


def test_offload_request_promotes_and_coalesces_watermark_work() -> None:
    """Request eviction wins over watermark work without copying twice."""

    scheduler = TransferScheduler(worker_counts={"pcie:0:d2h": 1})
    blocker_started = threading.Event()
    release_blocker = threading.Event()
    order = []

    def block_lane():
        blocker_started.set()
        assert release_blocker.wait(timeout=2)

    def copy_page(page_id):
        def execute():
            order.append(page_id)
            return f"offloaded-{page_id}"

        return execute

    blocker = scheduler.submit(_task(
        key=_key(0, "l1", "l2", "pcie:0:d2h"),
        kind=TransferKind.OFFLOAD,
        reason=TransferReason.REQUEST,
        execute=block_lane,
    ))
    assert blocker_started.wait(timeout=2)

    # Page 2 entered first.  Page 1 is initially background work, then a
    # request joins that flight and must promote it ahead of page 2.
    page_2 = scheduler.submit(_task(
        key=_key(2, "l1", "l2", "pcie:0:d2h"),
        kind=TransferKind.OFFLOAD,
        reason=TransferReason.WATERMARK,
        execute=copy_page(2),
    ))
    page_1_background = scheduler.submit(_task(
        key=_key(1, "l1", "l2", "pcie:0:d2h"),
        kind=TransferKind.OFFLOAD,
        reason=TransferReason.WATERMARK,
        execute=copy_page(1),
    ))
    page_1_request = scheduler.submit(_task(
        key=_key(1, "l1", "l2", "pcie:0:d2h"),
        kind=TransferKind.OFFLOAD,
        reason=TransferReason.REQUEST,
        execute=copy_page(1),
        deadline=time.monotonic() + 2,
    ))

    try:
        release_blocker.set()
        blocker.result(timeout=2)
        assert page_1_request.result(timeout=2) == "offloaded-1"
        assert page_1_background.result(timeout=2) == "offloaded-1"
        assert page_2.result(timeout=2) == "offloaded-2"
    finally:
        _shutdown(scheduler, release_blocker)

    assert order == [1, 2]


def test_expired_offload_waiter_does_not_start_a_queued_copy() -> None:
    """A deadline is checked before copy admission, not after mutation."""

    scheduler = TransferScheduler(worker_counts={"pcie:0:d2h": 1})
    blocker_started = threading.Event()
    release_blocker = threading.Event()
    expired_copy_ran = threading.Event()

    def block_lane():
        blocker_started.set()
        assert release_blocker.wait(timeout=2)

    blocker = scheduler.submit(_task(
        key=_key(10, "l1", "l2", "pcie:0:d2h"),
        kind=TransferKind.OFFLOAD,
        reason=TransferReason.REQUEST,
        execute=block_lane,
    ))
    assert blocker_started.wait(timeout=2)
    expired = scheduler.submit(_task(
        key=_key(11, "l1", "l2", "pcie:0:d2h"),
        kind=TransferKind.OFFLOAD,
        reason=TransferReason.REQUEST,
        execute=expired_copy_ran.set,
        deadline=time.monotonic() - 1,
    ))

    try:
        release_blocker.set()
        blocker.result(timeout=2)
        with pytest.raises(TimeoutError):
            expired.result(timeout=2)
    finally:
        _shutdown(scheduler, release_blocker)

    assert not expired_copy_ran.is_set()


def test_expired_request_detaches_without_cancelling_shared_watermark_work() -> None:
    """A timed-out waiter must not cancel another owner of the same flight."""

    scheduler = TransferScheduler(worker_counts={"pcie:0:d2h": 1})
    blocker_started = threading.Event()
    release_blocker = threading.Event()
    executions = []

    def block_lane():
        blocker_started.set()
        assert release_blocker.wait(timeout=2)

    def offload():
        executions.append(50)
        return "background-complete"

    blocker = scheduler.submit(_task(
        key=_key(49, "l1", "l2", "pcie:0:d2h"),
        kind=TransferKind.OFFLOAD,
        reason=TransferReason.REQUEST,
        execute=block_lane,
    ))
    assert blocker_started.wait(timeout=2)
    background = scheduler.submit(_task(
        key=_key(50, "l1", "l2", "pcie:0:d2h"),
        kind=TransferKind.OFFLOAD,
        reason=TransferReason.WATERMARK,
        execute=offload,
    ))
    expired_request = scheduler.submit(_task(
        key=_key(50, "l1", "l2", "pcie:0:d2h"),
        kind=TransferKind.OFFLOAD,
        reason=TransferReason.REQUEST,
        execute=offload,
        deadline=time.monotonic() - 1,
    ))

    try:
        with pytest.raises(TimeoutError):
            expired_request.result(timeout=2)
        release_blocker.set()
        blocker.result(timeout=2)
        assert background.result(timeout=2) == "background-complete"
    finally:
        _shutdown(scheduler, release_blocker)

    assert executions == [50]


def test_watermark_controller_keeps_demoting_until_target_hysteresis_line() -> None:
    """Crossing above trigger is insufficient; maintenance stops at target."""

    scheduler = TransferScheduler(
        worker_counts={"watermark:offload": 1}, autostart=False,
    )
    snapshots = {
        "l1": WatermarkSnapshot(
            total_slots=100, free_slots=8, evictable_slots=50,
        ),
    }
    built = []

    def build_task(tier, deficit):
        built.append((tier, deficit))
        return _task(
            key=_key(900, tier, "l2", "watermark:offload"),
            kind=TransferKind.OFFLOAD,
            reason=TransferReason.WATERMARK,
            execute=lambda: deficit,
            coalesce_key=(tier, "watermark"),
        )

    controller = WatermarkOffloadController(
        scheduler,
        tiers=("l1",),
        sample=lambda tier: snapshots[tier],
        build_task=build_task,
        policy=WatermarkPolicy(
            trigger_free_ratio=0.10,
            target_free_ratio=0.20,
            interval_s=10,
            max_slots_per_task=6,
        ),
        autostart=False,
    )
    try:
        assert len(controller.tick_once()) == 1
        assert built[-1] == ("l1", 6)

        # The first batch raised free capacity above trigger (10) but not the
        # target (20).  Hysteresis must submit another chunk.
        snapshots["l1"] = WatermarkSnapshot(
            total_slots=100, free_slots=14, evictable_slots=50,
        )
        assert len(controller.tick_once()) == 1
        assert built[-1] == ("l1", 6)

        snapshots["l1"] = WatermarkSnapshot(
            total_slots=100, free_slots=20, evictable_slots=50,
        )
        assert controller.tick_once() == []

        # Once inactive, drifting inside the hysteresis band does not restart.
        snapshots["l1"] = WatermarkSnapshot(
            total_slots=100, free_slots=15, evictable_slots=50,
        )
        assert controller.tick_once() == []
    finally:
        controller.stop(wait=True)
        scheduler.shutdown(wait=True)


def test_upload_demand_joins_and_promotes_an_existing_preload() -> None:
    """Demand and preload share one page flight; demand upgrades priority."""

    scheduler = TransferScheduler(worker_counts={"pcie:0:h2d": 1})
    blocker_started = threading.Event()
    release_blocker = threading.Event()
    order = []
    execution_count = {1: 0, 2: 0}

    def block_lane():
        blocker_started.set()
        assert release_blocker.wait(timeout=2)

    def upload(page_id):
        def execute():
            execution_count[page_id] += 1
            order.append(page_id)
            return f"resident-{page_id}"

        return execute

    blocker = scheduler.submit(_task(
        key=_key(20, "l2", "l1", "pcie:0:h2d"),
        kind=TransferKind.UPLOAD,
        reason=TransferReason.DEMAND,
        execute=block_lane,
    ))
    assert blocker_started.wait(timeout=2)

    page_2_preload = scheduler.submit(_task(
        key=_key(2, "l2", "l1", "pcie:0:h2d"),
        kind=TransferKind.UPLOAD,
        reason=TransferReason.PRELOAD,
        execute=upload(2),
    ))
    page_1_preload = scheduler.submit(_task(
        key=_key(1, "l2", "l1", "pcie:0:h2d"),
        kind=TransferKind.UPLOAD,
        reason=TransferReason.PRELOAD,
        execute=upload(1),
    ))
    page_1_demand = scheduler.submit(_task(
        key=_key(1, "l2", "l1", "pcie:0:h2d"),
        kind=TransferKind.UPLOAD,
        reason=TransferReason.DEMAND,
        execute=upload(1),
        deadline=time.monotonic() + 2,
    ))

    try:
        release_blocker.set()
        blocker.result(timeout=2)
        assert page_1_demand.result(timeout=2) == "resident-1"
        assert page_1_preload.result(timeout=2) == "resident-1"
        assert page_2_preload.result(timeout=2) == "resident-2"
    finally:
        _shutdown(scheduler, release_blocker)

    assert order == [1, 2]
    assert execution_count == {1: 1, 2: 1}


def test_remote_copy_to_serializes_each_resource_but_not_other_peers() -> None:
    """A peer/device lane is bounded while independent lanes make progress."""

    scheduler = TransferScheduler(worker_counts={
        "rdma:peer-a": 1,
        "rdma:peer-b": 1,
    })
    peer_a_started = threading.Event()
    release_peer_a = threading.Event()
    second_peer_a_started = threading.Event()
    peer_b_started = threading.Event()

    def first_peer_a():
        peer_a_started.set()
        assert release_peer_a.wait(timeout=2)
        return "peer-a-first"

    first = scheduler.submit(_task(
        key=_key(1, "l1", "remote", "rdma:peer-a"),
        kind=TransferKind.REMOTE_COPY_TO,
        reason=TransferReason.REQUEST,
        execute=first_peer_a,
    ))
    assert peer_a_started.wait(timeout=2)
    second = scheduler.submit(_task(
        key=_key(2, "l1", "remote", "rdma:peer-a"),
        kind=TransferKind.REMOTE_COPY_TO,
        reason=TransferReason.REQUEST,
        execute=lambda: second_peer_a_started.set(),
    ))
    other_peer = scheduler.submit(_task(
        key=_key(3, "l1", "remote", "rdma:peer-b"),
        kind=TransferKind.REMOTE_COPY_TO,
        reason=TransferReason.REQUEST,
        execute=lambda: peer_b_started.set(),
    ))

    try:
        assert peer_b_started.wait(timeout=2)
        assert not second_peer_a_started.wait(timeout=0.1)
        release_peer_a.set()
        assert first.result(timeout=2) == "peer-a-first"
        second.result(timeout=2)
        other_peer.result(timeout=2)
    finally:
        _shutdown(scheduler, release_peer_a)

    assert second_peer_a_started.is_set()


def test_cross_tier_cascade_waits_for_lower_tier_dependency() -> None:
    """L1 -> L2 cannot overwrite a victim until L2 -> L3 is durable."""

    scheduler = TransferScheduler(worker_counts={
        "pcie:0:d2h": 1,
        "nvme:0:write": 1,
    })
    lower_copy_started = threading.Event()
    release_lower_copy = threading.Event()
    upper_copy_started = threading.Event()
    order = []

    def l2_to_l3():
        lower_copy_started.set()
        assert release_lower_copy.wait(timeout=2)
        order.append("l2->l3")
        return "l3-durable"

    def l1_to_l2():
        upper_copy_started.set()
        order.append("l1->l2")
        return "l2-durable"

    lower = scheduler.submit(_task(
        key=_key(30, "l2", "l3", "nvme:0:write"),
        kind=TransferKind.OFFLOAD,
        reason=TransferReason.REQUEST,
        execute=l2_to_l3,
    ))
    assert lower_copy_started.wait(timeout=2)
    upper = scheduler.submit(_task(
        key=_key(31, "l1", "l2", "pcie:0:d2h"),
        kind=TransferKind.OFFLOAD,
        reason=TransferReason.REQUEST,
        execute=l1_to_l2,
        dependencies=(lower,),
    ))

    try:
        assert not upper_copy_started.wait(timeout=0.1)
        release_lower_copy.set()
        assert lower.result(timeout=2) == "l3-durable"
        assert upper.result(timeout=2) == "l2-durable"
    finally:
        _shutdown(scheduler, release_lower_copy)

    assert order == ["l2->l3", "l1->l2"]


def test_queued_transfer_can_cancel_but_running_copy_must_drain() -> None:
    """Cancellation never reuses a buffer while its physical copy is active."""

    scheduler = TransferScheduler(worker_counts={"pcie:0:h2d": 1})
    blocker_started = threading.Event()
    release_blocker = threading.Event()
    queued_copy_ran = threading.Event()
    running_started = threading.Event()
    release_running = threading.Event()

    def block_lane():
        blocker_started.set()
        assert release_blocker.wait(timeout=2)

    blocker = scheduler.submit(_task(
        key=_key(40, "l2", "l1", "pcie:0:h2d"),
        kind=TransferKind.UPLOAD,
        reason=TransferReason.DEMAND,
        execute=block_lane,
    ))
    assert blocker_started.wait(timeout=2)
    queued = scheduler.submit(_task(
        key=_key(41, "l2", "l1", "pcie:0:h2d"),
        kind=TransferKind.UPLOAD,
        reason=TransferReason.DEMAND,
        execute=queued_copy_ran.set,
    ))

    try:
        assert queued.state is TransferState.QUEUED
        assert queued.cancel() is True
        release_blocker.set()
        blocker.result(timeout=2)
        with pytest.raises(CancelledError):
            queued.result(timeout=2)
        assert not queued_copy_ran.is_set()

        def running_copy():
            running_started.set()
            assert release_running.wait(timeout=2)
            return "copy-fenced"

        running = scheduler.submit(_task(
            key=_key(42, "l2", "l1", "pcie:0:h2d"),
            kind=TransferKind.UPLOAD,
            reason=TransferReason.DEMAND,
            execute=running_copy,
        ))
        assert running_started.wait(timeout=2)
        assert running.running()
        assert running.state not in {
            TransferState.NEW,
            TransferState.WAITING_DEPENDENCIES,
            TransferState.QUEUED,
        }
        assert running.cancel() is False
        release_running.set()
        assert running.result(timeout=2) == "copy-fenced"
        assert running.state is TransferState.COMPLETED
    finally:
        _shutdown(scheduler, release_blocker, release_running)


def test_expired_running_waiter_can_drain_the_physical_copy() -> None:
    """Waiter expiry does not make an in-flight DMA safe to abandon."""

    scheduler = TransferScheduler(worker_counts={"pcie:0:h2d": 1})
    copy_started = threading.Event()
    release_copy = threading.Event()
    absolute_deadline = time.monotonic() + 0.2

    def physical_copy():
        copy_started.set()
        assert release_copy.wait(timeout=2)
        return "copy-fenced-and-validated"

    future = scheduler.submit(_task(
        key=_key(60, "l2", "l1", "pcie:0:h2d"),
        kind=TransferKind.UPLOAD,
        reason=TransferReason.DEMAND,
        execute=physical_copy,
        deadline=absolute_deadline,
    ))

    try:
        assert copy_started.wait(timeout=2)
        time.sleep(max(0.0, absolute_deadline - time.monotonic()) + 0.02)
        with pytest.raises(TransferDeadlineExceeded):
            future.result(timeout=1)
        assert future.running()

        # ``drain`` has its own caller wait budget, but intentionally ignores
        # the expired waiter deadline.  The first attempt proves it blocks on
        # the physical flight instead of returning the logical timeout again.
        with pytest.raises(TimeoutError, match="drain timed out"):
            future.drain(timeout=0.05)
        assert future.running()

        release_copy.set()
        assert future.drain(timeout=2) == "copy-fenced-and-validated"
        assert future.state is TransferState.COMPLETED
        assert future.completed_after_deadline
        # The normal waiter-facing API preserves the original SLA outcome.
        with pytest.raises(TransferDeadlineExceeded):
            future.result()
    finally:
        _shutdown(scheduler, release_copy)


def test_waiting_dependency_wakes_at_the_waiter_deadline() -> None:
    """An unresolved dependency cannot hide an otherwise expired waiter."""

    scheduler = TransferScheduler(worker_counts={"pcie:0:h2d": 1})
    dependency = Future()
    copy_ran = threading.Event()
    future = scheduler.submit(_task(
        key=_key(61, "l2", "l1", "pcie:0:h2d"),
        kind=TransferKind.UPLOAD,
        reason=TransferReason.DEMAND,
        execute=copy_ran.set,
        deadline=time.monotonic() + 0.05,
        dependencies=(dependency,),
    ))

    started = time.monotonic()
    try:
        with pytest.raises(TransferDeadlineExceeded):
            future.result()
        assert time.monotonic() - started < 0.5
        assert not copy_ran.is_set()
    finally:
        scheduler.shutdown(wait=True)


def test_remote_copy_queue_timeout_never_searches_or_pins_a_source_slot(
    monkeypatch,
) -> None:
    """REMOTE_COPY_TO resolves physical pointers only after NIC admission."""

    from types import SimpleNamespace
    from unittest import mock

    from omni_flow.data_flow.memory_manager import (
        MemoryManager,
        _encode_data_ptr_key,
    )

    param_name = "queued-remote-copy"
    peer_ip = "127.0.0.1"
    peer_port = 19091
    # All peers share one bounded provider/NIC lane for this parameter pool;
    # otherwise per-requester workers bypass fixed-wave backpressure.
    lane = f"{param_name}:remote"
    scheduler = TransferScheduler(worker_counts={lane: 1})
    blocker_started = threading.Event()
    release_blocker = threading.Event()
    uploading_task_ids = set()

    def block_nic_lane():
        blocker_started.set()
        assert release_blocker.wait(timeout=2)

    blocker = scheduler.submit(_task(
        key=TransferKey(
            namespace=_NAMESPACE,
            name=param_name,
            page_id="lane-owner",
            src_tier="l1",
            dst_tier="remote",
            resource_lane=lane,
        ),
        kind=TransferKind.REMOTE_COPY_TO,
        reason=TransferReason.DEMAND,
        execute=block_nic_lane,
    ))
    assert blocker_started.wait(timeout=2)

    def forbidden_search(*_args, **_kwargs):
        uploading_task_ids.add("unexpected-provider-lease")
        raise AssertionError("search_for_transfer ran before lane admission")

    fake_storage = SimpleNamespace(
        page_id_to_slot={5: 0},
        slot_refs={0: SimpleNamespace(uploading_task_ids=uploading_task_ids)},
    )
    slots_manager = SimpleNamespace(
        storages=[fake_storage],
        _transfer_scheduler=scheduler,
        search_for_transfer=mock.Mock(side_effect=forbidden_search),
        free_for_transfer=mock.Mock(),
    )
    fake_memory_manager = SimpleNamespace(
        ip="127.0.0.2",
        port=19092,
        local_paged_mem_pool_lock=threading.Lock(),
        local_paged_mem_pool_dict={param_name: slots_manager},
        transfer_engine=SimpleNamespace(
            batch_transfer_sync=mock.Mock(
                side_effect=AssertionError("copy must not launch")),
        ),
    )
    key = _encode_data_ptr_key((("x",), ("__OMNI_FLOW_FULL__",)))
    page_info_map = {
        "5": {
            "sub_names_tuple": (("x",),),
            "sub_slice_tuple": ("__OMNI_FLOW_FULL__",),
            "slot_id": 0,
            "data_ptr": {
                key: {"data_ptr": 0xCAFE, "nbytes": 16},
            },
        },
    }
    monkeypatch.setenv("OMNI_FLOW_REMOTE_COPY_TIMEOUT_S", "0.05")

    try:
        result = MemoryManager.batch_copy(
            fake_memory_manager,
            role_name="decode",
            instance_id="worker-0",
            name=param_name,
            ip=peer_ip,
            port=peer_port,
            te_session_id="session",
            page_info_map=page_info_map,
        )
        assert result == {"retryable_missing_page_ids": [5]}
        slots_manager.search_for_transfer.assert_not_called()
        slots_manager.free_for_transfer.assert_not_called()
        fake_memory_manager.transfer_engine.batch_transfer_sync.assert_not_called()
        assert not uploading_task_ids
    finally:
        release_blocker.set()
        blocker.drain(timeout=2)
        _shutdown(scheduler, release_blocker)
