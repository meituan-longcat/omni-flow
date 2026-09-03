"""Concurrency contracts used by the three-lane transfer stress runner.

These tests intentionally exercise only :class:`TransferScheduler`.  The
benchmark runner adds tensor correctness and throughput measurements on top,
but it must not silently serialize OFFLOAD, UPLOAD and REMOTE_COPY_TO work or
leave a scheduler worker behind after a run.
"""

from __future__ import annotations

import math
import threading
import time
from unittest import mock

import pytest

from omni_flow.data_flow.global_params_memory_pool.transfer_scheduler import (
    TransferKey,
    TransferKind,
    TransferReason,
    TransferScheduler,
    TransferTask,
)


_LANES = {
    TransferKind.OFFLOAD: "stress:offload",
    TransferKind.UPLOAD: "stress:upload",
    TransferKind.REMOTE_COPY_TO: "stress:remote-copy",
}


def _task(kind: TransferKind, execute, *, page_id: int = 1) -> TransferTask:
    tiers = {
        TransferKind.OFFLOAD: ("l1", "l2"),
        TransferKind.UPLOAD: ("l2", "l1"),
        TransferKind.REMOTE_COPY_TO: ("l1", "remote"),
    }
    source, destination = tiers[kind]
    return TransferTask(
        key=TransferKey(
            namespace="stress-test",
            name="three-lane",
            page_id=page_id,
            src_tier=source,
            dst_tier=destination,
            resource_lane=_LANES[kind],
        ),
        kind=kind,
        reason=(
            TransferReason.REQUEST
            if kind is TransferKind.OFFLOAD
            else TransferReason.DEMAND
        ),
        execute=execute,
    )


def test_three_physical_lanes_overlap_and_shutdown_without_live_workers() -> None:
    """All three lanes execute together and a completed run drains its workers."""

    prefix = f"three-lane-contract-{time.monotonic_ns()}"
    scheduler = TransferScheduler(
        worker_counts={lane: 1 for lane in _LANES.values()},
        thread_name_prefix=prefix,
    )
    rendezvous = threading.Barrier(len(_LANES) + 1)
    release = threading.Event()
    intervals = {}
    intervals_lock = threading.Lock()

    def execute(kind: TransferKind):
        def run():
            started = time.monotonic()
            with intervals_lock:
                intervals[kind] = [started, None]
            rendezvous.wait(timeout=2)
            assert release.wait(timeout=2)
            finished = time.monotonic()
            with intervals_lock:
                intervals[kind][1] = finished
            return kind.value

        return run

    futures = {
        kind: scheduler.submit(_task(kind, execute(kind)))
        for kind in TransferKind
    }
    try:
        # This barrier can only open when three independent scheduler workers
        # have entered their callbacks.  A shared FIFO/worker would time out.
        rendezvous.wait(timeout=2)
        snapshot = scheduler.snapshot()
        assert snapshot["flights"] == 3
        assert set(snapshot["lanes"]) == set(_LANES.values())
        release.set()
        assert {
            kind: future.result(timeout=2) for kind, future in futures.items()
        } == {kind: kind.value for kind in TransferKind}
    finally:
        release.set()
        try:
            rendezvous.abort()
        except threading.BrokenBarrierError:
            pass
        scheduler.shutdown(wait=True)

    # Every callback was active before any was released, so their wall-clock
    # intervals must have a non-empty common intersection.
    assert max(value[0] for value in intervals.values()) <= min(
        value[1] for value in intervals.values()
    )
    terminal = scheduler.snapshot()
    assert terminal["accepting"] is False
    assert terminal["flights"] == 0
    assert terminal["states"] == {}
    # ``snapshot()['workers']`` is a configured-worker count, not a liveness
    # count.  The benchmark cleanup invariant must use actual thread liveness.
    assert not any(
        thread.name.startswith(prefix) and thread.is_alive()
        for thread in threading.enumerate()
    )


@pytest.mark.parametrize(
    ("kind", "window_s"),
    [
        (TransferKind.OFFLOAD, 0.010),
        (TransferKind.UPLOAD, 0.025),
        (TransferKind.REMOTE_COPY_TO, 0.040),
    ],
)
def test_each_transfer_kind_aligns_to_its_own_fixed_wave(
    kind: TransferKind,
    window_s: float,
) -> None:
    """The three CLI batch-window knobs map to independent fixed periods."""

    now = 123.4567
    scheduler = TransferScheduler(
        batch_windows={kind: window_s},
        autostart=False,
    )
    try:
        with mock.patch(
            "omni_flow.data_flow.global_params_memory_pool."
            "transfer_scheduler.time.monotonic",
            return_value=now,
        ):
            first = scheduler.submit(_task(kind, lambda: None, page_id=10))
            second = scheduler.submit(_task(kind, lambda: None, page_id=11))

        expected_boundary = math.ceil(now / window_s) * window_s
        assert first._flight.ready_at == pytest.approx(expected_boundary)
        assert second._flight.ready_at == pytest.approx(expected_boundary)
        assert first._flight.ready_at >= now
        assert first._flight.ready_at - now <= window_s
    finally:
        scheduler.shutdown(wait=True)
