import asyncio
from dataclasses import dataclass

import pytest

from omni_flow.control_flow.protocol.ids import RequestKey
from omni_flow.control_flow.support.batching import (
    ContinueBatchingManager,
    DynamicBatchingManager,
    NoBatchingManager,
)
from omni_flow.control_flow.support.request_limit import RequestCountLimiter
from omni_flow.control_flow.support.session_lock import SessionLockManager


@dataclass
class State:
    count: int = 0


def test_session_and_request_locks_have_explicit_scopes():
    manager = SessionLockManager()
    r1 = RequestKey("same-session", "gc-1")
    r2 = RequestKey("same-session", "gc-2")

    with manager.get_request_lock(r1, "job", State) as state:
        state.count = 9
    with manager.get_request_lock(r1, "job", State) as state:
        assert state.count == 9
    with manager.get_request_lock(r2, "job", State) as state:
        assert state.count == 0

    with manager.get_session_lock("same-session", "shared", State) as state:
        state.count = 3
    with manager.get_session_lock("same-session", "shared", State) as state:
        assert state.count == 3


def test_request_limit_tracks_gc_leases_without_early_session_release():
    limiter = RequestCountLimiter(limit=1)
    a = RequestKey("s1", "g1")
    b = RequestKey("s1", "g2")
    c = RequestKey("s2", "g1")
    lease_a = limiter.try_acquire(a)
    lease_b = limiter.try_acquire(b)
    assert lease_a is not None and lease_b is not None
    assert limiter.active_session_count == 1
    assert limiter.active_request_count == 2
    assert limiter.try_acquire(c) is None
    lease_a.release()
    assert limiter.active_session_count == 1
    lease_b.release()
    assert limiter.try_acquire(c) is not None


def test_dynamic_batching_uses_dispatch_id_not_gc_id():
    async def scenario():
        seen = []

        async def forward(batch):
            seen.append(batch)
            return {dispatch: {"value": params["value"]} for dispatch, (_, params) in batch.items()}

        manager = DynamicBatchingManager(
            "generate", forward, max_batch_size=2, max_wait_ms=100,
            loop=asyncio.get_running_loop(),
        )
        request = RequestKey("session", "same-gc")
        f1 = manager.enqueue_request(request, object(), {"value": 1}, asyncio.get_running_loop())
        f2 = manager.enqueue_request(request, object(), {"value": 2}, asyncio.get_running_loop())
        try:
            assert await asyncio.wait_for(f1, 1) == {"value": 1}
            assert await asyncio.wait_for(f2, 1) == {"value": 2}
            assert len(seen) == 1
            assert len(next(iter(seen))) == 2
        finally:
            manager.stop()
            await asyncio.sleep(0.02)

    asyncio.run(scenario())


def test_dynamic_batch_cancel_does_not_cancel_other_gc():
    async def scenario():
        gate = asyncio.Event()

        async def forward(batch):
            await gate.wait()
            return {dispatch: {"ok": True} for dispatch in batch}

        manager = DynamicBatchingManager(
            "generate", forward, max_batch_size=2, max_wait_ms=100,
            loop=asyncio.get_running_loop(),
        )
        cancelled = RequestKey("s", "cancel")
        live = RequestKey("s", "live")
        f_cancel = manager.enqueue_request(cancelled, None, {}, asyncio.get_running_loop())
        f_live = manager.enqueue_request(live, None, {}, asyncio.get_running_loop())
        await asyncio.sleep(0.01)
        manager.cancel_request(cancelled)
        gate.set()
        try:
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(f_cancel, 1)
            assert await asyncio.wait_for(f_live, 1) == {"ok": True}
        finally:
            manager.stop()
            await asyncio.sleep(0.02)

    asyncio.run(scenario())


def test_running_cancel_completes_result_before_physical_retirement():
    class Lease:
        def __init__(self):
            self.releases = 0

        async def release_async(self):
            self.releases += 1

    async def scenario():
        started = asyncio.Event()
        finish = asyncio.Event()

        async def forward(batch):
            started.set()
            await finish.wait()
            return {dispatch: {"ok": True} for dispatch in batch}

        manager = DynamicBatchingManager(
            "generate", forward, max_batch_size=1, max_wait_ms=0,
            loop=asyncio.get_running_loop(),
        )
        key = RequestKey("s", "running")
        lease = Lease()
        ticket = manager.enqueue_request(
            key, None, {}, asyncio.get_running_loop(), input_lease=lease,
        )
        try:
            await started.wait()
            manager.cancel_request(key)
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(ticket, 0.2)
            assert lease.releases == 0

            finish.set()
            await asyncio.wait_for(manager.close(), 1)
            assert lease.releases == 1
        finally:
            manager.stop()
            await asyncio.sleep(0.02)

    asyncio.run(scenario())


def test_collected_cancel_releases_inputs_once():
    class Lease:
        def __init__(self):
            self.releases = 0

        async def release_async(self):
            self.releases += 1

    async def scenario():
        calls = []

        async def forward(batch):
            calls.append(batch)
            return {dispatch: {"ok": True} for dispatch in batch}

        manager = DynamicBatchingManager(
            "generate", forward, max_batch_size=2, max_wait_ms=200,
            loop=asyncio.get_running_loop(),
        )
        key = RequestKey("s", "collected")
        lease = Lease()
        ticket = manager.enqueue_request(
            key, None, {}, asyncio.get_running_loop(), input_lease=lease,
        )
        try:
            await asyncio.sleep(0.02)
            manager.cancel_request(key)
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(ticket, 0.2)
            await asyncio.wait_for(manager.close(), 0.2)
            assert lease.releases == 1
            await asyncio.sleep(0.25)
            assert calls == []
            assert lease.releases == 1
        finally:
            manager.stop()
            await asyncio.sleep(0.02)

    asyncio.run(scenario())


def test_enqueue_scheduling_failure_returns_input_lease():
    class BrokenLoop:
        _thread_id = None

        @staticmethod
        def is_running():
            return True

        @staticmethod
        def call_soon_threadsafe(*_args):
            raise RuntimeError("loop closed during enqueue")

    class Lease:
        releases = 0

        async def release_async(self):
            self.releases += 1

    async def scenario():
        manager = DynamicBatchingManager(
            "closed-loop", lambda _batch: None, loop=BrokenLoop()
        )
        lease = Lease()
        with pytest.raises(RuntimeError, match="closed during enqueue"):
            manager.enqueue_request(
                RequestKey("s", "g"), None, {}, asyncio.get_running_loop(),
                input_lease=lease,
            )
        assert lease.releases == 1
        assert not manager._submission_counts
        assert manager._all_inputs_released.is_set()

    asyncio.run(scenario())


def test_no_and_continue_batching_preserve_backend_shape():
    async def scenario():
        async def one(request_key, meta, params):
            return {"gc": request_key.gc_id, **params}

        no_batch = NoBatchingManager(one)
        key = RequestKey("s", "g")
        assert await no_batch.execute(key, None, {"x": 1}) == {"gc": "g", "x": 1}

        async def stream(request_key, meta, params):
            yield {"part": 1}
            yield {"part": 2}

        continuous = ContinueBatchingManager(stream)
        assert [frame async for frame in continuous.iterate(key, None, {})] == [
            {"part": 1}, {"part": 2}
        ]

    asyncio.run(scenario())
