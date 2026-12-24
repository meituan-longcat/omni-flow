from omni_flow.compute_flow.utils.compute_executor import ComputeExecutor, ComputeCapacity
"""Tests for the Vision prepared-ready batching boundary."""

import asyncio
import threading
from types import SimpleNamespace

import pytest

from omni_flow.compute_flow.encoder.vision_encoder.batching import (
    VisionPipelineBatchingManager,
)
from omni_flow.compute_flow.encoder.vision_encoder.pipeline import (
    PreparedVisionMember,
    PreparedVisionPayload,
    VisionBatchMember,
    VisionPipeline,
)
from omni_flow.control_flow.sdk.protocol import RequestKey


class PreparePermit:
    """Test double for the release protocol used by a prepared member."""
    def __init__(self, release):
        self.callback = release
    def release(self):
        callback, self.callback = self.callback, None
        if callback is not None:
            callback()


def _prepared(value: str, key: str | None = None) -> PreparedVisionMember:
    return PreparedVisionMember(
        cache_key=key,
        prepared=PreparedVisionPayload(
            value=value,
            execution_ms=1.0,
            permit=PreparePermit(lambda: None),
        ),
    )


def test_vision_manager_rejects_unprepared_payloads():
    async def scenario():
        manager = VisionPipelineBatchingManager(
            "vision.encode",
            lambda batch: batch,
            max_batch_size=2,
            max_wait_ms=1.0,
            loop=asyncio.get_running_loop(),
        )
        assert manager.max_concurrent_batches == 2
        with pytest.raises(TypeError, match="independently prepared"):
            manager.enqueue_request(
                RequestKey("s", "r"),
                SimpleNamespace(gc_id="r", session_id="s"),
                VisionBatchMember("raw", {}, None),
                asyncio.get_running_loop(),
            )

    asyncio.run(scenario())

def test_stopped_vision_manager_rejects_ready_member_and_releases_permit():
    released = []

    async def scenario():
        manager = VisionPipelineBatchingManager(
            "vision.encode",
            lambda batch: batch,
            max_batch_size=2,
            max_wait_ms=1.0,
            loop=asyncio.get_running_loop(),
        )
        manager.stop()
        member = PreparedVisionMember(
            cache_key=None,
            prepared=PreparedVisionPayload(
                value="ready",
                execution_ms=1.0,
                permit=PreparePermit(lambda: released.append(True)),
            ),
        )
        with pytest.raises(RuntimeError, match="stopped"):
            manager.enqueue_request(
                RequestKey("s", "r"),
                SimpleNamespace(gc_id="r", session_id="s"),
                member,
                asyncio.get_running_loop(),
            )

    asyncio.run(scenario())
    assert released == [True]


def test_vision_manager_batches_only_ready_members():
    seen = []

    async def forward(batch):
        seen.append([member.prepared.value for _meta, member in batch.values()])
        return {dispatch_id: {"ok": True} for dispatch_id in batch}

    async def scenario():
        manager = VisionPipelineBatchingManager(
            "vision.encode",
            forward,
            max_batch_size=2,
            max_wait_ms=50.0,
            loop=asyncio.get_running_loop(),
        )
        futures = []
        for rid in ("fast-a", "fast-b"):
            key = RequestKey("s", rid)
            futures.append(manager.enqueue_request(
                key,
                SimpleNamespace(gc_id=rid, session_id="s"),
                _prepared(rid),
                asyncio.get_running_loop(),
            ))
        assert await asyncio.gather(*futures) == [{"ok": True}, {"ok": True}]
        manager.stop()

    asyncio.run(scenario())
    assert seen == [["fast-a", "fast-b"]]


def test_vision_manager_accepts_and_releases_input_lease():
    class Lease:
        def __init__(self):
            self.releases = 0

        async def release_async(self):
            self.releases += 1

    async def scenario():
        async def forward(batch):
            return {dispatch_id: {"ok": True} for dispatch_id in batch}

        manager = VisionPipelineBatchingManager(
            "vision.encode",
            forward,
            max_batch_size=1,
            max_wait_ms=0.0,
            loop=asyncio.get_running_loop(),
        )
        from omni_flow.control_flow import native
        from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher, call_native
        lease = Lease()
        dispatcher = CallbackDispatcher(asyncio.get_running_loop(), native().NativeDispatchPort, native().NativeCompletionPort)
        resources = native().RequestResourceCoordinator()
        async def noop(*args):pass
        resources.set_async_callbacks(dispatcher.port, noop, noop, noop)
        key = RequestKey("s", "image-request")
        gate = resources.start_generation(key)
        hold = resources.acquire_hold(key, lease.release_async, dispatcher=dispatcher.port)
        submission = manager.enqueue_request(
            RequestKey("s", "image-request"),
            SimpleNamespace(gc_id="image-request", session_id="s"),
            _prepared("image"),
            asyncio.get_running_loop(),
            input_lease=hold,
        )
        try:
            assert await asyncio.wait_for(submission, 1) == {"ok": True}
            assert lease.releases == 1
            assert hold._released and resources.hold_count(key) == 0
        finally:
            await manager.close()
            await call_native(hold.release_async, native().NativeCompletionPort)
            assert lease.releases == 1
            await asyncio.wrap_future(gate.terminal_release())
            resources.close()
            await dispatcher.close()

    asyncio.run(scenario())


def test_vision_manager_runs_two_batches_but_backpressures_the_third():
    async def scenario():
        started = []
        gates = {name: asyncio.Event() for name in ("a", "b", "c")}

        async def forward(batch):
            name = next(iter(batch.values()))[1].prepared.value
            started.append(name)
            await gates[name].wait()
            return {dispatch_id: {"name": name} for dispatch_id in batch}

        manager = VisionPipelineBatchingManager(
            "vision.encode",
            forward,
            max_batch_size=1,
            max_wait_ms=0.0,
            max_inflight_batches=2,
            loop=asyncio.get_running_loop(),
        )
        futures = []
        for name in ("a", "b", "c"):
            futures.append(manager.enqueue_request(
                RequestKey("s", name),
                SimpleNamespace(gc_id=name, session_id="s"),
                _prepared(name),
                asyncio.get_running_loop(),
            ))

        for _ in range(100):
            if len(started) == 2:
                break
            await asyncio.sleep(0.001)
        assert set(started) == {"a", "b"}
        assert "c" not in started

        gates["a"].set()
        for _ in range(100):
            if "c" in started:
                break
            await asyncio.sleep(0.001)
        assert "c" in started
        gates["b"].set()
        gates["c"].set()
        assert [result["name"] for result in await asyncio.gather(*futures)] == [
            "a", "b", "c"
        ]
        await manager.close()

    asyncio.run(scenario())


def test_slow_prepare_does_not_block_fast_request_from_real_ready_queue():
    async def scenario():
        slow_entered = threading.Event()
        release_slow = threading.Event()
        pipeline = VisionPipeline("test", prepare_workers=2, prepare_capacity=2)
        seen = []

        def prepare(value, _options):
            if value == "slow":
                slow_entered.set()
                assert release_slow.wait(timeout=2.0)
            return value

        async def forward(batch):
            name = next(iter(batch.values()))[1].prepared.value
            seen.append(name)
            return {dispatch_id: {"name": name} for dispatch_id in batch}

        manager = VisionPipelineBatchingManager(
            "vision.encode",
            forward,
            max_batch_size=1,
            max_wait_ms=0.0,
            loop=asyncio.get_running_loop(),
        )
        slow = asyncio.create_task(
            pipeline.prepare(VisionBatchMember("slow", {}, None), prepare)
        )
        assert await asyncio.to_thread(slow_entered.wait, 1.0)
        fast = await pipeline.prepare(VisionBatchMember("fast", {}, None), prepare)
        fast_result = await manager.enqueue_request(
            RequestKey("s", "fast"),
            SimpleNamespace(gc_id="fast", session_id="s"),
            fast,
            asyncio.get_running_loop(),
        )
        assert fast_result == {"name": "fast"}
        assert seen == ["fast"]
        assert not slow.done()

        release_slow.set()
        slow_member = await slow
        slow_result = await manager.enqueue_request(
            RequestKey("s", "slow"),
            SimpleNamespace(gc_id="slow", session_id="s"),
            slow_member,
            asyncio.get_running_loop(),
        )
        assert slow_result == {"name": "slow"}
        await manager.close()
        for executor in (pipeline.prepare_executor, pipeline.forward_executor):
            await executor.close()

    asyncio.run(scenario())


def test_accelerator_prepare_event_is_waited_before_forward():
    calls = []

    class Adapter:
        def __init__(self, name):
            self.name = name

        def activate(self):
            calls.append((self.name, "activate"))

        def synchronize_current_stream(self):
            calls.append((self.name, "sync"))

        def record_event(self):
            calls.append((self.name, "record"))
            return "prepared"

        def wait_event(self, event):
            calls.append((self.name, "wait", event))

    async def scenario():
        pipeline = VisionPipeline(
            "test",
            prepare_workers=1,
            prepare_capacity=1,
            device_adapter=Adapter("device"),
        )
        member = await pipeline.prepare(
            VisionBatchMember("input", {}, None),
            lambda value, _options: f"{value}-ready",
        )
        assert member.prepared.ready_event == "prepared"
        output = await pipeline.forward(
            [member.prepared],
            lambda values: calls.append(
                ("forward", values[0].value)
            ) or "output",
            lambda _error: None,
        )
        assert output == "output"
        for executor in (pipeline.prepare_executor, pipeline.forward_executor):
            await executor.close()

    asyncio.run(scenario())
    assert calls == [
        ("device", "activate"),
        ("device", "activate"),
        ("device", "record"),
        ("device", "sync"),
        ("device", "activate"),
        ("device", "activate"),
        ("device", "wait", "prepared"),
        ("forward", "input-ready"),
        ("device", "sync"),
    ]


def test_forward_failure_isolated_and_later_batch_still_runs():
    async def scenario():
        calls = []

        async def forward(batch):
            name = next(iter(batch.values()))[1].prepared.value
            calls.append(name)
            if name == "bad":
                raise ValueError("device failure")
            return {dispatch_id: {"name": name} for dispatch_id in batch}

        manager = VisionPipelineBatchingManager(
            "vision.encode",
            forward,
            max_batch_size=1,
            max_wait_ms=0.0,
            max_inflight_batches=1,
            loop=asyncio.get_running_loop(),
        )
        bad = manager.enqueue_request(
            RequestKey("s", "bad"),
            SimpleNamespace(gc_id="bad", session_id="s"),
            _prepared("bad"),
            asyncio.get_running_loop(),
        )
        with pytest.raises(ValueError, match="device failure"):
            await bad
        good = manager.enqueue_request(
            RequestKey("s", "good"),
            SimpleNamespace(gc_id="good", session_id="s"),
            _prepared("good"),
            asyncio.get_running_loop(),
        )
        assert await good == {"name": "good"}
        assert calls == ["bad", "good"]
        await manager.close()

    asyncio.run(scenario())


def test_cancelling_one_ready_member_does_not_cancel_its_peer():
    async def scenario():
        async def forward(batch):
            return {
                dispatch_id: {"name": member.prepared.value}
                for dispatch_id, (_meta, member) in batch.items()
            }

        manager = VisionPipelineBatchingManager(
            "vision.encode",
            forward,
            max_batch_size=2,
            max_wait_ms=20.0,
            loop=asyncio.get_running_loop(),
        )
        cancelled_key = RequestKey("s", "cancelled")
        cancelled = manager.enqueue_request(
            cancelled_key,
            SimpleNamespace(gc_id="cancelled", session_id="s"),
            _prepared("cancelled"),
            asyncio.get_running_loop(),
        )
        peer = manager.enqueue_request(
            RequestKey("s", "peer"),
            SimpleNamespace(gc_id="peer", session_id="s"),
            _prepared("peer"),
            asyncio.get_running_loop(),
        )
        manager.cancel_request(cancelled_key)
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        assert await peer == {"name": "peer"}
        await manager.close()

    asyncio.run(scenario())


def test_stop_cancels_queued_batch_and_waits_for_active_batch():
    async def scenario():
        active_started = asyncio.Event()
        release_active = asyncio.Event()

        async def forward(batch):
            active_started.set()
            await release_active.wait()
            return {dispatch_id: {"ok": True} for dispatch_id in batch}

        manager = VisionPipelineBatchingManager(
            "vision.encode",
            forward,
            max_batch_size=1,
            max_wait_ms=0.0,
            max_inflight_batches=1,
            loop=asyncio.get_running_loop(),
        )
        active = manager.enqueue_request(
            RequestKey("s", "active"),
            SimpleNamespace(gc_id="active", session_id="s"),
            _prepared("active"),
            asyncio.get_running_loop(),
        )
        await active_started.wait()
        queued = manager.enqueue_request(
            RequestKey("s", "queued"),
            SimpleNamespace(gc_id="queued", session_id="s"),
            _prepared("queued"),
            asyncio.get_running_loop(),
        )
        stopping = asyncio.create_task(manager.close())
        with pytest.raises(asyncio.CancelledError):
            await queued
        assert not stopping.done()
        release_active.set()
        assert await active == {"ok": True}
        await asyncio.wait_for(stopping, 1.0)

    asyncio.run(scenario())


def test_async_payload_read_uses_prepare_capacity_and_failure_releases_permit():
    async def scenario():
        entered = asyncio.Event()
        allow = asyncio.Event()
        seen = []
        async def read(payload, request_context=None):
            entered.set()
            await allow.wait()
            if payload == "bad":
                raise ValueError("media read failed")
            return b"pixels"
        pipeline = VisionPipeline("async-media", prepare_workers=1, prepare_capacity=1, payload_adapter=read)
        try:
            task = asyncio.create_task(pipeline.prepare(VisionBatchMember("bad", {}, "identity"), lambda payload, options: seen.append(payload)))
            await entered.wait()
            waiter = asyncio.create_task(pipeline.capacity.acquire())
            await asyncio.sleep(0)
            assert not waiter.done()
            waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiter
            allow.set()
            with pytest.raises(ValueError, match="media read failed"):
                await task
            assert seen == []
            member = await pipeline.prepare(VisionBatchMember("good", {}, "identity"), lambda payload, options: payload)
            assert member.cache_key == "identity"
            assert member.prepared.value == b"pixels"
            member.prepared.permit.release()
            permit = await asyncio.wait_for(pipeline.capacity.acquire(), 1)
            permit.release()
        finally:
            for executor in (pipeline.prepare_executor, pipeline.forward_executor):
                await executor.close()
    asyncio.run(scenario())
