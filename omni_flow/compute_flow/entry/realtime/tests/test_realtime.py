import asyncio

import numpy as np
import pytest

from omni_flow.compute_flow.entry.realtime import (
    OrderedRealtimeGraphQueue,
    PcmFrameBuffer,
    RealtimePrefillGate,
    RealtimePrefillPolicy,
    RealtimeWork,
    RealtimeSessionRegistry,
    decode_base64_pcm,
    resolve_realtime_session_id,
)
from omni_flow.deploy.realtime_media.tools.reference_video import VideoFrameSampler


def test_pcm_buffer_accepts_arbitrary_packets_and_pads_only_flush():
    buffer = PcmFrameBuffer(
        format="pcm_f32le",
        sample_rate_hz=16000,
        frame_samples=16000,
        max_buffered_frames=2,
    )
    raw = np.linspace(-0.5, 0.5, 20000, dtype="<f4").tobytes()
    assert buffer.append(raw[: 123 * 4]) == []
    frames = buffer.append(raw[123 * 4 :])
    assert len(frames) == 1
    assert frames[0].sequence_no == 0
    assert frames[0].valid_samples == 16000
    assert frames[0].padded_samples == 0
    tail = buffer.flush(pad=True)
    assert len(tail) == 1
    assert tail[0].sequence_no == 1
    assert tail[0].valid_samples == 4000
    assert tail[0].padded_samples == 12000


def test_pcm_decode_rejects_non_finite_float():
    import base64

    raw = np.asarray([0.0, np.nan], dtype="<f4").tobytes()
    with pytest.raises(ValueError, match="finite"):
        decode_base64_pcm(base64.b64encode(raw).decode(), fmt="pcm_f32le")


def test_video_sampler_keeps_static_scene_fresh_for_short_turn(monkeypatch):
    sampler = VideoFrameSampler(
        {
            "sample_fps": 1,
            "pre_roll_ms": 500,
            "similarity_threshold": 3.0,
        }
    )
    monkeypatch.setattr(
        sampler, "_signature", lambda _jpeg: np.zeros((18, 32), dtype=np.float32)
    )

    assert sampler.push(b"initial-scene", 0)
    # The scene is deduplicated for model work, but its observation time and
    # bytes must be refreshed for the next VAD turn.
    assert not sampler.push(b"same-scene-current", 1000)
    assert sampler.take_for_turn(1500, 1800) == [b"same-scene-current"]


def test_session_registry_rejects_parallel_attachments_and_fences_detach():
    registry = RealtimeSessionRegistry()
    assert registry.attach("session", "first")
    assert not registry.attach("session", "second")
    assert not registry.detach("session", "second")
    assert registry.detach("session", "first")
    assert registry.attach("session", "second")


def test_session_registry_claim_owns_release_and_session_ids_are_validated():
    registry = RealtimeSessionRegistry()
    attachment = registry.claim(" browser.session ", "attachment")
    assert attachment is not None
    assert attachment.session_id == "browser.session"
    assert registry.claim("browser.session", "other") is None
    assert attachment.release()
    assert len(resolve_realtime_session_id(None)) == 32
    with pytest.raises(ValueError, match="control characters"):
        resolve_realtime_session_id("bad\nsession")


def test_session_registry_waits_for_a_closing_attachment():
    async def scenario() -> None:
        registry = RealtimeSessionRegistry()
        assert registry.attach("session", "first")

        async def release() -> None:
            await asyncio.sleep(0.01)
            assert registry.detach("session", "first")

        release_task = asyncio.create_task(release())
        attachment = await registry.claim_after_detach(
            "session",
            attachment_id="second",
            timeout_s=0.2,
            poll_interval_s=0.005,
        )
        assert attachment is not None
        await release_task
        assert attachment.release()

    asyncio.run(scenario())


def test_session_registry_reattach_timeout_keeps_the_original_owner():
    async def scenario() -> None:
        registry = RealtimeSessionRegistry()
        assert registry.attach("session", "first")
        assert await registry.claim_after_detach(
            "session",
            attachment_id="second",
            timeout_s=0.01,
            poll_interval_s=0.005,
        ) is None
        assert registry.detach("session", "first")

    asyncio.run(scenario())


def test_ordered_graph_queue_preserves_fifo_and_advances_epoch_on_reset():
    async def scenario() -> None:
        observed: list[tuple[int, int, str]] = []

        async def run(work: RealtimeWork) -> None:
            await asyncio.sleep(0)
            observed.append((work.epoch, work.sequence_no, str(work.payload)))

        queue = OrderedRealtimeGraphQueue("session", run, max_pending=4)
        await queue.submit("a")
        await queue.submit("b")
        await queue.drain()
        assert observed == [(0, 0, "a"), (0, 1, "b")]
        assert await queue.reset() == 1
        await queue.submit("c")
        await queue.drain()
        assert observed[-1] == (1, 2, "c")
        await queue.close()

    asyncio.run(scenario())


def test_reset_cancels_active_work_and_discards_pending_work():
    async def scenario() -> None:
        started = asyncio.Event()
        cancelled = asyncio.Event()
        observed: list[str] = []

        async def run(work: RealtimeWork) -> None:
            observed.append(str(work.payload))
            started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                cancelled.set()
                raise

        queue = OrderedRealtimeGraphQueue("session", run, max_pending=4)
        await queue.submit("active")
        await queue.submit("stale-pending")
        await started.wait()
        assert await queue.reset() == 1
        await cancelled.wait()
        # Replace the deliberately blocking runner after reset. The next item
        # must be the only work admitted into the new epoch.
        async def finish(work: RealtimeWork) -> None:
            observed.append(str(work.payload))

        queue.runner = finish
        await queue.submit("new-epoch")
        await queue.drain()
        assert observed == ["active", "new-epoch"]
        await queue.close()

    asyncio.run(scenario())


def test_reset_can_fence_without_cancelling_distributed_terminal_drain():
    async def scenario() -> None:
        release = asyncio.Event()
        started = asyncio.Event()
        cancelled = False
        observed: list[str] = []

        async def run(work: RealtimeWork) -> None:
            nonlocal cancelled
            observed.append(str(work.payload))
            started.set()
            try:
                await release.wait()
            except asyncio.CancelledError:
                cancelled = True
                raise

        queue = OrderedRealtimeGraphQueue("session", run, max_pending=4)
        await queue.submit("terminal-drain")
        await queue.submit("stale-pending")
        await started.wait()
        assert await queue.reset(cancel_active=False) == 1
        assert not cancelled
        await queue.submit("new-epoch")
        release.set()
        await queue.drain()
        assert observed == ["terminal-drain", "new-epoch"]
        await queue.close()

    asyncio.run(scenario())


def test_native_vad_keeps_unconsumed_audio_after_probability_failure():
    from omni_flow.deploy.realtime_media.tools.reference import SileroVad

    class Detector(SileroVad):
        def _probability(self, frame):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError('detector failure')
            return 0.8

    detector = Detector({'min_speech_ms':64}, model=object())
    detector.calls = 0
    with pytest.raises(RuntimeError, match='detector failure'):
        detector.push(bytes(4 * detector.frame_samples * 2))
    events = detector.push(b'')
    assert detector.calls == 4
    assert [event.kind for event in events] == ['speech_started']
    detector.reset()
    assert detector.current_audio() == b''
    assert detector.push(b'') == []


def test_native_video_sampling_bounds_and_reset(monkeypatch):
    sampler = VideoFrameSampler({"sample_fps": 10, "max_buffered_frames": 5,
                                 "max_frames_per_turn": 3})
    monkeypatch.setattr(sampler, "_signature", lambda _: None)
    for i in range(9):
        assert sampler.push(bytes([i]), i * 100)
    assert not sampler.push(b"late", 799)
    assert sampler.take_for_turn(0, 900) == [b"\x04", b"\x06", b"\x08"]
    assert sampler.take_for_turn(0, 650) == [b"\x04", b"\x05", b"\x06"]
    sampler.reset()
    assert sampler.take_for_turn(0, 900) == []
    assert sampler.push(b"new", 0)


@pytest.mark.parametrize("limit", [1, 2, 3, 7, 8, 16, 31])
def test_native_video_turn_selection_matches_linspace(monkeypatch, limit):
    sampler = VideoFrameSampler({"sample_fps": 1000, "max_buffered_frames": 48,
                                 "max_frames_per_turn": limit})
    monkeypatch.setattr(sampler, "_signature", lambda _: None)
    for count in range(1, 49):
        assert sampler.push(bytes([count]), count)
        expected = list(range(1, count + 1))
        if count > limit:
            expected = [expected[int(i)] for i in np.linspace(0, count - 1, limit, dtype=np.int64)]
        assert sampler.take_for_turn(0, count) == [bytes([i]) for i in expected]


def test_native_video_invalid_features_leave_state_unchanged(monkeypatch):
    sampler = VideoFrameSampler({"sample_fps": 10})
    monkeypatch.setattr(sampler, "_signature", lambda _: np.zeros((18, 32), np.float32))
    assert sampler.push(b"original", 0)
    monkeypatch.setattr(sampler, "_signature", lambda _: np.full((18, 32), np.nan))
    with pytest.raises(ValueError, match="finite"):
        sampler.push(b"invalid", 100)
    assert sampler.take_for_turn(0, 100) == [b"original"]
    monkeypatch.setattr(sampler, "_signature", lambda _: None)
    assert sampler.push(b"retry", 100)


def test_native_jpeg_transport_bounds_and_validation():
    import base64
    from omni_flow.compute_flow.entry.realtime.video import decode_base64_jpeg
    raw = b"\xff\xd8payload\xff\xd9"
    encoded = base64.b64encode(raw).decode()
    assert decode_base64_jpeg(encoded, max_bytes=len(raw)) == raw
    with pytest.raises(ValueError, match="exceeds"):
        decode_base64_jpeg(encoded, max_bytes=len(raw) - 1)
    with pytest.raises(ValueError, match="exceeds"):
        decode_base64_jpeg(base64.b64encode(b"a" * 1024).decode(), max_bytes=10)
    with pytest.raises(ValueError, match="base64"):
        decode_base64_jpeg("%%%%")
    with pytest.raises(ValueError, match="JPEG"):
        decode_base64_jpeg(base64.b64encode(b"not an image").decode())
    with pytest.raises(ValueError, match="base64 encoded"):
        decode_base64_jpeg(123)


def test_native_jpeg_matches_python_base64_padding_contract():
    import base64
    import binascii
    from omni_flow.compute_flow.entry.realtime.video import decode_base64_jpeg
    for length in range(9):
        raw = b"\xff\xd8" + b"x" * length + b"\xff\xd9"
        encoded = base64.b64encode(raw).decode()
        for candidate in (encoded, encoded.rstrip("="), encoded + "=", encoded + "===", encoded + "\n"):
            try:
                expected = base64.b64decode(candidate, validate=True)
            except binascii.Error:
                with pytest.raises(ValueError):
                    decode_base64_jpeg(candidate)
            else:
                assert decode_base64_jpeg(candidate) == expected


@pytest.mark.parametrize('operation', ['reset', 'close'])
def test_owned_queue_observation_keeps_original_callback_finalizer_until_physical_return(operation):
    async def scenario():
        entered, finalizing, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
        events = []
        async def run(work):
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                events.append('finalizing')
                finalizing.set()
                await release.wait()
                events.append('physical')
        queue = OrderedRealtimeGraphQueue('owned-observation', run)
        await queue.submit('active')
        await entered.wait()
        fd = queue._dispatcher.port.fileno()
        pending = asyncio.create_task(queue.reset() if operation == 'reset' else queue.close())
        try:
            await finalizing.wait()
            pending.cancel('first')
            await asyncio.sleep(0)
            pending.cancel('second')
            await asyncio.sleep(0)
            assert not pending.done() and events == ['finalizing']
            assert queue.active is not None and queue._dispatcher.port.fileno() == fd
            release.set()
            with pytest.raises(asyncio.CancelledError) as caught:
                await pending
            assert caught.value.args == ('first',)
            assert events == ['finalizing', 'physical'] and queue.active is None
            if operation == 'reset':
                assert queue.epoch == 1 and queue._dispatcher.port.fileno() == fd
                async def finish(work):
                    events.append(work.payload)
                queue.runner = finish
                await queue.submit('new-epoch')
                await queue.drain()
                assert events[-1] == 'new-epoch'
            await queue.close()
            assert queue._dispatcher.port.fileno() == -1
            assert fd not in asyncio.get_running_loop()._selector.get_map()
        finally:
            release.set()
            if not pending.done():
                await asyncio.gather(pending, return_exceptions=True)
            await queue.close()
    asyncio.run(asyncio.wait_for(scenario(), 5))


def test_owned_queue_close_preserves_business_failure_and_dispatcher_cleanup_failure():
    async def scenario():
        loop = asyncio.get_running_loop()
        failure = ValueError('actual realtime callback failed')
        original_cause = OSError('actual callback cause')
        failure.__cause__ = original_cause
        async def run(work):
            raise failure
        queue = OrderedRealtimeGraphQueue('failure-composition', run)
        await queue.submit('work')
        with pytest.raises(ValueError) as caught:
            await queue.drain()
        assert caught.value is failure
        fd = queue._dispatcher.port.fileno()
        remove = loop.remove_reader
        def reject_reader(target):
            if target == fd:
                raise RuntimeError('original reader removal refused')
            return remove(target)
        loop.remove_reader = reject_reader
        try:
            with pytest.raises(ValueError) as caught:
                await queue.close(graceful=True)
            assert caught.value is failure
            causes = caught.value.__cause__.exceptions
            assert len(causes) == 2
            assert 'original reader removal refused' in str(causes[0])
            assert causes[1] is original_cause
            assert queue._dispatcher.port.fileno() == fd
            assert fd in loop._selector.get_map()
        finally:
            loop.remove_reader = remove
        # The callback failure remains visible, while the same port's retry
        # must physically remove the original reader and close its descriptor.
        with pytest.raises(ValueError) as caught:
            await queue.close()
        assert caught.value is failure
        assert queue._dispatcher.port.fileno() == -1
        assert fd not in loop._selector.get_map()
    asyncio.run(asyncio.wait_for(scenario(), 5))


def test_owned_queue_close_retries_real_reader_removal_before_reporting_success():
    async def scenario():
        loop = asyncio.get_running_loop()
        async def run(work):
            pass
        queue = OrderedRealtimeGraphQueue('reader-retry', run)
        queue.start()
        fd = queue._dispatcher.port.fileno()
        remove = loop.remove_reader
        def reject_reader(target):
            if target == fd:
                raise RuntimeError('original reader removal refused')
            return remove(target)
        loop.remove_reader = reject_reader
        try:
            with pytest.raises(RuntimeError, match='original reader removal refused'):
                await queue.close()
            assert queue._dispatcher.port.fileno() == fd and fd in loop._selector.get_map()
        finally:
            loop.remove_reader = remove
        await queue.close()
        await queue.close()
        assert queue._dispatcher.port.fileno() == -1 and fd not in loop._selector.get_map()
    asyncio.run(asyncio.wait_for(scenario(), 5))


@pytest.mark.parametrize('operation', ['close', 'reset'])
def test_original_callback_cannot_await_its_own_physical_queue_close(operation):
    import contextvars
    async def scenario():
        contexts, events = [], []
        async def run(work):
            async def child():
                contexts.append(contextvars.copy_context())
                with pytest.raises(RuntimeError, match='callback'):
                    if operation == 'close':
                        await queue.close()
                    else:
                        await queue.reset(cancel_active=True)
                events.append('refused')
            # Actual business child Tasks inherit only a weak capability to
            # the original activity; they do not gain a second close owner.
            await asyncio.create_task(child())
            assert queue.epoch == 0 and queue._dispatcher.port.fileno() >= 0
        queue = OrderedRealtimeGraphQueue('callback-self-close', run)
        await queue.submit('work')
        await queue.drain()
        assert events == ['refused'] and queue.epoch == 0
        # Retaining a callback Context must not keep authority alive after the
        # actual original activity has returned its physical receipt.
        pending = contexts[0].run(asyncio.create_task, queue.close())
        await pending
        assert queue._dispatcher.port.fileno() == -1
    asyncio.run(asyncio.wait_for(scenario(), 5))


def test_callback_may_reset_epoch_without_waiting_for_its_own_activity():
    async def scenario():
        epochs = []
        async def run(work):
            epochs.append(await queue.reset(cancel_active=False))
        queue = OrderedRealtimeGraphQueue('nonblocking-epoch-reset', run)
        await queue.submit('work')
        await queue.drain()
        assert epochs == [1] and queue.epoch == 1 and queue.active is None
        await queue.close()
    asyncio.run(asyncio.wait_for(scenario(), 5))


def test_foreign_loop_close_joins_original_callback_and_removes_original_reader():
    import threading
    from omni_flow.control_flow import native
    from omni_flow.utils.native_runtime.asyncio import call_native
    module = native()
    host = module.NativeAsyncLoop()
    finalizing = threading.Event()
    events = []
    async def setup():
        entered, release = asyncio.Event(), asyncio.Event()
        owner_loop = asyncio.get_running_loop()
        async def run(work):
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                finalizing.set()
                await release.wait()
                events.append(threading.get_ident())
        queue = OrderedRealtimeGraphQueue('foreign-close', run)
        await queue.submit('work')
        await entered.wait()
        return queue, release, owner_loop, queue._dispatcher.port.fileno()
    queue, release, owner_loop, fd = host.submit(setup()).wait()
    async def release_on_owner():
        release.set()
    async def scenario():
        pending = asyncio.create_task(queue.close())
        try:
            while not finalizing.is_set():
                await asyncio.sleep(.001)
            pending.cancel('first')
            await asyncio.sleep(0)
            pending.cancel('second')
            await asyncio.sleep(0)
            assert not pending.done() and not events and queue._dispatcher.port.fileno() == fd
            released = host.submit(release_on_owner())
            await call_native(released.wait_async, module.NativeCompletionPort)
            with pytest.raises(asyncio.CancelledError) as caught:
                await pending
            assert caught.value.args == ('first',)
            assert len(events) == 1 and events[0] != threading.get_ident()
            await queue.close()
            assert queue._dispatcher.port.fileno() == -1
            assert fd not in owner_loop._selector.get_map()
        finally:
            released = host.submit(release_on_owner())
            await call_native(released.wait_async, module.NativeCompletionPort)
            if not pending.done():
                await asyncio.gather(pending, return_exceptions=True)
            await queue.close()
    try:
        asyncio.run(asyncio.wait_for(scenario(), 5))
    finally:
        host.submit(release_on_owner()).wait()
        host.close()
