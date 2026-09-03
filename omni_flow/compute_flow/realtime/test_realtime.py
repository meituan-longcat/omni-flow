import asyncio

import numpy as np
import pytest

from omni_flow.compute_flow.realtime import (
    OrderedRealtimeGraphQueue,
    PcmFrameBuffer,
    RealtimePrefillGate,
    RealtimePrefillPolicy,
    RealtimeWork,
    RealtimeSessionRegistry,
    decode_base64_pcm,
    resolve_realtime_session_id,
)
from omni_flow.compute_flow.realtime.video import VideoFrameSampler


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


def test_prefill_gate_accepts_zero_as_a_valid_monotonic_start_time():
    gate = RealtimePrefillGate(
        RealtimePrefillPolicy(
            enabled=True,
            interval_ms=100,
            min_audio_ms=50,
            min_audio_growth_ms=50,
        )
    )
    gate.begin_turn(0)
    assert gate.should_schedule(now_ms=100, audio_ms=50, video_frames=0)
    gate.end_turn()
    assert not gate.should_schedule(now_ms=200, audio_ms=100, video_frames=0)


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
