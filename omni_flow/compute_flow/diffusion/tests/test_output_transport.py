from __future__ import annotations

from dataclasses import replace

import pytest

from ..artifacts import (
    ArtifactKind,
    ArtifactSpec,
    FenceRef,
    Ownership,
    TensorHandle,
)
from ..events import TerminalEvent, TerminalKind, TerminalMailbox
from ..identity import BatchRowKey
from ..runtime.output import (
    OutputFrame,
    OutputStreamBuffer,
    OutputStreamError,
    PreviewPressurePolicy,
    PublishStatus,
    StreamFrameKind,
    TrajectoryArtifact,
    TrajectoryRecord,
    TrajectoryRowStatus,
    TrajectoryValue,
    TrajectoryValueKind,
)
from .test_contracts_config import _request
from ..transport import OutputTransport


def _generation():
    return _request().request_generation


def _handle(
    name: str, nbytes: int = 8, kind: ArtifactKind = ArtifactKind.LATENT
) -> TensorHandle:
    return TensorHandle(
        f"output/{name}",
        ArtifactSpec(name, kind, (2,), "float32"),
        "cuda:0",
        ownership=Ownership.OWNED,
        ready_fence=FenceRef(f"ready/{name}", producer="output"),
        nbytes=nbytes,
    )


def _frame(
    sequence: int,
    kind: StreamFrameKind,
    name: str,
    *,
    chunk_index: int | None = None,
    step_index: int | None = None,
    nbytes: int = 8,
    created_ns: int = 0,
    expires_at_ns: int | None = None,
) -> OutputFrame:
    return OutputFrame(
        _generation(),
        sequence,
        kind,
        "output-0",
        (_handle(name, nbytes),),
        chunk_index=chunk_index,
        step_index=step_index,
        created_ns=created_ns,
        expires_at_ns=expires_at_ns,
    )


def test_preview_coalesces_queued_frame_but_never_delivered_unacked_frame() -> None:
    buffer = OutputStreamBuffer(
        _generation(),
        max_frames=1,
        max_bytes=8,
        preview_policy=PreviewPressurePolicy.COALESCE,
    )
    first = _frame(0, StreamFrameKind.PREVIEW, "preview-0", step_index=0)
    second = _frame(1, StreamFrameKind.PREVIEW, "preview-1", step_index=1)
    result = buffer.publish(first)
    assert result.status is PublishStatus.ENQUEUED
    result = buffer.publish(second)
    assert result.status is PublishStatus.COALESCED
    assert result.displaced == (first,)
    assert buffer.pop() == second

    third = _frame(2, StreamFrameKind.PREVIEW, "preview-2", step_index=2)
    result = buffer.publish(third)
    assert result.status is PublishStatus.DROPPED
    assert result.displaced == (third,)
    buffer.acknowledge(second.frame_id)
    with pytest.raises(OutputStreamError, match="already published"):
        buffer.publish(third)


def test_durable_backpressure_retries_without_consuming_sequence_or_handle() -> None:
    buffer = OutputStreamBuffer(_generation(), max_frames=1, max_bytes=8)
    preview = _frame(0, StreamFrameKind.PREVIEW, "preview", step_index=0)
    final = _frame(1, StreamFrameKind.FINAL, "final")
    buffer.publish(preview)
    assert buffer.publish(final).status is PublishStatus.BACKPRESSURED
    delivered = buffer.pop()
    assert delivered == preview
    buffer.acknowledge(preview.frame_id)
    assert buffer.publish(final).status is PublishStatus.ENQUEUED
    with pytest.raises(OutputStreamError, match="after final"):
        buffer.publish(_frame(2, StreamFrameKind.FINAL, "another-final"))


def test_terminal_mailbox_is_independent_from_full_data_queue() -> None:
    generation = _generation()
    buffer = OutputStreamBuffer(generation, max_frames=1, max_bytes=8)
    buffer.publish(_frame(0, StreamFrameKind.FINAL, "final"))
    terminal = TerminalEvent(
        generation,
        1,
        TerminalKind.FINISHED,
        "finished",
        10,
        transferred_outputs=("output/final",),
    )
    buffer.publish_terminal(terminal)
    assert buffer.mailbox.event is terminal


def test_chunk_decode_requires_monotonic_canonical_commit() -> None:
    buffer = OutputStreamBuffer(_generation(), max_frames=8, max_bytes=64)
    with pytest.raises(OutputStreamError, match="earlier committed"):
        buffer.publish(
            _frame(
                0,
                StreamFrameKind.CHUNK_DECODED,
                "decoded-before-commit",
                chunk_index=0,
            )
        )
    committed = _frame(0, StreamFrameKind.CHUNK_COMMITTED, "committed-0", chunk_index=0)
    decoded = _frame(1, StreamFrameKind.CHUNK_DECODED, "decoded-0", chunk_index=0)
    assert buffer.publish(committed).status is PublishStatus.ENQUEUED
    assert buffer.publish(decoded).status is PublishStatus.ENQUEUED
    with pytest.raises(OutputStreamError, match="strictly increasing"):
        buffer.publish(
            _frame(2, StreamFrameKind.CHUNK_COMMITTED, "commit-again", chunk_index=0)
        )


def test_trajectory_has_exact_row_step_stride_and_byte_budget() -> None:
    generation = _generation()
    row_0 = BatchRowKey(generation, "output-0", "guided")
    row_1 = BatchRowKey(generation, "output-1", "guided")
    records = (
        TrajectoryRecord(
            row_0,
            2,
            0.5,
            0.5,
            (
                TrajectoryValue(
                    "latent",
                    TrajectoryValueKind.LATENT,
                    _handle("trajectory-2", 4),
                ),
            ),
        ),
        TrajectoryRecord(
            row_1,
            2,
            0.5,
            0.5,
            (),
            TrajectoryRowStatus.INACTIVE,
        ),
        TrajectoryRecord(
            row_0,
            0,
            1.0,
            1.0,
            (
                TrajectoryValue(
                    "noise",
                    TrajectoryValueKind.NOISE_PREDICTION,
                    _handle("trajectory-0", 4, ArtifactKind.NOISE_PREDICTION),
                ),
            ),
        ),
        TrajectoryRecord(
            row_1,
            0,
            1.0,
            1.0,
            (
                TrajectoryValue(
                    "log-prob",
                    TrajectoryValueKind.LOG_PROB,
                    _handle("trajectory-log-prob", 4, ArtifactKind.TENSOR),
                ),
            ),
        ),
    )
    trajectory = TrajectoryArtifact(generation, 2, records, 12)
    assert tuple(item.step_index for item in trajectory.records) == (0, 0, 2, 2)
    assert trajectory.nbytes == 12
    with pytest.raises(OutputStreamError, match="hard byte budget"):
        replace(trajectory, max_bytes=11)
    with pytest.raises(OutputStreamError, match="stride"):
        replace(
            trajectory,
            records=(
                TrajectoryRecord(
                    row_0,
                    1,
                    0.75,
                    0.75,
                    (
                        TrajectoryValue(
                            "decoded",
                            TrajectoryValueKind.DECODED,
                            _handle("trajectory-1", 4, ArtifactKind.IMAGE),
                        ),
                    ),
                ),
            ),
        )
    with pytest.raises(OutputStreamError, match="stable row set"):
        replace(trajectory, records=records[:-1])


def test_transport_ack_transfers_ownership_disconnect_aborts_and_releases() -> None:
    buffer = OutputStreamBuffer(_generation(), max_frames=3, max_bytes=24)
    released = []
    aborted = []

    class Sink:
        def release(self, handle, *, reason):
            released.append((handle.handle_id, reason))

    transport = OutputTransport(buffer, Sink(), aborted.append)
    preview = _frame(0, StreamFrameKind.PREVIEW, "preview", step_index=0)
    final = _frame(1, StreamFrameKind.FINAL, "final")
    transport.publish(preview)
    transport.publish(final)
    delivered = transport.poll()
    assert delivered == preview
    assert transport.acknowledge(preview.frame_id) == preview
    assert not released
    assert transport.disconnect() == (final,)
    assert aborted == [_generation()]
    assert released == [("output/final", "disconnected")]


@pytest.mark.parametrize("cancelled", [False, True])
def test_disconnect_retains_original_frames_when_abort_fails(cancelled) -> None:
    import asyncio
    from omni_flow_data_flow_v2_native import NativeRpcUnconfirmed

    buffer = OutputStreamBuffer(_generation(), max_frames=2, max_bytes=16)
    released = []
    failure = asyncio.CancelledError("abort observer cancelled") if cancelled else NativeRpcUnconfirmed("abort fence unknown")

    class Sink:
        def release(self, handle, *, reason):
            released.append(handle)

    def abort(generation):
        assert generation == _generation()
        raise failure

    transport = OutputTransport(buffer, Sink(), abort)
    frame = _frame(0, StreamFrameKind.FINAL, "retained")
    transport.publish(frame)
    for _ in range(2):
        with pytest.raises(type(failure)) as caught:
            transport.disconnect()
        assert caught.value is failure
        assert buffer.retained_frames == 1
        assert buffer.retained_bytes == frame.nbytes
        assert released == []
    assert transport.poll() is frame
    # No fabricated completion or release: the original owner keeps the frame.


def test_projection_handoff_transfers_only_taken_frame_without_release() -> None:
    buffer = OutputStreamBuffer(_generation(), max_frames=2, max_bytes=16)
    released = []

    class Sink:
        def release(self, handle, *, reason):
            released.append((handle.handle_id, reason))

    transport = OutputTransport(buffer, Sink(), lambda generation: None)
    first = _frame(0, StreamFrameKind.PREVIEW, "projected", step_index=0)
    final = _frame(1, StreamFrameKind.FINAL, "queued")
    transport.publish(first)
    transport.publish(final)
    assert buffer.backpressured
    assert transport.take_for_projection() is first
    assert not buffer.backpressured
    assert buffer.retained_bytes == 8
    assert released == []
    with pytest.raises(OutputStreamError, match="only a delivered"):
        transport.acknowledge(first.frame_id)
    assert transport.disconnect() == (final,)
    assert released == [("output/queued", "disconnected")]
    assert transport.take_for_projection() is None


def test_output_uses_original_terminal_owner_and_rejects_other_generation() -> None:
    generation = _generation()
    mailbox = TerminalMailbox(generation)
    buffer = OutputStreamBuffer(
        generation, max_frames=1, max_bytes=8, terminal_mailbox=mailbox
    )
    assert buffer.mailbox is mailbox
    event = TerminalEvent(generation, 1, TerminalKind.FINISHED, "finished", 10)
    mailbox.publish(event)
    assert buffer.mailbox.event is event
    with pytest.raises(OutputStreamError, match="another request"):
        OutputStreamBuffer(
            replace(generation, generation=generation.generation + 1),
            max_frames=1, max_bytes=8, terminal_mailbox=mailbox,
        )


def test_expiry_releases_queued_and_delivered_handles() -> None:
    buffer = OutputStreamBuffer(_generation(), max_frames=2, max_bytes=16)
    released = []

    class Sink:
        def release(self, handle, *, reason):
            released.append((handle.handle_id, reason))

    transport = OutputTransport(buffer, Sink(), lambda generation: None)
    first = _frame(
        0,
        StreamFrameKind.PREVIEW,
        "preview-0",
        step_index=0,
        created_ns=1,
        expires_at_ns=5,
    )
    second = _frame(
        1,
        StreamFrameKind.PREVIEW,
        "preview-1",
        step_index=1,
        created_ns=1,
        expires_at_ns=10,
    )
    transport.publish(first)
    transport.publish(second)
    transport.poll()
    assert transport.expire(5) == (first,)
    assert released == [("output/preview-0", "expired")]
    assert buffer.retained_frames == 1


def test_failed_release_retains_handle_and_drains_remaining_outputs() -> None:
    buffer = OutputStreamBuffer(_generation(), max_frames=3, max_bytes=24)
    calls = []

    class Sink:
        def release(self, handle, *, reason):
            calls.append(handle.handle_id)
            if handle.handle_id == "output/first":
                raise RuntimeError("physical completion unknown")

    transport = OutputTransport(buffer, Sink(), lambda generation: None)
    first = _frame(0, StreamFrameKind.PREVIEW, "first", step_index=0)
    second = _frame(1, StreamFrameKind.FINAL, "second")
    transport.publish(first)
    transport.publish(second)
    with pytest.raises(ExceptionGroup, match="output release failed"):
        transport.disconnect()
    assert calls == ["output/first", "output/second"]
    assert transport._release_ledger.retained("output/first") is first.handles[0]
    assert transport._release_ledger.retained("output/second") is None
    # Unknown completion is quarantined, never silently retried.
    transport._release_frames((first, second), reason="disconnected")
    assert calls == ["output/first", "output/second"]


def test_output_release_callback_can_reenter_without_double_release() -> None:
    buffer = OutputStreamBuffer(_generation(), max_frames=2, max_bytes=16)
    calls = []
    frame = _frame(0, StreamFrameKind.FINAL, "reentrant")

    class Sink:
        def release(self, handle, *, reason):
            calls.append(handle.handle_id)
            assert not transport._release_ledger.terminal_safe
            transport._release_frames((frame,), reason=reason)

    transport = OutputTransport(buffer, Sink(), lambda generation: None)
    transport.publish(frame)
    transport.disconnect()
    assert calls == ["output/reentrant"]
    assert transport._release_ledger.terminal_safe


def test_output_handoff_precedes_displaced_cleanup_failure() -> None:
    from ..runtime.lifecycle import ResourceKind, ResourceLedger, ResourceStatus
    buffer = OutputStreamBuffer(_generation(), max_frames=1, max_bytes=8)
    resources = ResourceLedger()

    class Sink:
        def release(self, handle, *, reason):
            raise RuntimeError("old output cleanup failed")

    transport = OutputTransport(buffer, Sink(), lambda generation: None)
    first = _frame(0, StreamFrameKind.PREVIEW, "first", step_index=0)
    second = _frame(1, StreamFrameKind.PREVIEW, "second", step_index=1)
    for frame in (first, second):
        for handle in frame.handles:
            resources.acquire(handle.handle_id, ResourceKind.PRODUCER_OUTPUT, retained=handle)
    transport.publish(first, producer_resources=resources)
    with pytest.raises(ExceptionGroup, match="output release failed"):
        transport.publish(second, producer_resources=resources)
    assert all(record.status is ResourceStatus.TRANSFERRED for record in resources.records)
    assert buffer.pop() is second
    assert transport._release_ledger.retained("output/first") is first.handles[0]


def test_backpressure_keeps_producer_ownership() -> None:
    from ..runtime.lifecycle import ResourceKind, ResourceLedger, ResourceStatus
    buffer = OutputStreamBuffer(_generation(), max_frames=1, max_bytes=8)
    buffer.publish(_frame(0, StreamFrameKind.PREVIEW, "first", step_index=0))
    resources = ResourceLedger()
    final = _frame(1, StreamFrameKind.FINAL, "final")
    handle = final.handles[0]
    resources.acquire(handle.handle_id, ResourceKind.PRODUCER_OUTPUT, retained=handle)
    assert buffer.publish(final, producer_resources=resources).status is PublishStatus.BACKPRESSURED
    assert resources.records[0].status is ResourceStatus.ACTIVE
    assert resources.retained(handle.handle_id) is handle


def test_native_output_ownership_includes_trajectory_without_python_enumeration(monkeypatch) -> None:
    from ..runtime.lifecycle import ResourceLedger, ResourceStatus

    generation = _generation()
    direct = _handle("direct", 4)
    nested = _handle("nested", 4)
    record = TrajectoryRecord(
        BatchRowKey(generation, "output-0", "guided"), 0, 1.0, 1.0,
        (TrajectoryValue("latent", TrajectoryValueKind.LATENT, nested),),
    )
    frame = OutputFrame(
        generation, 0, StreamFrameKind.TRAJECTORY, "output-0", (direct,),
        trajectory=TrajectoryArtifact(generation, 1, (record,), 4),
    )

    def forbidden(_):
        raise AssertionError("framework output enumeration must remain native")

    monkeypatch.setattr(TrajectoryRecord, "handles", property(forbidden))
    monkeypatch.setattr(OutputFrame, "nbytes", property(forbidden))
    resources = ResourceLedger()
    resources.acquire_output_frame(frame)
    assert resources.retained(direct.handle_id) is direct
    assert resources.retained(nested.handle_id) is nested
    calls = []

    class Sink:
        def release(self, handle, *, reason):
            calls.append((handle, reason))
            if handle is direct:
                raise RuntimeError("retain failed direct output")

    buffer = OutputStreamBuffer(generation, max_frames=1, max_bytes=8)
    transport = OutputTransport(buffer, Sink(), lambda _: None)
    transport.publish(frame, producer_resources=resources)
    assert buffer.retained_bytes == 8
    assert all(row.status is ResourceStatus.TRANSFERRED for row in resources.records)
    with pytest.raises(ExceptionGroup, match="output release failed"):
        transport.disconnect()
    assert calls == [(direct, "disconnected"), (nested, "disconnected")]
    assert transport._release_ledger.retained(direct.handle_id) is direct
    assert transport._release_ledger.retained(nested.handle_id) is None
    transport._release_frames((frame,), reason="disconnected")
    assert len(calls) == 2


def test_native_output_batch_resumes_after_ack_without_republishing() -> None:
    from omni_flow_data_flow_v2_native import NativeOutputBatch, NativeOutputStreamError
    from ..events import TerminalMailbox
    from ..runtime.lifecycle import ResourceLedger, ResourceStatus
    first = _frame(0, StreamFrameKind.RESULT_READY, "first")
    second = _frame(1, StreamFrameKind.FINAL, "second")
    key = TerminalMailbox._key(_generation())
    with pytest.raises(NativeOutputStreamError, match="request/sequence ownership"):
        NativeOutputBatch(key, 0, (second, first))
    batch = NativeOutputBatch(key, 0, (first, second))
    resources = ResourceLedger()
    for frame in (first, second):
        resources.acquire_output_frame(frame)

    class Sink:
        def release(self, handle, *, reason):
            raise AssertionError("durable output must remain until ACK")

    transport = OutputTransport(OutputStreamBuffer(_generation(), max_frames=1, max_bytes=8), Sink(), lambda _: None)
    assert not transport.flush_batch(batch, producer_resources=resources)
    assert batch.sequence == 1
    statuses = {row.resource_id: row.status for row in resources.records}
    assert statuses[first.handles[0].handle_id] is ResourceStatus.TRANSFERRED
    assert statuses[second.handles[0].handle_id] is ResourceStatus.ACTIVE
    assert not transport.flush_batch(batch, producer_resources=resources)
    assert batch.sequence == 1
    assert transport.poll() is first
    transport.acknowledge(first.frame_id)
    assert transport.flush_batch(batch, producer_resources=resources)
    assert batch.sequence == 2
    assert transport.poll() is second
    assert transport.flush_batch(batch, producer_resources=resources)
    assert batch.sequence == 2


def test_native_output_batch_cleanup_failure_keeps_accepted_progress_and_rejects_reentry() -> None:
    from omni_flow_data_flow_v2_native import NativeOutputBatch
    from ..events import TerminalMailbox
    from ..runtime.lifecycle import ResourceLedger
    frames = tuple(_frame(index, StreamFrameKind.PREVIEW, str(index), step_index=index) for index in range(2))
    batch = NativeOutputBatch(TerminalMailbox._key(_generation()), 0, frames)
    resources = ResourceLedger()
    for frame in frames:
        resources.acquire_output_frame(frame)
    calls = []

    class Sink:
        def release(self, handle, *, reason):
            calls.append(handle)
            assert batch.sequence == 2
            with pytest.raises(OutputStreamError, match="already progressing"):
                transport.flush_batch(batch, producer_resources=resources)
            raise RuntimeError("retain displaced output")

    transport = OutputTransport(OutputStreamBuffer(_generation(), max_frames=1, max_bytes=8), Sink(), lambda _: None)
    with pytest.raises(ExceptionGroup, match="output release failed"):
        transport.flush_batch(batch, producer_resources=resources)
    assert batch.sequence == 2
    assert transport._release_ledger.retained(frames[0].handles[0].handle_id) is frames[0].handles[0]
    assert transport.poll() is frames[1]
    assert transport.flush_batch(batch, producer_resources=resources)
    assert calls == [frames[0].handles[0]]


def test_invalid_producer_handoff_does_not_consume_frame() -> None:
    from ..runtime.lifecycle import ResourceKind, ResourceLedger
    buffer = OutputStreamBuffer(_generation(), max_frames=1, max_bytes=8)
    frame = _frame(0, StreamFrameKind.FINAL, "final")
    wrong = ResourceLedger()
    wrong.acquire(frame.handles[0].handle_id, ResourceKind.TMP_REF)
    with pytest.raises(OutputStreamError, match="not transferable"):
        buffer.publish(frame, producer_resources=wrong)
    assert buffer.retained_frames == 0
    right = ResourceLedger()
    right.acquire(frame.handles[0].handle_id, ResourceKind.PRODUCER_OUTPUT, retained=frame.handles[0])
    assert buffer.publish(frame, producer_resources=right).status is PublishStatus.ENQUEUED


def test_output_rejects_borrowed_or_unfenced_handles() -> None:
    handle = _handle("unsafe")
    with pytest.raises(OutputStreamError, match="borrowed"):
        OutputFrame(
            _generation(),
            0,
            StreamFrameKind.FINAL,
            "output",
            (replace(handle, ownership=Ownership.BORROWED),),
        )
    with pytest.raises(OutputStreamError, match="ready_fence"):
        OutputFrame(
            _generation(),
            0,
            StreamFrameKind.FINAL,
            "output",
            (replace(handle, ready_fence=None),),
        )


@pytest.mark.parametrize("binding", ["inherited", "instance"])
def test_drain_preserves_actual_buffer_disconnect_override(binding):
    calls = []
    class Buffer(OutputStreamBuffer):
        def disconnect(self):
            calls.append("disconnect")
            return super().disconnect()
    buffer = Buffer(_generation(), max_frames=2, max_bytes=32)
    if binding == "instance":
        original = buffer.disconnect
        def disconnect():
            calls.append("instance")
            return original()
        buffer.disconnect = disconnect
    class Sink:
        def release(self, handle, *, reason):
            calls.append((handle.handle_id, reason))
    transport = OutputTransport(buffer, Sink(), lambda generation: None)
    frame = _frame(0, StreamFrameKind.PREVIEW, "override", step_index=0)
    transport.publish(frame)
    assert transport.drain_outputs() == (frame,)
    assert calls[:1] == (["instance"] if binding == "instance" else ["disconnect"])
    assert calls[-1] == (frame.handles[0].handle_id, "disconnected")
    assert buffer.retained_frames == 0
