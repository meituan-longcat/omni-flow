from __future__ import annotations

from dataclasses import replace

import pytest

from .artifacts import (
    ArtifactKind,
    ArtifactSpec,
    FenceRef,
    Ownership,
    TensorHandle,
)
from .events import TerminalEvent, TerminalKind
from .identity import BatchRowKey
from .runtime.output import (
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
from .transport import OutputTransport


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
