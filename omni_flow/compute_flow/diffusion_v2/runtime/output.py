# SPDX-License-Identifier: Apache-2.0
"""Bounded streaming frames with independent exactly-once terminal control."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from threading import RLock

from ..artifacts import ArtifactKind, Ownership, TensorHandle
from ..events import TerminalEvent, TerminalMailbox
from ..identity import BatchRowKey, FrozenParams, RequestGeneration, stable_digest


class OutputStreamError(ValueError):
    """Raised when stream ordering, ownership, or accounting is ambiguous."""


class StreamFrameKind(str, Enum):
    PREVIEW = "preview"
    CHUNK_COMMITTED = "chunk_committed"
    CHUNK_DECODED = "chunk_decoded"
    RESULT_READY = "result_ready"
    TRAJECTORY = "trajectory"
    FINAL = "final"


class PreviewPressurePolicy(str, Enum):
    COALESCE = "coalesce"
    BLOCK = "block"


class PublishStatus(str, Enum):
    ENQUEUED = "enqueued"
    COALESCED = "coalesced"
    DROPPED = "dropped"
    BACKPRESSURED = "backpressured"


class TrajectoryValueKind(str, Enum):
    LATENT = "latent"
    NOISE_PREDICTION = "noise_prediction"
    DECODED = "decoded"
    LOG_PROB = "log_prob"


class TrajectoryRowStatus(str, Enum):
    ACTIVE = "active"
    INACTIVE = "inactive"
    TERMINAL = "terminal"


@dataclass(frozen=True, slots=True)
class TrajectoryValue:
    name: str
    kind: TrajectoryValueKind
    handle: TensorHandle

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise OutputStreamError("trajectory value name must be non-empty")
        if not isinstance(self.kind, TrajectoryValueKind):
            object.__setattr__(self, "kind", TrajectoryValueKind(self.kind))
        if not isinstance(self.handle, TensorHandle):
            raise OutputStreamError("trajectory value requires TensorHandle")
        if self.handle.ownership is Ownership.BORROWED:
            raise OutputStreamError(
                "borrowed trajectory handle cannot cross output ownership"
            )
        if self.handle.ready_fence is None or self.handle.nbytes is None:
            raise OutputStreamError(
                "trajectory handles require ready_fence and exact nbytes"
            )
        allowed_artifacts = {
            TrajectoryValueKind.LATENT: {ArtifactKind.LATENT},
            TrajectoryValueKind.NOISE_PREDICTION: {ArtifactKind.NOISE_PREDICTION},
            TrajectoryValueKind.DECODED: {
                ArtifactKind.TENSOR,
                ArtifactKind.IMAGE,
                ArtifactKind.VIDEO,
                ArtifactKind.AUDIO,
                ArtifactKind.ACTION,
            },
            TrajectoryValueKind.LOG_PROB: {ArtifactKind.TENSOR},
        }
        if self.handle.spec.kind not in allowed_artifacts[self.kind]:
            raise OutputStreamError(
                "trajectory value kind does not match its artifact kind"
            )


@dataclass(frozen=True, slots=True)
class TrajectoryRecord:
    row_key: BatchRowKey
    step_index: int
    timestep: float
    sigma: float
    values: tuple[TrajectoryValue, ...]
    status: TrajectoryRowStatus = TrajectoryRowStatus.ACTIVE

    def __post_init__(self) -> None:
        if not isinstance(self.row_key, BatchRowKey):
            raise OutputStreamError("trajectory record requires BatchRowKey")
        if (
            isinstance(self.step_index, bool)
            or not isinstance(self.step_index, int)
            or self.step_index < 0
        ):
            raise OutputStreamError("trajectory step_index must be non-negative")
        for name in ("timestep", "sigma"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                raise OutputStreamError(f"trajectory {name} must be finite")
        if not isinstance(self.status, TrajectoryRowStatus):
            object.__setattr__(self, "status", TrajectoryRowStatus(self.status))
        values = tuple(self.values)
        if not all(isinstance(item, TrajectoryValue) for item in values):
            raise OutputStreamError("trajectory values must contain TrajectoryValue")
        if self.status is TrajectoryRowStatus.ACTIVE and not values:
            raise OutputStreamError("active trajectory row requires values")
        if self.status is not TrajectoryRowStatus.ACTIVE and values:
            raise OutputStreamError("inactive or terminal trajectory row has no values")
        if len({item.name for item in values}) != len(values):
            raise OutputStreamError(
                "trajectory value names must be unique per row-step"
            )
        if len({item.handle.handle_id for item in values}) != len(values):
            raise OutputStreamError("trajectory handles contain duplicates")
        object.__setattr__(self, "values", values)

    @property
    def handles(self) -> tuple[TensorHandle, ...]:
        return tuple(value.handle for value in self.values)

    @property
    def nbytes(self) -> int:
        return sum(handle.nbytes or 0 for handle in self.handles)


@dataclass(frozen=True, slots=True)
class TrajectoryArtifact:
    request_generation: RequestGeneration
    stride: int
    records: tuple[TrajectoryRecord, ...]
    max_bytes: int

    def __post_init__(self) -> None:
        if not isinstance(self.request_generation, RequestGeneration):
            raise OutputStreamError("trajectory requires RequestGeneration")
        for name in ("stride", "max_bytes"):
            value = getattr(self, name)
            minimum = 1 if name == "stride" else 0
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise OutputStreamError(f"trajectory {name} is invalid")
        records = tuple(self.records)
        if not records or not all(
            isinstance(item, TrajectoryRecord) for item in records
        ):
            raise OutputStreamError("trajectory records must be non-empty")
        identities = tuple((item.row_key, item.step_index) for item in records)
        if len(set(identities)) != len(identities):
            raise OutputStreamError("trajectory row-step identities must be unique")
        if any(
            item.row_key.request_generation != self.request_generation
            for item in records
        ):
            raise OutputStreamError("trajectory record belongs to another request")
        handle_ids = tuple(
            handle.handle_id for record in records for handle in record.handles
        )
        if len(set(handle_ids)) != len(handle_ids):
            raise OutputStreamError(
                "trajectory handles must have unique ownership identities"
            )
        ordered = tuple(
            sorted(
                records,
                key=lambda item: (
                    item.step_index,
                    item.row_key.output_id,
                    item.row_key.branch_id,
                ),
            )
        )
        if any(item.step_index % self.stride for item in ordered):
            raise OutputStreamError("trajectory step does not satisfy stride")
        rows_by_step: dict[int, frozenset[BatchRowKey]] = {}
        for item in ordered:
            rows_by_step.setdefault(item.step_index, frozenset())
            rows_by_step[item.step_index] = rows_by_step[item.step_index].union(
                (item.row_key,)
            )
        expected_rows = next(iter(rows_by_step.values()))
        if any(rows != expected_rows for rows in rows_by_step.values()):
            raise OutputStreamError(
                "trajectory must preserve a stable row set at every sampled step"
            )
        if self.max_bytes == 0 or sum(item.nbytes for item in ordered) > self.max_bytes:
            raise OutputStreamError("trajectory exceeds its hard byte budget")
        object.__setattr__(self, "records", ordered)

    @property
    def nbytes(self) -> int:
        return sum(item.nbytes for item in self.records)


@dataclass(frozen=True, slots=True)
class OutputFrame:
    request_generation: RequestGeneration
    sequence: int
    kind: StreamFrameKind
    output_id: str
    handles: tuple[TensorHandle, ...] = ()
    chunk_index: int | None = None
    step_index: int | None = None
    created_ns: int = 0
    expires_at_ns: int | None = None
    trajectory: TrajectoryArtifact | None = None
    metadata: FrozenParams = field(default_factory=FrozenParams)

    def __post_init__(self) -> None:
        if not isinstance(self.request_generation, RequestGeneration):
            raise OutputStreamError("output frame requires RequestGeneration")
        for name in ("sequence", "created_ns"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise OutputStreamError(f"{name} must be non-negative")
        if not isinstance(self.kind, StreamFrameKind):
            object.__setattr__(self, "kind", StreamFrameKind(self.kind))
        if not isinstance(self.output_id, str) or not self.output_id:
            raise OutputStreamError("output_id must be non-empty")
        handles = tuple(self.handles)
        if not all(isinstance(item, TensorHandle) for item in handles):
            raise OutputStreamError("frame handles must contain TensorHandle")
        if len({item.handle_id for item in handles}) != len(handles):
            raise OutputStreamError("frame handles contain duplicates")
        for handle in handles:
            if handle.ownership is Ownership.BORROWED:
                raise OutputStreamError("borrowed handle cannot cross output ownership")
            if handle.ready_fence is None or handle.nbytes is None:
                raise OutputStreamError(
                    "output handle requires ready_fence and exact nbytes"
                )
        object.__setattr__(self, "handles", handles)
        for name in ("chunk_index", "step_index", "expires_at_ns"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise OutputStreamError(f"{name} must be non-negative")
        if self.expires_at_ns is not None and self.expires_at_ns <= self.created_ns:
            raise OutputStreamError("expires_at_ns must be after created_ns")
        if self.kind is StreamFrameKind.PREVIEW and self.step_index is None:
            raise OutputStreamError("preview frame requires step_index")
        if (
            self.kind
            in {
                StreamFrameKind.CHUNK_COMMITTED,
                StreamFrameKind.CHUNK_DECODED,
            }
            and self.chunk_index is None
        ):
            raise OutputStreamError("chunk frame requires chunk_index")
        if self.kind is StreamFrameKind.TRAJECTORY:
            if not isinstance(self.trajectory, TrajectoryArtifact):
                raise OutputStreamError("trajectory frame requires TrajectoryArtifact")
            if self.trajectory.request_generation != self.request_generation:
                raise OutputStreamError("trajectory belongs to another request")
        elif self.trajectory is not None:
            raise OutputStreamError("trajectory payload requires trajectory frame kind")
        if not handles and self.trajectory is None:
            raise OutputStreamError("output frame must carry handles or trajectory")
        trajectory_ids = (
            set()
            if self.trajectory is None
            else {
                handle.handle_id
                for record in self.trajectory.records
                for handle in record.handles
            }
        )
        if trajectory_ids.intersection(handle.handle_id for handle in handles):
            raise OutputStreamError("output handle ownership is duplicated in frame")
        if not isinstance(self.metadata, FrozenParams):
            object.__setattr__(self, "metadata", FrozenParams(self.metadata))

    @property
    def durable(self) -> bool:
        return self.kind is not StreamFrameKind.PREVIEW

    @property
    def nbytes(self) -> int:
        direct = sum(handle.nbytes or 0 for handle in self.handles)
        return direct + (0 if self.trajectory is None else self.trajectory.nbytes)

    @property
    def stream_key(self) -> tuple[str, int | None]:
        return self.output_id, self.chunk_index

    @property
    def frame_id(self) -> str:
        return stable_digest(
            "diffusion-v2/output-frame",
            self.request_generation,
            self.sequence,
            self.kind,
            self.output_id,
            self.chunk_index,
            self.step_index,
            tuple(item.digest for item in self.handles),
            None if self.trajectory is None else self.trajectory.records,
            self.metadata,
        )


@dataclass(frozen=True, slots=True)
class PublishResult:
    status: PublishStatus
    displaced: tuple[OutputFrame, ...] = ()


class OutputStreamBuffer:
    """Counts queued plus delivered-unacked frames against both hard caps."""

    def __init__(
        self,
        request_generation: RequestGeneration,
        *,
        max_frames: int,
        max_bytes: int,
        preview_policy: PreviewPressurePolicy = PreviewPressurePolicy.COALESCE,
    ) -> None:
        if not isinstance(request_generation, RequestGeneration):
            raise OutputStreamError("stream buffer requires RequestGeneration")
        for name, value in (("max_frames", max_frames), ("max_bytes", max_bytes)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise OutputStreamError(f"{name} must be positive")
        if not isinstance(preview_policy, PreviewPressurePolicy):
            preview_policy = PreviewPressurePolicy(preview_policy)
        self.request_generation = request_generation
        self.max_frames = max_frames
        self.max_bytes = max_bytes
        self.preview_policy = preview_policy
        self.mailbox = TerminalMailbox(request_generation)
        self._queued: deque[str] = deque()
        self._frames: dict[str, OutputFrame] = {}
        self._delivered: set[str] = set()
        self._retained_bytes = 0
        self._last_sequence = -1
        self._last_committed_chunk = -1
        self._committed_chunks: set[int] = set()
        self._decoded_chunks: set[int] = set()
        self._final_enqueued = False
        self._seen_handle_ids: set[str] = set()
        self._lock = RLock()

    @property
    def retained_frames(self) -> int:
        with self._lock:
            return len(self._frames)

    @property
    def retained_bytes(self) -> int:
        with self._lock:
            return self._retained_bytes

    @property
    def backpressured(self) -> bool:
        with self._lock:
            return (
                len(self._frames) >= self.max_frames
                or self._retained_bytes >= self.max_bytes
            )

    def _fits(
        self, frame: OutputFrame, *, replacing: OutputFrame | None = None
    ) -> bool:
        frames = len(self._frames) + 1 - int(replacing is not None)
        size = self._retained_bytes + frame.nbytes
        if replacing is not None:
            size -= replacing.nbytes
        return frames <= self.max_frames and size <= self.max_bytes

    def publish(self, frame: OutputFrame) -> PublishResult:
        if not isinstance(frame, OutputFrame):
            raise OutputStreamError("publish requires OutputFrame")
        with self._lock:
            if frame.request_generation != self.request_generation:
                raise OutputStreamError("frame belongs to another request")
            if frame.sequence <= self._last_sequence:
                raise OutputStreamError("frame sequence must be strictly increasing")
            if self._final_enqueued:
                raise OutputStreamError("data cannot be published after final frame")
            if frame.kind is StreamFrameKind.CHUNK_COMMITTED:
                assert frame.chunk_index is not None
                if frame.chunk_index <= self._last_committed_chunk:
                    raise OutputStreamError(
                        "committed chunk indexes must be strictly increasing"
                    )
            if frame.kind is StreamFrameKind.CHUNK_DECODED:
                assert frame.chunk_index is not None
                if frame.chunk_index not in self._committed_chunks:
                    raise OutputStreamError(
                        "decoded chunk requires an earlier committed chunk"
                    )
                if frame.chunk_index in self._decoded_chunks:
                    raise OutputStreamError("chunk can only be decoded once")
            handle_ids = {handle.handle_id for handle in frame.handles}
            if frame.trajectory is not None:
                handle_ids.update(
                    handle.handle_id
                    for record in frame.trajectory.records
                    for handle in record.handles
                )
            if handle_ids.intersection(self._seen_handle_ids):
                raise OutputStreamError(
                    "output handle identity was already published by this stream"
                )
            if self._fits(frame):
                self._enqueue(frame)
                return PublishResult(PublishStatus.ENQUEUED)
            if frame.kind is not StreamFrameKind.PREVIEW:
                return PublishResult(PublishStatus.BACKPRESSURED)
            if self.preview_policy is PreviewPressurePolicy.BLOCK:
                return PublishResult(PublishStatus.BACKPRESSURED)
            replacement = next(
                (
                    self._frames[frame_id]
                    for frame_id in reversed(self._queued)
                    if self._frames[frame_id].kind is StreamFrameKind.PREVIEW
                    and self._frames[frame_id].stream_key == frame.stream_key
                ),
                None,
            )
            if replacement is None or not self._fits(frame, replacing=replacement):
                self._seen_handle_ids.update(handle_ids)
                return PublishResult(PublishStatus.DROPPED, (frame,))
            self._remove(replacement.frame_id)
            self._enqueue(frame)
            return PublishResult(PublishStatus.COALESCED, (replacement,))

    def _enqueue(self, frame: OutputFrame) -> None:
        frame_id = frame.frame_id
        self._queued.append(frame_id)
        self._frames[frame_id] = frame
        self._retained_bytes += frame.nbytes
        self._seen_handle_ids.update(handle.handle_id for handle in frame.handles)
        if frame.trajectory is not None:
            self._seen_handle_ids.update(
                handle.handle_id
                for record in frame.trajectory.records
                for handle in record.handles
            )
        self._last_sequence = frame.sequence
        if frame.kind is StreamFrameKind.CHUNK_COMMITTED:
            assert frame.chunk_index is not None
            self._last_committed_chunk = frame.chunk_index
            self._committed_chunks.add(frame.chunk_index)
        if frame.kind is StreamFrameKind.CHUNK_DECODED:
            assert frame.chunk_index is not None
            self._decoded_chunks.add(frame.chunk_index)
        if frame.kind is StreamFrameKind.FINAL:
            self._final_enqueued = True

    def pop(self) -> OutputFrame | None:
        with self._lock:
            if not self._queued:
                return None
            frame_id = self._queued.popleft()
            self._delivered.add(frame_id)
            return self._frames[frame_id]

    def acknowledge(self, frame_id: str) -> OutputFrame:
        with self._lock:
            if frame_id not in self._delivered:
                raise OutputStreamError("only a delivered frame can be acknowledged")
            return self._remove(frame_id)

    def publish_terminal(self, event: TerminalEvent) -> None:
        self.mailbox.publish(event)

    def expire(self, observed_ns: int) -> tuple[OutputFrame, ...]:
        if (
            isinstance(observed_ns, bool)
            or not isinstance(observed_ns, int)
            or observed_ns < 0
        ):
            raise OutputStreamError("observed_ns must be non-negative")
        with self._lock:
            expired = tuple(
                frame
                for frame in self._frames.values()
                if frame.expires_at_ns is not None
                and frame.expires_at_ns <= observed_ns
            )
            for frame in expired:
                self._remove(frame.frame_id)
            return tuple(sorted(expired, key=lambda item: item.sequence))

    def disconnect(self) -> tuple[OutputFrame, ...]:
        with self._lock:
            frames = tuple(
                sorted(self._frames.values(), key=lambda item: item.sequence)
            )
            for frame in frames:
                self._remove(frame.frame_id)
            return frames

    def _remove(self, frame_id: str) -> OutputFrame:
        frame = self._frames.pop(frame_id)
        self._retained_bytes -= frame.nbytes
        self._delivered.discard(frame_id)
        try:
            self._queued.remove(frame_id)
        except ValueError:
            pass
        return frame


__all__ = (
    "OutputFrame",
    "OutputStreamBuffer",
    "OutputStreamError",
    "PreviewPressurePolicy",
    "PublishResult",
    "PublishStatus",
    "StreamFrameKind",
    "TrajectoryArtifact",
    "TrajectoryRecord",
    "TrajectoryRowStatus",
    "TrajectoryValue",
    "TrajectoryValueKind",
)
