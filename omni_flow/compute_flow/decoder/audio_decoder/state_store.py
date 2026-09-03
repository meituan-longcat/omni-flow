"""Thread-safe lifecycle and ordering store for opaque decoder state."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict

from .types import StreamKey


class StreamStateError(RuntimeError):
    pass


class UnknownStreamError(StreamStateError):
    pass


class DuplicateStreamError(StreamStateError):
    pass


class OutOfOrderChunkError(StreamStateError):
    def __init__(self, key: StreamKey, expected: int, actual: int) -> None:
        super().__init__(
            f"out-of-order chunk for {key}: expected sequence {expected}, got {actual}"
        )
        self.key = key
        self.expected = expected
        self.actual = actual


class StreamBusyError(StreamStateError):
    pass


@dataclass(frozen=True)
class StreamStateSnapshot:
    key: StreamKey
    state: Any
    next_sequence_no: int
    created_at: float
    last_access_at: float
    expires_at: float | None
    leased_sequence_no: int | None
    pending_count: int


@dataclass(frozen=True)
class EvictedStream:
    key: StreamKey
    state: Any
    reason: str


@dataclass
class _Record:
    state: Any
    next_sequence_no: int
    created_at: float
    last_access_at: float
    expires_at: float | None
    ttl_seconds: float | None
    leased_sequence_no: int | None = None
    pending_count: int = 0


class StreamStateStore:
    """Own decoder stream state and atomically reserve ordered chunks.

    The store does not call model code while holding its lock. ``sweep_expired``
    returns evicted values so the owner can invoke ``hook.abort(state)`` safely.
    """

    def __init__(
        self,
        *,
        default_ttl_seconds: float | None = 300.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if default_ttl_seconds is not None and default_ttl_seconds <= 0:
            raise ValueError("default_ttl_seconds must be > 0 or None")
        self.default_ttl_seconds = default_ttl_seconds
        self._clock = clock
        self._records: Dict[StreamKey, _Record] = {}
        self._lock = threading.RLock()

    def __len__(self) -> int:
        with self._lock:
            return len(self._records)

    def begin(
        self,
        key: StreamKey,
        state: Any,
        *,
        next_sequence_no: int = 0,
        ttl_seconds: float | None = None,
    ) -> Any:
        if next_sequence_no < 0:
            raise ValueError("next_sequence_no must be >= 0")
        ttl = self.default_ttl_seconds if ttl_seconds is None else ttl_seconds
        if ttl is not None and ttl <= 0:
            raise ValueError("ttl_seconds must be > 0 or None")
        now = self._clock()
        with self._lock:
            if key in self._records:
                raise DuplicateStreamError(f"stream already exists: {key}")
            self._records[key] = _Record(
                state=state,
                next_sequence_no=next_sequence_no,
                created_at=now,
                last_access_at=now,
                expires_at=None if ttl is None else now + ttl,
                ttl_seconds=ttl,
            )
        return state

    def get(self, key: StreamKey, *, touch: bool = True) -> Any:
        with self._lock:
            record = self._require(key)
            if touch:
                self._touch(record)
            return record.state

    def snapshot(self, key: StreamKey) -> StreamStateSnapshot:
        with self._lock:
            record = self._require(key)
            return StreamStateSnapshot(
                key=key,
                state=record.state,
                next_sequence_no=record.next_sequence_no,
                created_at=record.created_at,
                last_access_at=record.last_access_at,
                expires_at=record.expires_at,
                leased_sequence_no=record.leased_sequence_no,
                pending_count=record.pending_count,
            )

    def retain_pending(self, key: StreamKey) -> None:
        """Keep a queued scheduler item alive until its Future settles."""

        with self._lock:
            record = self._require(key)
            record.pending_count += 1
            self._touch(record)

    def release_pending(self, key: StreamKey) -> bool:
        """Drop one queued-item reference, tolerating an explicit abort."""

        with self._lock:
            record = self._records.get(key)
            if record is None:
                return False
            if record.pending_count <= 0:
                raise StreamStateError(
                    f"stream {key} has no pending scheduler item"
                )
            record.pending_count -= 1
            self._touch(record)
            return True

    def reserve(self, key: StreamKey, sequence_no: int) -> Any:
        """Atomically check order and lease a chunk to one device batch."""

        with self._lock:
            record = self._require(key)
            if record.leased_sequence_no is not None:
                raise StreamBusyError(
                    f"stream {key} already has sequence {record.leased_sequence_no} in flight"
                )
            if sequence_no != record.next_sequence_no:
                raise OutOfOrderChunkError(key, record.next_sequence_no, sequence_no)
            record.leased_sequence_no = sequence_no
            self._touch(record)
            return record.state

    def commit(self, key: StreamKey, sequence_no: int) -> None:
        with self._lock:
            record = self._require(key)
            if record.leased_sequence_no != sequence_no:
                raise StreamStateError(
                    f"cannot commit unreserved sequence {sequence_no} for {key}"
                )
            record.next_sequence_no += 1
            record.leased_sequence_no = None
            self._touch(record)

    def release(self, key: StreamKey, sequence_no: int) -> None:
        """Release a failed batch without advancing stream order."""

        with self._lock:
            record = self._require(key)
            if record.leased_sequence_no != sequence_no:
                raise StreamStateError(
                    f"cannot release unreserved sequence {sequence_no} for {key}"
                )
            record.leased_sequence_no = None
            self._touch(record)

    def finalize(self, key: StreamKey, *, expected_sequence_no: int | None = None) -> Any:
        with self._lock:
            record = self._require(key)
            if record.leased_sequence_no is not None:
                raise StreamBusyError(f"cannot finalize stream with an in-flight chunk: {key}")
            if (
                expected_sequence_no is not None
                and record.next_sequence_no != expected_sequence_no
            ):
                raise OutOfOrderChunkError(
                    key, record.next_sequence_no, expected_sequence_no
                )
            return self._records.pop(key).state

    def abort(self, key: StreamKey) -> Any:
        with self._lock:
            return self._records.pop(key, None).state if key in self._records else None

    def sweep_expired(self) -> tuple[EvictedStream, ...]:
        now = self._clock()
        evicted = []
        with self._lock:
            for key, record in tuple(self._records.items()):
                if (
                    record.leased_sequence_no is None
                    and record.pending_count == 0
                    and record.expires_at is not None
                    and record.expires_at <= now
                ):
                    self._records.pop(key)
                    evicted.append(EvictedStream(key, record.state, "ttl"))
        return tuple(evicted)

    def keys(self) -> tuple[StreamKey, ...]:
        with self._lock:
            return tuple(self._records)

    def _require(self, key: StreamKey) -> _Record:
        try:
            return self._records[key]
        except KeyError as exc:
            raise UnknownStreamError(f"unknown decoder stream: {key}") from exc

    def _touch(self, record: _Record) -> None:
        now = self._clock()
        record.last_access_at = now
        if record.ttl_seconds is not None:
            record.expires_at = now + record.ttl_seconds
