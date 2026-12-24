"""Thread-safe lifecycle and ordering store for opaque decoder state."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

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


class StreamStateStore:
    """Thin DTO adapter over the original native ordered-stream table."""

    def __init__(self, *, default_ttl_seconds=300.0):
        import sys
        from omni_flow.control_flow import native
        self._native = native().NativeStreamStateStore(
            sys.modules[__name__], default_ttl_seconds,
        )

    @property
    def default_ttl_seconds(self):
        return self._native.default_ttl_seconds

    def __len__(self):
        return len(self._native)

    def begin(self, key, state, *, next_sequence_no=0, ttl_seconds=None):
        return self._native.begin(key, state, next_sequence_no, ttl_seconds)

    def get(self, key, *, touch=True):
        return self._native.get(key, touch)

    def snapshot(self, key):
        return self._native.snapshot(key)

    def retain_pending(self, key):
        return self._native.retain_pending(key)

    def release_pending(self, key):
        return self._native.release_pending(key)

    def reserve(self, key, sequence_no):
        return self._native.reserve(key, sequence_no)

    def commit(self, key, sequence_no):
        return self._native.commit(key, sequence_no)

    def release(self, key, sequence_no):
        return self._native.release(key, sequence_no)

    def finalize(self, key, *, expected_sequence_no=None):
        return self._native.finalize(key, expected_sequence_no)

    def abort(self, key):
        return self._native.abort(key)

    def sweep_expired(self):
        return self._native.sweep_expired()

    def keys(self):
        return self._native.keys()
