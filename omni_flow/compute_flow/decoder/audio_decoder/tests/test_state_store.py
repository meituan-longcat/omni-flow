from __future__ import annotations

import pytest

from omni_flow.compute_flow.decoder.audio_decoder.state_store import (
    DuplicateStreamError,
    OutOfOrderChunkError,
    StreamStateStore,
    UnknownStreamError,
    StreamBusyError,
)
from omni_flow.compute_flow.decoder.audio_decoder.types import StreamKey


def _key(name: str = "r") -> StreamKey:
    return StreamKey("s", name, "g", "decoder", "epoch")


def test_ordered_reserve_commit_finalize() -> None:
    store = StreamStateStore(default_ttl_seconds=None)
    state = {"cache": []}
    store.begin(_key(), state)
    assert store.reserve(_key(), 0) is state
    store.commit(_key(), 0)
    assert store.snapshot(_key()).next_sequence_no == 1
    with pytest.raises(OutOfOrderChunkError):
        store.reserve(_key(), 0)
    assert store.finalize(_key(), expected_sequence_no=1) is state
    with pytest.raises(UnknownStreamError):
        store.get(_key())


def test_duplicate_release_and_abort_are_safe() -> None:
    store = StreamStateStore(default_ttl_seconds=None)
    store.begin(_key(), object())
    with pytest.raises(DuplicateStreamError):
        store.begin(_key(), object())
    store.reserve(_key(), 0)
    store.release(_key(), 0)
    store.reserve(_key(), 0)
    with pytest.raises(StreamBusyError):
        store.abort(_key())
    assert store.get(_key()) is not None
    store.release(_key(), 0)
    assert store.abort(_key()) is not None
    assert store.abort(_key()) is None


def test_ttl_eviction_returns_opaque_state() -> None:
    store = StreamStateStore(default_ttl_seconds=2.0)
    store._native._set_test_time(10.0)
    state = object()
    store.begin(_key(), state)
    store._native._set_test_time(11.0)
    assert store.get(_key()) is state
    store._native._set_test_time(12.9)
    assert store.sweep_expired() == ()
    store._native._set_test_time(13.1)
    evicted = store.sweep_expired()
    assert len(evicted) == 1 and evicted[0].state is state
