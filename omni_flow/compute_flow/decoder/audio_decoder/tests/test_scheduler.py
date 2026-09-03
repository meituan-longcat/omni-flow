from __future__ import annotations

import threading

from omni_flow.compute_flow.decoder.audio_decoder.scheduler import StreamingMicroBatchScheduler
from omni_flow.compute_flow.decoder.audio_decoder.types import StreamKey


def _key(index: int) -> StreamKey:
    return StreamKey("s", str(index), "g", "d", "e")


def test_scheduler_batches_distinct_streams_and_preserves_per_stream_order() -> None:
    seen = []
    release = threading.Event()

    def process(items):
        seen.append([(item.stream_key.request_id, item.payload) for item in items])
        if len(seen) == 1:
            release.wait(timeout=1)
        return [item.payload * 10 for item in items]

    scheduler = StreamingMicroBatchScheduler(process, max_batch_size=2, max_wait_ms=20)
    try:
        first = scheduler.submit(stream_key=_key(1), batch_key="a", payload=1)
        second = scheduler.submit(stream_key=_key(1), batch_key="a", payload=2)
        other = scheduler.submit(stream_key=_key(2), batch_key="a", payload=3)
        release.set()
        assert [first.result(2), second.result(2), other.result(2)] == [10, 20, 30]
        assert all(len({rid for rid, _ in batch}) == len(batch) for batch in seen)
        flattened = [value for batch in seen for rid, value in batch if rid == "1"]
        assert flattened == [1, 2]
    finally:
        scheduler.close()


def test_scheduler_does_not_mix_batch_keys() -> None:
    seen = []

    def process(items):
        seen.append({item.batch_key for item in items})
        return [item.payload for item in items]

    scheduler = StreamingMicroBatchScheduler(process, max_batch_size=4, max_wait_ms=1)
    try:
        futures = [
            scheduler.submit(stream_key=_key(i), batch_key=i % 2, payload=i)
            for i in range(4)
        ]
        assert [future.result(2) for future in futures] == list(range(4))
        assert all(len(keys) == 1 for keys in seen)
    finally:
        scheduler.close()


def test_scheduler_initializes_inside_worker_before_accepting_work() -> None:
    initialized = []
    caller_thread = threading.get_ident()
    scheduler = StreamingMicroBatchScheduler(
        lambda items: [item.payload for item in items],
        max_batch_size=1,
        max_wait_ms=0,
        initialize=lambda: initialized.append(threading.get_ident()),
    )
    try:
        assert len(initialized) == 1
        assert initialized[0] != caller_thread
        result = scheduler.submit(stream_key=_key(1), batch_key="a", payload=3)
        assert result.result(2) == 3
    finally:
        scheduler.close()
