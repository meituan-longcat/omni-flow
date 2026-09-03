"""Dependency-light fair micro-batching for streaming decoder chunks."""

from __future__ import annotations

import concurrent.futures
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, Hashable, List, Sequence

from .types import StreamKey


@dataclass
class ScheduledItem:
    stream_key: StreamKey
    batch_key: Hashable
    payload: Any
    enqueued_at: float
    future: concurrent.futures.Future = field(
        default_factory=concurrent.futures.Future, repr=False
    )


class FairMicroBatchQueue:
    """FIFO per stream, oldest-compatible-first across streams.

    At most one item from a stream is returned in a batch. This preserves
    stream order and prevents one long utterance from monopolizing a batch.
    """

    def __init__(
        self,
        *,
        max_batch_size: int,
        max_wait_ms: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_batch_size < 1:
            raise ValueError("max_batch_size must be >= 1")
        if max_wait_ms < 0:
            raise ValueError("max_wait_ms must be >= 0")
        self.max_batch_size = max_batch_size
        self.max_wait_seconds = max_wait_ms / 1000.0
        self._clock = clock
        self._queues: Dict[StreamKey, Deque[ScheduledItem]] = {}
        self._closed = False
        self._condition = threading.Condition()

    def put(self, item: ScheduledItem) -> None:
        with self._condition:
            if self._closed:
                raise RuntimeError("decoder micro-batch queue is closed")
            self._queues.setdefault(item.stream_key, deque()).append(item)
            self._condition.notify_all()

    def take(self) -> List[ScheduledItem]:
        with self._condition:
            while not self._queues and not self._closed:
                self._condition.wait()
            if not self._queues:
                return []

            while True:
                anchor = min(
                    (queue[0] for queue in self._queues.values()),
                    key=lambda item: item.enqueued_at,
                )
                compatible = sum(
                    queue[0].batch_key == anchor.batch_key
                    for queue in self._queues.values()
                )
                age = max(0.0, self._clock() - anchor.enqueued_at)
                remaining = self.max_wait_seconds - age
                if compatible >= self.max_batch_size or remaining <= 0 or self._closed:
                    break
                self._condition.wait(timeout=remaining)

            candidates = sorted(
                (
                    queue[0]
                    for queue in self._queues.values()
                    if queue[0].batch_key == anchor.batch_key
                ),
                key=lambda item: item.enqueued_at,
            )[: self.max_batch_size]
            for item in candidates:
                queue = self._queues[item.stream_key]
                popped = queue.popleft()
                assert popped is item
                if not queue:
                    del self._queues[item.stream_key]
            return candidates

    def close(self) -> List[ScheduledItem]:
        with self._condition:
            self._closed = True
            pending = [item for queue in self._queues.values() for item in queue]
            self._queues.clear()
            self._condition.notify_all()
            return pending


class StreamingMicroBatchScheduler:
    """Single-worker scheduler around :class:`FairMicroBatchQueue`."""

    def __init__(
        self,
        process_batch: Callable[[Sequence[ScheduledItem]], Sequence[Any]],
        *,
        max_batch_size: int = 8,
        max_wait_ms: float = 5.0,
        thread_name: str = "audio-decoder-batcher",
        initialize: Callable[[], None] | None = None,
    ) -> None:
        self._process_batch = process_batch
        self._initialize = initialize
        self._initialize_error: BaseException | None = None
        self._ready = threading.Event()
        self._queue = FairMicroBatchQueue(
            max_batch_size=max_batch_size, max_wait_ms=max_wait_ms
        )
        self._thread = threading.Thread(target=self._run, name=thread_name, daemon=True)
        self._thread.start()
        self._ready.wait()
        if self._initialize_error is not None:
            raise RuntimeError(
                "audio decoder worker initialization failed"
            ) from self._initialize_error

    def submit(
        self, *, stream_key: StreamKey, batch_key: Hashable, payload: Any
    ) -> concurrent.futures.Future:
        item = ScheduledItem(
            stream_key=stream_key,
            batch_key=batch_key,
            payload=payload,
            enqueued_at=time.monotonic(),
        )
        self._queue.put(item)
        return item.future

    def close(self, *, wait: bool = True) -> None:
        error = concurrent.futures.CancelledError("audio decoder scheduler closed")
        for item in self._queue.close():
            if not item.future.done():
                item.future.set_exception(error)
        if wait and threading.current_thread() is not self._thread:
            self._thread.join()

    def _run(self) -> None:
        try:
            if self._initialize is not None:
                self._initialize()
        except BaseException as exc:
            self._initialize_error = exc
            self._ready.set()
            return
        self._ready.set()
        while True:
            items = self._queue.take()
            if not items:
                return
            try:
                outputs = list(self._process_batch(items))
                if len(outputs) != len(items):
                    raise RuntimeError(
                        f"decoder batch returned {len(outputs)} outputs for {len(items)} inputs"
                    )
            except BaseException as exc:
                for item in items:
                    if not item.future.done():
                        item.future.set_exception(exc)
            else:
                for item, output in zip(items, outputs):
                    if not item.future.done():
                        item.future.set_result(output)
