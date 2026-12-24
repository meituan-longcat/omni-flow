"""Numerical callback adapter for the shared native streaming compute owner."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any

@dataclass
class ScheduledItem:
    stream_key: Any
    batch_key: Any
    enqueued_at: float
    future: Any
    observation_links: tuple = ()

    @property
    def payload(self):
        return self.future.payload

class StreamingMicroBatchScheduler:
    """One native queue, fixed numerical worker and original completion per item."""
    def __init__(self, process_batch, *, max_batch_size=8, max_wait_ms=5.0,
                 thread_name="audio-decoder-batcher", initialize=None, failure_fence=None,
                 completion_fence=None, prioritize_first_chunk=True):
        from omni_flow.control_flow import native
        self._native = native()
        try:
            self._owner = self._native.NativeStreamingCompute(
                process_batch, self._native.NativeBusinessSession(), ScheduledItem,
                max_batch_size, max_wait_ms, initialize, failure_fence, thread_name,
                completion_fence, bool(prioritize_first_chunk),
            )
        except TypeError:
            self._owner = self._native.NativeStreamingCompute(
                process_batch, self._native.NativeBusinessSession(), ScheduledItem,
                max_batch_size, max_wait_ms, initialize, failure_fence, thread_name,
                completion_fence,
            )

    def submit(self, *, stream_key, batch_key, payload, on_complete=None, priority=None):
        if priority is None:
            seq = getattr(payload, "sequence_no", None)
            priority = 0 if seq == 0 else 1
        try:
            return self._owner.submit(stream_key, batch_key, payload, on_complete, int(priority))
        except TypeError:
            return self._owner.submit(stream_key, batch_key, payload, on_complete)

    def close_async(self):
        return self._owner.close()

    def close(self, *, wait=True):
        # Explicit observation of a native drain; production adapters await
        # close_async through the shared CompletionPort.
        work = self.close_async()
        if wait:
            work.wait()
            self.require_confirmed()

    def require_confirmed(self):
        return self._owner.require_confirmed()
