"""Process-local, session-scoped graph-call admission.

The scheduler is deliberately independent of the cancellation control plane.
Graph calls in one session enter in FIFO order, while different sessions can
run concurrently.  Its futures are loop-neutral so one engine may be entered
from more than one event-loop thread.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import threading
from collections import deque
from dataclasses import dataclass, field


@dataclass(slots=True)
class _GCEntry:
    gc_id: str
    ready: concurrent.futures.Future[bool] = field(
        default_factory=concurrent.futures.Future
    )
    admitted: bool = False


class GCScheduler:
    """Serialize local graph calls within each session."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._sessions: dict[str, deque[_GCEntry]] = {}

    async def admit(self, session_id: str, gc_id: str) -> bool:
        """Wait until ``gc_id`` reaches the head of its session queue."""

        session_id = session_id or ""
        with self._lock:
            queue = self._sessions.setdefault(session_id, deque())
            entry = _GCEntry(gc_id)
            queue.append(entry)
            if len(queue) == 1:
                self._admit(entry)
        try:
            return await asyncio.wrap_future(entry.ready)
        except asyncio.CancelledError:
            await self.on_gc_finished(session_id, gc_id)
            raise

    async def on_gc_finished(self, session_id: str, gc_id: str) -> None:
        """Remove a running or queued call and admit the next local call."""

        session_id = session_id or ""
        with self._lock:
            queue = self._sessions.get(session_id)
            if not queue:
                return
            removed_head = queue[0].gc_id == gc_id
            retained: deque[_GCEntry] = deque()
            for entry in queue:
                if entry.gc_id == gc_id:
                    if not entry.ready.done():
                        entry.ready.set_result(False)
                    continue
                retained.append(entry)
            if retained:
                self._sessions[session_id] = retained
                if removed_head:
                    self._admit(retained[0])
            else:
                self._sessions.pop(session_id, None)

    async def cancel(
        self, session_id: str, gc_id: str | None = None
    ) -> list[str]:
        """Remove queued matches; an admitted call remains until it drains."""

        session_id = session_id or ""
        with self._lock:
            queue = self._sessions.get(session_id)
            if not queue:
                return []
            target_ids = [
                entry.gc_id
                for entry in queue
                if gc_id is None or entry.gc_id == gc_id
            ]
            retained: deque[_GCEntry] = deque()
            for entry in queue:
                matches = gc_id is None or entry.gc_id == gc_id
                if matches and not entry.admitted:
                    if not entry.ready.done():
                        entry.ready.set_result(False)
                    continue
                retained.append(entry)
            if retained:
                self._sessions[session_id] = retained
            else:
                self._sessions.pop(session_id, None)
            return target_ids

    async def prior_gc_ids(self, session_id: str, gc_id: str) -> list[str]:
        """Return calls already queued ahead of a new call."""

        with self._lock:
            return [
                entry.gc_id
                for entry in self._sessions.get(session_id or "", ())
                if entry.gc_id != gc_id
            ]

    def gc_ids_for_session(self, session_id: str) -> list[str]:
        with self._lock:
            return [
                entry.gc_id
                for entry in self._sessions.get(session_id or "", ())
            ]

    def queue_depth(self, session_id: str) -> int:
        with self._lock:
            return len(self._sessions.get(session_id or "", ()))

    def head_of(self, session_id: str) -> str | None:
        with self._lock:
            queue = self._sessions.get(session_id or "")
            return queue[0].gc_id if queue else None

    @staticmethod
    def _admit(entry: _GCEntry) -> None:
        entry.admitted = True
        if not entry.ready.done():
            entry.ready.set_result(True)


__all__ = ["GCScheduler"]
