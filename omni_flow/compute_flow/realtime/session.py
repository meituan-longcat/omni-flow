"""Reusable ordered state machine for finite realtime graph calls."""

from __future__ import annotations

import asyncio
import contextlib
import threading
import uuid
from dataclasses import dataclass
from enum import Enum
from typing import Any, Awaitable, Callable


class RealtimeSessionPhase(str, Enum):
    CREATED = "created"
    ACTIVE = "active"
    DRAINING = "draining"
    RESETTING = "resetting"
    CLOSED = "closed"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class RealtimeWork:
    sequence_no: int
    epoch: int
    payload: Any


WorkRunner = Callable[[RealtimeWork], Awaitable[None]]
ErrorHandler = Callable[[RealtimeWork, BaseException], Awaitable[None]]


def resolve_realtime_session_id(value: Any) -> str:
    """Normalize a transport session ID or create a private random one."""

    session_id = str(value or "").strip() or uuid.uuid4().hex
    if len(session_id) > 256:
        raise ValueError("realtime session_id exceeds 256 characters")
    if any(ord(character) < 0x20 or ord(character) == 0x7F for character in session_id):
        raise ValueError("realtime session_id contains control characters")
    return session_id


@dataclass(frozen=True, slots=True)
class RealtimeSessionAttachment:
    """One releasable ownership lease in a realtime session registry."""

    registry: "RealtimeSessionRegistry"
    session_id: str
    attachment_id: str

    def release(self) -> bool:
        return self.registry.detach(self.session_id, self.attachment_id)


class RealtimeSessionRegistry:
    """Process-local single-attachment ownership for realtime sessions."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._attachments: dict[str, str] = {}

    def attach(self, session_id: str, attachment_id: str) -> bool:
        session_id, attachment_id = str(session_id), str(attachment_id)
        if not session_id or not attachment_id:
            raise ValueError("session and attachment ids cannot be empty")
        with self._lock:
            owner = self._attachments.get(session_id)
            if owner is not None and owner != attachment_id:
                return False
            self._attachments[session_id] = attachment_id
            return True

    def claim(
        self, session_id: str, attachment_id: str | None = None
    ) -> RealtimeSessionAttachment | None:
        session_id = resolve_realtime_session_id(session_id)
        attachment_id = str(attachment_id or uuid.uuid4().hex)
        if not self.attach(session_id, attachment_id):
            return None
        return RealtimeSessionAttachment(self, session_id, attachment_id)

    def detach(self, session_id: str, attachment_id: str) -> bool:
        with self._lock:
            if self._attachments.get(str(session_id)) != str(attachment_id):
                return False
            self._attachments.pop(str(session_id), None)
            return True

    async def claim_after_detach(
        self,
        session_id: str,
        *,
        attachment_id: str | None = None,
        timeout_s: float = 3.0,
        poll_interval_s: float = 0.025,
    ) -> RealtimeSessionAttachment | None:
        """Claim after a brief closing-transport cleanup window."""

        session_id = resolve_realtime_session_id(session_id)
        attachment_id = str(attachment_id or uuid.uuid4().hex)
        if timeout_s < 0:
            raise ValueError("realtime reattach timeout cannot be negative")
        if poll_interval_s <= 0:
            raise ValueError("realtime reattach poll interval must be positive")
        loop = asyncio.get_running_loop()
        deadline = loop.time() + float(timeout_s)
        while True:
            attachment = self.claim(session_id, attachment_id)
            if attachment is not None:
                return attachment
            remaining = deadline - loop.time()
            if remaining <= 0:
                return None
            await asyncio.sleep(min(float(poll_interval_s), remaining))


class OrderedRealtimeGraphQueue:
    """Run bounded graph work FIFO within one session.

    The queue is the single owner of work sequence and active-work identity.
    Different sessions use different instances and therefore remain concurrent.
    Cancellation advances ``epoch`` before cancelling the worker, so callbacks
    can reject stale output by comparing their captured epoch with ``epoch``.
    """

    def __init__(
        self,
        session_id: str,
        runner: WorkRunner,
        *,
        max_pending: int = 8,
        on_error: ErrorHandler | None = None,
    ) -> None:
        if not session_id:
            raise ValueError("realtime graph queue requires session_id")
        if max_pending <= 0:
            raise ValueError("max_pending must be positive")
        self.session_id = str(session_id)
        self.runner = runner
        self.on_error = on_error
        self.phase = RealtimeSessionPhase.CREATED
        self.epoch = 0
        self._next_sequence_no = 0
        self._queue: asyncio.Queue[RealtimeWork | None] = asyncio.Queue(maxsize=max_pending)
        self._worker_task: asyncio.Task[None] | None = None
        self._active: RealtimeWork | None = None
        self._active_task: asyncio.Task[None] | None = None

    @property
    def active(self) -> RealtimeWork | None:
        return self._active

    @property
    def pending(self) -> int:
        return self._queue.qsize()

    def start(self) -> None:
        if self.phase is RealtimeSessionPhase.CLOSED:
            raise RuntimeError("cannot restart a closed realtime queue")
        if self._worker_task is None or self._worker_task.done():
            self.phase = RealtimeSessionPhase.ACTIVE
            self._worker_task = asyncio.create_task(
                self._worker(), name=f"realtime:{self.session_id}"
            )

    async def submit(self, payload: Any) -> RealtimeWork:
        if self.phase in {RealtimeSessionPhase.CLOSED, RealtimeSessionPhase.FAILED}:
            raise RuntimeError(f"realtime session is {self.phase.value}")
        self.start()
        work = RealtimeWork(self._next_sequence_no, self.epoch, payload)
        self._next_sequence_no += 1
        await self._queue.put(work)
        return work

    async def _worker(self) -> None:
        while True:
            work = await self._queue.get()
            if work is None:
                self._queue.task_done()
                return
            self._active = work
            self._active_task = asyncio.create_task(self.runner(work))
            try:
                await self._active_task
            except asyncio.CancelledError:
                # reset/cancel deliberately terminates the active graph task.
                pass
            except BaseException as exc:
                self.phase = RealtimeSessionPhase.FAILED
                self._discard_pending()
                if self.on_error is not None:
                    await self.on_error(work, exc)
            finally:
                self._active_task = None
                self._active = None
                self._queue.task_done()

    async def drain(self) -> None:
        if self.phase is RealtimeSessionPhase.CLOSED:
            return
        self.phase = RealtimeSessionPhase.DRAINING
        await self._queue.join()
        if self.phase is RealtimeSessionPhase.DRAINING:
            self.phase = RealtimeSessionPhase.ACTIVE

    def _discard_pending(self) -> None:
        while True:
            try:
                item = self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            if item is not None:
                self._queue.task_done()

    async def reset(
        self,
        *,
        reset_sequence: bool = False,
        cancel_active: bool = True,
    ) -> int:
        """Fence old work and optionally cancel the active runner task.

        A caller that already issued and awaited distributed cancellation can
        leave the active runner alive briefly so it drains the remote terminal
        acknowledgements.  Its old epoch still rejects every late result and
        the worker admits the next queued turn only after that drain completes.
        """

        if self.phase is RealtimeSessionPhase.CLOSED:
            return self.epoch
        self.phase = RealtimeSessionPhase.RESETTING
        self.epoch += 1
        self._discard_pending()
        if (
            cancel_active
            and self._active_task is not None
            and not self._active_task.done()
        ):
            self._active_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._active_task
        if reset_sequence:
            self._next_sequence_no = 0
        self.phase = RealtimeSessionPhase.ACTIVE
        return self.epoch

    async def close(self) -> None:
        if self.phase is RealtimeSessionPhase.CLOSED:
            return
        await self.reset()
        self.phase = RealtimeSessionPhase.CLOSED
        if self._worker_task is not None and not self._worker_task.done():
            await self._queue.put(None)
            with contextlib.suppress(asyncio.CancelledError):
                await self._worker_task


__all__ = [
    "OrderedRealtimeGraphQueue",
    "RealtimeSessionAttachment",
    "RealtimeSessionRegistry",
    "RealtimeSessionPhase",
    "RealtimeWork",
    "resolve_realtime_session_id",
]
