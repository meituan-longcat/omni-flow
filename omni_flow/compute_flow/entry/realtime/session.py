"""Reusable ordered state machine for finite realtime graph calls."""

from __future__ import annotations

import asyncio
from enum import Enum
from typing import Any, Awaitable, Callable


class RealtimeSessionPhase(str, Enum):
    CREATED = "created"
    ACTIVE = "active"
    DRAINING = "draining"
    RESETTING = "resetting"
    CLOSED = "closed"
    FAILED = "failed"


from omni_flow.control_flow import native
from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher, call_native

RealtimeWork = native().RealtimeWork


WorkRunner = Callable[[RealtimeWork], Awaitable[None]]
ErrorHandler = Callable[[RealtimeWork, BaseException], Awaitable[None]]


RealtimeSessionAttachment = native().RealtimeSessionAttachment


def resolve_realtime_session_id(value: Any) -> str:
    return native().resolve_realtime_session_id(str(value or ""))


class RealtimeSessionRegistry:
    def __init__(self):
        self._native = native().RealtimeSessionRegistry()

    def attach(self, session_id, attachment_id):
        return self._native.attach(str(session_id), str(attachment_id))

    def detach(self, session_id, attachment_id):
        return self._native.detach(str(session_id), str(attachment_id))

    def claim(self, session_id, attachment_id=None):
        return self._native.claim(str(session_id or ""), str(attachment_id) if attachment_id else None)

    async def claim_after_detach(self, session_id, *, attachment_id=None, timeout_s=3.0, poll_interval_s=0.025):
        return await call_native(self._native.claim_after_detach_async, native().NativeCompletionPort,
                                 session_id=str(session_id or ""), attachment_id=str(attachment_id) if attachment_id else None,
                                 timeout_s=float(timeout_s), poll_interval_s=float(poll_interval_s))


class OrderedRealtimeGraphQueue:
    """Python business callbacks over the shared native FIFO/epoch owner."""
    def __init__(self, session_id, runner, *, max_pending=8, on_error=None):
        if not session_id:
            raise ValueError("realtime graph queue requires session_id")
        self.session_id = str(session_id)
        self._runner = runner
        self._dispatcher = CallbackDispatcher(asyncio.get_running_loop(), native().NativeDispatchPort, native().NativeCompletionPort)
        try:
            self._native = native().OrderedRealtimeQueue(runner, self._dispatcher.port, max_pending, on_error)
        except BaseException:
            self._dispatcher._close()
            raise

    @property
    def runner(self):
        return self._runner

    @runner.setter
    def runner(self, value):
        self._native.set_runner(value)
        self._runner = value

    @property
    def phase(self):
        return RealtimeSessionPhase(self._native.phase)

    @property
    def epoch(self):
        return self._native.epoch

    @property
    def active(self):
        return self._native.active

    @property
    def pending(self):
        return self._native.pending

    def start(self):
        self._native.start()

    async def submit(self, payload):
        return await call_native(self._native.submit_async, native().NativeCompletionPort, payload=payload)

    async def drain(self):
        return await call_native(self._native.drain_async, native().NativeCompletionPort)

    async def reset(self, *, reset_sequence=False, cancel_active=True):
        return await call_native(self._native.reset_owned_async, native().NativeCompletionPort,
                                 reset_sequence=reset_sequence, cancel_active=cancel_active)

    async def close(self, *, graceful=False):
        await call_native(self._native.close_with_dispatcher_owned_async, native().NativeCompletionPort,
                          dispatcher=self._dispatcher.port, owner_loop=self._dispatcher.loop,
                          graceful=graceful)


__all__ = [
    "OrderedRealtimeGraphQueue",
    "RealtimeSessionAttachment",
    "RealtimeSessionRegistry",
    "RealtimeSessionPhase",
    "RealtimeWork",
    "resolve_realtime_session_id",
]
