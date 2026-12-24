"""Ordered JSON writer shared by realtime WebSocket entries."""

from __future__ import annotations

from typing import Any
from omni_flow.control_flow import native
from omni_flow.utils.native_runtime.asyncio import call_native
from omni_flow.compute_flow.entry.http_adapter import native_realtime_writer


from .session import OrderedRealtimeGraphQueue


class RealtimeJsonWriter:
    def __init__(self, websocket: Any, session_id: str, *, max_pending: int = 64) -> None:
        self.websocket = websocket
        self.session_id = str(session_id)
        self._native = native_realtime_writer(websocket, self.session_id, max_pending)
        if self._native is not None:
            return
        async def write(work):
            if not websocket.closed:
                await websocket.send_json(work.payload)
        self._owner = OrderedRealtimeGraphQueue(self.session_id, write, max_pending=max_pending)
        self._owner.start()

    async def send(self, kind: str, **payload: Any) -> None:
        if not self.websocket.closed:
            if self._native is not None:
                await call_native(self._native.send_async, native().NativeCompletionPort, kind=kind, payload=payload)
                return
            await self._owner.submit({"type": kind, "session_id": self.session_id, **payload})

    async def drain(self) -> None:
        if self._native is not None:
            await call_native(self._native.drain_async, native().NativeCompletionPort)
        else:
            await self._owner.drain()

    async def close(self) -> None:
        if self._native is not None:
            await call_native(self._native.close_owned_async, native().NativeCompletionPort)
        else:
            await self._owner.close(graceful=True)


__all__ = ["RealtimeJsonWriter"]
