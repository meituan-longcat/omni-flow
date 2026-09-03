"""Ordered JSON writer shared by realtime WebSocket entries."""

from __future__ import annotations

import asyncio
from typing import Any


class RealtimeJsonWriter:
    def __init__(self, websocket: Any, session_id: str, *, max_pending: int = 64) -> None:
        self.websocket = websocket
        self.session_id = str(session_id)
        self._queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue(maxsize=max_pending)
        self._task = asyncio.create_task(
            self._run(), name=f"realtime-writer:{self.session_id}"
        )

    async def send(self, kind: str, **payload: Any) -> None:
        if self.websocket.closed:
            return
        await self._queue.put({"type": kind, "session_id": self.session_id, **payload})

    async def _run(self) -> None:
        while True:
            payload = await self._queue.get()
            try:
                if payload is None:
                    return
                if not self.websocket.closed:
                    await self.websocket.send_json(payload)
            finally:
                self._queue.task_done()

    async def drain(self) -> None:
        await self._queue.join()

    async def close(self) -> None:
        await self.drain()
        if not self._task.done():
            await self._queue.put(None)
            await self._task


__all__ = ["RealtimeJsonWriter"]
