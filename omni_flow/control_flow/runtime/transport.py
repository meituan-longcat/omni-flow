"""Deterministic in-memory transport with explicit reordering controls."""

from __future__ import annotations

import asyncio
from typing import Awaitable, Callable, Iterable

from omni_flow.control_flow.transport import (
    ROUTE_CANCEL_GRAPH_CALL,
    ROUTE_GRAPH_CALL_CALLBACK,
    ROUTE_OMNI_FLOW,
    ROUTE_STATUS,
    ROUTE_TIMELINE_CTRL,
    ROUTE_TIMELINE_DUMP,
    ROUTE_TIMELINE_REQUEST_TRACE,
)


class DeterministicTransport:
    def __init__(self) -> None:
        self.pending: list[object] = []
        self.delivered: list[object] = []

    async def send(self, message: object) -> None:
        self.pending.append(message)

    async def deliver(
        self,
        receiver: Callable[[object], Awaitable[object]],
        index: int = 0,
    ) -> object:
        message = self.pending.pop(index)
        result = await receiver(message)
        self.delivered.append(message)
        return result

    async def deliver_all(
        self,
        receiver: Callable[[object], Awaitable[object]],
        *,
        reverse: bool = False,
    ) -> list[object]:
        results = []
        while self.pending:
            results.append(await self.deliver(receiver, -1 if reverse else 0))
        return results

    def duplicate(self, index: int = 0) -> None:
        self.pending.insert(index + 1, self.pending[index])


__all__ = [
    "DeterministicTransport",
    "ROUTE_CANCEL_GRAPH_CALL",
    "ROUTE_GRAPH_CALL_CALLBACK",
    "ROUTE_OMNI_FLOW",
    "ROUTE_STATUS",
    "ROUTE_TIMELINE_CTRL",
    "ROUTE_TIMELINE_DUMP",
    "ROUTE_TIMELINE_REQUEST_TRACE",
]
