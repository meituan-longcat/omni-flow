"""Public execution-layer values.

The runtime package owns the pure reducers.  This module contains the small
amount of request-scoped state needed to turn a :class:`CompiledGraph` into a
running graph call without asking application code to manufacture protocol
events or causal leases.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Callable, Mapping

from ..protocol import RequestKey, ResultEnvelope


Forward = Callable[[Mapping[str, Any]], Any]


@dataclass(frozen=True)
class LeaseMembership:
    scope_id: str
    occurrence_key: str
    slot_id: str
    lease_id: str
    sink_node: str
    target_slice: tuple[str, ...]

    def to_wire(self) -> dict[str, Any]:
        return {
            "scope_id": self.scope_id,
            "occurrence_key": self.occurrence_key,
            "slot_id": self.slot_id,
            "lease_id": self.lease_id,
            "sink_node": self.sink_node,
            "target_slice": self.target_slice,
        }

    @classmethod
    def from_wire(cls, value: Mapping[str, Any]) -> "LeaseMembership":
        return cls(
            scope_id=str(value["scope_id"]),
            occurrence_key=str(value["occurrence_key"]),
            slot_id=str(value["slot_id"]),
            lease_id=str(value["lease_id"]),
            sink_node=str(value["sink_node"]),
            target_slice=tuple(str(item) for item in value["target_slice"]),
        )


@dataclass(frozen=True)
class OrderMembership:
    """Explicit logical order fact propagated from an anchor occurrence."""

    scope_id: str
    slot_id: str
    sink_node: str
    target_slice: tuple[str, ...]
    lane_id: str
    order_event_id: str
    predecessor_order_event_id: str | None
    expected_groups: tuple[str, ...]

    def to_wire(self) -> dict[str, Any]:
        return {
            "scope_id": self.scope_id,
            "slot_id": self.slot_id,
            "sink_node": self.sink_node,
            "target_slice": list(self.target_slice),
            "lane_id": self.lane_id,
            "order_event_id": self.order_event_id,
            "predecessor_order_event_id": self.predecessor_order_event_id,
            "expected_groups": list(self.expected_groups),
        }

    @classmethod
    def from_wire(cls, value: Mapping[str, Any]) -> "OrderMembership":
        predecessor = value.get("predecessor_order_event_id")
        return cls(
            scope_id=str(value["scope_id"]),
            slot_id=str(value["slot_id"]),
            sink_node=str(value["sink_node"]),
            target_slice=tuple(str(item) for item in value["target_slice"]),
            lane_id=str(value["lane_id"]),
            order_event_id=str(value["order_event_id"]),
            predecessor_order_event_id=(
                None if predecessor is None else str(predecessor)
            ),
            expected_groups=tuple(str(item) for item in value["expected_groups"]),
        )


class GraphCallHandle:
    """A live graph call with ordered results and request-scoped cancellation."""

    def __init__(self, context: Any) -> None:
        self._context = context
        self.request: RequestKey = context.request

    @property
    def results(self) -> tuple[ResultEnvelope, ...]:
        return self._context.lifecycle.results.results

    async def wait(self) -> tuple[ResultEnvelope, ...]:
        await self._context.wait()
        return self.results

    async def cancel(self, reason: str = "user_cancel") -> tuple[ResultEnvelope, ...]:
        await self._context.cancel(reason)
        return await self.wait()

    async def request_cancel(self, reason: str = "user_cancel") -> None:
        """Install the local cancel fence without waiting for terminal drain."""
        task = asyncio.create_task(
            self._context.cancel(reason),
            name=f"token-path-request-cancel:{self.request.gc_id}",
        )

        def consume_failure(done: asyncio.Task) -> None:
            if done.cancelled():
                return
            try:
                done.exception()
            except BaseException:
                pass

        task.add_done_callback(consume_failure)

    def register_pre_finish_finalizer(self, finalizer: Callable[[], object]) -> None:
        """Register non-critical cleanup while this graph call is still open."""

        self._context.register_pre_finish_finalizer(finalizer)

    def __aiter__(self):
        return self._iterate_results()

    async def _iterate_results(self):
        index = 0
        stream = self._context.lifecycle.results
        while True:
            values = stream.results
            while index < len(values):
                value = values[index]
                index += 1
                yield value
            if stream.finished:
                break
            # ResultStream owns an event-driven condition.  Waiting on its
            # notification keeps streaming incremental and introduces no
            # polling interval.
            async with stream._changed:
                await stream._changed.wait_for(
                    lambda: len(stream.results) > index or stream.finished
                )


__all__ = [
    "Forward",
    "GraphCallHandle",
    "LeaseMembership",
    "OrderMembership",
]
