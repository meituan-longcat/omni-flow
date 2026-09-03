"""Immediate-yield forward runner and deterministic route envelopes."""

from __future__ import annotations

import asyncio
import inspect
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Iterable, Mapping

from ..protocol import (
    DeliveryOutcome,
    DeliverySettlement,
    LeaseOutcome,
    PathToken,
    RequestKey,
    TerminalOutcome,
    TokenPath,
    make_activation_terminal_settlement,
    make_delivery_id,
    make_event_id,
    make_lease_seal,
)
from ..protocol.events import _make_derived_data_event


Emit = Callable[[object], Awaitable[None] | None]


@dataclass(frozen=True)
class ForwardRoute:
    route_id: str
    target_node: str
    group_id: str
    slot_id: str
    order_lane_id: str
    field_mapping: Mapping[str, str] = field(default_factory=dict)
    broadcast_ordinal: int = 0
    lease_id: str | None = None
    order_event_id: str | None = None
    user_meta: Mapping[str, Any] = field(default_factory=dict)
    framework_meta: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ForwardLeaseContext:
    scope_id: str
    occurrence_key: str
    slot_id: str
    lease_id: str
    child_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class ForwardRunResult:
    yield_count: int
    last_delivery_by_lane: Mapping[str, str]
    outcome: LeaseOutcome
    error: BaseException | None = None


class ForwardRunner:
    def __init__(self, emit: Emit) -> None:
        self._emit = emit

    async def run(
        self,
        *,
        request: RequestKey,
        activation_id: str,
        source_node: str,
        base_path: TokenPath,
        routes: Iterable[ForwardRoute],
        forward_result: Any,
        initial_predecessors: Mapping[str, str] | None = None,
        lease: ForwardLeaseContext | None = None,
    ) -> ForwardRunResult:
        route_list = tuple(routes)
        predecessors = dict(initial_predecessors or {})
        yielded = 0
        error: BaseException | None = None
        outcome = LeaseOutcome.SUCCESS
        try:
            async for payload in self._iterate(forward_result):
                if not isinstance(payload, Mapping):
                    raise TypeError("forward yields must be mappings")
                ordinal = yielded
                yielded += 1
                event_id = make_event_id(activation_id, source_node, ordinal)
                token = PathToken(source_node, activation_id, ordinal, event_id)
                path = tuple(base_path) + (token,)
                # Snapshot all predecessors before emitting any same-yield facet.
                prior = {route.order_lane_id: predecessors.get(route.order_lane_id) for route in route_list}
                current: dict[str, list[str]] = {}
                for route in route_list:
                    delivery_id = make_delivery_id(
                        event_id,
                        route.route_id,
                        route.target_node,
                        route.group_id,
                        route.slot_id,
                        route.broadcast_ordinal,
                    )
                    mapped = self._map_payload(payload, route.field_mapping)
                    common = dict(
                        request=request,
                        event_id=event_id,
                        delivery_id=delivery_id,
                        activation_id=activation_id,
                        source_node=source_node,
                        target_node=route.target_node,
                        route_id=route.route_id,
                        group_id=route.group_id,
                        slot_id=route.slot_id,
                        path=path,
                        order_lane_id=route.order_lane_id,
                        predecessor_delivery_id=prior[route.order_lane_id],
                        order_event_id=route.order_event_id or event_id,
                        broadcast_ordinal=route.broadcast_ordinal,
                        lease_id=route.lease_id,
                    )
                    if mapped:
                        message: object = _make_derived_data_event(
                            **common,
                            payload=mapped,
                            user_meta=route.user_meta,
                            framework_meta=route.framework_meta,
                        )
                    else:
                        message = DeliverySettlement(
                            **common,
                            outcome=DeliveryOutcome.SKIPPED,
                            reason="yield did not contain any field visible to this route",
                        )
                    await self._send(message)
                    current.setdefault(route.order_lane_id, []).append(delivery_id)
                # Parallel facets on one logical lane all point to the previous
                # order event.  A canonical facet represents this event for the
                # next yield; OrderBarrier settles every sibling together.
                predecessors.update({lane: min(ids) for lane, ids in current.items()})
        except BaseException as exc:
            error = exc
            outcome = LeaseOutcome.CANCELLED if isinstance(exc, asyncio.CancelledError) else LeaseOutcome.FAILED
            if yielded == 0:
                terminal = TerminalOutcome.CANCELLED if outcome is LeaseOutcome.CANCELLED else TerminalOutcome.FAILED
                for route in route_list:
                    message = make_activation_terminal_settlement(
                        request=request,
                        activation_id=activation_id,
                        source_node=source_node,
                        target_node=route.target_node,
                        route_id=route.route_id,
                        group_id=route.group_id,
                        slot_id=route.slot_id,
                        path=base_path,
                        outcome=terminal,
                        order_lane_id=route.order_lane_id,
                        predecessor_delivery_id=predecessors.get(route.order_lane_id),
                        order_event_id=route.order_event_id,
                        broadcast_ordinal=route.broadcast_ordinal,
                        lease_id=route.lease_id,
                        reason=str(exc) or type(exc).__name__,
                    )
                    await self._send(message)
        else:
            if yielded == 0:
                outcome = LeaseOutcome.EMPTY
                for route in route_list:
                    message = make_activation_terminal_settlement(
                        request=request,
                        activation_id=activation_id,
                        source_node=source_node,
                        target_node=route.target_node,
                        route_id=route.route_id,
                        group_id=route.group_id,
                        slot_id=route.slot_id,
                        path=base_path,
                        outcome=TerminalOutcome.EMPTY,
                        order_lane_id=route.order_lane_id,
                        predecessor_delivery_id=predecessors.get(route.order_lane_id),
                        order_event_id=route.order_event_id,
                        broadcast_ordinal=route.broadcast_ordinal,
                        lease_id=route.lease_id,
                    )
                    await self._send(message)
        finally:
            if lease is not None:
                seal = make_lease_seal(
                    request=request,
                    scope_id=lease.scope_id,
                    occurrence_key=lease.occurrence_key,
                    slot_id=lease.slot_id,
                    lease_id=lease.lease_id,
                    child_ids=lease.child_ids,
                    outcome=outcome,
                    reason=(str(error) or type(error).__name__) if error and outcome is LeaseOutcome.FAILED else None,
                )
                await self._send(seal)
        return ForwardRunResult(yielded, dict(predecessors), outcome, error)

    async def _send(self, message: object) -> None:
        result = self._emit(message)
        if inspect.isawaitable(result):
            await result

    @staticmethod
    def _map_payload(payload: Mapping[str, Any], mapping: Mapping[str, str]) -> dict[str, Any]:
        if not mapping:
            return dict(payload)
        return {
            target: payload[source]
            for source, target in mapping.items()
            if source in payload
        }

    async def _iterate(self, value: Any):
        if inspect.isawaitable(value):
            value = await value
        if value is None:
            return
        if isinstance(value, Mapping):
            yield value
            return
        if hasattr(value, "__aiter__"):
            async for item in value:
                yield item
            return
        if isinstance(value, Iterable) and not isinstance(value, (str, bytes, bytearray)):
            for item in value:
                yield item
            return
        raise TypeError("forward result must be a mapping, iterable, async iterable, awaitable, or None")


__all__ = [
    "ForwardLeaseContext",
    "ForwardRoute",
    "ForwardRunResult",
    "ForwardRunner",
]
