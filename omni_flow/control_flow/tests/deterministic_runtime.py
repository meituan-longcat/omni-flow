"""Test drivers for native deterministic execution and transport."""
from __future__ import annotations
import asyncio
import inspect
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, asdict
from typing import Any
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.execution import ObjectBoundary, _encode_fields
from omni_flow.control_flow.sdk.protocol import LeaseOutcome
from omni_flow.control_flow.tests.runtime_diagnostics import NodeRuntime
from omni_flow.control_flow.sdk.payload import encode_action, decode_action, encode_event, decode_event
from omni_flow.control_flow.tests.reducer_diagnostics import _drain

@dataclass(frozen=True)
class ForwardRoute:
    route_id: str
    target_node: str
    group_id: str
    slot_id: str
    order_lane_id: str
    field_mapping: Mapping = field(default_factory=dict)
    broadcast_ordinal: int = 0
    lease_id: str | None = None
    order_event_id: str | None = None
    user_meta: Mapping = field(default_factory=dict)
    framework_meta: Mapping = field(default_factory=dict)

@dataclass(frozen=True)
class ForwardLeaseContext:
    scope_id: str
    occurrence_key: str
    slot_id: str
    lease_id: str
    child_ids: tuple = ()

@dataclass(frozen=True)
class ForwardRunResult:
    yield_count: int
    last_delivery_by_lane: Mapping
    outcome: LeaseOutcome
    error: BaseException | None = None

class ForwardRunner:

    def __init__(self, emit):
        self._emit = emit

    async def _send(self, event):
        result = self._emit(event)
        if inspect.isawaitable(result):
            await result

    async def _iterate(self, value):
        if inspect.isawaitable(value):
            value = await value
        if value is None:
            return
        if isinstance(value, Mapping):
            yield value
        elif hasattr(value, '__aiter__'):
            async for item in value:
                yield item
        elif isinstance(value, Iterable) and (not isinstance(value, (str, bytes, bytearray))):
            for item in value:
                yield item
        else:
            raise TypeError('forward result must be a mapping, iterable, async iterable, awaitable, or None')

    async def run(self, *, request, activation_id, source_node, base_path, routes, forward_result, initial_predecessors=None, lease=None):
        boundary = ObjectBoundary()
        encoded_routes = []
        route_metadata = []
        for route in routes:
            encoded_routes.append({**vars(route), 'user_meta': {}, 'framework_meta': {}})
            route_metadata.append((_encode_fields(boundary, request, route.user_meta),
                                   _encode_fields(boundary, request, route.framework_meta)))
        session = native().ForwardSession({'request': request, 'activation_id': activation_id, 'source_node': source_node, 'base_path': [token.to_dict() for token in base_path], 'routes': encoded_routes, 'initial_predecessors': dict(initial_predecessors or {}), 'lease': asdict(lease) if lease is not None else None}, route_metadata)
        error = None
        outcome = LeaseOutcome.SUCCESS
        try:
            async for payload in self._iterate(forward_result):
                if not isinstance(payload, Mapping):
                    raise TypeError('forward yields must be mappings')
                for raw in session.push(_encode_fields(boundary, request, payload)):
                    await self._send(decode_event(boundary, raw))
                session.commit()
        except BaseException as cause:
            error = cause
            outcome = LeaseOutcome.CANCELLED if isinstance(cause, asyncio.CancelledError) else LeaseOutcome.FAILED
        completed = session.finish(outcome.value, str(error) or type(error).__name__ if error is not None else None)
        try:
            for raw in completed['events']:
                await self._send(decode_event(boundary, raw))
        finally:
            for raw in completed['seals']:
                await self._send(decode_event(boundary, raw))
        result = completed['result']
        return ForwardRunResult(result['yield_count'], result['last_delivery_by_lane'], LeaseOutcome(result['outcome']), error)


class DeterministicTransport:
    def __init__(self): self._native = native().DeterministicTransport()
    @property
    def pending(self): return self._native.pending
    @property
    def delivered(self): return self._native.delivered
    async def send(self, message): self._native.send(message)
    async def deliver(self, receiver, index=0):
        message = self._native.pop(index)
        result = await receiver(message)
        self._native.acknowledge(message)
        return result
    async def deliver_all(self, receiver, *, reverse=False):
        results = []
        while self.pending:
            results.append(await self.deliver(receiver, -1 if reverse else 0))
        return results
    def duplicate(self, index=0): self._native.duplicate(index)


Handler = Callable[[Mapping[str, Any]], Any]

class DeterministicEngine:

    def __init__(self, plan, handlers):
        self.plan, self.handlers = (plan, dict(handlers))
        self.runtime = NodeRuntime(plan)
        self.transport = DeterministicTransport()
        self._native = native().DeterministicExecutor(plan)

    async def start(self):
        await self.runtime.start()

    async def close(self):
        await self.runtime.close()

    def _snapshot(self, field):
        return [decode_action(self.runtime._boundary, raw) for raw in self._native.snapshot()[field]]

    @property
    def actions(self):
        return self._snapshot('actions')

    @property
    def completed(self):
        return self._snapshot('completed')

    async def receive(self, message):
        await self.runtime._owner()
        try:
            raw = self._native.receive(self.runtime._native, encode_event(self.runtime._boundary, message))
            return self.runtime._actions(raw)
        finally:
            _drain(self.runtime._native)

    async def execute(self, action):
        result = self.handlers[action.node_key](action.payload)
        run = await ForwardRunner(self.transport.send).run(request=action.request, activation_id=action.activation_id, source_node=action.node_key, base_path=action.base_path, routes=self.routes_from(action.node_key), forward_result=result)
        self._native.finish(self.runtime._native, encode_action(self.runtime._boundary, action), bool(run.error))

    async def run_ready(self):
        while (raw := self._native.next()) is not None:
            await self.execute(decode_action(self.runtime._boundary, raw))

    def routes_from(self, source_node):
        return tuple((ForwardRoute(**raw) for raw in self._native.routes(source_node)))
