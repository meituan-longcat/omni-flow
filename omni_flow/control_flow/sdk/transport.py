"""Transport SDK callback boundaries."""
from __future__ import annotations
from omni_flow.utils.native_runtime import asyncio as bridge_asyncio
from enum import Enum
from omni_flow.control_flow import native


class RpcBusy(RuntimeError):
    """The remote ingress explicitly rejected this RPC before dispatch."""


class RpcTimeout(TimeoutError):
    """The reply observer expired; remote execution may still be in progress."""


class RpcConnectionError(ConnectionError):
    """A transient socket failure; remote execution may already have started."""


TransportError = native().TransportError
CapabilityMismatch = native().CapabilityMismatch
BootIdMismatch = native().BootIdMismatch
HandlerNotFound = native().HandlerNotFound
LateBusinessMessage = native().LateBusinessMessage
DeliveryFailed = native().DeliveryFailed
RouteResolutionError = native().RouteResolutionError
Endpoint = native().Endpoint
RouteKey = native().RouteKey
TransportCapabilities = native().TransportCapabilities
from omni_flow.control_flow.sdk.protocol import PROTOCOL_VERSION
TRANSPORT_VERSION = 'token-path-transport/v3'
DEFAULT_CAPABILITIES = (PROTOCOL_VERSION,)
class MessageFamily(str, Enum):
    DATA = 'data'
    SETTLEMENT = 'settlement'
    LEASE = 'lease'
    RESULT = 'result'
    WORK = 'work'


HandlerSet = native().HandlerSet
RetirementLease = native().RetirementLease
RetirementResult = native().RetirementResult
TerminalTombstone = native().TerminalTombstone
import contextvars
from omni_flow.control_flow.sdk.protocol import ActivationSettlement, ActivationTerminalSettlement, DeliverySettlement, LeaseSeal, LeaseSealBatch

SettlementEvent = ActivationSettlement | ActivationTerminalSettlement | DeliverySettlement
LeaseEvent = LeaseSeal | LeaseSealBatch


DELIVERY_WORK_ID = contextvars.ContextVar('native_delivery_work_id', default=None)
LOCAL_DELIVERY_CONTEXT = contextvars.ContextVar('native_local_delivery_context', default=None)
DISCARDED_WORK = object()


def family_for_event(event):
    from omni_flow.control_flow import native
    from omni_flow.control_flow.sdk.protocol import event_to_wire
    from omni_flow.control_flow.sdk.transport import MessageFamily
    return MessageFamily(native().transport_event_family(event_to_wire(event)))


class HandlerRegistry:
    """SDK callbacks and read-only views over the native ingress registry."""
    def __init__(self, *, monotonic=None, **config):
        import time
        from omni_flow.control_flow.sdk.transport import Endpoint
        from omni_flow.control_flow.sdk.transport_zmq import ZmqTransport
        from types import SimpleNamespace
        self._monotonic = monotonic or time.monotonic
        self._transport = ZmqTransport(SimpleNamespace(worker_loop=None),
            local_endpoint=Endpoint('__memory__', '__memory__', '__memory__'),
            bootstrap_timeout=config.get('bootstrap_timeout_s', 60.0),
            _registry_config=config)
        self._native = self._transport._native
        self._sync_clock()

    def _sync_clock(self): self._native.clock_value(self._monotonic())

    @property
    def admit_data(self): return self._transport._admit_data
    @admit_data.setter
    def admit_data(self, callback): self._transport.set_admission_callback(callback)
    @property
    def _bootstrap_timeout_s(self): return self._transport._bootstrap_timeout
    @property
    def _delivery_flights(self):
        from omni_flow.control_flow.sdk.protocol import RequestKey
        from omni_flow.control_flow.sdk.transport import MessageFamily
        self._sync_clock()
        return {(RequestKey(**row['request']), MessageFamily(row['family']), row['message_id']): None
                for row in self._native.flight_keys()}
    @property
    def _admitted(self):
        from omni_flow.control_flow.sdk.protocol import RequestKey
        self._sync_clock()
        return set(self._native.admitted_requests())
    def _registry_state(self):
        self._sync_clock()
        return self._native.registry_state()
    @property
    def _graphs(self):
        from omni_flow.control_flow.sdk.protocol import RequestKey
        return {RequestKey(**row['request']): row['graph'] for row in self._registry_state()['graphs']}
    @property
    def _generations(self):
        from omni_flow.control_flow.sdk.protocol import RequestKey
        return {RequestKey(**row['request']): row['generation'] for row in self._registry_state()['graphs']}
    @property
    def _handlers(self):
        from omni_flow.control_flow.sdk.protocol import RequestKey
        return {(RequestKey(**row['request']), row['node']): None for row in self._registry_state()['handlers']}
    @property
    def _handler_keys(self):
        return set(self._handlers)
    @property
    def _bootstraps(self):
        from omni_flow.control_flow.sdk.protocol import RequestKey
        return dict.fromkeys(RequestKey(**row) for row in self._registry_state()['bootstraps'])
    @property
    def _finish_reservations(self):
        from omni_flow.control_flow.sdk.protocol import RequestKey
        return {RequestKey(**row['request']): row['message_id'] for row in self._registry_state()['finishes']}
    @property
    def _terminal_closing(self):
        from omni_flow.control_flow.sdk.protocol import RequestKey
        return {RequestKey(**request) for request in self._registry_state()['terminal_closing']}
    @property
    def _retirement_leases(self):
        from omni_flow.control_flow.sdk.protocol import RequestKey
        leases = {}
        for row in self._registry_state()['retirement_leases']:
            request = RequestKey(**row['request'])
            leases.setdefault(request, {})[row['lease_id']] = RetirementLease(request, row['generation'], row['lease_id'])
        return leases
    @property
    def _terminal(self):
        from omni_flow.control_flow.sdk.protocol import RequestKey
        from omni_flow.control_flow.sdk.protocol import TerminalStatus
        self._sync_clock()
        return {RequestKey(**row['request']): TerminalTombstone(row['graph_id'], TerminalStatus(row['terminal_status']) if row['terminal_status'] else None)
                for row in self._native.tombstones()}

    @property
    def _terminal_status_hints(self):
        from omni_flow.control_flow.sdk.protocol import RequestKey
        from omni_flow.control_flow.sdk.protocol import TerminalStatus
        self._sync_clock()
        return {RequestKey(**request): TerminalStatus(status)
                for request, status in self._native.terminal_hints()}

    def bind_graph(self, request, graph_id): self._sync_clock(); return self._transport.bind_graph(request, graph_id)
    def graph_id(self, request): self._sync_clock(); return self._native.graph_id(request)
    def dispatch_graph_id(self, request, family, message_id): self._sync_clock(); return self._native.retained_graph_id(request)
    def register(self, request, node_key, handlers, *, loop=None): self._sync_clock(); return self._transport.register_handlers(request, node_key, handlers, loop=loop)
    def unregister(self, request, node_key): return self._native.unregister(request, node_key)
    def has_handler(self, request, node_key, family=None): return self._native.has_handler(request, node_key, family.value if family is not None else None)
    def is_local_owner(self, request, node_key, owner): return self._native.is_local_owner(request, node_key, id(owner))
    def is_terminal(self, request): self._sync_clock(); return self._native.is_terminal(request)
    def retries_aborted(self, request): return self._native.retries_aborted(request)
    def set_bootstrap(self, callback):
        def boundary(request, node, graph, origin): return callback(request, node, graph, origin)
        return self._transport.set_bootstrap(boundary)
    def rollback_request_registration(self, request, graph_id, generation, retirement_lease=None):
        lease = retirement_lease
        return self._native.rollback_registration(request, graph_id, generation,
            lease.generation if lease else None, lease.lease_id if lease else None)
    def begin_closing(self, request): return self._transport.begin_closing(request)
    def begin_retiring(self, request): return self._transport.begin_retiring(request)
    def cancel_retiring(self, request, lease): return self._transport.cancel_retiring(request, lease)
    def mark_terminal(self, request, **kwargs): self._sync_clock(); return self._transport.mark_terminal(request, **kwargs)
    def mark_terminal_status(self, request, status): return self._transport.mark_terminal_status(request, status)
    def cleanup_request(self, request): self._sync_clock(); self._native.cleanup_registry(request); return 0
    def retire_request(self, request): return self.retire_request_cas(request).handlers_removed
    def retire_request_cas(self, request, retirement_lease=None):
        self._sync_clock()
        lease = retirement_lease
        value = self._native.retire_registry(request, lease.generation if lease else None, lease.lease_id if lease else None)
        return RetirementResult(value['accepted'], value.get('generation'), value.get('handlers_removed', 0))
    def complete_shared_participant_retirement(self, request, lease): self._native.shared_retirement(request, lease.generation, lease.lease_id)

    async def dispatch(self, request, node_key, family, message, *, graph_id=None, origin=None,
                       on_new=None, work_id=None):
        import asyncio
        from omni_flow.control_flow.sdk.transport_zmq import _loop_context
        self._sync_clock()
        graph = graph_id or self.dispatch_graph_id(request, family, message.message_id)
        if not graph: raise ValueError('graph_id is required for transport dispatch')
        value = await bridge_asyncio.wrap_future(self._native.dispatch_event(
            self._transport._event_to_native(message), node_key, graph, work_id,
            _loop_context(), on_new))
        return DISCARDED_WORK if value['discarded'] else self._transport._arena.decode(request, value['value'])


import abc
class Transport(abc.ABC):
    """SDK callback contract implemented by the native transport facades."""
    async def resolve_delivery_endpoint(self, event, target_node): return None
    @abc.abstractmethod
    async def send_data(self, event, **kwargs): ...
    @abc.abstractmethod
    async def send_settlement(self, event, **kwargs): ...
    @abc.abstractmethod
    async def send_lease(self, event, **kwargs): ...
    @abc.abstractmethod
    async def send_result(self, event, **kwargs): ...
    @abc.abstractmethod
    async def send_work(self, event, **kwargs): ...
    @abc.abstractmethod
    async def flush(self, request=None): ...
    @abc.abstractmethod
    async def cleanup_request(self, request): ...
    def begin_retiring(self, request): raise RuntimeError('transport does not support remote retirement')
    def cancel_retiring(self, request, retirement_lease): raise RuntimeError('transport does not support remote retirement')
    def rollback_request_registration(self, request, graph_id, generation, retirement_lease): raise RuntimeError('transport does not support remote retirement')
    async def cleanup_remote_request(self, request, retirement_lease): raise RuntimeError('transport does not support remote retirement')


import asyncio
import weakref
from omni_flow.control_flow.sdk.protocol import RequestKey


from typing import Protocol

class RouteCandidateResolver(Protocol):
    async def resolve_candidate(self, request: RequestKey, node_key: str, ordinal: int) -> Endpoint: ...

class RouteInstaller(Protocol):
    async def install_route(self, request: RequestKey, route: RouteKey, candidate: Endpoint) -> object: ...

class CanonicalRouteCache:
    def __init__(self, resolver, installer):
        self._resolver, self._installer = resolver, installer
        owner = weakref.ref(self)
        def boundary(kind, payload, loop): return owner()._callback(kind, payload, loop)
        self._native = native().CanonicalRouteCache(boundary)

    def _callback(self, kind, payload, loop):
        value = payload

        async def invoke():
            request = value['request']
            candidate = await self._resolver.resolve_candidate(request, value['node'], value['ordinal'])
            result = await self._installer.install_route(request, RouteKey(value['node'], value['ordinal']), candidate)
            endpoint = getattr(result, 'endpoint', None)
            return {'cancelled': bool(getattr(result, 'cancelled', False)),
                    'endpoint': endpoint.to_dict() if isinstance(endpoint, Endpoint) else None}

        # A native transport callback carries its originating loop/context.
        # Keep that owner through the native cache without an outer asyncio task.
        owner, context = loop[:2] if isinstance(loop, tuple) else (loop, None)
        coroutine = invoke()
        try:
            if context is not None:
                return context.copy().run(bridge_asyncio.submit_python, coroutine, owner)
            return bridge_asyncio.submit_python(coroutine, owner)
        except BaseException:
            coroutine.close()
            raise

    async def resolve(self, request, node_key, ordinal=0):
        if not node_key:
            raise ValueError('node_key must not be empty')
        if ordinal < 0:
            raise ValueError('ordinal must be non-negative')
        raw = await bridge_asyncio.wrap_future(self._native.resolve(request, node_key, ordinal, asyncio.get_running_loop()))
        return Endpoint(**raw)

    def peek(self, request, node_key, ordinal=0):
        value = self._native.peek(request, node_key, ordinal)
        return Endpoint(**value) if value is not None else None

    def cleanup_request(self, request):
        return self._native.cleanup_request(request)

    @property
    def _routes(self):
        return {RequestKey(**request): {RouteKey(**key): Endpoint(**endpoint) for key, endpoint in routes}
                for request, routes in self._native.routes()}

    @property
    def _pending(self):
        return {(RequestKey(**request), node, ordinal): flight_id
                for request, node, ordinal, flight_id in self._native.pending()}


# Only the unmodified SDK implementation has the native wire-result contract.
# Subclass/instance/class overrides retain their public resolve behavior.
_CANONICAL_RESOLVE = CanonicalRouteCache.resolve


def native_route_future(cache, request, node_key, loop):
    if (type(cache) is CanonicalRouteCache
            and getattr(cache.resolve, '__func__', None) is _CANONICAL_RESOLVE):
        return cache._native.resolve(request, node_key, 0, loop)
    return None


from omni_flow.control_flow._native import WireAdapters as AdapterRegistry, DecodedEnvelope, TransportWireCodec
from omni_flow.control_flow.sdk.protocol import (
    ROUTE_CANCEL_GRAPH_CALL,
    ROUTE_CONTROL_FLOW_LEASE,
    ROUTE_CONTROL_FLOW_SETTLEMENT,
    ROUTE_CONTROL_FLOW_WORK,
    ROUTE_DRAIN,
    ROUTE_GRAPH_CALL_CALLBACK,
    ROUTE_NATIVE_SNAPSHOT,
    ROUTE_OMNI_FLOW,
    ROUTE_STATUS,
    ROUTE_TIMELINE_CTRL,
    ROUTE_TIMELINE_DUMP,
    ROUTE_TIMELINE_REQUEST_TRACE,
)
