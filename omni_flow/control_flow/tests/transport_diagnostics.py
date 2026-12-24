"""Historical transport inspection over the actual native owner; never imported by production."""
import asyncio as _asyncio
import weakref
from collections.abc import MutableMapping
from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.control_flow.sdk.transport import Endpoint, MessageFamily
from omni_flow.control_flow.sdk.transport import RetirementLease

class _CapacityView:
    def __init__(self, native_transport): self._native = native_transport
    @property
    def _waiters(self): return self._native.capacity_waiter_count()
    def wake(self, request=None): self._native.wake()
    async def wait(self, request, delay, cancelled):
        await _asyncio.wrap_future(self._native.wait_capacity(delay))


class _PendingReceives(MutableMapping):
    def __init__(self, transport): self._transport = weakref.ref(transport)
    def _snapshot(self):
        transport = self._transport()
        values = dict(transport._native.pending_external())
        for key, future in transport._native.pending_rows():
            values[(key['request'], MessageFamily(key['family']), key['message_id'])] = (_asyncio.wrap_future(future), None)
        return values
    def __len__(self): return self._transport()._native.pending_count()
    def __iter__(self): return iter(self._snapshot())
    def __getitem__(self, key): return self._snapshot()[key]
    def __setitem__(self, key, value):
        request, family, message = key
        self._transport()._native.pending_insert(request, family.value, message, key, value)
    def __delitem__(self, key): raise TypeError('physical reader retirement is managed by native ingress')
    def clear(self): self._transport()._native.pending_clear()
    def values(self): return self._snapshot().values()



class _OriginView(MutableMapping):
    def __init__(self, transport): self._transport = weakref.ref(transport)
    def _snapshot(self): return {RequestKey(**request): Endpoint(**endpoint)
        for request, endpoint in self._transport()._native.origin_rows()}
    def __getitem__(self, key): return self._snapshot()[key]
    def __iter__(self): return iter(self._snapshot())
    def __len__(self): return len(self._snapshot())
    def __setitem__(self, key, value): self._transport().bind_result_owner(key, value)
    def __delitem__(self, key): raise TypeError('result owner retirement is managed by native lifecycle')


class _HandlerView:
    def __init__(self, transport, timeout):
        self._transport = weakref.ref(transport)
        self._bootstrap_timeout_s = timeout
        self.capacity_waiters = _CapacityView(transport._native)
        self._admit_data = None

    @property
    def _handlers(self):
        rows = self._transport()._native.registry_state()['handlers']
        return {(RequestKey(**row['request']), row['node']): None for row in rows}

    @property
    def _handler_keys(self): return set(self._handlers)

    @property
    def _graphs(self):
        rows = self._transport()._native.registry_state()['graphs']
        return {RequestKey(**row['request']): row['graph'] for row in rows}

    @property
    def _admitted(self):
        return set(self._transport()._native.admitted_requests())

    @property
    def _retirement_leases(self):
        values = {}
        for row in self._transport()._native.registry_state()['retirement_leases']:
            request = RequestKey(**row['request'])
            values.setdefault(request, {})[row['lease_id']] = RetirementLease(request, row['generation'], row['lease_id'])
        return values

    @property
    def _delivery_flights(self):
        return {(RequestKey(**row['request']), MessageFamily(row['family']), row['message_id']): None
                for row in self._transport()._native.flight_keys()}

    @property
    def _terminal_status_hints(self):
        from omni_flow.control_flow.sdk.protocol import TerminalStatus
        return {RequestKey(**request): TerminalStatus(status)
                for request, status in self._transport()._native.terminal_hints()}

    @property
    def admit_data(self): return self._transport()._admit_data
    @admit_data.setter
    def admit_data(self, callback):
        self._admit_data = callback
        self._transport().set_admission_callback(callback)

    def bind_graph(self, request, graph_id): return self._transport().bind_graph(request, graph_id)
    def graph_id(self, request): return self._transport()._native.graph_id(request)
    def register(self, request, node_key, handlers, *, loop=None):
        return self._transport().register_handlers(request, node_key, handlers, loop=loop)
    def unregister(self, request, node_key): return self._transport()._native.unregister(request, node_key)
    def has_handler(self, request, node_key, family=None):
        return self._transport()._native.has_handler(request, node_key, family.value if family is not None else None)
    def is_terminal(self, request): return self._transport()._native.is_terminal(request)
    def retries_aborted(self, request): return self._transport()._native.retries_aborted(request)
    def set_bootstrap(self, callback): return self._transport().set_bootstrap(callback)
    def rollback_request_registration(self, request, graph_id, generation, retirement_lease=None):
        return self._transport().rollback_request_registration(
            request, graph_id, generation, retirement_lease)
    def begin_closing(self, request): return self._transport().begin_closing(request)
    def mark_terminal(self, request, **kwargs): return self._transport().mark_terminal(request, **kwargs)
    def mark_terminal_status(self, request, status): return self._transport().mark_terminal_status(request, status)
    def begin_retiring(self, request): return self._transport().begin_retiring(request)
    def cancel_retiring(self, request, lease): return self._transport().cancel_retiring(request, lease)



def transport_handlers(transport):
    from omni_flow.control_flow.sdk.transport_zmq import ZmqTransport
    if isinstance(transport, ZmqTransport):
        return _HandlerView(transport, transport._bootstrap_timeout)
    return transport.handlers


def pending_receives(transport):
    return _PendingReceives(transport)


def origins(transport):
    return _OriginView(transport)


def capacity_waiters(owner):
    if isinstance(owner, _HandlerView):
        owner = owner._transport()
    elif hasattr(owner, '_transport'):
        owner = owner._transport
    return _CapacityView(owner._native)
