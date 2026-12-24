"""Python event-loop integration for native transport."""
from __future__ import annotations
from omni_flow.utils.native_runtime import asyncio as bridge_asyncio

import asyncio
_asyncio = asyncio
import contextvars
from dataclasses import asdict
import inspect
import math
import weakref

from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.control_flow.sdk.protocol import DataEvent, ResultEnvelope
from omni_flow.control_flow.sdk.protocol import event_to_wire, event_from_wire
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
from omni_flow.control_flow._native import TransportWireCodec
from omni_flow.control_flow.sdk.transport import Endpoint, MessageFamily, native_route_future
from omni_flow.control_flow.sdk.transport import Transport, RetirementLease, DELIVERY_WORK_ID, LOCAL_DELIVERY_CONTEXT

_BOOTSTRAP_GENERATION = contextvars.ContextVar('native_transport_bootstrap_generation', default=None)

class _CallbackCancellation(Exception):
    def __init__(self, original):
        self._native_original = original
        super().__init__(str(original))

FAMILY_ROUTES = {
    MessageFamily.DATA: ROUTE_OMNI_FLOW,
    MessageFamily.SETTLEMENT: ROUTE_CONTROL_FLOW_SETTLEMENT,
    MessageFamily.LEASE: ROUTE_CONTROL_FLOW_LEASE,
    MessageFamily.RESULT: ROUTE_GRAPH_CALL_CALLBACK,
    MessageFamily.WORK: ROUTE_CONTROL_FLOW_WORK,
}


def _loop_context(loop=None):
    owner = loop or _asyncio.get_running_loop()
    try:
        clock = asyncio.get_running_loop().time
    except RuntimeError:
        clock = owner.time
    return (owner, contextvars.copy_context(), clock)


def _schedule(coroutine, owner):
    loop, context = owner[:2] if isinstance(owner, tuple) else (owner, contextvars.copy_context())
    return bridge_asyncio.submit_python(coroutine, loop, context=context)


def _schedule_action(action, kind, owner):
    async def invoke():
        getattr(action, kind)()
        return None
    return _schedule(invoke(), owner)


class ZmqTransport(Transport):
    def __init__(self, server, registry=None, *, local_endpoint=None, route_cache=None,
                 codec=None, send_timeout=60.0, bootstrap_timeout=None,
                 delivery_timeout=3.0, delivery_policy=None,
                 memory_manager=None, specs=None, timeout_ms=30000, plans=None, _registry_config=None):
        self._production = registry is not None
        if self._production:
            self._native = native().NativeTransport.from_registry(
                server, registry, specs or {}, timeout_ms, plans)
            return
        for name, value in [('send_timeout', send_timeout), ('delivery_timeout', delivery_timeout)]:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(name + ' must be finite and positive')
        from omni_flow.control_flow.sdk.backpressure import BackpressureConfig
        self._server, self.local_endpoint, self.route_cache = server, local_endpoint, route_cache
        self.codec = codec or TransportWireCodec()
        self.send_timeout, self.delivery_timeout = send_timeout, delivery_timeout
        self.delivery_policy = delivery_policy
        self.retry_cancelled = lambda request: False
        self.backpressure = BackpressureConfig()
        self._arena = native().PayloadBoundary()
        self._memory_manager = memory_manager
        if memory_manager is not None: self._arena.configure_memory(memory_manager)
        self._inbound_materializer = None
        owner = weakref.ref(self)

        def boundary(kind, payload, loop):
            return owner()._boundary(kind, payload, loop)

        timeout = send_timeout if bootstrap_timeout is None else bootstrap_timeout
        self._native = native().PublicTransport(local_endpoint.to_dict(), boundary, timeout, _registry_config)
        self._arena.install_outbound(self._native, '__sdk__')
        self._bootstrap_timeout = timeout
        self._admit_data = None

    def _event_to_native(self, event):
        if isinstance(event, DataEvent):
            event = event.replace(payload=self._arena.encode_envelope(event.request, event.payload),
                            user_meta=self._arena.encode_envelope(event.request, event.user_meta),
                            framework_meta=self._arena.encode_envelope(event.request, event.framework_meta))
        elif isinstance(event, ResultEnvelope):
            event = event.replace(data=self._arena.encode_envelope(event.request, event.data))
        return event_to_wire(event)

    def _event_from_native(self, value):
        event = event_from_wire(value)
        if isinstance(event, DataEvent):
            event = event.replace(payload=self._arena.decode_envelope(event.request, event.payload),
                            user_meta=self._arena.decode_envelope(event.request, event.user_meta),
                            framework_meta=self._arena.decode_envelope(event.request, event.framework_meta))
        elif isinstance(event, ResultEnvelope):
            event = event.replace(data=self._arena.decode_envelope(event.request, event.data))
        return event

    def _boundary(self, kind, payload, loop):
        value = payload
        if kind == 'engine_override':
            name = value
            return name in self.__dict__ or getattr(type(self), name) is not getattr(ZmqTransport, name)
        if kind == 'engine_event':
            async def invoke():
                event = self._event_from_native(value['event'])
                kwargs = {'target_node': value['target_node'], 'graph_id': value['graph_id']}
                if value.get('work_id') is not None: kwargs['work_id'] = value['work_id']
                result = getattr(self, value['method'])(event, **kwargs)
                if inspect.isawaitable(result): await result
                return None
            return _schedule(invoke(), loop)

        if kind == 'resolve':
            future = native_route_future(self.route_cache, value['request'], value['node'], loop)
            if future is not None:
                return future
            async def resolve():
                endpoint = await self.route_cache.resolve(value['request'], value['node'])
                return endpoint.to_dict()
            return _schedule(resolve(), loop)
        if kind == 'clock': return loop[2]() if isinstance(loop, tuple) else loop.time()
        if kind == 'backpressure': return asdict(self.backpressure)
        if kind == 'capacity':
            async def wait():
                await self.wait_capacity(value['request'], value['delay'], self.retry_cancelled)
                return None
            return _schedule(wait(), loop)
        if kind == 'policy': return self.delivery_policy(value) if self.delivery_policy else self.delivery_timeout
        if kind == 'timeout': return self.send_timeout
        if kind == 'cancelled': return bool(self.retry_cancelled(value))
        if kind == 'settle':
            async def settle():
                await self.send_work(self._event_from_native(value['event']), endpoint=Endpoint(**value['origin']), graph_id=value['graph'])
                return None
            return _schedule(settle(), loop)
        if kind == 'prepare':
            return self._arena.adapt_outbound(value['event'], False)
        if kind == 'encode':
            message = self._event_from_native(value['body'])
            wire = self.codec.encode(message, family=MessageFamily(value['family']),
                graph_id=value['graph_id'], target_node=value['target_node'],
                sender_boot_id=value['sender_boot_id'], target_boot_id=value['target_boot_id'],
                origin=Endpoint(**value['origin']) if value['origin'] is not None else None,
                work_id=value.get('work_id'))
            # Business codecs keep their existing call contract. The native
            # request binding, not its payload codec, owns compiled call identity.
            if 'graph_call' in wire and wire['graph_call'] != value.get('graph_call'):
                raise ValueError('transport codec changed native graph_call identity')
            if 'graph_call' in value:
                return {**wire, 'graph_call': value['graph_call']}
            return wire
        if kind == 'decode':
            decoded = self.codec.decode(value, local_boot_id=self.local_endpoint.boot_id)
            return {**value, 'body': self._event_to_native(decoded.message)}
        if kind == 'rpc':
            async def invoke():
                endpoint = value['endpoint']
                response = await self._server.send_request(host=endpoint['ip'], port=endpoint['port'],
                    path=value['path'], json_data=value['wire'], ipc_path=endpoint['ipc_path'] or None,
                    http_timeout=value['timeout'], return_error=value['path'] != FAMILY_ROUTES[MessageFamily.DATA],
                    async_rpc=value['path'] == FAMILY_ROUTES[MessageFamily.DATA])
                return response
            return _schedule(invoke(), loop)
        raise ValueError('unknown transport SDK operation: ' + kind)

    def receive(self, path, payload):
        if self._production: return self._native.receive(path, payload)
        return self._native.receive_sync(path, payload, _loop_context(self._server.worker_loop))

    def configure_backpressure(self, poll_interval_ms):
        self._native.configure_backpressure(poll_interval_ms)

    def install_resource_admission(self, admission, service, graphs):
        return self._native.install_resource_admission(admission, service, graphs)

    def install_admission(self, admission): return self._native.install_admission(admission)
    def install_admission_callback(self, callback, dispatcher):
        return self._native.install_admission_callback(callback, dispatcher)

    def bind_graph(self, request, graph_id):
        current = _BOOTSTRAP_GENERATION.get()
        generation = current[1] if current is not None and current[0] == request else None
        return self._native.bind_graph(request, graph_id, generation)

    def bind_result_owner(self, request, owner): return self._native.bind_result_owner(request, owner.to_dict())
    def rollback_request_registration(self, request, graph_id, generation, retirement_lease=None):
        lease = retirement_lease
        return self._native.rollback_registration(request, graph_id, generation,
            lease.generation if lease else None, lease.lease_id if lease else None)
    def begin_closing(self, request): return self._native.begin_closing(request)
    def mark_terminal(self, request, *, terminal_status=None): return self._native.mark_terminal(request, terminal_status.value if terminal_status else None)
    def mark_terminal_status(self, request, terminal_status): return self._native.mark_terminal_status(request, terminal_status.value)
    def begin_retiring(self, request):
        generation, lease_id = self._native.begin_retiring(request)
        return RetirementLease(request, generation, lease_id)
    def cancel_retiring(self, request, lease): return self._native.cancel_retiring(request, lease.generation, lease.lease_id)

    def set_admission_callback(self, callback):
        self._admit_data = callback
        async def invoke(value):
            if self._admit_data is not None:
                result = self._admit_data(value['request'], value['node'], value['graph'])
                if inspect.isawaitable(result): result = await result
                return result
            return None
        def boundary(kind, payload, loop): return _schedule(invoke(payload), loop)
        self._native.set_admission(boundary, _loop_context())

    def graph_id(self, request): return self._native.graph_id(request)
    def wake(self, request=None): self._native.wake()
    async def wait_capacity(self, request, delay, cancelled):
        await bridge_asyncio.wrap_future(self._native.wait_capacity(delay))

    def set_bootstrap(self, callback):
        try:
            registration_loop = _asyncio.get_running_loop()
        except RuntimeError:
            registration_loop = getattr(self._server, 'worker_loop', None)
        async def invoke(value):
            request = value['request']
            token = _BOOTSTRAP_GENERATION.set((request, value['generation']))
            try:
                result = callback(request, value['node'], value['graph'], Endpoint(**value['origin']) if value['origin'] is not None else None)
                if inspect.isawaitable(result): await result
            finally: _BOOTSTRAP_GENERATION.reset(token)
            return None
        def boundary(kind, payload, loop):
            return _schedule(invoke(payload), loop if loop is not None else registration_loop)
        self._native.set_bootstrap(boundary, self._bootstrap_timeout)

    def register_handlers(self, request, node_key, handlers, *, loop=None):
        owner = weakref.ref(self)
        async def invoke(kind, value):
            if kind == 'materialize':
                event = owner()._event_from_native(value)
                result = owner()._inbound_materializer(event) if owner()._inbound_materializer is not None else event
                if inspect.isawaitable(result): result = await result
                return owner()._event_to_native(result)
            event = owner()._event_from_native(value['event'])
            work = DELIVERY_WORK_ID.set(value.get('work_id'))
            local = LOCAL_DELIVERY_CONTEXT.set(None)
            try:
                if kind in ('begin', 'end'):
                    result = getattr(handlers, 'on_delivery_' + kind)()
                else:
                    family = native().transport_event_family(value['event'])
                    result = getattr(handlers, 'on_' + family)(event)
                if inspect.isawaitable(result): result = await result
                return owner()._arena.encode(event.request, result)
            except _asyncio.CancelledError as error:
                raise _CallbackCancellation(error) from error
            finally:
                LOCAL_DELIVERY_CONTEXT.reset(local)
                DELIVERY_WORK_ID.reset(work)
        def boundary(kind, payload, event_loop):
            if kind == "materializer_enabled": return owner()._inbound_materializer is not None
            return _schedule(invoke(kind, payload), event_loop)
        families = [family.value for family in MessageFamily if getattr(handlers, 'on_' + family.value) is not None]
        current = _BOOTSTRAP_GENERATION.get()
        generation = current[1] if current is not None and current[0] == request else None
        self._native.register(request, node_key, families, boundary, _loop_context(loop), generation,
            handlers.on_delivery_begin is not None, handlers.on_delivery_end is not None,
            True, id(handlers.owner_context) if handlers.owner_context is not None else 0,
            handlers.owner_context if isinstance(handlers.owner_context, native().NativeRegisteredHandlers) else None)

    def set_inbound_materializer(self, callback): self._inbound_materializer = callback

    def register_routes(self, *, run_in_worker=True):
        if hasattr(self._server, '_transport'): self._server._transport = self
        # Physical retirement is a native control route, not an event family.
        # SDK-backed servers must expose it alongside ordinary delivery so the
        # origin can join remote resources before acknowledging terminal state.
        for path in (*FAMILY_ROUTES.values(), '/_control_flow_cleanup_'):
            async def handler(request, path=path):
                wire = await request.json()
                return await bridge_asyncio.wrap_future(self._native.receive(path, wire, _loop_context()))
            self._server.register_route(path, handler, run_in_worker=run_in_worker)

    async def _receive_wire(self, wire, expected_family):
        return await bridge_asyncio.wrap_future(self._native.receive(FAMILY_ROUTES[expected_family], wire, _loop_context(), False))

    async def resolve_delivery_endpoint(self, event, target_node):
        return await self.route_cache.resolve(event.request, target_node, getattr(event, 'broadcast_ordinal', 0))

    def _origin_for_outbound(self, request):
        value = self._native.result_owner(request)
        return Endpoint(**value) if value is not None else self.local_endpoint

    def _graph_for_outbound(self, request, graph_id):
        return graph_id or self._native.graph_id(request)

    async def _send(self, event, family, node_key, endpoint, *, origin, graph_id, work_id=None):
        if origin is not None:
            if not self._native.is_terminal(event.request):
                self._native.bind_graph(event.request, graph_id, None)
            self.bind_result_owner(event.request, origin)
        await bridge_asyncio.wrap_future(self._native.send(self._event_to_native(event), node_key,
            endpoint.to_dict(), graph_id, work_id, _loop_context()))

    async def _send_event(self, event, family, target_node, endpoint, graph_id, work_id):
        lease = self._native.begin_inflight(event.request)
        try:
            target = endpoint
            origin = self._origin_for_outbound(event.request)
            if target is None and family is MessageFamily.RESULT:
                value = self._native.result_owner(event.request)
                target = Endpoint(**value) if value is not None else None
            if target is None and family is MessageFamily.WORK and target_node == '__work_owner__':
                value = self._native.result_owner(event.request)
                if value is None:
                    from omni_flow.control_flow.sdk.transport import DeliveryFailed
                    raise DeliveryFailed(f'no work owner bound for {event.request!r}')
                target = Endpoint(**value)
            if target is None:
                target = await self.route_cache.resolve(event.request, target_node, getattr(event, 'broadcast_ordinal', 0))
            await self._send(event, family, target_node, target, origin=origin,
                             graph_id=self._graph_for_outbound(event.request, graph_id), work_id=work_id)
        finally:
            lease.release()

    async def send_data(self, event, *, target_node=None, endpoint=None, graph_id=None, work_id=None, **kwargs):
        return await self._send_event(event, MessageFamily.DATA, target_node or event.target_node, endpoint, graph_id, work_id)
    async def send_settlement(self, event, *, target_node=None, endpoint=None, graph_id=None, work_id=None, **kwargs):
        return await self._send_event(event, MessageFamily.SETTLEMENT, target_node or getattr(event, 'target_node', getattr(event, 'node_key', '')), endpoint, graph_id, work_id)
    async def send_lease(self, event, *, target_node, endpoint=None, graph_id=None, work_id=None, **kwargs):
        return await self._send_event(event, MessageFamily.LEASE, target_node, endpoint, graph_id, work_id)
    async def send_result(self, event, *, target_node='__graph_call_origin__', endpoint=None, graph_id=None, **kwargs):
        return await self._send_event(event, MessageFamily.RESULT, target_node, endpoint, graph_id, None)
    async def send_work(self, event, *, target_node='__work_owner__', endpoint=None, graph_id=None, **kwargs):
        return await self._send_event(event, MessageFamily.WORK, target_node, endpoint, graph_id, None)

    def _binding_view(self, index):
        values = self._native.bindings()
        return {RequestKey(**value[0]): Endpoint(**value[index]) if index == 3 else value[index]
                for value in values if value[index] is not None}
    @property
    def _request_graphs(self): return self._binding_view(1)
    @property
    def _request_graph_generations(self): return self._binding_view(2)

    def inflight_count(self, request=None): return self._native.inflight_count(request if request else None)
    async def flush(self, request=None):
        await bridge_asyncio.wrap_future(self._native.flush(request if request else None))
    async def cleanup_request(self, request):
        await bridge_asyncio.wrap_future(self._native.cleanup_async(request, None, None))
        self.route_cache.cleanup_request(request)
        self._arena.retire_request(request)
    async def cleanup_remote_request(self, request, lease):
        result = await bridge_asyncio.wrap_future(
            self._native.cleanup_async(request, lease.generation, lease.lease_id))
        if result['accepted']:
            self.route_cache.cleanup_request(request)
            self._arena.retire_request(request)


_DEFAULT_TRANSPORT_RECEIVE = ZmqTransport.receive


import os
import socket
import threading
import uuid



class ZmqServer:
    def __init__(self, host='0.0.0.0', port=0, role_name='role'):
        self.host, self.port, self.role_name = host, port, role_name
        self.ipc_path = f'/tmp/omni_flow_rust_{role_name}_{uuid.uuid4().hex}_{os.getuid()}.ipc'
        self._routes = {}
        self._transport_value = None
        self._native = None
        self._running = False
        self.worker_loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run_loop, name=f'{role_name}-python-boundary', daemon=True)
        self._thread.start()
        self._ready.wait()

    @property
    def _transport(self):
        return self._transport_value

    @_transport.setter
    def _transport(self, transport):
        previous = self._transport_value
        self._transport_value = transport
        try:
            if self._native is not None:
                self.rebind_transport()
        except BaseException:
            self._transport_value = previous
            raise

    def _receiver_binding(self):
        """Resolve actual methods once; the resulting registration is immutable.

        Assigning _transport or calling rebind_transport installs a new snapshot.
        Bare method monkeypatches are not a live route-update API: they become
        effective at the next explicit binding, never midway through a request.
        """
        from omni_flow.utils.native_runtime.hook_adapters import is_default_hook
        dispatch = self._dispatch
        if not is_default_hook(dispatch, _DEFAULT_DISPATCH):
            return dispatch, None
        transport = self._transport_value
        receive = None if transport is None else transport.receive
        control = (transport._native if transport is not None
                   and is_default_hook(receive, _DEFAULT_TRANSPORT_RECEIVE)
                   and transport._production else None)

        def bound_dispatch(path, payload, reply):
            if path.startswith('/_control_flow_') or path in {'/_omni_flow_', '/_graph_call_callback_'}:
                if receive is None:
                    reply.fail('role transport is not initialized')
                else:
                    try:
                        reply.complete(receive(path, payload))
                    except Exception as exc:
                        reply.fail(str(exc))
                return
            dispatch(path, payload, reply)
        return bound_dispatch, control

    def rebind_transport(self):
        """Atomically install current dispatch/receive methods for new RPCs.

        The snapshot is captured when a handler begins, not when its socket
        first receives bytes. Handlers retain that transport until completion.
        Configure method overrides before start, or call this after changing
        them. Payload adaptation and real user callbacks retain their contracts;
        custom receive remains a synchronous RPC callback.
        """
        if self._native is not None:
            callback, control = self._receiver_binding()
            self._native.bind_receiver(callback, control)

    def _run_loop(self):
        asyncio.set_event_loop(self.worker_loop)
        self.worker_loop.call_soon(self._ready.set)
        self.worker_loop.run_forever()
        tasks = asyncio.all_tasks(self.worker_loop)
        for task in tasks:
            task.cancel()
        if tasks:
            self.worker_loop.run_until_complete(asyncio.gather(*tasks, return_exceptions=True))
        self.worker_loop.run_until_complete(self.worker_loop.shutdown_asyncgens())
        self.worker_loop.run_until_complete(self.worker_loop.shutdown_default_executor())
        self.worker_loop.close()

    def register_route(self, path, handler, **kwargs):
        self._routes[path] = handler

    def _dispatch(self, path, payload, reply):
        if path.startswith('/_control_flow_') or path in {'/_omni_flow_', '/_graph_call_callback_'}:
            if self._transport is None:
                reply.fail('role transport is not initialized')
            else:
                try:
                    reply.complete(self._transport.receive(path, payload))
                except Exception as exc:
                    reply.fail(str(exc))
            return
        handler = self._routes.get(path)
        if handler is None:
            reply.fail('unknown RPC route: ' + path)
            return

        async def invoke():
            value = handler(payload)
            return await value if inspect.isawaitable(value) else value

        future = bridge_asyncio.submit_python(invoke(), self.worker_loop)
        def completed(done):
            try:
                reply.complete(done.result())
            except BaseException as exc:
                reply.fail(str(exc))
        future.add_done_callback(completed)

    def start(self):
        if self._running:
            return
        endpoint = f'tcp://{self.host}:{self.port or "*"}'
        default_workers = min(max(4, len(os.sched_getaffinity(0)) // 3), 12)
        self.native_rpc_workers = int(os.environ.get('OMNI_FLOW_NATIVE_RPC_WORKERS', str(default_workers)))
        callback, control = self._receiver_binding()
        self._native = native().NativeRpcServer(
            [endpoint, 'ipc://' + self.ipc_path],
            self.native_rpc_workers,
            int(os.environ.get('OMNI_FLOW_NATIVE_RPC_CAPACITY', '4096')),
            callback, True, control,
        )
        self._actual_port = int(self._native.endpoints[0].rsplit(':', 1)[-1])
        self._running = True

    def get_actual_port(self):
        return self._actual_port

    @staticmethod
    def get_local_ip():
        declared = native().NativeServiceRegistry.deployment_member_ip()
        if declared is not None:
            return declared
        env_ip = os.environ.get('OMNI_FLOW_HOST_IP', '').strip('[] ')
        if env_ip:
            return env_ip
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            try:
                sock.connect(('8.8.8.8', 80))
                return sock.getsockname()[0]
            except OSError:
                return socket.gethostbyname(socket.gethostname())

    async def send_request(self, host, port, path, json_data=None, http_timeout=30,
                           return_error=False, ipc_path=None, **kwargs):
        endpoint = 'ipc://' + ipc_path.removeprefix('ipc://') if ipc_path else f'tcp://{host}:{port}'
        raw = await bridge_asyncio.call_native(
            native().native_rpc_call_async, native().NativeCompletionPort,
            endpoint=endpoint, path=path, payload=json_data or {},
            timeout_ms=int(http_timeout * 1000))
        value = raw
        return {'result': value, 'error': None} if return_error else value

    def stop(self):
        if self._native is not None:
            self._native.close()
            self._native = None
        self._running = False
        if self.worker_loop.is_running():
            self.worker_loop.call_soon_threadsafe(self.worker_loop.stop)
        if threading.current_thread() is not self._thread:
            self._thread.join()
        if os.path.exists(self.ipc_path):
            os.unlink(self.ipc_path)


def query_role_status(host: str, port: int, *, timeout: float = 3.0, ipc_path: str | None = None):
    """Query a Role's native ``/_role_status_`` endpoint via the Rust RPC client."""
    endpoint = 'ipc://' + ipc_path.removeprefix('ipc://') if ipc_path else f'tcp://{host}:{int(port)}'
    timeout_ms = max(100, int(float(timeout) * 1000))
    return native().native_rpc_call(endpoint, ROUTE_STATUS, {}, timeout_ms)


def request_role_drain(
    host: str,
    port: int,
    *,
    reason: str = 'drain',
    timeout: float = 3.0,
    ipc_path: str | None = None,
):
    """Ask a Role's non-blocking ``/_role_drain_`` endpoint to enter ``draining`` immediately."""
    endpoint = 'ipc://' + ipc_path.removeprefix('ipc://') if ipc_path else f'tcp://{host}:{int(port)}'
    timeout_ms = max(100, int(float(timeout) * 1000))
    return native().native_rpc_call(endpoint, ROUTE_DRAIN, {'reason': str(reason)}, timeout_ms)


_DEFAULT_DISPATCH = ZmqServer._dispatch
