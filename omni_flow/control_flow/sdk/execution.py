"""Async Python consumers, callbacks and opaque values at the native execution boundary."""
from __future__ import annotations
from omni_flow.utils.native_runtime import asyncio as bridge_asyncio

from contextvars import ContextVar
from typing import Any, Callable, Mapping as _ForwardMapping
from omni_flow.control_flow import native
import asyncio
import inspect
from collections.abc import Coroutine, Iterable, Mapping
from contextlib import contextmanager
import traceback
import threading
import weakref
from types import SimpleNamespace
from omni_flow.control_flow.sdk.protocol import RequestKey, TerminalStatus, PathToken


Forward = Callable[[_ForwardMapping[str, Any]], Any]


class GraphCallHandle:
    def __new__(cls, *args, **kwargs):
        if cls is GraphCallHandle:
            return object.__new__(EngineGraphCall)
        return object.__new__(cls)

    @property
    def results(self):
        return tuple(self._frame(frame) for frame in self._native.results())

    async def __aiter__(self):
        # Native completion carries encoded results; only this consumer decodes
        # opaque objects and invokes SDK adapters on its original Python thread.
        # Advancing acknowledges the preceding borrow; callbacks must finish
        # using its tensors before asking for the next result.
        index = 0
        try:
            with bridge_asyncio.completion_scope(native().NativeCompletionPort) as port:
                while True:
                    frame = await _await_native(self._native.next_result_async(index, asyncio.get_running_loop(), port))
                    if frame is None:
                        return
                    yield self._frame(frame)
                    index += 1
        finally:
            self._native.close_result_consumer()

    async def wait(self):
        # Terminal observation abandons queued resource borrows. Consume tensor
        # payloads through async iteration, and do not wait/drain concurrently
        # with a result callback that still owns borrowed data.
        if not self._native.has_result_binding:
            self._native.close_result_consumer()
        return tuple(self._frame(frame) for frame in await _await_native(self._native.wait()))

    async def drain(self):
        if not self._native.has_result_binding:
            self._native.close_result_consumer()
        return tuple(self._frame(frame) for frame in await _await_native(self._native.drain()))

    async def _drain_internal(self):
        self._native.close_result_consumer()
        with bridge_asyncio.completion_scope(native().NativeCompletionPort) as port:
            await _await_native(self._native.wait_drained_async(asyncio.get_running_loop(), port))

    async def wait_started(self):
        with bridge_asyncio.completion_scope(native().NativeCompletionPort) as port:
            return await _await_native(self._native.wait_started_async(asyncio.get_running_loop(), port))

    async def cancel(self, reason='user_cancel'):
        self._native.request_cancel(reason)
        if self._native.finished:
            return self.results
        return await self.wait()

    async def request_cancel(self, reason='user_cancel'):
        self._native.request_cancel(reason)

    def register_pre_finish_finalizer(self, callback):
        self._context.register_pre_finish_finalizer(callback)


ForwardInvocation = native().ForwardInvocation


_CURRENT = ContextVar('omni_flow_rust_forward_invocation', default=None)


def current_forward_invocation():
    value = _CURRENT.get()
    if value is None:
        raise RuntimeError('no token-path forward invocation is active')
    return value


class _NativeWait:

    def __init__(self, future):
        self._future = future

    def done(self):
        return self._future.done()

    def cancelled(self):
        return self._future.cancelled()

    def __await__(self):
        return bridge_asyncio.wrap_future(self._future).__await__()

class GraphCallContext:

    def __init__(self, engine, request, graph_call, inputs, user_meta, *, remote=False, idle_resource_releaser=None):
        if not remote:
            raise TypeError('origin contexts are created through ControlFlowEngine.start_graph_call')
        owner = engine._native.detached_context(request, graph_call, _encode_fields(engine.boundary, request, dict(user_meta)))
        view = self._from_native(engine, owner)
        vars(self).update(vars(view))
        engine._context_views[owner.identity] = self
        if idle_resource_releaser is not None:
            self._native.register_idle_releaser(self._idle_callback(idle_resource_releaser))

    @classmethod
    def _from_native(cls, engine, owner):
        context = cls.__new__(cls)
        context.engine, context._native = (engine, owner)
        context.request, context.graph_call, context.remote = (owner.request, owner.graph_call, owner.remote)
        context._payload_lease = engine.boundary._arena.lease(context.request)
        context._payload_lease.retire_on_drain(owner.handle())
        return context

    def _acquire_activity(self, kind):
        self._native.acquire_activity(kind)

    async def _release_activity(self, kind):
        self._native.release_activity(kind)

    async def _inbound_delivery_started(self):
        from omni_flow.control_flow.sdk.transport import DELIVERY_WORK_ID
        guard = self._native.inbound_guard()
        try:
            await _await_native(guard.admit())
            self._native.hold_inbound(guard, DELIVERY_WORK_ID.get())
        except BaseException:
            guard.finish()
            raise

    async def _receive_work(self, batch):
        await _await_native(self.engine._native.receive_work_async(native().protocol_reducer_event(batch)))

    async def _inbound_delivery_finished(self):
        self._native.finish_inbound()

    def _snapshot(self):
        return self._native.snapshot()

    def _mark_work_incomplete(self, error=None):
        self._native.signal_work_incomplete(str(error) if error is not None else None)

    async def _wait_work_idle(self, interrupted):
        await _await_native(self._native.wait_work_idle(interrupted.key == 'work_incomplete'))

    async def wait(self):
        await _await_native(self._native.wait_finished())

    def schedule_control(self, coroutine):
        return _NativeWait(self._native.schedule_control(coroutine, self.engine.loop))

    async def wait_activations(self):
        return await _await_native(self._native.wait_activations())

    @property
    def user_meta(self):
        boundary = self.engine.boundary
        if _uses_native_decoder(boundary):
            return self._native.decode_user_meta(boundary._arena)
        return boundary.decode(self.request, self._native.encoded_user_meta())

    @property
    def allows_business(self):
        return self._native.allows_business

    async def admit_activation(self, action):
        with bridge_asyncio.completion_scope(native().NativeCompletionPort) as port:
            return await _await_native(self._native.admit_activation_async(asyncio.get_running_loop(), port))

    async def receive(self, event, node_key):
        from omni_flow.control_flow.sdk.payload import encode_event
        self._native.receive(encode_event(self.engine.boundary, event), node_key)

    async def wait_remote_idle(self):
        return await _await_native(self._native.wait_remote_idle())

    async def wait_started(self):
        return await _await_native(self._native.wait_started())

    async def request_cancel(self, reason='user_cancel'):
        self._native.cancel(reason)

    def register_pre_finish_finalizer(self, callback):
        self._native.register_finalizer(self._finalizer(callback))
        if not self.remote and (not getattr(self, '_sdk_tail_observer', None)):
            self._sdk_tail_observer = True

            async def observe():
                def cancel():
                    if self._native.started and not self._native.finished:
                        self._native.cancel('SDK event loop shutdown')
                await bridge_asyncio.join_owned(
                    bridge_asyncio.wrap_future(self._native.wait_cleanup_completed()),
                    on_cancel=cancel)
            self._sdk_tail_observer = native().sdk_awaitable(observe(), self.engine.loop)

    async def run_pre_finish_finalizers(self):
        await _await_native(self._native.handle().drain())

    async def _publish_result(self, kind, data, *, identity, error=None):
        from omni_flow.control_flow.sdk.payload import decode_event
        with bridge_asyncio.completion_scope(native().NativeCompletionPort) as port:
            raw = await _await_native(self._native.publish_result_async(
                kind.value, _encode_fields(self.engine.boundary, self.request, dict(data)),
                identity, asyncio.get_running_loop(), port, error))
        return decode_event(self.engine.boundary, raw, 'result_envelope')


    def _finalizer(self, callback):
        loop = self.engine.loop

        async def invoke():
            result = callback()
            if inspect.isawaitable(result):
                await result

        def execute():
            future = native().sdk_awaitable(invoke(), loop)
            return future.result()
        return execute

    def _idle_callback(self, callback):
        loop = self.engine.loop

        async def run():
            result = callback()
            if inspect.isawaitable(result):
                await result

        return lambda: native().sdk_awaitable(run(), loop)

    @property
    def _idle_resource_releaser(self):
        return getattr(self, '_sdk_idle_releaser', None)

    @_idle_resource_releaser.setter
    def _idle_resource_releaser(self, callback):
        self._native.register_idle_releaser(self._idle_callback(callback))
        self._sdk_idle_releaser = callback

    def _mark_resource_activity(self):
        self._native.mark_resource_activity()

    async def _retire_remote_hard_orphan(self):
        await bridge_asyncio.call_native(self._native.retire_remote_idle_async,
                                        native().NativeCompletionPort, hard=True)

    async def _retire_remote_idle(self):
        await bridge_asyncio.call_native(self._native.retire_remote_idle_async,
                                        native().NativeCompletionPort, hard=False)

    async def _maybe_release_idle_resources(self, *, wait=True):
        future = self._native.maybe_release_idle()
        if wait:
            await _await_native(future)

    async def _wait_for_idle_release(self):
        await _await_native(self._native.wait_idle_release(False))


_REF = '__omni_flow_python_object__'


@contextmanager
def _business_context(invocation):
    token = _CURRENT.set(invocation)
    span_token = None
    if invocation.timeline is not None:
        from omni_flow.control_flow.sdk.timeline import SpanKey, set_current_span
        span_token = set_current_span(SpanKey(**invocation.timeline['key']))
    try:
        yield
    finally:
        if span_token is not None:
            from omni_flow.control_flow.sdk.timeline import reset_current_span
            reset_current_span(span_token)
        _CURRENT.reset(token)


from omni_flow.utils.native_runtime.asyncio import await_native as _await_native


class ObjectBoundary:
    def __init__(self):
        self._arena = native().PayloadBoundary()

    def encode(self, request, value):
        return self._arena.encode_envelope(request, value)

    def decode(self, request, value, *, grouped=False):
        return self._arena.decode_envelope(request, value, grouped)

    def release(self, request):
        return self._arena.release(request)

    def retire_request(self, request):
        self._arena.retire_request(request)

    def configure_memory(self, memory):
        self._arena.configure_memory(memory)

    def configure_media(self, media):
        self._arena.configure_media(media)

    def configure_timeline(self, recorder):
        self._arena.configure_timeline(recorder)

    def release_inbound_media(self, request):
        self._arena.release_inbound_media(request)

    async def release_inbound_media_async(self, request, dispatcher):
        await bridge_asyncio.call_native(
            self._arena.release_inbound_media_async, native().NativeCompletionPort,
            dispatcher=dispatcher, request_key=request)


# Capture defaults at their definition, before a user can replace a callback.
_DEFAULT_BOUNDARY_ENCODE = ObjectBoundary.encode
_DEFAULT_BOUNDARY_DECODE = ObjectBoundary.decode
_NATIVE_PAYLOAD_BOUNDARY = native().PayloadBoundary
_DEFAULT_ARENA_ENCODE = _NATIVE_PAYLOAD_BOUNDARY.encode_envelope
_DEFAULT_ARENA_DECODE = _NATIVE_PAYLOAD_BOUNDARY.decode_envelope


def _uses_native_decoder(boundary):
    return (type(boundary) is ObjectBoundary and 'decode' not in vars(boundary)
            and ObjectBoundary.decode is _DEFAULT_BOUNDARY_DECODE
            and type(boundary._arena) is _NATIVE_PAYLOAD_BOUNDARY
            and _NATIVE_PAYLOAD_BOUNDARY.decode_envelope is _DEFAULT_ARENA_DECODE)


def _encode_fields(boundary, request, value):
    if (type(boundary) is ObjectBoundary and 'encode' not in vars(boundary)
            and ObjectBoundary.encode is _DEFAULT_BOUNDARY_ENCODE
            and type(boundary._arena) is _NATIVE_PAYLOAD_BOUNDARY
            and _NATIVE_PAYLOAD_BOUNDARY.encode_envelope is _DEFAULT_ARENA_ENCODE):
        return boundary._arena.encode_fields(request, value)
    return boundary.encode(request, value)


class _CancellationObservation:
    def __init__(self, future, requests, cancel_id=None):
        self._future, self.requests = future, tuple(requests)
        self.cancel_id = cancel_id or native().new_cancel_id()
    def __iter__(self): return iter(self.requests)
    def __await__(self):
        async def wait():
            await _await_native(self._future)
            from omni_flow.control_flow.sdk.role_lifecycle import CancelReceipt, CancelReceiptState
            return CancelReceipt(self.cancel_id,
                CancelReceiptState.DRAINED if self.requests else CancelReceiptState.NOT_FOUND,
                tuple(request.gc_id for request in self.requests))
        return wait().__await__()


class EngineGraphCall(GraphCallHandle, Coroutine):
    def __init__(self, handle, boundary=None, payload_lease=None, engine=None):
        context = None
        if isinstance(handle, GraphCallContext):
            context = handle
            engine = context.engine
            boundary = engine.boundary
            payload_lease = boundary._arena.lease(context.request)
            handle = context._native.handle()
        self._native = handle
        self._boundary = boundary
        self._payload_lease = payload_lease
        self._engine = engine
        self._context_cached = context
        self._start_coroutine = None
        self._start_owner = None
        payload_lease.retire_on_drain(handle)
        self.request = handle.request

    @classmethod
    def _from_start_owner(cls, owner, engine, request):
        value = object.__new__(cls)
        value._native = value._payload_lease = value._context_cached = None
        value._boundary, value._engine, value.request = engine.boundary, engine, request
        value._start_coroutine, value._start_owner = None, owner
        return value

    @property
    def _context(self):
        context = self._context_cached
        if context is None:
            # The handle's consumer lease pins the original opaque values
            # through drain; the SDK view takes its own lease when requested.
            context = self._engine._context_view(self._native.context)
            self._context_cached = context
        return context

    def _frame(self, frame):
        from omni_flow.control_flow.sdk.payload import decode_event
        return decode_event(self._boundary, frame, 'result_envelope')

    def __await__(self):
        return self._wait_started_handle().__await__()

    async def _wait_started_handle(self):
        owner = self._start_owner
        if owner is None:
            if not await self.wait_started():
                raise RuntimeError('graph call was cancelled before start')
            return self
        try:
            self._native = await bridge_asyncio.call_native_owned(
                owner.wait_async, native().NativeCompletionPort)
            self._payload_lease = owner.payload_lease()
            owner.accept()
            return self
        except BaseException as original:
            try:
                await bridge_asyncio.call_native_owned(owner.abort_async, native().NativeCompletionPort)
            except BaseException as cleanup:
                raise original from cleanup
            raise
        finally:
            self._start_owner = owner = None

    def _coroutine(self):
        if self._start_coroutine is None:
            self._start_coroutine = self._wait_started_handle()
        return self._start_coroutine

    def send(self, value):
        return self._coroutine().send(value)

    def throw(self, *args):
        if self._start_coroutine is None and self._start_owner is not None:
            self._start_owner.abandon_unstarted()
        return self._coroutine().throw(*args)

    def close(self):
        if self._start_coroutine is None and self._start_owner is not None:
            self._start_owner.abandon_unstarted()
        if self._start_coroutine is not None:
            self._start_coroutine.close()


class ControlFlowEngine:
    @property
    def max_work_items(self): return self._native.max_work_items
    @max_work_items.setter
    def max_work_items(self, value): self._native.max_work_items = value

    def __init__(self, plan, forwards=None, *, graph_id='default', local_role=None, worker_count=4,
                 max_pending_activations=4096, max_pending_controls=256, max_work_items=100000,
                 loop=None, boundary=None, transport=None, cancel_probe_fn=None, route_cache=None, gc_scheduler=None, cancel_prior_fn=None,
                 resource_uncertain_fn=None, resource_cancel_fn=None, transport_adapters=()):
        transport_adapters = tuple(transport_adapters)
        if transport is None:
            from omni_flow.control_flow.sdk.transport_memory import InMemoryTransport
            transport = InMemoryTransport(adapters=transport_adapters)
        self.plan = plan
        self.max_pending_activations = max_pending_activations
        self.max_pending_controls = max_pending_controls
        self.graph_id, self.local_role, self.transport = graph_id, local_role, transport
        self.route_cache, self.cancel_prior_fn = route_cache, cancel_prior_fn
        self._context_views = weakref.WeakValueDictionary()
        self._context_view_lock = threading.RLock()
        self.loop = loop
        if self.loop is None:
            try:
                self.loop = asyncio.get_running_loop()
            except RuntimeError:
                pass
        self._callback_loop = [self.loop]
        self.boundary = boundary or ObjectBoundary()
        self._native = native().ControlFlowEngine(
            plan, graph_id, local_role, worker_count,
            max_pending_activations, max_work_items,
            getattr(transport, '_native', transport), max_pending_controls,
        )
        self._dispatcher_binding = None
        self._dispatcher_native = None
        self._ensure_callback_dispatcher()
        self.configure_resource_callbacks(resource_uncertain_fn, resource_cancel_fn)
        if transport is not None:
            from omni_flow.control_flow.sdk.transport_zmq import ZmqTransport, _BOOTSTRAP_GENERATION
            from omni_flow.control_flow.sdk.transport_memory import InMemoryTransport
            registration_base = (ZmqTransport if isinstance(transport, ZmqTransport)
                                 else InMemoryTransport if isinstance(transport, InMemoryTransport) else None)
            if registration_base is not None and (
                    'register_handlers' in vars(transport) or
                    type(transport).register_handlers is not registration_base.register_handlers):
                boundary, callback_loop = self.boundary, self._callback_loop
                transport_ref = weakref.ref(transport)
                def register_handlers(raw, node, owner, generation):
                    from omni_flow.control_flow.sdk.transport import HandlerSet, DELIVERY_WORK_ID
                    from omni_flow.control_flow.sdk.payload import encode_event
                    request = raw
                    def wrap(family):
                        async def dispatch(event):
                            return await bridge_asyncio.call_native(
                                owner.invoke_async, native().NativeCompletionPort,
                                family=family, event=encode_event(boundary, event),
                                work=DELIVERY_WORK_ID.get())
                        return dispatch
                    handlers = HandlerSet(**{'on_' + family: wrap(family) for family in owner.families},
                                          on_resource_activity=owner.mark_resource_activity,
                                          owner_context=owner)
                    token = _BOOTSTRAP_GENERATION.set((request, generation)) if generation is not None else None
                    try:
                        return transport_ref().register_handlers(request, node, handlers, loop=callback_loop[0])
                    finally:
                        if token is not None:
                            _BOOTSTRAP_GENERATION.reset(token)
                self._native.set_handler_registration(register_handlers)
            if isinstance(transport, InMemoryTransport):
                names = ('send_data', 'send_settlement', 'send_lease',
                    'send_result', 'send_work', 'begin_closing', 'mark_terminal', 'flush', 'bind_graph')
                if names:
                    boundary, callback_loop = self.boundary, self._callback_loop
                    transport_ref = weakref.ref(transport)
                    async def execute_hook(name, raw):
                        transport = transport_ref()
                        if transport is None:
                            raise RuntimeError('in-memory SDK transport was released')
                        if (name not in vars(transport) and
                                getattr(type(transport), name) is getattr(InMemoryTransport, name)):
                            return False
                        payload = raw
                        method = getattr(transport, name)
                        if 'event' in payload:
                            from omni_flow.control_flow.sdk.payload import decode_event
                            args = (decode_event(boundary, payload['event']),)
                            kwargs = dict(target_node=payload['target_node'], work_id=payload['work_id'],
                                          graph_id=payload['graph_id'])
                        else:
                            request = payload['request']
                            parameters = inspect.signature(method).parameters
                            accepts_status = ('terminal_status' in parameters or
                                any(parameter.kind is inspect.Parameter.VAR_KEYWORD
                                    for parameter in parameters.values()))
                            kwargs = ({'terminal_status': TerminalStatus(payload['terminal_status'])}
                                      if name == 'mark_terminal' and accepts_status else {})
                            args = (request, payload['graph_id']) if name == 'bind_graph' else (request,)
                        from omni_flow.utils.native_runtime.calls import invoke_business
                        await invoke_business(native(), method, args, kwargs=kwargs)
                        return True
                    def memory_hook(name, raw, physical=None):
                        if physical is not None:
                            # Rust owns cancellation and waits for this actual
                            # Task's finally, not a cancelled Future observer.
                            def start():
                                task = callback_loop[0].create_task(execute_hook(name, raw))
                                physical.bind_task(task)
                                task.add_done_callback(physical)
                            callback_loop[0].call_soon_threadsafe(start)
                            return None
                        transport = transport_ref()
                        if transport is not None and name not in vars(transport) and (
                                getattr(type(transport), name) is getattr(InMemoryTransport, name)):
                            from concurrent.futures import Future
                            result = Future()
                            result.set_result(False)
                            return result
                        return native().sdk_awaitable(execute_hook(name, raw), callback_loop[0])
                    self._native.set_memory_hooks(names, memory_hook, transport_ref, InMemoryTransport)
        if gc_scheduler is not None:
            self._native.set_scheduler(gc_scheduler)
        self.gc_scheduler = self._native.scheduler
        from omni_flow.control_flow.sdk.timeline import get_recorder
        recorder = get_recorder()
        if recorder is not None:
            self._native.set_timeline_recorder(recorder)
        if cancel_probe_fn is not None:
            async def probe(raw):
                from omni_flow.utils.native_runtime.calls import invoke_business
                return await invoke_business(native(), cancel_probe_fn, (raw,))
            self._native.set_cancel_probe(lambda raw: asyncio.create_task(probe(raw)))
        if transport is not None:
            self.boundary._arena.install_outbound(getattr(transport, '_native', transport), graph_id)
        self.boundary._arena.install_inbound(self._native)
        registry_type = native().ForwardFunctions
        self.forwards = forwards if isinstance(forwards, registry_type) else registry_type(forwards)
        owner = weakref.ref(self)
        def register_forward(node, forward):
            engine = owner()
            if engine is not None:
                engine.register_forward(node, forward)
        self.forwards.attach(register_forward)

    def _ensure_callback_dispatcher(self):
        if self.loop is None:
            return
        binding = self._dispatcher_binding
        if binding is None:
            binding = bridge_asyncio.CallbackDispatcher(self.loop, native().NativeDispatchPort, native().NativeCompletionPort)
            self._dispatcher_binding = binding
        elif binding.loop is not self.loop:
            raise RuntimeError('business callback dispatcher belongs to another owner loop')
        if self._dispatcher_native is not self._native:
            self._native.set_callback_dispatcher(binding.port)
            self._dispatcher_native = self._native

    def bind_owner_loop(self, loop):
        if self._dispatcher_binding is not None and self._dispatcher_binding.loop is not loop:
            raise RuntimeError('business callback dispatcher belongs to another owner loop')
        self.loop = loop
        self._callback_loop[0] = loop
        self._ensure_callback_dispatcher()

    def configure_resource_callbacks(self, resource_uncertain_fn=None, resource_cancel_fn=None,
                                     *, native_service=None, active_interfaces=None,
                                     native_capacity_waiters=None):
        from omni_flow.utils.native_runtime.callbacks import is_async_coroutine_callable
        for callback in (resource_uncertain_fn, resource_cancel_fn):
            if callback is not None and not is_async_coroutine_callable(callback):
                raise TypeError('resource callback requires an async business hook')
        if (resource_uncertain_fn is not None or resource_cancel_fn is not None
                or native_service is not None or native_capacity_waiters is not None):
            self._native.set_resource_callbacks(resource_uncertain_fn, resource_cancel_fn,
                native_service, active_interfaces, native_capacity_waiters)
        self.resource_uncertain_fn = resource_uncertain_fn
        self.resource_cancel_fn = resource_cancel_fn

    def register_forward(self, node, forward, *, legacy=False, input_adapter=None,
                         output_capture=None, active_interfaces=None, interface='', has_cancel=False, worker_count=None):
        if worker_count is not None and (isinstance(worker_count, bool) or not isinstance(worker_count, int) or worker_count <= 0):
            raise ValueError('worker_count must be a positive integer')
        if isinstance(forward, native().RustImplementation):
            if legacy or input_adapter is not None:
                raise TypeError('Rust forward receives native ActivationPayload; Python input adapters are not supported')
            self._native.register_rust_forward(node, forward, active_interfaces, interface, has_cancel, worker_count)
            return
        if worker_count is not None:
            raise ValueError("interface worker_count currently requires a native Rust forward")
        boundary, loop = self.boundary, self._callback_loop

        def arguments(prepared, cancellation):
            native_decoder = _uses_native_decoder(boundary)
            if native_decoder:
                invocation = prepared.decode_invocation(boundary._arena, cancellation)
                request = invocation.request
                value, grouped = prepared.decode_input(boundary._arena)
            else:
                payload, raw = prepared.encoded()
                request = raw['request']
                invocation = ForwardInvocation(
                    request, raw['node_key'], raw['activation_id'], raw['group_id'],
                    boundary.decode(request, raw['user_meta']),
                    boundary.decode(request, raw['config']),
                    tuple(PathToken(**token) for token in raw['base_path']),
                    cancellation, raw.get('timeline'),
                )
                grouped = payload['kind'] == 'grouped'
                value = boundary.decode(request, payload['value'], grouped=grouped)
            if grouped:
                from omni_flow.control_flow.sdk.payload import GroupedInputs
                value = GroupedInputs(value['groups'], extras=value['extras'])
            return request, invocation, value

        def call_arguments(request, invocation, value):
            if legacy:
                meta = invocation.request_meta()
            if input_adapter is not None:
                value = input_adapter(value)
            return (meta, value) if legacy else (value,)

        def encode_output(request, frame):
            if output_capture is not None:
                return output_capture(frame)
            return _encode_fields(boundary, request, frame)

        def encoded_frames(request, invocation, result):
            from omni_flow.utils.native_runtime.iterators import MappedIterator
            return MappedIterator(result,
                lambda frame: encode_output(request, frame),
                lambda: _business_context(invocation))

        def iterable(value):
            return isinstance(value, Iterable) and not isinstance(value, (Mapping, str, bytes, bytearray))

        async def consume(request, invocation, result, emitter, cancellation):
            first = frame = iterator = None
            failure = None
            transferred = False
            event_loop = asyncio.get_running_loop()
            with _business_context(invocation), bridge_asyncio.completion_scope(native().NativeCompletionPort) as port:
                try:
                    if inspect.isawaitable(result):
                        result = await result
                    if inspect.isasyncgen(result) or hasattr(result, '__aiter__'):
                        # Keep ownership even if __aiter__ fails, or cancellation
                        # arrives while the business factory returns its source.
                        iterator = result
                        try:
                            if cancellation is not None and cancellation.cancelled:
                                raise asyncio.CancelledError()
                            iterator = result.__aiter__()
                            if invocation.timeline is not None:
                                from omni_flow.control_flow.sdk import timeline as timeline
                                recorder = timeline.get_recorder()
                                created_at = timeline.now()
                                async def first_step():
                                    nonlocal first
                                    if recorder is not None:
                                        recorder.record_value(timeline.SpanKey(**invocation.timeline['key']),
                                            'first_generator_ready_queue_wait_ms',
                                            (timeline.now() - created_at) * 1000.)
                                    # A completed Task can outlive its waiter
                                    # until the next loop turn. Do not put a
                                    # borrowed output in its retained result.
                                    first = await iterator.__anext__()
                                try:
                                    await asyncio.create_task(first_step())
                                except StopAsyncIteration:
                                    return
                                await _await_native(emitter.emit_async(encode_output(request, first), event_loop, port))
                                first = None
                            async for frame in iterator:
                                await _await_native(emitter.emit_async(encode_output(request, frame), event_loop, port))
                                frame = None
                        finally:
                            # Closing the child may leave its resource window.
                            # Release our emitted borrows before that signal.
                            first = frame = None
                            from omni_flow.utils.native_runtime.callbacks import close_async_iterator
                            await close_async_iterator(iterator, native=native())
                    elif iterable(result):
                        # A synchronous iterator is business work even when
                        # returned by an async function. Its creation, steps and
                        # close all run on one native business worker.
                        emitter.transfer_iterator(encoded_frames(request, invocation, result))
                        transferred = True
                        return
                    elif result is not None:
                        await _await_native(emitter.emit_async(encode_output(request, result), event_loop, port))
                except BaseException as exc:
                    failure = (str(exc), type(exc).__name__, traceback.format_exc())
                finally:
                    # Native completion can immediately start physical resource
                    # release on another lane. Drop adapter-owned tensor views
                    # after closing the producer and BEFORE acknowledging drain.
                    first = frame = iterator = result = None
                    if not transferred:
                        try:
                            if failure is None:
                                emitter.finish()
                            else:
                                emitter.fail(*failure)
                        except RuntimeError:
                            pass

        def invoke_sync(prepared, emitter, cancellation):
            request, invocation, value = arguments(prepared, cancellation)
            with _business_context(invocation):
                try:
                    result = forward(*call_arguments(request, invocation, value))
                    if inspect.isawaitable(result) or hasattr(result, '__aiter__'):
                        consumer = consume(request, invocation, result, emitter, cancellation)
                        result = value = None
                        return bridge_asyncio.submit_python(consumer, loop[0])
                    if iterable(result):
                        emitter.transfer_iterator(encoded_frames(request, invocation, result))
                    elif result is not None:
                        emitter.emit(encode_output(request, result))
                        emitter.finish()
                    else:
                        emitter.finish()
                except BaseException as exc:
                    emitter.fail(str(exc), type(exc).__name__, traceback.format_exc())

        async def invoke(prepared, emitter, cancellation):
            try:
                request, invocation, value = arguments(prepared, cancellation)
                with _business_context(invocation):
                    result = forward(*call_arguments(request, invocation, value))
                    consumer = consume(request, invocation, result, emitter, cancellation)
                    result = value = None
                    await consumer
            except BaseException as exc:
                # Boundary conversion can fail before entering user code. It
                # still owns a terminal frame, otherwise the native observer
                # would wait forever on a completed Task retaining its emitter.
                try:
                    emitter.fail(str(exc), type(exc).__name__, traceback.format_exc())
                except RuntimeError:
                    pass

        def schedule(prepared, emitter, cancellation):
            # Invoked by the shared native port on the owner loop. Constructing
            # the task here avoids a second call_soon_threadsafe round trip.
            if asyncio.get_running_loop() is not loop[0]:
                raise RuntimeError('business callback dispatched to the wrong loop')
            def failed(error):
                emitter.fail(str(error), type(error).__name__, ''.join(
                    traceback.format_exception(type(error), error, error.__traceback__)))
            return bridge_asyncio.create_python_task(invoke(prepared, emitter, cancellation), failed)
        from omni_flow.utils.native_runtime.callbacks import is_async_callable
        asynchronous = (is_async_callable(forward)
                        or getattr(forward, '_omni_async_forward', False))
        self._ensure_callback_dispatcher()
        callback = schedule if asynchronous else invoke_sync
        if active_interfaces is None:
            self._native.register_forward(node, callback, False, asynchronous)
        else:
            self._native.register_forward(
                node, callback, False, asynchronous,
                active_interfaces, interface, has_cancel)

    def start_graph_call(self, request, graph_call, inputs, user_meta=None, *, cancel_pre_call=False,
                         idle_resource_releaser=None, pre_finish_finalizers=(), retain_results=False):
        """Start one native graph; await the result when startup has user hooks.

        Both default startup and custom transport initialization return an
        awaitable EngineGraphCall. Native startup ownership keeps its owner loop
        available through actual business execution, cancellation and cleanup.
        """
        if self.loop is None:
            self.loop = asyncio.get_running_loop()
            self._callback_loop[0] = self.loop
        self._ensure_callback_dispatcher()
        if cancel_pre_call:
            if self.cancel_prior_fn is not None:
                callback_loop, cancel_prior = self._callback_loop, self.cancel_prior_fn
                async def invoke_prior(raw):
                    from omni_flow.utils.native_runtime.calls import invoke_business
                    await invoke_business(native(), cancel_prior, (raw,))
                async def after_prior_cancel():
                    await _await_native(self._native.cancel_priors(request,
                        lambda raw: native().sdk_awaitable(invoke_prior(raw), callback_loop[0])))
                    return await self.start_graph_call(request, graph_call, inputs, user_meta,
                        cancel_pre_call=False, idle_resource_releaser=idle_resource_releaser,
                        pre_finish_finalizers=pre_finish_finalizers, retain_results=retain_results)
                return after_prior_cancel()
            self.cancel_session(request.session_id, 'cancel_pre_call')
        payload_lease = self.boundary._arena.lease(request)
        initial_finalizers = tuple(pre_finish_finalizers)
        setup_required = bool(initial_finalizers) or idle_resource_releaser is not None or self.route_cache is not None
        def setup(owner):
            context = self._context_view(owner)
            if retain_results:
                context._native.retain_results_until_consumed()
            if self.route_cache is not None:
                context.register_pre_finish_finalizer(lambda: self.route_cache.cleanup_request(request))
            for callback in initial_finalizers:
                context.register_pre_finish_finalizer(callback)
            if idle_resource_releaser is not None:
                context._native.register_idle_releaser(context._idle_callback(idle_resource_releaser))
        try:
            frames = (_encode_fields(self.boundary, request, dict(inputs)) if isinstance(inputs, Mapping)
                      else [_encode_fields(self.boundary, request, dict(frame)) for frame in inputs])
            from omni_flow.control_flow.sdk.transport_memory import InMemoryTransport
            from omni_flow.utils.native_runtime.hook_adapters import is_default_hook
            async_start = (getattr(self, '_async_initialization', False)
                or (isinstance(self.transport, InMemoryTransport)
                    and not is_default_hook(self.transport.bind_graph, InMemoryTransport.bind_graph)))
            if async_start:
                meta = _encode_fields(self.boundary, request, dict(user_meta or {}))
                owner = self._native.prepare_graph_start(
                    request=request, graph_call=graph_call, inputs=frames, user_meta=meta,
                    payload_lease=payload_lease, setup=setup if setup_required else None,
                    retain_results=retain_results and not setup_required)
                return EngineGraphCall._from_start_owner(owner, self, request)
            handle = self._native.start_graph_call(
                request, graph_call,
                frames,
                _encode_fields(self.boundary, request, dict(user_meta or {})),
                setup if setup_required else None,
                retain_results=retain_results and not setup_required,
            )
        except BaseException:
            payload_lease.abort()
            raise
        return EngineGraphCall(handle, self.boundary, payload_lease, self)

    def cancel_gc(self, request, reason='user_cancel', *, cancel_id=None):
        requests = (request,) if self._native.cancel_gc(request, reason) else ()
        future = self._native.wait_cancelled(requests)
        return _CancellationObservation(future, requests, cancel_id)

    async def cancel_gc_threadsafe(self, request, reason='user_cancel', *, cancel_id=None):
        return await self.cancel_gc(request, reason, cancel_id=cancel_id)

    async def bootstrap_remote_handler(self, request, node_key, graph_id, origin=None, *,
                                       idle_resource_releaser=None,
                                       pre_finish_finalizers=()):
        await self.attach_remote_graph_call(
            request, node_key, graph_id, origin,
            idle_resource_releaser=idle_resource_releaser,
            pre_finish_finalizers=pre_finish_finalizers)

    async def attach_remote_graph_call(self, request, target_node, graph_id, origin=None, *,
                                      graph_call=None, user_meta=None, idle_resource_releaser=None,
                                      pre_finish_finalizers=()):
        if self.loop is None:
            self.loop = asyncio.get_running_loop()
            self._callback_loop[0] = self.loop
        self._ensure_callback_dispatcher()
        finalizers = tuple(pre_finish_finalizers)
        def setup(owner):
            context = self._context_view(owner)
            if self.route_cache is not None:
                context.register_pre_finish_finalizer(lambda: self.route_cache.cleanup_request(request))
            for callback in finalizers:
                context.register_pre_finish_finalizer(callback)
            if idle_resource_releaser is not None:
                context._native.register_idle_releaser(context._idle_callback(idle_resource_releaser))
        owner = await bridge_asyncio.call_native_owned(
            self._native.attach_remote_graph_call_async, native().NativeCompletionPort,
            request=request, node=target_node, graph_id=graph_id, graph_call=graph_call,
            user_meta=_encode_fields(self.boundary, request, dict(user_meta or {})),
            setup=setup if finalizers or idle_resource_releaser is not None or self.route_cache is not None else None)
        return self._context_view(owner)

    def routes_from(self, source):
        return tuple(SimpleNamespace(**route) for route in self._native.routes_from(source))

    async def close_graph_call(self, request):
        return await _await_native(self._native.close_graph_call(request))

    async def _retire(self, context):
        return await _await_native(self._native.retire_remote(context.request))

    def cancel_session(self, session_id, reason='user_cancel', *, cancel_id=None):
        requests = tuple(self._native.cancel_session(session_id, reason))
        future = self._native.wait_cancelled(requests)
        return _CancellationObservation(future, requests, cancel_id)

    async def close(self):
        binding = self._dispatcher_binding
        await bridge_asyncio.call_native(self._native.close_owned_async, native().NativeCompletionPort,
            dispatcher=binding.port if binding is not None else None,
            owner_loop=binding.loop if binding is not None else None)

    shutdown = close

    def _context_view(self, owner):
        # Native inspection may release the GIL. Keep creation of this opaque
        # Python view atomic across SDK loops without owning request state.
        with self._context_view_lock:
            context = self._context_views.get(owner.identity)
            if context is None:
                context = GraphCallContext._from_native(self, owner)
                self._context_views[owner.identity] = context
            return context

    @property
    def context_count(self):
        return self._native.context_count

    def context_for_request(self, request):
        owner = self._native.context_for_request(request)
        return self._context_view(owner) if owner is not None else None

    @property
    def _contexts(self):
        return {context.request: context for context in
                (self._context_view(owner) for owner in self._native.contexts())}

    @property
    def _context_flights(self):
        return {RequestKey(**entry['request']): entry['owner']
                for entry in self._native.initialization_flights()}


__all__ = ['Forward', 'GraphCallHandle', 'ForwardInvocation', 'current_forward_invocation', 'GraphCallContext', 'ControlFlowEngine', 'EngineGraphCall', 'ObjectBoundary']
