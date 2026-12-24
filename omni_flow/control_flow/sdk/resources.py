"""Python MM callbacks and session observers for native resource ownership."""
from __future__ import annotations
from omni_flow.utils.native_runtime import asyncio as bridge_asyncio

import asyncio
import contextlib
import contextvars
import inspect
import threading
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.utils.native_runtime.hook_adapters import is_default_hook
import weakref
from omni_flow.control_flow import _native


_DEFAULT_COORDINATOR = None
_DEFAULT_LOCK = threading.Lock()


def _coordinator():
    global _DEFAULT_COORDINATOR
    with _DEFAULT_LOCK:
        if _DEFAULT_COORDINATOR is None:
            _DEFAULT_COORDINATOR = native().SessionLeaseCoordinator()
        return _DEFAULT_COORDINATOR


async def _physical_wait(handle, future, *, stop_on_cancel=False, sdk=None):
    """Keep the native physical owner alive across repeated waiter cancellation."""
    if sdk is None:
        ready, result = bridge_asyncio.completed_result(future)
        if ready:
            if not result['ok']:
                handle.raise_error(result['error'])
            return None
    waiter = bridge_asyncio.wrap_future(future)
    cancellation = None
    while not waiter.done():
        try:
            if sdk is None:
                await asyncio.shield(waiter)
            else:
                ready = bridge_asyncio.wrap_future(sdk.ready())
                try:
                    await asyncio.wait((waiter, ready), return_when=asyncio.FIRST_COMPLETED)
                finally:
                    if not ready.done(): ready.cancel()
                command = sdk.pop()
                if command is not None:
                    await _drive_sdk_command(command)
        except asyncio.CancelledError as error:
            cancellation = error
            if stop_on_cancel:
                record = getattr(handle, 'set_exit_exception', None)
                if record is not None: record(error)
                handle.request_stop()
    result = waiter.result()
    if not result['ok']:
        handle.raise_error(result['error'])
    return cancellation


async def _drive_sdk_command(command):
    """Drive an opaque SDK coroutine on this exact task and Context.

    The native command permits one cancellation injection and retains physical
    ownership through repeated waiter cancellation. Driving the await iterator
    here preserves ContextVar mutations for the caller's following body.
    """
    scope = None
    try:
        if command.cancel_requested:
            raise asyncio.CancelledError
        if command.is_exit:
            awaitable = command.scope.__aexit__(*command.arguments)
        else:
            scope = command.factory(**command.kwargs)
            awaitable = scope.__aenter__()
        iterator = awaitable.__await__()
        value, failure = None, None
        while True:
            try:
                pending = iterator.throw(failure) if failure is not None else iterator.send(value)
            except StopIteration as result:
                command.complete(value=result.value, scope=scope)
                return
            value, failure = None, None
            while True:
                try:
                    if pending is None:
                        await asyncio.sleep(0)
                    else:
                        if getattr(pending, '_asyncio_future_blocking', False):
                            pending._asyncio_future_blocking = False
                        value = await asyncio.shield(pending)
                    break
                except asyncio.CancelledError as error:
                    if command.cancellation() or (pending is not None and pending.cancelled()):
                        failure = error
                        break
                    if pending is not None and pending.done():
                        try:
                            value = pending.result()
                        except BaseException as inner_error:
                            failure = inner_error
                        break
                except BaseException as error:
                    failure = error
                    break
    except BaseException as error:
        command.complete(error=error)


def _callbacks(role, request, param_names, ttl_ms, on_lease_lost, capture, loop, dispatcher):
    from omni_flow.utils.native_runtime.calls import invoke_memory_method, invoke_on_loop_in_context
    timeline = role._timeline
    epoch = timeline.capture_epoch if timeline.enabled() else None

    async def apply(action, raw_subscribers):
        kwargs = dict(action=action, session_id=request.session_id,
                      owner_id=request.gc_id, param_names=list(param_names),
                      subscribers=raw_subscribers, ttl_ms=ttl_ms)
        if timeline.enabled():
            with timeline.request_operation(request, f'mm_lifecycle/{action}', expected_epoch=epoch):
                return await invoke_memory_method(native(), role.memory_manager,
                    'session_global_params_lifecycle', kwargs=kwargs)
        return await invoke_memory_method(native(), role.memory_manager,
            'session_global_params_lifecycle', kwargs=kwargs)

    async def resolve(addresses):
        register = getattr(role, 'server_register', None)
        if register is None:
            return None
        mm_info = await invoke_memory_method(native(), register, 'batch_get_mm_info',
            ([(item['ip'], item['service_port']) for item in addresses],))
        return [None if not mm_info.get((item['ip'], item['service_port']), (None, None))[0]
                else dict(port=int(mm_info[(item['ip'], item['service_port'])][0]),
                          ipc_path=mm_info[(item['ip'], item['service_port'])][1])
                for item in addresses]

    async def notify():
        # Notification hooks own caller-loop Events/Futures even when their
        # body is synchronous; this local callback performs no framework IO.
        result = on_lease_lost()
        return await result if inspect.isawaitable(result) else result

    def invoke(action, raw_subscribers):
        return invoke_on_loop_in_context(capture, apply, (action, raw_subscribers))

    def lookup(raw_addresses):
        return invoke_on_loop_in_context(capture, resolve, (raw_addresses,))

    def lost():
        return invoke_on_loop_in_context(capture, notify)

    register = getattr(role, 'server_register', None)
    if not isinstance(register, native().NativeServiceRegistry):
        register = None
    return dict(apply=invoke, lookup=lookup,
                lost=lost if on_lease_lost is not None else None,
                registry=register, dispatcher=dispatcher.port)


def _managed_scope_callbacks(scope, capture, loop, dispatcher):
    """Opaque asyncio producer boundary; entry/cancel/drain ownership is native."""
    producer = native().ManagedLeaseScope()

    async def drive():
        producer.bind(asyncio.current_task(), loop)
        try:
            await scope.__aenter__()
            producer.entered(native().ManagedLeaseResult(True))
            try:
                await bridge_asyncio.wrap_future(producer.wait_exit())
                arguments = producer.exit_arguments()
            except BaseException as error:
                # Loop shutdown must still physically exit an entered SDK.
                arguments = (type(error), error, error.__traceback__)
            result = native().ManagedLeaseResult(await scope.__aexit__(*arguments))
        except BaseException as error:
            result = native().ManagedLeaseResult(error=error)
        finally:
            producer.clear()
        producer.complete(result)

    async def apply(action, _subscribers):
        if action == 'acquire':
            producer.retain_driver(capture.run(bridge_asyncio.submit_python, drive(), loop))
            await bridge_asyncio.wrap_future(producer.wait_acquired())
            return producer.acquired_result()
        if action == 'release': return await exit_scope(None, None, None)
        return True

    async def exit_scope(exc_type, exception, traceback):
        await bridge_asyncio.wrap_future(producer.request_exit(exc_type, exception, traceback))
        return producer.exit_result()

    return dict(apply=apply, managed_scope=True, cancel=producer.cancel, exit=exit_scope, dispatcher=dispatcher.port)


@contextlib.asynccontextmanager
async def session_global_params_lifecycle(
        role, *, request=None, session_id=None, owner_id=None, param_names,
        subscribers=None, downstream_role_addrs=None, ttl_ms=60_000,
        on_lease_lost=None):
    # Empty resources carry no ownership and require no valid legacy identity.
    if not param_names:
        yield
        return
    if request is None:
        request = RequestKey(str(session_id or ''), str(owner_id or ''))
    spec = dict(request=request, param_names=list(param_names),
                subscribers=[dict(item) for item in (subscribers or ())],
                downstream=[dict(role=name, ip=ip, service_port=int(port))
                            for name, ip, port in (downstream_role_addrs or ())],
                ttl_ms=ttl_ms, legacy_session_id=session_id, legacy_owner_id=owner_id)
    dispatcher = bridge_asyncio.CallbackDispatcher(asyncio.get_running_loop(),
        native().NativeDispatchPort, native().NativeCompletionPort)
    try:
        callbacks = _callbacks(role, request, param_names, ttl_ms, on_lease_lost,
                               contextvars.copy_context(), asyncio.get_running_loop(), dispatcher)
        handle = _coordinator().begin(spec, **callbacks)
    except BaseException:
        await dispatcher.close()
        raise
    try:
        cancellation = await _physical_wait(handle, handle.wait_acquired())
        if cancellation is not None:
            raise cancellation
        yield
    finally:
        try:
            cancellation = await _physical_wait(handle, handle.finish())
        finally:
            await dispatcher.close()
        if cancellation is not None:
            raise cancellation


@contextlib.asynccontextmanager
async def global_param_groups_lifecycle(role, *, request, resources,
                                       ttl_ms=60_000, on_lease_lost=None):
    capture = contextvars.copy_context()
    loop = asyncio.get_running_loop()
    lifecycle = getattr(role, '_session_global_params_lifecycle', None)
    managed_scope = (lifecycle is not None and
                     not is_default_hook(lifecycle, session_global_params_lifecycle))
    specs = [dict(request=request, param_names=list(names),
                  subscribers=[dict(item) for item in subscribers], ttl_ms=ttl_ms)
             for names, subscribers in resources]
    dispatcher = bridge_asyncio.CallbackDispatcher(loop,
        native().NativeDispatchPort, native().NativeCompletionPort)
    sdk = native().LeaseSdkMailbox() if managed_scope else None
    if sdk is not None:
        sdk.bind(asyncio.current_task(), loop)

    def prepare(raw_spec):
        spec = raw_spec
        if managed_scope:
            # The native group decides order, rollback and physical draining.
            # An injected async context manager is an opaque business SDK;
            # only invoking its awaitable belongs to the Python loop.
            scope = sdk.scope(lifecycle, dict(
                request=request, param_names=list(spec['param_names']),
                subscribers=list(spec['subscribers']), ttl_ms=spec['ttl_ms'],
                on_lease_lost=on_lease_lost))
            async def apply(action, _subscribers):
                try:
                    if action == 'acquire': await bridge_asyncio.wrap_future(scope.enter_async())
                    elif action == 'release': return await exit_scope(None, None, None)
                    return native().ManagedLeaseResult(True)
                except BaseException as error:
                    return native().ManagedLeaseResult(error=error)
            async def exit_scope(kind, error, traceback):
                try:
                    result = await bridge_asyncio.wrap_future(scope.exit_async(kind, error, traceback))
                    return native().ManagedLeaseResult(result)
                except BaseException as failure:
                    return native().ManagedLeaseResult(error=failure)
            return dict(apply=apply, managed_scope=True, dispatcher=dispatcher.port,
                        cancel=sdk.cancel_active, exit=exit_scope)
        # Different lease workers must not enter the same Context concurrently.
        return _callbacks(role, request, spec['param_names'], spec['ttl_ms'],
                          on_lease_lost, capture.copy(), loop, dispatcher)

    try:
        handle = _coordinator().begin_group(specs, prepare)
    except BaseException:
        if sdk is not None: sdk.clear()
        if dispatcher is not None: await dispatcher.close()
        raise
    body_error = None
    try:
        cancellation = await _physical_wait(handle, handle.wait_acquired(), stop_on_cancel=True, sdk=sdk)
        if cancellation is not None: raise cancellation
        yield
    except BaseException as error:
        body_error = error
        handle.set_exit_exception(error)
    finally:
        try:
            cancellation = await _physical_wait(handle, handle.finish(), stop_on_cancel=True, sdk=sdk)
        finally:
            if sdk is not None: sdk.clear()
            if dispatcher is not None: await dispatcher.close()
    if body_error is not None and not handle.exit_suppressed: raise body_error
    if cancellation is not None and not handle.exit_suppressed: raise cancellation


SessionJobLock = native().SessionJobLock


class SessionLockManager:
    def __init__(self):
        self._session_lock_manager = native().SessionLockManager()
        self.session_job_clear_period_sec = 600

    def get_session_lock(self, session_id, job_name="", cls=None, *, gc_id=None):
        return self._session_lock_manager.get_session_lock(
            str(session_id), str(job_name), cls,
            gc_id=None if gc_id is None else str(gc_id),
        )

    def get_request_lock(self, request_key, job_name="", cls=None):
        return self._session_lock_manager.get_request_lock(request_key, str(job_name), cls)

    def _start_session_job_cleaner(self):
        reference = weakref.ref(self)

        def cleanup_hook():
            owner = reference()
            if owner is not None:
                owner._cleanup_idle_gc_contexts()

        self._session_lock_manager.start_cleaner(float(self.session_job_clear_period_sec), cleanup_hook)

    def _stop_session_job_cleaner(self):
        self._session_lock_manager.stop_cleaner()

    def _cleanup_idle_gc_contexts(self):
        pass


# Request preload destinations are carried by the native graph's framework
# metadata. The same Data Flow request owns admission, cancellation and drain;
# no Python subscriber registry or separate ref-count ledger is installed.
__all__ = ['session_global_params_lifecycle', 'global_param_groups_lifecycle', 'SessionJobLock', 'SessionLockManager']
