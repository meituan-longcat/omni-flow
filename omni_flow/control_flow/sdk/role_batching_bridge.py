"""Dynamic and continuous batching forward builders for RoleImpl."""
from __future__ import annotations

import asyncio
from collections.abc import Mapping
import inspect

from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.batching import (
    ContinueBatchingManager,
    DynamicBatchAdmission,
    DynamicBatchingManager,
    _role_batch_callback,
)
from omni_flow.utils.native_runtime.callbacks import close_async_iterator


def native_batch_resources(role, interface):
    factory = getattr(role.memory_manager, 'native_batch_resources', None)
    if factory is None:
        from omni_flow.control_flow.sdk.role import NullMemoryManager
        if isinstance(role.memory_manager, NullMemoryManager):
            return None
        raise TypeError('dynamic batching requires native batch resource bindings')
    binding = factory()
    if binding is None:
        return None
    loop = getattr(role.http_server, 'worker_loop', None) or role._business_loop
    if loop is None:
        loop = asyncio.get_running_loop()
    dispatcher = role._ensure_role_dispatcher(loop)
    return (*binding, role._resources, dispatcher.port, interface)


def get_batching_manager(role, interface, method):
    with role._batching_managers_lock:
        manager = role._batching_managers.get(interface)
        if manager is None:
            spec = role._batching_specs.get(interface)
            if spec is None:
                spec = native().role_batch_settings(interface, role.config)
            raw_dyn = (
                (role.config.get('dynamic_batching') or {}).get(interface)
                if isinstance(role.config, Mapping)
                else None
            )
            dispatch_idle = bool(
                spec.get('dispatch_immediately_when_idle', False)
                or (isinstance(raw_dyn, Mapping) and raw_dyn.get('dispatch_immediately_when_idle', False))
            )
            if isinstance(method, native().RustImplementation):
                manager = DynamicBatchingManager(
                    f'{role.name}.{interface}', method,
                    spec['max_batch_size'], spec['max_wait_ms'], spec['max_concurrent_batches'],
                    loop=getattr(role.http_server, 'worker_loop', None),
                    dispatch_immediately_when_idle=dispatch_idle)
            else:
                native_resources = role._native_batch_resources(interface)
                manager = DynamicBatchingManager(
                    f'{role.name}.{interface}', _role_batch_callback(method),
                    spec['max_batch_size'], spec['max_wait_ms'], spec['max_concurrent_batches'],
                    loop=getattr(role.http_server, 'worker_loop', None),
                    native_resources=native_resources,
                    batch_request_arg=len(inspect.signature(method).parameters) >= 2,
                    dispatch_immediately_when_idle=dispatch_idle)
            role._shutdown.register_batch(manager._native)
            role._batching_managers[interface] = manager
        return manager


def make_batched_forward(role, spec, method):
    interface = spec['interface_name'] if isinstance(spec, Mapping) else spec
    if isinstance(spec, Mapping):
        role._batching_specs[interface] = spec
    manager = role._get_batching_manager(interface, method)

    async def batched(meta, input_params):
        input_params, lease = await role._localize_media_inputs(input_params)
        try:
            prepare = getattr(role, '_prepare_dynamic_batch', None)
            if callable(prepare):
                from omni_flow.utils.native_runtime.calls import invoke_paired_async
                admission = await invoke_paired_async(native(), role,
                    '_prepare_dynamic_batch', (interface, meta, input_params))
                if admission is not None:
                    if not isinstance(admission, DynamicBatchAdmission):
                        raise TypeError('_prepare_dynamic_batch must return DynamicBatchAdmission or None')
                    if admission.completed:
                        return admission.result
                    input_params = admission.input_params
            lease = role._acquire_request_resource_hold(meta.request_key, lease)
            role._timeline.mark('dynamic_batch_enqueue_begin')
            submission = manager.enqueue_request(meta.request_key, meta, input_params,
                                                 asyncio.get_running_loop(), input_lease=lease)
            lease = None
            role._timeline.mark('dynamic_batch_enqueue_end')
        finally:
            if lease is not None:
                await role._release_media_lease_async(lease)
        try:
            result = await submission
            role._timeline.mark('dynamic_batch_result_available')
            return result
        except asyncio.CancelledError:
            manager.cancel_request(meta.request_key)
            raise
    if isinstance(spec, Mapping):
        return batched, True

    async def payload_forward(payload):
        return await batched(role._request_meta_from_invocation(), role._wrap_legacy_inputs(payload))
    return payload_forward


def get_continue_batching_manager(role, interface, method):
    with role._batching_managers_lock:
        manager = role._continue_batching_managers.get(interface)
        if manager is not None:
            return manager

        async def forward_one(request, meta, inputs):
            value = await role._call_forward(method, meta, inputs)
            if hasattr(value, '__aiter__'):
                iterator = value.__aiter__()
                try:
                    async for frame in iterator:
                        yield frame
                finally:
                    await close_async_iterator(iterator, native=native())
            elif inspect.isgenerator(value):
                async for frame in role._sync_forward_frames(value):
                    yield frame
            elif value is not None:
                yield value
        manager = ContinueBatchingManager(forward_one)
        role._shutdown.register_batch(manager._native)
        role._continue_batching_managers[interface] = manager
        return manager


def make_continue_batched_forward(role, spec, method):
    if not isinstance(spec, Mapping):
        async def payload_forward(payload):
            meta = role._request_meta_from_invocation()
            manager = role._get_continue_batching_manager(spec, method)
            inputs, lease = await role._localize_media_inputs(role._wrap_legacy_inputs(payload))
            iterator = manager.iterate(meta.request_key, meta, inputs).__aiter__()
            try:
                async for frame in iterator:
                    yield frame
            except asyncio.CancelledError:
                manager.cancel_request(meta.request_key)
                raise
            finally:
                try:
                    await close_async_iterator(iterator, native=native())
                finally:
                    try:
                        manager.forget_request(meta.request_key)
                    finally:
                        if lease is not None:
                            await role._release_media_lease_async(lease)
        return payload_forward
    interface = spec['interface_name']
    manager = role._continue_batching_managers.get(interface)
    if manager is None:
        manager = ContinueBatchingManager(None)
        role._continue_batching_managers[interface] = manager

    def continued(meta, input_params):
        request = meta.request_key
        manager._native.check(request)
        try:
            value = method(meta, input_params)
        except BaseException:
            manager.forget_request(request)
            raise

        def source(result):
            if hasattr(result, '__aiter__'):
                async def asynchronous():
                    iterator = result.__aiter__()
                    try:
                        async for frame in iterator:
                            manager._native.check(request)
                            yield frame
                    except asyncio.CancelledError:
                        manager.cancel_request(request)
                        raise
                    finally:
                        try:
                            await close_async_iterator(iterator, native=native())
                        finally:
                            manager.forget_request(request)
                return asynchronous()

            def synchronous():
                try:
                    if inspect.isgenerator(result):
                        try:
                            for frame in result:
                                manager._native.check(request)
                                yield frame
                        finally:
                            result.close()
                    elif result is not None:
                        manager._native.check(request)
                        yield result
                finally:
                    manager.forget_request(request)
            return synchronous()
        if inspect.isawaitable(value):
            async def awaited():
                try:
                    return source(await value)
                except BaseException:
                    manager.forget_request(request)
                    raise
            return awaited()
        return source(value)
    return continued, True


__all__ = [
    "native_batch_resources",
    "get_batching_manager",
    "make_batched_forward",
    "get_continue_batching_manager",
    "make_continue_batched_forward",
]
