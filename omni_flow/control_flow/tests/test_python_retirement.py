"""Physical Role finalizers remain owners until native shutdown joins them."""

import os
import pytest

from test_python_roles import BLOCK_OLD, run_python


@pytest.mark.skipif(not os.environ.get('OMNI_FLOW_V2_NATIVE_PYTHONPATH'), reason='requires real native MM resource binding')
@pytest.mark.parametrize('hook', ['_finalize_request_resources', '_before_terminal_resources'])
def test_role_shutdown_joins_remote_sdk_finalizer_before_releasing_admission(hook):
    run_python(BLOCK_OLD + f'hook={hook!r}\n' + '''
import asyncio, json
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.execution import ControlFlowEngine
from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.control_flow.sdk.role import RoleImpl
from omni_flow.control_flow.tests.native_request_harness import tensor_memory

async def main(memory):
    entered, release = asyncio.Event(), asyncio.Event()
    calls = []
    class Role(RoleImpl):
        pass
    async def cleanup(self, request_json, origin):
        calls.append((request_json, origin))
        entered.set()
        await asyncio.wait_for(release.wait(), 3)
        return await getattr(super(Role, self), hook)(request_json, origin)
    setattr(Role, hook, cleanup)

    plan = GraphParser('benchmark/control_flow/graph.py').compile()
    role = Role('worker', 'unused', _test_mode=True, memory_manager=memory)
    role.start()
    role._business_loop = asyncio.get_running_loop()
    engine = ControlFlowEngine(plan, graph_id='g', local_role='worker')
    role._engines = {'g': engine}
    role._configure_native_engine(engine, 'g')
    request = RequestKey('physical-retirement', 'one')
    await asyncio.wrap_future(role._admission.admit(request, 'g'))
    context = await engine.attach_remote_graph_call(request, 'worker.interface.constant', 'g')
    retiring = asyncio.create_task(engine._retire(context))
    await asyncio.wait_for(entered.wait(), 1)
    stopping = asyncio.create_task(role.stop_async())
    try:
        # A second retirement observer must join the real callback, rather
        # than interpret another observer's empty finalizer list as drain.
        try:
            await asyncio.wait_for(asyncio.shield(stopping), .1)
        except asyncio.TimeoutError:
            pass
        else:
            raise AssertionError('Role shutdown finished before its physical SDK finalizer')
        assert role._admission.retained_count == role._admission.active_session_count == 1
        assert engine._native.snapshot()['contexts'] == 1
        assert len(calls) == 1
    finally:
        release.set()
        await asyncio.wait_for(asyncio.gather(retiring, stopping), 3)
    assert role._admission.retained_count == role._admission.active_session_count == 0
    assert role._admission.active_request_count == 0
    assert role._resources.generation_count == role._resources.physical_count == 0
    assert engine._native.snapshot()['contexts'] == 0
    assert role._admission.status == 'stopped' and len(calls) == 1

with tensor_memory() as memory:
    asyncio.run(asyncio.wait_for(main(memory), 5))
''')


@pytest.mark.parametrize('field', ['callback', 'pre_cleanup'])
@pytest.mark.parametrize('kind', ['sync', 'sync_awaitable', 'async_generator', 'spoofed_instance'])
def test_native_role_boundary_rejects_non_coroutine_cleanup_before_install(field, kind):
    run_python(BLOCK_OLD + f'field={field!r}; kind={kind!r}\n' + '''
import asyncio
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.execution import ControlFlowEngine
calls=[]
def sync(*args): calls.append('sync')
def sync_awaitable(*args):
    calls.append('sync_awaitable')
    return async_callback(*args)
async def async_generator(*args):
    calls.append('async_generator')
    yield None
async def async_callback(*args): calls.append('async')
class SyncCallable:
    def __call__(self,*args): calls.append('sync callable')
spoofed_instance=SyncCallable()
spoofed_instance.__call__=async_callback
engine=ControlFlowEngine(GraphParser('benchmark/control_flow/graph.py').compile())
try:
    kwargs=dict(callback=async_callback,pre_cleanup=async_callback)
    kwargs[field]=globals()[kind]
    try:
        engine._native.set_role_boundary(native().RoleAdmission(1,-1,True),graph_id='g',**kwargs)
    except TypeError as error:
        assert f'role boundary {field} requires an async business hook' in str(error),error
    else:
        raise AssertionError('non-coroutine lifecycle was accepted')
    assert calls==[]
finally:
    engine.close()
''')


@pytest.mark.parametrize('hook', ['_before_terminal_resources', '_finalize_request_resources',
                                  '_perform_request_resource_release', '_release_request_inbound_media'])
@pytest.mark.parametrize('legacy', [False, True])
def test_role_rejects_sync_and_retired_paired_resource_overrides(hook, legacy):
    run_python(BLOCK_OLD + f'hook={hook!r}; legacy={legacy!r}\n' + '''
from omni_flow.control_flow.sdk.role import RoleImpl
class Parent(RoleImpl): pass
calls=[]
def sync(*args): calls.append('sync')
async def asynchronous(*args): calls.append('async')
setattr(Parent, hook + '_async' if legacy else hook, asynchronous if legacy else sync)
class Child(Parent): pass
for role in (object.__new__(Parent), object.__new__(Child)):
    try: RoleImpl._validate_async_resource_hooks(role)
    except TypeError as error:
        assert ('was removed' if legacy else 'requires an async business hook') in str(error),error
    else: raise AssertionError('inherited default silently bypassed actual override')
    assert calls==[]
''')


@pytest.mark.parametrize('failure', [False, True])
def test_native_inbound_cleanup_joins_actual_async_body_and_preserves_failure(failure):
    run_python(BLOCK_OLD + f'failure={failure!r}\n' + '''
import asyncio
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.role import NullMemoryManager
from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher, call_native
async def main():
    n=native()
    dispatch=CallbackDispatcher(asyncio.get_running_loop(),n.NativeDispatchPort,n.NativeCompletionPort)
    resources=n.RequestResourceCoordinator()
    active=n.ActiveCancelInterfaces('inline')
    entered,release=asyncio.Event(),asyncio.Event()
    calls=[]
    def sync(request): calls.append('sync')
    try:
        try:
            n.RoleLifecycle(NullMemoryManager(),resources,active,dispatch.port,inbound_override=sync)
        except TypeError as error:
            assert 'inbound resource release requires an async business hook' in str(error),error
        else: raise AssertionError('synchronous inbound cleanup accepted')
        async def cleanup(request):
            calls.append('entered'); entered.set()
            await release.wait()
            calls.append('finished')
            if failure: raise RuntimeError('inbound cleanup failed')
        owner=n.RoleLifecycle(NullMemoryManager(),resources,active,dispatch.port,inbound_override=cleanup)
        pending=asyncio.create_task(call_native(owner.release_request_async,n.NativeCompletionPort,
                                               request=RequestKey('inbound','one')))
        await asyncio.wait_for(entered.wait(),2)
        assert not pending.done() and calls==['entered']
        release.set()
        try: await asyncio.wait_for(pending,2)
        except RuntimeError as error:
            assert failure and 'inbound cleanup failed' in str(error),error
        else: assert not failure
        assert calls==['entered','finished']
    finally:
        release.set()
        await dispatch.close()
asyncio.run(main())
''')


@pytest.mark.parametrize('failure', [None, 'cleanup', 'finish'])
def test_role_boundary_without_resource_coordinator_joins_cleanup_before_retirement(failure):
    run_python(BLOCK_OLD + f'failure={failure!r}\n' + '''
import asyncio
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.execution import ControlFlowEngine
from omni_flow.control_flow.sdk.protocol import RequestKey
async def main():
    entered,release=asyncio.Event(),asyncio.Event()
    calls=[]
    async def business(inputs): return {'value':1}
    async def cleanup(request,origin):
        assert origin
        calls.append('cleanup');entered.set();await release.wait()
        if failure == 'cleanup': raise RuntimeError('cleanup refused retirement')
    async def finish(request):
        calls.append('finish')
        if failure == 'finish': raise RuntimeError('finalizer refused retirement')
    engine=ControlFlowEngine(GraphParser('benchmark/control_flow/graph.py').compile(),
                             {'worker.interface.constant':business},graph_id='g')
    admission=native().RoleAdmission(1,-1,True)
    engine._native.set_role_boundary(admission,finish,'g',pre_cleanup=cleanup)
    try:
        handle=await engine.start_graph_call(RequestKey('resource-free','one'),'run',{'request':1})
        draining=asyncio.create_task(handle.drain())
        await asyncio.wait_for(entered.wait(),2)
        assert not draining.done() and calls==['cleanup']
        assert admission.retained_count==1
        release.set()
        try: await asyncio.wait_for(draining,2)
        except RuntimeError as error:
            assert failure and 'refused retirement' in str(error),error
        else: assert not failure
        assert calls==(['cleanup'] if failure == 'cleanup' else ['cleanup','finish'])
        assert admission.retained_count==int(bool(failure))
    finally:
        release.set()
        try: await engine.close()
        except RuntimeError as error:
            assert failure and 'refused retirement' in str(error),error
asyncio.run(main())
''')


@pytest.mark.parametrize('field', ['callback', 'pre_cleanup'])
def test_role_boundary_rejects_callback_changed_to_sync_after_binding(field):
    run_python(BLOCK_OLD + f'field={field!r}\n' + '''
import asyncio
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.execution import ControlFlowEngine
from omni_flow.control_flow.sdk.protocol import RequestKey
async def main():
    calls=[]
    class Hook:
        async def __call__(self,*args): calls.append('original')
    hook=Hook()
    async def finish(*args): pass
    async def business(inputs): return {'value':1}
    engine=ControlFlowEngine(GraphParser('benchmark/control_flow/graph.py').compile(),
                             {'worker.interface.constant':business},graph_id='g')
    admission=native().RoleAdmission(1,-1,True)
    callbacks=dict(callback=finish,pre_cleanup=finish)
    callbacks[field]=hook
    engine._native.set_role_boundary(admission,graph_id='g',**callbacks)
    def sync(self,*args): calls.append('unsafe synchronous body')
    Hook.__call__=sync
    try:
        handle=await engine.start_graph_call(RequestKey('mutable-cleanup','one'),'run',{'request':1})
        try: await handle.drain()
        except RuntimeError as error:
            assert 'requires an async business hook' in str(error),error
        else: raise AssertionError('mutated synchronous callback was accepted')
        assert calls==[],calls
        assert admission.retained_count==1
    finally:
        try: await engine.close()
        except RuntimeError as error:
            assert 'requires an async business hook' in str(error),error
asyncio.run(main())
''')


def test_native_inbound_cleanup_rejects_mutated_sync_callable_before_body():
    run_python(BLOCK_OLD + '''
import asyncio
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.role import NullMemoryManager
from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher, call_native
async def main():
    n=native(); calls=[]
    dispatch=CallbackDispatcher(asyncio.get_running_loop(),n.NativeDispatchPort,n.NativeCompletionPort)
    class Hook:
        async def __call__(self,request): calls.append('original')
    owner=n.RoleLifecycle(NullMemoryManager(),n.RequestResourceCoordinator(),
        n.ActiveCancelInterfaces('inline'),dispatch.port,inbound_override=Hook())
    def sync(self,request): calls.append('unsafe synchronous body')
    Hook.__call__=sync
    try:
        try:
            await call_native(owner.release_request_async,n.NativeCompletionPort,
                              request=RequestKey('mutable-inbound','one'))
        except TypeError as error:
            assert 'requires an async business hook' in str(error),error
        else: raise AssertionError('mutated synchronous callback was accepted')
        assert calls==[],calls
    finally: await dispatch.close()
asyncio.run(main())
''')


def test_native_role_close_revalidates_actual_business_shutdown_callable_before_body():
    run_python(BLOCK_OLD + r'''
import asyncio
from omni_flow.control_flow import native
from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher
async def main():
    n=native();calls=[];events=[]
    dispatcher=CallbackDispatcher(asyncio.get_running_loop(),n.NativeDispatchPort,n.NativeCompletionPort)
    shutdown=n.RoleShutdown();admission=n.RoleAdmission(1);admission.open()
    class Hook:
        async def __call__(self): events.append('business physical')
    plan=n.RoleClosePlan(shutdown,admission,n.RequestResourceCoordinator(),Hook(),dispatcher,
                         lambda:events.append('host finished'))
    async def completed(): pass
    def sync(self):
        calls.append('unsafe synchronous body')
        return completed()
    Hook.__call__=sync
    try:
        failure=None
        try: await asyncio.wrap_future(shutdown.run(plan))
        except RuntimeError as error: failure=error
        assert calls==[],calls
        assert failure is not None and 'resource callback must be async' in str(failure),failure
        assert events==[] and shutdown.status=='failed',(events,shutdown.status)
    finally:
        async def repaired(self): events.append('business physical')
        Hook.__call__=repaired
        if shutdown.status=='failed':
            await asyncio.wait_for(asyncio.wrap_future(shutdown.run(plan)),2)
            assert events==['business physical','host finished'],events
            assert shutdown.status=='stopped'
        await dispatcher.close()
asyncio.run(asyncio.wait_for(main(),5))
''')


def test_native_role_close_keeps_cancel_dispatcher_alive_for_accepted_business_super():
    run_python(BLOCK_OLD + r'''
import asyncio
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.role_lifecycle import bind_cancel_hook
from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher,join_owned
async def main():
    n=native();loop=asyncio.get_running_loop();events=[];entered=asyncio.Event();release=asyncio.Event()
    callback=CallbackDispatcher(loop,n.NativeDispatchPort,n.NativeCompletionPort)
    closing_dispatcher=CallbackDispatcher(loop,n.NativeDispatchPort,n.NativeCompletionPort)
    admission=n.RoleAdmission(1);admission.open();owner=n.RoleShutdown()
    active=n.ActiveCancelInterfaces('worker')
    cancel=n.CancelCoordinator('worker','127.0.0.1',0,admission,None,None,callback.port,active_interfaces=active)
    async def fence(request,reason): pass
    cancel.configure_local(n.RoleLeaseBoundary(),fence_callback=fence)
    class Business:
        async def cancel_run(self,ctx): events.append('business cleanup')
    cancel.register_python_hook('run',bind_cancel_hook(Business(),'run'),n.CancelHookFlights())
    async def override(ctx):
        entered.set()
        try: await release.wait()
        except asyncio.CancelledError: events.append('premature port cancel')
        return await join_owned(asyncio.wrap_future(cancel.invoke_registered_hook(ctx)))
    cancel.register_business_override(override)
    async def backend(): events.append('backend')
    plan=n.RoleClosePlan(owner,admission,n.RequestResourceCoordinator(),backend,closing_dispatcher,
        lambda:events.append('finish'),cancel=cancel,cancel_dispatcher=callback)
    operation=asyncio.wrap_future(cancel.endpoint(dict(session_id='resident',gc_id='g',
        cancel_id='super',reason='stop',timeout_s=2.,wait=True),'run'))
    stopping=None
    try:
        await asyncio.wait_for(entered.wait(),1)
        stopping=asyncio.wrap_future(owner.run(plan));await asyncio.sleep(.05)
        assert not stopping.done() and events==[],events
        release.set();ack=await asyncio.wait_for(operation,1)
        assert ack['success'],ack
        await asyncio.wait_for(stopping,1)
        assert events==['business cleanup','backend','finish'],events
    finally:
        release.set();await asyncio.gather(operation,return_exceptions=True)
        if stopping is not None: await asyncio.gather(stopping,return_exceptions=True)
        await callback.close();await closing_dispatcher.close()
asyncio.run(asyncio.wait_for(main(),5))
''')
