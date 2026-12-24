"""Physical MM callbacks stay owned by native generation release flights."""
from test_python_roles import BLOCK_OLD, run_python

BOOT = '''
import asyncio
from omni_flow.control_flow._native import RequestResourceCoordinator
from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.control_flow import native
from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher, call_native
async def noop(*args): return True
def coordinator(release,preloads=noop,capacity=noop):
    binding=CallbackDispatcher(asyncio.get_running_loop(),native().NativeDispatchPort,native().NativeCompletionPort)
    owner=RequestResourceCoordinator()
    owner.set_async_callbacks(binding.port,release,preloads,capacity)
    return owner,binding
'''


def test_native_resource_hold_media_order_idle_terminal_join_and_generation_lifetime():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    order=[]
    async def release(request,generation): order.append(('mm',generation))
    async def preloads(request,generation): order.append(('preload',generation)); return True
    async def capacity(request,generation): order.append(('capacity',generation))
    manager,binding=coordinator(release,preloads,capacity)
    request=RequestKey('session','gc')
    gate=manager.start_generation(request)
    class Media:
        async def release(self): order.append(('media',gate.generation))
    hold=manager.acquire_hold(request,Media().release,dispatcher=binding.port)
    idle=gate.idle_release()
    assert not idle.done() and manager.hold_count(request)==1 and manager.physical_count==0
    await call_native(hold.release_async,native().NativeCompletionPort)
    await call_native(hold.release_async,native().NativeCompletionPort)
    await asyncio.wrap_future(idle)
    assert order==[('media',gate.generation),('mm',gate.generation),('capacity',gate.generation)]
    await asyncio.wrap_future(gate.terminal_release())
    assert order[-1]==('preload',gate.generation) and manager.generation_count==0
    await asyncio.wrap_future(gate.terminal_release())
    assert len(order)==4
    try: gate.idle_release()
    except RuntimeError: pass
    else: raise AssertionError('old generation published a new allocation release')
    manager.close();await binding.close()
asyncio.run(main())
''')


def test_native_resource_session_barrier_retries_failure_and_quarantine_preserves_mm():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    calls=[]
    async def release(request,generation):
        calls.append(generation)
        if len(calls)==1: raise ValueError('retry physical MM')
    manager,binding=coordinator(release)
    gate=manager.start_generation(RequestKey('session','gc'))
    try: await asyncio.wrap_future(gate.idle_release())
    except RuntimeError as error: assert 'retry physical MM' in str(error)
    else: raise AssertionError('physical failure swallowed')
    await asyncio.wrap_future(manager.wait_session_releases('session'))
    assert calls==[gate.generation,gate.generation]
    await asyncio.wrap_future(gate.terminal_release())
    manager.close();await binding.close()
    calls=[]
    quarantined,quarantine_binding=coordinator(release)
    request=RequestKey('session','unsafe');gate=quarantined.start_generation(request)
    gate.quarantine('reader still active')
    try: await asyncio.wrap_future(gate.terminal_release())
    except RuntimeError as error: assert 'reader still active' in str(error)
    else: raise AssertionError('quarantine release succeeded')
    assert calls==[]
    try: quarantined.acquire_hold(request)
    except RuntimeError: pass
    else: raise AssertionError('quarantine permitted acquisition')
    await quarantine_binding.close()
asyncio.run(main())
''')


def test_shutdown_resource_barrier_waits_for_cancelled_observers_across_sessions():
    run_python(BLOCK_OLD + BOOT + '''
import threading
async def main():
    entered=asyncio.Event(); release_allowed=asyncio.Event(); calls=[]
    async def release(request,generation):
        entered.set()
        await asyncio.wait_for(release_allowed.wait(),2)
        calls.append(generation)
    manager,binding=coordinator(release)
    gates=[manager.start_generation(RequestKey(session,'g')) for session in ('one','two')]
    observers=[asyncio.wrap_future(gate.idle_release()) for gate in gates]
    await asyncio.wait_for(entered.wait(),1)
    for observer in observers: observer.cancel()
    barrier=asyncio.wrap_future(manager.wait_all_releases())
    await asyncio.sleep(.01)
    assert not barrier.done()
    release_allowed.set()
    await asyncio.wait_for(barrier,2)
    assert len(calls)==2 and manager.physical_count==manager.session_flight_count==0
    await asyncio.gather(*(asyncio.wrap_future(gate.terminal_release()) for gate in gates))
    manager.close();await binding.close()
asyncio.run(main())
''')


def test_c32_async_resource_callbacks_share_dispatch_without_waiting_on_release_workers():
    run_python(BLOCK_OLD + BOOT + '''
from omni_flow.control_flow import native
from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher
async def main():
    loop=asyncio.get_running_loop()
    dispatcher=CallbackDispatcher(loop,native().NativeDispatchPort,native().NativeCompletionPort)
    manager=RequestResourceCoordinator()
    entered=set();allow=asyncio.Event();all_entered=asyncio.Event();order=[]
    async def release(request,generation):
        entered.add(generation)
        if len(entered)==32: all_entered.set()
        await allow.wait()
        order.append(('request',generation))
    async def preloads(request,generation):
        assert ('request',generation) in order
        order.append(('preload',generation));return True
    async def capacity(request,generation):
        assert ('request',generation) in order
        order.append(('capacity',generation))
    manager.set_async_callbacks(dispatcher.port,release,preloads,capacity)
    gates=[manager.start_generation(RequestKey(str(index),'gc')) for index in range(32)]
    observers=[asyncio.wrap_future(gate.idle_release()) for gate in gates]
    await asyncio.wait_for(all_entered.wait(),3)
    for observer in observers: observer.cancel()
    assert manager.physical_count==32
    barrier=asyncio.wrap_future(manager.wait_all_releases())
    await asyncio.sleep(0)
    assert not barrier.done()
    try: manager.close()
    except RuntimeError: pass
    else: raise AssertionError('closed active physical owners')
    allow.set();await asyncio.wait_for(barrier,3)
    await asyncio.gather(*(asyncio.wrap_future(gate.terminal_release()) for gate in gates))
    assert len(order)==96 and manager.generation_count==manager.physical_count==0
    manager.close();await dispatcher.close()
asyncio.run(main())
''')


def test_dispatcher_close_joins_accepted_body_even_when_its_cancel_hook_raises():
    run_python(BLOCK_OLD + BOOT + '''
from omni_flow.control_flow import native
from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher
async def main():
    loop=asyncio.get_running_loop()
    binding=CallbackDispatcher(loop,native().NativeDispatchPort,native().NativeCompletionPort)
    entered=asyncio.Event()
    class Body(asyncio.Future):
        def cancel(self,*args,**kwargs):
            raise ValueError('cancel hook failed')
    body=Body()
    async def release(*args):
        entered.set()
        return await body
    async def unused(*args): return True
    manager=RequestResourceCoordinator()
    manager.set_async_callbacks(binding.port,release,unused,unused)
    gate=manager.start_generation(RequestKey('close-error','accepted'))
    physical=gate.idle_release()
    await entered.wait()
    closing=asyncio.create_task(binding.close())
    await asyncio.sleep(.01)
    assert not closing.done(), 'cancel error bypassed the accepted body lifetime'
    assert not physical.done()
    body.set_result(None)
    try:
        await asyncio.wait_for(closing,2)
    except (ValueError, RuntimeError) as error:
        assert 'cancel hook failed' in str(error)
    else:
        raise AssertionError('cancel hook failure was lost')
    # The next resource phase correctly rejects the already closed dispatcher.
    try: await asyncio.wait_for(asyncio.wrap_future(physical),2)
    except RuntimeError: pass
    else: raise AssertionError('closed dispatcher accepted a new phase')
    # A known callback failure retains the generation for an explicit retry.
    recovered=CallbackDispatcher(loop,native().NativeDispatchPort,native().NativeCompletionPort)
    manager.set_async_callbacks(recovered.port,unused,unused,unused)
    await asyncio.wait_for(asyncio.wrap_future(gate.terminal_release()),2)
    manager.close()
    await recovered.close()
asyncio.run(main())
''')


def test_media_scope_rejects_python_resource_callbacks_before_execution():
    run_python(BLOCK_OLD + BOOT + """
calls=[]
class Store:
    def new_scope_id(self,*args): calls.append('create')
    async def stage_tree(self,*args): calls.append('stage')
    async def release_scope(self,*args): calls.append('release')
try: native().RoleMediaScopes(Store())
except TypeError as error: assert 'native_scope_service' in str(error),error
else: raise AssertionError('Python MM callbacks were admitted as a native media provider')
assert not calls
""")


def test_media_scope_rejects_an_untyped_startup_capability():
    run_python(BLOCK_OLD + BOOT + """
class Store:
    def native_scope_service(self): return object()
try: native().RoleMediaScopes(Store())
except TypeError: pass
else: raise AssertionError('untyped capability was accepted')
""")


def test_resource_owner_requires_explicit_async_binding_and_rejects_sync_callback():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    owner=RequestResourceCoordinator()
    gate=owner.start_generation(RequestKey('missing-binding','call'))
    try:
        await asyncio.wait_for(asyncio.wrap_future(gate.idle_release()),3)
    except RuntimeError as error:
        assert 'requires native lifecycle or async callbacks' in str(error)
    else: raise AssertionError('unbound release silently succeeded')
    binding=CallbackDispatcher(asyncio.get_running_loop(),native().NativeDispatchPort,native().NativeCompletionPort)
    owner.set_async_callbacks(binding.port,noop,noop,noop)
    await asyncio.wait_for(asyncio.wrap_future(gate.terminal_release()),3)
    owner.close()
    owner=RequestResourceCoordinator()
    try:
        owner.set_async_callbacks(binding.port,lambda *args: None,noop,noop)
    except TypeError as error:
        assert 'must be async' in str(error)
    else: raise AssertionError('sync callback accepted by async resource contract')
    owner.close();await binding.close()
asyncio.run(main())
''')


def test_resource_release_rejects_mutated_sync_callable_without_running_body():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    calls=[]
    class Hook:
        async def __call__(self,*args): calls.append('original')
    hook=Hook()
    owner=RequestResourceCoordinator()
    binding=CallbackDispatcher(asyncio.get_running_loop(),native().NativeDispatchPort,native().NativeCompletionPort)
    owner.set_async_callbacks(binding.port,hook,noop,noop)
    gate=owner.start_generation(RequestKey('mutable-release','call'))
    def sync(self,*args): calls.append('unsafe synchronous body')
    Hook.__call__=sync
    try:
        try: await asyncio.wait_for(asyncio.wrap_future(gate.idle_release()),3)
        except (TypeError,RuntimeError) as error:
            assert 'resource callback must be async' in str(error),error
        else: raise AssertionError('synchronous replacement executed')
        assert calls==[],calls
        # Failed cleanup must be retryable using the same physical generation.
        owner.set_async_callbacks(binding.port,noop,noop,noop)
        await asyncio.wait_for(asyncio.wrap_future(gate.terminal_release()),3)
        assert owner.generation_count==owner.physical_count==0
    finally:
        owner.close();await binding.close()
asyncio.run(main())
''')
