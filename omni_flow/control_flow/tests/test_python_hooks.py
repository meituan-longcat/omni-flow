"""Cancellation callbacks and physical hook windows use native shared state."""
from test_python_roles import BLOCK_OLD, run_python
import pytest

BOOT = '''
import asyncio, json, threading
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.control_flow.sdk.role_lifecycle import CancelHookInvoker, HookOutcome, InterfaceCancelContext, bind_cancel_hook
request=RequestKey('session','gc')
context=InterfaceCancelContext(request,'cancel','stop','worker','run')
'''


def test_native_hook_flight_cross_loop_waiter_cancellation_preserves_one_hook():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    calls=[]; started=asyncio.Event(); release=asyncio.Event(); results=[]
    class Business:
        async def cancel_run(self, ctx):
            calls.append(ctx); started.set(); await release.wait()
    invoker=CancelHookInvoker(); hook=bind_cancel_hook(Business(),'run')
    owner=asyncio.create_task(invoker.invoke(hook,context))
    await started.wait()
    peer=asyncio.create_task(invoker.invoke(hook,context))
    await asyncio.sleep(0); peer.cancel()
    try: await peer
    except asyncio.CancelledError: pass
    else: raise AssertionError('waiter did not cancel')
    ready=threading.Event()
    def another_loop():
        async def wait():
            ready.set(); results.append(await invoker.invoke(hook,context))
        asyncio.run(wait())
    thread=threading.Thread(target=another_loop); thread.start()
    await asyncio.to_thread(ready.wait)
    release.set(); assert (await owner).outcome is HookOutcome.SUCCEEDED
    await asyncio.to_thread(thread.join)
    assert len(calls)==1 and len(results)==1 and results[0].outcome is HookOutcome.SUCCEEDED
    assert (await invoker.invoke(hook,context)).outcome is HookOutcome.SUCCEEDED
    assert len(calls)==1 and invoker._flights.running_count==0
asyncio.run(main())
''')


def test_native_hook_owner_cancellation_settles_peers_without_caching_failure():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    calls=[]; entered=asyncio.Event(); release=asyncio.Event()
    class Business:
        async def cancel_run(self, ctx):
            calls.append(ctx); entered.set(); await release.wait()
    invoker=CancelHookInvoker();hook=bind_cancel_hook(Business(),'run')
    owner=asyncio.create_task(invoker.invoke(hook,context));await entered.wait()
    peer=asyncio.create_task(invoker.invoke(hook,context));await asyncio.sleep(0)
    owner.cancel()
    try: await owner
    except asyncio.CancelledError: pass
    else: raise AssertionError('owner did not cancel')
    result=await asyncio.wait_for(peer,1)
    assert result.outcome is HookOutcome.FAILED and result.detail=='cancel hook invocation cancelled'
    assert invoker._flights.running_count==0 and invoker._flights.completed_count==0
    release.set();assert (await invoker.invoke(hook,context)).outcome is HookOutcome.SUCCEEDED
    assert len(calls)==2
asyncio.run(main())
''')


def test_native_active_hook_window_aggregates_members_and_drains_after_last_exit():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    active=native().ActiveCancelInterfaces('worker')
    one=(active.enter(request,'run',True,'one','a',0))
    two=(active.enter(request,'run',True,'two','a',2))
    assert one['first'] and not two['first'] and active.member_count==2
    base={'request':(request),'cancel_id':'c','reason':'stop',
          'role':'ignored','interface_name':'run'}
    snapshot=(active.context((base)))
    assert type(snapshot['request']) is RequestKey and snapshot['request'] == request
    assert snapshot['role']=='worker' and snapshot['node_keys']==['one','two']
    assert snapshot['activation_ids']==['a'] and snapshot['dp_indices']==[0,2]
    cancelled=asyncio.wrap_future(active.wait_done(request,'run'))
    waiter=asyncio.wrap_future(active.wait_done(request,'run'))
    cancelled.cancel();active.leave(request,'run',one['token'])
    assert not waiter.done() and active.active_count==1
    active.leave(request,'run',two['token'])
    assert (await asyncio.wait_for(waiter,1)) is None
    assert active.member_count==0 and active.active_count==0
    fenced=(active.enter(request,'run',True,locally_cancelled=True))
    assert fenced['token'] is None and fenced['cancelled'] and active.active_count==0
    active.mark_cancelled(request)
    marked=(active.enter(request,'run',True))
    assert marked['cancelled'] and marked['token'] is None and active.member_count==0
    try: active.enter(request.to_json(), 'run', True)
    except TypeError: pass
    else: raise AssertionError('JSON request admitted into typed native hook window')
    assert active.active_count == active.member_count == 0
asyncio.run(main())
''')


def test_native_cancel_coordinator_local_selection_errors_and_event_deadline():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    loop=asyncio.get_running_loop();admission=native().RoleAdmission(4);admission.open()
    grant=(await asyncio.wrap_future(admission.admit(request,'graph')))
    calls=[];closed=asyncio.Event();entered=asyncio.Event();release=asyncio.Event();cancelled=[]
    async def hook(raw):
        raise AssertionError('undiscovered hook invoked')
    async def local(raw):
        spec=(raw);calls.append(spec)
        if spec['reason']=='stall':
            entered.set()
            try: await release.wait()
            except asyncio.CancelledError:
                cancelled.append(spec['cancel_id']);raise
            finally: closed.set()
    from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher
    dispatcher=CallbackDispatcher(loop,native().NativeDispatchPort,native().NativeCompletionPort)
    coordinator=native().CancelCoordinator('worker','127.0.0.1',123,admission,
        hook,
        local,dispatcher.port)
    spec={'session_id':'session','gc_id':'gc','cancel_id':'c','reason':'stop','timeout_s':1.,'wait':False}
    result=(await asyncio.wrap_future(coordinator.cancel((spec))))
    assert result['state']=='accepted' and result['target_gc_ids']==['gc'] and result['expected_instances']==[]
    from omni_flow.control_flow.sdk.role_lifecycle import CancelReceiptState
    assert CancelReceiptState(result['state']) is CancelReceiptState.ACCEPTED
    assert calls[0]['wait'] is False
    invalid=dict(spec,timeout_s=0)
    try: await asyncio.wrap_future(coordinator.cancel((invalid)))
    except ValueError as exc: assert str(exc)=='timeout_s must be positive'
    else: raise AssertionError('invalid timeout accepted')
    stalled=dict(spec,reason='stall',timeout_s=.01,wait=True)
    try: await asyncio.wrap_future(coordinator.cancel((stalled)))
    except TimeoutError: pass
    else: raise AssertionError('deadline did not expire')
    # A deadline ends observation; the accepted cancellation still owns its
    # physical callback. Only the callback's actual completion can retire it.
    assert entered.is_set() and not closed.is_set() and not cancelled
    release.set();await asyncio.wait_for(closed.wait(),1)
    entered.clear();closed.clear();release.clear()
    observer=asyncio.wrap_future(coordinator.cancel((dict(stalled,cancel_id='observer',timeout_s=10))))
    await asyncio.wait_for(entered.wait(),1);observer.cancel()
    try: await observer
    except asyncio.CancelledError: pass
    else: raise AssertionError('cancel observer did not cancel')
    assert not closed.is_set() and not cancelled
    from omni_flow.utils.native_runtime.asyncio import completion_scope,await_native
    with completion_scope(native().NativeCompletionPort) as port:
        closing=asyncio.create_task(await_native(coordinator.close_async(loop,port)))
        try:
            await asyncio.sleep(.02)
            assert not closing.done() and not closed.is_set() and not cancelled
        finally:
            release.set()
        await asyncio.wait_for(closed.wait(),1)
        await asyncio.wait_for(closing,1)
    assert not cancelled
    await dispatcher.close();admission.release(request,grant['generation'])
asyncio.run(main())
''')


def test_native_cancel_endpoint_ack_keeps_physical_drain_and_late_failure_receipt():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    loop=asyncio.get_running_loop();admission=native().RoleAdmission(4);admission.open()
    started=asyncio.Event();release=asyncio.Event();calls=[];active=True
    async def hook(raw):
        calls.append(('hook',(raw)))
        return {'outcome':'succeeded','detail':'','active':active}
    async def local(raw):
        spec=(raw);calls.append(('drain',spec));assert spec['wait']
        started.set();await release.wait();raise ValueError('late physical failure')
    from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher
    dispatcher=CallbackDispatcher(loop,native().NativeDispatchPort,native().NativeCompletionPort)
    coordinator=native().CancelCoordinator('worker','127.0.0.1',123,admission,
        hook,
        local,dispatcher.port)
    spec=({'session_id':'session','gc_id':'gc','cancel_id':'c','reason':'stop','timeout_s':1.,'wait':False})
    ack=(await asyncio.wrap_future(coordinator.endpoint(spec,'run')))
    assert ack['accepted'] and ack['drain_pending'] and coordinator.endpoint_drain_count==1
    await started.wait()
    again=(await asyncio.wrap_future(coordinator.endpoint(spec,'run')))
    assert again['accepted'] and len([kind for kind,_ in calls if kind=='drain'])==1
    waiter=asyncio.wrap_future(coordinator.endpoint(spec,'run',True,ack['physical_drain']['ticket']));waiter.cancel()
    release.set()
    result=(await asyncio.wrap_future(coordinator.endpoint(spec,'run',True,ack['physical_drain']['ticket'])))
    assert result['success'] is False and 'late physical failure' in result['error']
    assert coordinator.endpoint_drain_count==0
    missing=(await asyncio.wrap_future(coordinator.endpoint(spec,'run',True,ack['physical_drain']['ticket'])))
    assert missing['error']=='cancel drain status not found'
    active=False
    inactive=(await asyncio.wrap_future(coordinator.endpoint(spec,'gone')))
    assert inactive['accepted'] is False and inactive['cancelled_gc_ids']==[]
    coordinator.close();await dispatcher.close()
asyncio.run(main())
''')


def test_native_hook_async_legacy_callback_keeps_owner_event_loop_and_times_out_once():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    loop=asyncio.get_running_loop(); calls=[]
    class Business:
        async def cancel_run(self, session_id, gc_id):
            assert asyncio.get_running_loop() is loop
            calls.append((session_id,gc_id))
    invoker=CancelHookInvoker();hook=bind_cancel_hook(Business(),'run')
    assert (await invoker.invoke(hook,context)).ok and calls==[('session','gc')]
    timeout_context=InterfaceCancelContext(request,'timeout','stop','worker','slow')
    class Slow:
        async def cancel_slow(self, ctx): await asyncio.Future()
    timed=await invoker.invoke(bind_cancel_hook(Slow(),'slow'),timeout_context,timeout_s=.01)
    assert timed.outcome is HookOutcome.TIMED_OUT
    assert (await invoker.invoke(bind_cancel_hook(Slow(),'slow'),timeout_context)).outcome is HookOutcome.TIMED_OUT
asyncio.run(main())
''')


def test_native_engine_cancels_unobservant_async_business_and_awaits_its_finally():
    run_python(BLOCK_OLD + BOOT + '''
from omni_flow.control_flow.sdk.execution import ControlFlowEngine
from omni_flow.control_flow.sdk.graph import GraphParser
async def main():
    entered=asyncio.Event(); closing=asyncio.Event(); release=asyncio.Event(); closed=[]
    async def forward(inputs):
        try:
            entered.set(); await asyncio.Future()
        finally:
            closing.set(); await release.wait(); closed.append('physical')
    engine=ControlFlowEngine(GraphParser('benchmark/control_flow/graph.py').compile())
    engine.register_forward('worker.interface.constant',forward)
    handle=engine.start_graph_call(request,'run',{'request':0})
    await entered.wait();await handle.request_cancel('stop')
    await asyncio.wait_for(closing.wait(),1)
    drained=asyncio.create_task(handle.drain());await asyncio.sleep(.01)
    assert not drained.done() and closed==[] and engine.context_count==1
    release.set();result=await asyncio.wait_for(drained,1)
    assert closed==['physical'] and result[0].error=='stop'
    assert engine.context_count==0
    await engine.close()
asyncio.run(main())
''')


def test_native_sync_generator_retains_invocation_context_across_stream_frames():
    run_python(BLOCK_OLD + BOOT + '''
from omni_flow.control_flow.sdk.execution import ControlFlowEngine, current_forward_invocation
from omni_flow.control_flow.sdk.graph import GraphParser
async def main():
    release=threading.Event();closed=[];threads=[]
    def forward(meta, inputs):
        try:
            invocation=current_forward_invocation(); threads.append(threading.get_ident())
            yield {'value':1}
            assert release.wait(1)
            assert current_forward_invocation().activation_id==invocation.activation_id
            threads.append(threading.get_ident());yield {'value':2}
        finally:
            assert current_forward_invocation().request==request
            closed.append('physical')
    engine=ControlFlowEngine(GraphParser('benchmark/control_flow/graph.py').compile())
    engine.register_forward('worker.interface.constant',forward,legacy=True)
    handle=engine.start_graph_call(request,'run',{'request':0})
    stream=handle.__aiter__();first=await asyncio.wait_for(anext(stream),1)
    assert first.data=={'value':1} and closed==[]
    release.set();result=await asyncio.wait_for(handle.drain(),1)
    assert [frame.data for frame in result[:2]]==[{'value':1},{'value':2}]
    assert closed==['physical'] and len(set(threads))==1
    assert threads[0]!=threading.get_ident()
    await engine.close()
asyncio.run(main())
''')


def test_dispatcher_shutdown_joins_cancel_finally_after_close_observer_cancel():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher, completion_scope, await_native
    loop=asyncio.get_running_loop();admission=native().RoleAdmission(4);admission.open()
    grant=await asyncio.wrap_future(admission.admit(request,'graph'))
    entered=asyncio.Event();finalizing=asyncio.Event();release=asyncio.Event();finished=[]
    async def local(raw):
        entered.set()
        try: await asyncio.Future()
        finally:
            finalizing.set()
            await release.wait()
            finished.append(True)
    dispatcher=CallbackDispatcher(loop,native().NativeDispatchPort,native().NativeCompletionPort)
    coordinator=native().CancelCoordinator('worker','127.0.0.1',123,admission,
        None,
        local,dispatcher.port)
    spec={'session_id':'session','gc_id':'gc','cancel_id':'shutdown','reason':'stop','timeout_s':10.,'wait':True}
    observer=asyncio.wrap_future(coordinator.cancel(spec))
    await asyncio.wait_for(entered.wait(),2)
    with completion_scope(native().NativeCompletionPort) as port:
        closed=coordinator.close_async(loop,port)
        closing=asyncio.create_task(dispatcher.close())
        await asyncio.wait_for(finalizing.wait(),2)
        assert not closed.done() and not closing.done()
        closing.cancel('close observer')
        await asyncio.sleep(0)
        assert not closing.done() and not finished
        release.set()
        try: await asyncio.wait_for(closing,2)
        except asyncio.CancelledError: pass
        else: raise AssertionError('close observer cancellation lost')
        await asyncio.wait_for(await_native(closed),2)
    assert finished==[True]
    await asyncio.gather(observer,return_exceptions=True)
    try: await asyncio.wrap_future(coordinator.cancel(spec))
    except RuntimeError as error: assert 'closed' in str(error)
    else: raise AssertionError('shutdown coordinator admitted new callbacks')
    await dispatcher.close()
    admission.release(request,grant['generation'])
asyncio.run(main())
''')


def test_cancel_discovery_rejects_python_registries_without_invoking_them():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher
    loop=asyncio.get_running_loop();admission=native().RoleAdmission(4);admission.open()
    dispatcher=CallbackDispatcher(loop,native().NativeDispatchPort,native().NativeCompletionPort)
    async def unused(raw):
        raise AssertionError('construction must not dispatch Python')
    class Registry:
        async def get_cancel_graph_calls_async(self,*args): raise AssertionError('Python discovery')
        async def mark_cancelled_graph_calls_async(self,*args): raise AssertionError('Python mark')
        async def get_cancel_interfaces_async(self,*args): raise AssertionError('Python snapshot')
    class SyncRegistry:
        def get_cancel_graph_calls(self,*args): raise AssertionError('Python discovery')
    for registry in (Registry(),SyncRegistry()):
        try:
            native().CancelCoordinator('worker','127.0.0.1',123,admission,unused,unused,dispatcher.port,registry)
        except TypeError as error:
            assert 'requires NativeServiceRegistry' in str(error)
        else:
            raise AssertionError('Python registry silently accepted')
    try:
        native().CancelCoordinator('worker','127.0.0.1',123,admission,unused,unused,dispatcher.port,
                                   rpc_callback=unused)
    except TypeError as error:
        assert 'rpc_callback' in str(error)
    else:
        raise AssertionError('Python cancellation transport silently accepted')
    await dispatcher.close()
asyncio.run(main())
''')


def test_native_async_membership_batch_and_cancelled_observer_release_tokens():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    active=native().ActiveCancelInterfaces('worker')
    keys=[RequestKey('s',f'g-{i}') for i in range(64)]
    from omni_flow.utils.native_runtime import asyncio as bridge
    async def enter(key):
        with bridge.completion_scope(native().NativeCompletionPort) as port:
            pending,ticket=active.enter_async(key,'run',True,asyncio.get_running_loop(),port)
            guard=await bridge.join_owned(pending,on_cancel=ticket.cancel)
            return guard.take()
    pending=[asyncio.create_task(enter(key)) for key in keys]
    await asyncio.sleep(0)
    for future in pending[::2]: future.cancel()
    admissions=await asyncio.gather(*pending,return_exceptions=True)
    for key,admission in zip(keys,admissions):
        if isinstance(admission,dict): active.leave(key,'run',admission['token'])
    for _ in range(100):
        if active.member_count==0: break
        await asyncio.sleep(.005)
    assert active.member_count==0, active.member_count
    active.mark_cancelled(keys[0])
    admission=await enter(keys[0])
    assert admission['cancelled'] and admission['token'] is None
asyncio.run(main())
''')


def test_cancel_endpoint_hooks_queue_under_shared_native_budget_without_blocking_loop():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    loop=asyncio.get_running_loop();admission=native().RoleAdmission(4);admission.open()
    entered=asyncio.Queue(); releases={}; running=0; peak=0
    async def hook(raw):
        nonlocal running, peak
        key=raw['cancel_id']; releases[key]=asyncio.Event()
        running+=1; peak=max(peak,running); entered.put_nowait(key)
        await releases[key].wait();running-=1
        return {'outcome':'succeeded','detail':'','active':False}
    async def local(raw): raise AssertionError('inactive hook has no drain')
    from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher
    dispatcher=CallbackDispatcher(loop,native().NativeDispatchPort,native().NativeCompletionPort)
    coordinator=native().CancelCoordinator('worker','127.0.0.1',123,admission,
        hook,local,
        dispatcher.port,max_concurrent_hooks=2)
    def submit(key):
        spec={'session_id':'session','gc_id':key,'cancel_id':key,'reason':'stop','timeout_s':1.,'wait':False}
        return asyncio.wrap_future(coordinator.endpoint(spec,'run'))
    first=submit('first');assert await asyncio.wait_for(entered.get(),1)=='first'
    second=submit('second');assert await asyncio.wait_for(entered.get(),1)=='second'
    third=submit('third');first.cancel()
    # The owner loop remains available while two callbacks physically wait.
    await asyncio.sleep(.02)
    assert entered.empty() and running==2
    releases['first'].set();assert await asyncio.wait_for(entered.get(),1)=='third'
    assert peak==2
    releases['second'].set();releases['third'].set()
    results=await asyncio.wait_for(asyncio.gather(second,third),1)
    assert all(result['success'] for result in results) and running==0
    coordinator.close();await dispatcher.close()
asyncio.run(main())
''')


def test_explicit_default_cancel_binding_executes_without_python_hook_callback():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    loop=asyncio.get_running_loop();admission=native().RoleAdmission(4);admission.open()
    active=native().ActiveCancelInterfaces('worker');leases=native().RoleLeaseBoundary()
    member=active.enter(request,'run',True)
    def forbidden(raw): raise AssertionError('default framework cancel reentered Python')
    from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher
    dispatcher=CallbackDispatcher(loop,native().NativeDispatchPort,native().NativeCompletionPort)
    coordinator=native().CancelCoordinator('worker','127.0.0.1',123,admission,
        None,None,dispatcher.port,active_interfaces=active)
    coordinator.configure_local(leases);coordinator.register_framework_hook('run')
    spec={'session_id':'session','gc_id':'gc','cancel_id':'c','reason':'stop','timeout_s':1.,'wait':False}
    ack=await asyncio.wrap_future(coordinator.endpoint(spec,'run'))
    assert ack['success'] and ack['accepted'] and ack['drain_pending']
    active.leave(request,'run',member['token'])
    drained=await asyncio.wait_for(asyncio.wrap_future(coordinator.endpoint(spec,'run',True,ack['physical_drain']['ticket'])),1)
    assert drained['success'] and drained['drained']
    inactive=await asyncio.wrap_future(coordinator.endpoint(spec,'run'))
    assert inactive['success'] and not inactive['accepted']
    coordinator.close();await dispatcher.close()
asyncio.run(main())
''')


def test_published_window_local_probe_ends_at_last_membership():
    run_python(BLOCK_OLD + BOOT + '''
import time
class Registry:
    def __init__(self): self.registrations=0; self.probes=0
    def register_cancel_interface(self,*args): self.registrations+=1; return False
    def is_cancelled_graph_call(self,*args): self.probes+=1; return False
registry=Registry()
active=native().ActiveCancelInterfaces('worker',registry)
a=active.enter(request,'run',True)
b=active.enter(request,'run',True)
assert registry.registrations==1
for _ in range(3):
    time.sleep(.025)
    assert active.probe(request) is False
assert registry.probes==0
active.leave(request,'run',a['token'])
assert active.probe(request) is False
active.leave(request,'run',b['token'])
assert active.probe(request) is False
assert registry.probes==1
c=active.enter(request,'run',True)
active.mark_cancelled(request,'stop')
assert active.probe(request) is True
assert registry.probes==1
active.leave(request,'run',c['token'])
assert active.member_count==0
''')


@pytest.mark.parametrize('style', ['typed', 'legacy'])
@pytest.mark.parametrize('failure', [False, True])
def test_role_bound_business_cancel_uses_native_flight_between_activations(style, failure):
    run_python(BLOCK_OLD + BOOT + f'style={style!r}; failure={failure!r}\n' + '''
import contextvars
from omni_flow.control_flow.sdk.role import RoleImpl
from omni_flow.control_flow.sdk.graph import GraphParser
async def main():
    marker=contextvars.ContextVar('business-cancel-owner')
    expected=object();marker.set(expected)
    calls=[];owner_thread=threading.get_ident();loop=asyncio.get_running_loop()
    class Role(RoleImpl):
        async def constant(self, meta, inputs): return {'value':1}
    async def typed(self, ctx):
        assert marker.get() is expected
        assert threading.get_ident()==owner_thread and asyncio.get_running_loop() is loop
        assert ctx.request==request and ctx.release_session
        assert ctx.node_keys==ctx.activation_ids==ctx.dp_indices==()
        calls.append((ctx.request.session_id,ctx.request.gc_id))
        if failure: raise ValueError('resident business failure')
    async def legacy(self, session, gc):
        assert marker.get() is expected
        assert threading.get_ident()==owner_thread and asyncio.get_running_loop() is loop
        calls.append((session,gc))
        if failure: raise ValueError('resident business failure')
    Role.cancel_constant=typed if style=='typed' else legacy
    plan=GraphParser('benchmark/control_flow/graph.py').compile()
    role=Role('worker','',_test_mode=True,_compiled_plans={'g':plan})
    role.start();role._install_cancel_coordinator(loop)
    key=role._active_cancel_interfaces.enter(request,'constant',True,'worker.interface.constant','old',2)
    role._active_cancel_interfaces.leave(request,'constant',key['token'])
    assert not role._active_cancel_interfaces.contains(request,'constant')
    hook=role._resolve_cancel_hook('constant')
    # These retired Python framework steps cannot run under the native driver.
    async def forbidden(*args,**kwargs): raise AssertionError('Python framework hook orchestration')
    role._cancel_hook_invoker.invoke=forbidden
    role._resolve_cancel_hook=lambda *args: (_ for _ in ()).throw(AssertionError('runtime Python hook lookup'))
    spec={'session_id':'session','gc_id':'gc','cancel_id':'resident','reason':'stop',
          'timeout_s':1.,'wait':False,'release_session':True}
    try:
        ack=await asyncio.wait_for(asyncio.wrap_future(role._cancel_coordinator.endpoint(spec,'constant')),2)
        assert ack['success'] is (not failure),ack
        assert ack.get('accepted',False) is (not failure),ack
        assert calls==[('session','gc')]
        assert bool('resident business failure' in str(ack.get('error'))) is failure
        # Same native single flight retains the result even after membership
        # ended. Repeating an endpoint cannot execute resident cleanup twice.
        again=await asyncio.wrap_future(role._cancel_coordinator.endpoint(spec,'constant'))
        assert again['success'] is (not failure) and calls==[('session','gc')]
    finally:
        await role.stop_async()
asyncio.run(asyncio.wait_for(main(),5))
''')


def test_role_custom_cancel_override_can_reenter_default_and_explicitly_dispatch_unknown():
    run_python(BLOCK_OLD + BOOT + '''
from omni_flow.control_flow.sdk.role import RoleImpl
from omni_flow.control_flow.sdk.role_lifecycle import HookResult
from omni_flow.control_flow.sdk.graph import GraphParser
async def main():
    calls=[]
    class Role(RoleImpl):
        async def constant(self, meta, inputs): return {'value':1}
        async def cancel_constant(self, ctx): calls.append(('hook',ctx.interface_name))
        async def _invoke_active_cancel_hook(self, ctx):
            calls.append(('policy',ctx.interface_name))
            if ctx.interface_name=='external-business':
                return HookResult(HookOutcome.SUCCEEDED,'external policy')
            return await super()._invoke_active_cancel_hook(ctx)
    plan=GraphParser('benchmark/control_flow/graph.py').compile()
    role=Role('worker','',_test_mode=True,_compiled_plans={'g':plan})
    role.start();role._install_cancel_coordinator(asyncio.get_running_loop())
    spec={'session_id':'session','gc_id':'gc','cancel_id':'custom','reason':'stop','timeout_s':1.,'wait':False}
    try:
        known=await asyncio.wait_for(asyncio.wrap_future(role._cancel_coordinator.endpoint(spec,'constant')),2)
        assert known['success'] and known['accepted'],known
        assert calls==[('policy','constant'),('hook','constant')]
        arbitrary=await asyncio.wait_for(asyncio.wrap_future(role._cancel_coordinator.endpoint(spec,'external-business')),2)
        assert arbitrary['success'] and arbitrary['accepted'],arbitrary
        assert calls[-1]==('policy','external-business')
    finally:
        await role.stop_async()
asyncio.run(asyncio.wait_for(main(),5))
''')


def test_default_cancel_rejects_unregistered_interface_without_python_fallback():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher
    loop=asyncio.get_running_loop();admission=native().RoleAdmission(4);admission.open()
    dispatcher=CallbackDispatcher(loop,native().NativeDispatchPort,native().NativeCompletionPort)
    coordinator=native().CancelCoordinator('worker','127.0.0.1',0,admission,None,None,dispatcher.port,
                                          active_interfaces=native().ActiveCancelInterfaces('worker'))
    coordinator.configure_local(native().RoleLeaseBoundary())
    coordinator.register_framework_hook('run')
    spec={'session_id':'session','gc_id':'gc','cancel_id':'unknown','reason':'stop','timeout_s':1.,'wait':False}
    result=await asyncio.wrap_future(coordinator.endpoint(spec,'unknown'))
    assert not result['success'] and 'unregistered cancel interface' in result['error'],result
    assert 'physical_drain' not in result
    coordinator.close();await dispatcher.close()
asyncio.run(main())
''')


@pytest.mark.parametrize('style', ['typed', 'legacy', 'spoofed'])
def test_business_cancel_rejects_sync_override_before_body(style):
    run_python(BLOCK_OLD + BOOT + f'style={style!r}\n' + '''
calls=[]
class Business: pass
def typed(ctx): calls.append(ctx)
def legacy(session,gc): calls.append((session,gc))
class Callable:
    def __call__(self,ctx): calls.append(ctx)
async def asynchronous(ctx): calls.append(ctx)
spoofed=Callable();spoofed.__call__=asynchronous
business=Business();business.cancel_run=typed if style=='typed' else legacy if style=='legacy' else spoofed
try:
    bind_cancel_hook(business,'run')
except TypeError as error:
    assert 'business hook must be async' in str(error)
else:
    raise AssertionError('synchronous cancel override was accepted')
assert not calls
''')


def test_cancel_hook_replacement_and_close_drop_python_owners_outside_locks():
    run_python(BLOCK_OLD + BOOT + '''
import gc, weakref
async def main():
    from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher, completion_scope, await_native
    loop=asyncio.get_running_loop();admission=native().RoleAdmission(4);admission.open()
    dispatcher=CallbackDispatcher(loop,native().NativeDispatchPort,native().NativeCompletionPort)
    coordinator=native().CancelCoordinator('worker','127.0.0.1',0,admission,None,None,dispatcher.port)
    flights=native().CancelHookFlights();dropped=[]
    class Callback:
        async def __call__(self,ctx): pass
        def __del__(self):
            try: coordinator.register_framework_hook('reentered')
            except ValueError as error:
                assert 'closed' in str(error),error
                dropped.append('released closed')
            else: dropped.append('released')
    callback=Callback();reference=weakref.ref(callback)
    from omni_flow.control_flow.sdk.role_lifecycle import CancelHook, HookStyle
    hook=CancelHook('run',callback,HookStyle.TYPED)
    coordinator.register_python_hook('run',hook,flights)
    del hook,callback
    coordinator.register_framework_hook('run')
    gc.collect()
    assert reference() is None and dropped==['released']
    callback=Callback();reference=weakref.ref(callback)
    coordinator.register_business_override(callback)
    del callback
    with completion_scope(native().NativeCompletionPort) as port:
        await await_native(coordinator.close_async(loop,port))
    gc.collect()
    assert reference() is None and dropped==['released','released closed']
    await dispatcher.close()
asyncio.run(asyncio.wait_for(main(),3))
''')


def test_cancel_override_super_keeps_inner_physical_hook_after_observer_cancel():
    run_python(BLOCK_OLD + BOOT + '''
from omni_flow.control_flow.sdk.role import RoleImpl
from omni_flow.control_flow.sdk.graph import GraphParser
async def main():
    entered,release=asyncio.Event(),asyncio.Event();closed=[]
    class Role(RoleImpl):
        async def constant(self,meta,inputs): return {'value':1}
        async def cancel_constant(self,ctx):
            entered.set()
            try: await release.wait()
            finally: closed.append('physical')
        async def _invoke_active_cancel_hook(self,ctx):
            return await super()._invoke_active_cancel_hook(ctx)
    plan=GraphParser('benchmark/control_flow/graph.py').compile()
    role=Role('worker','',_test_mode=True,_compiled_plans={'g':plan})
    role.start();role._install_cancel_coordinator(asyncio.get_running_loop())
    ctx=InterfaceCancelContext(request,'super-cancel','stop','worker','constant')
    pending=asyncio.create_task(role._invoke_active_cancel_hook(ctx))
    try:
        await entered.wait();pending.cancel('observer')
        await asyncio.sleep(.02)
        assert not pending.done() and not closed
        release.set()
        try: await asyncio.wait_for(pending,1)
        except asyncio.CancelledError: pass
        else: raise AssertionError('business observer cancellation lost')
        assert closed==['physical'] and role._cancel_hook_invoker._flights.running_count==0
    finally:
        release.set();await role.stop_async()
asyncio.run(asyncio.wait_for(main(),4))
''')


@pytest.mark.parametrize('field', ['_cancel_graph_calls_local', '_cancel_resource_waiters'])
def test_role_rejects_unbound_local_cancel_and_sync_resource_override(field):
    run_python(BLOCK_OLD + BOOT + f'field={field!r}\n' + '''
from omni_flow.control_flow.sdk.role import RoleImpl
from omni_flow.control_flow.sdk.graph import GraphParser
async def main():
    calls=[]
    async def local_cancel(*args,**kwargs): calls.append('unsupported local override')
    def sync_resource(*args): calls.append('sync resource override')
    class Role(RoleImpl):
        async def constant(self,meta,inputs): return {'value':1}
    setattr(Role,field,local_cancel if field=='_cancel_graph_calls_local' else sync_resource)
    plan=GraphParser('benchmark/control_flow/graph.py').compile()
    role=Role('worker','',_test_mode=True,_compiled_plans={'g':plan})
    role.start()
    try:
        try: role._install_cancel_coordinator(asyncio.get_running_loop())
        except TypeError as error:
            assert field in str(error),error
            assert ('unsupported' if field=='_cancel_graph_calls_local' else 'async business hook') in str(error),error
        else: raise AssertionError('actual unsupported business override silently ignored')
        assert calls==[],calls
    finally: await role.stop_async()
asyncio.run(main())
''')


@pytest.mark.parametrize('boundary', ['local', 'resource'])
def test_default_cancel_rejects_missing_native_control_service_at_startup(boundary):
    run_python(BLOCK_OLD + BOOT + f'boundary={boundary!r}\n' + '''
from omni_flow.control_flow.sdk.role import RoleImpl,NullMemoryManager
from omni_flow.control_flow.sdk.execution import ControlFlowEngine
from omni_flow.control_flow.sdk.graph import GraphParser
async def main():
    class MissingControl(NullMemoryManager): native_control_service=None
    class Role(RoleImpl):
        async def constant(self,meta,inputs): return {'value':1}
    plan=GraphParser('benchmark/control_flow/graph.py').compile()
    role=Role('worker','',_test_mode=True,_compiled_plans={'g':plan},memory_manager=MissingControl())
    role.start();engine=None
    try:
        try:
            if boundary=='local': role._install_cancel_coordinator(asyncio.get_running_loop())
            else:
                engine=ControlFlowEngine(plan)
                role._configure_native_engine(engine,'g')
        except TypeError as error:
            assert 'requires a native_control_service binding' in str(error),error
        else: raise AssertionError('default framework cancellation fell back to Python MM orchestration')
    finally:
        if engine is not None: await engine.close()
        await role.stop_async()
asyncio.run(main())
''')


def test_actual_async_cancel_overrides_remain_valid_without_default_control_service():
    run_python(BLOCK_OLD + BOOT + '''
from omni_flow.control_flow.sdk.role import RoleImpl,NullMemoryManager
from omni_flow.control_flow.sdk.graph import GraphParser
async def main():
    entered=asyncio.Event();calls=[]
    class MissingControl(NullMemoryManager): native_control_service=None
    class Role(RoleImpl):
        async def constant(self,meta,inputs): entered.set();await asyncio.Future()
        async def _cancel_request_local(self,request,*,cancel_id,reason):
            calls.append(('local',request));await asyncio.sleep(0)
        async def _cancel_resource_waiters(self,request):
            calls.append(('resource',request));await asyncio.sleep(0)
    plan=GraphParser('benchmark/control_flow/graph.py').compile()
    role=Role('worker','',_test_mode=True,_compiled_plans={'g':plan},memory_manager=MissingControl())
    role.start()
    try:
        handle=await role.start_graph_call('run','async-custom',{'request':1},gc_id='g',cancel_pre_call=False)
        await asyncio.wait_for(entered.wait(),2)
        await asyncio.wait_for(role.cancel_graph_call('async-custom','g',wait=True),2)
        await asyncio.wait_for(handle.drain(),2)
        assert ('local',RequestKey('async-custom','g')) in calls,calls
        assert calls.count(('resource',RequestKey('async-custom','g')))==1,calls
        assert role._resources.generation_count==role._resources.physical_count==0
    finally: await role.stop_async()
asyncio.run(main())
''')


def test_native_cancel_exports_freeze_source_registration_and_failed_python_cache_is_retryable():
    from test_native_graph_export import SETUP
    run_python(BLOCK_OLD + SETUP + r'''
from omni_flow.control_flow.sdk.role_lifecycle import InterfaceCancelContext,HookOutcome
from omni_flow.control_flow.sdk.protocol import RequestKey
async def main(memory,tmp):
    role,registry=setup(memory,tmp)
    try:
        ordinary=role._native_origin_plan('run')
        first=ordinary.native_only_export();second=ordinary.native_only_export()
        handle=await role.start_graph_call('run','ordinary-source',{'input_request':{'messages':[]},'value':7},gc_id='ordinary',cancel_pre_call=False)
        frames=await asyncio.wait_for(handle.drain(),3)
        assert frames[0].wait_outputs_or=={'value':7},frames
        for _ in range(2):
            try: role._resolve_cancel_hook('late')
            except ValueError as error: assert 'live native graph export' in str(error),error
            else: raise AssertionError('native export allowed source cancel registration change')
            assert 'late' not in role._cancel_hooks,'failed native binding polluted Python hook cache'
        del first;gc.collect()
        try: role._cancel_coordinator.register_framework_hook('late')
        except ValueError as error: assert 'live native graph export' in str(error),error
        else: raise AssertionError('first view drop prematurely unfroze source binding')
        del second;gc.collect()
        assert role._resolve_cancel_hook('late') is None
        ctx=InterfaceCancelContext(RequestKey('resident','g'),'retry','stop','entry','late')
        result=await role._invoke_active_cancel_hook(ctx)
        assert result.outcome is HookOutcome.NOT_CONFIGURED,result
        assert role._resources.generation_count==role._admission.active_request_count==0
    finally: await role.stop_async();registry.stop()
with tensor_memory() as memory,tempfile.TemporaryDirectory() as tmp:
    asyncio.run(asyncio.wait_for(main(memory,tmp),15))
''')


def test_actual_custom_local_fence_revalidates_async_callable_before_body():
    run_python(BLOCK_OLD + BOOT + r'''
from omni_flow.control_flow.sdk.role import RoleImpl
async def main():
    calls=[]
    class Hook:
        async def __call__(self,request,*,cancel_id,reason): calls.append('original')
    role=RoleImpl('worker','',_test_mode=True)
    role._cancel_request_local=Hook();role.start()
    role._install_cancel_coordinator(asyncio.get_running_loop())
    def sync(self,*args,**kwargs): calls.append('unsafe sync body')
    Hook.__call__=sync
    try:
        try:
            await asyncio.wrap_future(role._cancel_coordinator.cancel_local(dict(session_id='resident',gc_id='g',
                cancel_id='mutable-fence',reason='stop',timeout_s=3.,wait=True)))
        except RuntimeError as error:
            assert '_cancel_request_local requires an async business hook' in str(error),error
        else: raise AssertionError('mutable custom local fence ran synchronous business')
        assert calls==[],calls
        assert role._resources.generation_count==role._resources.physical_count==0
    finally: await role.stop_async()
asyncio.run(main())
''')


@pytest.mark.parametrize('pending', [False, True])
def test_standalone_cancel_close_releases_local_business_owner_outside_locks_after_physical_body(pending):
    run_python(BLOCK_OLD + BOOT + f'pending={pending!r}\n' + r'''
import gc,weakref
from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher,completion_scope,await_native
async def main():
    loop=asyncio.get_running_loop();n=native();admission=n.RoleAdmission(1);admission.open()
    dispatcher=CallbackDispatcher(loop,n.NativeDispatchPort,n.NativeCompletionPort)
    active=n.ActiveCancelInterfaces('worker')
    coordinator=n.CancelCoordinator('worker','127.0.0.1',0,admission,None,None,dispatcher.port,active_interfaces=active)
    entered,release=asyncio.Event(),asyncio.Event();events=[]
    class Callback:
        async def __call__(self,request,reason):
            entered.set();await release.wait();events.append('physical')
        def __del__(self):
            try: coordinator.register_framework_hook('reentered')
            except ValueError as error: assert 'closed' in str(error),error
            else: raise AssertionError('closed coordinator accepted reentrant registration')
            events.append('released')
    callback=Callback();reference=weakref.ref(callback)
    leases=n.RoleLeaseBoundary()
    coordinator.configure_local(leases,fence_callback=callback);del callback
    operation=None
    try:
        if pending:
            operation=asyncio.wrap_future(coordinator.cancel_local(dict(session_id='resident',gc_id='g',
                cancel_id='retained-fence',reason='stop',timeout_s=3.,wait=True)))
            await asyncio.wait_for(entered.wait(),2)
        with completion_scope(n.NativeCompletionPort) as port:
            closing=asyncio.create_task(await_native(coordinator.close_async(loop,port)))
            if pending:
                await asyncio.sleep(.02)
                assert reference() is not None and not operation.done() and not closing.done() and events==[],events
                release.set();await asyncio.wait_for(operation,2)
            await asyncio.wait_for(closing,2)
        gc.collect()
        assert reference() is None and events==(['physical','released'] if pending else ['released']),events
    finally:
        release.set()
        if operation is not None: await asyncio.gather(operation,return_exceptions=True)
        await dispatcher.close()
asyncio.run(asyncio.wait_for(main(),5))
''')


@pytest.mark.parametrize('outer_returns_early', [False, True])
def test_accepted_cancel_super_continues_during_stop_and_retained_context_cannot_readmit(outer_returns_early):
    run_python(BLOCK_OLD + BOOT + f'outer_returns_early={outer_returns_early!r}\n' + r'''
from omni_flow.control_flow.sdk.role import RoleImpl
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.utils.native_runtime.asyncio import completion_scope,await_native
from omni_flow.control_flow.sdk.role_lifecycle import HookResult
async def main():
    policy_entered,allow_super,hook_entered,release=[asyncio.Event() for _ in range(4)]
    retained=[];inner=[];calls=[]
    class Role(RoleImpl):
        async def constant(self,meta,inputs): return {'value':1}
        async def cancel_constant(self,ctx):
            calls.append(ctx);hook_entered.set();await release.wait()
        async def _invoke_active_cancel_hook(self,ctx):
            retained.append(ctx);policy_entered.set()
            if outer_returns_early:
                inner.append(asyncio.create_task(super()._invoke_active_cancel_hook(ctx)))
                await hook_entered.wait()
                return HookResult(HookOutcome.NOT_CONFIGURED)
            await allow_super.wait()
            return await super()._invoke_active_cancel_hook(ctx)
    plan=GraphParser('benchmark/control_flow/graph.py').compile()
    role=Role('worker','',_test_mode=True,_compiled_plans={'g':plan});role.start()
    role._install_cancel_coordinator(asyncio.get_running_loop());coordinator=role._cancel_coordinator
    operation=asyncio.wrap_future(coordinator.endpoint(dict(session_id='resident',gc_id='g',cancel_id='stop-super',
        reason='stop',timeout_s=3.,wait=True),'constant'))
    closing=None
    try:
        await asyncio.wait_for(policy_entered.wait(),2)
        if outer_returns_early:
            await asyncio.wait_for(operation,2)
        with completion_scope(native().NativeCompletionPort) as port:
            closing=asyncio.create_task(await_native(coordinator.close_async(asyncio.get_running_loop(),port)))
            try: coordinator.register_framework_hook('after-stop')
            except ValueError as error: assert 'closed' in str(error),error
            else: raise AssertionError('stopping coordinator accepted registration')
            fresh=InterfaceCancelContext(RequestKey('resident','g'),'fresh','stop','worker','constant')
            try: coordinator.invoke_registered_hook(fresh)
            except (RuntimeError,ValueError) as error: assert 'closed' in str(error),error
            else: raise AssertionError('stopped coordinator accepted a fresh invocation')
            allow_super.set();await asyncio.wait_for(hook_entered.wait(),2)
            await asyncio.sleep(.02)
            assert not closing.done() and len(calls)==1
            if outer_returns_early:
                try: coordinator.invoke_registered_hook(retained[0])
                except (RuntimeError,ValueError) as error: assert 'closed' in str(error),error
                else: raise AssertionError('retained weak context extended its expired policy authority')
            release.set();await asyncio.wait_for(operation,2)
            if inner: await asyncio.wait_for(inner[0],2)
            await asyncio.wait_for(closing,2)
        assert len(calls)==1
        try: coordinator.register_framework_hook('after-close')
        except ValueError as error: assert 'closed' in str(error),error
        else: raise AssertionError('closed coordinator accepted registration')
    finally:
        allow_super.set();release.set()
        await asyncio.gather(operation,*inner,return_exceptions=True)
        if closing is not None: await asyncio.gather(closing,return_exceptions=True)
        await role.stop_async()
asyncio.run(asyncio.wait_for(main(),7))
''')


def test_retained_cancel_context_expires_before_post_hook_fence_but_started_inner_keeps_activity():
    run_python(BLOCK_OLD + BOOT + r'''
from omni_flow.control_flow.sdk.role import RoleImpl
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.role_lifecycle import HookResult
from omni_flow.utils.native_runtime.asyncio import completion_scope,await_native
async def main():
    inner_entered,inner_release,fence_entered,fence_release=[asyncio.Event() for _ in range(4)]
    retained=[];inner=[];events=[]
    class Role(RoleImpl):
        async def constant(self,meta,inputs): return {'value':1}
        async def cancel_constant(self,ctx):
            inner_entered.set();await inner_release.wait();events.append('inner physical')
        async def _invoke_active_cancel_hook(self,ctx):
            retained.append(ctx)
            inner.append(asyncio.create_task(super()._invoke_active_cancel_hook(ctx)))
            await inner_entered.wait()
            events.append('policy body returned')
            return HookResult(HookOutcome.NOT_CONFIGURED)
        async def _cancel_request_local(self,request,*,cancel_id,reason):
            fence_entered.set();await fence_release.wait();events.append('fence physical')
    plan=GraphParser('benchmark/control_flow/graph.py').compile()
    role=Role('worker','',_test_mode=True,_compiled_plans={'g':plan});role.start()
    role._install_cancel_coordinator(asyncio.get_running_loop());coordinator=role._cancel_coordinator
    operation=asyncio.wrap_future(coordinator.endpoint(dict(session_id='resident',gc_id='g',cancel_id='post-body',
        reason='stop',timeout_s=3.,wait=True),'constant'))
    closing=None
    try:
        await asyncio.wait_for(fence_entered.wait(),2)
        assert events==['policy body returned'] and not operation.done(),events
        with completion_scope(native().NativeCompletionPort) as port:
            closing=asyncio.create_task(await_native(coordinator.close_async(asyncio.get_running_loop(),port)))
            try: coordinator.invoke_registered_hook(retained[0])
            except (RuntimeError,ValueError) as error: assert 'closed' in str(error),error
            else: raise AssertionError('completed policy lent continuation authority through its post-hook fence')
            fence_release.set();await asyncio.wait_for(operation,2)
            await asyncio.sleep(.02)
            assert not closing.done() and not inner[0].done(),events
            inner_release.set();await asyncio.wait_for(inner[0],2)
            await asyncio.wait_for(closing,2)
        assert events[-1]=='inner physical',events
    finally:
        fence_release.set();inner_release.set()
        await asyncio.gather(operation,*inner,return_exceptions=True)
        if closing is not None: await asyncio.gather(closing,return_exceptions=True)
        await role.stop_async()
asyncio.run(asyncio.wait_for(main(),7))
''')


@pytest.mark.parametrize('operation_kind', ['registered_hook', 'cancel_local', 'endpoint'])
def test_direct_cancel_observer_cannot_release_physical_owner_or_endpoint_receipt(operation_kind):
    run_python(BLOCK_OLD + BOOT + f'operation_kind={operation_kind!r}\n' + r'''
from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher,completion_scope,await_native
async def main():
    loop=asyncio.get_running_loop();n=native();admission=n.RoleAdmission(1);admission.open()
    dispatcher=CallbackDispatcher(loop,n.NativeDispatchPort,n.NativeCompletionPort)
    hook_entered,hook_release,physical_entered,physical_release=[asyncio.Event() for _ in range(4)]
    events=[]
    async def hook(raw):
        hook_entered.set();await hook_release.wait();events.append('hook physical')
        return {'outcome':'succeeded','detail':'','active':True}
    async def local(raw):
        physical_entered.set();await physical_release.wait();events.append('local physical')
    coordinator=n.CancelCoordinator('worker','127.0.0.1',0,admission,hook,local,dispatcher.port)
    class Business:
        async def cancel_run(self,ctx):
            hook_entered.set();await hook_release.wait();events.append('hook physical')
    coordinator.register_python_hook('run',bind_cancel_hook(Business(),'run'),n.CancelHookFlights())
    spec=dict(session_id='session',gc_id='gc',cancel_id='direct-observer',reason='stop',timeout_s=2.,wait=True)
    if operation_kind=='registered_hook':
        operation=asyncio.wrap_future(coordinator.invoke_registered_hook(context))
        entered=hook_entered
    elif operation_kind=='cancel_local':
        operation=asyncio.wrap_future(coordinator.cancel_local(spec));entered=physical_entered
    else:
        operation=asyncio.wrap_future(coordinator.endpoint(spec,'run'));entered=hook_entered
    closing=None
    try:
        await asyncio.wait_for(entered.wait(),1);operation.cancel()
        try: await operation
        except asyncio.CancelledError: pass
        else: raise AssertionError('direct observer did not cancel')
        with completion_scope(n.NativeCompletionPort) as port:
            closing=asyncio.create_task(await_native(coordinator.close_async(loop,port)))
            await asyncio.sleep(.02)
            assert not closing.done() and events==[],events
            if operation_kind=='endpoint':
                # The canceled observer cannot discard the hook result before
                # the endpoint transfers its physical drain to a receipt owner.
                hook_release.set();await asyncio.wait_for(physical_entered.wait(),1)
                assert coordinator.endpoint_drain_count==1
                assert not closing.done() and events==['hook physical'],events
                physical_release.set()
            elif operation_kind=='registered_hook': hook_release.set()
            else: physical_release.set()
            await asyncio.wait_for(closing,1)
        assert events==({'registered_hook':['hook physical'],'cancel_local':['local physical'],
            'endpoint':['hook physical','local physical']}[operation_kind]),events
    finally:
        hook_release.set();physical_release.set()
        await asyncio.gather(operation,return_exceptions=True)
        if closing is not None: await asyncio.gather(closing,return_exceptions=True)
        coordinator.close();await dispatcher.close()
asyncio.run(asyncio.wait_for(main(),5))
''')


def test_public_hook_invoker_uses_original_native_flight_and_owner_port_without_python_dispatcher():
    run_python(BLOCK_OLD+BOOT+r'''
from omni_flow.utils.native_runtime import asyncio as bridge
import contextvars
async def main():
    marker=contextvars.ContextVar('hook-context',default=None);marker.set('actual business')
    loop=asyncio.get_running_loop();add,remove=loop.add_reader,loop.remove_reader
    dispatcher=bridge.CallbackDispatcher;ports=[];closed=[];calls=[];fd_contexts=[]
    def installed(fd,callback,*args):
        result=add(fd,callback,*args)
        if isinstance(getattr(callback,'__self__',None),native().NativeDispatchPort):
            ports.append(fd);fd_contexts.append(marker.get())
        return result
    def removed(fd):
        if fd in ports:closed.append(fd)
        return remove(fd)
    def forbidden(*args,**kwargs):raise AssertionError('Python dispatcher orchestration was invoked')
    class Business:
        async def cancel_run(self,ctx):
            assert ctx is context and marker.get()=='actual business'
            calls.append(ctx);await asyncio.sleep(.01)
    loop.add_reader,loop.remove_reader=installed,removed;bridge.CallbackDispatcher=forbidden
    try:
        invoker=CancelHookInvoker();hook=bind_cancel_hook(Business(),'run')
        results=await asyncio.gather(*(invoker.invoke(hook,context) for _ in range(64)))
        assert len(calls)==1 and all(result.ok for result in results)
        assert len(ports)==1 and closed==ports and fd_contexts==[None],(ports,closed,fd_contexts)
        assert invoker._flights.running_count==0 and invoker._flights.completed_count==1
    finally:
        bridge.CallbackDispatcher=dispatcher;loop.add_reader,loop.remove_reader=add,remove
asyncio.run(asyncio.wait_for(main(),5))
''')


@pytest.mark.parametrize('cancel_owner',[False,True])
def test_public_hook_invoker_keeps_original_finally_and_port_until_owner_terminal(cancel_owner):
    run_python(BLOCK_OLD+BOOT+f'cancel_owner={cancel_owner!r}\n'+r'''
async def main():
    entered,finalizing,release=asyncio.Event(),asyncio.Event(),asyncio.Event();events=[]
    class Business:
        async def cancel_run(self,ctx):
            entered.set()
            try:await asyncio.Event().wait()
            finally:
                finalizing.set();await release.wait();events.append('physical-finally')
                if cancel_owner:raise RuntimeError('actual hook physical cleanup failed')
    invoker=CancelHookInvoker();hook=bind_cancel_hook(Business(),'run')
    owner=asyncio.create_task(invoker.invoke(hook,context,timeout_s=5. if cancel_owner else .01))
    await entered.wait();peer=asyncio.create_task(invoker.invoke(hook,context))
    try:
        if cancel_owner:owner.cancel()
        await finalizing.wait();await asyncio.sleep(.01)
        assert not owner.done() and not peer.done()
        assert invoker._flights.running_count==1 and events==[]
        release.set()
        if cancel_owner:
            try:await owner
            except asyncio.CancelledError as error:
                assert error.__cause__ is not None and 'actual hook physical cleanup failed' in str(error.__cause__),error
            else:raise AssertionError('owner cancellation was discarded')
            assert (await peer).outcome is HookOutcome.FAILED
            assert invoker._flights.completed_count==0
        else:
            assert (await owner).outcome is HookOutcome.TIMED_OUT
            assert (await peer).outcome is HookOutcome.TIMED_OUT
        assert invoker._flights.running_count==0 and events==['physical-finally']
    finally:
        release.set();await asyncio.gather(owner,peer,return_exceptions=True)
asyncio.run(asyncio.wait_for(main(),6))
''')


def test_public_hook_invoker_failed_completion_subscription_rolls_back_unstarted_native_port_and_flight():
    run_python(BLOCK_OLD+BOOT+r'''
async def main():
    loop=asyncio.get_running_loop();add,remove=loop.add_reader,loop.remove_reader
    ports=[];closed=[];calls=[]
    def installed(fd,callback,*args):
        result=add(fd,callback,*args)
        if isinstance(getattr(callback,'__self__',None),native().NativeDispatchPort):ports.append(fd)
        return result
    def removed(fd):
        if fd in ports:closed.append(fd)
        return remove(fd)
    class Business:
        async def cancel_run(self,ctx):calls.append(ctx)
    invoker=CancelHookInvoker();hook=bind_cancel_hook(Business(),'run')
    completion=native().NativeCompletionPort();completion.close()
    loop.add_reader,loop.remove_reader=installed,removed
    try:
        try:invoker._flights.invoke_async(loop,completion,hook,context)
        except RuntimeError:pass
        else:raise AssertionError('closed completion port admitted native hook work')
        assert calls==[] and len(ports)==1 and closed==ports,(calls,ports,closed)
        assert invoker._flights.running_count==0 and invoker._flights.completed_count==0
        assert (await invoker.invoke(hook,context)).ok and calls==[context]
    finally:loop.add_reader,loop.remove_reader=add,remove
asyncio.run(asyncio.wait_for(main(),5))
''')


@pytest.mark.parametrize('cleanup_failure', [False, True])
def test_public_hook_invoker_reentrant_install_failure_rolls_back_original_flight(cleanup_failure):
    run_python(BLOCK_OLD+BOOT+f'cleanup_failure={cleanup_failure!r}\n'+r'''
async def main():
    loop=asyncio.get_running_loop();add,remove=loop.add_reader,loop.remove_reader
    installed=[];removed=[];calls=[]
    def reentrant_add(fd,callback,*args):
        result=add(fd,callback,*args)
        port=getattr(callback,'__self__',None)
        if isinstance(port,native().NativeDispatchPort):
            installed.append(fd);port.close()
        return result
    def reentrant_remove(fd):
        value=remove(fd)
        if fd in installed:
            removed.append(fd)
            if cleanup_failure:raise ValueError('actual unregister failure')
        return value
    class Business:
        async def cancel_run(self,ctx):calls.append(ctx)
    invoker=CancelHookInvoker();hook=bind_cancel_hook(Business(),'run')
    completion=native().NativeCompletionPort()
    loop.add_reader,loop.remove_reader=reentrant_add,reentrant_remove
    try:
        try:invoker._flights.invoke_async(loop,completion,hook,context)
        except RuntimeError as error:
            assert 'Python dispatch port closed' in str(error),str(error)
            if cleanup_failure:
                assert 'actual unregister failure' in str(error) and error.__cause__ is not None
        else:raise AssertionError('reentrantly closed port accepted hook work')
        assert calls==[] and len(installed)==1 and removed==installed,(installed,removed)
        assert invoker._flights.running_count==0 and invoker._flights.completed_count==0
    finally:
        loop.add_reader,loop.remove_reader=add,remove
        completion.close()
    assert (await invoker.invoke(hook,context)).ok and calls==[context]
asyncio.run(asyncio.wait_for(main(),5))
''')
