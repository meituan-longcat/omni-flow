"""Cross-loop shutdown ownership and physical graph admission barriers."""
import pytest
from test_python_roles import BLOCK_OLD, run_python


@pytest.mark.parametrize('first_already_running', [False, True])
def test_asyncio_shutdown_joins_native_origin_sdk_finalizers_after_public_result(first_already_running):
    run_python(BLOCK_OLD + f'\nfirst_already_running = {first_already_running!r}\n' + '''
import asyncio, gc, warnings
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.execution import ControlFlowEngine
from omni_flow.control_flow.sdk.protocol import RequestKey, ResultKind, TerminalStatus

calls, owners = [], []
async def main():
    plan = GraphParser('benchmark/control_flow/graph.py').compile()
    entered, release, first_started = asyncio.Event(), asyncio.Event(), asyncio.Event()
    async def work(value):
        entered.set()
        await release.wait()
        return {'value': value['request']}
    engine = ControlFlowEngine(plan, {'worker.interface.constant': work})
    handle = await engine.start_graph_call(RequestKey('loop', 'finalizer-tail'), 'run', {'request': 7})
    owners.append((engine, handle._context))
    async def finalize(label):
        calls.append((label, 'started'))
        try:
            if first_already_running and label == 'first':
                first_started.set()
                await asyncio.Event().wait()
            await asyncio.sleep(0)
        finally:
            calls.append((label, 'completed'))
        raise RuntimeError(label)
    handle._context.register_pre_finish_finalizer(lambda: finalize('first'))
    handle._context.register_pre_finish_finalizer(lambda: finalize('second'))
    await entered.wait()
    release.set()
    # Deliberately observe only the public result, as an asyncio.run caller
    # may do. Loop shutdown must still join the native physical SDK tail.
    results = await handle.wait()
    if first_already_running:
        await first_started.wait()
    return results

with warnings.catch_warnings(record=True) as recorded:
    warnings.simplefilter('always', RuntimeWarning)
    results = asyncio.run(main())
    gc.collect()
assert calls == [('first', 'started'), ('first', 'completed'),
                 ('second', 'started'), ('second', 'completed')]
assert not [item for item in recorded if 'never awaited' in str(item.message)]
assert results[-1].kind is ResultKind.SYSTEM_FINISH
assert results[-1].terminal_status is TerminalStatus.SUCCEEDED
engine, context = owners[0]
assert context._heavy_state_drained
assert context.request not in engine._contexts
assert context._snapshot()['drained']
''')


def test_shutdown_callers_share_exception_and_retry_without_reopening_admission():
    run_python(BLOCK_OLD + '''
from concurrent.futures import ThreadPoolExecutor
from omni_flow.control_flow import native
owner=native().RoleShutdown()
owner.begin()
with ThreadPoolExecutor(max_workers=16) as pool:
    claims=list(pool.map(lambda _:owner.claim(),range(64)))
assert sum(claim[1] for claim in claims)==1
assert all(claim[0]==1 and claim[2] is claims[0][2] for claim in claims)
try: owner.begin()
except RuntimeError as error: assert 'not accepting graph work' in str(error)
else: raise AssertionError('shutdown accepted new graph admission')
barrier=owner.drained()
assert not barrier.done() and owner.admissions==1
owner.end()
assert barrier.result(2) is None
failure=ValueError('SDK close failed')
owner.complete(1,failure)
assert claims[0][2].exception() is failure and owner.status=='failed'
generation,won,retry=owner.claim()
assert generation==2 and won and retry is not claims[0][2]
owner.complete(generation)
assert retry.result(2) is None and owner.status=='stopped'
assert owner.claim()==(2,False,retry)
''')


def test_cancelling_one_python_observer_never_cancels_shutdown_or_admission_drain():
    run_python(BLOCK_OLD + '''
import asyncio
from omni_flow.control_flow import native
async def main():
    owner=native().RoleShutdown()
    owner.begin()
    generation,won,flight=owner.claim()
    async def observe():
        return await asyncio.shield(asyncio.wrap_future(flight))
    observer=asyncio.create_task(observe())
    await asyncio.sleep(0)
    observer.cancel()
    try: await observer
    except asyncio.CancelledError: pass
    assert not flight.done()
    drained=owner.drained()
    owner.end()
    assert await asyncio.wrap_future(drained) is None
    owner.complete(generation)
    assert await observe() is None
asyncio.run(main())
''')


def test_native_close_owns_retry_and_cancelled_observers_and_late_batch_registration():
    run_python(BLOCK_OLD + '''
import asyncio
from omni_flow.control_flow import native
from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher, wrap_future
async def main():
    module=native(); loop=asyncio.get_running_loop()
    dispatcher=CallbackDispatcher(loop,module.NativeDispatchPort,module.NativeCompletionPort)
    owner=module.RoleShutdown(); admission=module.RoleAdmission();admission.open()
    resources=module.RequestResourceCoordinator()
    entered=asyncio.Event();release=asyncio.Event();calls=[]
    async def backend():
        calls.append('backend')
        entered.set()
        await release.wait()
        if calls.count('backend')==1:raise ValueError('business close failed')
    plan=module.RoleClosePlan(owner,admission,resources,backend,dispatcher,lambda:calls.append('finish'))
    owner.begin()
    first=asyncio.ensure_future(wrap_future(owner.run(plan)))
    survivor=asyncio.ensure_future(wrap_future(owner.run(plan)))
    # An admitted request may create a batch owner while shutdown waits.
    batch=module.BatchingFence();owner.register_batch(batch)
    assert not entered.is_set()
    owner.end()
    await entered.wait()
    first.cancel()
    try:await first
    except asyncio.CancelledError:pass
    assert not survivor.done() and 'finish' not in calls
    release.set()
    try:await survivor
    except RuntimeError as error:assert 'business close failed' in str(error)
    else:raise AssertionError('failed shutdown passed')
    assert owner.status=='failed' and calls==['backend']
    try:owner.begin()
    except RuntimeError:pass
    else:raise AssertionError('failed close reopened admission')
    try:owner.register_batch(module.BatchingFence())
    except RuntimeError:pass
    else:raise AssertionError('sealed batch ownership accepted new work')
    await wrap_future(owner.run(plan))
    await wrap_future(owner.run(plan))
    assert owner.status=='stopped' and calls==['backend','backend','finish']
    assert dispatcher.port.fileno()==-1
    await dispatcher.close()
asyncio.run(main())
''')


def test_native_close_joins_real_engine_tail_before_business_or_infrastructure():
    run_python(BLOCK_OLD + '''
import asyncio
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.execution import ControlFlowEngine
from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher, wrap_future
async def main():
    module=native();loop=asyncio.get_running_loop();events=[]
    started=asyncio.Event();tail=asyncio.Event();release=asyncio.Event()
    async def forward(value):
        started.set()
        try:await asyncio.Event().wait()
        finally:
            tail.set()
            await release.wait()
            events.append('physical-tail')
    graph=GraphParser('benchmark/control_flow/graph.py').compile()
    engine=ControlFlowEngine(graph,{'worker.interface.constant':forward});engine.bind_owner_loop(loop)
    handle=await engine.start_graph_call(RequestKey('shutdown','physical'),'run',{'request':1})
    await started.wait()
    dispatcher=CallbackDispatcher(loop,module.NativeDispatchPort,module.NativeCompletionPort)
    owner=module.RoleShutdown();owner.register_engine(engine)
    admission=module.RoleAdmission();admission.open()
    async def backend():events.append('backend')
    plan=module.RoleClosePlan(owner,admission,module.RequestResourceCoordinator(),backend,dispatcher,lambda:events.append('finish'))
    done=asyncio.ensure_future(wrap_future(owner.run(plan)))
    await tail.wait();await asyncio.sleep(0.01)
    assert events==[] and not done.done()
    release.set();await done
    assert events==['physical-tail','backend','finish']
    assert engine.context_count==0 and engine._dispatcher_binding.port.fileno()==-1
asyncio.run(main())
''')


def test_native_close_retries_host_failure_without_reentering_closed_business_port():
    run_python(BLOCK_OLD + """
import asyncio
from omni_flow.control_flow import native
from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher, wrap_future
async def main():
    module=native();events=[]
    dispatcher=CallbackDispatcher(asyncio.get_running_loop(),module.NativeDispatchPort,module.NativeCompletionPort)
    owner=module.RoleShutdown();admission=module.RoleAdmission();admission.open()
    async def backend():events.append('backend')
    def finish():
        events.append('finish')
        if events.count('finish')==1:raise RuntimeError('host close failed')
    plan=module.RoleClosePlan(owner,admission,module.RequestResourceCoordinator(),backend,dispatcher,finish)
    try:await wrap_future(owner.run(plan))
    except RuntimeError as error:assert 'host close failed' in str(error)
    else:raise AssertionError('host failure was suppressed')
    assert owner.status=='failed' and dispatcher.port.fileno()==-1
    await wrap_future(owner.run(plan))
    assert owner.status=='stopped' and events==['backend','finish','finish']
asyncio.run(main())
""")


def test_failed_close_binding_releases_unused_dispatcher_before_retry():
    run_python(BLOCK_OLD + '''
import asyncio
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk import role as sdk
from omni_flow.utils.native_runtime import asyncio as bridge
async def main():
    module=native();ports=[]
    role=sdk.RoleImpl('inline','',_test_mode=True);role.start()
    original_dispatcher=bridge.CallbackDispatcher
    original_plan=module.RoleClosePlan
    def dispatcher(*args,**kwargs):
        binding=original_dispatcher(*args,**kwargs);ports.append(binding.port);return binding
    def fail(*args,**kwargs):raise RuntimeError('injected close binding failure')
    bridge.CallbackDispatcher=dispatcher;module.RoleClosePlan=fail
    try:
        try:await role.stop_async()
        except RuntimeError as error:assert 'injected close binding failure' in str(error)
        else:raise AssertionError('failed native binding was accepted')
        assert role._shutdown.status=='open'
        async with asyncio.timeout(1):
            while ports[-1].fileno()>=0:await asyncio.sleep(0.005)
    finally:
        bridge.CallbackDispatcher=original_dispatcher;module.RoleClosePlan=original_plan
        await role.stop_async()
asyncio.run(main())
''')


def test_native_owned_shutdown_observer_joins_physical_failure_and_explicit_retry():
    run_python(BLOCK_OLD + '''
import asyncio
from omni_flow.control_flow import native
from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher, call_native
async def main():
    module=native();loop=asyncio.get_running_loop();events=[]
    dispatcher=CallbackDispatcher(loop,module.NativeDispatchPort,module.NativeCompletionPort)
    owner=module.RoleShutdown();admission=module.RoleAdmission();admission.open()
    entered,release=asyncio.Event(),asyncio.Event()
    async def backend():
        events.append('backend');entered.set();await release.wait()
        if events.count('backend')==1:raise ValueError('actual shutdown body failed')
    plan=module.RoleClosePlan(owner,admission,module.RequestResourceCoordinator(),backend,dispatcher,lambda:events.append('finish'))
    first=asyncio.create_task(call_native(owner.run_owned_async,module.NativeCompletionPort,plan))
    survivor=asyncio.create_task(call_native(owner.run_owned_async,module.NativeCompletionPort,plan))
    await entered.wait();first.cancel('first');await asyncio.sleep(0);first.cancel('second');await asyncio.sleep(0)
    assert events==['backend'] and not first.done() and not survivor.done()
    assert dispatcher.port.fileno()>=0 and owner.status=='stopping'
    release.set()
    try:await first
    except RuntimeError as error:
        assert 'actual shutdown body failed' in str(error)
        assert isinstance(error.__cause__,ValueError)
    else:raise AssertionError('physical shutdown failure was lost behind cancellation')
    try:await survivor
    except RuntimeError as error:
        assert 'actual shutdown body failed' in str(error)
        assert isinstance(error.__cause__,ValueError)
    else:raise AssertionError('actual shutdown failure was lost')
    assert owner.status=='failed' and events==['backend']
    await call_native(owner.run_owned_async,module.NativeCompletionPort,plan)
    assert owner.status=='stopped' and events==['backend','backend','finish']
    assert dispatcher.port.fileno()==-1
    await dispatcher.close()
asyncio.run(main())
''')


def test_owned_shutdown_rejects_observation_before_starting_original_close_plan():
    run_python(BLOCK_OLD + '''
import asyncio
from omni_flow.control_flow import native
from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher,call_native
async def main():
    module=native();loop=asyncio.get_running_loop();events=[]
    dispatcher=CallbackDispatcher(loop,module.NativeDispatchPort,module.NativeCompletionPort)
    owner=module.RoleShutdown();admission=module.RoleAdmission();admission.open()
    async def backend():events.append('backend')
    plan=module.RoleClosePlan(owner,admission,module.RequestResourceCoordinator(),backend,dispatcher,lambda:events.append('finish'))
    port=module.NativeCompletionPort();port.close()
    try:owner.run_owned_async(plan,loop,port)
    except RuntimeError as error:assert 'closed' in str(error)
    else:raise AssertionError('closed observation port admitted close')
    assert owner.status=='open' and events==[] and dispatcher.port.fileno()>=0
    await call_native(owner.run_owned_async,module.NativeCompletionPort,plan)
    assert owner.status=='stopped' and events==['backend','finish']
asyncio.run(main())
''')


def test_original_shutdown_hook_child_cannot_join_its_own_close_flight():
    run_python(BLOCK_OLD + '''
import asyncio,contextvars
from omni_flow.control_flow import native
from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher,call_native
async def main():
    module=native();loop=asyncio.get_running_loop();events=[];saved=[]
    dispatcher=CallbackDispatcher(loop,module.NativeDispatchPort,module.NativeCompletionPort)
    owner=module.RoleShutdown();admission=module.RoleAdmission();admission.open()
    entered,release=asyncio.Event(),asyncio.Event()
    async def backend():
        events.append('backend');saved.append(contextvars.copy_context())
        async def child():
            for observe in (lambda:owner.run(plan),lambda:owner.run_owned_async(plan,loop,module.NativeCompletionPort())):
                try:observe()
                except RuntimeError as error:
                    assert 'callback' in str(error);events.append('reentry-rejected')
                else:raise AssertionError('actual hook child joined its own physical close')
        await asyncio.create_task(child())
        entered.set();await release.wait();events.append('physical')
    plan=module.RoleClosePlan(owner,admission,module.RequestResourceCoordinator(),backend,dispatcher,lambda:events.append('finish'))
    closing=asyncio.create_task(call_native(owner.run_owned_async,module.NativeCompletionPort,plan))
    await entered.wait()
    assert owner.status=='stopping' and not closing.done()
    assert events==['backend','reentry-rejected','reentry-rejected'] and dispatcher.port.fileno()>=0
    release.set();await closing
    assert events==['backend','reentry-rejected','reentry-rejected','physical','finish']
    assert owner.status=='stopped' and dispatcher.port.fileno()==-1
    # Capturing callback Context does not retain an Activity or permanent ban.
    later=saved[0].run(asyncio.create_task,call_native(owner.run_owned_async,module.NativeCompletionPort,plan))
    await later
asyncio.run(main())
''')


def test_original_engine_hook_child_cannot_join_registered_role_close_flight():
    run_python(BLOCK_OLD + '''
import asyncio
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.execution import ControlFlowEngine
from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher,call_native
async def main():
    module=native();loop=asyncio.get_running_loop();events=[]
    dispatcher=CallbackDispatcher(loop,module.NativeDispatchPort,module.NativeCompletionPort)
    owner=module.RoleShutdown();admission=module.RoleAdmission();admission.open()
    entered,tail,release=asyncio.Event(),asyncio.Event(),asyncio.Event()
    async def backend():events.append('backend')
    async def forward(value):
        async def child():
            for observe in (lambda:owner.run(plan),lambda:owner.run_owned_async(plan,loop,module.NativeCompletionPort())):
                try:observe()
                except RuntimeError as error:
                    assert 'callback' in str(error);events.append('reentry-rejected')
                else:raise AssertionError('original engine callback joined its own Role close')
        await asyncio.create_task(child());entered.set()
        try:await asyncio.Event().wait()
        finally:tail.set();await release.wait();events.append('physical')
    graph=GraphParser('benchmark/control_flow/graph.py').compile()
    engine=ControlFlowEngine(graph,{'worker.interface.constant':forward});engine.bind_owner_loop(loop)
    owner.register_engine(engine)
    plan=module.RoleClosePlan(owner,admission,module.RequestResourceCoordinator(),backend,dispatcher,lambda:events.append('finish'))
    handle=await engine.start_graph_call(RequestKey('shutdown','engine-child'),'run',{'request':1})
    await entered.wait()
    assert owner.status=='open' and events==['reentry-rejected','reentry-rejected']
    closing=asyncio.create_task(call_native(owner.run_owned_async,module.NativeCompletionPort,plan))
    await tail.wait();await asyncio.sleep(0)
    assert events==['reentry-rejected','reentry-rejected'] and not closing.done()
    release.set();await closing
    assert events==['reentry-rejected','reentry-rejected','physical','backend','finish']
    assert owner.status=='stopped' and engine.context_count==0
    assert engine._dispatcher_binding.port.fileno()==-1 and dispatcher.port.fileno()==-1
asyncio.run(main())
''')


def test_owned_shutdown_rejects_self_registration_without_losing_accepted_initializers():
    run_python(BLOCK_OLD + '''
import asyncio
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.execution import ControlFlowEngine
from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher,call_native
async def main():
    module=native();loop=asyncio.get_running_loop();events=[];observations=[]
    dispatcher=CallbackDispatcher(loop,module.NativeDispatchPort,module.NativeCompletionPort)
    owner=module.RoleShutdown();admission=module.RoleAdmission();admission.open()
    async def backend():events.append('backend')
    async def forward(value):
        # Keep the existing original admission barrier pending. Engine close
        # cannot seal registration later in its pipeline during this window.
        pending=owner.run_owned_async(plan,loop,module.NativeCompletionPort())
        observations.append(pending)
        try:owner.register_engine(engine)
        except RuntimeError as error:assert 'callback' in str(error);events.append('self-registration-rejected')
        else:events.append('registered-after-close')
        # Ordinary already-admitted initialization is still owned by the same
        # native close pipeline until the original admission barrier drains.
        owner.register_batch(module.BatchingFence())
        owner.end()
        # Do not actually await this self-owned close on the red version: the
        # successful registration above already proves its self-wait window.
        return {'value':value['request']}
    graph=GraphParser('benchmark/control_flow/graph.py').compile()
    engine=ControlFlowEngine(graph,{'worker.interface.constant':forward});engine.bind_owner_loop(loop)
    plan=module.RoleClosePlan(owner,admission,module.RequestResourceCoordinator(),backend,dispatcher,lambda:events.append('finish'))
    owner.begin()
    handle=await engine.start_graph_call(RequestKey('shutdown','late-registration'),'run',{'request':1})
    await handle.wait()
    await call_native(owner.run_owned_async,module.NativeCompletionPort,plan)
    await engine.close()
    assert events==['self-registration-rejected','backend','finish'],events
    assert owner.status=='stopped' and dispatcher.port.fileno()==-1
asyncio.run(main())
''')


def test_original_admitted_initializer_registers_engine_before_shutdown_drains_it():
    run_python(BLOCK_OLD + '''
import asyncio
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.execution import ControlFlowEngine
from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher,call_native
async def main():
    module=native();loop=asyncio.get_running_loop();events=[]
    dispatcher=CallbackDispatcher(loop,module.NativeDispatchPort,module.NativeCompletionPort)
    owner=module.RoleShutdown();admission=module.RoleAdmission();admission.open()
    entered,tail,release=asyncio.Event(),asyncio.Event(),asyncio.Event()
    async def backend():events.append('backend')
    async def forward(value):
        entered.set()
        try:await asyncio.Event().wait()
        finally:tail.set();await release.wait();events.append('physical')
    graph=GraphParser('benchmark/control_flow/graph.py').compile()
    engine=ControlFlowEngine(graph,{'worker.interface.constant':forward});engine.bind_owner_loop(loop)
    handle=await engine.start_graph_call(RequestKey('shutdown','accepted-init'),'run',{'request':1})
    await entered.wait()
    owner.begin()
    plan=module.RoleClosePlan(owner,admission,module.RequestResourceCoordinator(),backend,dispatcher,lambda:events.append('finish'))
    closing=asyncio.create_task(call_native(owner.run_owned_async,module.NativeCompletionPort,plan))
    async with asyncio.timeout(2):
        while owner.status=='open':await asyncio.sleep(0)
    # This is the original SDK initialization contract: its admission was
    # accepted before shutdown. Registration transfers the original engine
    # to the same close owner, instead of rejecting a constructed live owner.
    owner.register_engine(engine)
    owner.register_batch(module.BatchingFence())
    owner.end()
    await tail.wait();await asyncio.sleep(0)
    assert events==[] and not closing.done() and engine.context_count==1
    release.set();await closing
    assert events==['physical','backend','finish'] and owner.status=='stopped'
    assert engine.context_count==0 and engine._dispatcher_binding.port.fileno()==-1
    assert dispatcher.port.fileno()==-1
asyncio.run(main())
''')


@pytest.mark.parametrize('registered_first', [False, True])
def test_original_batch_callback_child_cannot_join_or_register_its_own_role_close(registered_first):
    run_python(BLOCK_OLD + f'\nregistered_first={registered_first!r}\n' + '''
import asyncio
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.batching import DynamicBatchingManager
from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher,call_native
async def main():
    module=native();loop=asyncio.get_running_loop();events=[];observations=[]
    dispatcher=CallbackDispatcher(loop,module.NativeDispatchPort,module.NativeCompletionPort)
    owner=module.RoleShutdown();admission=module.RoleAdmission();admission.open()
    async def backend():events.append('backend')
    async def forward(batch):
        async def child():
            if registered_first:
                for observe in (lambda:owner.run(plan),lambda:owner.run_owned_async(plan,loop,module.NativeCompletionPort())):
                    try:observations.append(observe())
                    except RuntimeError as error:assert 'callback' in str(error);events.append('join-rejected')
                    else:events.append('self-join-accepted')
            else:
                # The batch is not a close participant yet, so starting an
                # unrelated Role close is legal. Adding ourselves afterward
                # must not turn that accepted observation into a self-wait.
                observations.append(owner.run_owned_async(plan,loop,module.NativeCompletionPort()))
                try:owner.register_batch(manager._native)
                except RuntimeError as error:assert 'callback' in str(error);events.append('registration-rejected')
                else:events.append('self-registration-accepted')
        await asyncio.create_task(child())
        owner.end()
        return {key:{'value':inputs} for key,(_meta,inputs) in batch.items()}
    manager=DynamicBatchingManager('actual-business-batch',forward,max_batch_size=1,max_wait_ms=0,loop=loop)
    if registered_first:owner.register_batch(manager._native)
    plan=module.RoleClosePlan(owner,admission,module.RequestResourceCoordinator(),backend,dispatcher,lambda:events.append('finish'))
    owner.begin()
    pending=manager.enqueue_request(RequestKey('shutdown','batch-reentry'),None,7,loop)
    try:await pending
    except asyncio.CancelledError:pass
    await call_native(owner.run_owned_async,module.NativeCompletionPort,plan)
    await manager.close()
    expected=['join-rejected','join-rejected'] if registered_first else ['registration-rejected']
    assert events==[*expected,'backend','finish'],events
    assert owner.status=='stopped' and manager.active_input_count==0
    assert manager._callback_host.closed and dispatcher.port.fileno()==-1
asyncio.run(main())
''')


def test_batch_close_capability_expires_per_invocation_and_allows_external_late_init():
    run_python(BLOCK_OLD + '''
import asyncio,contextvars
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.batching import DynamicBatchingManager
from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher,call_native
async def main():
    module=native();loop=asyncio.get_running_loop();events=[];contexts=[]
    dispatcher=CallbackDispatcher(loop,module.NativeDispatchPort,module.NativeCompletionPort)
    owner=module.RoleShutdown();admission=module.RoleAdmission();admission.open()
    entered,release=asyncio.Event(),asyncio.Event()
    async def backend():events.append('backend')
    async def forward(batch):
        value=next(iter(batch.values()))[1]
        if value==1:contexts.append(contextvars.copy_context())
        else:entered.set();await release.wait();events.append('physical')
        return {key:{'value':inputs} for key,(_meta,inputs) in batch.items()}
    manager=DynamicBatchingManager('actual-late-batch',forward,max_batch_size=1,max_wait_ms=0,loop=loop)
    assert await manager.enqueue_request(RequestKey('shutdown','first'),None,1,loop)=={'value':1}
    async with asyncio.timeout(2):
        while manager.active_input_count:await asyncio.sleep(0)
    pending=manager.enqueue_request(RequestKey('shutdown','second'),None,2,loop)
    await entered.wait()
    owner.begin()
    plan=module.RoleClosePlan(owner,admission,module.RequestResourceCoordinator(),backend,dispatcher,lambda:events.append('finish'))
    closing=contexts[0].run(asyncio.create_task,call_native(owner.run_owned_async,module.NativeCompletionPort,plan))
    async with asyncio.timeout(2):
        while owner.status=='open':await asyncio.sleep(0)
    # This is external admitted initialization, not a callback of this active
    # invocation. It stays legal even though both use the same physical loop.
    owner.register_batch(manager._native);owner.end()
    await asyncio.sleep(0)
    assert events==[] and not closing.done() and manager.active_input_count==1
    release.set()
    try:await pending
    except asyncio.CancelledError:pass
    await closing
    assert events==['physical','backend','finish'] and owner.status=='stopped'
    assert manager.active_input_count==0 and manager._callback_host.closed
asyncio.run(main())
''')


def test_batch_callback_can_close_an_unrelated_registered_owner_on_same_loop():
    run_python(BLOCK_OLD + '''
import asyncio
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.batching import DynamicBatchingManager
from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher,call_native
async def main():
    module=native();loop=asyncio.get_running_loop();events=[]
    dispatcher=CallbackDispatcher(loop,module.NativeDispatchPort,module.NativeCompletionPort)
    other=module.RoleShutdown();admission=module.RoleAdmission();admission.open()
    async def backend():events.append('backend')
    async def unused(batch):raise AssertionError('unrelated empty owner ran compute')
    target=DynamicBatchingManager('other-owner',unused,max_batch_size=1,max_wait_ms=0,loop=loop)
    other.register_batch(target._native)
    plan=module.RoleClosePlan(other,admission,module.RequestResourceCoordinator(),backend,dispatcher,lambda:events.append('finish'))
    async def source_body(batch):
        # Same event loop, actual different batch owner. No global-loop ban.
        await asyncio.create_task(call_native(other.run_owned_async,module.NativeCompletionPort,plan))
        return {key:{'value':inputs} for key,(_meta,inputs) in batch.items()}
    source=DynamicBatchingManager('source-owner',source_body,max_batch_size=1,max_wait_ms=0,loop=loop)
    assert await source.enqueue_request(RequestKey('shutdown','different-owner'),None,9,loop)=={'value':9}
    await source.close()
    assert events==['backend','finish'] and other.status=='stopped'
    assert target._callback_host.closed and source._callback_host.closed
asyncio.run(main())
''')


def test_role_close_refuses_unconfirmed_original_forward_before_any_close_stage():
    run_python(BLOCK_OLD + r'''
import asyncio,gc,weakref
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.execution import ControlFlowEngine
from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.utils.native_runtime import asyncio as bridge
from omni_flow.utils.native_runtime.errors import EngineTerminalUnconfirmed
async def main():
    module=native();loop=asyncio.get_running_loop();events=[];references=[]
    dispatcher=bridge.CallbackDispatcher(loop,module.NativeDispatchPort,module.NativeCompletionPort)
    owner=module.RoleShutdown();admission=module.RoleAdmission();admission.open()
    entered,finalizing,release=asyncio.Event(),asyncio.Event(),asyncio.Event()
    async def backend():events.append('backend')
    async def forward(inputs):
        entered.set()
        try:await asyncio.Event().wait()
        finally:finalizing.set();await release.wait();events.append('actual finally')
    async def release_resources():events.append('resource release')
    engine=ControlFlowEngine(GraphParser('benchmark/control_flow/graph.py').compile(),
                             {'worker.interface.constant':forward})
    engine.bind_owner_loop(loop);owner.register_engine(engine)
    plan=module.RoleClosePlan(owner,admission,module.RequestResourceCoordinator(),backend,dispatcher,
                              lambda:events.append('infrastructure finish'))
    adapter=bridge.create_python_task
    class Opaque:
        def __init__(self,task):self.task=task
        def add_done_callback(self,*args,**kwargs):raise AssertionError('unverified registration was invoked')
        def cancel(self):return self.task.cancel()
    def opaque_task(coroutine,on_failure):
        previous=loop.get_task_factory();loop.set_task_factory(asyncio.eager_task_factory)
        try:task=adapter(coroutine,on_failure)
        finally:loop.set_task_factory(previous)
        references.append(weakref.ref(task));return Opaque(task)
    bridge.create_python_task=opaque_task
    try:
        handle=await engine.start_graph_call(RequestKey('owned-close','unconfirmed-forward'),'run',{'request':1})
        handle.register_pre_finish_finalizer(release_resources)
        await entered.wait();await finalizing.wait()
        bridge.create_python_task=adapter
        engine_fd,role_fd=engine._dispatcher_binding.port.fileno(),dispatcher.port.fileno()
        for observe in (lambda:owner.run(plan),
                        lambda:owner.run_owned_async(plan,loop,module.NativeCompletionPort())):
            try:observe()
            except EngineTerminalUnconfirmed:pass
            else:raise AssertionError('Role entered close with an uncertified physical completion')
            assert owner.status=='open' and events==[]
        assert engine._dispatcher_binding.port.fileno()==engine_fd and dispatcher.port.fileno()==role_fd
        gc.collect();assert references[0]() is not None
        release.set()
        while not references[0]().done():await asyncio.sleep(0)
        assert events==['actual finally']
        # Completion of a private inner Task cannot certify the opaque provider.
        # The original Activity/resource finalizer and both FD owners remain.
        try:owner.run(plan)
        except EngineTerminalUnconfirmed:pass
        else:raise AssertionError('Role guessed completion from a private Task')
        assert owner.status=='open' and events==['actual finally']
        assert engine._dispatcher_binding.port.fileno()==engine_fd and dispatcher.port.fileno()==role_fd
    finally:release.set();bridge.create_python_task=adapter
# A rejected opaque receipt is intentionally not a successful shutdown.
# asyncio.run would cancel/join every retained SDK observer and wait forever for
# that unknown physical receipt. Keep this isolated negative's original loop
# and owners intact; no observer/Activity is force-completed or dropped.
loop=asyncio.new_event_loop();asyncio.set_event_loop(loop)
loop.run_until_complete(asyncio.wait_for(main(),8))
''')


def test_actual_llm_backend_uses_native_role_close_plan():
    run_python(BLOCK_OLD + '''
import asyncio
from types import SimpleNamespace
from omni_flow.control_flow.sdk.role import RoleImpl
from omni_flow.compute_flow.llm.llm_backend import LlmBackend
async def main():
    calls=[]
    async def close_backend():calls.append('backend')
    role=object.__new__(LlmBackend)
    RoleImpl.__init__(role,'inline','',_test_mode=True)
    role._engine_adapter=SimpleNamespace(engine=object(), close=close_backend)
    role.start()
    await role.stop_async()
    await role.stop_async()
    assert role._shutdown.status=='stopped'
    role.stop()
    assert calls==['backend'], calls
asyncio.run(main())
''')
