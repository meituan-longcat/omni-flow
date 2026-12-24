"""Mandatory Python callback/context boundaries over native GP lease scopes."""
from test_python_roles import BLOCK_OLD, run_python
import ast
from pathlib import Path

BOOT = '''
import asyncio, contextvars, threading
from types import SimpleNamespace
from omni_flow.control_flow.sdk.resources import global_param_groups_lifecycle, session_global_params_lifecycle
from omni_flow.control_flow.sdk.protocol import RequestKey
_lease_dispatcher = None
def lease_callbacks(apply):
    global _lease_dispatcher
    from omni_flow.control_flow import native
    from omni_flow.utils.native_runtime import asyncio as bridge_asyncio
    if _lease_dispatcher is None:
        _lease_dispatcher=bridge_asyncio.CallbackDispatcher(asyncio.get_running_loop(),native().NativeDispatchPort,native().NativeCompletionPort)
    return dict(apply=apply,dispatcher=_lease_dispatcher.port)
async def lease_test_main(main):
    try:return await main()
    finally:
        if _lease_dispatcher is not None:await _lease_dispatcher.close()
def role(rpc):
    return SimpleNamespace(_timeline=SimpleNamespace(enabled=lambda:False),
        memory_manager=SimpleNamespace(session_global_params_lifecycle_async=rpc))
'''


def test_existing_group_sdk_factory_preserves_the_original_request_identity():
    source = Path(__file__).resolve().parents[2] / 'control_flow/tests/fixtures/reference_cases/test_roles_facade.py'
    code = source.read_text()
    function = next(item for item in ast.parse(code).body if isinstance(item, ast.FunctionDef)
                    and item.name == 'test_global_parameter_groups_share_the_original_request_identity')
    run_python(BLOCK_OLD + BOOT + '''
from contextlib import asynccontextmanager
from omni_flow.control_flow.sdk.role import RoleImpl
''' + ast.get_source_segment(code, function) + '\n' + function.name + '()\n')


def test_managed_scope_cancellation_waits_for_physical_enter_cleanup():
    run_python(BLOCK_OLD + BOOT + '''
from contextlib import asynccontextmanager
async def main():
    entered=asyncio.Event();draining=asyncio.Event();allow=asyncio.Event();calls=[]
    class Scope:
        @asynccontextmanager
        async def _session_global_params_lifecycle(self,**kw):
            calls.append('enter');entered.set()
            try:
                await asyncio.Event().wait()
                yield
            finally:
                draining.set();await allow.wait();calls.append('drained')
    async def use():
        async with global_param_groups_lifecycle(Scope(),request=RequestKey('s','scope'),resources=[(['a'],[])],ttl_ms=1):
            raise AssertionError('cancelled scope entered body')
    task=asyncio.create_task(use());await asyncio.wait_for(entered.wait(),1)
    task.cancel();await asyncio.wait_for(draining.wait(),1)
    task.cancel();await asyncio.sleep(0);assert not task.done()
    allow.set()
    try:await asyncio.wait_for(task,1)
    except asyncio.CancelledError:pass
    else:raise AssertionError('scope cancellation was lost')
    assert calls==['enter','drained'],calls
asyncio.run(lease_test_main(main))
''')


def test_overall_managed_scope_enters_without_global_parameter_resources():
    run_python(BLOCK_OLD + BOOT + '''
from contextlib import asynccontextmanager
from omni_flow.control_flow.sdk.resources import _managed_scope_callbacks, _physical_wait, _coordinator
import json
async def main():
    request=RequestKey('s','empty-managed');calls=[]
    @asynccontextmanager
    async def scope():
        calls.append('enter')
        try:yield
        finally:calls.append('exit')
    manager=scope();context=contextvars.copy_context();loop=asyncio.get_running_loop()
    from omni_flow.utils.native_runtime import asyncio as bridge_asyncio
    from omni_flow.control_flow import native
    dispatcher=bridge_asyncio.CallbackDispatcher(loop,native().NativeDispatchPort,native().NativeCompletionPort)
    def prepare(_spec):return _managed_scope_callbacks(manager,context,loop,dispatcher)
    prepare._native_managed_scope=True
    handle=_coordinator().begin_group(([dict(request=(request),param_names=[],subscribers=[],ttl_ms=1)]),prepare)
    await _physical_wait(handle,handle.wait_acquired());assert calls==['enter']
    await asyncio.sleep(.01);assert calls==['enter']
    await _physical_wait(handle,handle.finish());assert calls==['enter','exit']
    await dispatcher.close()
asyncio.run(lease_test_main(main))
''')


def test_group_scope_keeps_caller_context_enters_in_order_and_closes_in_reverse_order():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    marker=contextvars.ContextVar('caller');marker.set('original')
    calls=[]
    async def rpc(**kw):
        assert marker.get()=='original'
        calls.append((kw['action'],kw['param_names']))
        return True
    async with global_param_groups_lifecycle(role(rpc),request=RequestKey('s','g'),
            resources=[(['a'],[]),([],[]),(['b'],[])]):
        assert calls==[('acquire',['a']),('acquire',['b'])]
    assert calls==[('acquire',['a']),('acquire',['b']),('release',['b']),('release',['a'])]
asyncio.run(lease_test_main(main))
''')


def test_group_cancelled_second_acquire_drains_all_entered_owners_and_skips_third():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    entered=asyncio.Event();allow=asyncio.Event();calls=[]
    async def rpc(**kw):
        calls.append((kw['action'],kw['param_names']))
        if kw['action']=='acquire' and kw['param_names']==['b']:
            entered.set();await asyncio.wait_for(allow.wait(),2)
        return True
    async def use():
        async with global_param_groups_lifecycle(role(rpc),request=RequestKey('s','g'),
                resources=[(['a'],[]),(['b'],[]),(['c'],[])]):
            raise AssertionError('cancelled group entered its body')
    task=asyncio.create_task(use())
    await asyncio.wait_for(entered.wait(),1)
    task.cancel();await asyncio.sleep(0);task.cancel();await asyncio.sleep(0)
    assert not task.done()
    allow.set()
    try:await task
    except asyncio.CancelledError:pass
    else:raise AssertionError('cancelled acquisition completed normally')
    assert calls==[('acquire',['a']),('acquire',['b']),('release',['b']),('release',['a'])],calls
asyncio.run(lease_test_main(main))
''')


def test_group_failed_acquire_preserves_original_python_exception_and_rolls_back_previous():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    failure=ValueError('original MM failure');calls=[]
    async def rpc(**kw):
        calls.append((kw['action'],kw['param_names']))
        if kw['action']=='acquire' and kw['param_names']==['b']:raise failure
        return True
    try:
        async with global_param_groups_lifecycle(role(rpc),request=RequestKey('s','g'),
                resources=[(['a'],[]),(['b'],[]),(['c'],[])]):
            raise AssertionError('failed acquisition entered body')
    except ValueError as error:assert error is failure
    else:raise AssertionError('MM exception lost')
    assert calls==[('acquire',['a']),('acquire',['b']),('release',['a'])],calls
asyncio.run(lease_test_main(main))
''')


def test_async_lease_loss_hook_runs_on_caller_loop_and_retains_context():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    marker=contextvars.ContextVar('lease');marker.set('caller')
    loop_thread=threading.get_ident();lost=asyncio.Event();calls=[]
    async def rpc(**kw):
        calls.append(kw['action'])
        return len(calls)==1 or kw['action']=='release'
    async def on_lost():
        assert threading.get_ident()==loop_thread
        assert marker.get()=='caller'
        await asyncio.sleep(0);lost.set()
    try:
        async with session_global_params_lifecycle(role(rpc),request=RequestKey('s','g'),
                param_names=['a'],ttl_ms=6,on_lease_lost=on_lost):
            await asyncio.wait_for(lost.wait(),1)
    except RuntimeError as error:assert 'lease lost' in str(error)
    else:raise AssertionError('lost lease not surfaced')
    assert calls==['acquire','renew','acquire','release'],calls
asyncio.run(lease_test_main(main))
''')


def test_cancelled_renewal_is_suppressed_and_release_base_exception_keeps_identity():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    renewal=threading.Event();calls=[]
    async def rpc(**kw):
        calls.append(kw['action'])
        if kw['action']=='renew':renewal.set();raise asyncio.CancelledError
        return True
    async with session_global_params_lifecycle(role(rpc),request=RequestKey('s','g'),param_names=['a'],ttl_ms=6):
        assert await asyncio.to_thread(renewal.wait,1)
    assert calls==['acquire','renew','release'],calls
    class PhysicalExit(BaseException):pass
    failure=PhysicalExit('release owner');calls=[]
    async def releasing(**kw):
        calls.append(kw['action'])
        if kw['action']=='release':raise failure
        return True
    try:
        async with session_global_params_lifecycle(role(releasing),request=RequestKey('s','g2'),param_names=['a']):pass
    except PhysicalExit as error:assert error is failure
    else:raise AssertionError('BaseException suppressed like an ordinary release error')
    assert calls==['acquire','release'],calls
asyncio.run(lease_test_main(main))
''')


def test_role_origin_and_remote_boundary_share_owner_and_retire_before_completion():
    run_python(BLOCK_OLD + BOOT + '''
import json
from omni_flow.control_flow._native import RoleLeaseBoundary
async def main():
    boundary=RoleLeaseBoundary();request=RequestKey('s','g');calls=[]
    specs=([dict(request=(request),param_names=['a'],subscribers=[])])
    def prepare(raw):
        assert isinstance(raw, dict) and type(raw['request']) is RequestKey
        assert raw['request'] == request and raw['param_names'] == ['a']
        async def apply(action,subscribers):
            assert isinstance(subscribers, list)
            calls.append(action)
            return True
        return lease_callbacks(apply)
    origin=boundary.prepare_origin(request,specs,prepare)
    assert (await asyncio.wrap_future(origin.wait_acquired()))['ok']
    async def acquire():
        handle=boundary.prepare_origin(request,specs,prepare)
        assert (await asyncio.wrap_future(handle.wait_acquired()))['ok']
    await asyncio.gather(*(acquire() for _ in range(32)))
    assert calls==['acquire'] and boundary.active_count==boundary.physical_count==boundary.callback_owner_count==1
    result=(await asyncio.wrap_future(boundary.finish_future(request)))
    assert result['ok'] and boundary.active_count==boundary.physical_count==boundary.callback_owner_count==0
    assert calls==['acquire','release']
asyncio.run(lease_test_main(main))
''')


def test_role_boundary_close_drains_after_python_future_cancel_and_keeps_original_error():
    run_python(BLOCK_OLD + BOOT + '''
import json,time
from omni_flow.control_flow._native import RoleLeaseBoundary
async def main():
    boundary=RoleLeaseBoundary();request=RequestKey('s','g');gate=asyncio.Event();entered=asyncio.Event();calls=[]
    specs=([dict(request=(request),param_names=['a'],subscribers=[])])
    def prepare(raw):
        async def apply(action,subscribers):
            calls.append(action)
            if action=='acquire':entered.set();await asyncio.wait_for(gate.wait(),2)
            return True
        return lease_callbacks(apply)
    handle=boundary.prepare_origin(request,specs,prepare)
    await asyncio.wait_for(entered.wait(),1)
    close=boundary.finish_future(request);assert close.cancel()
    gate.set()
    await asyncio.to_thread(boundary.finish,request)
    assert calls==['acquire','release'] and boundary.active_count==boundary.physical_count==0
    failure=ValueError('physical MM identity')
    def failed(raw):
        async def apply(action,subscribers):raise failure
        return lease_callbacks(apply)
    from omni_flow.control_flow.sdk.resources import _physical_wait
    handle=boundary.prepare_origin(request,specs,failed)
    try:await _physical_wait(handle,handle.wait_acquired())
    except ValueError as error:assert error is failure
    else:raise AssertionError('original error lost')
    await asyncio.to_thread(boundary.finish,request)
    assert boundary.active_count==boundary.physical_count==0
asyncio.run(lease_test_main(main))
''')


def test_managed_group_exit_receives_body_exception_and_outer_scope_can_suppress_it():
    run_python(BLOCK_OLD+BOOT+'''
async def main():
    body=ValueError('body');seen=[]
    class Scope:
        def __init__(self,name):self.name=name
        async def __aenter__(self):return self
        async def __aexit__(self,kind,error,traceback):
            seen.append((self.name,kind,error,traceback))
            return self.name=='outer'
    class Role:
        def _session_global_params_lifecycle(self,**kw):return Scope(kw['param_names'][0])
    async with global_param_groups_lifecycle(Role(),request=RequestKey('s','exit'),resources=[(['outer'],[]),(['inner'],[])]):
        raise body
    assert [name for name,_,_,_ in seen]==['inner','outer']
    assert all(kind is ValueError and error is body and traceback is not None for _,kind,error,traceback in seen)
asyncio.run(lease_test_main(main))
''')


def test_managed_group_exit_replacement_exception_context_and_outer_suppression():
    run_python(BLOCK_OLD+BOOT+'''
async def main():
    body=ValueError('body');replacement=RuntimeError('exit');seen=[]
    class Scope:
        def __init__(self,name):self.name=name
        async def __aenter__(self):return self
        async def __aexit__(self,kind,error,traceback):
            seen.append((self.name,error))
            if self.name=='inner':raise replacement
            assert kind is RuntimeError and error is replacement
            assert error.__context__ is body
            return True
    class Role:
        def _session_global_params_lifecycle(self,**kw):return Scope(kw['param_names'][0])
    async with global_param_groups_lifecycle(Role(),request=RequestKey('s','replace'),resources=[(['outer'],[]),(['inner'],[])]):raise body
    assert seen==[('inner',body),('outer',replacement)]
asyncio.run(lease_test_main(main))
''')


def test_managed_group_exit_preserves_unsuppressed_original_and_release_error_identity():
    run_python(BLOCK_OLD+BOOT+'''
async def main():
    body=ValueError('body');release=KeyboardInterrupt('release')
    class Scope:
        def __init__(self,fail):self.fail=fail
        async def __aenter__(self):return self
        async def __aexit__(self,kind,error,traceback):
            assert kind is ValueError and error is body
            if self.fail:raise release
            return False
    class Role:
        def __init__(self,fail):self.fail=fail
        def _session_global_params_lifecycle(self,**kw):return Scope(self.fail)
    for fail in (False,True):
        try:
            async with global_param_groups_lifecycle(Role(fail),request=RequestKey('s',str(fail)),resources=[(['p'],[])]):raise body
        except BaseException as error:assert error is (release if fail else body)
        else:raise AssertionError('unsuppressed exception lost')
asyncio.run(lease_test_main(main))
''')


def test_managed_scope_enter_and_exit_keep_one_sdk_task_and_context_token():
    run_python(BLOCK_OLD+BOOT+'''
async def main():
    marker=contextvars.ContextVar('scope-marker');marker.set('caller');seen=[]
    class Scope:
        async def __aenter__(self):
            assert marker.get()=='caller';self.task=asyncio.current_task();self.token=marker.set('inside');seen.append('enter')
        async def __aexit__(self,*exc):
            assert asyncio.current_task() is self.task
            assert marker.get()=='inside';marker.reset(self.token);seen.append('exit')
    class Role:
        def _session_global_params_lifecycle(self,**kw):return Scope()
    async with global_param_groups_lifecycle(Role(),request=RequestKey('s','context'),resources=[(['p'],[])]):pass
    assert seen==['enter','exit'] and marker.get()=='caller'
asyncio.run(lease_test_main(main))
''')


def test_managed_scope_context_mutations_are_visible_to_the_caller_body():
    run_python(BLOCK_OLD+BOOT+'''
async def main():
    marker=contextvars.ContextVar('scope-body',default=0)
    task=asyncio.current_task();seen=[]
    class Scope:
        async def __aenter__(self):
            assert asyncio.current_task() is task
            self.token=marker.set(1)
        async def __aexit__(self,*exc):
            assert asyncio.current_task() is task
            assert marker.get()==1
            marker.reset(self.token)
    class Role:
        def _session_global_params_lifecycle(self,**kw):return Scope()
    async with global_param_groups_lifecycle(Role(),request=RequestKey('s','body-context'),resources=[(['p'],[])]):
        assert marker.get()==1
    assert marker.get()==0
asyncio.run(lease_test_main(main))
''')


def test_nested_managed_scope_factories_and_exits_share_the_caller_context():
    run_python(BLOCK_OLD+BOOT+'''
async def main():
    marker=contextvars.ContextVar('nested-scope-body',default=0);seen=[]
    class Scope:
        def __init__(self,n):self.n=n;seen.append(('factory',n,marker.get()))
        async def __aenter__(self):
            seen.append(('enter',self.n,marker.get()));self.token=marker.set(self.n)
        async def __aexit__(self,*exc):
            seen.append(('exit',self.n,marker.get()));marker.reset(self.token)
    class Role:
        def _session_global_params_lifecycle(self,**kw):return Scope(int(kw['param_names'][0]))
    async with global_param_groups_lifecycle(Role(),request=RequestKey('s','nested-context'),resources=[(['1'],[]),(['2'],[])]):
        assert marker.get()==2
    assert marker.get()==0
    assert seen==[('factory',1,0),('enter',1,0),('factory',2,1),('enter',2,1),('exit',2,2),('exit',1,1)],seen
asyncio.run(lease_test_main(main))
''')


def test_native_sdk_stop_before_command_delivery_does_not_start_the_sdk_scope():
    run_python(BLOCK_OLD+BOOT+'''
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.resources import _drive_sdk_command
async def main():
    mailbox=native().LeaseSdkMailbox();mailbox.bind(asyncio.current_task(),asyncio.get_running_loop());calls=[]
    def factory():calls.append('factory');raise AssertionError('cancelled queued SDK scope started')
    scope=mailbox.scope(factory,{})
    def enter():
        try:scope.enter()
        except BaseException as error:return error
        raise AssertionError('cancelled SDK entry succeeded')
    worker=asyncio.create_task(asyncio.to_thread(enter))
    await asyncio.wrap_future(mailbox.ready())
    mailbox.cancel_active()
    command=mailbox.pop();assert command.cancel_requested
    await _drive_sdk_command(command)
    assert isinstance(await asyncio.wait_for(worker,1),asyncio.CancelledError)
    assert calls==[]
    mailbox.clear()
asyncio.run(lease_test_main(main))
''')


def test_drive_sdk_command_exits_promptly_when_inner_future_is_cancelled():
    import asyncio
    from omni_flow.control_flow.sdk.resources import _drive_sdk_command

    async def main():
        completed = []

        class _Cmd:
            cancel_requested = False
            is_exit = False
            kwargs = {}

            def factory(self):
                class _Scope:
                    async def __aenter__(self):
                        fut = asyncio.get_running_loop().create_future()
                        fut.cancel()
                        return await fut

                return _Scope()

            def cancellation(self):
                return False

            def complete(self, **kw):
                completed.append(kw)

        await asyncio.wait_for(_drive_sdk_command(_Cmd()), timeout=1.0)
        assert len(completed) == 1
        assert isinstance(completed[0].get("error"), asyncio.CancelledError)

    asyncio.run(main())


def test_lease_error_reporting_and_renewal_import_can_reenter_the_actual_error_owner():
    run_python(BLOCK_OLD + BOOT + '''
import builtins, sys
from omni_flow.control_flow import native
async def main():
    coordinator = native().SessionLeaseCoordinator()
    from omni_flow.utils.native_runtime import asyncio as bridge_asyncio
    dispatcher = bridge_asyncio.CallbackDispatcher(asyncio.get_running_loop(), native().NativeDispatchPort, native().NativeCompletionPort)
    failure = ValueError('physical release reporting')
    actions, reports = [], []
    async def apply(action, subscribers):
        actions.append((action, threading.get_ident()))
        if action == 'release': raise failure
        return True
    request = RequestKey('reentrant', 'report')
    handle = coordinator.begin(dict(request=request, param_names=['a'], subscribers=[]), apply, dispatcher.port)
    assert (await asyncio.wrap_future(handle.wait_acquired()))['ok']
    original_hook = sys.excepthook
    def report(kind, value, traceback):
        assert value is failure
        # This reads the same error ledger as release_failed. It must be free
        # while the actual Python report hook is running.
        try: handle.raise_error('report observer')
        except RuntimeError as caught: assert str(caught) == 'report observer'
        else: raise AssertionError('missing error lookup unexpectedly succeeded')
        reports.append((value, threading.get_ident()))
    sys.excepthook = report
    try:
        assert (await asyncio.wait_for(asyncio.wrap_future(handle.finish()), 5))['ok']
    finally:
        sys.excepthook = original_hook
    assert [action for action, _ in actions] == ['acquire', 'release']
    assert len(reports) == 1 and reports[0][0] is failure
    assert reports[0][1] != threading.get_ident()  # original native driver report
    assert coordinator.active_count == 0

    observed_import = threading.Event()
    renewal = asyncio.CancelledError('physical renewal cancellation')
    allow_renewal = asyncio.Event()
    actions = []
    async def renew(action, subscribers):
        actions.append(action)
        if action == 'renew':
            await asyncio.wait_for(allow_renewal.wait(), 5)
            raise renewal
        return True
    handle = coordinator.begin(dict(request=RequestKey('reentrant', 'renew'),
        param_names=['a'], subscribers=[], ttl_ms=6), renew, dispatcher.port)
    assert (await asyncio.wrap_future(handle.wait_acquired()))['ok']
    original_import = builtins.__import__
    def importing(name, *args, **kwargs):
        if name == 'asyncio' and threading.get_ident() != owner:
            try: handle.raise_error('renew observer')
            except RuntimeError as caught: assert str(caught) == 'renew observer'
            else: raise AssertionError('missing renewal lookup unexpectedly succeeded')
            observed_import.set()
        return original_import(name, *args, **kwargs)
    owner = threading.get_ident()
    builtins.__import__ = importing
    allow_renewal.set()
    try:
        assert await asyncio.to_thread(observed_import.wait, 5)
        assert (await asyncio.wait_for(asyncio.wrap_future(handle.finish()), 5))['ok']
    finally:
        builtins.__import__ = original_import
    assert actions == ['acquire', 'renew', 'release']
    assert coordinator.active_count == 0
    await dispatcher.close()
asyncio.run(lease_test_main(main))
''')


def test_replacing_actual_managed_exit_error_drops_previous_python_owner_outside_lock():
    run_python(BLOCK_OLD + BOOT + '''
import gc
from omni_flow.control_flow import native
async def main():
    gc.disable()
    coordinator = native().SessionLeaseCoordinator()
    from omni_flow.utils.native_runtime import asyncio as bridge_asyncio
    dispatcher = bridge_asyncio.CallbackDispatcher(asyncio.get_running_loop(), native().NativeDispatchPort, native().NativeCompletionPort)
    actions, retired = [], []
    def prepare(spec):
        async def apply(action, subscribers):
            actions.append(action)
            return True
        return dict(apply=apply, dispatcher=dispatcher.port)
    handle = coordinator.begin_group([dict(request=RequestKey('reentrant', 'exit'),
        param_names=['a'], subscribers=[])], prepare)
    assert (await asyncio.wrap_future(handle.wait_acquired()))['ok']
    class BodyError(Exception):
        def __del__(self):
            # There is no external reference to this second error. Reading the
            # real shared exit state during replacement must not self-deadlock.
            retired.append((str(self), handle.exit_suppressed))
    handle.set_exit_exception(ValueError('body retained'))
    handle.set_exit_exception(BodyError('second error'))
    handle.set_exit_exception(ValueError('replacement'))
    assert retired == [('second error', False)]
    assert (await asyncio.wait_for(asyncio.wrap_future(handle.finish()), 5))['ok']
    assert actions == ['acquire', 'release'] and coordinator.active_count == 0
    await dispatcher.close()
asyncio.run(lease_test_main(main))
''')


def test_completed_physical_wait_avoids_loop_hop_and_keeps_error_mapping():
    run_python(BLOCK_OLD + BOOT + '''
import concurrent.futures
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.resources import _physical_wait
async def main():
    boundary=native().RoleLeaseBoundary()
    handle=boundary.prepare_origin(RequestKey('s','ready'),[],None)
    ready=handle.wait_acquired();assert ready.done()
    turns=[];asyncio.get_running_loop().call_soon(turns.append,'turn')
    assert await _physical_wait(handle,ready,stop_on_cancel=True) is None
    assert not turns, 'settled native lease yielded to owner loop'
    await _physical_wait(handle,handle.finish())
    error=ValueError('original callback failure')
    class Failed:
        def raise_error(self,message):
            assert message=='native failure'
            raise error
    failed=concurrent.futures.Future();failed.set_result({'ok':False,'error':'native failure'})
    try:await _physical_wait(Failed(),failed)
    except ValueError as caught:assert caught is error
    else:raise AssertionError('physical error lost')
asyncio.run(lease_test_main(main))
''')


def test_physical_wait_ready_future_preserves_pending_cancellation():
    run_python(BLOCK_OLD + BOOT + '''
import concurrent.futures
from omni_flow.control_flow.sdk.resources import _physical_wait
async def main():
    calls=[]
    class Handle:
        def request_stop(self):calls.append('stop')
        def set_exit_exception(self,error):calls.append(error)
    async def consume():
        ready=concurrent.futures.Future();ready.set_result({'ok':True})
        asyncio.current_task().cancel('pending cancellation')
        cancellation=await _physical_wait(Handle(),ready,stop_on_cancel=True)
        assert isinstance(cancellation,asyncio.CancelledError)
        assert cancellation.args==('pending cancellation',)
        assert ready.done() and not ready.cancelled()
        assert calls==[cancellation,'stop']
        raise cancellation
    try:await asyncio.create_task(consume())
    except asyncio.CancelledError:pass
    else:raise AssertionError('pending cancellation lost')
asyncio.run(lease_test_main(main))
''')


def test_session_mm_requires_async_and_never_calls_synchronous_fallback():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    called=[]
    actor=SimpleNamespace(_timeline=SimpleNamespace(enabled=lambda:False),
        memory_manager=SimpleNamespace(session_global_params_lifecycle=lambda **kw:called.append(kw)))
    try:
        async with session_global_params_lifecycle(actor,request=RequestKey('s','sync-only'),param_names=['a']):
            raise AssertionError('synchronous MM admitted')
    except TypeError as error:
        assert 'explicit async MM adapter' in str(error)
    else:raise AssertionError('synchronous MM accepted')
    assert not called
asyncio.run(lease_test_main(main))
''')


def test_async_session_lookup_and_32_acquires_progress_without_worker_waits():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    from omni_flow.control_flow.sdk.resources import _coordinator
    entered=[];release=asyncio.Event();lookups=[];actions=[]
    async def lookup(addresses):
        lookups.append(addresses)
        await asyncio.sleep(0)
        return {('host',7):(9,'ipc')}
    def sync_lookup(*args):raise AssertionError('sync registry lookup')
    async def rpc(**kw):
        actions.append((kw['action'],kw['owner_id']))
        if kw['action']=='acquire':
            assert kw['subscribers']==[dict(role='consumer',ip='host',port=9,ipc_path='ipc')]
            entered.append(kw['owner_id'])
            await release.wait()
        return True
    actor=role(rpc)
    actor.server_register=SimpleNamespace(batch_get_mm_info=sync_lookup,batch_get_mm_info_async=lookup)
    async def use(index):
        async with session_global_params_lifecycle(actor,request=RequestKey('s',str(index)),
                param_names=['a'],downstream_role_addrs=[('consumer','host',7)]):
            pass
    tasks=[asyncio.create_task(use(index)) for index in range(32)]
    async def ready():
        while len(entered)<32:await asyncio.sleep(.001)
    await asyncio.wait_for(ready(),5)
    assert len(lookups)==32
    for task in tasks:task.cancel()
    await asyncio.sleep(0)
    assert not any(task.done() for task in tasks)
    release.set()
    results=await asyncio.gather(*tasks,return_exceptions=True)
    assert all(isinstance(result,asyncio.CancelledError) for result in results)
    assert sum(action=='release' for action,_ in actions)==32
    assert _coordinator().active_count==0
asyncio.run(lease_test_main(main))
''')


def test_sync_lease_loss_notification_keeps_owner_loop_and_context():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    owner=threading.get_ident();lost=asyncio.Event();calls=[]
    marker=contextvars.ContextVar('lease-notification');marker.set('request')
    async def rpc(**kw):
        calls.append(kw['action'])
        return len(calls)==1 or kw['action']=='release'
    def on_lost():
        assert threading.get_ident()==owner
        assert marker.get()=='request'
        lost.set()
    try:
        async with session_global_params_lifecycle(role(rpc),request=RequestKey('s','sync-notify'),
                param_names=['a'],ttl_ms=6,on_lease_lost=on_lost):
            await asyncio.wait_for(lost.wait(),1)
    except RuntimeError as error:assert 'lease lost' in str(error)
    else:raise AssertionError('lost lease not surfaced')
    assert calls==['acquire','renew','acquire','release']
asyncio.run(lease_test_main(main))
''')


def test_scope_construction_failures_close_dispatchers():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    from omni_flow.control_flow.sdk import resources
    closed=[]
    original=resources.bridge_asyncio.CallbackDispatcher.close
    async def close(self):
        await original(self)
        closed.append(self)
    resources.bridge_asyncio.CallbackDispatcher.close=close
    failure=ValueError('invalid scope')
    def fail(*args,**kwargs):raise failure
    resources._coordinator=lambda:SimpleNamespace(begin=fail,begin_group=fail)
    async def rpc(**kw):raise AssertionError('invalid scope called MM')
    for scope in (
        session_global_params_lifecycle(role(rpc),request=RequestKey('s','one'),param_names=['a']),
        global_param_groups_lifecycle(role(rpc),request=RequestKey('s','groups'),resources=[(['a'],[])]),
    ):
        try:
            async with scope:raise AssertionError('invalid scope entered')
        except ValueError as error:assert error is failure
    assert len(closed)==2
asyncio.run(lease_test_main(main))
''')


def test_managed_async_scope_waits_do_not_occupy_single_native_worker():
    run_python(BLOCK_OLD + BOOT + '''
from contextlib import asynccontextmanager
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk import resources
async def main():
    resources._DEFAULT_COORDINATOR=native().SessionLeaseCoordinator()
    entered=[];exited=[];release=asyncio.Event();marker=contextvars.ContextVar('scope')
    class Scope:
        @asynccontextmanager
        async def _session_global_params_lifecycle(self,**kw):
            identity=kw['request'].gc_id
            token=marker.set(identity);task=asyncio.current_task()
            entered.append(identity)
            await release.wait()
            try:yield
            finally:
                assert asyncio.current_task() is task
                assert marker.get()==identity
                marker.reset(token);exited.append(identity)
    async def use(index):
        async with global_param_groups_lifecycle(Scope(),request=RequestKey('s',str(index)),resources=[(['p'],[])]):
            assert marker.get()==str(index)
    tasks=[asyncio.create_task(use(index)) for index in range(32)]
    async def ready():
        while len(entered)<32:await asyncio.sleep(.001)
    await asyncio.wait_for(ready(),3)
    release.set();await asyncio.wait_for(asyncio.gather(*tasks),3)
    assert len(exited)==32
    assert resources._DEFAULT_COORDINATOR.active_count==0
asyncio.run(lease_test_main(main))
''')


def test_managed_scope_fatal_enter_exception_is_owned_until_original_caller():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    for failure in (KeyboardInterrupt('enter'),SystemExit('enter')):
        class Scope:
            async def __aenter__(self):raise failure
            async def __aexit__(self,*args):raise AssertionError('failed enter cannot exit')
        class Role:
            def _session_global_params_lifecycle(self,**kw):return Scope()
        try:
            async with global_param_groups_lifecycle(Role(),request=RequestKey('s','fatal'),resources=[(['p'],[])]):
                raise AssertionError('failed enter cannot yield')
        except BaseException as error:assert error is failure
        else:raise AssertionError('fatal enter exception lost')
        await asyncio.sleep(0)
asyncio.run(lease_test_main(main))
''')
