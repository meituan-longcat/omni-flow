"""Native batch scheduling retains opaque inputs until physical exhaustion."""
from test_python_roles import BLOCK_OLD, run_python
import os
from pathlib import Path
import subprocess
import sys
import pytest

BOOT = '''
import asyncio, threading
from omni_flow.control_flow.sdk.batching import DynamicBatchingManager
from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.control_flow import native
from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher, call_native
_test_holds = []

def _native_hold(lease):
    loop = asyncio.get_running_loop()
    dispatcher = CallbackDispatcher(loop, native().NativeDispatchPort, native().NativeCompletionPort)
    resources = native().RequestResourceCoordinator()
    async def noop(*args): pass
    resources.set_async_callbacks(dispatcher.port, noop, noop, noop)
    key = RequestKey('test-business-release', str(len(_test_holds)))
    gate = resources.start_generation(key)
    hold = resources.acquire_hold(key, lease.release_async, dispatcher=dispatcher.port)
    _test_holds.append((resources, gate, hold, dispatcher))
    return hold

async def _drain_native_holds():
    pending, _test_holds[:] = list(_test_holds), []
    for resources, gate, hold, dispatcher in pending:
        # Domain tests assert their intended release error before this final
        # physical join. Repeated observation cannot abandon native cleanup.
        try: await call_native(hold.release_async, native().NativeCompletionPort)
        except BaseException: pass
        try: await asyncio.wrap_future(gate.terminal_release())
        except BaseException: pass
        resources.close()
        await dispatcher.close()

def _run_native_main(main):
    async def joined():
        try: await main()
        finally: await _drain_native_holds()
    asyncio.run(joined())

'''


def test_nonpositive_batch_size_preserves_public_setting_and_single_item_dispatch():
    source = '''
import asyncio
from omni_flow.control_flow.sdk.batching import DynamicBatchingManager
from omni_flow.control_flow.sdk.protocol import RequestKey

async def main():
    loop = asyncio.get_running_loop()
    for maximum in (-4, -((1 << 100) + 7), 0, 1):
        sizes, released = [], []
        payloads = [object(), object()]
        class Lease:
            def __init__(self, owner): self.owner = owner
            async def release_async(self): released.append(self.owner)
        async def forward(batch):
            sizes.append(len(batch))
            return {key: {'value': inputs} for key, (_meta, inputs) in batch.items()}
        manager = DynamicBatchingManager('signed', forward, max_batch_size=maximum,
                                         max_wait_ms=0, loop=loop)
        pending = [manager.enqueue_request(RequestKey(str(maximum), str(index)),
                   None, payload, loop, input_lease=_native_hold(Lease(index)))
                   for index, payload in enumerate(payloads)]
        results = await asyncio.wait_for(asyncio.gather(*pending), 3)
        await manager.close()
        assert manager.max_batch_size == maximum
        assert sizes == [1, 1] and sorted(released) == [0, 1]
        assert all(frame['value'] is value for frame, value in zip(results, payloads))
_run_native_main(main)
'''
    run_python(BLOCK_OLD + BOOT + source)


@pytest.mark.parametrize('name', [
    'test_session_and_request_locks_have_explicit_scopes',
    'test_request_limit_tracks_gc_leases_without_early_session_release',
    'test_dynamic_batching_uses_dispatch_id_not_gc_id',
    'test_dynamic_batch_cancel_does_not_cancel_other_gc',
    'test_running_cancel_completes_result_before_physical_retirement',
    'test_collected_cancel_releases_inputs_once',
    'test_no_and_continue_batching_preserve_backend_shape',
])
def test_existing_support_assertions_use_native_support(name):
    run_python(BLOCK_OLD + BOOT + f'''
import ast
from dataclasses import dataclass
from pathlib import Path
import pytest
from omni_flow.control_flow.sdk.batching import NoBatchingManager, ContinueBatchingManager
from omni_flow.control_flow._native import RequestCountLimiter
from omni_flow.control_flow.sdk.resources import SessionLockManager
path=Path('omni_flow/control_flow/tests/fixtures/reference_cases/test_support_lock_batching.py')
tree=ast.parse(path.read_text(),filename=str(path))
state=next(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name=='State')
function=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=={name!r})
# Historical fixture assertions run against the current native admission and
# drain protocol. Only removed API calls are adapted, without changing asserts.
class NativeBatchFixture(ast.NodeTransformer):
    def visit_keyword(self, node):
        self.generic_visit(node)
        if node.arg == 'input_lease' and not isinstance(node.value, ast.Constant):
            node.value = ast.Call(func=ast.Name(id='_native_hold',ctx=ast.Load()),args=[node.value],keywords=[])
        return node
    def visit_Expr(self, node):
        self.generic_visit(node)
        value = node.value
        if (isinstance(value,ast.Call) and isinstance(value.func,ast.Attribute)
                and isinstance(value.func.value,ast.Name) and value.func.value.id=='manager'
                and value.func.attr=='stop'):
            value.func.attr='close'
            node.value=ast.Await(value=value)
        return node
    def visit_Call(self,node):
        self.generic_visit(node)
        if (isinstance(node.func,ast.Attribute) and isinstance(node.func.value,ast.Name)
                and node.func.value.id=='asyncio' and node.func.attr=='run'):
            node.func=ast.Name(id='_run_native_main',ctx=ast.Load())
            node.args=[node.args[0].func]
        return node
function=NativeBatchFixture().visit(function)
module=ast.fix_missing_locations(ast.Module(body=[state,function],type_ignores=[]))
exec(compile(module,str(path),'exec'),globals())
globals()[{name!r}]()
''')


def test_native_batch_opaque_multi_yield_and_original_exception_boundaries():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    started=asyncio.Event(); finish=asyncio.Event(); payload=object(); releases=[]
    class Lease:
        async def release_async(self): releases.append('physical')
    async def forward(batch):
        assert all(meta is payload and value is payload for meta,value in batch.values())
        yield {key:{'part':payload} for key in batch}
        started.set(); await finish.wait()
        yield {key:{'part':payload} for key in batch}
    manager=DynamicBatchingManager('opaque',forward,max_batch_size=1,max_wait_ms=0,loop=asyncio.get_running_loop())
    future=manager.enqueue_request(RequestKey('s','g'),payload,payload,asyncio.get_running_loop(),input_lease=_native_hold(Lease()))
    await asyncio.wait_for(started.wait(),1)
    assert not future.done() and releases==[] and manager.active_input_count==1
    finish.set(); result=await asyncio.wait_for(future,1)
    assert result['part'][0] is payload and result['part'][1] is payload and releases==['physical']
    assert manager.active_input_count==0
    await manager.close()
    async def failed(batch): raise ValueError('original business exception')
    errors=DynamicBatchingManager('errors',failed,max_batch_size=1,max_wait_ms=0,loop=asyncio.get_running_loop())
    try: await asyncio.wait_for(errors.enqueue_request(RequestKey('s','bad'),None,{},asyncio.get_running_loop()),1)
    except ValueError as error: assert str(error)=='original business exception'
    else: raise AssertionError('exception type changed')
    await errors.close()
_run_native_main(main)
''')


def test_native_running_member_cancel_retains_shared_inputs_and_peer_result():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    started=asyncio.Event(); finish=asyncio.Event(); released=[]
    class Lease:
        def __init__(self,name): self.name=name
        async def release_async(self): released.append(self.name)
    async def forward(batch):
        started.set(); await finish.wait()
        return {key:{'value':value} for key,(_meta,value) in batch.items()}
    manager=DynamicBatchingManager('shared',forward,max_batch_size=2,max_wait_ms=100,loop=asyncio.get_running_loop())
    one_key=RequestKey('s1','g1');two_key=RequestKey('s2','g2');loop=asyncio.get_running_loop()
    one=manager.enqueue_request(one_key,None,1,loop,input_lease=_native_hold(Lease('one')))
    two=manager.enqueue_request(two_key,None,2,loop,input_lease=_native_hold(Lease('two')))
    await asyncio.wait_for(started.wait(),1);manager.cancel_request(one_key)
    try: await asyncio.wait_for(one,1)
    except asyncio.CancelledError: pass
    else: raise AssertionError('cancelled member returned output')
    assert released==[] and manager.active_input_count==2 and not two.done()
    finish.set();assert await asyncio.wait_for(two,1)=={'value':2}
    assert sorted(released)==['one','two'] and manager.active_input_count==0
    await manager.close()
_run_native_main(main)
''')


def test_native_stop_releases_queued_inputs_and_waits_for_business_drain():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    started=asyncio.Event(); finish=asyncio.Event(); released=[]
    class Lease:
        def __init__(self,name): self.name=name
        async def release_async(self): released.append(self.name)
    async def forward(batch):
        started.set();await finish.wait();return {key:{'ok':True} for key in batch}
    manager=DynamicBatchingManager('close',forward,max_batch_size=1,max_wait_ms=0,loop=asyncio.get_running_loop())
    loop=asyncio.get_running_loop()
    active=manager.enqueue_request(RequestKey('s','active'),None,{},loop,input_lease=_native_hold(Lease('active')))
    await asyncio.wait_for(started.wait(),1)
    queued=manager.enqueue_request(RequestKey('s','queued'),None,{},loop,input_lease=_native_hold(Lease('queued')))
    close=asyncio.create_task(manager.close())
    try: await asyncio.wait_for(queued,1)
    except asyncio.CancelledError: pass
    else: raise AssertionError('queued work ran while closing')
    assert released==['queued'] and not close.done()
    finish.set();assert await asyncio.wait_for(active,1)=={'ok':True}
    await asyncio.wait_for(close,1);assert sorted(released)==['active','queued']
_run_native_main(main)
''')


def test_native_sync_generators_use_fixed_backend_worker_and_coroutines_keep_one_frame():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    main_thread=threading.get_ident(); workers=[]
    def frames(batch):
        workers.append(threading.get_ident())
        for part in [1,2]: yield {key:{'part':part} for key in batch}
    for callback in [frames]:
        manager=DynamicBatchingManager('sync',callback,max_batch_size=1,max_wait_ms=0,loop=asyncio.get_running_loop())
        assert await manager.enqueue_request(RequestKey('s','sync'),None,{},asyncio.get_running_loop())=={'part':[1,2]}
        await manager.close()
    async def async_frames(batch): return frames(batch)
    manager=DynamicBatchingManager('awaited-sync',async_frames,max_batch_size=1,max_wait_ms=0,loop=asyncio.get_running_loop())
    # A coroutine produces one frame. A nested generator is a non-dict
    # frame, matching the existing manager's normalization contract.
    assert await manager.enqueue_request(RequestKey('s','awaited'),None,{},asyncio.get_running_loop())=={}
    await manager.close()
    assert workers and all(worker!=main_thread for worker in workers)
_run_native_main(main)
''')


def test_native_batch_execution_views_retire_after_physical_callback_completion():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    entered, release = asyncio.Event(), asyncio.Event()
    async def forward(batch):
        entered.set()
        await release.wait()
        return {identity: {'done': True} for identity in batch}
    loop = asyncio.get_running_loop()
    manager = DynamicBatchingManager('tracked', forward, max_batch_size=1, max_wait_ms=0, loop=loop)
    pending = manager.enqueue_request(RequestKey('s', 'g'), None, {}, loop)
    await entered.wait()
    assert len(manager._pending_tasks) == 1
    release.set()
    assert await pending == {'done': True}
    await manager.close()
    assert manager._pending_tasks == []
_run_native_main(main)
''')


def test_pending_async_release_keeps_close_pending_without_blocking_peer():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    loop = asyncio.get_running_loop()
    entered, finish = asyncio.Event(), asyncio.Event()
    class Lease:
        async def release_async(self):
            entered.set()
            await finish.wait()
    async def forward(batch):
        return {key: {'ok': True} for key in batch}
    manager = DynamicBatchingManager('async-release', forward, max_batch_size=1, max_wait_ms=0, loop=loop)
    pending = manager.enqueue_request(RequestKey('s', 'slow'), None, {}, loop, input_lease=_native_hold(Lease()))
    await asyncio.wait_for(entered.wait(), 1)
    peer = manager.enqueue_request(RequestKey('s', 'peer'), None, {}, loop)
    assert await asyncio.wait_for(peer, 1) == {'ok': True}
    assert not pending.done() and manager.active_input_count == 1
    closing = asyncio.create_task(manager.close())
    await asyncio.sleep(0)
    assert not closing.done()
    finish.set()
    assert await asyncio.wait_for(pending, 1) == {'ok': True}
    await asyncio.wait_for(closing, 1)
    assert manager.active_input_count == 0
_run_native_main(main)
''')


def test_failed_media_release_quarantines_owner_and_rejects_sync_only_lease():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    loop = asyncio.get_running_loop()
    failure = ValueError('release failed')
    class AsyncLease:
        async def release_async(self): raise failure
    class SyncLease:
        def release_async(self): raise AssertionError('must not execute')
    async def forward(batch): return {}
    manager = DynamicBatchingManager('release-error', forward, max_batch_size=1, max_wait_ms=0, loop=loop)
    try:
        manager.enqueue_request(RequestKey('s', 'sync'), None, {}, loop, input_lease=SyncLease())
    except TypeError: pass
    else: raise AssertionError('synchronous lease accepted')
    assert manager.active_input_count == 0
    try:
        await manager.enqueue_request(RequestKey('s', 'error'), None, {}, loop, input_lease=_native_hold(AsyncLease()))
    except RuntimeError as error: assert 'Python media release: ValueError: release failed' in str(error)
    else: raise AssertionError('release error missing')
    await manager.close()
    assert manager.active_input_count == 0
    resources, gate, hold, dispatcher = _test_holds.pop()
    assert hold._released and resources.quarantined_count == 1
    assert resources.generation_count == 1
    try: await asyncio.wrap_future(gate.terminal_release())
    except RuntimeError as error: assert 'release failed' in str(error)
    else: raise AssertionError('uncertain media release admitted resource recycling')
    try: resources.close()
    except RuntimeError as error: assert 'still owns generations' in str(error)
    else: raise AssertionError('quarantined owner silently closed')
    await dispatcher.close()
    # This negative fixture has no physical MM allocation. Keep the original
    # uncertain owner until subprocess shutdown rather than forging its drain.
    globals()['_quarantined_fixture'] = (resources, gate, hold, dispatcher)
_run_native_main(main)
''')


def test_native_callback_submission_rejection_releases_accepted_input():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    loop = asyncio.get_running_loop()
    released = []
    class Lease:
        async def release_async(self): released.append(True)
    async def forward(batch): return {}
    manager = DynamicBatchingManager('reject', forward, max_batch_size=1, max_wait_ms=0, loop=loop)
    await manager.enqueue_request(RequestKey('s', 'prime'), None, {}, loop, input_lease=_native_hold(Lease()))
    manager._callback_host.close()
    assert not loop.is_closed() and loop.is_running()
    try:
        await manager.enqueue_request(RequestKey('s', 'rejected'), None, {}, loop, input_lease=_native_hold(Lease()))
    except RuntimeError as error: assert 'async loop is closed' in str(error)
    else: raise AssertionError('enqueue unexpectedly succeeded')
    await manager.close()
    assert released == [True, True] and manager.active_input_count == 0
_run_native_main(main)
''')


def test_cancel_during_release_retains_inputs_until_async_finalizer():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    loop = asyncio.get_running_loop()
    entered, finish = asyncio.Event(), asyncio.Event()
    class Lease:
        async def release_async(self):
            entered.set()
            await finish.wait()
    async def forward(batch): return {key: {'ok': True} for key in batch}
    manager = DynamicBatchingManager('cancel-release', forward, max_batch_size=1, max_wait_ms=0, loop=loop)
    key = RequestKey('s', 'cancel-release')
    pending = manager.enqueue_request(key, None, {}, loop, input_lease=_native_hold(Lease()))
    await asyncio.wait_for(entered.wait(), 1)
    manager.cancel_request(key)
    assert manager.active_input_count == 1
    closing = asyncio.create_task(manager.close())
    await asyncio.sleep(0)
    assert not closing.done()
    finish.set()
    try: await asyncio.wait_for(pending, 1)
    except asyncio.CancelledError: pass
    else: raise AssertionError('cancelled release returned success')
    await asyncio.wait_for(closing, 1)
    assert manager.active_input_count == 0
_run_native_main(main)
''')


def test_stop_drains_owned_callback_loop_and_async_release():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    loop = asyncio.get_running_loop()
    released = threading.Event()
    class Lease:
        async def release_async(self):
            await asyncio.sleep(0)
            released.set()
    async def forward(batch): return {}
    manager = DynamicBatchingManager('owned-loop', forward, max_batch_size=1, max_wait_ms=0)
    await manager.enqueue_request(RequestKey('s', 'g'), None, {}, loop, input_lease=_native_hold(Lease()))
    manager.stop()
    # Thread joining here only validates lifecycle of the business callback loop.
    await manager.close()
    assert released.is_set() and manager._callback_host.closed
    assert manager._callback_host.pending_count == 0
_run_native_main(main)
''')


def test_native_resource_hold_awaits_media_release_without_batch_dispatcher():
    run_python(BLOCK_OLD + BOOT + '''
from omni_flow.control_flow import native
from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher
async def main():
    loop = asyncio.get_running_loop()
    dispatcher = CallbackDispatcher(loop, native().NativeDispatchPort, native().NativeCompletionPort)
    resources = native().RequestResourceCoordinator()
    async def noop(*args): pass
    resources.set_async_callbacks(dispatcher.port, noop, noop, noop)
    entered, finish = asyncio.Event(), asyncio.Event()
    async def media_release():
        entered.set()
        await finish.wait()
    key = RequestKey('s', 'native-hold')
    gate = resources.start_generation(key)
    hold = resources.acquire_hold(key, media_release, dispatcher=dispatcher.port)
    async def forward(batch): return {identity: {'ok': True} for identity in batch}
    manager = DynamicBatchingManager('native-hold', forward, max_batch_size=1, max_wait_ms=0, loop=loop)
    pending = manager.enqueue_request(key, None, {}, loop, input_lease=hold)
    await asyncio.wait_for(entered.wait(), 1)
    assert manager._callback_host.pending_count == 0
    assert not pending.done() and manager.active_input_count == 1
    peer = manager.enqueue_request(RequestKey('s', 'peer'), None, {}, loop)
    assert await asyncio.wait_for(peer, 1) == {'ok': True}
    closing = asyncio.create_task(manager.close())
    await asyncio.sleep(0)
    assert not closing.done()
    finish.set()
    assert await asyncio.wait_for(pending, 1) == {'ok': True}
    await asyncio.wait_for(closing, 1)
    await asyncio.wrap_future(gate.terminal_release())
    assert resources.generation_count == manager.active_input_count == 0
    resources.close()
    await dispatcher.close()
_run_native_main(main)
''')


def test_owned_callback_loop_close_is_repeatable_after_thread_exit():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    loop = asyncio.get_running_loop()
    class Lease:
        async def release_async(self): pass
    async def forward(batch): return {}
    manager = DynamicBatchingManager('repeat-close', forward, max_batch_size=1, max_wait_ms=0)
    await manager.enqueue_request(RequestKey('s', 'g'), None, {}, loop, input_lease=_native_hold(Lease()))
    await manager.close()
    assert manager._callback_host.closed and manager._callback_host.pending_count == 0
    await manager.close()
    manager.stop()
_run_native_main(main)
''')


def test_cancelled_close_still_drains_dispatcher_and_owned_loop():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    loop = asyncio.get_running_loop()
    entered, finish = threading.Event(), threading.Event()
    class Lease:
        async def release_async(self):
            entered.set()
            # Test-controlled business callback; no MM IO is wrapped here.
            while not finish.is_set(): await asyncio.sleep(0.001)
    async def forward(batch): return {}
    manager = DynamicBatchingManager('cancel-close', forward, max_batch_size=1, max_wait_ms=0)
    pending = manager.enqueue_request(RequestKey('s', 'g'), None, {}, loop, input_lease=_native_hold(Lease()))
    assert await asyncio.to_thread(entered.wait, 2)
    closing = asyncio.create_task(manager.close())
    await asyncio.sleep(0)
    closing.cancel()
    await asyncio.sleep(0)
    assert not closing.done(), 'close cancellation escaped before physical drain'
    finish.set()
    try: await asyncio.wait_for(closing, 2)
    except asyncio.CancelledError: pass
    else: raise AssertionError('observer cancellation was lost')
    await pending
    assert manager._callback_host.closed and manager._callback_host.pending_count == 0
    assert manager.active_input_count == 0
    await manager.close()
_run_native_main(main)
''')


def test_concurrent_close_joins_one_native_drain_before_loop_exit():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    loop = asyncio.get_running_loop()
    class Lease:
        async def release_async(self): await asyncio.sleep(0)
    async def forward(batch): return {}
    manager = DynamicBatchingManager('concurrent-close', forward, max_batch_size=1, max_wait_ms=0)
    await manager.enqueue_request(RequestKey('s', 'g'), None, {}, loop, input_lease=_native_hold(Lease()))
    await asyncio.wait_for(asyncio.gather(*(manager.close() for _ in range(16))), 3)
    assert manager._callback_host.closed and manager._callback_host.pending_count == 0
    assert manager._callback_host.pending_count == 0
_run_native_main(main)
''')


def test_closed_manager_rejects_admission_without_restarting_callback_loop():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    loop = asyncio.get_running_loop()
    calls = []
    class Lease:
        async def release_async(self): calls.append('released')
    async def forward(batch): return {}
    manager = DynamicBatchingManager('closed-admission', forward, max_batch_size=1, max_wait_ms=0)
    await manager.enqueue_request(RequestKey('s', 'first'), None, {}, loop, input_lease=_native_hold(Lease()))
    await manager.close()
    host = manager._callback_host
    assert host.closed
    lease = Lease()
    for enqueue in [manager.enqueue_request,
                    lambda key, meta, inputs, loop, **kw: manager._native.enqueue_request(key, meta, inputs, **kw)]:
        try: enqueue(RequestKey('s', 'late'), None, {}, loop, input_lease=lease)
        except RuntimeError as error: assert 'closing' in str(error)
        else: raise AssertionError('closed manager accepted input ownership')
    assert manager._callback_host is host and host.closed
    assert manager.active_input_count == 0 and calls == ['released']
    # Admission failed before ownership transfer, so the caller still owns this lease.
    await lease.release_async()
    assert calls == ['released', 'released']
_run_native_main(main)
''')


def test_reentrant_stop_during_native_admission_rejects_before_ownership():
    run_python(BLOCK_OLD + BOOT + '''
from omni_flow.control_flow.sdk import compute_observability as observation
async def main():
    manager = native().DynamicBatchingManager(lambda batch, emitter: emitter.finish())
    released = []
    class Lease:
        async def release_async(self): released.append(True)
    hold = _native_hold(Lease())
    old_enabled, old_capture = observation.enabled, observation.capture
    def capture(*args):
        manager.stop()
        return ()
    observation.enabled, observation.capture = lambda: True, capture
    try:
        try:
            manager.enqueue_request(RequestKey('s', 'reentrant'), None, {}, hold)
        except RuntimeError as error: assert 'closing' in str(error)
        else: raise AssertionError('reentrant stop accepted ownership')
    finally:
        observation.enabled, observation.capture = old_enabled, old_capture
    assert manager.active_input_count == 0 and released == []
    await call_native(hold.release_async, native().NativeCompletionPort)
    assert released == [True]
    await asyncio.wrap_future(manager.close())
_run_native_main(main)
''')


def test_external_callback_host_preserves_loop_and_observer_physical_fence():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    loop = asyncio.get_running_loop()
    host = native().NativeAsyncLoop.from_loop(loop)
    entered, finish = asyncio.Event(), asyncio.Event()
    async def numerical():
        entered.set()
        await finish.wait()
        return 37
    receipt = host.submit(numerical())
    await entered.wait()
    observer = asyncio.create_task(call_native(receipt.wait_async, native().NativeCompletionPort))
    await asyncio.sleep(0)
    observer.cancel()
    try: await observer
    except asyncio.CancelledError: pass
    assert not receipt.done() and host.pending_count == 1
    try: host.close()
    except RuntimeError as error: assert 'undrained' in str(error)
    else: raise AssertionError('host closed before callback completion')
    finish.set()
    assert await call_native(receipt.wait_async, native().NativeCompletionPort) == 37
    assert receipt.done() and host.pending_count == 0
    host.close()
    assert host.closed and loop.is_running() and not loop.is_closed()
    coro = numerical()
    try: host.submit(coro)
    except RuntimeError as error: assert 'closed' in str(error)
    else: raise AssertionError('sealed host admitted work')
    assert coro.cr_frame is None and host.pending_count == 0
_run_native_main(main)
''')


def test_external_callback_host_queued_work_and_closed_loop_submission():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    external = asyncio.new_event_loop()
    ready, unblock, blocked = threading.Event(), threading.Event(), threading.Event()
    def block():
        blocked.set()
        assert unblock.wait(3)
    def run():
        asyncio.set_event_loop(external)
        external.call_soon(ready.set)
        external.run_forever()
    thread = threading.Thread(target=run)
    thread.start()
    assert await asyncio.to_thread(ready.wait, 2)
    host = native().NativeAsyncLoop.from_loop(external)
    external.call_soon_threadsafe(block)
    assert await asyncio.to_thread(blocked.wait, 2)
    started = []
    async def numerical():
        started.append(threading.get_ident())
        return 41
    receipt = host.submit(numerical())
    assert host.pending_count == 1 and not receipt.done() and started == []
    try: host.close()
    except RuntimeError as error: assert 'undrained' in str(error)
    else: raise AssertionError('queued callback counted as drained')
    unblock.set()
    assert await call_native(receipt.wait_async, native().NativeCompletionPort) == 41
    assert started == [thread.ident]
    external.call_soon_threadsafe(external.stop)
    await asyncio.to_thread(thread.join, 2)
    assert not thread.is_alive()
    external.close()
    rejected = numerical()
    try: host.submit(rejected)
    except RuntimeError as error: assert 'closed' in str(error).lower()
    else: raise AssertionError('closed external loop accepted callback')
    assert rejected.cr_frame is None and host.pending_count == 0
    host.close()
    assert host.closed
_run_native_main(main)
''')
