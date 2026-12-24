"""Real Python business callbacks run through the independent native engine."""
from __future__ import annotations

from test_python_roles import BLOCK_OLD, run_python
import os
from pathlib import Path
import subprocess
import sys
import pytest

BOOT = '''
import asyncio
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.execution import ControlFlowEngine, current_forward_invocation
from omni_flow.control_flow.sdk.protocol import RequestKey
path = 'benchmark/control_flow/graph.py'
'''


def test_ready_native_future_returns_object_without_changing_its_state():
    run_python(BLOCK_OLD + '''
import asyncio, concurrent.futures, json
from omni_flow.control_flow.sdk.execution import _await_native
async def main():
    expected = {'value': (1 << 100) + 17, 'frames': [None, False, {'status': 'done'}]}
    future = concurrent.futures.Future()
    future.set_result(expected)
    assert await _await_native(future) == expected
    assert future.done() and not future.cancelled()
    assert future.result() is expected
asyncio.run(main())
''')


def test_ready_native_future_preserves_original_exception_and_cause():
    run_python(BLOCK_OLD + '''
import asyncio, concurrent.futures
from omni_flow.control_flow.sdk.execution import _await_native
async def main():
    cause = ValueError('original physical failure')
    failure = TimeoutError('native completion deadline')
    failure.__cause__ = cause
    future = concurrent.futures.Future()
    future.set_exception(failure)
    try:
        await _await_native(future)
    except TimeoutError as observed:
        assert observed is failure
        assert observed.__cause__ is cause
    else:
        raise AssertionError('completed native failure was swallowed')
    assert future.done() and not future.cancelled()
    assert future.exception() is failure
asyncio.run(main())
''')


def test_ready_native_future_respects_an_existing_task_cancellation_request():
    run_python(BLOCK_OLD + '''
import asyncio, concurrent.futures
from omni_flow.control_flow.sdk.execution import _await_native
async def main():
    future = concurrent.futures.Future()
    future.set_result({'value': 1})
    task = asyncio.current_task()
    assert task.cancel('caller cancelled before ready await')
    cancelling = getattr(task, 'cancelling', None)
    if cancelling is not None:
        assert cancelling() == 1
    try:
        await _await_native(future)
    except asyncio.CancelledError as observed:
        assert observed.args == ('caller cancelled before ready await',)
    else:
        raise AssertionError('ready completion bypassed the caller cancellation')
    assert future.done() and not future.cancelled()
    assert future.result() == {'value': 1}
    uncancel = getattr(task, 'uncancel', None)
    if uncancel is not None:
        assert uncancel() == 0
    assert await _await_native(future) == {'value': 1}
asyncio.run(main())
''')


@pytest.mark.parametrize('mode', ('legacy_integer', 'legacy_string', 'public_business'))
def test_request_metadata_conversion_matches_python_business_boundary(mode):
    source = f'''\nmode={mode!r}\n''' + '''
import asyncio
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.graph import compile_graph
from omni_flow.control_flow.sdk.execution import ControlFlowEngine, current_forward_invocation
from omni_flow.control_flow.sdk.protocol import RequestKey

async def main():
    expected=(1<<100)+17
    room=('business' if mode=='public_business' else
          str(expected) if mode=='legacy_string' else expected)
    metadata={'dp_room':room,'_request_meta':[('label','value')],'kept':'business'}
    seen=[]
    async def legacy(meta,inputs):
        assert meta.dp_room==expected and type(meta.dp_room) is int
        assert meta.meta=={'label':'value'}
        assert meta.user_meta=={'kept':'business'}
        assert meta.request_key==RequestKey('metadata-boundary',mode)
        assert inputs=={'request':1}
        seen.append(True)
        return {'value':1}
    async def public(inputs):
        invocation=current_forward_invocation()
        assert invocation.user_meta['dp_room']=='business'
        assert invocation.user_meta['_request_meta']==[('label','value')]
        seen.append(True)
        return {'value':inputs['request']}
    plan=compile_graph(GraphParser('benchmark/control_flow/graph.py').structured_graph)
    engine=ControlFlowEngine(plan)
    engine.register_forward('worker.interface.constant',
                            public if mode=='public_business' else legacy,
                            legacy=mode!='public_business')
    handle=await engine.start_graph_call(RequestKey('metadata-boundary',mode),'run',
                                        {'request':1},user_meta=metadata)
    results=await asyncio.wait_for(handle.drain(),3)
    assert seen==[True] and results[0].data=={'value':1}, results
    assert results[-1].success
    await engine.close()
asyncio.run(main())
'''
    run_python(BLOCK_OLD + source)


@pytest.mark.parametrize('container_kind', ('list', 'dict'))
def test_local_cyclic_payload_preserves_identity_through_business_and_result(container_kind):
    run_python(BLOCK_OLD + BOOT + f'\ncontainer_kind={container_kind!r}\n' + '''
async def main():
    payload=[] if container_kind=='list' else {}
    if container_kind=='list': payload.append(payload)
    else: payload['self']=payload
    seen=[]
    def business(inputs):
        assert inputs['request'] is payload
        seen.append(True)
        return {'value':payload}
    engine=ControlFlowEngine(GraphParser(path).compile(),{'worker.interface.constant':business})
    handle=await engine.start_graph_call(RequestKey('local-cycle',container_kind),'run',{'request':payload})
    results=await asyncio.wait_for(handle.drain(),3)
    assert results[0].data['value'] is payload
    assert results[-1].success and seen==[True]
    assert engine.context_count==0
    await engine.close()
asyncio.run(main())
''')


def test_native_control_capacity_and_cancelled_observer_retain_physical_owner():
    run_python(BLOCK_OLD + BOOT + '''
from omni_flow.control_flow.sdk.execution import GraphCallContext
async def main():
    engine = ControlFlowEngine(GraphParser(path).compile(), max_pending_controls=1)
    async def business(_): await asyncio.Event().wait()
    engine.register_forward('worker.interface.constant', business)
    handle = await engine.start_graph_call(RequestKey('control','capacity'), 'run', {'request': 0})
    context = handle._context
    entered, cleanup, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    async def blocked():
        entered.set()
        try: await asyncio.Event().wait()
        finally:
            cleanup.set()
            await release.wait()
    observer = context.schedule_control(blocked())
    await entered.wait()
    second = asyncio.sleep(0)
    try: context.schedule_control(second)
    except RuntimeError as error: assert 'control-action admission capacity exceeded' in str(error)
    else: raise AssertionError('control limit ignored')
    assert second.cr_frame is None
    await cleanup.wait()
    assert context.lifecycle.activity.counts['control'] == 1
    release.set()
    try: await observer
    except asyncio.CancelledError: pass
    await handle.drain()
    assert context.lifecycle.activity.counts.get('control',0) == 0

    handle = await engine.start_graph_call(RequestKey('control','observer'), 'run', {'request': 0})
    context = handle._context
    entered, cleanup, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    observer = context.schedule_control(blocked())
    await entered.wait()
    assert observer._future.cancel()
    await cleanup.wait()
    await handle.request_cancel('observer cancelled')
    idle = asyncio.create_task(handle.drain())
    await asyncio.sleep(0)
    assert not idle.done()
    assert context.lifecycle.activity.counts['control'] == 1
    release.set()
    await idle
    assert context.lifecycle.activity.counts.get('control',0) == 0
    await engine.close()
asyncio.run(asyncio.wait_for(main(),3))
''')


def test_public_forward_registry_updates_the_live_native_engine():
    run_python(BLOCK_OLD + BOOT + '''
from omni_flow.control_flow.sdk.execution import GraphCallHandle
from omni_flow.control_flow import native
async def main():
    registry = native().ForwardFunctions()
    async def forward(inputs): return {'value': inputs['request']}
    assert registry.register('worker.interface.constant', forward) is forward
    assert registry.forward('worker.interface.constant') is forward
    assert 'worker.interface.constant' in registry
    engine = ControlFlowEngine(GraphParser(path).compile(), registry)
    assert engine.forwards is registry
    handle = engine.start_graph_call(RequestKey('registry','first'), 'run', {'request': 1})
    assert isinstance(handle, GraphCallHandle)
    observer = GraphCallHandle(handle._context)
    assert observer._native.context.identity == handle._native.context.identity
    assert observer._context is handle._context
    first = await handle.drain()
    assert first[0].data == {'value': 1}
    async def replacement(inputs): return {'value': inputs['request'] * 2}
    registry.register('worker.interface.constant', replacement)
    second = await engine.start_graph_call(RequestKey('registry','second'), 'run', {'request': 2}).drain()
    assert second[0].data == {'value': 4}
    try: registry.register('', replacement)
    except ValueError: pass
    else: raise AssertionError('empty forward node accepted')
    try: registry.register('bad', 1)
    except TypeError: pass
    else: raise AssertionError('non-callable forward accepted')
    await engine.close()
asyncio.run(main())
''')


def test_retained_context_keeps_result_objects_until_sdk_view_is_released():
    run_python(BLOCK_OLD + BOOT + '''
import gc, weakref, json
async def main():
    class Payload: pass
    payload = Payload()
    observed = weakref.ref(payload)
    async def forward(inputs): return {'value': inputs['request']}
    engine = ControlFlowEngine(GraphParser(path).compile(), {'worker.interface.constant': forward})
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        handle = engine.start_graph_call(RequestKey('context','objects'),'run',{'request':payload})
        context = handle._context
        view_ref = weakref.ref(context)
        await handle.drain()
        payload = None
        handle = None
        assert observed() is not None
        owner = context._native.handle()
        from omni_flow.control_flow.sdk.payload import decode_event
        values = decode_event(engine.boundary, owner.results()[0], 'result_envelope').data
        assert values['value'] is observed()
        values = None
        owner = None
        context = None
        assert view_ref() is None
        assert observed() is None
        assert engine.boundary._arena.retained_request_count == 0
        await engine.close()
    finally:
        if was_enabled: gc.enable()
asyncio.run(main())
''')


@pytest.mark.parametrize('retain_results', (False, True))
def test_late_context_after_internal_drain_keeps_original_objects_without_cyclic_gc(retain_results):
    run_python(BLOCK_OLD + BOOT + f'\nretain_results={retain_results!r}\n' + '''
import gc, weakref, json
from omni_flow.control_flow.sdk.execution import GraphCallHandle
async def main():
    class Payload: pass
    payload = Payload()
    observed = weakref.ref(payload)
    async def forward(inputs): return {'value': inputs['request']}
    engine = ControlFlowEngine(GraphParser(path).compile(), {'worker.interface.constant': forward})
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        handle = engine.start_graph_call(RequestKey('late-context','objects'),'run',{'request':payload},
                                        retain_results=retain_results)
        assert not engine._context_views
        assert await handle._drain_internal() is None
        assert not engine._context_views
        context = handle._context
        assert handle._context is context
        assert engine._context_view(handle._native.context) is context
        observer = GraphCallHandle(context)
        assert observer._context is context
        del observer
        results = await handle.drain()
        assert [frame.kind for frame in results] == ['wait', 'system_finish']
        assert results[0].data['value'] is payload
        view_ref = weakref.ref(context)
        del results, payload, handle
        assert observed() is not None
        owner = context._native.handle()
        from omni_flow.control_flow.sdk.payload import decode_event
        values = decode_event(engine.boundary, owner.results()[0], 'result_envelope').data
        assert values['value'] is observed()
        del owner, values, context
        assert view_ref() is None
        assert observed() is None
        assert engine.boundary._arena.retained_request_count == 0
        await engine.close()
    finally:
        if was_enabled: gc.enable()
asyncio.run(main())
''')


def test_internal_drain_joins_physical_cleanup_and_reports_saved_failure():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    business, finalizing, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    async def forward(inputs):
        await business.wait()
        return {'value': 1}
    async def finalizer():
        finalizing.set()
        await release.wait()
        raise RuntimeError('physical cleanup failed')
    engine = ControlFlowEngine(GraphParser(path).compile(), {'worker.interface.constant': forward})
    handle = engine.start_graph_call(RequestKey('internal-drain','failure'),'run',{'request':0})
    handle.register_pre_finish_finalizer(finalizer)
    business.set()
    await finalizing.wait()
    draining = asyncio.create_task(handle._drain_internal())
    await asyncio.sleep(0)
    assert not draining.done()
    release.set()
    for operation in (draining, handle.drain()):
        try: await operation
        except RuntimeError as error: assert 'physical cleanup failed' in str(error)
        else: raise AssertionError('physical cleanup failure was suppressed')
    await engine.close()
asyncio.run(asyncio.wait_for(main(), 3))
''')


def test_native_engine_streams_python_async_generator_before_business_drain():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    gate = asyncio.Event()
    seen = []
    async def forward(inputs):
        invocation = current_forward_invocation()
        seen.append((inputs, invocation.request.gc_id, invocation.config))
        yield {'value': 1}
        await gate.wait()
        yield {'value': 2}
    engine = ControlFlowEngine(GraphParser(path).compile())
    engine.register_forward('worker.interface.constant',forward)
    handle = engine.start_graph_call(RequestKey('s','g'),'run',{'request':0})
    assert await handle.wait_started()
    stream = handle.__aiter__()
    first = await asyncio.wait_for(anext(stream),2)
    assert first.kind == 'wait' and first.data == {'value':1}
    assert engine.context_count == 1 and handle._native.active_activations == 1
    waiting = asyncio.create_task(anext(stream))
    await asyncio.sleep(0.02)
    assert not waiting.done()
    gate.set()
    assert (await waiting).data == {'value':2}
    assert (await anext(stream)).kind == 'system_finish'
    try:
        await anext(stream)
    except StopAsyncIteration:
        pass
    else:
        raise AssertionError('stream lacks EOF')
    assert [frame.kind for frame in await handle.drain()] == ['wait','wait','system_finish']
    assert seen == [({'request':0},'g',{})] and engine.context_count == 0
    await engine.close()
asyncio.run(main())
''')


def test_rejected_engine_start_does_not_retain_an_unowned_payload_arena():
    run_python(BLOCK_OLD + BOOT + '''
import gc,weakref
async def main():
    class Payload: pass
    payload=Payload(); observed=weakref.ref(payload)
    engine=ControlFlowEngine(GraphParser(path).compile())
    try: engine.start_graph_call(RequestKey('s','rejected'),'missing-graph-call',{'request':payload})
    except Exception: pass
    else: raise AssertionError('unknown graph call admitted')
    payload=None;gc.collect()
    assert observed() is None
    assert len(engine.boundary._arena)==engine.boundary._arena.retained_request_count==0
    await engine.close()
asyncio.run(main())
''')


def test_input_frame_encoding_failure_aborts_only_its_unowned_arena():
    run_python(BLOCK_OLD + BOOT + '''
import gc, weakref
async def main():
    class Payload: pass
    gc.disable()
    engine=ControlFlowEngine(GraphParser(path).compile())
    payload=Payload(); observed=weakref.ref(payload)
    def frames():
        yield {'request':payload}
        yield None
    try:
        engine.start_graph_call(RequestKey('encoding','failed'),'run',frames())
    except TypeError:
        pass
    else:
        raise AssertionError('invalid second frame accepted')
    del payload
    assert observed() is None
    assert engine.context_count==0
    assert len(engine.boundary._arena)==engine.boundary._arena.retained_request_count==0

    entered,release=asyncio.Event(),asyncio.Event()
    payload=Payload(); observed=weakref.ref(payload)
    async def business(inputs):
        entered.set()
        await release.wait()
        return {'value':inputs['request']}
    engine.register_forward('worker.interface.constant',business)
    request=RequestKey('encoding','owned')
    handle=engine.start_graph_call(request,'run',{'request':payload})
    await entered.wait()
    try:
        engine.start_graph_call(request,'run',frames())
    except TypeError:
        pass
    else:
        raise AssertionError('invalid duplicate second frame accepted')
    assert engine.context_count==1
    release.set()
    results=await handle.drain()
    assert results[0].data['value'] is payload
    del payload,results,handle
    assert observed() is None
    assert len(engine.boundary._arena)==engine.boundary._arena.retained_request_count==0
    await engine.close()
asyncio.run(main())
''')


def test_plain_opaque_input_does_not_load_tensor_sdk():
    run_python(BLOCK_OLD + BOOT + '''
import importlib.abc, sys
class BlockTensorSdk(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'torch' or fullname == 'omni_flow.data_flow.client.types':
            raise AssertionError('ordinary tuple input must not load tensor SDK: ' + fullname)
sys.meta_path.insert(0, BlockTensorSdk())
async def main():
    payload = ('side', object())
    async def forward(inputs):
        assert inputs['request'] is payload
        return {'value': payload}
    engine = ControlFlowEngine(GraphParser(path).compile())
    engine.register_forward('worker.interface.constant', forward)
    try:
        handle = engine.start_graph_call(RequestKey('s', 'tuple'), 'run', {'request': payload})
        results = await asyncio.wait_for(handle.drain(), 2)
        assert results[0].data['value'] is payload
        assert 'torch' not in sys.modules
    finally:
        await engine.close()
asyncio.run(main())
''')


def test_resource_cancel_callback_runs_once_on_sdk_loop_before_drain():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    loop = asyncio.get_running_loop()
    entered, release = asyncio.Event(), asyncio.Event()
    cancelled = []
    async def on_cancel(request):
        assert asyncio.get_running_loop() is loop
        cancelled.append(request)
        release.set()
    async def forward(inputs):
        entered.set()
        await release.wait()
        return {'value': 1}
    engine = ControlFlowEngine(GraphParser(path).compile(), resource_cancel_fn=on_cancel)
    engine.register_forward('worker.interface.constant', forward)
    request = RequestKey('s', 'resource-cancel')
    handle = engine.start_graph_call(request, 'run', {'request': 0})
    try:
        await asyncio.wait_for(entered.wait(), 2)
        await handle.request_cancel()
        await handle.request_cancel()
        await asyncio.wait_for(handle.drain(), 2)
        assert cancelled == [request]
    finally:
        release.set()
        await engine.close()
asyncio.run(main())
''')


def test_native_engine_owns_fifo_singleflight_and_independent_sessions():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    entered, release = asyncio.Event(), asyncio.Event()
    calls = []
    async def forward(inputs):
        invocation = current_forward_invocation()
        calls.append(invocation.request.gc_id)
        if invocation.request.gc_id == 'first':
            entered.set()
            await release.wait()
        return {'value':inputs['request']}
    engine = ControlFlowEngine(GraphParser(path).compile(),worker_count=4)
    engine.register_forward('worker.interface.constant',forward)
    first = engine.start_graph_call(RequestKey('shared','first'),'run',{'request':1})
    await entered.wait()
    same = engine.start_graph_call(first.request,'run',{'request':999})
    second = engine.start_graph_call(RequestKey('shared','second'),'run',{'request':2})
    independent = engine.start_graph_call(RequestKey('other','third'),'run',{'request':3})
    assert (await independent.wait())[0].data == {'value':3}
    assert calls == ['first','third']
    second_started = asyncio.create_task(second.wait_started())
    await asyncio.sleep(0.02)
    assert not second_started.done()
    release.set()
    assert await second_started
    assert (await first.drain())[0].data == {'value':1}
    assert (await same.drain())[0].data == {'value':1}
    assert (await second.drain())[0].data == {'value':2}
    assert calls == ['first','third','second'] and engine.context_count == 0
    await engine.close()
asyncio.run(main())
''')


def test_native_engine_preserves_opaque_objects_and_scoped_lifetime():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    payload = object()
    async def forward(meta,inputs):
        assert inputs['request'] is payload
        assert meta.user_meta['object'] is payload
        assert meta.request_key == RequestKey('s','opaque')
        return {'value':payload}
    engine = ControlFlowEngine(GraphParser(path).compile())
    engine.register_forward('worker.interface.constant',forward,legacy=True)
    handle = engine.start_graph_call(RequestKey('s','opaque'),'run',{'request':payload},{'object':payload})
    results = await handle.drain()
    assert results[0].data['value'] is payload
    assert len(engine.boundary._arena) == 3
    assert engine.boundary.release(handle.request) == 3
    assert len(engine.boundary._arena) == 0 and results[0].data['value'] is payload
    await engine.close()
asyncio.run(main())
''')


def test_native_engine_failure_cancel_and_64_calls_drain_without_original_imports():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    entered, release = asyncio.Event(),asyncio.Event()
    async def forward(inputs):
        invocation = current_forward_invocation()
        if inputs['request'] == -1:
            raise ValueError('business failed')
        if inputs['request'] == -2:
            entered.set()
            await release.wait()
            assert invocation.cancellation.cancelled
        return {'value':inputs['request']}
    engine = ControlFlowEngine(GraphParser(path).compile(),worker_count=4)
    engine.register_forward('worker.interface.constant',forward)
    failed = engine.start_graph_call(RequestKey('fail','g'),'run',{'request':-1})
    results = await failed.drain()
    assert [frame.kind for frame in results] == ['error']
    assert 'ValueError: business failed' in results[0].error
    cancelled = engine.start_graph_call(RequestKey('cancel','g'),'run',{'request':-2})
    await entered.wait()
    await cancelled.request_cancel('stop')
    release.set()
    result = await cancelled.drain()
    assert [frame.kind for frame in result] == ['error']
    assert result[0].error == 'stop' and result[0].data['cancelled'] is True
    handles = [engine.start_graph_call(RequestKey('s'+str(i),'g'),'run',{'request':i}) for i in range(64)]
    results = await asyncio.gather(*(handle.drain() for handle in handles))
    assert [frames[0].data['value'] for frames in results] == list(range(64))
    assert all(frames[-1].kind == 'system_finish' for frames in results)
    assert engine.context_count == 0
    await engine.close()
asyncio.run(main())
''')


def test_sync_business_and_iterator_run_on_workers_with_invocation_context():
    run_python(BLOCK_OLD + BOOT + '''
import threading
async def main():
    owner = asyncio.get_running_loop()
    owner_thread = threading.get_ident()
    for asynchronous in (False, True):
        seen = []
        def frames():
            seen.append(threading.get_ident())
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                pass
            else:
                raise AssertionError('synchronous business occupied the event loop')
            assert current_forward_invocation().request.gc_id == 'affinity'
            yield {'value':1}
        def sync_forward(inputs):
            seen.append(threading.get_ident())
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                pass
            else:
                raise AssertionError('synchronous business occupied the event loop')
            return frames()
        async def async_forward(inputs):
            assert asyncio.get_running_loop() is owner
            return frames()
        engine = ControlFlowEngine(GraphParser(path).compile(),worker_count=2)
        engine.register_forward('worker.interface.constant',async_forward if asynchronous else sync_forward)
        handle = engine.start_graph_call(RequestKey('s','affinity'),'run',{'request':0})
        assert (await handle.drain())[0].data == {'value':1}
        assert seen and all(thread != owner_thread for thread in seen)
        assert len(set(seen)) == 1
        await engine.close()
asyncio.run(main())
''')


@pytest.mark.parametrize('asynchronous', (False, True))
def test_sync_iterator_construction_steps_and_close_never_block_owner_loop(asynchronous):
    run_python(BLOCK_OLD + BOOT + f'\nasynchronous={asynchronous!r}\n' + r'''import threading
async def main():
    owner_thread = threading.get_ident()
    entered, release = threading.Event(), threading.Event()
    calls = []
    class Frames:
        def __iter__(self):
            calls.append(('iter', threading.get_ident()))
            return self
        def __next__(self):
            calls.append(('next', threading.get_ident()))
            assert current_forward_invocation().request.gc_id == 'blocking'
            if sum(name == 'next' for name, _ in calls) > 1:
                raise StopIteration
            entered.set()
            assert release.wait(5), 'owner loop was blocked by iterator business'
            return {'value': 7}
        def close(self):
            calls.append(('close', threading.get_ident()))
            assert current_forward_invocation().request.gc_id == 'blocking'
    def sync_forward(inputs):
        calls.append(('call', threading.get_ident()))
        return Frames()
    async def async_forward(inputs):
        assert threading.get_ident() == owner_thread
        return Frames()
    engine = ControlFlowEngine(GraphParser(path).compile(), worker_count=2)
    engine.register_forward('worker.interface.constant', async_forward if asynchronous else sync_forward)
    handle = engine.start_graph_call(RequestKey('s', 'blocking'), 'run', {'request': 0})
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        release.set()
        result = await handle.drain()
        assert result[0].data == {'value': 7}
        assert calls[-1][0] == 'close'
        assert all(thread != owner_thread for _, thread in calls)
        assert len({thread for _, thread in calls}) == 1
    finally:
        release.set()
        await engine.close()
asyncio.run(main())
''')


def test_native_cancellation_subscription_wakes_business_without_polling():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    entered = asyncio.Event()
    subscriptions = []
    async def forward(inputs):
        token = current_forward_invocation().cancellation
        subscriptions.append(token.when_cancelled())
        entered.set()
        await asyncio.wrap_future(token.when_cancelled())
        assert token.cancelled
        assert await asyncio.wrap_future(token.when_cancelled()) is None
        return {'value':1}
    engine = ControlFlowEngine(GraphParser(path).compile())
    try:
        engine.register_forward('worker.interface.constant',forward)
        handle = engine.start_graph_call(RequestKey('s','g'),'run',{'request':0})
        await entered.wait()
        await handle.request_cancel('native cancellation subscription')
        assert await asyncio.wait_for(asyncio.wrap_future(subscriptions[0]), 2) is None
        assert subscriptions[0].done() and not subscriptions[0].cancelled()
        results = await asyncio.wait_for(handle.drain(),2)
        assert results[0].error == 'native cancellation subscription'
        assert engine.context_count == 0
    finally:
        # Assertions must not leave a native owner calling Python at shutdown.
        await engine.close()
asyncio.run(main())
''')


def test_native_payload_lifetime_follows_physical_drain_and_last_consumer():
    run_python(BLOCK_OLD + BOOT + '''
import gc, weakref
class Payload: pass
async def main():
    payload = Payload()
    weak = weakref.ref(payload)
    gate = asyncio.Event()
    async def forward(inputs):
        yield {'value':inputs['request']}
        await gate.wait()
    engine = ControlFlowEngine(GraphParser(path).compile())
    engine.register_forward('worker.interface.constant', forward)
    request = RequestKey('lifetime','first')
    first = engine.start_graph_call(request,'run',{'request':payload})
    second = engine.start_graph_call(request,'run',{'request':payload})
    stream = first.__aiter__()
    frame = await anext(stream)
    assert frame.data['value'] is payload
    del payload, frame
    gc.collect()
    assert weak() is not None
    gate.set()
    assert (await first.drain())[0].data['value'] is weak()
    await stream.aclose()
    del stream, first
    gc.collect()
    assert weak() is not None
    assert (await second.wait())[0].data['value'] is weak()
    del second
    gc.collect()
    assert weak() is None
    assert len(engine.boundary._arena)==0
    assert engine.boundary._arena.retained_request_count==0
    await engine.close()
asyncio.run(main())
''')


def test_memory_peer_retirement_cannot_release_live_origin_opaque_values():
    run_python(BLOCK_OLD + BOOT + '''
import gc, json, weakref
from omni_flow.control_flow.sdk.execution import ObjectBoundary
from omni_flow.control_flow.sdk.transport_memory import InMemoryTransport
class Value: pass
async def main():
    transport = InMemoryTransport()
    owner, peer = ObjectBoundary(), ObjectBoundary()
    owner._arena.install_outbound(transport._native, 'default')
    peer._arena.install_outbound(transport._native, 'default')
    entered, release = asyncio.Event(), asyncio.Event()
    async def forward(inputs):
        entered.set()
        await release.wait()
        return {'value': inputs['request']}
    engine = ControlFlowEngine(GraphParser(path).compile(), boundary=owner, transport=transport)
    engine.register_forward('worker.interface.constant', forward)
    request = RequestKey('memory-owner', 'physical')
    value = Value()
    reference = weakref.ref(value)
    handle = engine.start_graph_call(request, 'run', {'request': value})
    await entered.wait()
    encoded = owner.encode(request, {'value': value})
    assert peer.decode(request, encoded)['value'] is value
    try:
        peer.decode(RequestKey('other-session', 'physical'), encoded)
    except KeyError:
        pass
    else:
        raise AssertionError('shared arena crossed request ownership')
    peer.retire_request(request)
    assert peer.decode(request, encoded)['value'] is value
    del handle, value
    gc.collect()
    assert reference() is not None
    release.set()
    await engine.close()
    gc.collect()
    assert reference() is None
asyncio.run(main())
''')


def test_512_async_forwards_cross_one_barrier_without_recursive_worker_waits():
    run_python(BLOCK_OLD + BOOT + """
async def main():
    count = 0
    release = asyncio.Event()
    async def business(inputs):
        nonlocal count
        count += 1
        if count == 512:
            release.set()
        await release.wait()
        return {'value': inputs['request']}
    engine = ControlFlowEngine(GraphParser(path).compile(),
        {'worker.interface.constant': business}, worker_count=4)
    handles = await asyncio.gather(*(engine.start_graph_call(
        RequestKey(f'barrier-{index}', 'run'), 'run', {'request': index})
        for index in range(512)))
    results = await asyncio.wait_for(asyncio.gather(*(handle.wait() for handle in handles)), 30)
    assert count == 512
    for index, frames in enumerate(results):
        assert any(frame.data.get('value') == index for frame in frames)
        assert all(frame.error is None for frame in frames)
    await asyncio.gather(*(handle.drain() for handle in handles))
    await engine.close()
asyncio.run(main())
""")


def test_engine_cancel_ids_use_uuid4_identity():
    run_python(BLOCK_OLD + """
import concurrent.futures, uuid
from omni_flow.control_flow.sdk.execution import _CancellationObservation
future = concurrent.futures.Future()
future.set_result(None)
ids = {_CancellationObservation(future, ()).cancel_id for _ in range(16)}
assert len(ids) == 16
assert all(len(value) == 32 and uuid.UUID(hex=value).version == 4 for value in ids)
assert _CancellationObservation(future, (), 'caller-id').cancel_id == 'caller-id'
""")


def test_native_execution_uses_direct_keys_and_objects_without_json_text():
    run_python(BLOCK_OLD + BOOT + """
import json
async def main():
    engine = ControlFlowEngine(GraphParser(path).compile())
    payload = object()
    request = RequestKey('direct-boundary', 'objects')
    async def forward(inputs):
        invocation = current_forward_invocation()
        assert isinstance(invocation.request, RequestKey)
        assert invocation.request == request
        assert inputs['request'] is payload
        yield {'value': payload}
        yield {'value': (1 << 100) + 17}
    engine.register_forward('worker.interface.constant', forward)
    original_loads, original_dumps = json.loads, json.dumps
    def forbidden(*args, **kwargs):
        raise AssertionError('same-process execution converted JSON text')
    json.loads = json.dumps = forbidden
    try:
        handle = await engine.start_graph_call(request, 'run', {'request': payload})
        assert handle.request == request and isinstance(handle._native.request, RequestKey)
        results = await handle.drain()
        assert results[0].data['value'] is payload
        assert results[1].data['value'] == (1 << 100) + 17
        assert engine.context_count == 0
        await engine.close()
    finally:
        json.loads, json.dumps = original_loads, original_dumps
asyncio.run(main())
""")


@pytest.mark.parametrize('legacy', (False, True))
def test_forward_and_result_carriers_keep_native_fields_until_the_actual_consumer(legacy):
    run_python(BLOCK_OLD + BOOT + f'\nlegacy={legacy!r}\n' + '''
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.payload import decode_event
from omni_flow.control_flow.sdk.execution import _await_native
import threading
async def main():
    module = native()
    class Payload: pass
    payload = Payload()
    owner_thread = threading.get_ident()
    observed = []
    engine = ControlFlowEngine(GraphParser(path).compile())
    original = engine._native
    class Emitter:
        def __init__(self, owner): self.owner = owner
        def emit(self, fields):
            assert isinstance(fields, module.NativeEncodedFields)
            return self.owner.emit(fields)
        def emit_async(self, fields, event_loop, port):
            assert isinstance(fields, module.NativeEncodedFields)
            return self.owner.emit_async(fields, event_loop, port)
        def transfer_iterator(self, iterator):
            def checked():
                try:
                    for fields in iterator:
                        assert isinstance(fields, module.NativeEncodedFields)
                        yield fields
                finally:
                    iterator.close()
            return self.owner.transfer_iterator(checked())
        def finish(self): return self.owner.finish()
        def fail(self, *args): return self.owner.fail(*args)
    class NativeProbe:
        def __getattr__(self, name): return getattr(original, name)
        def register_forward(self, node, callback, synchronous, dispatch=False):
            def invoke(prepared, emitter, cancellation):
                assert isinstance(prepared, module.ForwardArguments)
                return callback(prepared, Emitter(emitter), cancellation)
            return original.register_forward(node, invoke, synchronous, dispatch)
        def start_graph_call(self, request, graph_call, inputs, metadata, setup, *, retain_results=False):
            assert isinstance(inputs, module.NativeEncodedFields)
            assert isinstance(metadata, module.NativeEncodedFields)
            return original.start_graph_call(request, graph_call, inputs, metadata, setup,
                                             retain_results=retain_results)
    engine._native = NativeProbe()
    def check(inputs):
        invocation = current_forward_invocation()
        assert inputs['request'] is payload
        assert invocation.user_meta['object'] is payload
        assert invocation.request == RequestKey('carrier',str(legacy))
        if not legacy: assert threading.get_ident() == owner_thread
        observed.append(True)
        return {'value': payload}
    def sync(meta, inputs):
        assert meta.user_meta['object'] is payload
        return iter((check(inputs),))
    async def asynchronous(inputs):
        yield check(inputs)
        await asyncio.sleep(0)
        yield {'value': payload}
    engine.register_forward('worker.interface.constant', sync if legacy else asynchronous, legacy=legacy)
    handle = await engine.start_graph_call(RequestKey('carrier',str(legacy)), 'run',
                                         {'request':payload}, {'object':payload})
    try:
        frames = await handle.drain()
        encoded = await _await_native(handle._native.wait())
        assert all(isinstance(frame, module.ResultEnvelopeCarrier) for frame in encoded)
        assert isinstance(await _await_native(handle._native.next_result(0)), module.ResultEnvelopeCarrier)
        assert await _await_native(handle._native.next_result(len(encoded))) is None
        decoded = tuple(decode_event(engine.boundary, frame, 'result_envelope') for frame in encoded)
        assert all(left is right for left,right in zip(frames,decoded))
        assert frames[0].data['value'] is payload
        assert handle._context.user_meta['object'] is payload
        assert len(observed) == 1
        assert frames[-1].success
    finally:
        await engine.close()
asyncio.run(main())
''')


def test_forward_carrier_calls_actual_custom_boundary_on_its_original_thread():
    run_python(BLOCK_OLD + BOOT + '''
from omni_flow.control_flow.sdk.execution import ObjectBoundary
import threading
async def main():
    owner_thread = threading.get_ident()
    class Payload: pass
    payload = Payload()
    calls = []
    class Boundary(ObjectBoundary):
        def encode(self, request, value):
            calls.append(('encode', threading.get_ident()))
            return super().encode(request, value)
        def decode(self, request, value, *, grouped=False):
            assert threading.get_ident() == owner_thread
            calls.append(('decode', threading.get_ident()))
            return super().decode(request, value, grouped=grouped)
    boundary = Boundary()
    async def business(inputs):
        assert inputs['request'] is payload
        assert current_forward_invocation().user_meta['object'] is payload
        return {'value':payload}
    engine = ControlFlowEngine(GraphParser(path).compile(), {'worker.interface.constant':business}, boundary=boundary)
    handle = await engine.start_graph_call(RequestKey('carrier','custom'),'run', {'request':payload}, {'object':payload})
    try:
        frames = await handle.drain()
        assert frames[0].data['value'] is payload
        before = sum(name == 'decode' for name,_ in calls)
        assert handle.results[0] is frames[0]
        assert sum(name == 'decode' for name,_ in calls) > before
        assert any(name == 'encode' for name,_ in calls)
        assert frames[-1].success
    finally:
        await engine.close()
asyncio.run(main())
''')


@pytest.mark.parametrize('legacy', (False, True))
def test_forward_carrier_preserves_metadata_constructor_then_input_adapter_order(legacy):
    run_python(BLOCK_OLD + BOOT + f'\nlegacy={legacy!r}\n' + '''
import sys, threading, types
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk import execution as engine_module
async def main():
    owner_thread = threading.get_ident()
    calls = []
    tensor_module = types.ModuleType('omni_flow.data_flow.client.types')
    class AllocationInfo:
        @classmethod
        def from_json(cls, value):
            assert threading.get_ident() == owner_thread
            calls.append(value['stage'])
            return value['stage']
    tensor_module.AllocationInfo = AllocationInfo
    previous = sys.modules.get(tensor_module.__name__)
    sys.modules[tensor_module.__name__] = tensor_module
    class Room:
        def __int__(self):
            current = current_forward_invocation()
            assert current.request == RequestKey('carrier-order','stages')
            assert type(current) is native().ForwardInvocation
            calls.append('request_meta')
            return 17
    plan = GraphParser(path).compile()
    engine = ControlFlowEngine(plan)
    unused_native = engine._native
    # This controlled local native engine has no inbound materializer. The
    # encoded adapter must therefore be decoded by the actual business bridge,
    # rather than being localized earlier during transport admission.
    engine._native = native().ControlFlowEngine(plan)
    async def business(*args):
        if legacy:
            meta, inputs = args
            assert meta.request_key == RequestKey('carrier-order','stages')
        else:
            inputs, = args
        assert inputs == {'request':'input'}
        calls.append('business')
        return {'value':1}
    def input_adapter(value):
        assert threading.get_ident() == owner_thread
        current = current_forward_invocation()
        assert current.request == RequestKey('carrier-order','stages')
        assert current.user_meta['proof'] == 'metadata'
        assert current.base_path and all(token.node_key for token in current.base_path)
        assert type(current) is native().ForwardInvocation
        assert value == {'request':'input'}
        calls.append('adapter')
        return value
    engine.register_forward('worker.interface.constant', business, legacy=legacy,
                            input_adapter=input_adapter)
    def adapter(stage):
        return {'__omni_transport_adapter_v1__':'omni.tensor-meta/v1', 'value':{'stage':stage}}
    request = RequestKey('carrier-order','stages')
    lease = engine.boundary._arena.lease(request)
    from omni_flow.control_flow.sdk.execution import EngineGraphCall, _await_native
    try:
        owner = engine._native.start_graph_call(request, 'run',
            {'request':adapter('input')}, {'proof':adapter('metadata'),
                'dp_room':engine.boundary.encode(request, {'room': Room()})['room']})
        handle = EngineGraphCall(owner, engine.boundary, lease, engine)
        frames = await asyncio.wait_for(handle.drain(),3)
        assert calls == (['metadata','input','request_meta','adapter','business'] if legacy
                         else ['metadata','input','adapter','business'])
        try:
            current_forward_invocation()
        except RuntimeError:
            pass
        else:
            raise AssertionError('business invocation leaked into the caller')
        assert frames[0].data == {'value':1} and frames[-1].success
    finally:
        await engine.close()
        await _await_native(unused_native.close())
        if previous is None:
            del sys.modules[tensor_module.__name__]
        else:
            sys.modules[tensor_module.__name__] = previous
asyncio.run(main())
''')


@pytest.mark.parametrize('mode', ['consume', 'cancel', 'abandon', 'wait'])
def test_retained_result_resources_survive_delayed_and_suspended_consumer(mode):
    run_python(BLOCK_OLD + BOOT + f'\nmode={mode!r}\n' + '''
async def main():
    releases=[]
    class Payload:
        def read(self):
            assert not releases, 'result resources released before consumption'
            return 73
    payload=Payload()
    engine=ControlFlowEngine(GraphParser(path).compile(),{
        'worker.interface.constant':lambda inputs:{'value':payload}})
    handle=await engine.start_graph_call(RequestKey('consumer-fence',mode),'run',{'request':1},
        retain_results=True,idle_resource_releaser=lambda:releases.append(True))
    # Publication alone must not release descriptors before a consumer borrows.
    for _ in range(200):
        if handle.results:break
        await asyncio.sleep(.005)
    assert handle.results
    await asyncio.sleep(.03)
    assert releases==[],releases
    if mode=='wait':
        frames=await asyncio.wait_for(handle.wait(),3)
    else:
        iterator=handle.__aiter__()
        first=await asyncio.wait_for(anext(iterator),3)
        assert first.data['value'].read()==73
        await asyncio.sleep(.03)
        assert first.data['value'].read()==73
        if mode=='cancel':
            await handle.request_cancel('consumer cancelled')
            await asyncio.sleep(.03)
            assert releases==[],releases
        if mode in ('cancel','abandon'):
            await iterator.aclose()
            frames=await asyncio.wait_for(handle.drain(),3)
        else:
            frames=[frame async for frame in iterator]
    await asyncio.wait_for(handle.drain(),3)
    assert releases==[True],releases
    assert frames and (frames[-1].success or mode=='cancel'),frames
    await engine.close()
asyncio.run(main())
''')


@pytest.mark.parametrize('cancel_borrow', (False, True))
def test_role_result_borrow_keeps_native_resources_without_constructing_sdk_context(cancel_borrow):
    run_python(BLOCK_OLD + BOOT + f'\ncancel_borrow={cancel_borrow!r}\n' + '''
import gc,torch
from omni_flow.control_flow.sdk.role import RoleImpl
from omni_flow.control_flow.tests.native_request_harness import tensor_memory
from omni_flow.control_flow.sdk.execution import _await_native
async def main(memory):
    releases=[]
    class Payload:
        def read(self):
            assert releases == [], 'physical cleanup overtook a borrowed result'
            return 73
    class Role(RoleImpl):
        async def _perform_request_resource_release(self, request):
            releases.append(request)
            return await super()._perform_request_resource_release(request)
    payload=Payload()
    request=RequestKey('native-consumer',str(cancel_borrow))
    async def forward(inputs):
        tensor=await memory.create_output_async('borrowed',request.gc_id,(1,),torch.int64,'cpu',session_id=request.session_id)
        tensor[0]=73
        payload.allocation=(await memory.wrap_output_for_return_async({'value':tensor}))['value'][0]
        del tensor;gc.collect()
        return {'value':inputs['request']}
    async def check_physical_borrow():
        assert (await memory.request_async('health'))['tmp_used_bytes']>=8
        tensor=(await memory.get_real_tensor_async({'value':[payload.allocation]}))['value']
        assert tensor.tolist()==[73]
        del tensor;gc.collect()
    engine=ControlFlowEngine(GraphParser(path).compile(), {
        'worker.interface.constant': forward}, graph_id='g')
    role=Role('entry','unused',engine=engine,_test_mode=True,
              _compiled_plans={'g':engine.plan},memory_manager=memory)
    role.start()
    iterator=None
    try:
        handle=await role.start_graph_call('run',request.session_id,{'request':payload},
                                         gc_id=request.gc_id,cancel_pre_call=False)
        owner=handle._handle._native.context
        async def published():
            while owner.snapshot()['unconsumed_results'] == 0:
                await asyncio.sleep(.001)
        await published()
        await _await_native(owner.wait_activations())
        assert releases == []
        assert not engine._context_views and not hasattr(engine, '_runtime_views')
        iterator=handle.__aiter__()
        first=await anext(iterator)
        assert first.wait_outputs_or['value'] is payload
        assert payload.read() == 73
        await check_physical_borrow()
        assert owner.snapshot()['unconsumed_results'] > 0
        if cancel_borrow:
            await handle.request_cancel('cancel while borrowing')
            await _await_native(owner.wait_activations())
        assert payload.read() == 73
        await check_physical_borrow()
        assert role.running_limiter.active_request_count == 1
        assert role._resources.generation_count == 1
        assert not engine._context_views and not hasattr(engine, '_runtime_views')
        if cancel_borrow:
            await iterator.aclose()
            frames=await handle.drain()
        else:
            frames=[first]+[frame async for frame in iterator]
            await handle.drain()
        if cancel_borrow:
            assert frames[-1].error == 'cancel while borrowing'
        else:
            assert frames[-1].is_system_finish
        assert frames[-1].success is (not cancel_borrow)
        assert releases == [request], releases
        assert (await memory.request_async('health'))['tmp_used_bytes']==0
        try:memory.resolve_request(request.gc_id,request.session_id)
        except (KeyError,RuntimeError):pass
        else:raise AssertionError('borrowed request survived its original physical retirement')
        assert role.running_limiter.active_request_count == role.request_limiter.active_request_count == 0
        assert role._admission.retained_count == role._resources.generation_count == 0
        assert role._active_cancel_interfaces.control_count == 0
        assert not engine._context_views and not hasattr(engine, '_runtime_views')
    finally:
        if iterator is not None:
            await iterator.aclose()
        await role.stop_async()
with tensor_memory() as memory:
    asyncio.run(asyncio.wait_for(main(memory),15))
''')


@pytest.mark.parametrize('fail_setup', (False, True))
def test_result_retention_preserves_sdk_setup_callbacks_and_initialization_rollback(fail_setup):
    run_python(BLOCK_OLD + BOOT + f'\nfail_setup={fail_setup!r}\n' + '''
import gc, weakref
from types import SimpleNamespace
from omni_flow.control_flow.sdk.execution import _await_native
async def main():
    calls=[]
    class Payload: pass
    payload=Payload()
    reference=weakref.ref(payload)
    request=RequestKey('retention-setup',str(fail_setup))
    async def business(inputs):
        calls.append('business')
        return {'value':inputs['request']}
    engine=ControlFlowEngine(GraphParser(path).compile(), {'worker.interface.constant':business},
        route_cache=SimpleNamespace(cleanup_request=lambda key: calls.append(('route',key))))
    view=engine._context_view
    owners=[]
    def setup_view(owner):
        owners.append(owner)
        if fail_setup:
            raise ValueError('SDK context setup rejected')
        calls.append('setup')
        return view(owner)
    engine._context_view=setup_view
    was_enabled=gc.isenabled()
    gc.disable()
    try:
        if fail_setup:
            try:
                engine.start_graph_call(request,'run',{'request':payload},retain_results=True,
                    pre_finish_finalizers=(lambda: calls.append('finalizer'),))
            except RuntimeError as error:
                assert 'SDK context setup rejected' in str(error)
            else:
                raise AssertionError('failed SDK setup was admitted')
            assert len(owners)==1
            await _await_native(owners.pop().wait_drained())
            assert calls == [] and engine.context_count == 0
            del payload
            assert reference() is None
            assert engine.boundary._arena.retained_request_count == 0
        else:
            handle=await engine.start_graph_call(request,'run',{'request':payload},retain_results=True,
                pre_finish_finalizers=(lambda: calls.append('finalizer'),),
                idle_resource_releaser=lambda: calls.append('idle'))
            assert len(owners)==1 and calls[0]=='setup'
            iterator=handle.__aiter__()
            first=await anext(iterator)
            assert first.data['value'] is payload
            await _await_native(owners[0].wait_activations())
            assert calls == ['setup','business'], calls
            frames=[first]+[frame async for frame in iterator]
            await handle.drain()
            assert frames[-1].success
            assert calls.count('idle')==calls.count('finalizer')==1, calls
            assert calls.count(('route',request))==1, calls
            assert calls.index(('route',request)) < calls.index('finalizer')
        await engine.close()
    finally:
        if was_enabled: gc.enable()
asyncio.run(asyncio.wait_for(main(),5))
''')


def test_async_forward_input_conversion_failure_delivers_terminal_and_next_request_runs():
    run_python(BLOCK_OLD + BOOT + '''
from omni_flow.control_flow.sdk.execution import ObjectBoundary
async def main():
    class Boundary(ObjectBoundary):
        reject = True
        def decode(self, request, value, *, grouped=False):
            if self.reject and isinstance(value, dict) and 'request' in value:
                raise ValueError('intentional input conversion failure')
            return super().decode(request, value, grouped=grouped)
    boundary = Boundary()
    calls = []
    async def business(inputs):
        calls.append(inputs)
        return {'value': 9}
    engine = ControlFlowEngine(GraphParser(path).compile(),
        {'worker.interface.constant': business}, boundary=boundary)
    try:
        failed = engine.start_graph_call(RequestKey('conversion', 'failed'), 'run', {'request': 0})
        result = await asyncio.wait_for(failed.drain(), 3)
        assert not calls
        assert any(frame.kind == 'error' and 'intentional input conversion failure' in frame.error
                   for frame in result), result
        boundary.reject = False
        next_call = engine.start_graph_call(RequestKey('conversion', 'next'), 'run', {'request': 1})
        result = await asyncio.wait_for(next_call.drain(), 3)
        assert result[0].data == {'value': 9}
        assert len(calls) == 1
    finally:
        await engine.close()
asyncio.run(main())
''')


def test_owner_loop_dispatch_c32_cancel_before_python_task_first_step_drains():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    entered = []
    async def business(inputs):
        entered.append(inputs['request'])
        await asyncio.Event().wait()
    engine = ControlFlowEngine(GraphParser(path).compile(),
        {'worker.interface.constant': business}, worker_count=4)
    handles = [engine.start_graph_call(RequestKey('dispatch-cancel', str(i)),
        'run', {'request': i}) for i in range(32)]
    # The loop has not yielded to the port reader. Cancellation can race both
    # native admission and Python Task construction, not only a running body.
    cancellations = [engine.cancel_gc(handle.request, 'cancel before dispatch') for handle in handles]
    try:
        await asyncio.wait_for(asyncio.gather(*cancellations), 5)
        results = await asyncio.wait_for(asyncio.gather(*(handle.drain() for handle in handles)), 5)
        assert all(any(frame.kind == 'error' for frame in result) for result in results)
        assert engine.context_count == 0
    finally:
        await engine.close()
asyncio.run(main())
''')


@pytest.mark.parametrize('cancel_one', (False, True))
def test_c32_suspended_cancel_policy_does_not_occupy_native_business_workers(cancel_one):
    run_python(BLOCK_OLD + BOOT + f'\ncancel_one={cancel_one!r}\n' + '''
async def main():
    seen, closed, business_calls = set(), set(), []
    all_entered, release = asyncio.Event(), asyncio.Event()
    async def policy(request):
        seen.add(request.gc_id)
        if len(seen) == 32:
            all_entered.set()
        try:
            await release.wait()
            return False
        finally:
            closed.add(request.gc_id)
    async def business(inputs):
        business_calls.append(inputs['request'])
        return {'value': inputs['request']}
    engine = ControlFlowEngine(GraphParser(path).compile(),
        {'worker.interface.constant': business}, worker_count=2, cancel_probe_fn=policy)
    handles = [engine.start_graph_call(RequestKey('policy-c32-' + str(i), str(i)), 'run', {'request': i})
               for i in range(32)]
    try:
        # A two-worker engine must admit all 32 suspended policies. Waiting on
        # Python Future.result() in either worker fails this contract.
        await asyncio.wait_for(all_entered.wait(), 5)
        if cancel_one:
            await asyncio.wait_for(handles[0].request_cancel('cancel pending policy'), 5)
            cancelled_result = await asyncio.wait_for(handles[0].drain(), 5)
            assert '0' in closed
            assert 0 not in business_calls
        release.set()
        remaining = handles[1:] if cancel_one else handles
        results = await asyncio.wait_for(asyncio.gather(*(handle.drain() for handle in remaining)), 5)
        if cancel_one:
            results.insert(0, cancelled_result)
        for index, result in enumerate(results):
            if cancel_one and index == 0:
                assert any(frame.kind == 'error' for frame in result)
            else:
                assert result[0].data == {'value': index}
        assert engine.context_count == 0
    finally:
        release.set()
        await engine.close()
asyncio.run(main())
''')

@pytest.mark.parametrize('asynchronous', (False, True))
def test_c32_sync_iterators_keep_context_and_thread_across_async_ack(asynchronous):
    run_python(BLOCK_OLD + BOOT + f'\nasynchronous={asynchronous!r}\n' + r'''
import contextvars, threading
async def main():
    marker = contextvars.ContextVar('iterator-owner')
    threads, closed = {}, set()
    def frames(index):
        token = marker.set(index)
        owner = threading.get_ident()
        threads[index] = owner
        try:
            for step in range(8):
                assert threading.get_ident() == owner
                assert marker.get() == index
                assert current_forward_invocation().request.session_id == f'session-{index}'
                yield {'value': (index, step)}
        finally:
            assert threading.get_ident() == owner
            assert marker.get() == index
            marker.reset(token)
            closed.add(index)
    def sync_forward(inputs):
        return frames(inputs['request'])
    async def async_forward(inputs):
        return frames(inputs['request'])
    engine = ControlFlowEngine(GraphParser(path).compile(), worker_count=2)
    engine.register_forward('worker.interface.constant', async_forward if asynchronous else sync_forward)
    try:
        handles = [engine.start_graph_call(RequestKey(f'session-{i}', 'request'),
                    'run', {'request': i}) for i in range(32)]
        results = await asyncio.wait_for(asyncio.gather(*(handle.drain() for handle in handles)), 10)
        for i, result in enumerate(results):
            assert all(frame.error is None for frame in result), result
            assert result[-1].success
            assert [frame.data['value'] for frame in result if 'value' in frame.data] == [(i, step) for step in range(8)]
        assert closed == set(range(32))
        assert len(set(threads.values())) <= 4
        assert threading.get_ident() not in threads.values()
    finally:
        await engine.close()
asyncio.run(main())
''')


@pytest.mark.parametrize('failure', [False, True])
def test_async_resource_cancel_hook_is_physically_drained_on_owner_loop(failure):
    run_python(BLOCK_OLD + BOOT + f'failure={failure!r}\n' + r'''
async def main():
    owner = asyncio.get_running_loop()
    entered, allow, started = asyncio.Event(), asyncio.Event(), asyncio.Event()
    closed = [];released=[]
    async def on_cancel(request):
        assert asyncio.get_running_loop() is owner
        entered.set()
        try:
            await allow.wait()
        finally:
            closed.append(request)
        if failure: raise ValueError('business resource cancellation failed')
    async def forward(inputs):
        started.set()
        await asyncio.Event().wait()
    engine = ControlFlowEngine(GraphParser(path).compile(), resource_cancel_fn=on_cancel)
    engine.register_forward('worker.interface.constant', forward)
    key = RequestKey('hook', 'physical')
    handle = engine.start_graph_call(key, 'run', {'request': 0})
    async def release_resources(): released.append(key)
    handle.register_pre_finish_finalizer(release_resources)
    try:
        await asyncio.wait_for(started.wait(), 2)
        await handle.request_cancel()
        await asyncio.wait_for(entered.wait(), 2)
        draining = asyncio.create_task(handle.drain())
        for _ in range(20): await asyncio.sleep(0)
        assert not draining.done() and not released, 'graph drain bypassed physical async hook'
        await handle.request_cancel()
        allow.set()
        try: await asyncio.wait_for(draining, 2)
        except RuntimeError as error:
            assert failure and 'business resource cancellation failed' in str(error),error
        else: assert not failure, 'resource callback failure was swallowed by graph cancellation'
        assert closed == [key] and released == [key], (closed,released)
    finally:
        allow.set()
        try: await engine.close()
        except RuntimeError as error:
            assert failure and 'business resource cancellation failed' in str(error),error
asyncio.run(main())
''')


def test_cancelled_iterator_waiting_for_admission_closes_without_waiting_for_other_business():
    run_python(BLOCK_OLD + BOOT + r'''
import threading
async def main():
    blocked, release, created, closed = (threading.Event() for _ in range(4))
    calls = []
    class Frames:
        def __iter__(self): return self
        def __next__(self):
            calls.append('next')
            raise AssertionError('cancelled queued iterator must not enter next')
        def close(self):
            assert current_forward_invocation().request.session_id == 'queued'
            calls.append('close')
            closed.set()
    def business(inputs):
        if inputs['request'] == 1:
            created.set()
            return Frames()
        def blocking():
            blocked.set()
            assert release.wait(5)
            yield {'value': 0}
        return blocking()
    engine = ControlFlowEngine(GraphParser(path).compile(), worker_count=1)
    engine.register_forward('worker.interface.constant', business)
    first = engine.start_graph_call(RequestKey('blocked', 'request'), 'run', {'request': 0})
    try:
        assert await asyncio.to_thread(blocked.wait, 2)
        second = engine.start_graph_call(RequestKey('queued', 'request'), 'run', {'request': 1})
        assert await asyncio.to_thread(created.wait, 2)
        await second.request_cancel()
        await asyncio.wait_for(second.drain(), 2)
        assert closed.is_set() and calls == ['close']
        assert not release.is_set()
    finally:
        release.set()
        await asyncio.wait_for(first.drain(), 2)
        await engine.close()
asyncio.run(main())
''')


def test_inherited_business_workers_and_streams_reject_before_native_locks():
    run_python(BLOCK_OLD + r'''
import atexit, contextvars, gc, os, signal, threading
from omni_flow.control_flow import native
bridge = native()
started, release = threading.Event(), threading.Event()
def held():
    started.set()
    assert release.wait(10)
future = bridge.sdk_call(held, (), contextvars.copy_context())
assert started.wait(3)
stream = bridge.sdk_stream(iter([1]), contextvars.copy_context())
child = os.fork()
if child == 0:
    signal.alarm(5)
    try:
        for operation in (lambda: bridge.sdk_call(lambda: None, (), contextvars.copy_context()),
                          stream.next, stream.close):
            try:
                operation()
            except RuntimeError as error:
                assert 'fork' in str(error), error
            else:
                raise AssertionError('inherited native runtime accepted work')
        del operation
        del stream
        gc.collect()
        atexit._run_exitfuncs()
    except BaseException:
        import traceback
        traceback.print_exc()
        os._exit(1)
    os._exit(0)
try:
    _, status = os.waitpid(child, 0)
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, status
finally:
    release.set()
future.result(3)
assert stream.next().result(3) == (False, 1)
stream.close().result(3)
''')


def test_resource_uncertainty_hook_uses_owner_dispatch_and_physical_drain():
    run_python(BLOCK_OLD + BOOT + r'''
async def main():
    owner = asyncio.get_running_loop()
    started, entered, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    closed = []
    async def forward(inputs):
        started.set()
        await asyncio.Event().wait()
    async def uncertain(request, reason):
        assert asyncio.get_running_loop() is owner
        entered.set()
        try:
            await release.wait()
        finally:
            closed.append((request, reason))
    engine = ControlFlowEngine(GraphParser(path).compile(), resource_uncertain_fn=uncertain)
    engine.register_forward('worker.interface.constant', forward)
    key = RequestKey('quarantine', 'owner-loop')
    handle = engine.start_graph_call(key, 'run', {'request': 0})
    try:
        await asyncio.wait_for(started.wait(), 2)
        handle._native.context.signal_work_incomplete('unknown physical completion')
        handle._native.context.signal_work_incomplete('duplicate notification')
        await asyncio.wait_for(entered.wait(), 2)
        await handle.request_cancel()
        draining = asyncio.create_task(handle.drain())
        for _ in range(20): await asyncio.sleep(0)
        assert not draining.done(), 'quarantine hook was not physically drained'
        release.set()
        try:
            await asyncio.wait_for(draining, 2)
        except RuntimeError as error:
            assert 'remote resource drain unconfirmed' in str(error)
        else:
            raise AssertionError('uncertain resource release reported success')
        assert closed == [(key, 'unknown physical completion')]
    finally:
        release.set()
        try:
            await engine.close()
        except RuntimeError as error:
            assert 'remote resource drain unconfirmed' in str(error)
asyncio.run(main())
''')


def test_pinned_stream_admission_does_not_reserve_all_slots_behind_one_worker():
    run_python(BLOCK_OLD + BOOT + r'''
import threading
async def main():
    engine = ControlFlowEngine(GraphParser(path).compile(), worker_count=4)
    lock = threading.Lock()
    first_wave = threading.Barrier(4)
    started = 0
    active = 0
    maximum = 0
    owners, closed = set(), set()
    def business(inputs):
        owner = threading.get_ident()
        def frames():
            nonlocal started, active, maximum
            assert threading.get_ident() == owner
            with lock:
                started += 1
                synchronize = started <= 4
                active += 1
                maximum = max(maximum, active)
                if synchronize: owners.add(owner)
            try:
                # Count actual synchronous work, not a generator suspended at
                # yield while native delivery owns its ACK and resource fence.
                try:
                    if synchronize: first_wave.wait(timeout=5)
                finally:
                    with lock: active -= 1
                yield {'value': inputs['request']}
            finally:
                assert threading.get_ident() == owner
                with lock: closed.add(inputs['request'])
        return frames()
    engine.register_forward('worker.interface.constant', business)
    handles = [engine.start_graph_call(RequestKey(f'parallel-{i}', str(i)), 'run', {'request': i})
               for i in range(32)]
    try:
        results = await asyncio.wait_for(asyncio.gather(*(h.wait() for h in handles)), 10)
        assert all(not r[0].error for r in results), [r[0].error for r in results]
        assert [r[0].data['value'] for r in results] == list(range(32))
        assert len(owners) == 4 and maximum == 4 and active == 0
        assert closed == set(range(32))
        await asyncio.gather(*(h.drain() for h in handles))
    finally:
        first_wave.abort()
        await engine.close()
asyncio.run(main())
''')


@pytest.mark.parametrize("data_first", [False, True])
def test_interpreter_exit_joins_running_native_completion_callbacks(tmp_path, data_first):
    marker = tmp_path / 'completion-drained'
    run_python(BLOCK_OLD + f'''
import threading, time
from pathlib import Path
if {data_first!r}:
    import omni_flow_data_flow_v2_native as data_native
from omni_flow.control_flow import native
import omni_flow_data_flow_v2_native as data_native
from omni_flow.control_flow.sdk.protocol import RequestKey
import contextvars
assert data_native.sdk_call(lambda: 19, (), contextvars.copy_context()).result(timeout=2) == 19
active = native().ActiveCancelInterfaces('worker')
request = RequestKey('session', 'shutdown-callback')
entry = active.enter(request, 'run', True, 'node', 'activation', 0)
future = active.wait_done(request, 'run')
entered = threading.Event()
main_thread = threading.get_ident()
def callback(_future):
    assert threading.get_ident() != main_thread
    entered.set()
    # Future.result() may return while an actual user callback releases GIL.
    time.sleep(0.2)
    import contextvars
    assert native().sdk_call(lambda: 17, (), contextvars.copy_context()).result(timeout=2) == 17
    assert data_native.sdk_call(lambda: 23, (), contextvars.copy_context()).result(timeout=2) == 23
    # Accepted user callbacks may reenter and join another native result while
    # process shutdown waits for them. Closing admission early deadlocks this.
    other = native().ActiveCancelInterfaces('nested-worker')
    nested = other.enter(request, 'nested', True, 'node', 'activation', 0)
    pending = other.wait_done(request, 'nested')
    other.leave(request, 'nested', nested['token'])
    try:
        pending.result(timeout=2)
    except BaseException:
        Path({str(marker)!r}).write_text(__import__('traceback').format_exc())
        raise
    Path({str(marker)!r}).write_text('drained')
future.add_done_callback(callback)
active.leave(request, 'run', entry['token'])
future.result(timeout=2)
assert entered.wait(2)
''')
    assert marker.read_text() == 'drained'


@pytest.mark.parametrize('hold_business_workers', [False, True])
def test_sync_iterator_ack_wait_releases_business_capacity_without_advancing_early(hold_business_workers):
    run_python(BLOCK_OLD + BOOT + f'\nhold_business_workers={hold_business_workers!r}\n' + r'''
import threading, tempfile
import contextvars
from pathlib import Path
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk import timeline
from omni_flow.control_flow.sdk.transport_memory import InMemoryTransport
async def main():
    count = 8
    release, all_sending = asyncio.Event(), asyncio.Event()
    entered, resumed, sending = set(), set(), set()
    blockers = []
    workers_release = threading.Event()
    workers_entered = [threading.Event() for _ in range(4)]
    def block_worker(index):
        workers_entered[index].set()
        assert workers_release.wait(8), 'business blockers were not released'
    class DelayedTransport(InMemoryTransport):
        async def send_data(self, event, **kwargs):
            if event.source_node == 'worker.interface.constant':
                sending.add(event.request.session_id)
                if len(sending) == count: all_sending.set()
                await release.wait()
            return await super().send_data(event, **kwargs)
    transport = DelayedTransport()
    def business(inputs):
        index = inputs['request']
        owner = threading.get_ident()
        entered.add(index)
        yield {'value': index}
        assert release.is_set(), 'iterator advanced before physical downstream ACK'
        assert threading.get_ident() == owner
        resumed.add(index)
    directory = tempfile.TemporaryDirectory()
    graph = Path(directory.name) / 'graph.py'
    graph.write_text("from omni_flow.control_flow.sdk.graph import Role, Placeholder\n"
                     "worker=Role(); sink=Role(); entry=Role(); request=Placeholder()\n"
                     "value=worker.constant(inputs=[request])\n"
                     "answer=sink.consume(inputs=[value])\n"
                     "entry._graph_call(name='run',inputs=[request],wait_outputs=[answer])\n")
    recorder = timeline.setup('worker', {'timeline': {'enabled': True, 'request_trace': {'enabled': True}}})
    timeline.set_enabled(True)
    timeline.set_request_trace_enabled(True)
    engine = ControlFlowEngine(GraphParser(str(graph)).compile(), worker_count=1, transport=transport)
    engine.register_forward('sink.interface.consume', lambda inputs: {'answer': inputs['value']})
    engine.register_forward('worker.interface.constant', business)
    for i in range(count):
        recorder.enable_request_trace(f'ack-capacity-{i}:request', 'request', session_id=f'ack-capacity-{i}', request_id='')
    handles = [engine.start_graph_call(RequestKey(f'ack-capacity-{i}', 'request'),
               'run', {'request': i}) for i in range(count)]
    try:
        try:
            await asyncio.wait_for(all_sending.wait(), 2)
        except TimeoutError as error:
            raise AssertionError(("ACK waits occupied business capacity", sorted(entered), sorted(sending))) from error
        assert entered == set(range(count)) and not resumed
        if hold_business_workers:
            blockers = [native().sdk_call(block_worker, (i,), contextvars.copy_context())
                        for i in range(4)]
            for started in workers_entered:
                assert await asyncio.to_thread(started.wait, 2)
        release.set()
        if hold_business_workers:
            # Physical native ACK/sealing can progress while all Python workers
            # are occupied; the iterator itself must remain pinned and paused.
            async def sent_all():
                while True:
                    sent = []
                    for i in range(count):
                        trace = recorder.call('request_trace', {'trace_id': f'ack-capacity-{i}:request'})
                        spans = [s for s in trace['spans'] if s['span_key']['node'] == 'worker.interface.constant']
                        sent.append(any(e['tag'] == '_send_done' for s in spans for e in s['events']))
                    if all(sent): return
                    await asyncio.sleep(.005)
            await asyncio.wait_for(sent_all(), 2)
            assert not resumed, 'Python generator ran outside its pinned workers'
            workers_release.set()
            for blocked in blockers: blocked.result(2)
        results = await asyncio.wait_for(asyncio.gather(*(handle.drain() for handle in handles)), 3)
        assert all(result[-1].success for result in results), results
        assert resumed == set(range(count))
    finally:
        workers_release.set()
        release.set()
        await asyncio.wait_for(asyncio.gather(*(handle.drain() for handle in handles)), 3)
        await engine.close()
        timeline.set_enabled(False)
        timeline.set_request_trace_enabled(False)
        timeline.set_recorder(None)
        recorder.stop()
        directory.cleanup()
asyncio.run(main())
''')


def test_sync_callback_and_first_iterator_step_share_one_business_admission():
    run_python(BLOCK_OLD + BOOT + r'''
import contextvars, threading, time
from omni_flow.control_flow import native
async def main():
    created, continue_creation, advanced = threading.Event(), threading.Event(), threading.Event()
    release_workers = threading.Event()
    blockers_started = [threading.Event() for _ in range(4)]
    marker = contextvars.ContextVar('first-step-context')
    def business(inputs):
        owner = threading.get_ident()
        marker.set(inputs['request'])
        created.set()
        assert continue_creation.wait(5)
        def stream():
            assert threading.get_ident() == owner
            assert marker.get() == inputs['request']
            advanced.set()
            yield {'value': inputs['request']}
        return stream()
    def block(index):
        blockers_started[index].set()
        assert release_workers.wait(5)
    engine = ControlFlowEngine(GraphParser(path).compile(), worker_count=1)
    engine.register_forward('worker.interface.constant', business)
    handle = engine.start_graph_call(RequestKey('first-step', 'request'), 'run', {'request': 7})
    blockers = []
    try:
        assert await asyncio.to_thread(created.wait, 2)
        blockers = [native().sdk_call(block, (i,), contextvars.copy_context()) for i in range(4)]
        deadline = time.monotonic() + 2
        while sum(e.is_set() for e in blockers_started) < 3:
            assert time.monotonic() < deadline
            await asyncio.sleep(.001)
        # Three other workers are occupied; one later job waits behind the
        # callback. Its iterator must not be requeued behind that unrelated job.
        continue_creation.set()
        assert await asyncio.to_thread(advanced.wait, 1), 'first next was queued a second time'
    finally:
        continue_creation.set()
        release_workers.set()
        for blocker in blockers:
            await asyncio.wrap_future(blocker)
        result = await asyncio.wait_for(handle.drain(), 3)
        await engine.close()
    assert result[-1].success and result[0].data == {'value': 7}
asyncio.run(main())
''')


def test_sync_function_returning_async_stream_keeps_native_delivery_off_business_workers():
    run_python(BLOCK_OLD + BOOT + r'''
import contextvars, tempfile, threading
from pathlib import Path
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.transport_memory import InMemoryTransport
async def main():
    loop = asyncio.get_running_loop()
    entered, emit, sent = asyncio.Event(), asyncio.Event(), asyncio.Event()
    release = threading.Event()
    blocked = [threading.Event() for _ in range(4)]
    async def stream():
        entered.set()
        await emit.wait()
        yield {'value': 19}
    def business(inputs):
        # Callable classification alone cannot identify the returned async stream.
        return stream()
    def block(index):
        blocked[index].set()
        assert release.wait(5)
    class Transport(InMemoryTransport):
        async def send_data(self, event, **kwargs):
            if event.source_node == 'worker.interface.constant':
                sent.set()
            return await super().send_data(event, **kwargs)
    with tempfile.TemporaryDirectory() as directory:
        graph = Path(directory) / 'graph.py'
        graph.write_text("from omni_flow.control_flow.sdk.graph import Role, Placeholder\n"
                         "worker=Role(); sink=Role(); entry=Role(); request=Placeholder()\n"
                         "value=worker.constant(inputs=[request])\n"
                         "answer=sink.consume(inputs=[value])\n"
                         "entry._graph_call(name='run',inputs=[request],wait_outputs=[answer])\n")
        engine = ControlFlowEngine(GraphParser(str(graph)).compile(), worker_count=1, transport=Transport())
        engine.register_forward('worker.interface.constant', business)
        engine.register_forward('sink.interface.consume', lambda inputs: {'answer': inputs['value']})
        handle = engine.start_graph_call(RequestKey('async-result', 'request'), 'run', {'request': 0})
        blockers = []
        try:
            await asyncio.wait_for(entered.wait(), 2)
            blockers = [native().sdk_call(block, (i,), contextvars.copy_context()) for i in range(4)]
            for event in blocked:
                assert await asyncio.to_thread(event.wait, 2)
            emit.set()
            await asyncio.wait_for(sent.wait(), 1)
        finally:
            release.set()
            emit.set()
            for blocker in blockers:
                await asyncio.wrap_future(blocker)
            result = await asyncio.wait_for(handle.drain(), 3)
            await engine.close()
        assert result[-1].success and result[0].data == {'answer': 19}
asyncio.run(main())
''')


def test_new_python_sessions_use_available_workers_before_binding_thread_affinity():
    run_python(BLOCK_OLD + BOOT + r'''
import contextvars, threading
from omni_flow.control_flow import native
async def main():
    occupied, release = threading.Event(), threading.Event()
    def blocker():
        occupied.set()
        assert release.wait(10)
    blocked = native().sdk_call(blocker, (), contextvars.copy_context())
    assert await asyncio.to_thread(occupied.wait, 2)
    engine = ControlFlowEngine(GraphParser(path).compile(), worker_count=4)
    marker = contextvars.ContextVar('available-session')
    closed = set()
    def business(inputs):
        owner = threading.get_ident()
        marker.set(inputs['request'])
        def stream():
            try:
                assert threading.get_ident() == owner
                assert marker.get() == inputs['request']
                yield {'value': inputs['request']}
            finally:
                assert threading.get_ident() == owner
                closed.add(inputs['request'])
        return stream()
    engine.register_forward('worker.interface.constant', business)
    handles = [engine.start_graph_call(RequestKey(f'available-{i}', str(i)), 'run', {'request': i})
               for i in range(16)]
    try:
        # There are three available workers. A newly created session must not
        # wait for an unrelated blocked worker chosen by round-robin assignment.
        results = await asyncio.wait_for(asyncio.gather(*(h.drain() for h in handles)), 3)
        assert all(r[-1].success for r in results), results
        assert [r[0].data['value'] for r in results] == list(range(16))
        assert closed == set(range(16))
    finally:
        release.set()
        await asyncio.wrap_future(blocked)
        await asyncio.gather(*(h.drain() for h in handles))
        await engine.close()
asyncio.run(main())
''')


@pytest.mark.parametrize('stream', [False, True])
def test_async_callable_objects_dispatch_without_a_business_worker(stream):
    run_python(BLOCK_OLD + BOOT + f'''
import functools
from unittest.mock import patch
from omni_flow.control_flow import native
from omni_flow.utils.native_runtime.calls import invoke_business
from omni_flow.utils.native_runtime.callbacks import is_async_callable
async def main():
    owner = asyncio.get_running_loop()
    class Parent:
        async def __call__(self, inputs):
            assert asyncio.get_running_loop() is owner
            await asyncio.sleep(0)
            return {{'value': inputs['request']}}
    class Child(Parent): pass
    class Stream:
        async def __call__(self, inputs):
            assert asyncio.get_running_loop() is owner
            await asyncio.sleep(0)
            yield {{'value': inputs['request']}}
    callback = functools.partial(Stream() if {stream!r} else Child())
    assert is_async_callable(callback)
    class AsyncOnly:
        def NativeBusinessSession(self):
            raise AssertionError('async hook borrowed a synchronous worker')
    result = await invoke_business(AsyncOnly(), callback, ({{'request': 7}},), stream=True)
    if {stream!r}:
        assert [row async for row in result] == [{{'value': 7}}]
    else:
        assert result == {{'value': 7}}
    engine = ControlFlowEngine(GraphParser(path).compile())
    engine.register_forward('worker.interface.constant', callback)
    try:
        handle = engine.start_graph_call(RequestKey('async-object', 'request'), 'run', {{'request': 9}})
        frames = await asyncio.wait_for(handle.drain(), 3)
        assert all(frame.error is None for frame in frames), frames
        assert [frame.data['value'] for frame in frames if 'value' in frame.data] == [9]
    finally:
        await engine.close()
asyncio.run(main())
''')


@pytest.mark.parametrize('field', ['resource_cancel_fn', 'resource_uncertain_fn'])
def test_resource_callbacks_reject_sync_business_before_binding(field):
    run_python(BLOCK_OLD + BOOT + f'field={field!r}\n' + r'''
import functools
from omni_flow.control_flow import native
calls=[]
def sync(*args): calls.append('sync')
async def async_hook(*args): pass
class Sync:
    def __call__(self,*args): calls.append('sync instance')
spoofed=Sync();spoofed.__call__=async_hook
for callback in (sync,functools.partial(sync),Sync(),spoofed):
    try: ControlFlowEngine(GraphParser(path).compile(),**{field:callback})
    except TypeError as error: assert 'requires an async business hook' in str(error),error
    else: raise AssertionError('SDK accepted synchronous resource callback')
    engine=ControlFlowEngine(GraphParser(path).compile())
    try:
        engine._native.set_resource_callbacks(**{('cancelled' if field=='resource_cancel_fn' else 'uncertain'):callback})
    except TypeError as error: assert 'requires an async business hook' in str(error),error
    else: raise AssertionError('native binding accepted synchronous resource callback')
assert calls==[],calls
''')


@pytest.mark.parametrize('field', ['resource_cancel_fn', 'resource_uncertain_fn'])
def test_resource_callbacks_revalidate_actual_callable_before_dispatch(field):
    run_python(BLOCK_OLD + BOOT + f'field={field!r}\n' + r'''
async def main():
    calls=[];started=asyncio.Event()
    class Hook:
        async def __call__(self,*args): calls.append('original')
    async def forward(inputs):
        started.set();await asyncio.Event().wait()
    engine=ControlFlowEngine(GraphParser(path).compile(),**{field:Hook()})
    engine.register_forward('worker.interface.constant',forward)
    handle=engine.start_graph_call(RequestKey('mutable-resource',field),'run',{'request':0})
    try:
        await asyncio.wait_for(started.wait(),2)
        def sync(self,*args): calls.append('unsafe synchronous body')
        Hook.__call__=sync
        if field=='resource_uncertain_fn':
            handle._native.context.signal_work_incomplete('unknown completion')
        await handle.request_cancel()
        try: await asyncio.wait_for(handle.drain(),2)
        except RuntimeError as error:
            assert 'requires an async business hook' in str(error),error
        else: raise AssertionError('mutated synchronous resource callback accepted')
        assert calls==[],calls
    finally:
        try: await engine.close()
        except RuntimeError as error:
            assert 'requires an async business hook' in str(error),error
asyncio.run(main())
''')


def test_resource_callback_failure_preserves_original_forward_error_and_physical_release_order():
    run_python(BLOCK_OLD + BOOT + r'''
async def main():
    go,entered,release=asyncio.Event(),asyncio.Event(),asyncio.Event();events=[]
    async def forward(inputs):
        await go.wait();raise ValueError('original forward failure')
    async def on_cancel(request):
        entered.set();await release.wait();events.append('cancel finished')
        raise RuntimeError('resource cancellation failure')
    async def release_resources(): events.append('resources released')
    engine=ControlFlowEngine(GraphParser(path).compile(),resource_cancel_fn=on_cancel)
    engine.register_forward('worker.interface.constant',forward)
    handle=engine.start_graph_call(RequestKey('causal-error','physical'),'run',{'request':0})
    handle.register_pre_finish_finalizer(release_resources)
    try:
        go.set();await asyncio.wait_for(entered.wait(),2)
        draining=asyncio.create_task(handle.drain())
        await asyncio.sleep(.02)
        assert not draining.done() and events==[],events
        release.set()
        try: await asyncio.wait_for(draining,2)
        except RuntimeError as error: assert 'resource cancellation failure' in str(error),error
        else: raise AssertionError('resource cleanup failure was swallowed')
        assert events==['cancel finished','resources released'],events
        errors=[frame.error for frame in handle.results if frame.kind=='error']
        assert errors and all('original forward failure' in error for error in errors),errors
        assert all('resource cancellation failure' not in error for error in errors),errors
    finally:
        release.set()
        try: await engine.close()
        except RuntimeError as error: assert 'resource cancellation failure' in str(error),error
asyncio.run(main())
''')


def test_resource_cancel_dispatch_admission_error_is_visible_in_physical_drain():
    run_python(BLOCK_OLD + BOOT + r'''
from omni_flow.control_flow import native
async def main():
    calls=[]
    async def cancelled(request): calls.append(request)
    # A native client may configure resource callbacks before binding its owner
    # dispatcher. Failure to dispatch cannot silently report a successful fence.
    engine=native().ControlFlowEngine(GraphParser(path).compile())
    engine.set_resource_callbacks(cancelled=cancelled)
    request=RequestKey('missing-owner','resource-cancel')
    engine.detached_context(request,'run',{})
    try:
        await asyncio.wait_for(asyncio.wrap_future(engine.cancel_gc_and_drain(request,'stop')),2)
    except RuntimeError as error:
        assert 'resource callback owner loop is not bound' in str(error),error
    else: raise AssertionError('resource cancellation dispatch admission failure was swallowed')
    assert calls==[],calls
asyncio.run(main())
''')
