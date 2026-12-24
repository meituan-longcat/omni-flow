"""Role cancellation wrappers preserve business scheduling and physical scope."""

import pytest

from test_python_roles import BLOCK_OLD, run_python


@pytest.mark.parametrize('kind', ['async', 'asyncgen', 'sync', 'syncgen'])
@pytest.mark.parametrize('cancel', [False, True])
def test_role_forward_scheduling_and_cancel_membership_follow_physical_completion(kind, cancel):
    run_python(BLOCK_OLD + f'\nkind={kind!r}\ncancel={cancel!r}\n' + '''
import asyncio
import threading
from omni_flow.control_flow.sdk.execution import current_forward_invocation
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.role import RoleImpl, NullMemoryManager

async def main():
    loop, owner_thread = asyncio.get_running_loop(), threading.get_ident()
    entered, finalizing = threading.Event(), threading.Event()
    gate, physical_release = threading.Event(), threading.Event()
    async_gate, async_release = asyncio.Event(), asyncio.Event()
    observed = []
    request = None
    asynchronous = kind in ('async', 'asyncgen')

    def observe(phase):
        invocation = current_forward_invocation()
        assert invocation.request == request
        assert invocation.node_key == 'worker.interface.constant'
        thread = threading.get_ident()
        if asynchronous or phase in ('enter', 'leave'):
            assert thread == owner_thread
            assert asyncio.get_running_loop() is loop
        else:
            assert thread != owner_thread
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                pass
            else:
                raise AssertionError('synchronous Role interface ran on an asyncio loop')
        observed.append((phase, thread))

    async def finish_async():
        observe('finally-enter')
        finalizing.set()
        # Repeated cancellation cannot pretend that business cleanup finished.
        release = asyncio.create_task(async_release.wait())
        while not release.done():
            try:
                await asyncio.shield(release)
            except asyncio.CancelledError:
                pass
        release.result()
        observe('finally-exit')

    def finish_sync():
        observe('finally-enter')
        finalizing.set()
        assert physical_release.wait(5), 'physical cleanup was not released'
        observe('finally-exit')

    async def async_forward(self, meta, inputs):
        observe('body')
        entered.set()
        try:
            await async_gate.wait()
            return {'value': inputs['request']}
        finally:
            await finish_async()

    async def async_frames(self, meta, inputs):
        observe('body')
        entered.set()
        try:
            yield {'value': inputs['request']}
            await async_gate.wait()
            yield {'value': inputs['request'] + 1}
        finally:
            await finish_async()

    def sync_forward(self, meta, inputs):
        observe('body')
        entered.set()
        try:
            assert gate.wait(5), 'synchronous call was not released'
            return {'value': inputs['request']}
        finally:
            finish_sync()

    def sync_frames(self, meta, inputs):
        observe('body')
        entered.set()
        try:
            yield {'value': inputs['request']}
            assert gate.wait(5), 'synchronous iterator was not released'
            yield {'value': inputs['request'] + 1}
        finally:
            finish_sync()

    class Role(RoleImpl):
        async def cancel_constant(self, context):
            # A real hook enables the native cancellation membership ledger.
            assert context.request == request

    Role.constant = {'async': async_forward, 'asyncgen': async_frames,
                     'sync': sync_forward, 'syncgen': sync_frames}[kind]
    plan = GraphParser('benchmark/control_flow/graph.py').compile()
    role = Role('worker', '', _test_mode=True, _compiled_plans={'g': plan},
                memory_manager=NullMemoryManager())
    role.start()
    consumer = None
    try:
        # The real Role start constructs and registers its cancellation wrapper.
        from omni_flow.control_flow.sdk.protocol import RequestKey
        request = RequestKey('scheduling', kind + ('-cancel' if cancel else '-success'))
        handle = await role.start_graph_call('run', request.session_id, {'request': 7},
                                            gc_id=request.gc_id, cancel_pre_call=False)
        async def consume():
            return [frame async for frame in handle]
        consumer = asyncio.create_task(consume())
        assert await asyncio.to_thread(entered.wait, 3), observed
        active = role._active_cancel_interfaces
        assert active.contains(request, 'constant') and active.member_count == 1
        assert observed[0][0] == 'body', observed
        if cancel:
            await role._cancel_request_local(request, cancel_id='test-cancel', reason='cancel business')
            await handle.request_cancel('cancel business')
        gate.set()
        async_gate.set()
        assert await asyncio.to_thread(finalizing.wait, 3), observed
        assert active.contains(request, 'constant') and active.member_count == 1
        assert not consumer.done(), 'cancellation completed before physical business cleanup'
        assert [phase for phase, _ in observed] == ['body', 'finally-enter'], observed
        physical_release.set()
        async_release.set()
        frames = await asyncio.wait_for(consumer, 3)
        await asyncio.wait_for(handle.drain(), 3)
        assert [phase for phase, _ in observed] == [
            'body', 'finally-enter', 'finally-exit'], observed
        assert active.active_count == active.member_count == 0
        assert not active.contains(request, 'constant')
        assert role._admission.retained_count == 0
        assert role.running_limiter.active_request_count == 0
        assert role._resources.quarantined_count == 0
        if cancel:
            assert frames[-1].success is False and 'cancel business' in frames[-1].error, frames
        else:
            assert frames[-1].is_system_finish and frames[-1].success, frames
            outputs = [frame.wait_outputs_or for frame in frames if frame.wait_outputs_or]
            assert outputs == ([{'value': 7}, {'value': 8}] if kind.endswith('gen') else [{'value': 7}]), outputs
        if not asynchronous:
            body_threads = {thread for phase, thread in observed if phase in (
                'body', 'finally-enter', 'finally-exit')}
            assert len(body_threads) == 1, observed
    finally:
        gate.set()
        async_gate.set()
        physical_release.set()
        async_release.set()
        if consumer is not None and not consumer.done():
            await asyncio.wait_for(consumer, 3)
        await role.stop_async()

asyncio.run(asyncio.wait_for(main(), 12))
''')


@pytest.mark.parametrize('fail', [False, True])
def test_first_python_advance_probes_are_ordered_once_and_include_failure(fail):
    run_python(BLOCK_OLD + f'\nfail={fail!r}\n' + '''
import asyncio
from omni_flow.control_flow.sdk import timeline
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.role import RoleImpl, NullMemoryManager

class Role(RoleImpl):
    def constant(self, meta, inputs):
        if fail:
            raise ValueError('first advance failed')
        yield {'value': 7}
        yield {'value': 8}

async def main():
    plan = GraphParser('benchmark/control_flow/graph.py').compile()
    role = Role('worker', '', _test_mode=True, _compiled_plans={'g': plan},
                memory_manager=NullMemoryManager())
    role.start()
    timeline.set_enabled(True)
    timeline.set_request_trace_enabled(True)
    try:
        handle = await role.start_graph_call('run', 'bridge-probes', {'request': 7},
                                            gc_id='call', cancel_pre_call=False)
        frames = [frame async for frame in handle]
        await handle.drain()
        assert frames[-1].success is (not fail)
        trace = role._timeline.call('request_trace', {'trace_id': 'bridge-probes:call'})
        spans = [span for span in trace['spans']
                 if span['span_key']['node'] == 'worker.interface.constant']
        assert len(spans) == 1, spans
        events = spans[0]['events']
        tags = ['_iface_begin', '_python_callback_enter', '_python_callback_exit',
                '_python_iterator_ready', '_python_first_next_enter', '_python_first_next_exit']
        indices = []
        for tag in tags:
            matching = [i for i, event in enumerate(events) if event['tag'] == tag]
            assert len(matching) == 1, (tag, events)
            indices.append(matching[0])
        assert indices == sorted(indices), events
        times = [events[i]['ts'] for i in indices]
        assert times == sorted(times), events
    finally:
        timeline.set_enabled(False)
        timeline.set_request_trace_enabled(False)
        await role.stop_async()
asyncio.run(main())
''')
