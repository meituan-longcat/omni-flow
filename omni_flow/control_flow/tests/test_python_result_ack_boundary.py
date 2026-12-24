"""Synchronous result admission must outlive cancellation of its waiter."""
import pytest

from test_python_roles import BLOCK_OLD, run_python


@pytest.mark.parametrize('mode', ('normal', 'cancel', 'failure'))
def test_result_ack_is_synchronous_and_waiter_cancellation_preserves_borrow(mode):
    run_python(BLOCK_OLD + f'\nmode={mode!r}\n' + '''
import asyncio
import concurrent.futures
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.execution import ControlFlowEngine
from omni_flow.control_flow.sdk.execution import _await_native
from omni_flow.control_flow.sdk.protocol import RequestKey, ResultKind

async def main():
    releases=[]
    published=asyncio.Event()
    proceed=asyncio.Event()
    class Payload:
        def read(self):
            assert not releases, 'cleanup overtook the result consumer'
            return 73
    payload=Payload()
    async def forward(inputs):
        yield {'value':payload}
        published.set()
        await proceed.wait()
        if mode=='failure':
            raise ValueError('failure after publication')
    engine=ControlFlowEngine(GraphParser(
        'benchmark/control_flow/graph.py').compile(),
        {'worker.interface.constant':forward})
    handle=await engine.start_graph_call(RequestKey('ack-boundary',mode),'run',
        {'request':1},retain_results=True,
        idle_resource_releaser=lambda:releases.append(True))
    try:
        await asyncio.wait_for(published.wait(),3)
        raw=await _await_native(handle._native.next_result(0))
        assert raw is not None
        assert handle.results[0].data['value'].read()==73
        before=handle._native.context.snapshot()['unconsumed_results']
        assert before==1
        # Invalid ACK must raise during the call itself, without an await.
        try:
            handle._native.next_result(10000)
        except Exception as exc:
            assert 'invalid sequential result acknowledgement' in str(exc)
        else:
            raise AssertionError('invalid ACK escaped as a future')
        assert handle._native.context.snapshot()['unconsumed_results']==before
        assert payload.read()==73
        # A failed Python waiter allocation cannot consume the previous borrow.
        # This is deliberately conservative: no native poll has been admitted.
        original_future=concurrent.futures.Future
        failure=RuntimeError('waiter allocation failed')
        def fail_future():
            raise failure
        concurrent.futures.Future=fail_future
        try:
            try:
                handle._native.next_result(1)
            except RuntimeError as observed:
                assert observed is failure
            else:
                raise AssertionError('waiter construction failure was deferred')
        finally:
            concurrent.futures.Future=original_future
        assert handle._native.context.snapshot()['unconsumed_results']==before
        assert payload.read()==73
        if mode=='cancel':
            await handle.request_cancel('cancel active borrow')
        elif mode=='failure':
            proceed.set()
        if mode!='normal':
            await asyncio.sleep(.03)
            assert payload.read()==73
        # ACK is complete on return, even if the caller never awaits its future.
        waiter=handle._native.next_result(1)
        # Source is still blocked in normal mode, so no terminal can race here.
        if mode=='normal':
            assert handle._native.context.snapshot()['unconsumed_results']==0
            assert waiter.cancel()
            assert handle._native.context.snapshot()['unconsumed_results']==0
        # A backwards ACK also fails synchronously after the cancelled waiter.
        try:
            handle._native.next_result(0)
        except Exception as exc:
            assert 'invalid sequential result acknowledgement' in str(exc)
        else:
            raise AssertionError('cancelled wait rolled back its ACK')
        proceed.set()
        frames=await asyncio.wait_for(handle.drain(),3)
        assert releases==[True], releases
        if mode=='normal':
            assert frames[-1].kind is ResultKind.SYSTEM_FINISH and frames[-1].success is True
        else:
            assert frames[-1].kind is ResultKind.ERROR
            assert frames[-1].error == ('cancel active borrow' if mode=='cancel' else 'ValueError: failure after publication')
            assert frames[-1].data['exception_type'] == ('CancelledError' if mode=='cancel' else 'ValueError')
    finally:
        proceed.set()
        await engine.close()
asyncio.run(main())
''')
