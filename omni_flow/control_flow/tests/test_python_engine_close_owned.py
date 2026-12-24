"""Original engine/dispatcher owners join shutdown in one native continuation."""
from test_python_roles import BLOCK_OLD,run_python

BOOT=r'''
import asyncio
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.execution import ControlFlowEngine
from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher
path='benchmark/control_flow/graph.py'
'''


def test_cancelled_standalone_close_still_retires_the_original_dispatch_port():
    run_python(BLOCK_OLD+BOOT+r'''
async def main():
    entered,finalizing,release=asyncio.Event(),asyncio.Event(),asyncio.Event()
    count=[]
    async def forward(inputs):
        entered.set()
        try:await asyncio.Event().wait()
        finally:
            finalizing.set()
            await release.wait()
            count.append('physical-finally')
    engine=ControlFlowEngine(GraphParser(path).compile(),{'worker.interface.constant':forward})
    port=engine._dispatcher_binding.port
    closing=None
    try:
        handle=await engine.start_graph_call(RequestKey('standalone','cancel-close'),'run',{'request':1})
        await entered.wait()
        closing=asyncio.create_task(engine.close())
        await finalizing.wait()
        closing.cancel()
        await asyncio.sleep(.01)
        assert not closing.done(), 'observer escaped the original physical engine drain'
        assert port.fileno()>=0, 'dispatcher closed before the callback finally'
        release.set()
        try:await asyncio.wait_for(closing,2)
        except asyncio.CancelledError:pass
        else:raise AssertionError('close observer cancellation was discarded')
        assert count==['physical-finally']
        assert port.fileno()==-1, 'cancelled observer skipped native dispatcher retirement'
        await engine.close()
    finally:
        release.set()
        if closing is not None:await asyncio.gather(closing,return_exceptions=True)
        if port.fileno()>=0:await engine._dispatcher_binding.close()
asyncio.run(asyncio.wait_for(main(),8))
''')


def test_parallel_standalone_close_observers_share_dispatch_retirement():
    run_python(BLOCK_OLD+BOOT+r'''
async def main():
    entered,finalizing,release=asyncio.Event(),asyncio.Event(),asyncio.Event()
    calls=[]
    async def forward(inputs):
        entered.set()
        try:await asyncio.Event().wait()
        finally:
            finalizing.set();await release.wait();calls.append('joined')
    engine=ControlFlowEngine(GraphParser(path).compile(),{'worker.interface.constant':forward})
    port=engine._dispatcher_binding.port
    closers=[]
    try:
        await engine.start_graph_call(RequestKey('standalone','parallel-close'),'run',{'request':1})
        await entered.wait()
        closers=[asyncio.create_task(engine.close()) for _ in range(8)]
        await finalizing.wait();await asyncio.sleep(.01)
        assert all(not close.done() for close in closers)
        release.set()
        assert await asyncio.gather(*closers)==[None]*8
        assert calls==['joined'] and port.fileno()==-1
    finally:
        release.set()
        if closers:await asyncio.gather(*closers,return_exceptions=True)
        if port.fileno()>=0:await engine._dispatcher_binding.close()
asyncio.run(asyncio.wait_for(main(),8))
''')


def test_close_rejects_a_foreign_dispatcher_before_changing_either_owner():
    run_python(BLOCK_OLD+BOOT+r'''
async def main():
    engine=ControlFlowEngine(GraphParser(path).compile())
    wrong=CallbackDispatcher(asyncio.get_running_loop(),native().NativeDispatchPort,native().NativeCompletionPort)
    try:
        try:engine._native.close_with_dispatcher(wrong.port,wrong.loop)
        except ValueError as error:assert 'another engine binding' in str(error)
        else:raise AssertionError('foreign callback port was accepted')
        assert engine._native.snapshot()['accepting']
        assert engine._dispatcher_binding.port.fileno()>=0 and wrong.port.fileno()>=0
        await engine.close()
        assert wrong.port.fileno()>=0
    finally:
        if engine._dispatcher_binding.port.fileno()>=0:await engine._dispatcher_binding.close()
        await wrong.close()
asyncio.run(main())
''')


def test_dispatch_close_failure_is_reported_and_explicit_retry_joins_same_closed_owner():
    run_python(BLOCK_OLD+BOOT+r'''
async def main():
    engine=ControlFlowEngine(GraphParser(path).compile())
    port=engine._dispatcher_binding.port
    loop=asyncio.get_running_loop();remove=loop.remove_reader;fd=port.fileno()
    errors=[]
    def failed_remove(value):
        result=remove(value)
        if value==fd and not errors:
            errors.append('reported');raise RuntimeError('actual owner-loop removal receipt failed')
        return result
    loop.remove_reader=failed_remove
    try:
        try:await engine.close()
        except RuntimeError as error:assert 'actual owner-loop removal receipt failed' in str(error),error
        else:raise AssertionError('native close erased the owner-loop failure')
        assert port.fileno()==fd and errors==['reported']
        await engine.close()
        assert port.fileno()==-1
    finally:
        loop.remove_reader=remove
        if port.fileno()>=0:await engine._dispatcher_binding.close()
asyncio.run(asyncio.wait_for(main(),5))
''')


def test_foreign_loop_close_keeps_business_and_port_delivery_on_original_owner():
    run_python(BLOCK_OLD+BOOT+r'''
import threading,concurrent.futures
async def main():
    entered,finalizing,release=asyncio.Event(),asyncio.Event(),asyncio.Event()
    owner=threading.get_ident();seen=[]
    async def forward(inputs):
        entered.set()
        try:await asyncio.Event().wait()
        finally:
            seen.append(threading.get_ident());finalizing.set();await release.wait()
            seen.append(threading.get_ident())
    engine=ControlFlowEngine(GraphParser(path).compile(),{'worker.interface.constant':forward})
    port=engine._dispatcher_binding.port
    done=concurrent.futures.Future()
    def observer():
        try:asyncio.run(engine.close())
        except BaseException as error:done.set_exception(error)
        else:done.set_result(None)
    thread=threading.Thread(target=observer)
    try:
        await engine.start_graph_call(RequestKey('standalone','foreign-loop-close'),'run',{'request':1})
        await entered.wait();thread.start();await finalizing.wait()
        assert not done.done() and port.fileno()>=0
        release.set();await asyncio.wait_for(asyncio.wrap_future(done),3)
        assert seen==[owner,owner] and port.fileno()==-1
    finally:
        release.set()
        if thread.ident is not None:
            await asyncio.wait_for(asyncio.wrap_future(done),3)
            thread.join(timeout=1);assert not thread.is_alive()
        if port.fileno()>=0:await engine._dispatcher_binding.close()
asyncio.run(asyncio.wait_for(main(),8))
''')


def test_detached_native_close_observer_cannot_discard_the_accepted_close_body():
    run_python(BLOCK_OLD+BOOT+r'''
from omni_flow.utils.native_runtime.asyncio import wrap_future
async def main():
    entered,finalizing,release=asyncio.Event(),asyncio.Event(),asyncio.Event()
    completed=[]
    async def forward(inputs):
        entered.set()
        try:await asyncio.Event().wait()
        finally:
            finalizing.set();await release.wait();completed.append('physical')
    engine=ControlFlowEngine(GraphParser(path).compile(),{'worker.interface.constant':forward})
    port=engine._dispatcher_binding.port;observed=None
    try:
        await engine.start_graph_call(RequestKey('standalone','native-detach-close'),'run',{'request':1})
        await entered.wait()
        observed=wrap_future(engine._native.close_with_dispatcher(port,engine._dispatcher_binding.loop))
        await finalizing.wait();observed.cancel()
        await asyncio.gather(observed,return_exceptions=True)
        assert observed.cancelled() and port.fileno()>=0 and completed==[]
        release.set()
        async def closed():
            while port.fileno()>=0:await asyncio.sleep(.001)
        await asyncio.wait_for(closed(),3)
        await engine.close()
        assert completed==['physical'] and engine._native.context_count==0
    finally:
        release.set()
        if observed is not None:await asyncio.gather(observed,return_exceptions=True)
        if port.fileno()>=0:await engine._dispatcher_binding.close()
asyncio.run(asyncio.wait_for(main(),8))
''')
