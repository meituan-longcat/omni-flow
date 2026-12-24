from omni_flow.compute_flow.utils.compute_executor import ComputeExecutor, ComputeCapacity
"""Actual encoder construction + original native RoleClosePlan, CPU by default.
The no-weights hook is business compute; no fake stop/resource implementation.
"""
import asyncio,threading
import importlib.util,os,sys
from pathlib import Path
selected_native=os.environ.get('OMNI_FLOW_TEST_NATIVE_LIBRARY')
if selected_native:
    import omni_flow.control_flow as package
    native_name='omni_flow.control_flow._native'
    current=sys.modules.get(native_name)
    if current is None or Path(current.__file__).resolve()!=Path(selected_native).resolve():
        spec=importlib.util.spec_from_file_location(native_name,selected_native)
        module=importlib.util.module_from_spec(spec);sys.modules[native_name]=module
        spec.loader.exec_module(module);package._native=module
from pathlib import Path
import pytest
import torch
from omni_flow.compute_flow.encoder.audio_encoder.base import AudioEncoderHook
class AudioHook(AudioEncoderHook):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.close_calls=0
    def prepare(self,payload,options): return payload
    def collate(self,prepared): return prepared
    def forward(self,batch): return batch
    def split(self,output,batch): return output
    def close(self):
        self.close_calls+=1
        if getattr(type(self),'fail_close',False) and self.close_calls==1:
            raise RuntimeError('original hook close failed')
from omni_flow.compute_flow.encoder.vision_encoder.base import VisionEncoderHook
class VisionHook(VisionEncoderHook):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.close_calls=0
    def prepare(self,payload,options): return payload
    def collate(self,prepared): return prepared
    def forward(self,batch): return batch
    def split(self,output,batch): return output
    def close(self):
        self.close_calls+=1
        if getattr(type(self),'fail_close',False) and self.close_calls==1:
            raise RuntimeError('original hook close failed')

class AwaitableAudioHook(AudioHook):
    def close(self):
        import weakref
        self.close_calls+=1
        async def invalid_business_cleanup():
            self.cleanup_started=True
        pending=invalid_business_cleanup()
        self.returned_close=weakref.ref(pending)
        return pending

class ReentrantAudioHook(AudioHook):
    def close(self):
        import asyncio
        self.close_calls+=1
        if getattr(self,'reenter',False):
            async def same_owner():
                if getattr(self,'child',False):
                    await asyncio.create_task(self.role.stop_async())
                else:
                    await self.role.stop_async()
            asyncio.run(same_owner())
        if getattr(self,'expired_child_probe',False):
            if self.close_calls==1:
                self.loop.call_soon_threadsafe(self.schedule_child)
                raise RuntimeError('first actual numerical callback failed')
            self.second_entered.set()
            assert self.release_second.wait(3)
        other=getattr(self,'other_role',None)
        if other is not None:other.stop()

from omni_flow.compute_flow.encoder.audio_encoder.role import BatchedAudioEncoderRole
from omni_flow.compute_flow.encoder.vision_encoder.role import BatchedVisionEncoderRole
from omni_flow.compute_flow.encoder.vision_encoder.pipeline import VisionBatchMember

def construct(kind='audio',**kwargs):
    cls=BatchedAudioEncoderRole if kind=='audio' else BatchedVisionEncoderRole
    return cls(name='cpu_encoder_close_probe',graph_path='',config={'backend_params':{'device':'cpu','dtype':'float32','model_path':'cpu-no-weights','hook_class':f'{__name__}.{kind.title()}Hook'},'prepare_workers':1,'prepare_capacity':32,'prepare_intraop_threads':1},_test_mode=True,**kwargs)
def executors(role):
    if hasattr(role,'_pipeline'):
        return (role._pipeline.prepare_executor,role._pipeline.forward_executor)
    return role._forward_executor,role._prepare_executor
async def until(predicate):
    async with asyncio.timeout(3):
        while not predicate(): await asyncio.sleep(.001)
def cleanup(role):
    for executor in executors(role): asyncio.run(executor.close())

@pytest.mark.parametrize('kind',['audio','vision'])
def test_idle_actual_encoder_closes_actual_hook_and_original_executors(kind):
    role=construct(kind)
    async def run():
        await role.stop_async()
        assert role._shutdown.status=='stopped' and not role._started
        assert role.hook.close_calls==1
        assert all(executor.native.is_sealed() for executor in executors(role))
        for executor in executors(role):
            with pytest.raises(RuntimeError,match='compute admission is closed'):
                await executor.call(lambda:None)
    try: asyncio.run(run())
    finally: cleanup(role)

@pytest.mark.parametrize('kind',['audio','vision'])
def test_cancelled_close_observer_keeps_every_original_compute_job_until_physical_exit(kind):
    role=construct(kind);release=threading.Event()
    entered=[threading.Event() for executor in executors(role)]
    exited=[threading.Event() for executor in executors(role)]
    def compute(index):
        entered[index].set()
        try:
            assert release.wait(5)
        finally: exited[index].set()
    async def run():
        jobs=[asyncio.create_task(executor.call(compute,index)) for index,executor in enumerate(executors(role))]
        await until(lambda:all(event.is_set() for event in entered))
        closing=asyncio.create_task(role.stop_async())
        try:
            await until(lambda:all(executor.native.is_sealed() for executor in executors(role)))
            assert role.hook.close_calls==0 and not any(event.is_set() for event in exited)
            closing.cancel();await asyncio.sleep(.01);closing.cancel();await asyncio.sleep(.01)
            assert not closing.done(),'close observer escaped live CPU jobs'
            assert role._shutdown.status=='stopping' and role.hook.close_calls==0
            release.set()
            with pytest.raises(asyncio.CancelledError): await asyncio.wait_for(closing,3)
            assert all(event.is_set() for event in exited)
            assert role.hook.close_calls==1 and role._shutdown.status=='stopped'
            await role.stop_async()
            assert role.hook.close_calls==1
            await asyncio.wait_for(asyncio.gather(*jobs),2)
        finally:
            release.set();await asyncio.gather(closing,*jobs,return_exceptions=True)
    try: asyncio.run(run())
    finally:
        release.set()
        cleanup(role)

@pytest.mark.parametrize('kind',['audio','vision'])
def test_actual_business_close_failure_is_retained_after_all_executor_cleanup_and_retry(kind):
    hook_cls=AudioHook if kind=='audio' else VisionHook
    hook_cls.fail_close=True
    role=construct(kind)
    async def run():
        try:
            with pytest.raises(RuntimeError,match='original hook close failed'):
                await role.stop_async()
            assert role._shutdown.status=='failed'
            assert role.hook.close_calls==1
            assert all(executor.native.is_sealed() for executor in executors(role))
            await role.stop_async()
            assert role._shutdown.status=='stopped' and role.hook.close_calls==2
        finally: hook_cls.fail_close=False
    try: asyncio.run(run())
    finally: cleanup(role)


def test_vision_close_waits_original_encode_task_finally_after_host_jobs_end():
    # Exercise the REAL public encode wrapper/active_tasks receipt; the
    # business _encode body intentionally waits an async finalizer after the
    # real original pipeline prepare and forward bodies have exited.
    finalizing=asyncio.Event();release=asyncio.Event();seen=[]
    class BusinessVision(BatchedVisionEncoderRole):
        async def _encode(self,*args):
            try:
                item=await self._pipeline.prepare(VisionBatchMember('payload',{},None),self.hook.prepare)
                return await self._pipeline.forward([item.prepared],lambda values:['result'],lambda error:None)
            finally:
                finalizing.set();await release.wait();seen.append('physical-finally')
    role=BusinessVision(name='cpu_vision_close_probe',graph_path='',config={'backend_params':{'device':'cpu','dtype':'float32','model_path':'cpu-no-weights','hook_class':__name__+'.VisionHook'},'prepare_workers':1,'prepare_capacity':32,'prepare_intraop_threads':1},_test_mode=True)
    async def run():
        encoding=asyncio.create_task(role.encode(None))
        await asyncio.wait_for(finalizing.wait(),3)
        assert role._compute_close.active_task_count==1
        closing=asyncio.create_task(role.stop_async())
        try:
            await until(lambda:all(executor.native.is_sealed() for executor in executors(role)))
            await asyncio.sleep(.02)
            assert not closing.done() and not encoding.done()
            assert role.hook.close_calls==0 and role._shutdown.status=='stopping'
            release.set()
            assert await encoding==['result']
            await asyncio.wait_for(closing,3)
            assert seen==['physical-finally'] and role.hook.close_calls==1
            assert role._compute_close.active_task_count==0
        finally:
            release.set();await asyncio.gather(encoding,closing,return_exceptions=True)
    try: asyncio.run(run())
    finally: cleanup(role)

@pytest.mark.skipif(not __import__('os').environ.get('OMNI_ENCODER_CLOSE_TEST_CUDA'),reason='explicit empty-GPU allocation required')
def test_shutdown_waits_actual_nondefault_cuda_stream_after_host_job_returns():
    role=BatchedAudioEncoderRole(name='cuda_encoder_close_probe',graph_path='',config={'backend_params':{'device':'cuda:0','dtype':'float32','model_path':'cuda-no-weights','hook_class':__name__+'.AudioHook'},'prepare_workers':1},_test_mode=True)
    producer=torch.cuda.Stream(device=role.device)
    completed=torch.cuda.Event()
    def submit_device_work():
        role.device_adapter.activate()
        with torch.cuda.stream(producer):
            torch.cuda._sleep(2_000_000_000)
            completed.record(producer)
    async def run():
        await role._forward_executor.call(submit_device_work)
        assert not completed.query(),'fixture needs outstanding nondefault-stream device work'
        closing=asyncio.create_task(role.stop_async())
        try:
            await until(lambda:all(executor.native.is_sealed() for executor in executors(role)))
            assert not completed.query(),'fixture GPU gate completed before observing shutdown'
            closing.cancel();await asyncio.sleep(.01);closing.cancel();await asyncio.sleep(.01)
            assert not closing.done() and role.hook.close_calls==0
            with pytest.raises(asyncio.CancelledError):await asyncio.wait_for(closing,5)
            assert completed.query(),'host-thread join was mistaken for device completion'
            assert role.hook.close_calls==1 and role._shutdown.status=='stopped'
        finally:await asyncio.gather(closing,return_exceptions=True)
    try:asyncio.run(run())
    finally:
        cleanup(role);role.device_adapter.synchronize()


def test_failed_device_fence_retains_actual_native_mm_before_hook_and_allows_explicit_retry():
    from omni_flow.control_flow.tests.native_request_harness import tensor_memory
    import gc
    with tensor_memory() as memory:
        memory._native_client.begin_request('close-sentinel','session')
        role=construct('audio',memory_manager=memory)
        real_fence=role.device_adapter.synchronize
        def broken_fence(): raise RuntimeError('declared device physical fence failed')
        role.device_adapter.synchronize=broken_fence
        async def allocate(name):
            tensor=await memory.create_output_async(name,'close-sentinel',(4,),torch.int64,'cpu',session_id='session')
            tensor.fill_(17);del tensor;gc.collect()
            await memory.finish_output_async(name,'close-sentinel','cpu',session_id='session')
        async def run():
            try:
                await allocate('before')
                with pytest.raises(RuntimeError,match='declared device physical fence failed'):await role.stop_async()
                assert role._shutdown.status=='failed' and role.hook.close_calls==0
                assert all(executor.native.is_sealed() for executor in executors(role))
                # Real original MM owner is still alive. This would fail if
                # resources/manager shutdown had crossed the failed GPU fence.
                await allocate('after-failed-device-fence')
                role.device_adapter.synchronize=real_fence
                await role.stop_async()
                assert role._shutdown.status=='stopped' and role.hook.close_calls==1
                with pytest.raises(RuntimeError):await allocate('after-stopped')
            finally:role.device_adapter.synchronize=real_fence
        try:asyncio.run(run())
        finally:cleanup(role)


def test_foreign_original_encode_task_snapshot_failure_preserves_hook_and_actual_mm():
    from omni_flow.control_flow.tests.native_request_harness import tensor_memory
    import gc
    with tensor_memory() as memory:
        memory._native_client.begin_request('foreign-sentinel')
        release=threading.Event();entered=threading.Event();exited=threading.Event();outcomes=[]
        class BusinessVision(BatchedVisionEncoderRole):
            async def _encode(self,*args):
                entered.set()
                try:
                    while not release.is_set():await asyncio.sleep(.001)
                finally:exited.set()
        role=BusinessVision(name='foreign_vision_close_probe',graph_path='',config={'backend_params':{'device':'cpu','dtype':'float32','model_path':'cpu-no-weights','hook_class':__name__+'.VisionHook'},'prepare_workers':1,'prepare_capacity':32,'prepare_intraop_threads':1},_test_mode=True,memory_manager=memory)
        def own_task():
            try:asyncio.run(role.encode(None))
            except BaseException as error:outcomes.append(error)
        thread=threading.Thread(target=own_task);thread.start()
        async def run():
            await until(entered.is_set)
            with pytest.raises(RuntimeError,match='different owner loop'):await role.stop_async()
            assert role._shutdown.status=='failed' and role.hook.close_calls==0
            tensor=await memory.create_output_async('retained','foreign-sentinel',(4,),torch.int64,'cpu')
            tensor.fill_(23);del tensor;gc.collect()
            await memory.finish_output_async('retained','foreign-sentinel','cpu')
            assert not exited.is_set() and role._compute_close.active_task_count
            release.set();await until(lambda:not role._compute_close.active_task_count)
            await role.stop_async()
            assert role._shutdown.status=='stopped' and role.hook.close_calls==1
        try:asyncio.run(run())
        finally:
            release.set();thread.join(3);assert not thread.is_alive()
            cleanup(role)
        assert not outcomes


def test_explicit_async_role_business_cleanup_keeps_original_task_finally_until_physical_end():
    entered=asyncio.Event();release=asyncio.Event();seen=[]
    class BusinessAudio(BatchedAudioEncoderRole):
        async def _stop_backend_before_infrastructure(self):
            entered.set()
            try:await release.wait()
            finally:seen.append('original async business finally')
    role=BusinessAudio(name='async_encoder_close_probe',graph_path='',config={'backend_params':{'device':'cpu','dtype':'float32','model_path':'cpu-no-weights','hook_class':__name__+'.AudioHook'},'prepare_workers':1},_test_mode=True)
    async def run():
        closing=asyncio.create_task(role.stop_async())
        try:
            await asyncio.wait_for(entered.wait(),3)
            assert role.hook.close_calls==1 and all(executor.native.is_sealed() for executor in executors(role))
            closing.cancel();await asyncio.sleep(.01);closing.cancel();await asyncio.sleep(.01)
            assert not closing.done() and not seen
            release.set()
            with pytest.raises(asyncio.CancelledError):await asyncio.wait_for(closing,3)
            assert seen==['original async business finally'] and role._shutdown.status=='stopped'
        finally:release.set();await asyncio.gather(closing,return_exceptions=True)
    try:asyncio.run(run())
    finally:cleanup(role)


def test_retry_does_not_repeat_successful_actual_hook_after_original_encode_task_error():
    finalizing=asyncio.Event();release=asyncio.Event()
    class BusinessVision(BatchedVisionEncoderRole):
        async def _encode(self,*args):
            try:
                finalizing.set();await release.wait()
                raise RuntimeError('original encoder business failed')
            finally:pass
    role=BusinessVision(name='failed_vision_close_probe',graph_path='',config={'backend_params':{'device':'cpu','dtype':'float32','model_path':'cpu-no-weights','hook_class':__name__+'.VisionHook'},'prepare_workers':1,'prepare_capacity':32,'prepare_intraop_threads':1},_test_mode=True)
    async def run():
        encoding=asyncio.create_task(role.encode(None))
        await finalizing.wait()
        closing=asyncio.create_task(role.stop_async())
        try:
            await until(lambda:all(executor.native.is_sealed() for executor in executors(role)))
            await asyncio.sleep(.02)
            assert not closing.done() and role.hook.close_calls==0
            release.set()
            with pytest.raises(RuntimeError,match='original encoder business failed'):await encoding
            with pytest.raises(RuntimeError,match='original encoder business failed'):await asyncio.wait_for(closing,3)
            assert role._shutdown.status=='failed' and role.hook.close_calls==1
            await role.stop_async()
            assert role._shutdown.status=='stopped' and role.hook.close_calls==1
        finally:release.set();await asyncio.gather(encoding,closing,return_exceptions=True)
    try:asyncio.run(run())
    finally:cleanup(role)


def test_startup_rejects_async_numerical_close_without_invoking_or_closing_original_workers():
    import concurrent.futures
    from omni_flow.control_flow import native
    from omni_flow.compute_flow.utils.device import DeviceAdapter
    workers=[ComputeExecutor(1) for _ in range(2)]
    async def asynchronous_cleanup():raise AssertionError('startup must not invoke cleanup')
    try:
        owner=native().RoleShutdown()
        with pytest.raises(RuntimeError,match='synchronous numerical teardown'):
            from omni_flow_data_flow_v2_native import NativeComputeClose
            NativeComputeClose([worker.native for worker in workers],asynchronous_cleanup,DeviceAdapter('cpu'))
        assert all(not worker.native.is_sealed() for worker in workers)
        assert [asyncio.run(worker.call(lambda:17)) for worker in workers]==[17,17]
    finally:
        for worker in workers:asyncio.run(worker.close())


def test_dynamic_awaitable_numerical_close_is_failed_and_original_return_owner_retained():
    import gc
    role=BatchedAudioEncoderRole(name='invalid_encoder_close_probe',graph_path='',config={'backend_params':{'device':'cpu','dtype':'float32','model_path':'cpu-no-weights','hook_class':__name__+'.AwaitableAudioHook'},'prepare_workers':1},_test_mode=True)
    async def run():
        with pytest.raises(RuntimeError,match='returned an awaitable'):await role.stop_async()
        assert role._shutdown.status=='failed' and role.hook.close_calls==1
        gc.collect()
        original=role.hook.returned_close()
        assert original is not None and original.cr_frame is None
        assert not getattr(role.hook,'cleanup_started',False)
        with pytest.raises(RuntimeError,match='original owner is retained'):await role.stop_async()
        assert role._shutdown.status=='failed' and role.hook.close_calls==1
    try:asyncio.run(run())
    finally:cleanup(role)


def test_stopping_real_pipeline_cancels_late_publish_and_joins_original_mm_finally():
    from omni_flow.control_flow.tests.native_request_harness import tensor_memory
    import gc
    with tensor_memory() as memory:
        memory._native_client.begin_request('pipeline-finally')
        entered=threading.Event();release_forward=threading.Event()
        finalizing=asyncio.Event();release_finally=asyncio.Event();published=[]
        class BusinessVision(BatchedVisionEncoderRole):
            async def _encode(self,*args):
                item=await self._pipeline.prepare(VisionBatchMember('payload',{},None),self.hook.prepare)
                def compute(values):
                    entered.set();assert release_forward.wait(5);return ['result']
                try:
                    computed=await self._pipeline.forward([item.prepared],compute,lambda error:None)
                    return await self._pipeline.publish(lambda:published.append(computed))
                finally:
                    # This is accepted work's ORIGINAL physical finally, not
                    # new graph admission. MM must stay alive through its IO.
                    tensor=await memory.create_output_async('finalizer','pipeline-finally',(4,),torch.int64,'cpu')
                    tensor.fill_(29);del tensor;gc.collect()
                    await memory.finish_output_async('finalizer','pipeline-finally','cpu')
                    finalizing.set();await release_finally.wait()
        role=BusinessVision(name='late_vision_close_probe',graph_path='',config={'backend_params':{'device':'cpu','dtype':'float32','model_path':'cpu-no-weights','hook_class':__name__+'.VisionHook'},'prepare_workers':1,'prepare_capacity':32,'prepare_intraop_threads':1},_test_mode=True,memory_manager=memory)
        async def run():
            encoding=asyncio.create_task(role.encode(None))
            await until(entered.is_set)
            closing=asyncio.create_task(role.stop_async())
            try:
                await until(lambda:all(executor.native.is_sealed() for executor in executors(role)))
                assert not closing.done() and role.hook.close_calls==0
                release_forward.set()
                await asyncio.wait_for(finalizing.wait(),3)
                assert not encoding.done() and not closing.done()
                assert not published and role.hook.close_calls==0
                release_finally.set()
                with pytest.raises(asyncio.CancelledError):await encoding
                await asyncio.wait_for(closing,3)
                assert not published and role._shutdown.status=='stopped' and role.hook.close_calls==1
            finally:
                release_forward.set();release_finally.set()
                await asyncio.gather(encoding,closing,return_exceptions=True)
        try:asyncio.run(run())
        finally:release_forward.set();cleanup(role)


@pytest.mark.parametrize('predecessor',['engine','batch'])
def test_unconfirmed_original_predecessor_close_retains_encoder_hook_and_actual_mm(predecessor):
    from omni_flow.control_flow.tests.native_request_harness import tensor_memory
    from omni_flow.control_flow.sdk.execution import ControlFlowEngine
    from omni_flow.control_flow.sdk.graph import GraphParser
    from omni_flow.control_flow.sdk.batching import DynamicBatchingManager
    import gc,os
    with tensor_memory() as memory:
        memory._native_client.begin_request('predecessor-sentinel')
        role=construct('audio',memory_manager=memory)
        async def allocate(name):
            tensor=await memory.create_output_async(name,'predecessor-sentinel',(4,),torch.int64,'cpu')
            tensor.fill_(31);del tensor;gc.collect()
            await memory.finish_output_async(name,'predecessor-sentinel','cpu')
        async def run():
            loop=asyncio.get_running_loop();original_remove=loop.remove_reader
            release=asyncio.Event();entered=asyncio.Event();physical=None;engine=None;manager=None
            if predecessor=='engine':
                engine=ControlFlowEngine(GraphParser(str(Path(os.environ['OMNI_FLOW_SOURCE_DIR'])/'benchmark/control_flow/graph.py')).compile())
                role._shutdown.register_engine(engine)
                target=engine._dispatcher_binding.port.fileno();failures=[]
                def reject_receipt(fd):
                    result=original_remove(fd)
                    if fd==target and not failures:
                        failures.append('unconfirmed')
                        raise RuntimeError('original engine port physical close failed')
                    return result
                loop.remove_reader=reject_receipt
                expected='original engine port physical close failed'
            else:
                async def unused_forward(values):return values
                manager=DynamicBatchingManager('original-batch',unused_forward,loop=loop)
                role._shutdown.register_batch(manager._native)
                async def accepted_host_body():
                    entered.set()
                    await release.wait()
                physical=manager._callback_host.submit(accepted_host_body())
                await asyncio.wait_for(entered.wait(),3)
                expected='undrained operations'
            try:
                with pytest.raises(RuntimeError,match=expected):await role.stop_async()
                assert role._shutdown.status=='failed'
                assert role.hook.close_calls==0,'an unconfirmed original engine/batch authorized model teardown'
                assert all(executor.native.is_sealed() for executor in executors(role))
                await allocate('after-unconfirmed-predecessor')
                loop.remove_reader=original_remove
                if physical is not None:
                    release.set();await until(physical.done)
                    physical.result()
                await role.stop_async()
                assert role._shutdown.status=='stopped' and role.hook.close_calls==1
            finally:
                loop.remove_reader=original_remove;release.set()
                if physical is not None:await until(physical.done)
                if engine is not None and engine._dispatcher_binding.port.fileno()>=0:await engine.close()
                if manager is not None:await manager.close()
        try:asyncio.run(run())
        finally:cleanup(role)

@pytest.mark.parametrize('child',[False,True])
def test_actual_numerical_hook_same_owner_close_rejected_and_external_retry_succeeds(child):
    role=BatchedAudioEncoderRole(name='cpu_reentry',graph_path='',config={'backend_params':{'device':'cpu','dtype':'float32','model_path':'cpu-no-weights','hook_class':__name__+'.ReentrantAudioHook'},'prepare_workers':1},_test_mode=True)
    role.hook.role=role;role.hook.reenter=True;role.hook.child=child
    async def run():
        with pytest.raises(RuntimeError,match='cannot close owner from its active callback or child'):
            await asyncio.wait_for(role.stop_async(),3)
        assert role._shutdown.status=='failed' and role.hook.close_calls==1
        assert all(executor.native.is_sealed() for executor in executors(role))
        role.hook.reenter=False
        await asyncio.wait_for(role.stop_async(),3)
        assert role._shutdown.status=='stopped' and role.hook.close_calls==2
    try:asyncio.run(run())
    finally:cleanup(role)

def test_actual_numerical_hook_may_close_a_different_original_role():
    other=construct('audio')
    role=BatchedAudioEncoderRole(name='cpu_other_close',graph_path='',config={'backend_params':{'device':'cpu','dtype':'float32','model_path':'cpu-no-weights','hook_class':__name__+'.ReentrantAudioHook'},'prepare_workers':1},_test_mode=True)
    role.hook.other_role=other
    try:
        asyncio.run(role.stop_async())
        assert role._shutdown.status==other._shutdown.status=='stopped'
        assert role.hook.close_calls==other.hook.close_calls==1
        assert all(executor.native.is_sealed() for value in (role,other) for executor in executors(value))
    finally:cleanup(role);cleanup(other)

def test_expired_callback_child_does_not_become_live_during_a_later_retry():
    role=BatchedAudioEncoderRole(name='cpu_expired_child',graph_path='',config={'backend_params':{'device':'cpu','dtype':'float32','model_path':'cpu-no-weights','hook_class':__name__+'.ReentrantAudioHook'},'prepare_workers':1},_test_mode=True)
    release_child=asyncio.Event();child_ready=asyncio.Event();children=[]
    role.hook.expired_child_probe=True
    role.hook.second_entered=threading.Event();role.hook.release_second=threading.Event()
    async def child():
        await release_child.wait();child_ready.set()
        await role.stop_async()
    async def run():
        role.hook.loop=asyncio.get_running_loop()
        role.hook.schedule_child=lambda:children.append(asyncio.create_task(child()))
        with pytest.raises(RuntimeError,match='first actual numerical callback failed'):
            await role.stop_async()
        await until(lambda:len(children)==1)
        retry=asyncio.create_task(role.stop_async())
        try:
            await until(role.hook.second_entered.is_set)
            release_child.set();await asyncio.wait_for(child_ready.wait(),3)
            await asyncio.sleep(.02)
            assert not children[0].done(),'expired child was treated as the new callback invocation'
            role.hook.release_second.set()
            await asyncio.wait_for(asyncio.gather(retry,*children),3)
            assert role._shutdown.status=='stopped' and role.hook.close_calls==2
        finally:
            release_child.set();role.hook.release_second.set()
            await asyncio.gather(retry,*children,return_exceptions=True)
    try:asyncio.run(run())
    finally:role.hook.release_second.set();cleanup(role)

def test_close_between_stopping_read_and_task_registration_rejects_unadmitted_compute():
    # Pause the actual read just after observing False, exposing the legal
    # cross-thread close/snapshot window before public encode registers itself.
    # No close/resource implementation is replaced.
    entered=[];observed=[];closing=[];read_once=[]
    class BusinessVision(BatchedVisionEncoderRole):
        async def _encode(self,*args):
            entered.append(self.hook.close_calls)
            return 'unadmitted-work'
    role=BusinessVision(name='cpu_registration_race',graph_path='',config={'backend_params':{'device':'cpu','dtype':'float32','model_path':'cpu-no-weights','hook_class':__name__+'.VisionHook'},'prepare_workers':1},_test_mode=True)
    original=role._pipeline.stopping.is_set
    def paused_read():
        value=original()
        if not read_once:
            read_once.append(True)
            closing.append(role._shutdown.run(role._capture_native_close_plan()))
            import time
            deadline=time.monotonic()+3
            while not role.hook.close_calls:
                assert time.monotonic()<deadline,'close did not cross original empty task snapshot'
                threading.Event().wait(.001)
            observed.append('original-hook-completed')
        return value
    role._pipeline.stopping.is_set=paused_read
    async def run():
        try:
            await role.encode(None)
        except RuntimeError as error:
            assert 'not accepting graph work' in str(error).lower()
        finally:
            role._pipeline.stopping.is_set=original
            from omni_flow.utils.native_runtime.asyncio import wrap_future
            if closing:await wrap_future(closing[0])
        assert observed==['original-hook-completed']
        assert not entered,'public encode entered compute after original model hook teardown'
        assert not role._compute_close.active_task_count and role._shutdown.admissions==0
    try:asyncio.run(run())
    finally:role._pipeline.stopping.is_set=original;cleanup(role)

def test_task_ledger_write_error_releases_original_admission_and_never_registers_work():
    class HashFailureTask(asyncio.Task):
        fail_hash=False
        def __hash__(self):
            if self.fail_hash:raise ValueError('actual Task ledger hash failed')
            return super().__hash__()
    role=construct('vision')
    other_loop=asyncio.new_event_loop()
    foreign_task=other_loop.create_task(asyncio.sleep(0))
    async def run():
        task=asyncio.current_task();task.fail_hash=True
        try:
            # Native task ledger keys by pointer identity without invoking Task.__hash__.
            role._shutdown.admit_close_participant(role._compute_close_registration,role._pipeline.capacity.native,task)
            assert role._compute_close.active_task_count==1
            role._compute_close.retire_task(task)
            assert role._compute_close.active_task_count==0
            # Rejecting a foreign-loop task must release admission and leave the ledger empty.
            with pytest.raises(RuntimeError,match='belongs to a different owner loop'):
                role._shutdown.admit_close_participant(role._compute_close_registration,role._pipeline.capacity.native,foreign_task)
        finally:task.fail_hash=False
        assert role._shutdown.admissions==0 and not role._compute_close.active_task_count
        await role.stop_async()
        assert role._shutdown.status=='stopped' and role.hook.close_calls==1
    loop=asyncio.new_event_loop()
    try:
        loop.run_until_complete(HashFailureTask(run(),loop=loop))
    finally:
        foreign_task.cancel()
        other_loop.run_until_complete(asyncio.gather(foreign_task,return_exceptions=True))
        other_loop.close()
        loop.close();cleanup(role)

def test_task_registration_rejects_wrong_original_role_and_unregistered_set():
    first=construct('vision');second=construct('vision')
    async def run():
        task=asyncio.current_task()
        for owner,ledger in ((first,set()),(second,first._pipeline.capacity.native)):
            with pytest.raises(RuntimeError,match="does not belong to this Role's registered compute owner"):
                owner._shutdown.admit_close_participant(owner._compute_close_registration,ledger,task)
        assert first._compute_close.active_task_count==0 and second._compute_close.active_task_count==0
        assert first._shutdown.admissions==second._shutdown.admissions==0
        await first.stop_async();await second.stop_async()
        assert first.hook.close_calls==second.hook.close_calls==1
    try:asyncio.run(run())
    finally:cleanup(first);cleanup(second)


def test_tensor_region_drain_failure_retains_hook_until_successful_retry():
    async def run():
        role = construct()
        caller = threading.get_ident()
        calls = []
        class Regions:
            def clear(self):
                assert role.hook.close_calls == 0
                assert threading.get_ident() != caller
                calls.append(True)
                if len(calls) == 1:
                    raise RuntimeError('tensor region drain unconfirmed')
        role.compile_runner = Regions()
        with pytest.raises(Exception, match='tensor region drain unconfirmed'):
            await role.stop_async()
        assert role.hook.close_calls == 0
        await role.stop_async()
        assert calls == [True, True] and role.hook.close_calls == 1
    asyncio.run(run())


class AsyncSyntaxAudioHook(AudioHook):
    async def close(self):
        raise AssertionError('invalid async numerical teardown must not be invoked')


def test_graph_cleanup_composition_does_not_hide_async_hook_override():
    with pytest.raises(RuntimeError, match='synchronous numerical teardown'):
        BatchedAudioEncoderRole(name='async_close_contract_probe', graph_path='',
            config={'backend_params': {'device': 'cpu', 'dtype': 'float32',
                'model_path': 'cpu-no-weights', 'hook_class': __name__ + '.AsyncSyntaxAudioHook'}},
            _test_mode=True)


def test_compute_close_owner_has_one_coordinator_and_one_export():
    import concurrent.futures
    from omni_flow.control_flow import native
    from omni_flow.compute_flow.utils.device import DeviceAdapter
    from omni_flow_data_flow_v2_native import NativeComputeClose
    worker = ComputeExecutor(1)
    try:
        compute = NativeComputeClose([worker.native], lambda: None, DeviceAdapter('cpu'))
        participant = compute.native_participant()
        with pytest.raises(RuntimeError, match='already exported'):
            compute.native_participant()
        first, second = native().RoleShutdown(), native().RoleShutdown()
        first.register_close_participant(participant)
        with pytest.raises(RuntimeError, match='already registered'):
            first.register_close_participant(participant)
        with pytest.raises(RuntimeError, match='already registered'):
            second.register_close_participant(participant)
        assert not worker.native.is_sealed()
        assert asyncio.run(worker.call(lambda: 23)) == 23
    finally:
        asyncio.run(worker.close())


def test_close_participant_rejects_unknown_registration_and_invalid_capsule():
    from omni_flow.control_flow import native
    owner = native().RoleShutdown()
    with pytest.raises(RuntimeError, match='unknown Role close participant'):
        owner.admit_close_participant(123, set(), object())
    assert owner.admissions == 0
    with pytest.raises(TypeError):
        owner.register_close_participant(object())


def test_compute_participant_registration_preserves_original_executor_contract():
    import concurrent.futures
    from omni_flow.compute_flow.utils.device import DeviceAdapter
    from omni_flow_data_flow_v2_native import NativeComputeClose
    class OverriddenExecutor(concurrent.futures.ThreadPoolExecutor):
        def shutdown(self, *args, **kwargs):
            raise AssertionError('must reject before invoking custom teardown')
    worker = OverriddenExecutor(max_workers=1)
    try:
        with pytest.raises(TypeError):
            NativeComputeClose([worker], lambda: None, DeviceAdapter('cpu'))
        assert worker.submit(lambda: 31).result(timeout=2) == 31
    finally:
        concurrent.futures.ThreadPoolExecutor.shutdown(worker, wait=True, cancel_futures=True)


def test_close_participant_rejects_truncated_foreign_abi_before_reading_callbacks():
    import ctypes
    from omni_flow.control_flow import native
    class Header(ctypes.Structure):
        _fields_ = [('version', ctypes.c_uint32), ('size', ctypes.c_uint32)]
    header = Header(1, ctypes.sizeof(Header))
    name = b'omni.close_participant.v1'
    capsule_new = ctypes.pythonapi.PyCapsule_New
    capsule_new.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    capsule_new.restype = ctypes.py_object
    capsule = capsule_new(ctypes.addressof(header), name, None)
    with pytest.raises(RuntimeError, match='unsupported close participant ABI'):
        native().RoleShutdown().register_close_participant(capsule)


def test_successful_participant_drain_releases_original_close_loop_metadata():
    import gc, time, weakref
    role = construct()
    async def run():
        loop = weakref.ref(asyncio.get_running_loop())
        await role.stop_async()
        assert role._native_close_plan is None
        return loop
    try:
        loop = asyncio.run(run())
        for _ in range(20):
            # Also flush deferred cross-thread PyO3 decrefs through the original
            # native owner, without dropping the stopped Role to hide retention.
            assert role._shutdown.status == 'stopped'
            gc.collect()
            if loop() is None:
                break
            time.sleep(.01)
        assert loop() is None, 'drained compute owner retained the original close dispatcher/loop'
        assert role.hook.close_calls == 1
    finally:
        cleanup(role)
