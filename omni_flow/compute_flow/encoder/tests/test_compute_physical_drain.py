"""Cancellation of compute awaits must retain borrowed buffers until physical exit."""
import asyncio
import threading
from types import SimpleNamespace

import pytest

from omni_flow.compute_flow.encoder.role import BatchedEncoderRoleBase, EncoderBatchMember
from omni_flow.compute_flow.encoder.vision_encoder.pipeline import (
    VisionPipeline, VisionBatchMember, PreparedVisionPayload,
)
from omni_flow.compute_flow.utils.compute_executor import ComputeExecutor


@pytest.mark.parametrize('operation', ['batch', 'prepare', 'forward'])
def test_cancel_joins_physical_compute_before_returning(operation):
    entered, release, exited = threading.Event(), threading.Event(), threading.Event()
    permits = []
    failures = []

    def compute(*args):
        entered.set()
        try:
            assert release.wait(3)
            return [object()]
        finally:
            exited.set()

    async def run():
        pipeline = None
        batch_executor = None
        if operation == 'batch':
            class Role(BatchedEncoderRoleBase):
                _create_hook = _create_cuda_graph = _decode_params = lambda *args, **kwargs: None
                _query_cached_result = _publish_cached_result = _wrap_result = lambda *args, **kwargs: None
            role = object.__new__(Role)
            role.hook = SimpleNamespace(media_payload_type="reference")
            batch_executor = ComputeExecutor(1)
            role._forward_executor = batch_executor
            role._run_hook_batch = compute
            call = role._encode_dynamic_batch({
                'item': (SimpleNamespace(), EncoderBatchMember(None, {}, None))})
        else:
            pipeline = VisionPipeline('physical-drain', prepare_workers=1, prepare_capacity=1)
            if operation == 'prepare':
                call = pipeline.prepare(VisionBatchMember(None, {}, None), compute)
            else:
                permit = SimpleNamespace(release=lambda: permits.append(True))
                value = PreparedVisionPayload(None, 0, permit)
                call = pipeline.forward([value], compute, failures.append)
        task = asyncio.create_task(call)
        try:
            async def wait_for_compute():
                while not entered.is_set():
                    if task.done():
                        await task  # Surface a fixture failure instead of hanging.
                    await asyncio.sleep(.001)
            await asyncio.wait_for(wait_for_compute(), 2)
            task.cancel()
            await asyncio.sleep(.01)
            assert not task.done()
            assert not exited.is_set() and not permits
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert exited.is_set()
            if operation == 'forward':
                assert permits == [True]
                assert len(failures) == 1 and isinstance(failures[0], asyncio.CancelledError)
            if operation == 'prepare':
                reacquired = await asyncio.wait_for(pipeline.capacity.acquire(), 1)
                reacquired.release()
        finally:
            release.set()
            if batch_executor is not None:
                await batch_executor.close()
            if pipeline is not None:
                for executor in (pipeline.prepare_executor, pipeline.forward_executor):
                    await executor.close()

    asyncio.run(run())
