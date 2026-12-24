import asyncio
import threading
from types import SimpleNamespace

import pytest

from omni_flow.compute_flow.encoder.audio_encoder.role import BatchedAudioEncoderRole


def test_cancel_waits_for_device_worker_before_releasing_graph_inputs():
    async def run():
        role = object.__new__(BatchedAudioEncoderRole)
        role._forward_executor = None
        role.device_adapter = SimpleNamespace(activate=lambda: None)
        async def get_real_tensor(values, **kwargs):
            return values
        async def wrap_output_for_return(value):
            return value
        role.memory_manager = SimpleNamespace(
            resolve_request=lambda *args: 7,
            get_real_tensor_async=get_real_tensor,
            wrap_output_for_return_async=wrap_output_for_return,
        )
        started = asyncio.Event()
        release = threading.Event()
        finished = threading.Event()
        loop = asyncio.get_running_loop()
        def align(inputs, *, resource_context):
            loop.call_soon_threadsafe(started.set)
            assert release.wait(timeout=5)
            finished.set()
            return {"timestamps": None}
        async def align_async(inputs, *, resource_context):
            from functools import partial
            from omni_flow.compute_flow.utils.resource_program import invoke_compute_async
            return await invoke_compute_async(partial(align, resource_context=resource_context), (inputs,))
        role.hook = SimpleNamespace(align_async=align_async)
        async def invoke():
            return [value async for value in role.align(SimpleNamespace(gc_id="alignment", session_id="session"), {})]
        task = asyncio.create_task(invoke())
        try:
            await asyncio.wait_for(started.wait(), 2)
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert finished.is_set()
        finally:
            release.set()
            await asyncio.gather(task, return_exceptions=True)
    asyncio.run(run())
