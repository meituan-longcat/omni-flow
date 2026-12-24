"""Exercise native capture through real dispatchers with small tensor workloads.

These are worker integration checks, not full-model or allocator benchmarks.
"""
import asyncio
import json
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import torch

from omni_flow.control_flow.profiler import ProcessProfiler
from omni_flow.control_flow import timeline as tl


@pytest.mark.parametrize('component', ['encoder', 'decoder', 'diffusion'])
@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_native_trace_contains_actual_worker_ops(tmp_path, monkeypatch, component, device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    monkeypatch.setattr(tl.config, '_ENABLED', False)
    worker_ids = set()

    def compute():
        worker_ids.add(threading.get_native_id())
        value = torch.ones(32, device=device).sin()
        if device == 'cuda':
            torch.cuda.synchronize()
        return float(value.sum().item())

    async def scenario():
        cleanup = lambda: None
        if component == 'encoder':
            from omni_flow.compute_flow.encoder.vision_encoder.pipeline import VisionPipeline, VisionBatchMember
            worker = VisionPipeline('capture', prepare_workers=1, prepare_capacity=1)
            async def run():
                prepared = await worker.prepare(VisionBatchMember(None, {}, None), lambda *_: compute())
                await worker.forward([prepared.prepared], lambda _: compute(), lambda _: None)
                return await worker.publish(compute)
            async def close():
                for executor in (worker.prepare_executor, worker.forward_executor, worker.publish_executor):
                    executor.shutdown(wait=True, cancel_futures=True)
            cleanup = close
        elif component == 'decoder':
            from omni_flow.compute_flow.decoder.audio_decoder.scheduler import StreamingMicroBatchScheduler
            from omni_flow.compute_flow.decoder.audio_decoder.types import StreamKey
            worker = StreamingMicroBatchScheduler(lambda items: [compute() for _ in items], max_wait_ms=1)
            async def run():
                return await asyncio.wrap_future(worker.submit(
                    stream_key=StreamKey('s', 'r', 'g', 'decoder', 'epoch'), batch_key='x', payload=1))
            cleanup = worker.close
        elif component == 'diffusion':
            from omni_flow.compute_flow.diffusion.runtime.rendezvous import BoundedBatchRendezvous
            worker = BoundedBatchRendezvous(lambda items: tuple(compute() for _ in items),
                max_rows=1, max_total_tokens=1, wait_ms=0)
            async def run():
                return worker.submit(row_key='one', compatibility='x', current_tokens=1, value=1)
            cleanup = worker.close
        controller = ProcessProfiler()
        try:
            expected = await run()  # All tested compute threads predate profiler start.
            worker_ids.clear()
            started = controller.control({'action':'start', 'session':component, 'duration_s':30,
                'activities':['CPU', 'GPU'] if device == 'cuda' else ['CPU'],
                'output_dir':str(tmp_path)}, component)
            assert started['success'], started
            assert await run() == expected
            stopped = controller.control({'action':'stop', 'session':component}, component)
            assert stopped['success'], stopped
            events = json.loads(open(stopped['path']).read())['traceEvents']
            ops = [e for e in events if e.get('name') == 'aten::sin']
            assert {e['tid'] for e in ops} == worker_ids
            assert len(worker_ids) == (3 if component == 'encoder' else 1)
            if device == 'cuda':
                kernels = [e for e in events if e.get('cat') == 'kernel']
                assert kernels
                # Correlate each worker's operator with a real CUDA kernel.
                ids = {e.get('args', {}).get('External id') for e in kernels}
                assert all(e['args']['External id'] in ids for e in ops)
        finally:
            controller.control({'action':'stop', 'session':component}, component)
            controller.close()
            result = cleanup()
            if asyncio.iscoroutine(result):
                await result
    asyncio.run(scenario())
