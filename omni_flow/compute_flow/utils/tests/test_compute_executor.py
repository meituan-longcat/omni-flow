import asyncio
import contextvars
import threading
import time

import pytest
from omni_flow.compute_flow.utils.compute_executor import ComputeExecutor


@pytest.mark.asyncio
async def test_native_workers_preserve_capacity_context_and_serial_order():
    pool = ComputeExecutor(6)
    barrier = threading.Barrier(6)
    context = contextvars.ContextVar('compute-context', default='missing')
    context.set('caller')
    def callback(index):
        barrier.wait(timeout=5)
        return index, context.get(), threading.get_ident()
    try:
        results = await asyncio.gather(*(pool.call(callback, i) for i in range(6)))
        assert len({r[2] for r in results}) == 6
        assert [r[:2] for r in results] == [(i, 'caller') for i in range(6)]
    finally:
        await pool.close()
    serial = ComputeExecutor(1)
    seen = []
    try:
        await asyncio.gather(*(serial.call(lambda i=i: seen.append(i)) for i in range(12)))
        assert seen == list(range(12))
    finally:
        await serial.close()


@pytest.mark.asyncio
async def test_cancel_waits_for_running_body_and_disposes_queued_payload():
    pool = ComputeExecutor(1)
    entered = threading.Event()
    finished = threading.Event()
    def callback():
        entered.set()
        time.sleep(.15)
        finished.set()
    active = asyncio.create_task(pool.call(callback))
    while not entered.is_set():
        await asyncio.sleep(.001)
    called = []
    queued = asyncio.create_task(pool.call(lambda: called.append(True)))
    await asyncio.sleep(0)
    queued.cancel()
    active.cancel()
    with pytest.raises(asyncio.CancelledError):
        await queued
    with pytest.raises(asyncio.CancelledError):
        await active
    assert finished.is_set()
    assert called == []
    await asyncio.gather(pool.close(), pool.close())
    with pytest.raises(RuntimeError, match='closed'):
        await pool.call(lambda: None)


@pytest.mark.asyncio
async def test_concurrent_domains_close_without_starving_shared_cancel_cleanup():
    domains = [ComputeExecutor(1) for _ in range(8)]
    try:
        jobs = [asyncio.create_task(domain.call(time.sleep, .05)) for domain in domains]
        await asyncio.sleep(.01)
        await asyncio.wait_for(asyncio.gather(*(domain.close() for domain in domains)), 10)
        await asyncio.gather(*jobs)
    finally:
        await asyncio.gather(*(domain.close() for domain in domains))


@pytest.mark.asyncio
async def test_capacity_cancel_and_close_do_not_lose_permits():
    from omni_flow.compute_flow.utils.compute_executor import ComputeCapacity
    capacity = ComputeCapacity(1)
    held = await capacity.acquire()
    pending = asyncio.create_task(capacity.acquire())
    await asyncio.sleep(0)
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
    held.release()
    permit = await asyncio.wait_for(capacity.acquire(), 5)
    permit.release()
    permit.release()
    capacity.set()
    with pytest.raises(RuntimeError, match='closed'):
        await capacity.acquire()


@pytest.mark.asyncio
async def test_unknown_compute_fence_keeps_input_and_fails_domain_drain():
    import gc
    import weakref
    from omni_flow.utils.native_runtime.errors import EngineTerminalUnconfirmed
    class Payload:
        pass
    class Adapter:
        def activate(self):
            pass
        def synchronize_current_stream(self):
            raise RuntimeError('injected missing physical fence')
    pool = ComputeExecutor(1, device_adapter=Adapter())
    payload = Payload()
    held = weakref.ref(payload)
    try:
        with pytest.raises(EngineTerminalUnconfirmed):
            await pool.call(lambda value: None, payload)
        del payload
        gc.collect()
        assert held() is not None
        with pytest.raises(RuntimeError, match='unconfirmed'):
            await pool.close()
    finally:
        # Unknown work must remain quarantined; never substitute a successful
        # fake completion or explicitly release its original input.
        try:
            await pool.close()
        except RuntimeError:
            pass


@pytest.mark.asyncio
async def test_concurrent_cuda_graph_capture_and_numerical_stream_fence():
    import torch
    if not torch.cuda.is_available():
        pytest.skip('CUDA required')
    from omni_flow.compute_flow.utils.cuda_graph import capture_tensor_graph, drain_graph
    from omni_flow.compute_flow.utils.device import create_device_adapter
    adapter = create_device_adapter('cuda:0')
    forward_pool = ComputeExecutor(1, device_adapter=adapter)
    prepare_pool = ComputeExecutor(2, device_adapter=adapter)
    capturing = threading.Event()
    allow_capture_end = threading.Event()
    weight = torch.randn(32, 32, device='cuda:0', dtype=torch.bfloat16)
    _ = weight @ weight
    torch.cuda.synchronize()

    def capture_step():
        x = torch.randn(32, 32, device='cuda:0', dtype=torch.bfloat16)
        def fn(values):
            y = values['x'] @ weight
            if torch.cuda.is_current_stream_capturing():
                capturing.set()
                assert allow_capture_end.wait(5)
            return y
        captured = capture_tensor_graph({'x': x}, fn, warmup_steps=1)
        drain_graph(captured)
        return True

    def prepare_step(value):
        return value + 1

    try:
        capture_task = asyncio.create_task(forward_pool.call(capture_step))
        while not capturing.is_set():
            await asyncio.sleep(0.001)
        results = await asyncio.gather(*(prepare_pool.call(prepare_step, idx) for idx in range(4)))
        assert results == [1, 2, 3, 4]
        allow_capture_end.set()
        assert await capture_task is True
    finally:
        allow_capture_end.set()
        await asyncio.gather(forward_pool.close(), prepare_pool.close())
