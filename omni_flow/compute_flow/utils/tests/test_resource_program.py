"""Shared compute resource boundaries, inheritance and physical drain."""
import asyncio
import threading
from types import SimpleNamespace

import pytest

from omni_flow.compute_flow.utils.resource_program import resource_program
from omni_flow.utils.native_runtime.calls import adapter_call, business_call, invoke_paired_async, paired_adapter_call


@pytest.mark.parametrize("serialized", [False, True])
@pytest.mark.parametrize("asynchronous", [False, True])
def test_local_program_releases_borrowed_closure_without_cyclic_gc(serialized, asynchronous):
    import gc
    import weakref
    import cloudpickle
    from omni_flow.utils.native_runtime.hook_adapters import paired_async_callback

    class Borrowed:
        pass

    def make_program():
        value = Borrowed()

        @resource_program
        def program():
            yield business_call(lambda: None)
            return value

        return program

    enabled = gc.isenabled()
    gc.disable()
    try:
        program = make_program()
        if serialized:
            original = program
            program = cloudpickle.loads(cloudpickle.dumps(original))
            del original
        assert paired_async_callback(program) is program.asynchronous
        value = asyncio.run(program.asynchronous()) if asynchronous else program()
        observed = weakref.ref(value)
        del value, program
        assert observed() is None, "completed local program retained borrowed input until cyclic GC"
    finally:
        if enabled:
            gc.enable()


class Gate:
    def __init__(self):
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    def read(self):
        return 4

    async def read_async(self):
        self.entered.set()
        await self.release.wait()
        return 4


class Base:
    def __init__(self, gate):
        self.gate = gate
        self.threads = []

    @resource_program
    def compute(self):
        self.threads.append(threading.get_ident())
        try:
            result = yield adapter_call(self.gate, "read")
            return result + 1
        finally:
            self.threads.append(threading.get_ident())

    compute_async = compute.asynchronous


class Derived(Base):
    @resource_program
    def compute(self):
        result = yield paired_adapter_call(super(), "compute")
        self.threads.append(threading.get_ident())
        return result * 2

    compute_async = compute.asynchronous


def test_sync_super_retains_caller_thread():
    obj = Derived(Gate())
    assert obj.compute() == 10
    assert obj.threads == [threading.get_ident()] * 3


def test_async_super_suspends_and_resumes_on_same_business_thread():
    async def scenario():
        obj = Derived(Gate())
        task = asyncio.create_task(obj.compute_async())
        await asyncio.wait_for(obj.gate.entered.wait(), 2)
        assert not task.done()
        # Another independent compute program must progress during the wait.
        peer = Derived(SimpleNamespace(read_async=lambda: asyncio.sleep(0, result=4)))
        assert await asyncio.wait_for(peer.compute_async(), 2) == 10
        obj.gate.release.set()
        assert await asyncio.wait_for(task, 2) == 10
        assert len(set(obj.threads)) == 1
        assert obj.threads[0] != threading.get_ident()
    asyncio.run(scenario())


def test_inherited_async_pair_does_not_bypass_user_override():
    class Override(Base):
        def compute(self):
            return 77

    async def scenario():
        import omni_flow_data_flow_v2_native as native
        assert await invoke_paired_async(native, Override(Gate()), "compute") == 77
    asyncio.run(scenario())


def test_cancel_waits_for_resource_receipt_and_same_thread_cleanup():
    async def scenario():
        obj = Base(Gate())
        task = asyncio.create_task(obj.compute_async())
        await asyncio.wait_for(obj.gate.entered.wait(), 2)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        assert len(obj.threads) == 1
        obj.gate.release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 2)
        assert len(obj.threads) == 2
        assert len(set(obj.threads)) == 1
    asyncio.run(scenario())


def test_cuda_context_is_restored_for_each_continuation():
    import torch
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from omni_flow.compute_flow.utils.resource_program import capture_compute_context
    import omni_flow_data_flow_v2_native as native
    import time

    observed = []
    stream = torch.cuda.Stream(device=0)

    @resource_program
    def compute(gate):
        observed.append((torch.cuda.current_device(), torch.cuda.current_stream().cuda_stream))
        yield adapter_call(gate, "read")
        observed.append((torch.cuda.current_device(), torch.cuda.current_stream().cuda_stream))
        return torch.ones(8, device="cuda:0").sum().item()

    owner = native.NativeAsyncLoop()
    with torch.cuda.device(0), torch.cuda.stream(stream), capture_compute_context():
        receipt = owner.submit(compute.asynchronous(
            SimpleNamespace(read_async=lambda: asyncio.sleep(.01))))
    deadline = time.monotonic() + 5
    while not receipt.done():
        assert time.monotonic() < deadline
        time.sleep(.001)
    assert receipt.result() == 8
    assert observed == [(0, stream.cuda_stream)] * 2
    owner.close()


def test_ray_actor_serialization_does_not_capture_process_cuda_context():
    import ray.cloudpickle as cloudpickle
    from ray.actor import _modify_class
    actor_type = cloudpickle.loads(cloudpickle.dumps(_modify_class(Derived)))
    obj = actor_type(Gate())
    assert obj.compute() == 10

    async def scenario():
        gate = SimpleNamespace(read_async=lambda: asyncio.sleep(0, result=4))
        import omni_flow_data_flow_v2_native as native
        assert await invoke_paired_async(native, actor_type(gate), "compute") == 10
    asyncio.run(scenario())


def test_cuda_context_covers_async_adapter_and_sync_compute_without_tls_leak(monkeypatch):
    # Model CUDA's thread-local stream without consuming a CI GPU. Async
    # adapters run on the loop; real sync overrides run on the pinned worker.
    from contextlib import contextmanager
    import sys
    import time
    from omni_flow.compute_flow.utils.resource_program import capture_compute_context
    import omni_flow_data_flow_v2_native as native
    local = threading.local()

    @contextmanager
    def use_stream(stream):
        previous = getattr(local, "stream", 0)
        local.stream = stream
        try:
            yield
        finally:
            local.stream = previous

    @contextmanager
    def use_device(device):
        yield

    cuda = SimpleNamespace(is_initialized=lambda: True, current_device=lambda: 0,
        current_stream=lambda device=None: getattr(local, "stream", 0),
        stream=use_stream, device=use_device)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    observed, unrelated = [], []

    class Adapter:
        async def read_async(self):
            observed.append(("async_before", cuda.current_stream()))
            # Other loop work must observe its original stream while suspended.
            async def peer():
                unrelated.append(cuda.current_stream())
            asyncio.get_running_loop().call_soon(lambda: asyncio.create_task(peer()))
            await asyncio.sleep(.01)
            observed.append(("async_after", cuda.current_stream()))

        def native_async_method(self, name):
            return self.read_async if name == "read" else None

        def publish(self):
            observed.append(("sync_override", cuda.current_stream()))

        async def async_business(self):
            observed.append(("business_before", cuda.current_stream()))
            await asyncio.sleep(.01)
            observed.append(("business_after", cuda.current_stream()))
            from omni_flow.utils.native_runtime.calls import invoke_business
            await invoke_business(native, lambda: observed.append(
                ("nested_business", cuda.current_stream())))

    @resource_program
    def compute():
        adapter = Adapter()
        yield adapter_call(adapter, "read")
        yield business_call(adapter.publish)
        yield paired_adapter_call(adapter, "publish")
        yield paired_adapter_call(adapter, "async_business")

    owner = native.NativeAsyncLoop()
    with use_stream(7), capture_compute_context():
        receipt = owner.submit(compute.asynchronous())
    deadline = time.monotonic() + 3
    while not receipt.done():
        assert time.monotonic() < deadline
        time.sleep(.001)
    receipt.result()
    owner.close()
    assert observed == [("async_before", 7), ("async_after", 7),
                        ("sync_override", 7), ("sync_override", 7),
                        ("business_before", 7), ("business_after", 7),
                        ("nested_business", 7)]
    assert unrelated == [0]
    assert cuda.current_stream() == 0


@pytest.mark.asyncio
async def test_publication_copy_preserves_nondefault_cuda_producer_stream():
    import torch
    if not torch.cuda.is_available():
        pytest.skip("CUDA producer-stream integration requires a GPU")
    from omni_flow.compute_flow.utils.graph_io import copy_output_tensors_async
    source = torch.zeros(64, device="cuda")
    target = torch.empty(64)
    torch.cuda.synchronize()
    producer = torch.cuda.Stream()
    with torch.cuda.stream(producer):
        torch.cuda._sleep(10_000_000)
        source.fill_(17)
        await copy_output_tensors_async([target], [source])
    torch.testing.assert_close(target, torch.full((64,), 17.))

@pytest.mark.parametrize("cancelled", [False, True])
def test_failed_program_drops_finished_borrows_but_retains_exception(cancelled):
    import gc
    import weakref
    import torch

    class FailingIO:
        async def read_async(self):
            await asyncio.sleep(0)
            if cancelled:
                raise asyncio.CancelledError("resource cancelled")
            raise ValueError("resource rejected")

    @resource_program
    def compute(tensor):
        yield adapter_call(FailingIO(), "read")
        return tensor.sum()

    async def scenario():
        tensor = torch.ones(4)
        reference = weakref.ref(tensor)
        task = asyncio.create_task(compute.asynchronous(tensor))
        del tensor
        try:
            await task
        except BaseException as error:
            retained = error
        else:
            pytest.fail("resource failure was swallowed")
        del task
        gc.collect()
        assert reference() is None, "a finished traceback still holds borrowed input"
        assert retained.__traceback__ is not None
    asyncio.run(scenario())


@pytest.mark.parametrize("cancelled", [False, True])
def test_failed_compute_drops_finished_borrows_but_retains_exception(cancelled):
    import gc
    import weakref
    from omni_flow.compute_flow.utils.resource_program import invoke_compute_async

    class Input:
        pass

    def compute(value):
        if cancelled:
            raise asyncio.CancelledError("compute cancelled")
        raise ValueError("compute rejected")

    async def scenario():
        value = Input()
        reference = weakref.ref(value)
        task = asyncio.create_task(invoke_compute_async(compute, (value,)))
        del value
        try:
            await task
        except BaseException as error:
            retained = error
        else:
            pytest.fail("compute failure was swallowed")
        del task
        gc.collect()
        assert reference() is None, "finished compute traceback retains borrowed input"
        assert retained.__traceback__ is not None
    asyncio.run(scenario())


def test_nested_resource_callback_pair_preserves_sync_and_async_ownership():
    from omni_flow.compute_flow.utils.resource_program import resource_program
    from omni_flow.utils.native_runtime.calls import paired_business_call, adapter_call
    events = []
    class Resource:
        def read(self):
            events.append('sync')
            return 7
        async def read_async(self):
            events.append('async')
            return 7
    @resource_program
    def prefill(value, *, scale):
        return (yield adapter_call(Resource(), 'read')) * value * scale
    @resource_program
    def outer():
        return (yield paired_business_call(prefill, 3, scale=2))
    assert outer() == 42
    import asyncio
    assert asyncio.run(outer.asynchronous()) == 42
    assert events == ['sync', 'async']


def test_explicit_native_owner_serializes_compute_but_not_resource_waits():
    import time
    import omni_flow_data_flow_v2_native as native
    class Owned:
        def __init__(self):
            self.owner = native.NativeBusinessSession()
            self.threads = set()
            self.active = False
        @resource_program(owner_session="owner")
        def step(self, gate):
            yield adapter_call(gate, "read")
            assert not self.active
            self.active = True
            try:
                self.threads.add(threading.get_ident())
                time.sleep(0.002)
            finally:
                self.active = False
        step_async = step.asynchronous
    async def scenario():
        owner = Owned()
        gates = [Gate() for _ in range(8)]
        tasks = [asyncio.create_task(owner.step_async(gate)) for gate in gates]
        try:
            # All native/async waits become pending without occupying the
            # one compute owner; every resumed body retains that owner.
            await asyncio.wait_for(asyncio.gather(*(gate.entered.wait() for gate in gates)), 2)
            for gate in gates:
                gate.release.set()
            await asyncio.gather(*tasks)
            assert len(owner.threads) == 1
        finally:
            for gate in gates:
                gate.release.set()
    asyncio.run(scenario())

@pytest.mark.asyncio
async def test_single_compute_call_keeps_explicit_owner_for_nested_async_work():
    import asyncio
    import threading
    import omni_flow_data_flow_v2_native as native
    from omni_flow.compute_flow.utils.resource_program import invoke_compute_async, resource_program
    from omni_flow.utils.native_runtime.calls import business_call
    session = native.NativeBusinessSession()
    owner_loop = threading.get_ident()
    first = await invoke_compute_async(threading.get_ident, business_session=session)

    @resource_program
    def nested():
        before = threading.get_ident()
        after = yield business_call(threading.get_ident)
        return before, after

    async def callback():
        assert threading.get_ident() == owner_loop
        await asyncio.sleep(0)
        return await nested.asynchronous()

    assert await invoke_compute_async(callback, business_session=session) == (first, first)
    assert first != owner_loop


@pytest.mark.asyncio
async def test_single_compute_call_cancel_still_joins_physical_callback():
    import asyncio
    import threading
    from omni_flow.compute_flow.utils.resource_program import invoke_compute_async
    entered, release = threading.Event(), threading.Event()

    def callback():
        entered.set()
        assert release.wait(5)

    task = asyncio.create_task(invoke_compute_async(callback))
    try:
        while not entered.is_set():
            await asyncio.sleep(0.001)
        task.cancel()
        await asyncio.sleep(0.02)
        assert not task.done()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task

@pytest.mark.asyncio
async def test_explicit_rank_device_is_scoped_without_changing_owner_device():
    import torch
    from omni_flow.compute_flow.utils.resource_program import (
        capture_compute_context, invoke_compute_async,
    )
    if torch.cuda.device_count() < 2:
        pytest.skip('requires two visible devices')
    owner_device = torch.cuda.current_device()
    rank_device = 1 if owner_device == 0 else 0

    def compute():
        assert torch.cuda.current_device() == rank_device
        value = torch.ones(4, device='cuda')
        return value.device.index

    with capture_compute_context(device=f'cuda:{rank_device}'):
        assert torch.cuda.current_device() == owner_device
        assert await invoke_compute_async(compute) == rank_device
        assert torch.cuda.current_device() == owner_device
    assert torch.cuda.current_device() == owner_device
