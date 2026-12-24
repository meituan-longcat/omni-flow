"""Model-agnostic worker, credit, cancellation and Graph I/O contracts."""

from threading import Event, Thread
from types import SimpleNamespace

import pytest

from omni_flow.control_flow.sdk.protocol import RequestKey

from omni_flow.compute_flow.utils.request_cancellation import AbortReason, ComponentAbortRegistry
from omni_flow.compute_flow.utils.chunk_credits import ChunkCredits
from omni_flow.compute_flow.utils.graph_io import request_key_from_meta
from omni_flow.compute_flow.utils.stream_worker import StreamCancelled, WorkerStream


def test_worker_releases_iterator_on_owning_thread_after_close():
    closed = Event()

    def produce(check):
        try:
            while True:
                check()
                yield 1
        finally:
            closed.set()

    worker = WorkerStream(produce, capacity=1)
    assert worker.take() == (True, 1)
    worker.close()
    assert closed.is_set() and not worker.thread.is_alive()


def test_worker_propagates_producer_error():
    def produce(check):
        yield 1
        raise ValueError("forward failed")

    worker = WorkerStream(produce)
    try:
        assert worker.take() == (True, 1)
        with pytest.raises(ValueError, match="forward failed"):
            worker.take()
    finally:
        worker.close()


def test_credits_released_only_in_order_after_downstream_ack():
    credits = ChunkCredits(2)
    credits.acquire(0, lambda: None)
    credits.acquire(1, lambda: None)
    waiting, acquired = Event(), Event()

    def issue_third():
        waiting.set()
        credits.acquire(2, lambda: None)
        acquired.set()

    thread = Thread(target=issue_third)
    thread.start()
    try:
        assert waiting.wait(1)
        assert not acquired.wait(.1)
        with pytest.raises(ValueError, match="skipped"):
            credits.acknowledge(1)
        assert credits.acknowledge(0)
        assert acquired.wait(1)
        assert not credits.acknowledge(0)
        credits.acknowledge(1)
        credits.acknowledge(2)
        credits.drain(lambda: None)
    finally:
        thread.join(1)
    assert not thread.is_alive()


def test_credit_wait_checks_cancellation():
    credits = ChunkCredits(1)
    credits.acquire(0, lambda: None)

    def cancel():
        raise StreamCancelled("cancelled")

    with pytest.raises(StreamCancelled):
        credits.acquire(1, cancel)


def test_generic_credit_capacity_is_not_video_configuration():
    assert ChunkCredits(8).capacity == 8
    with pytest.raises(ValueError, match="positive"):
        ChunkCredits(0)


def test_component_cancellation_is_request_keyed_and_non_collective():
    key = RequestKey("session", "generation")
    registry = ComponentAbortRegistry()
    token = registry.begin(key)
    assert registry.cancel(key, observed_ns=10)
    assert token.requested and token.request.reason is AbortReason.CLIENT
    assert registry.finish(key, token) and registry.active_count == 0


def test_generic_graph_io_resolves_request_identity():
    key = request_key_from_meta(SimpleNamespace(session_id="s", gc_id="g"))
    assert key == RequestKey("s", "g")


def test_graph_io_async_uses_native_resource_wait_and_rejects_sync_override():
    import asyncio
    from omni_flow.compute_flow.utils.graph_io import resolve_role_inputs_async

    class Memory:
        def get_real_tensor(self, *args, **kwargs):
            raise AssertionError("native default must not block a compute worker")
        def native_async_method(self, name):
            return self.resolve
        async def resolve(self, values, **kwargs):
            entered.set()
            await release.wait()
            return values

    async def run():
        nonlocal entered, release
        entered, release = asyncio.Event(), asyncio.Event()
        task = asyncio.create_task(resolve_role_inputs_async(
            SimpleNamespace(memory_manager=Memory()), {"a": [7]}))
        await asyncio.wait_for(entered.wait(), 2)
        assert not task.done()
        release.set()
        assert await task == {"a": 7}
        # A synchronous MM override must never be hidden on a business worker.
        calls = []
        class Override(Memory):
            def native_async_method(self, name):
                return None
            def get_real_tensor(self, values, **kwargs):
                calls.append(True)
                return values
        import pytest
        with pytest.raises(TypeError, match="synchronous IO fallback is disabled"):
            await resolve_role_inputs_async(
                SimpleNamespace(memory_manager=Override()), {"b": [8]})
        assert not calls

    entered = release = None
    asyncio.run(run())


def test_graph_output_persistence_drains_before_cancel_without_business_wrapping():
    import asyncio
    import torch
    from omni_flow.compute_flow.utils.graph_io import publish_role_outputs_async
    entered = release = None
    allocations = []

    class Memory:
        def create_output(self, *args, **kwargs):
            raise AssertionError("must use native async allocation")
        def wrap_output_for_return(self, *args, **kwargs):
            raise AssertionError("must use native async publication")
        def native_async_method(self, name):
            return getattr(self, name + '_async')
        async def create_output_async(self, name, **kwargs):
            entered.set()
            await release.wait()
            value = torch.empty(kwargs['shape'], dtype=kwargs['dtype'])
            allocations.append(value)
            return value
        async def wrap_output_for_return_async(self, frame):
            raise AssertionError('Role owns output publication')

    async def run():
        nonlocal entered, release
        entered, release = asyncio.Event(), asyncio.Event()
        task = asyncio.create_task(publish_role_outputs_async(
            SimpleNamespace(memory_manager=Memory()),
            SimpleNamespace(session_id='s', gc_id='g'), {'tensor': torch.tensor([3, 7])}))
        await asyncio.wait_for(entered.wait(), 2)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert [value.tolist() for value in allocations] == [[3, 7]]

    asyncio.run(run())


@pytest.mark.parametrize('asynchronous', [False, True])
def test_graph_input_type_error_does_not_replay_user_body(asynchronous):
    import asyncio
    from omni_flow.compute_flow.utils.graph_io import resolve_role_inputs, resolve_role_inputs_async
    calls = []
    class Memory:
        def get_real_tensor(self, values, **kwargs):
            calls.append(kwargs)
            raise TypeError('body failed after mutation')
        async def get_real_tensor_async(self, values, **kwargs):
            calls.append(kwargs)
            raise TypeError('body failed after mutation')
    role = SimpleNamespace(memory_manager=Memory())
    with pytest.raises(TypeError, match='body failed after mutation'):
        if asynchronous:
            asyncio.run(resolve_role_inputs_async(role, {}))
        else:
            resolve_role_inputs(role, {})
    assert calls == [{'flatten': True}]


@pytest.mark.parametrize('asynchronous', [False, True])
def test_graph_input_legacy_signature_selected_before_call(asynchronous):
    import asyncio
    from omni_flow.compute_flow.utils.graph_io import resolve_role_inputs, resolve_role_inputs_async
    calls = []
    class Memory:
        def get_real_tensor(self, values):
            calls.append(values)
            return values
        async def get_real_tensor_async(self, values):
            calls.append(values)
            return values
    role = SimpleNamespace(memory_manager=Memory())
    values = {'value': [5]}
    result = (asyncio.run(resolve_role_inputs_async(role, values)) if asynchronous
              else resolve_role_inputs(role, values))
    assert result == {'value': 5}
    assert calls == [values]
