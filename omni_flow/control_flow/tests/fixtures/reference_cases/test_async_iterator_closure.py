from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from omni_flow.control_flow.execution.invocation import ForwardInvocation, _CURRENT
from omni_flow.control_flow.protocol import RequestKey
from omni_flow.control_flow.roles.role import RoleImpl
from omni_flow.control_flow.support.batching import ContinueBatchingManager


def test_wrapped_forward_closes_inner_stream_before_leaving_cancel_window():
    async def scenario():
        close_started = asyncio.Event()
        close_release = asyncio.Event()
        order = []

        class RoleHarness:
            name = "worker"
            _call_forward = RoleImpl._call_forward
            _wrap_cancellable_forward = RoleImpl._wrap_cancellable_forward

            def __init__(self):
                self.active = False

            def _resolve_cancel_hook(self, _interface):
                return None

            def _local_cancel_reason(self, _request):
                return None

            def _enter_cancel_interface(self, *_args, **_kwargs):
                self.active = True
                return 1, False

            def _leave_cancel_interface(self, *_args, **_kwargs):
                assert order == ["producer_closed"]
                self.active = False
                order.append("cancel_window_left")

        async def producer():
            try:
                yield {"answer": 8}
            finally:
                close_started.set()
                await close_release.wait()
                order.append("producer_closed")

        harness = RoleHarness()
        wrapped = harness._wrap_cancellable_forward(
            "double", lambda _payload: producer()
        )
        invocation = ForwardInvocation(
            request=RequestKey("active", "close-inner"),
            node_key="worker.interface.double",
            activation_id="activation",
            group_id="group",
            user_meta={"dp_room": 3},
            config={"model": "unit"},
            base_path=(),
        )
        current_token = _CURRENT.set(invocation)
        try:
            stream = wrapped({"request": 4})
            assert await anext(stream) == {"answer": 8}
        finally:
            _CURRENT.reset(current_token)

        assert harness.active
        close_task = asyncio.create_task(stream.aclose())
        await asyncio.wait_for(close_started.wait(), 0.5)
        assert harness.active

        # Repeated cancellation must not interrupt the producer's aclose.
        close_task.cancel()
        await asyncio.sleep(0)
        assert not close_task.done()
        assert harness.active

        close_release.set()
        with pytest.raises(asyncio.CancelledError):
            await close_task
        assert not harness.active
        assert order == ["producer_closed", "cancel_window_left"]

    asyncio.run(scenario())


def test_continue_batch_adapter_closes_backend_before_forgetting_request():
    async def scenario():
        request = RequestKey("active", "continue-close")
        close_started = asyncio.Event()
        close_release = asyncio.Event()
        order = []

        async def producer():
            try:
                yield {"answer": 8}
            finally:
                close_started.set()
                await close_release.wait()
                order.append("producer_closed")

        class Manager(ContinueBatchingManager):
            def forget_request(self, request_key):
                assert request_key == request
                assert order == ["producer_closed"]
                order.append("request_forgotten")
                super().forget_request(request_key)

        manager = Manager(lambda *_args: producer())

        class RoleHarness:
            _make_continue_batched_forward = RoleImpl._make_continue_batched_forward
            _localize_media_inputs = RoleImpl._localize_media_inputs
            _media_store = None

            def _request_meta_from_invocation(self):
                return SimpleNamespace(request_key=request)

            def _wrap_legacy_inputs(self, payload):
                return payload

            def _get_continue_batching_manager(self, *_args):
                return manager

        stream = RoleHarness()._make_continue_batched_forward(
            "generate", lambda *_args: None
        )({"request": 4})
        assert await anext(stream) == {"answer": 8}

        close_task = asyncio.create_task(stream.aclose())
        await asyncio.wait_for(close_started.wait(), 0.5)
        assert order == []
        close_release.set()
        await close_task
        assert order == ["producer_closed", "request_forgotten"]

    asyncio.run(scenario())


def test_dynamic_batch_adapter_closes_backend_before_reassigning_resources():
    async def scenario():
        close_started = asyncio.Event()
        close_release = asyncio.Event()
        order = []

        async def producer():
            try:
                yield {"dispatch": {"answer": 8}}
            finally:
                close_started.set()
                await close_release.wait()
                order.append("producer_closed")

        class MemoryManager:
            async def reassign_tmp_cache_refs_async(self, batch_rid, owners):
                assert batch_rid.startswith("batch::generate::dispatch::")
                assert owners == [RequestKey("session", "owner")]
                assert order == ["producer_closed"]
                order.append("resources_reassigned")

        role = RoleImpl('worker', '', memory_manager=MemoryManager(), _test_mode=True)
        frames = await role._wrap_batch_resource_management(
            "generate", lambda _batch: producer()
        )({"dispatch": (SimpleNamespace(
            gc_id="owner",
            request_key=RequestKey("session", "owner"),
        ), {})})
        stream = frames.__aiter__()
        assert await anext(stream) == {"dispatch": {"answer": 8}}

        close_task = asyncio.create_task(stream.aclose())
        await asyncio.wait_for(close_started.wait(), 0.5)
        assert order == []
        close_release.set()
        await close_task
        assert order == ["producer_closed", "resources_reassigned"]

    asyncio.run(scenario())


def test_exhausted_native_generator_needs_no_close_task(monkeypatch):
    from omni_flow.control_flow.support.async_iterator import close_async_iterator
    from omni_flow.control_flow_rust import native

    async def scenario():
        finalized = []

        async def producer():
            try:
                yield 1
            finally:
                finalized.append(True)

        stream = producer()
        assert [item async for item in stream] == [1]
        assert stream.ag_frame is None

        def unexpected_task(*args, **kwargs):
            raise AssertionError("already closed generator scheduled a close task")

        monkeypatch.setattr(asyncio, "create_task", unexpected_task)
        await close_async_iterator(stream, native=native())
        await close_async_iterator(stream, native=native())
        assert finalized == [True]

    asyncio.run(scenario())


def test_exhausted_custom_iterator_still_runs_close():
    from omni_flow.control_flow.support.async_iterator import close_async_iterator
    from omni_flow.control_flow_rust import native

    async def scenario():
        closed = []

        class CustomIterator:
            def __aiter__(self):
                return self

            async def __anext__(self):
                raise StopAsyncIteration

            async def aclose(self):
                await asyncio.sleep(0)
                closed.append(True)

        stream = CustomIterator()
        assert [item async for item in stream] == []
        await close_async_iterator(stream, native=native())
        assert closed == [True]

    asyncio.run(scenario())


def test_live_generator_close_drains_finally_despite_repeated_cancellation():
    from omni_flow.control_flow.support.async_iterator import close_async_iterator
    from omni_flow.control_flow_rust import native

    async def scenario():
        started, release = asyncio.Event(), asyncio.Event()
        finalized = []

        async def producer():
            try:
                yield 1
            finally:
                started.set()
                await release.wait()
                finalized.append(True)

        stream = producer()
        assert await anext(stream) == 1
        closer = asyncio.create_task(close_async_iterator(stream, native=native()))
        await started.wait()
        closer.cancel()
        await asyncio.sleep(0)
        closer.cancel()
        await asyncio.sleep(0)
        assert not closer.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await closer
        assert finalized == [True]
        assert stream.ag_frame is None

    asyncio.run(scenario())
