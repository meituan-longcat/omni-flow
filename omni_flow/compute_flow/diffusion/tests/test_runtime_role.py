from __future__ import annotations

import asyncio
import json
import threading
from types import SimpleNamespace

import pytest

from omni_flow.control_flow.sdk.role_results import RequestMeta
from omni_flow.compute_flow.utils.resource_program import resource_program

from ..identity import RequestGeneration, RequestKey
from ..runtime.output import StreamFrameKind
from ..runtime import orchestrator as orchestrator_module
from ..runtime.role import DiffusionV2RoleBase, DiffusionV2RoleError
from ..synthetic.runtime import (
    SyntheticDiffusionRole,
    SyntheticRuntimeError,
    make_synthetic_request,
)


class _SyntheticGraphRole(DiffusionV2RoleBase):
    projected_handles = ()

    def _build_diffusion_orchestrator(self, _config):
        self.built_config = dict(_config)
        return SyntheticDiffusionRole(max_batch_size=2)

    @resource_program
    def _project_diffusion_request(self, meta, values):
        return make_synthetic_request(
            self._new_diffusion_generation(self._meta_key(meta)),
            num_steps=int(values.get("num_steps", 2)),
            preview_interval_steps=int(values.get("preview_interval_steps", 0)),
        )
        yield from ()

    _project_diffusion_request_async = _project_diffusion_request.asynchronous

    async def _project_diffusion_frame_async(self, _meta, frame):
        self.projected_handles = frame.handles
        values = [
            self.diffusion_orchestrator.resolve(handle) for handle in frame.handles
        ]
        return {
            "kind": frame.kind.value,
            "sequence": frame.sequence,
            "values": values,
        }


class _WrongIdentityRole(_SyntheticGraphRole):
    @resource_program
    def _project_diffusion_request(self, _meta, _values):
        return make_synthetic_request(
            RequestGeneration(RequestKey("other-session", "other-request"), 0)
        )
        yield from ()

    _project_diffusion_request_async = _project_diffusion_request.asynchronous


class _FailingProjectionRole(_SyntheticGraphRole):
    failed_handles = ()

    async def _project_diffusion_frame_async(self, _meta, frame):
        self.failed_handles = frame.handles
        raise RuntimeError("projection failed")


@pytest.fixture
def native_memory(monkeypatch):
    from pathlib import Path
    helpers = Path(__file__).resolve().parents[3] / 'data_flow/tests/native_python'
    monkeypatch.syspath_prepend(str(helpers))
    import test_native_client as harness
    from test_native_grants import configure
    from omni_flow.data_flow.client.manager import NativeDataFlowManager
    with harness.fixture(configure=configure, metadata_mode='local') as (_, config):
        manager = NativeDataFlowManager(config=dict(
            socket=config['socket'], model='checkpoint', revision='r1',
            devices={'cpu': dict(weight='weights', tmp='cpu')}))
        try:
            yield manager
        finally:
            asyncio.run(manager.stop_async())


class _ObservedWrappingRole(_SyntheticGraphRole):
    wrap_calls = 0
    fail_wrap = False

    async def _wrap_diffusion_frame_values(self, values):
        self.wrap_calls += 1
        # The actual native wrapper must still borrow a live frame, and its
        # failure must follow the same release path as successful publication.
        self.diffusion_orchestrator.resolve(self.projected_handles[0])
        if self.fail_wrap:
            values = {**values, 'unsupported': object()}
        return await super()._wrap_diffusion_frame_values(values)


def _role(role_type=_SyntheticGraphRole):
    return role_type(
        "diffusion",
        "unused.py",
        {},
        _test_mode=True,
    )


def test_synchronous_stop_closes_backend_used_before_role_start(monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(_SyntheticGraphRole, "start", lambda self: None)
        role = _role()

    asyncio.run(role.diffusion_orchestrator.start())
    assert not role._started
    assert role.diffusion_orchestrator._started
    assert not role.diffusion_orchestrator._closed
    role.stop()
    assert role.diffusion_orchestrator._closed
    role.stop()


def test_synchronous_stop_drains_graph_then_diffusion_before_worker_shutdown():
    from omni_flow.control_flow.sdk.execution import ControlFlowEngine
    from omni_flow.control_flow.testing import ROOT, dep, iface, make_plan, n

    loop = asyncio.new_event_loop()
    ready = threading.Event()
    entered = threading.Event()
    graph_drained = threading.Event()
    order = []

    def worker():
        asyncio.set_event_loop(loop)
        loop.call_soon(ready.set)
        try:
            loop.run_forever()
        finally:
            loop.close()

    thread = threading.Thread(target=worker)
    thread.start()
    assert ready.wait(1.0)
    role = _role()
    role.start()

    async def forward(_):
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            assert asyncio.get_running_loop() is loop
            graph_drained.set()
            order.append("graph")

    async def start_graph():
        plan = make_plan(iface("diffusion", [dep(ROOT, "request", "request")]))
        engine = ControlFlowEngine(plan, {n("diffusion"): forward})
        engine.bind_owner_loop(loop)
        role._shutdown.register_engine(engine)
        role._engines["graph"] = engine
        return await engine.start_graph_call(RequestKey("s", "shutdown"), ROOT, {"request": 1})

    original_close = role.diffusion_orchestrator.close

    async def close_diffusion():
        assert asyncio.get_running_loop() is loop
        assert graph_drained.is_set()
        assert role._shutdown.status == "stopping"
        with pytest.raises(RuntimeError, match="not accepting graph work"):
            role._begin_graph_admission()
        snapshot = role._engines["graph"]._native.snapshot()
        assert not snapshot["accepting"]
        assert snapshot["contexts"] == snapshot["pending_activations"] == 0
        assert not any(snapshot["cleanup_indexes"].values())
        assert order == ["graph"]
        order.append("diffusion")
        await original_close()

    def stop_server():
        assert order == ["graph", "diffusion"]
        order.append("infrastructure")
        assert threading.current_thread() is not thread
        loop.call_soon_threadsafe(loop.stop)
        thread.join(1.0)

    role.diffusion_orchestrator.close = close_diffusion
    role.http_server = SimpleNamespace(worker_loop=loop, stop=stop_server)
    try:
        handle = asyncio.run_coroutine_threadsafe(start_graph(), loop).result(timeout=3)
        assert entered.wait(1.0)
        assert not graph_drained.is_set()
        role.stop()
        assert order == ["graph", "diffusion", "infrastructure"]
        assert role._status == "stopped"
        assert graph_drained.is_set()
        assert role._shutdown.status == "stopped"
        assert role._shutdown.admissions == 0
        assert not thread.is_alive()
    finally:
        if thread.is_alive():
            try:
                engine = role._engines.get("graph")
                if engine is not None:
                    asyncio.run_coroutine_threadsafe(
                        ControlFlowEngine.close(engine), loop
                    ).result(timeout=3)
            finally:
                loop.call_soon_threadsafe(loop.stop)
                thread.join(1.0)


def test_graph_role_injects_launcher_port_into_resident_backbone() -> None:
    config = {"llm_backbone_params": {"page_size": 64}}
    role = _SyntheticGraphRole(
        "diffusion",
        "unused.py",
        config,
        _test_mode=True,
        master_addr="127.0.0.1",
        master_port=41001,
        node_world_size=1,
    )

    assert role.built_config["llm_backbone_params"] == {
        "page_size": 64,
        "dist_init_addr": "127.0.0.1:41001",
    }
    assert config == {"llm_backbone_params": {"page_size": 64}}


def test_graph_role_streams_and_removes_completed_request() -> None:
    async def run() -> None:
        role = _role()
        frames = [
            frame
            async for frame in role.generate(
                RequestMeta(session_id="s", gc_id="r"),
                {"num_steps": 2, "preview_interval_steps": 1},
            )
        ]
        assert [item["kind"] for item in frames] == [
            StreamFrameKind.PREVIEW.value,
            StreamFrameKind.PREVIEW.value,
            StreamFrameKind.FINAL.value,
        ]
        assert all(isinstance(frame["values"][0], tuple) for frame in frames)
        assert role.diffusion_orchestrator.request_count == 0
        assert role._active_diffusion == {}
        assert role.projected_handles
        for handle in role.projected_handles:
            with pytest.raises(SyntheticRuntimeError, match="not live"):
                role.diffusion_orchestrator.resolve(handle)
        await role.stop_async()

    asyncio.run(run())


def test_graph_role_releases_private_state_before_yielding_final() -> None:
    async def run() -> None:
        role = _role()
        iterator = role.generate(
            RequestMeta(session_id="final-session", gc_id="final-request"),
            {"num_steps": 2},
        )

        frame = await anext(iterator)

        assert frame["kind"] == StreamFrameKind.FINAL.value
        # A graph runtime may consume exactly one FINAL value and never ask
        # for another iterator item. Request-private state must already be
        # gone so downstream VAE work cannot retain the paged-KV allocation.
        assert role.diffusion_orchestrator.request_count == 0
        assert role._active_diffusion == {}
        with pytest.raises(StopAsyncIteration):
            await anext(iterator)
        await role.stop_async()

    asyncio.run(run())


def test_graph_role_concurrent_ready_streams_submit_before_synchronous_ticks() -> None:
    async def run() -> None:
        role = _role()
        # This contract covers already-ready requests and executors. Shared
        # asynchronous startup completion is tested separately; its observers
        # need not arrive in the same owner-loop turn.
        await role.diffusion_orchestrator.start()

        # Async input preparation may finish in different scheduler turns.
        # This batching contract starts when both inputs are ready; waiting
        # for an unready peer in production would reintroduce capacity HOL.
        original_prepare = role._prepare_diffusion_request
        both_ready = asyncio.Event()
        ready_count = 0

        async def prepare_together(meta, inputs):
            nonlocal ready_count
            request = await original_prepare(meta, inputs)
            ready_count += 1
            if ready_count == 2:
                both_ready.set()
            await both_ready.wait()
            return request

        role._prepare_diffusion_request = prepare_together

        async def collect(session_id: str, gc_id: str):
            return [
                frame
                async for frame in role.generate(
                    RequestMeta(session_id=session_id, gc_id=gc_id),
                    {"num_steps": 2},
                )
            ]

        first, second = await asyncio.gather(
            collect("batch-session-0", "batch-request-0"),
            collect("batch-session-1", "batch-request-1"),
        )
        assert [item["kind"] for item in first] == [StreamFrameKind.FINAL.value]
        assert [item["kind"] for item in second] == [StreamFrameKind.FINAL.value]

        # Two denoise waves plus one decoder wave. Both requests must be
        # present in each physical batch; serialized streams would dispatch
        # six one-request plans instead.
        metrics = role.diffusion_orchestrator.scheduler.metrics
        assert metrics.dispatched_plans == 3
        assert metrics.dispatched_requests == 6
        assert role.diffusion_orchestrator.request_count == 0
        assert role._active_diffusion == {}
        await role.stop_async()

    asyncio.run(run())


def test_graph_role_does_not_delay_singleton_for_a_future_peer() -> None:
    async def run() -> None:
        role = _role()

        async def collect(session_id: str, gc_id: str):
            return [
                frame
                async for frame in role.generate(
                    RequestMeta(session_id=session_id, gc_id=gc_id),
                    {"num_steps": 2},
                )
            ]

        first_task = asyncio.create_task(
            collect("delayed-session-0", "delayed-request-0")
        )
        # A peer that has not entered the orchestrator yet is not evidence for
        # paying a rendezvous delay.  Simultaneous streams are covered above;
        # this delayed peer starts its own low-latency physical plans.
        # Observe actual singleton progress before introducing its peer.
        # A wall-clock sleep can expire during asynchronous input/startup IO
        # and would then exercise simultaneous requests instead.
        async with asyncio.timeout(2):
            while role.diffusion_orchestrator.scheduler.metrics.dispatched_plans == 0:
                await asyncio.sleep(0)
        second_task = asyncio.create_task(
            collect("delayed-session-1", "delayed-request-1")
        )
        first, second = await asyncio.gather(first_task, second_task)

        assert [item["kind"] for item in first] == [StreamFrameKind.FINAL.value]
        assert [item["kind"] for item in second] == [StreamFrameKind.FINAL.value]
        metrics = role.diffusion_orchestrator.scheduler.metrics
        # Depending on event-loop timing, later leaves may still meet and
        # batch after the delayed request has actually become live.  What must
        # not happen is the historical all-wave batching caused by waiting for
        # a peer that did not yet exist.
        assert 3 < metrics.dispatched_plans <= 6
        assert metrics.dispatched_requests == 6
        assert role.diffusion_orchestrator.request_count == 0
        assert role._active_diffusion == {}
        await role.stop_async()

    asyncio.run(run())


def test_single_inflight_stream_only_yields_without_real_ingress_sleep(
    monkeypatch,
) -> None:
    async def run() -> None:
        orchestrator = SyntheticDiffusionRole(max_batch_size=1)
        orchestrator.max_inflight_requests = 1
        delays = []

        async def record_sleep(delay):
            delays.append(delay)

        monkeypatch.setattr(orchestrator_module.asyncio, "sleep", record_sleep)
        request = make_synthetic_request(
            RequestGeneration(RequestKey("single-session", "single-request"), 0),
            num_steps=2,
        )
        generation = await orchestrator.submit(request)
        frames = [frame async for frame in orchestrator.stream(generation)]

        assert [frame.kind for frame in frames] == [StreamFrameKind.FINAL]
        assert delays and set(delays) == {0}
        orchestrator.remove(generation)
        await orchestrator.close()

    asyncio.run(run())


def test_graph_role_cancel_uses_same_request_generation() -> None:
    async def run() -> None:
        role = _role()
        meta = RequestMeta(session_id="cancel-session", gc_id="cancel-request")
        iterator = role.generate(
            meta, {"num_steps": 4, "preview_interval_steps": 1}
        )
        first = await anext(iterator)
        assert first["kind"] == StreamFrameKind.PREVIEW.value
        await role.cancel_generate(meta.session_id, meta.gc_id)
        await iterator.aclose()
        assert role.diffusion_orchestrator.request_count == 0
        assert role._active_diffusion == {}
        await role.stop_async()

    asyncio.run(run())


def test_graph_role_consumer_close_aborts_and_removes_request() -> None:
    async def run() -> None:
        role = _role()
        meta = RequestMeta(session_id="closed-session", gc_id="closed-request")
        iterator = role.generate_image(
            meta, {"num_steps": 4, "preview_interval_steps": 1}
        )
        first = await anext(iterator)
        assert first["kind"] == StreamFrameKind.PREVIEW.value
        await iterator.aclose()
        assert role.diffusion_orchestrator.request_count == 0
        assert role._active_diffusion == {}
        await role.cancel_generate_image(meta.session_id, meta.gc_id)
        await role.stop_async()

    asyncio.run(run())


def test_graph_role_rejects_projected_identity_mismatch() -> None:
    async def run() -> None:
        role = _role(_WrongIdentityRole)
        iterator = role.generate(
            RequestMeta(session_id="s", gc_id="r"), {"num_steps": 2}
        )
        with pytest.raises(DiffusionV2RoleError, match="identity differs"):
            await anext(iterator)
        await role.stop_async()

    asyncio.run(run())


def test_graph_role_reclaims_transferred_frame_when_projection_fails() -> None:
    async def run() -> None:
        role = _role(_FailingProjectionRole)
        iterator = role.generate(
            RequestMeta(session_id="projection-session", gc_id="projection-request"),
            {"num_steps": 2, "preview_interval_steps": 1},
        )
        with pytest.raises(RuntimeError, match="projection failed"):
            await anext(iterator)
        await iterator.aclose()
        assert role.failed_handles
        for handle in role.failed_handles:
            with pytest.raises(SyntheticRuntimeError, match="not live"):
                role.diffusion_orchestrator.resolve(handle)
        assert role.diffusion_orchestrator.request_count == 0
        assert role._active_diffusion == {}
        await role.stop_async()

    asyncio.run(run())


def test_paused_graph_consumer_keeps_peer_output_bounded_and_cleans_up() -> None:
    class BoundedRole(_SyntheticGraphRole):
        def _build_diffusion_orchestrator(self, _config):
            return SyntheticDiffusionRole(
                max_batch_size=2, max_output_frames=1, max_output_bytes=16
            )

    async def run():
        role = _role(BoundedRole)
        slow = role.generate(
            RequestMeta(session_id="slow", gc_id="slow"),
            {"num_steps": 4, "preview_interval_steps": 1},
        )
        fast = role.generate(
            RequestMeta(session_id="fast", gc_id="fast"),
            {"num_steps": 4, "preview_interval_steps": 1},
        )
        try:
            async with asyncio.timeout(5):
                await anext(slow)
                frames = [frame async for frame in fast]
                assert frames
                entries = tuple(role.diffusion_orchestrator._requests.values())
                assert len(entries) == 1
                entry = entries[0]
                assert entry.transport.buffer.retained_frames <= 1
                assert entry.transport.buffer.retained_bytes <= 16
                assert entry.transport.buffer.mailbox is entry.managed.lifecycle.mailbox
                await slow.aclose()
                assert role.diffusion_orchestrator.request_count == 0
                assert role.diffusion_orchestrator._store._values == {}
                assert role._active_diffusion == {}
        finally:
            await fast.aclose()
            await slow.aclose()
            await role.stop_async()

    asyncio.run(run())


def test_final_frame_cannot_hide_failed_terminal_transition(monkeypatch) -> None:
    async def run():
        role = _role()
        from ..runtime.lifecycle import ResourceKind, ResourceStatus
        adapter = role.diffusion_orchestrator.adapter
        original = adapter.final_frame
        owners = []
        def fail_terminal(request, state, **kwargs):
            frame = original(request, state, **kwargs)
            entry = role.diffusion_orchestrator.request(request.request_generation)
            owner = entry.managed.lifecycle
            owners.append(owner)
            # Fault the actual cleanup callback consumed by the Rust owner,
            # after producing a final frame. Patching the retired Python
            # lifecycle trampoline would no longer exercise a terminal fault.
            owner.resources.acquire("final-cleanup-probe", ResourceKind.OTHER)
            release = entry.managed.releaser
            def fail_cleanup(record):
                if record.resource_id == "final-cleanup-probe":
                    raise RuntimeError("final transition failed")
                return release(record)
            entry.managed.releaser = fail_cleanup
            return frame
        monkeypatch.setattr(adapter, "final_frame", fail_terminal)
        iterator = role.generate(
            RequestMeta(session_id="failed-final", gc_id="failed-final"),
            {"num_steps": 2},
        )
        try:
            with pytest.raises(DiffusionV2RoleError, match="resource_cleanup_failed"):
                await anext(iterator)
            assert len(owners) == 1
            record = next(item for item in owners[0].resources.records
                          if item.resource_id == "final-cleanup-probe")
            assert record.status is ResourceStatus.QUARANTINED
            assert "final transition failed" in str(owners[0].mailbox.event.error.details)
            assert role.diffusion_orchestrator.request_count == 0
            assert role.diffusion_orchestrator._store._values == {}
            assert role._active_diffusion == {}
        finally:
            await iterator.aclose()
            await role.stop_async()
    asyncio.run(run())


def test_graph_role_wraps_before_releasing_projected_frame(native_memory) -> None:
    async def run() -> None:
        role = _ObservedWrappingRole(
            "diffusion",
            "unused.py",
            {},
            _test_mode=True,
            memory_manager=native_memory,
        )

        frames = [
            frame
            async for frame in role.generate(
                RequestMeta(session_id="wrap-session", gc_id="wrap-request"),
                {"num_steps": 2},
            )
        ]

        assert role.wrap_calls == 1
        assert frames[0]["kind"][0].value == StreamFrameKind.FINAL.value
        with pytest.raises(SyntheticRuntimeError, match="not live"):
            role.diffusion_orchestrator.resolve(role.projected_handles[0])
        await role.stop_async()

    asyncio.run(run())


def test_graph_role_reclaims_frame_when_memory_manager_wrap_fails(native_memory) -> None:
    async def run() -> None:
        role = _ObservedWrappingRole(
            "diffusion",
            "unused.py",
            {},
            _test_mode=True,
            memory_manager=native_memory,
        )
        role.fail_wrap = True
        iterator = role.generate(
            RequestMeta(session_id="wrap-session", gc_id="failed-wrap-request"),
            {"num_steps": 2},
        )

        with pytest.raises(ValueError, match="unsupported graph value"):
            await anext(iterator)
        await iterator.aclose()
        assert role.wrap_calls == 1
        with pytest.raises(SyntheticRuntimeError, match="not live"):
            role.diffusion_orchestrator.resolve(role.projected_handles[0])
        await role.stop_async()

    asyncio.run(run())


def test_graph_role_reserves_request_key_before_orchestrator_submit() -> None:
    async def run() -> None:
        role = _role()
        meta = RequestMeta(session_id="duplicate-session", gc_id="duplicate-request")
        first = role.generate(meta, {"num_steps": 4, "preview_interval_steps": 1})
        assert (await anext(first))["kind"] == StreamFrameKind.PREVIEW.value

        duplicate = role.generate(
            meta, {"num_steps": 4, "preview_interval_steps": 1}
        )
        with pytest.raises(DiffusionV2RoleError, match="duplicate active"):
            await anext(duplicate)
        await duplicate.aclose()
        assert role.diffusion_orchestrator.request_count == 1

        await first.aclose()
        assert role.diffusion_orchestrator.request_count == 0
        assert role._active_diffusion == {}
        await role.stop_async()

    asyncio.run(run())


def test_graph_role_surfaces_failed_terminal_instead_of_empty_success() -> None:
    async def run() -> None:
        role = _role()

        async def fail_local(*_args, **_kwargs):
            raise RuntimeError("numerics exploded")

        role.diffusion_orchestrator.adapter.execute_local_async = fail_local
        iterator = role.generate(
            RequestMeta(session_id="failed-session", gc_id="failed-request"),
            {"num_steps": 2},
        )
        with pytest.raises(
            DiffusionV2RoleError,
            match="handler_error: RuntimeError: numerics exploded",
        ):
            await anext(iterator)
        await iterator.aclose()
        assert role.diffusion_orchestrator.request_count == 0
        assert role._active_diffusion == {}
        await role.stop_async()

    asyncio.run(run())


def test_sync_only_local_override_is_rejected_without_executing_or_bypassing_it():
    async def run():
        role = _role()
        invoked = []

        def legacy_local(*_args):
            invoked.append(True)
            raise AssertionError("sync local callback must not execute")

        # The inherited generated async binding must not silently select the
        # base numerical body when an actual sync-only override is installed.
        role.diffusion_orchestrator.adapter.execute_local = legacy_local
        stream = role.generate(RequestMeta(session_id="sync-local", gc_id="rejected"),
                               {"num_steps": 1})
        try:
            with pytest.raises(DiffusionV2RoleError, match="explicit execute_local_async"):
                await anext(stream)
            assert not invoked
            assert role.diffusion_orchestrator.request_count == 0
            assert not role._active_diffusion
        finally:
            await stream.aclose()
            await role.stop_async()

    asyncio.run(run())


def test_input_projection_cancel_drains_then_releases_registered_generation(monkeypatch):
    from omni_flow.compute_flow.utils.resource_program import resource_program
    from omni_flow.utils.native_runtime.calls import adapter_call

    class Gate:
        def __init__(self):
            self.entered = asyncio.Event()
            self.release = asyncio.Event()

        async def wait_async(self):
            self.entered.set()
            await self.release.wait()

    class PreparingRole(_SyntheticGraphRole):
        @resource_program
        def _project_diffusion_request(self, meta, values):
            request = yield from _SyntheticGraphRole._project_diffusion_request.steps(self, meta, values)
            yield adapter_call(self.gate, "wait")
            return request

        _project_diffusion_request_async = _project_diffusion_request.asynchronous

    async def scenario():
        monkeypatch.setattr(PreparingRole, "start", lambda self: None)
        role = _role(PreparingRole)
        role.gate = Gate()
        released = []
        async def release(generation):
            released.append(generation)
        role.diffusion_orchestrator.adapter.release_request_async = release
        meta = SimpleNamespace(session_id="projection-session", gc_id="projection-request")
        stream = role.generate(meta, {"num_steps": 2})
        first = asyncio.create_task(anext(stream))
        await asyncio.wait_for(role.gate.entered.wait(), 2)
        cancelled = asyncio.create_task(role.cancel_generate(meta.session_id, meta.gc_id))
        await asyncio.sleep(0)
        assert not cancelled.done()
        assert not released
        role.gate.release.set()
        await asyncio.wait_for(cancelled, 2)
        with pytest.raises(asyncio.CancelledError):
            await first
        assert len(released) == 1
        assert not role._preparing_diffusion
        assert not role._active_diffusion
        await stream.aclose()
        await role.stop_async()
    asyncio.run(scenario())

@pytest.mark.parametrize("deferred", [False, True])
def test_failed_local_operation_releases_borrows_with_retained_diagnostics(deferred, caplog):
    import weakref
    import torch
    references = []

    def fail_local(*_args, **_kwargs):
        borrowed = torch.ones(4)
        references.append(weakref.ref(borrowed))
        raise RuntimeError("local allocation rejected")

    async def failed_async(*args, **kwargs):
        if deferred:
            await asyncio.sleep(0)
        return fail_local(*args, **kwargs)

    async def run():
        role = _role()
        role.diffusion_orchestrator.adapter.execute_local_async = failed_async
        iterator = role.generate(RequestMeta(session_id="s", gc_id="g"), {"num_steps": 2})
        with pytest.raises(DiffusionV2RoleError, match="local allocation rejected"):
            await anext(iterator)
        await iterator.aclose()
        assert role.diffusion_orchestrator.request_count == 0
        assert references and all(ref() is None for ref in references)
        assert any("local allocation rejected" in record.exc_text for record in caplog.records if record.exc_text)
        await role.stop_async()
    asyncio.run(run())


def test_condition_history_keeps_the_admitted_graph_request(monkeypatch):
    import torch
    from omni_flow.compute_flow.utils import request_inputs

    manager = object()
    calls = []
    def materialize(mm, **kwargs):
        assert mm is manager
        calls.append(kwargs)
        yield from ()
        return {"joined_hash_ids": torch.tensor([17, 23]), "history_extra_metadata": {}}
    monkeypatch.setattr(request_inputs, "materialize_condition_inputs", SimpleNamespace(steps=materialize))
    role = SimpleNamespace(memory_manager=manager)
    generation = RequestGeneration(RequestKey("session", "admitted-request"), 7)
    program = DiffusionV2RoleBase._materialize_diffusion_condition.steps(
        role, generation, {}, 2, fields={}, device="cpu")
    with pytest.raises(StopIteration) as completed:
        next(program)
    assert completed.value.value["prefix_hash_ids"] == (17, 23)
    assert calls[0]["req_id"] == "admitted-request"
    assert calls[0]["session_id"] == "session"


@pytest.mark.parametrize("hook", ["_resolve_diffusion_inputs", "_wrap_diffusion_frame_values"])
def test_diffusion_io_rejects_sync_overrides_before_startup(hook):
    called = []
    def legacy(self, values):
        called.append(values)
        raise AssertionError("synchronous MM adapter must not execute")
    role_type = type("LegacyIO", (_SyntheticGraphRole,), {hook: legacy})
    with pytest.raises(TypeError, match="async coroutine override"):
        _role(role_type)
    assert not called


@pytest.mark.parametrize("hook", ["_resolve_diffusion_inputs", "_wrap_diffusion_frame_values"])
def test_diffusion_io_rejects_late_sync_override_and_drains(hook):
    async def run():
        role = _role()
        called = []
        def legacy(values):
            called.append(values)
            raise AssertionError("synchronous MM adapter must not execute")
        setattr(role, hook, legacy)
        iterator = role.generate(RequestMeta(session_id="late", gc_id="sync"), {"num_steps": 2})
        try:
            with pytest.raises(TypeError, match="async coroutine override"):
                await anext(iterator)
            assert not called
            assert role.diffusion_orchestrator.request_count == 0
            assert not role._active_diffusion and not role._preparing_diffusion
            for handle in role.projected_handles:
                with pytest.raises(SyntheticRuntimeError, match="not live"):
                    role.diffusion_orchestrator.resolve(handle)
        finally:
            await iterator.aclose()
            await role.stop_async()
    asyncio.run(run())


def test_cancel_after_projection_before_activation_releases_original_once():
    async def run():
        role = _role()
        ready, resume = asyncio.Event(), asyncio.Event()
        original = role._prepare_diffusion_request
        released = []
        async def release(generation):
            released.append(generation)
        role.diffusion_orchestrator.adapter.release_request_async = release
        async def paused(meta, values):
            request = await original(meta, values)
            ready.set()
            await resume.wait()
            return request
        role._prepare_diffusion_request = paused
        meta = RequestMeta(session_id='ready-session', gc_id='ready-request')
        stream = role.generate(meta, {'num_steps': 1})
        first = asyncio.create_task(anext(stream))
        try:
            await asyncio.wait_for(ready.wait(), 2)
            await asyncio.wait_for(role.cancel_generate(meta.session_id, meta.gc_id), 2)
            assert len(released) == 1
            assert not role._preparing_diffusion and not role._active_diffusion
            resume.set()
            with pytest.raises(asyncio.CancelledError):
                await first
            assert len(released) == 1
            assert role.diffusion_orchestrator.request_count == 0
        finally:
            resume.set()
            await asyncio.gather(first, return_exceptions=True)
            await stream.aclose()
            await role.stop_async()
    asyncio.run(run())


@pytest.mark.parametrize('unknown', [False, True])
def test_projected_payload_is_owned_until_original_release_completes(unknown):
    import omni_flow_data_flow_v2_native as native

    async def run():
        role = _role()
        role.graph_output_layout = ('output.', False, 'cpu')
        generation = RequestGeneration(RequestKey('projected', 'release'), 0)
        payload = object()
        role._prepared_graph_outputs[generation.digest] = payload

        async def release(_generation):
            assert role._prepared_graph_outputs[generation.digest] is payload
            if unknown:
                raise native.NativeRpcUnconfirmed('original projected payload fence unknown')

        role.diffusion_orchestrator.adapter.release_request_async = release
        if unknown:
            with pytest.raises(native.NativeRpcUnconfirmed, match='projected payload fence unknown'):
                await role._release_projected_request(generation)
            assert role._prepared_graph_outputs[generation.digest] is payload
        else:
            await role._release_projected_request(generation)
            assert not role._prepared_graph_outputs.contains(generation.digest)
        await role.stop_async()

    asyncio.run(run())


def test_failed_terminal_release_retains_graph_owner_without_retrying_unknown():
    import omni_flow_data_flow_v2_native as native
    async def run():
        role = _role()
        calls = []
        async def fail_release(generation):
            calls.append(generation)
            raise native.NativeRpcUnconfirmed('original graph release fence unknown')
        role.diffusion_orchestrator.adapter.release_request_async = fail_release
        meta = RequestMeta(session_id='failed-release-session', gc_id='failed-release-request')
        stream = role.generate(meta, {'num_steps': 1})
        with pytest.raises(native.NativeRpcUnconfirmed, match='original graph release fence unknown'):
            await anext(stream)
        assert len(calls) == 1
        assert list(role._active_diffusion.values()) == calls
        assert role.diffusion_orchestrator.request_count == 1
        with pytest.raises(RuntimeError, match='original graph release fence unknown') as stopped:
            await role.stop_async()
        assert isinstance(stopped.value.__cause__, native.NativeRpcUnconfirmed)
        assert len(calls) == 1
        assert list(role._active_diffusion.values()) == calls
        await stream.aclose()
    asyncio.run(run())


@pytest.mark.parametrize('registered', [False, True])
@pytest.mark.parametrize('unknown', [False, True])
def test_submit_failure_uses_original_release_claim(registered, unknown):
    import omni_flow_data_flow_v2_native as native

    async def run():
        role = _role()
        original_submit = role.diffusion_orchestrator.submit
        released = []

        async def fail_submit(request):
            if registered:
                await original_submit(request)
            raise ValueError('submit rejected')

        async def release(generation):
            released.append(generation)
            if registered:
                assert role.diffusion_orchestrator.terminal(generation) is not None
            if unknown:
                raise native.NativeRpcUnconfirmed('submit cleanup unknown')

        role.diffusion_orchestrator.submit = fail_submit
        role.diffusion_orchestrator.adapter.release_request_async = release
        meta = RequestMeta(session_id='submit-failure', gc_id='original-owner')
        stream = role.generate(meta, {'num_steps': 1})
        expected = native.NativeRpcUnconfirmed if unknown else ValueError
        with pytest.raises(expected, match='submit cleanup unknown' if unknown else 'submit rejected'):
            await anext(stream)
        assert len(released) == 1
        if unknown:
            assert list(role._active_diffusion.values()) == released
            with pytest.raises(native.NativeRpcUnconfirmed, match='submit cleanup unknown'):
                await role._release_dispatch_projection(
                    role._meta_key(meta), released[0], active=True, submit_failed=True)
            assert len(released) == 1
            # Unknown retains the owner; do not fake success to close it.
        else:
            assert not role._active_diffusion
            assert role.diffusion_orchestrator.request_count == 0
            await role.stop_async()
        await stream.aclose()

    asyncio.run(run())


def test_cancelled_release_observer_settles_original_dispatch_before_return():
    async def run():
        role = _role()
        entered, proceed = asyncio.Event(), asyncio.Event()
        released = []

        async def release(generation):
            released.append(generation)
            entered.set()
            await proceed.wait()

        role.diffusion_orchestrator.adapter.release_request_async = release
        meta = RequestMeta(session_id='release-cancel', gc_id='physical-fence')
        stream = role.generate(meta, {'num_steps': 1})
        pulling = asyncio.create_task(anext(stream))
        await asyncio.wait_for(entered.wait(), 5)
        joining = asyncio.create_task(role._release_dispatch_projection(
            role._meta_key(meta), released[0], active=True))
        pulling.cancel()
        await asyncio.sleep(0)
        assert not pulling.done()
        assert role._active_diffusion
        proceed.set()
        with pytest.raises(asyncio.CancelledError):
            await pulling
        await joining
        assert len(released) == 1
        assert not role._active_diffusion
        assert role.diffusion_orchestrator.request_count == 0
        await stream.aclose()
        await role.stop_async()

    asyncio.run(run())


def test_submit_cleanup_does_not_release_before_terminal_drain():
    async def run():
        role = _role()
        submit = role.diffusion_orchestrator.submit
        released = []

        async def fail_submit(request):
            await submit(request)
            raise ValueError('registered submit failure')

        async def pending_abort(*args, **kwargs):
            return None

        async def release(generation):
            released.append(generation)

        role.diffusion_orchestrator.submit = fail_submit
        role.diffusion_orchestrator.abort = pending_abort
        role.diffusion_orchestrator.adapter.release_request_async = release
        stream = role.generate(RequestMeta(session_id='pending-drain', gc_id='retained'), {})
        with pytest.raises(Exception, match='confirmed terminal physical drain'):
            await anext(stream)
        assert not released
        assert len(role._active_diffusion) == 1
        assert role.diffusion_orchestrator.request_count == 1
        await stream.aclose()

    asyncio.run(run())


@pytest.mark.parametrize('submit_fails', [False, True])
@pytest.mark.parametrize('cancel_observer', [False, True])
def test_cancel_during_submission_waits_for_original_submission_and_release(submit_fails, cancel_observer):
    async def run():
        role = _role()
        submit = role.diffusion_orchestrator.submit
        entered, resume = asyncio.Event(), asyncio.Event()
        releasing, release_done = asyncio.Event(), asyncio.Event()
        released = []

        async def paused_submit(request):
            entered.set()
            await resume.wait()
            if submit_fails:
                raise ValueError('original submission failed')
            return await submit(request)

        async def release(generation):
            released.append(generation)
            releasing.set()
            if not submit_fails:
                from ..runtime.abort import AbortReason
                entry = role.diffusion_orchestrator.request(generation)
                assert entry.managed.lifecycle.abort_token.request.reason is AbortReason.CLIENT
            await release_done.wait()

        role.diffusion_orchestrator.submit = paused_submit
        role.diffusion_orchestrator.adapter.release_request_async = release
        meta = RequestMeta(session_id='pending-submission', gc_id='original-owner')
        stream = role.generate(meta, {'num_steps': 1})
        first = asyncio.create_task(anext(stream))
        cancelling = None
        joining_cancel = None
        try:
            await asyncio.wait_for(entered.wait(), 5)
            cancelling = asyncio.create_task(role.cancel_generate(meta.session_id, meta.gc_id))
            joining_cancel = asyncio.create_task(role.cancel_generate(meta.session_id, meta.gc_id))
            await asyncio.sleep(0)
            if cancel_observer:
                cancelling.cancel()
                await asyncio.sleep(0)
            assert not cancelling.done()
            assert not joining_cancel.done()
            assert not first.done()
            assert not released
            resume.set()
            await asyncio.wait_for(releasing.wait(), 5)
            assert not cancelling.done()
            assert not first.done()
            assert role._active_diffusion
            release_done.set()
            with pytest.raises(ValueError if submit_fails else asyncio.CancelledError):
                await first
            if cancel_observer:
                with pytest.raises(asyncio.CancelledError):
                    await cancelling
            else:
                await cancelling
            await joining_cancel
            assert len(released) == 1
            assert not role._active_diffusion
            assert role.diffusion_orchestrator.request_count == 0
        finally:
            resume.set()
            release_done.set()
            await asyncio.gather(first, *(task for task in (cancelling, joining_cancel) if task is not None),
                                 return_exceptions=True)
            await stream.aclose()
            await role.stop_async()

    asyncio.run(run())
