from __future__ import annotations

import asyncio

import pytest

from omni_flow.control_flow.roles.models import RequestMeta

from .identity import RequestGeneration, RequestKey
from .runtime.output import StreamFrameKind
from .runtime import orchestrator as orchestrator_module
from .runtime.role import DiffusionV2RoleBase, DiffusionV2RoleError
from .synthetic.runtime import (
    SyntheticDiffusionRole,
    SyntheticRuntimeError,
    make_synthetic_request,
)


class _SyntheticGraphRole(DiffusionV2RoleBase):
    projected_handles = ()

    def _build_diffusion_orchestrator(self, _config):
        self.built_config = dict(_config)
        return SyntheticDiffusionRole(max_batch_size=2)

    def _project_diffusion_request(self, meta, values):
        return make_synthetic_request(
            self._new_diffusion_generation(self._meta_key(meta)),
            num_steps=int(values.get("num_steps", 2)),
            preview_interval_steps=int(values.get("preview_interval_steps", 0)),
        )

    async def _project_diffusion_frame(self, _meta, frame):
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
    def _project_diffusion_request(self, _meta, _values):
        return make_synthetic_request(
            RequestGeneration(RequestKey("other-session", "other-request"), 0)
        )


class _FailingProjectionRole(_SyntheticGraphRole):
    failed_handles = ()

    async def _project_diffusion_frame(self, _meta, frame):
        self.failed_handles = frame.handles
        raise RuntimeError("projection failed")


class _WrappingMemoryManager:
    def __init__(self, *, fail: bool = False):
        self.fail = fail
        self.assert_frame_live = lambda: None
        self.wrap_calls = 0

    def get_real_tensor(self, value, *, flatten=False):
        del flatten
        return value

    def wrap_output_for_return(self, values):
        self.wrap_calls += 1
        self.assert_frame_live()
        if self.fail:
            raise RuntimeError("wrap failed")
        return {**values, "wrapped": True}


def _role(role_type=_SyntheticGraphRole):
    return role_type(
        "diffusion",
        "unused.py",
        {},
        _test_mode=True,
    )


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


def test_graph_role_concurrent_streams_submit_before_synchronous_ticks() -> None:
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
        await asyncio.sleep(0.001)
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


def test_graph_role_reclaims_acknowledged_frame_when_projection_fails() -> None:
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


def test_graph_role_wraps_before_releasing_projected_frame() -> None:
    async def run() -> None:
        manager = _WrappingMemoryManager()
        role = _SyntheticGraphRole(
            "diffusion",
            "unused.py",
            {},
            _test_mode=True,
            memory_manager=manager,
        )
        manager.assert_frame_live = lambda: role.diffusion_orchestrator.resolve(
            role.projected_handles[0]
        )

        frames = [
            frame
            async for frame in role.generate(
                RequestMeta(session_id="wrap-session", gc_id="wrap-request"),
                {"num_steps": 2},
            )
        ]

        assert manager.wrap_calls == 1
        assert frames[0]["wrapped"] is True
        with pytest.raises(SyntheticRuntimeError, match="not live"):
            role.diffusion_orchestrator.resolve(role.projected_handles[0])
        await role.stop_async()

    asyncio.run(run())


def test_graph_role_reclaims_frame_when_memory_manager_wrap_fails() -> None:
    async def run() -> None:
        manager = _WrappingMemoryManager(fail=True)
        role = _SyntheticGraphRole(
            "diffusion",
            "unused.py",
            {},
            _test_mode=True,
            memory_manager=manager,
        )
        manager.assert_frame_live = lambda: role.diffusion_orchestrator.resolve(
            role.projected_handles[0]
        )
        iterator = role.generate(
            RequestMeta(session_id="wrap-session", gc_id="failed-wrap-request"),
            {"num_steps": 2},
        )

        with pytest.raises(RuntimeError, match="wrap failed"):
            await anext(iterator)
        await iterator.aclose()
        assert manager.wrap_calls == 1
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

        def fail_local(*_args, **_kwargs):
            raise RuntimeError("numerics exploded")

        role.diffusion_orchestrator.adapter.execute_local = fail_local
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
