"""Controlled checks for DynamicBatching completion/lifecycle ordering."""

from __future__ import annotations

import asyncio
import base64
import threading
from types import SimpleNamespace

import pytest

from omni_flow.control_flow.graph.compiler import compile_graph
from omni_flow.control_flow.graph.graph_parser import GraphParser
from omni_flow.control_flow.protocol import RequestKey
from omni_flow.control_flow.roles.role import RoleImpl
from omni_flow.control_flow.support.batching import (
    DynamicBatchAdmission,
    DynamicBatchingManager,
)
from omni_flow.data_flow.media_blob import MediaBlobStore, read_media_bytes
from omni_flow.control_flow.tests.test_production_hunyuan_abc_e2e import (
    UNDERSTAND_GRAPH,
)
from omni_flow.control_flow.tests.test_roles_facade import _real_plan


FLUX_GRAPH = (
    __import__("pathlib").Path(__file__).parent
    / "fixtures"
    / "legacy_graphs"
    / "example_flux.py"
)


def test_dynamic_prepare_receives_localized_media_and_releases_cache_hit_lease():
    class Lease:
        releases = 0

        def release(self):
            self.releases += 1

    lease = Lease()

    class Store:
        @staticmethod
        def localize_media_tree(value):
            assert value == {"audio": "omniflow-media://v1/borrowed"}
            return {"audio": "localized"}, lease

    class RoleHarness:
        _make_batched_forward = RoleImpl._make_batched_forward
        _localize_media_inputs = RoleImpl._localize_media_inputs
        name = "encoder"
        _media_store = Store()

        @staticmethod
        def _request_meta_from_invocation():
            return SimpleNamespace(request_key=RequestKey("s", "g"))

        @staticmethod
        def _wrap_legacy_inputs(payload):
            return payload

        @staticmethod
        def _prepare_dynamic_batch(_interface, _meta, input_params):
            assert input_params == {"audio": "localized"}
            return DynamicBatchAdmission.complete({"cached": True})

    async def scenario():
        forward = RoleHarness()._make_batched_forward("encode", lambda: None)
        assert await forward({
            "audio": "omniflow-media://v1/borrowed"
        }) == {"cached": True}
        assert lease.releases == 1

    asyncio.run(scenario())


def test_dynamic_batch_future_waits_for_delayed_multi_yield_exhaustion():
    async def scenario():
        first_frame = asyncio.Event()
        release = asyncio.Event()

        async def forward(batch):
            yield {key: {"part": 1} for key in batch}
            first_frame.set()
            await release.wait()
            yield {key: {"part": 2} for key in batch}

        manager = DynamicBatchingManager(
            "delayed", forward, max_batch_size=1, max_wait_ms=1,
            loop=asyncio.get_running_loop(),
        )
        future = manager.enqueue_request(
            RequestKey("s", "g"), None, {}, asyncio.get_running_loop()
        )
        try:
            await first_frame.wait()
            await asyncio.sleep(0)
            assert not future.done()
            release.set()
            assert await asyncio.wait_for(future, 1) == {"part": [1, 2]}
        finally:
            manager.stop()
            await asyncio.sleep(0.02)

    asyncio.run(scenario())


def test_partial_batch_output_then_failure_completes_every_future_with_error():
    async def scenario():
        first_frame = asyncio.Event()
        release = asyncio.Event()

        async def forward(batch):
            first = next(iter(batch))
            yield {first: {"answer": "partial"}}
            first_frame.set()
            await release.wait()
            raise RuntimeError("batch failed after partial output")

        manager = DynamicBatchingManager(
            "partial-failure", forward, max_batch_size=2, max_wait_ms=100,
            loop=asyncio.get_running_loop(),
        )
        loop = asyncio.get_running_loop()
        one = manager.enqueue_request(RequestKey("s1", "g1"), None, {}, loop)
        two = manager.enqueue_request(RequestKey("s2", "g2"), None, {}, loop)
        try:
            await first_frame.wait()
            assert not one.done() and not two.done()
            release.set()
            results = await asyncio.wait_for(
                asyncio.gather(one, two, return_exceptions=True), 1
            )
            assert all(isinstance(item, RuntimeError) for item in results)
        finally:
            manager.stop()
            await asyncio.sleep(0.02)

    asyncio.run(scenario())


def test_backend_cancelled_error_retires_lease_and_manager_keeps_serving():
    class Lease:
        def __init__(self):
            self.releases = 0

        def release(self):
            self.releases += 1

    async def scenario():
        calls = 0

        async def forward(batch):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise asyncio.CancelledError("backend member cancelled")
            return {dispatch: {"ok": True} for dispatch in batch}

        manager = DynamicBatchingManager(
            "backend-cancel", forward, max_batch_size=1, max_wait_ms=0,
            loop=asyncio.get_running_loop(),
        )
        lease = Lease()
        first = manager.enqueue_request(
            RequestKey("s", "first"), None, {}, asyncio.get_running_loop(),
            input_lease=lease,
        )
        try:
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(first, 1)
            assert lease.releases == 1

            second = manager.enqueue_request(
                RequestKey("s", "second"), None, {}, asyncio.get_running_loop()
            )
            assert await asyncio.wait_for(second, 1) == {"ok": True}
        finally:
            manager.stop()
            await asyncio.sleep(0.02)

    asyncio.run(scenario())


def test_stop_retires_queued_lease_but_waits_for_running_backend():
    class Lease:
        def __init__(self):
            self.releases = 0

        def release(self):
            self.releases += 1

    async def scenario():
        started = asyncio.Event()
        finish = asyncio.Event()

        async def forward(batch):
            started.set()
            await finish.wait()
            return {dispatch: {"ok": True} for dispatch in batch}

        manager = DynamicBatchingManager(
            "stop-boundary", forward, max_batch_size=1, max_wait_ms=0,
            loop=asyncio.get_running_loop(),
        )
        running_lease = Lease()
        queued_lease = Lease()
        running = manager.enqueue_request(
            RequestKey("s", "running"), None, {}, asyncio.get_running_loop(),
            input_lease=running_lease,
        )
        await started.wait()
        queued = manager.enqueue_request(
            RequestKey("s", "queued"), None, {}, asyncio.get_running_loop(),
            input_lease=queued_lease,
        )
        close_task = asyncio.create_task(manager.close())
        try:
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(queued, 1)
            assert queued_lease.releases == 1
            assert running_lease.releases == 0
            assert not close_task.done()

            finish.set()
            assert await asyncio.wait_for(running, 1) == {"ok": True}
            assert running_lease.releases == 1
            await asyncio.wait_for(close_task, 1)
        finally:
            finish.set()
            await close_task
            await asyncio.sleep(0.02)

    asyncio.run(scenario())


def test_engine_does_not_finish_activation_before_batched_generator_exhausts():
    async def scenario():
        first_frame = threading.Event()
        release = threading.Event()

        class WorkerRole(RoleImpl):
            async def double(self, batch, _batch_rid):
                yield {
                    key: {"answer": values["request"] * 2}
                    for key, (_meta, values) in batch.items()
                }
                first_frame.set()
                await asyncio.to_thread(release.wait)
                yield {
                    key: {"answer": values["request"] * 3}
                    for key, (_meta, values) in batch.items()
                }

        role = WorkerRole(
            "worker", "", _compiled_plans={"run": _real_plan(dynamic=True)},
            config={"dynamic_batching": {"double": {"max_wait_ms": 1}}},
            _test_mode=True,
        )
        request = RequestKey("batch-delay", "gc")
        handle = await role.start_graph_call(
            "run", request.session_id, {"request": 5}, gc_id=request.gc_id
        )
        try:
            await asyncio.wait_for(asyncio.to_thread(first_frame.wait), 1)
            await asyncio.sleep(0)
            assert handle._handle.results == ()
            assert request in role._engines["run"]._contexts
            release.set()
            results = await asyncio.wait_for(handle.wait(), 1)
            assert results[0].wait_outputs_or == {"answer": [10, 15]}
            assert results[-1].is_system_finish
            assert request not in role._engines["run"]._contexts
        finally:
            release.set()
            role.stop()

    asyncio.run(scenario())


def test_cancelling_one_running_batch_member_does_not_wait_for_or_cancel_peer():
    async def scenario():
        entered = threading.Event()
        release = threading.Event()

        class WorkerRole(RoleImpl):
            async def double(self, batch, _batch_rid):
                entered.set()
                await asyncio.to_thread(release.wait)
                return {
                    key: {"answer": values["request"] * 2}
                    for key, (_meta, values) in batch.items()
                }

        role = WorkerRole(
            "worker", "", _compiled_plans={"run": _real_plan(dynamic=True)},
            config={"dynamic_batching": {"double": {
                "max_batch_size": 2, "max_wait_ms": 100,
            }}},
            _test_mode=True,
        )
        one, two = await asyncio.gather(
            role.start_graph_call("run", "s1", {"request": 1}, gc_id="g1"),
            role.start_graph_call("run", "s2", {"request": 2}, gc_id="g2"),
        )
        try:
            await asyncio.wait_for(asyncio.to_thread(entered.wait), 1)
            cancelled = await asyncio.wait_for(one.cancel("stop one"), 1)
            assert cancelled[-1].error == "stop one"
            assert not two._handle._context._finished.is_set()
            release.set()
            live = await asyncio.wait_for(two.wait(), 1)
            assert live[0].wait_outputs_or == {"answer": 4}
            assert live[-1].is_system_finish
        finally:
            release.set()
            role.stop()

    asyncio.run(scenario())


def test_running_batch_owns_media_after_cancelled_graph_releases_source(tmp_path):
    async def scenario():
        entered = asyncio.Event()
        release = asyncio.Event()
        source = MediaBlobStore(
            owner_boot_id="entry",
            owner_host="127.0.0.1",
            root=tmp_path,
            fetch_port=1,
            start_server=False,
        )
        consumer = MediaBlobStore(
            owner_boot_id="worker",
            owner_host="127.0.0.1",
            root=tmp_path,
            fetch_port=1,
            start_server=False,
        )
        audio = base64.b64encode(b"audio-bytes").decode("ascii")
        scopes = [source.new_scope_id(), source.new_scope_id()]
        staged = [
            source.stage_tree(
                scope,
                {"audio": f"data:audio/wav;base64,{audio}"},
            )
            for scope in scopes
        ]
        localized = [consumer.localize_media_tree(value) for value in staged]

        async def forward(batch):
            entered.set()
            await release.wait()
            return {
                key: {"answer": len(read_media_bytes(values["audio"]))}
                for key, (_meta, values) in batch.items()
            }

        manager = DynamicBatchingManager(
            "media", forward, max_batch_size=2, max_wait_ms=100,
            loop=asyncio.get_running_loop(),
        )
        keys = [RequestKey("s1", "g1"), RequestKey("s2", "g2")]
        submissions = [
            manager.enqueue_request(
                key, None, values, asyncio.get_running_loop(),
                input_lease=lease,
            )
            for key, (values, lease) in zip(keys, localized)
        ]
        try:
            await asyncio.wait_for(entered.wait(), 1)
            manager.cancel_request(keys[0])
            source.release_scope(scopes[0])
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(submissions[0], 1)
            assert consumer.used_bytes == 2 * len(b"audio-bytes")
            release.set()
            assert await asyncio.wait_for(submissions[1], 1) == {
                "answer": len(b"audio-bytes")
            }
            assert consumer.used_bytes == 0
        finally:
            release.set()
            await manager.close()
            source.close()
            consumer.close()

    asyncio.run(scenario())


def test_hunyuan_understand_batches_both_image_encoders():
    plan = compile_graph(GraphParser(str(UNDERSTAND_GRAPH)).structured_graph)
    assert plan.batching_strategy("vision.interface.encode") == "DynamicBatching"
    assert plan.batching_strategy("vae_encoder.interface.encode") == "DynamicBatching"


def test_flux_text_encoder_uses_dynamic_batching():
    plan = compile_graph(GraphParser(str(FLUX_GRAPH)).structured_graph)
    assert (
        plan.batching_strategy("text_encoder.interface.encode_prompt")
        == "DynamicBatching"
    )
