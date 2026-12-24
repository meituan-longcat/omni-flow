"""Physical resource ownership outlives accepted work's result waiters."""

from __future__ import annotations

import asyncio
import threading
from unittest.mock import patch

import pytest

from omni_flow.control_flow.protocol import RequestKey
from omni_flow.control_flow.roles import RoleImpl
from omni_flow.control_flow.roles.role import _RequestResourceReleaseGate
from omni_flow.control_flow.tests.test_roles_facade import _real_plan


class _PoolMemory:
    """Observable pool ownership, including late batch-output reassignment."""

    def __init__(self):
        self.events = []
        self.released = set()

    async def session_global_params_lifecycle_async(self, **kwargs):
        return True

    async def release_tmp_cache_async(self, gc_id, session_id):
        key = RequestKey(session_id, gc_id)
        self.events.append(("release", key))
        self.released.add(key)

    async def reassign_tmp_cache_refs_async(self, batch_rid, member_requests):
        for request in member_requests:
            self.events.append(("reassign", request))
            # Models output refs freshly registered by backend finally.
            self.released.discard(request)

    def get_real_tensor(self, value):
        return value

    def global_params_final_handle(self):
        return None


def _resource_role(memory):
    role = RoleImpl(
        "worker", "", _compiled_plans={"run": _real_plan()},
        memory_manager=memory, _test_mode=True,
    )
    # Private resource calls bypass graph admission, which normally binds the
    # native lifecycle to the business loop before scheduling physical cleanup.
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        pass  # Synchronous callers bind through role.start().
    else:
        role._ensure_native_lifecycle()
    return role


def test_resource_hold_defers_physical_idle_release_and_is_idempotent():
    async def scenario():
        memory = _PoolMemory()
        role = _resource_role(memory)
        request = RequestKey("resource-hold", "idle")
        release_task = None
        hold = None
        try:
            hold = role._acquire_request_resource_hold(request)
            release_task = asyncio.create_task(role._release_idle_request_resources_async(_RequestResourceReleaseGate(request)))
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(asyncio.shield(release_task), 0.05)
            assert memory.events == []
            hold.release()
            hold.release()
            await asyncio.wait_for(release_task, 1)
            assert memory.events == [("release", request)]
        finally:
            if hold is not None:
                hold.release()
            if release_task is not None:
                await asyncio.wait_for(release_task, 1)
            role.stop()

    asyncio.run(scenario())


def test_cancelled_release_waiter_cannot_drop_other_resource_holder():
    async def scenario():
        memory = _PoolMemory()
        role = _resource_role(memory)
        request = RequestKey("resource-hold", "two-consumers")
        holds = []
        waiter = None
        try:
            holds = [role._acquire_request_resource_hold(request) for _ in range(2)]
            waiter = asyncio.create_task(role._release_idle_request_resources_async(_RequestResourceReleaseGate(request)))
            await asyncio.sleep(0)
            waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiter
            # Cancelling one consumer must not release its peer's resources.
            holds[0].release()
            assert memory.events == []
            waiter = asyncio.create_task(role._release_idle_request_resources_async(_RequestResourceReleaseGate(request)))
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(asyncio.shield(waiter), 0.05)
            holds[1].release()
            await asyncio.wait_for(waiter, 1)
            assert memory.events == [("release", request)]
        finally:
            for hold in holds:
                hold.release()
            if waiter is not None and not waiter.cancelled():
                await asyncio.wait_for(waiter, 1)
            role.stop()

    asyncio.run(scenario())


def test_running_batch_holds_request_pool_through_cancel_and_output_reassignment():
    async def scenario():
        started = threading.Event()
        finish_backend = threading.Event()
        memory = _PoolMemory()

        class Worker(RoleImpl):
            async def double(self, batch, _batch_rid):
                started.set()
                await asyncio.to_thread(finish_backend.wait)
                # Model delayed pooled-tensor reads, not media ownership.
                for meta, _ in batch.values():
                    assert meta.request_key not in memory.released
                    memory.events.append(("backend_read", meta.request_key))
                return {
                    dispatch: {"answer": values["request"] * 2}
                    for dispatch, (_meta, values) in batch.items()
                }

        role = Worker(
            "worker", "", _compiled_plans={"run": _real_plan(dynamic=True)},
            memory_manager=memory, _test_mode=True,
            config={"dynamic_batching": {"double": {
                "max_batch_size": 2, "max_wait_ms": 100,
            }}},
        )
        cancelled_request = RequestKey("batch-resource-one", "g1")
        peer_request = RequestKey("batch-resource-two", "g2")
        try:
            one, two = await asyncio.gather(
                role.start_graph_call("run", cancelled_request.session_id, {"request": 1}, gc_id="g1"),
                role.start_graph_call("run", peer_request.session_id, {"request": 2}, gc_id="g2"),
            )
            assert await asyncio.wait_for(asyncio.to_thread(started.wait, 1), 1.5)
            cancelled = await asyncio.wait_for(one.cancel("stop one"), 1)
            assert cancelled[-1].error == "stop one"
            assert cancelled_request not in memory.released
            assert peer_request not in memory.released
            drain_waiter = asyncio.create_task(one.drain())
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(asyncio.shield(drain_waiter), 0.05)
            drain_waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await drain_waiter
            assert cancelled_request not in memory.released
            finish_backend.set()
            peer_results = await asyncio.wait_for(two.wait(), 1)
            assert peer_results[0].wait_outputs_or == {"answer": 4}
            # Cleanup must include output refs reassigned by backend finally.
            await asyncio.wait_for(one.drain(), 1)
            events = [name for name, key in memory.events if key == cancelled_request]
            assert events == ["backend_read", "reassign", "release"]
            assert cancelled_request in memory.released
        finally:
            finish_backend.set()
            role.stop()

    asyncio.run(scenario())


def test_role_materialization_failure_is_fail_closed_and_uses_managed_cleanup():
    from omni_flow.control_flow.tests.test_roles_facade import _data_event, _metadata_role
    from omni_flow.data_flow.client.types import TensorMeta

    class Memory(_PoolMemory):
        def __init__(self):
            super().__init__()
            self.copy_flags = []

        def copy_output_to_input(
            self, gc_id, session_id, payload, target_residencies=None,
            managed_cleanup=False,
        ):
            self.copy_flags.append(managed_cleanup)
            if not managed_cleanup:
                self.release_tmp_cache(gc_id, session_id)
            raise RuntimeError("receiver could not acquire tensor")

    async def scenario():
        memory = Memory()
        role = _metadata_role(memory_manager=memory)
        event = _data_event({"tensor": [TensorMeta(
            [4], "float32", "cpu", source={"name": "fixture", "endpoint": "local", "epoch": 1},
        )]})
        hold = role._acquire_request_resource_hold(event.request)
        try:
            with pytest.raises(RuntimeError, match="input resource acquisition failed"):
                await role._copy_inbound_tensor_meta(event)
            assert memory.copy_flags == [True]
            assert memory.events == []
            assert event.request not in memory.released
        finally:
            hold.release()
            await role._release_idle_request_resources_async(_RequestResourceReleaseGate(event.request))
            role.stop()

    asyncio.run(scenario())




def test_distinct_release_gates_share_one_physical_release_after_last_hold():
    from omni_flow.control_flow.roles.role import _RequestResourceReleaseGate

    async def scenario():
        memory = _PoolMemory()
        role = _resource_role(memory)
        request = RequestKey("resource-hold", "two-release-gates")
        hold = role._acquire_request_resource_hold(request)
        waiters = []
        try:
            waiters = [asyncio.create_task(role._release_idle_request_resources_async(
                _RequestResourceReleaseGate(request),
            )) for _ in range(2)]
            await asyncio.sleep(0)
            assert memory.events == []
            assert all(not task.done() for task in waiters)
            hold.release()
            await asyncio.wait_for(asyncio.gather(*waiters), 1)
            assert memory.events == [("release", request)]
        finally:
            hold.release()
            if waiters:
                await asyncio.gather(*waiters, return_exceptions=True)
            role.stop()

    asyncio.run(scenario())


def test_quarantined_resource_release_fails_without_freeing_pool():
    async def scenario():
        memory = _PoolMemory()
        role = _resource_role(memory)
        request = RequestKey("resource-hold", "uncertain-ownership")
        try:
            role._quarantine_request_resources(request, "receiver ownership uncertain")
            with pytest.raises(RuntimeError, match="quarantined"):
                await role._release_idle_request_resources_async(_RequestResourceReleaseGate(request))
            assert memory.events == []
        finally:
            role.stop()

    asyncio.run(scenario())
