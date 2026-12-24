"""Native replacements for assertions tied to a Python scheduler method.

The source test patches ``_release_request_resources_async`` before Python
publishes its retry. Rust publishes that retry atomically under the native
ledger lock. This test blocks the real MM retry instead, verifies two admission
observers, and cancels one observer while the physical owner remains active.
"""
import asyncio
import threading


def native_session_retry_barrier(role_factory, memory_type, request_type, gate_type):
    async def run():
        retry_entered = asyncio.Event()
        retry_allowed = asyncio.Event()
        class Memory(memory_type):
            def __init__(self):
                super().__init__()
                self.calls = 0
            async def release_tmp_cache_async(self, gc_id, session_id):
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError('MM release failed before concurrent admission')
                retry_entered.set()
                assert await asyncio.wait_for(retry_allowed.wait(), 2), 'test did not release the physical retry'
                await super().release_tmp_cache_async(gc_id, session_id)
        memory = Memory()
        role = role_factory(memory)
        request = request_type('atomic-retry-session', 'previous')
        try:
            await role._release_idle_request_resources_async(gate_type(request))
        except RuntimeError as error:
            assert 'concurrent admission' in str(error)
        else:
            raise AssertionError('first physical release should fail')
        first = asyncio.create_task(role._await_session_request_resource_release_flights(request.session_id))
        assert await asyncio.wait_for(retry_entered.wait(), 1)
        second = asyncio.create_task(role._await_session_request_resource_release_flights(request.session_id))
        try:
            await asyncio.sleep(0.01)
            assert not first.done() and not second.done()
            assert memory.calls == 2 and memory.releases == []
            assert request in role._physical_resource_release_flights
            first.cancel()
            try:
                await first
            except asyncio.CancelledError:
                pass
            else:
                raise AssertionError('cancelled admission observer completed normally')
            assert not second.done()
            assert request in role._physical_resource_release_flights
        finally:
            retry_allowed.set()
        await asyncio.wait_for(second, 1)
        assert memory.calls == 2
        assert memory.releases == [(request.gc_id, request.session_id)]
        assert not role._request_resource_release_flights
        assert not role._physical_resource_release_flights
    asyncio.run(asyncio.wait_for(run(), 4))


def native_role_control_soak(RoleImpl, real_plan):
    """Observe actual native controls and context views with cyclic GC disabled."""
    import gc
    import weakref
    class Worker(RoleImpl):
        async def double(self, meta, inputs):
            return {'answer': inputs['request'] * 2}
    async def run():
        role = Worker('worker', '', _compiled_plans={'run': real_plan()}, _test_mode=True)
        contexts = []
        try:
            for index in range(128):
                handle = await role.start_graph_call('run', 'session', {'request': index}, gc_id=str(index))
                contexts.append(weakref.ref(handle._handle._context))
                async for result in handle:
                    result.release()
                # Receiving SYSTEM_FINISH is not the physical cleanup fence.
                await handle._drain_internal()
                assert role._active_cancel_interfaces.control_count == 0
                assert all(engine.context_count == 0 for engine in role._engines.values())
                del handle, result
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert all(reference() is None for reference in contexts)
        finally:
            await role.stop_async()
    enabled = gc.isenabled()
    gc.disable()
    try:
        asyncio.run(run())
    finally:
        if enabled: gc.enable()
