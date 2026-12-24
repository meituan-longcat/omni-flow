"""Current callback context adapter; native fanout is tested in task.rs.

The removed invoke_parallel_async API no longer owns framework batches.
Bounds, input-order results, dropped-observer ownership and panic sibling drain
are exercised by task::fanout_tests against the Rust owner itself. These tests
cover the Python callback adapter that remains part of the dispatch boundary.
"""
import asyncio
import contextvars

from omni_flow.utils.native_runtime.calls import invoke_on_loop_in_context


def test_concurrent_callbacks_keep_independent_captured_contexts():
    marker = contextvars.ContextVar("callback-marker", default=-1)

    async def check():
        entered = 0
        gate = asyncio.Event()

        async def callback(value):
            nonlocal entered
            assert marker.get() == value
            marker.set(value + 10)
            entered += 1
            if entered == 4:
                gate.set()
            await gate.wait()
            await asyncio.sleep(0)
            assert marker.get() == value + 10
            return value

        tasks = []
        for value in range(4):
            context = contextvars.copy_context()
            context.run(marker.set, value)
            tasks.append(invoke_on_loop_in_context(context, callback, (value,)))
        assert await asyncio.gather(*tasks) == [0, 1, 2, 3]
        assert marker.get() == -1

    asyncio.run(asyncio.wait_for(check(), 5))


def test_callback_preserves_existing_future_ownership():
    async def check():
        future = asyncio.get_running_loop().create_future()
        observed = invoke_on_loop_in_context(contextvars.copy_context(), lambda: future)
        assert observed is future
        future.set_result("original completion")
        assert await observed == "original completion"

    asyncio.run(check())


def test_callback_respects_installed_task_factory():
    async def check():
        loop = asyncio.get_running_loop()
        original = loop.get_task_factory()
        contexts = []

        def factory(loop, coroutine, *, context=None):
            contexts.append(context)
            return asyncio.Task(coroutine, loop=loop, context=context)

        async def callback():
            await asyncio.sleep(0)
            return 7

        context = contextvars.copy_context()
        loop.set_task_factory(factory)
        try:
            assert await invoke_on_loop_in_context(context, callback) == 7
            assert contexts == [context]
        finally:
            loop.set_task_factory(original)

    asyncio.run(check())


def test_callback_can_reenter_same_owner_loop_with_child_context():
    marker = contextvars.ContextVar("nested-callback", default="outside")

    async def check():
        async def inner():
            assert marker.get() == "outer"
            marker.set("inner")
            await asyncio.sleep(0)
            return marker.get()

        async def outer():
            marker.set("outer")
            result = await invoke_on_loop_in_context(contextvars.copy_context(), inner)
            assert marker.get() == "outer"
            return result

        assert await invoke_on_loop_in_context(contextvars.copy_context(), outer) == "inner"
        assert marker.get() == "outside"

    asyncio.run(asyncio.wait_for(check(), 5))
