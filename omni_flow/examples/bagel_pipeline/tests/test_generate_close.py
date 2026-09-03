import asyncio
from contextlib import suppress
from types import SimpleNamespace

from omni_flow.compute_flow.llm.sglang_backend import SglangBackend
from omni_flow.examples.bagel_pipeline.role_impl.bagel_llm import BagelLlmBackend


class _MemoryManager:
    @staticmethod
    def get_real_tensor(value, *, flatten=False):
        del flatten
        return value


def test_subclass_aclose_waits_for_base_generate_finally(monkeypatch):
    async def scenario():
        close_started = asyncio.Event()
        allow_close = asyncio.Event()
        close_finished = asyncio.Event()

        async def base_generate(self, meta, input_params):
            del self, meta, input_params
            try:
                yield {"value": 1}
            finally:
                close_started.set()
                await allow_close.wait()
                close_finished.set()

        monkeypatch.setattr(SglangBackend, "generate", base_generate)
        backend = object.__new__(BagelLlmBackend)
        backend.memory_manager = _MemoryManager()
        iterator = backend.generate(
            SimpleNamespace(gc_id="rid"), {"only_prefill": False}
        )

        assert await iterator.__anext__() == {"value": 1}
        outer_close = asyncio.create_task(iterator.aclose())
        await asyncio.wait_for(close_started.wait(), timeout=1)

        # A second cancellation must not let the subclass close waiter finish
        # before the base generator's resource-owning finally block does.
        outer_close.cancel()
        await asyncio.sleep(0)
        assert not outer_close.done()
        assert not close_finished.is_set()

        allow_close.set()
        with suppress(asyncio.CancelledError):
            await outer_close
        assert close_finished.is_set()

    asyncio.run(scenario())
