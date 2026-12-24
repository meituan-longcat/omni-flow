import asyncio
from types import SimpleNamespace

import pytest
import torch

from omni_flow.examples.hunyuan_image3_pipeline.role_impl import hunyuan_image3_diffusion as diffusion


@pytest.mark.asyncio
@pytest.mark.parametrize("failed", [False, True])
async def test_prefix_history_awaits_release_on_success_and_failure(monkeypatch, failed):
    role = object.__new__(diffusion.HunyuanImage3DiffusionBackend)
    role.memory_manager = object()
    generation = SimpleNamespace(digest="generation", request_key=SimpleNamespace(session_id="session"))
    releasing = asyncio.Event()
    finish = asyncio.Event()

    async def history(manager, session_id, owner, *, end_len):
        assert manager is role.memory_manager
        assert (session_id, owner, end_len) == ("session", "diffusion-v2-history/generation", 2)
        if failed:
            raise RuntimeError("history failed")
        return {diffusion.SEQUENCE_INPUT_HASH_IDS_KEY: torch.tensor([4, 5])}

    async def release(owner, session_id):
        assert (owner, session_id) == ("diffusion-v2-history/generation", "session")
        releasing.set()
        await finish.wait()

    monkeypatch.setattr(diffusion, "history_views_async", history)
    monkeypatch.setattr(diffusion, "sequence_io", lambda manager: SimpleNamespace(release_async=release))
    pending = asyncio.create_task(role._read_prefix_hashes(generation, 2))
    await releasing.wait()
    assert not pending.done()
    finish.set()
    if failed:
        with pytest.raises(RuntimeError, match="history failed"):
            await pending
    else:
        assert await pending == (4, 5)
