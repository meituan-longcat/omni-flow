"""Exercise real Role handlers and tensor contracts with a tiny model/codec."""

import asyncio
import json
from threading import RLock
from time import time_ns
from types import SimpleNamespace

import pytest
import torch

from omni_flow.examples.solar_h3_pipeline import roles
from omni_flow.compute_flow.utils.stream_worker import StreamCancelled
from omni_flow.compute_flow.utils.chunk_credits import ChunkCredits
from omni_flow.deploy.webui.video_api import VideoEventValidator


class Memory:
    def get_real_tensor(self, values, **kwargs): return values
    def create_output(self, name, *, shape, dtype, **kwargs): return torch.empty(shape, dtype=dtype)
    def wrap_output_for_return(self, values): return values
    # In-memory fixture implementing the async MM contract; no IO is performed.
    async def get_real_tensor_async(self, values, **kwargs): return values
    async def create_output_async(self, name, *, shape, dtype, **kwargs): return torch.empty(shape, dtype=dtype)
    async def wrap_output_for_return_async(self, values): return values


class VAE:
    tokens_chunk_size = token_overlap = 5
    temporal_compression_ratio = 4
    frame_pre_padding = 3
    frame_overlap = 12
    config = SimpleNamespace(token_drop=3, clip_length=17, latents_mean=[0.], latents_std=[1.])
    def _decode_clip(self, z): return z[:, :3, :, :8, :8].repeat_interleave(4, 2)
    def _blend(self, old, new, overlap, dim): return new


def make_role(cls):
    role = object.__new__(cls)
    role.memory_manager = Memory()
    async def call_forward(callback, *args):
        from omni_flow.control_flow import native
        from omni_flow.utils.native_runtime.calls import invoke_business
        return await invoke_business(native(), callback, args)
    role._call_forward = call_forward
    role._initialize_streaming()
    return role


def condition(frames=22, interactive=True):
    from omni_flow.examples.solar_h3_pipeline.contracts import geometry
    count = geometry(frames)[1]
    request = dict(prompt="scene", image="unused", camera="", condition_path="", seed=42,
                   num_frames=frames, fps=24., interactive=interactive, generation_id="g")
    return dict(prompt_embeds=torch.ones(1, 2, 5120), text_token_tags=torch.zeros(2, dtype=torch.long),
                anchor_latents=torch.zeros(1, 24, 1, 48, 84), viewmats=torch.eye(4).repeat(count, 1, 1),
                camera_K=torch.eye(3).repeat(count, 1, 1),
                stream_request=json.dumps(dict(request=request, started_ns=time_ns())))


@pytest.fixture
def model(monkeypatch):
    generated = []
    monkeypatch.setattr(torch.cuda, "set_device", lambda *_: None)
    monkeypatch.setattr(roles, "build_inputs", lambda *a, **kw: (None, None, None))
    def sample(*args, check, camera, **kwargs):
        for index in range(100):
            check()
            sequence = camera.window(index)[1] if camera else -1
            generated.append(index)
            yield index, torch.zeros(1, 24, 5, 48, 84), sequence
    monkeypatch.setattr(roles, "sample_chunks", sample)
    diffusion = make_role(roles.SolarH3DiffusionRole)
    diffusion.runtime = SimpleNamespace(device="cpu", model=None, silence=None, weights_id="test")
    diffusion.max_inflight, diffusion.active = 2, {}
    decoder = make_role(roles.SolarH3DecoderRole)
    decoder.vae, decoder.device = VAE(), "cpu"
    decoder.sessions, decoder.leased, decoder.session_lock = {}, set(), RLock()
    decoder.max_sessions, decoder.session_ttl = 8, 1800
    mux = make_role(roles.SolarH3MuxRole)
    return diffusion, decoder, mux, generated


def test_separate_roles_stream_pixels_acknowledge_and_accept_live_control(model):
    diffusion, decoder, mux, generated = model
    meta = SimpleNamespace(session_id="session", gc_id="request")
    events, acks = [], []
    async def run():
        async for latent_frame in diffusion.generate(meta, condition()):
            if "video_started" in latent_frame:
                events.append(json.loads(latent_frame["video_started"]))
                # A separate transport session avoids cancelling the generation.
                control_meta = SimpleNamespace(session_id="camera-session", gc_id="camera-request")
                result = [frame async for frame in diffusion.update_camera(control_meta, {"camera_command": {
                    "generation_id": "g", "sequence_no": 8, "move": [0, 0, 1], "yaw": 0, "pitch": 0}})]
                assert json.loads(result[0]["camera_ack"])["accepted"]
                continue
            async for pixels in decoder.decode(meta, latent_frame):
                assert pixels["video_frames"].dtype == torch.uint8
                async for output in mux.mux(meta, pixels):
                    if "video_event" in output:
                        events.append(json.loads(output["video_event"]))
                    if "decoder_ack" in output:
                        acks.extend([ack async for ack in diffusion.acknowledge(meta, output)])
    asyncio.run(asyncio.wait_for(run(), timeout=15))
    validator = VideoEventValidator("g")
    for event in events:
        validator.accept(event)
    assert validator.completed and validator.frames == 22
    assert len(generated) == len(acks) == 2
    assert any(event.get("control_sequence") == 8 for event in events)
    assert not diffusion.active and not decoder.sessions


def test_diffusion_cancellation_while_waiting_for_downstream_credit(model):
    diffusion, _, _, generated = model
    meta = SimpleNamespace(session_id="session", gc_id="request")
    async def run():
        iterator = diffusion.generate(meta, condition(158, interactive=False))
        assert "video_started" in await anext(iterator)
        assert "latent_chunk" in await anext(iterator)
        assert "latent_chunk" in await anext(iterator)
        pending = asyncio.create_task(anext(iterator))
        await asyncio.sleep(.1)
        assert generated == [0, 1], "DiT must not outrun the cross-role credit window"
        await diffusion.cancel_generate("session", "request")
        with pytest.raises(StreamCancelled):
            await asyncio.wait_for(pending, timeout=3)
        await iterator.aclose()
    asyncio.run(run())
    assert not diffusion.active


def test_idle_decoder_state_is_released_between_chunks(model):
    _, decoder, _, _ = model
    meta = SimpleNamespace(session_id="session", gc_id="request")
    metadata = json.loads(condition()["stream_request"])
    metadata.update(chunk_index=0, control_sequence=-1, weights_id="test")
    async def first():
        return [out async for out in decoder.decode(meta, {
            "latent_chunk": torch.zeros(1, 24, 5, 48, 84), "latent_metadata": json.dumps(metadata)})]
    asyncio.run(first())
    assert len(decoder.sessions) == 1
    session = next(iter(decoder.sessions.values()))
    asyncio.run(decoder.cancel_decode("session", "request"))
    assert not decoder.sessions and session.decoder.closed


def test_credit_window_rejects_forged_or_reordered_ack_and_accepts_duplicates():
    credit = ChunkCredits(2)
    credit.acquire(0, lambda: None)
    credit.acquire(1, lambda: None)
    with pytest.raises(ValueError, match="skipped"):
        credit.acknowledge(1)
    with pytest.raises(ValueError, match="outside"):
        credit.acknowledge(2)
    assert credit.acknowledge(0)
    assert not credit.acknowledge(0)
    assert credit.acknowledge(1)
    credit.drain(lambda: None)


def test_control_callback_awaits_native_graph_io_without_sync_replay():
    class NativeMemory:
        def native_async_method(self, name):
            return getattr(self, name + '_async')
        def get_real_tensor(self, values, **kwargs):
            raise AssertionError('synchronous input wait must not run')
        def wrap_output_for_return(self, values):
            raise AssertionError('synchronous output wait must not run')
        async def get_real_tensor_async(self, values, **kwargs):
            entered.set()
            await release.wait()
            return values
        async def wrap_output_for_return_async(self, values):
            await asyncio.sleep(0)
            return values

    role = object.__new__(roles.SolarH3DiffusionRole)
    role.memory_manager = NativeMemory()
    role.active = {'generation': (SimpleNamespace(update=lambda command: {'accepted': True}), None)}
    entered = release = None
    async def run():
        nonlocal entered, release
        entered, release = asyncio.Event(), asyncio.Event()
        stream = role.update_camera(
            SimpleNamespace(session_id='s', gc_id='g'),
            {'camera_command': {'generation_id': 'generation'}})
        task = asyncio.create_task(anext(stream))
        await asyncio.wait_for(entered.wait(), 2)
        assert not task.done()
        release.set()
        assert json.loads((await task)['camera_ack']) == {'accepted': True}
        await stream.aclose()
    asyncio.run(run())
