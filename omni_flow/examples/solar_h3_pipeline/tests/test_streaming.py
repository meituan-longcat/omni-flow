from pathlib import Path
from threading import Event
from types import SimpleNamespace
import base64
import io

import numpy as np
import pytest
import torch

from omni_flow.compute_flow.utils.stream_worker import WorkerStream, StreamCancelled
from omni_flow.examples.solar_h3_pipeline.camera import CameraController
from omni_flow.examples.solar_h3_pipeline.contracts import VideoRequest, geometry
from omni_flow.examples.solar_h3_pipeline.decoder import IncrementalVideoDecoder
from omni_flow.examples.solar_h3_pipeline.media import VideoSegmentEncoder


def test_worker_propagates_failure_and_closes_generator():
    closed = Event()
    def work(check):
        try:
            yield 1
            raise ValueError("model failure")
        finally:
            closed.set()
    worker = WorkerStream(work)
    try:
        assert worker.take() == (True, 1)
        with pytest.raises(ValueError, match="model failure"):
            worker.take()
    finally:
        worker.close()
    assert closed.is_set() and not worker.thread.is_alive()


def test_full_queue_cancellation_does_not_deadlock_or_retain_latents():
    second = Event()
    closed = Event()
    def work(check):
        try:
            yield torch.ones(3)
            second.set()
            while True:
                check()
                yield torch.ones(3)
        finally:
            closed.set()
    worker = WorkerStream(work, capacity=1)
    assert second.wait(2)
    worker.close()
    assert closed.is_set() and not worker.thread.is_alive() and worker.queue.empty()


def test_camera_latest_state_freezes_history_and_rejects_stale_commands():
    camera = CameraController(fps=24)
    command = dict(sequence_no=3, move=[0, 0, 1], yaw=0., pitch=0.)
    assert camera.update(command)["accepted"]
    first, sequence = camera.window(0)
    original = first.copy()
    assert sequence == 3 and first[-1, 2, 3] < 0
    assert not camera.update({**command, "sequence_no": 2, "move": [1, 0, 0]})["accepted"]
    camera.update({**command, "sequence_no": 4, "move": [0, 0, 0], "yaw": 1.})
    second, sequence = camera.window(1)
    assert sequence == 4
    np.testing.assert_array_equal(first, original)
    np.testing.assert_allclose(second[:, :3, :3].transpose(0, 2, 1) @ second[:, :3, :3],
                               np.broadcast_to(np.eye(3), (5, 3, 3)), atol=1e-6)
    with pytest.raises(ValueError, match="in order"):
        camera.window(1)


def test_camera_stale_input_stops_motion_and_feedback_wait_is_cancellable():
    camera = CameraController(fps=24, input_timeout=0)
    camera.update(dict(sequence_no=0, move=[1, 0, 0], yaw=0, pitch=0, played_frames=0))
    views, _ = camera.window(0)
    np.testing.assert_array_equal(views[:, :3, 3], np.zeros((5, 3)))
    def cancel():
        raise StreamCancelled("stop")
    with pytest.raises(StreamCancelled):
        camera.wait_for_playback(3, cancel)
    camera.update(dict(sequence_no=1, move=[0, 0, 0], yaw=0, pitch=0, played_frames=100))
    camera.wait_for_playback(3, lambda: None)


class ToyVAE:
    """Temporal kernel with lookahead and nontrivial overlap, no GPU weights."""
    tokens_chunk_size = 5
    temporal_compression_ratio = 4
    token_overlap = 5
    frame_pre_padding = 3
    frame_overlap = 12
    config = SimpleNamespace(token_drop=3, clip_length=17, latents_mean=[.3], latents_std=[1.2])

    def _decode_clip(self, z):
        # A lookahead term makes decoding isolated chunks numerically wrong.
        return z.repeat_interleave(4, dim=2) + z.mean(dim=2, keepdim=True) * .1

    def _blend(self, previous, current, overlap, dim):
        size = min(overlap, previous.shape[2], current.shape[2])
        out = current.clone()
        weights = torch.linspace(0, 1, size).view(1, 1, size, 1, 1)
        out[:, :, :size] = previous[:, :, -size:] * (1 - weights) + current[:, :, :size] * weights
        return out


@pytest.mark.parametrize("length", [7, 8, 9, 10, 11, 12, 47, 100, 297])
@pytest.mark.parametrize("chunk_size", [1, 5, 9])
def test_incremental_decode_is_independent_of_input_chunking(length, chunk_size):
    z = torch.randn(1, 1, length, 2, 2, generator=torch.Generator().manual_seed(23))
    vae = ToyVAE()
    baseline = IncrementalVideoDecoder(vae, total_latents=length, device="cpu")
    expected = torch.cat(list(baseline.push(z, final=True)), dim=2)
    decoder = IncrementalVideoDecoder(vae, total_latents=length, device="cpu")
    output, early = [], False
    for start in range(0, length, chunk_size):
        stop = min(start + chunk_size, length)
        chunks = list(decoder.push(z[:, :, start:stop], final=stop == length))
        early |= bool(chunks) and stop < length
        output.extend(chunks)
        if not decoder.closed:
            assert decoder.buffer.shape[2] < vae.tokens_chunk_size + vae.token_overlap
    torch.testing.assert_close(torch.cat(output, dim=2), expected, rtol=0, atol=0)
    assert decoder.closed and decoder.buffer is None and decoder.overlap is None
    if length >= 47:
        assert early, "must decode before the final latent arrives"


def test_sampler_is_deterministic_and_commits_each_chunk(monkeypatch):
    from omni_flow.examples.solar_h3_pipeline import sampler
    calls, caches = [], []
    def forward(student, inputs, noisy, timestep, chunk, cache, commit=False):
        history = cache.history(0, chunk)
        calls.append((chunk, commit))
        if commit:
            cache.commit(0, chunk, noisy, noisy)
            caches.append(cache)
        return noisy * .3 + timestep * .1 + len(history) * .01
    monkeypatch.setattr(sampler, "_student_forward", forward)
    noise = torch.randn(1, 1, 40, 2, 2, generator=torch.Generator().manual_seed(9))
    inputs = SimpleNamespace(sp_enabled=False, camera_viewmats=torch.zeros(1, 41, 4, 4),
                             camera_K=torch.zeros(1, 41, 3, 3))
    reference = list(sampler.sample_chunks(None, inputs, noise,
                     generator=torch.Generator().manual_seed(42)))
    calls.clear()
    actual = list(sampler.sample_chunks(None, inputs, noise,
                  generator=torch.Generator().manual_seed(42)))
    torch.testing.assert_close(torch.cat([row[1] for row in actual], dim=2),
                               torch.cat([row[1] for row in reference], dim=2), rtol=0, atol=0)
    assert len(calls) == 40 and sum(commit for _, commit in calls) == 8
    assert all(not cache.layers for cache in caches)


def test_sampler_cancellation_clears_kv(monkeypatch):
    from omni_flow.examples.solar_h3_pipeline import sampler
    caches = []
    def forward(student, inputs, noisy, timestep, chunk, cache, commit=False):
        if commit:
            cache.commit(0, chunk, noisy, noisy)
            caches.append(cache)
        return noisy
    monkeypatch.setattr(sampler, "_student_forward", forward)
    inputs = SimpleNamespace(sp_enabled=False, camera_viewmats=torch.zeros(1, 11, 4, 4),
                             camera_K=torch.zeros(1, 11, 3, 3))
    stream = sampler.sample_chunks(None, inputs, torch.zeros(1, 1, 10, 1, 1),
                                   generator=torch.Generator().manual_seed(0))
    next(stream)
    assert caches[0].layers
    stream.close()
    assert not caches[0].layers


def test_runtime_has_no_solarwm_source_dependency():
    package = Path(__file__).resolve().parents[1]
    for path in package.glob("*.py"):
        source = path.read_text()
        assert "import solarwm" not in source
        assert "from solarwm" not in source
    launcher = (package / "start.sh").read_text()
    assert "SOLARWM_ROOT" not in launcher
    assert "SolarWM/src" not in launcher


def test_h264_fragments_decode_with_exact_frame_count_and_fps():
    av = pytest.importorskip("av")
    encoder = VideoSegmentEncoder(23.976)
    event = encoder.encode(torch.zeros(1, 3, 17, 32, 48))
    raw = base64.b64decode(event["data"])
    assert b"moof" in raw and b"mdat" in raw and event["mime_type"].startswith('video/mp4; codecs="avc1.')
    with av.open(io.BytesIO(raw)) as container:
        frames = list(container.decode(video=0))
        assert len(frames) == 17 and frames[0].width == 48
        assert float(container.streams.video[0].average_rate) == pytest.approx(23.976)
        assert frames[0].key_frame


def test_admission_rejects_bad_geometry_and_ambiguous_camera(tmp_path):
    image = tmp_path / "image.png"
    image.touch()
    raw = dict(prompt="scene", image=str(image), interactive=True, generation_id="g")
    assert VideoRequest.parse(raw).num_frames == 158
    for patch in ({"fps": float("nan")}, {"num_frames": True}, {"num_frames": 21}, {"seed": -1}, {"num_frames": 10000}):
        with pytest.raises(ValueError):
            VideoRequest.parse({**raw, **patch})
    for frames in [22, 158, 960, 9600]:
        decode, rollout, decoded = geometry(frames)
        assert rollout % 5 == 0 and decode <= rollout and decoded >= frames
