from __future__ import annotations

import base64
import io
from unittest.mock import patch

import pytest
from PIL import Image

from omni_flow.compute_flow.encoder.vision_encoder.video_io import load_video_frames
from omni_flow.compute_flow.encoder.vision_encoder.video_io import (
    _uniform_sample_indices,
)
from omni_flow.data_flow.client.media import MediaBlobStore
from omni_flow.data_flow.tests.python.native_fixture import native_media_factory


def _video_bytes(*, frame_count: int = 2, rate: int = 2) -> bytes:
    av = pytest.importorskip("av")
    np = pytest.importorskip("numpy")
    output = io.BytesIO()
    with av.open(output, mode="w", format="mp4") as container:
        stream = container.add_stream("mpeg4", rate=rate)
        stream.width = 16
        stream.height = 12
        stream.pix_fmt = "yuv420p"
        for index in range(frame_count):
            value = 30 + index % 2 * 150
            pixels = np.full((12, 16, 3), value, dtype=np.uint8)
            for packet in stream.encode(
                av.VideoFrame.from_ndarray(pixels, format="rgb24")
            ):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return output.getvalue()


def _data_uri(raw: bytes) -> str:
    encoded = base64.b64encode(raw).decode("ascii")
    return f"data:video/mp4;base64,{encoded}"


def test_load_video_frames_decodes_bytes_data_uri_and_local_files(tmp_path):
    raw = _video_bytes()
    path = tmp_path / "motion clip.mp4"
    path.write_bytes(raw)

    payloads = (raw, _data_uri(raw), str(path), path.as_uri())
    for payload in payloads:
        frames = load_video_frames(payload)
        assert len(frames) == 2
        assert all(frame.size == (16, 12) for frame in frames)


def test_load_video_frames_accepts_mappings_and_existing_frames():
    frames = [Image.new("RGB", (3, 2)), Image.new("RGB", (3, 2))]
    assert load_video_frames(frames) == frames
    assert load_video_frames((frames[0],)) == [frames[0]]
    assert load_video_frames({"video": frames}) == frames
    assert load_video_frames({"video_url": {"url": frames}}) == frames
    assert load_video_frames({"video_url": {"path": frames}}) == frames


def test_load_video_frames_applies_fps_and_uniform_frame_cap(tmp_path):
    raw = _video_bytes(frame_count=100, rate=10)
    path = tmp_path / "long.mp4"
    path.write_bytes(raw)

    # 10 seconds at 2 fps produces exactly the 20-frame cap.
    sampled = load_video_frames(str(path), fps=2.0, max_frames=20)
    assert len(sampled) == 20

    # An already-decoded list has no source-fps metadata, but the hard cap
    # must still be applied uniformly before it reaches a video processor.
    bounded = load_video_frames(sampled * 3, max_frames=20)
    assert len(bounded) == 20

    # The hard cap wins when it is smaller than the model frame factor.
    assert len(load_video_frames(sampled, max_frames=1, frame_factor=2)) == 1


def test_uniform_sampling_preserves_both_temporal_endpoints():
    indexes = _uniform_sample_indices(
        100,
        source_fps=10.0,
        target_fps=2.0,
        max_frames=20,
        min_frames=4,
        frame_factor=2,
    )
    assert indexes[0] == 0
    assert indexes[-1] == 99
    assert indexes == sorted(set(indexes))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"fps": 0.0}, "fps must be positive"),
        ({"max_frames": 0}, "max_frames must be positive"),
        ({"min_frames": 0}, "min_frames must be positive"),
    ],
)
def test_load_video_frames_rejects_invalid_sampling_bounds(kwargs, message):
    frames = [Image.new("RGB", (3, 2)), Image.new("RGB", (3, 2))]
    with pytest.raises(ValueError, match=message):
        load_video_frames(frames, **kwargs)


def test_load_video_frames_downloads_http_video():
    raw = _video_bytes()

    class _Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            self.close()

    with patch(
        "omni_flow.compute_flow.encoder.vision_encoder.video_io.urllib.request.urlopen",
        return_value=_Response(raw),
    ) as urlopen:
        frames = load_video_frames("https://media.example.test/clip.mp4")

    assert len(frames) == 2
    urlopen.assert_called_once_with("https://media.example.test/clip.mp4", timeout=30)


def test_load_video_frames_resolves_omniflow_media_uri(tmp_path, monkeypatch, native_media_factory):
    import asyncio
    raw = _video_bytes()
    manager = native_media_factory()
    manager.begin_request("video-test", "video-session")
    store = MediaBlobStore(
        memory_manager=manager,
        capacity_bytes=1024 * 1024,
    )
    scope = store.new_scope_id("video-test", "video-session")
    lease = None
    try:
        uri = store.put_data_uri(scope, _data_uri(raw), media_id="video-decoder-fixture")
        localized, lease = store.localize_media_tree(uri, request="video-test", session_id="video-session")
        with pytest.raises(ValueError, match="native request materialization"):
            load_video_frames(localized)
        payload = asyncio.run(store.materialize_encoder_payload_async(
            localized, request="video-test", session_id="video-session"))
        frames = load_video_frames(payload)
        assert len(frames) == 2
        assert all(frame.size == (16, 12) for frame in frames)
    finally:
        if lease is not None:
            lease.release()
        store.release_scope(scope)
        store.close()
        manager.finish_request("video-test", "video-session")


@pytest.mark.parametrize(
    ("payload", "error", "message"),
    [
        ({}, ValueError, "no supported source field"),
        ([], ValueError, "frame list is empty"),
        (b"", ValueError, "payload is empty"),
        ("", ValueError, "payload is empty"),
        ("data:video/mp4,AAAA", ValueError, "must use base64"),
        ("data:image/png;base64,AAAA", ValueError, "video MIME type"),
        ("data:video/mp4;base64,not-valid!!", ValueError, "invalid base64"),
        ("file://remote.example/video.mp4", ValueError, "local host"),
        (object(), TypeError, "unsupported video payload type"),
    ],
)
def test_load_video_frames_rejects_invalid_inputs(payload, error, message):
    with pytest.raises(error, match=message):
        load_video_frames(payload)


def test_load_video_frames_rejects_missing_local_file(tmp_path):
    missing = tmp_path / "missing.mp4"
    with pytest.raises(FileNotFoundError, match="video file not found"):
        load_video_frames(missing.as_uri())


import av
import numpy as np
import pytest

from ..video_io import SGLangQwenVideoPreprocessor


@pytest.fixture
def video_file(tmp_path):
    path = tmp_path / 'frames.mp4'
    with av.open(str(path), mode='w') as output:
        stream = output.add_stream('mpeg4', rate=8)
        stream.width, stream.height = 56, 56
        stream.pix_fmt = 'yuv420p'
        for index in range(8):
            pixels = np.full((56, 56, 3), index * 24, dtype=np.uint8)
            for packet in stream.encode(av.VideoFrame.from_ndarray(pixels, format='rgb24')):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    return path


@pytest.mark.parametrize('source_format', ['path', 'bytes', 'data_uri'])
def test_real_video_decode_preserves_source_timing_with_tokenspeed_llm(video_file, monkeypatch, source_format):
    monkeypatch.setenv('OMNI_FLOW_LLM_ENGINE', 'tokenspeed')
    adapter = SGLangQwenVideoPreprocessor.create()
    raw = video_file.read_bytes()
    source = {'path': str(video_file), 'bytes': raw, 'data_uri': _data_uri(raw)}[source_format]
    pixels, metadata = adapter.decode(source, dict(
        nframes=4, min_pixels=56 * 56, max_pixels=56 * 56))
    assert pixels.shape == (4, 3, 56, 56)
    assert metadata['fps'] == 8
    assert metadata['duration'] == 1
    assert metadata['total_num_frames'] == 8
    assert list(metadata['frames_indices']) == [0, 2, 4, 7]
    # Compare decoded RGB rather than pre-encoding values of a lossy codec.
    with av.open(str(video_file)) as source:
        reference = np.stack([frame.to_ndarray(format='rgb24')
                              for frame in source.decode(video=0)])
    np.testing.assert_array_equal(pixels.permute(0, 2, 3, 1).numpy(),
                                  reference[[0, 2, 4, 7]])


@pytest.mark.parametrize('sampling', [{'nframes': 4}, {'fps': 8, 'max_frames': 4}])
def test_processor_receives_original_metadata_and_no_resampling(video_file, sampling):
    seen = {}
    def processor(**kwargs):
        seen.update(kwargs)
        return {'pixel_values': kwargs['videos'][0]}
    result = SGLangQwenVideoPreprocessor.create().process(processor,
        str(video_file), dict(**sampling, min_pixels=3136, max_pixels=3136))
    assert result['pixel_values'].shape[0] == 4
    assert seen['do_sample_frames'] is False
    assert seen['video_metadata'][0]['fps'] == 8
    assert seen['fps'] == 4


def test_async_media_adapter_then_real_cpu_video_decode(video_file, monkeypatch):
    import asyncio
    import threading
    from types import SimpleNamespace
    from omni_flow.compute_flow.encoder.role import BatchedEncoderRoleBase
    from omni_flow.compute_flow.encoder.vision_encoder.pipeline import VisionBatchMember, VisionPipeline
    from omni_flow.data_flow.client import media

    uri = media.LocalizedMediaUri('omniflow-media://v2/test-video-reference', object())
    events = []

    async def read(source, *, request, session_id):
        assert source["video"]["url"] is uri
        events.append(('read', threading.get_ident()))
        return {**source, "video": {**source["video"], "url": video_file.read_bytes()}}

    def forbid_sync(*args, **kwargs):
        raise AssertionError('CPU codec attempted synchronous MM read')
    monkeypatch.setattr(media, 'read_media_bytes', forbid_sync)
    owner = SimpleNamespace(hook=SimpleNamespace(media_payload_type='bytes'),
                            _media_store=SimpleNamespace(materialize_encoder_payload_async=read))
    async def adapt(value, request_context):
        return await BatchedEncoderRoleBase._materialize_encoder_payload(owner, value, request_context)
    pipeline = VisionPipeline('video-async-admission', prepare_workers=1,
                              prepare_capacity=1, payload_adapter=adapt)
    adapter = SGLangQwenVideoPreprocessor.create()

    def prepare(payload, options):
        events.append(('decode', threading.get_ident()))
        def processor(**kwargs):
            return kwargs
        return adapter.process(processor, payload, options)

    async def run():
        loop_thread = threading.get_ident()
        member = VisionBatchMember({'video': {'url': uri, 'nframes': 4},
                                    'min_pixels': 3136, 'max_pixels': 3136}, {}, None)
        prepared = await pipeline.prepare(member, prepare, SimpleNamespace(gc_id="g",session_id="s"))
        try:
            result = prepared.prepared.value
            assert result['videos'][0].shape == (4, 3, 56, 56)
            assert result['video_metadata'][0]['fps'] == 8
            assert events == [('read', loop_thread), ('decode', events[1][1])]
            assert events[1][1] != loop_thread
        finally:
            prepared.prepared.permit.release()
    try:
        asyncio.run(run())
    finally:
        asyncio.run(pipeline.prepare_executor.close())
        asyncio.run(pipeline.forward_executor.close())
