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
from omni_flow.data_flow.media_blob import MediaBlobStore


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


def test_load_video_frames_resolves_omniflow_media_uri(tmp_path, monkeypatch):
    raw = _video_bytes()
    monkeypatch.setenv("OMNI_FLOW_MEDIA_ROOT", str(tmp_path))
    store = MediaBlobStore(
        owner_boot_id="boot1",
        owner_host="127.0.0.1",
        root=tmp_path,
        capacity_bytes=1024 * 1024,
        fetch_port=1,
        start_server=False,
    )
    scope = store.new_scope_id()
    try:
        uri = store.put_data_uri(scope, _data_uri(raw))
        frames = load_video_frames(uri)
        assert len(frames) == 2
        assert all(frame.size == (16, 12) for frame in frames)
    finally:
        store.release_scope(scope)
        store.close()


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
