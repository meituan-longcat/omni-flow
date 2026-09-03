"""Fail-closed video validation contracts for the Lance CI client."""

from __future__ import annotations

from fractions import Fraction
from types import SimpleNamespace

import av
import pytest

from omni_flow.ci.assets.scripts.generate_video_fixture import generate_video
from omni_flow.examples.lance_pipeline.request import validate_media


class _DurationMaskedStream:
    def __init__(self, stream):
        self._stream = stream
        self.duration = None

    def __getattr__(self, name):
        return getattr(self._stream, name)


class _DurationMaskedContainer:
    def __init__(self, container, *, keep_container_duration: bool):
        self._container = container
        self._real_stream = container.streams.video[0]
        self._stream = _DurationMaskedStream(self._real_stream)
        self.streams = SimpleNamespace(video=[self._stream])
        self.duration = container.duration if keep_container_duration else None

    def decode(self, stream):
        assert stream is self._stream
        return self._container.decode(self._real_stream)

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self._container.close()


@pytest.mark.parametrize(
    ("keep_container_duration", "duration_source"),
    [(True, "container"), (False, "decoded_timestamps")],
)
def test_real_video_without_stream_duration_uses_safe_fallback(
    tmp_path, monkeypatch, keep_container_duration, duration_source
):
    path = generate_video(
        tmp_path / "no-stream-duration.mp4",
        width=32,
        height=24,
        fps=4,
        frames=4,
    )
    real_open = av.open

    def masked_open(source):
        return _DurationMaskedContainer(
            real_open(source),
            keep_container_duration=keep_container_duration,
        )

    monkeypatch.setattr(av, "open", masked_open)

    report = validate_media(path, "video")

    assert report == {
        "media_bytes": path.stat().st_size,
        "width": 32,
        "height": 24,
        "frames": 4,
        "duration_s": pytest.approx(1.0),
        "duration_source": duration_source,
    }


class _FakeContainer:
    def __init__(self, *, stream, frames, duration=None):
        self.streams = SimpleNamespace(video=[stream])
        self._frames = frames
        self.duration = duration

    def decode(self, _stream):
        return iter(self._frames)

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None


def _patch_fake_video(monkeypatch, *, frames, stream=None, duration=None):
    stream = stream or SimpleNamespace(
        duration=None,
        time_base=None,
        average_rate=None,
    )
    monkeypatch.setattr(
        av,
        "open",
        lambda _path: _FakeContainer(
            stream=stream,
            frames=frames,
            duration=duration,
        ),
    )


def test_video_validation_requires_at_least_one_decoded_frame(tmp_path, monkeypatch):
    path = tmp_path / "empty.mp4"
    path.write_bytes(b"not-empty")
    stream = SimpleNamespace(
        duration=1,
        time_base=Fraction(1, 1),
        average_rate=1,
    )
    _patch_fake_video(monkeypatch, frames=[], stream=stream)

    with pytest.raises(ValueError, match="no decodable frames"):
        validate_media(path, "video")


def test_video_validation_requires_positive_dimensions(tmp_path, monkeypatch):
    path = tmp_path / "zero-width.mp4"
    path.write_bytes(b"not-empty")
    frame = SimpleNamespace(width=0, height=24, time=0, pts=0, time_base=None)
    _patch_fake_video(monkeypatch, frames=[frame], duration=1_000_000)

    with pytest.raises(ValueError, match="invalid dimensions"):
        validate_media(path, "video")


def test_video_validation_requires_positive_duration(tmp_path, monkeypatch):
    path = tmp_path / "no-duration.mp4"
    path.write_bytes(b"not-empty")
    frame = SimpleNamespace(
        width=32,
        height=24,
        time=0,
        pts=0,
        time_base=None,
        duration=None,
    )
    _patch_fake_video(monkeypatch, frames=[frame])

    with pytest.raises(ValueError, match="duration is missing or non-positive"):
        validate_media(path, "video")
