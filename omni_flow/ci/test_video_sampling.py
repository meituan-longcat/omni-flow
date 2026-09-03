from __future__ import annotations

import base64
import gc
import io
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import pytest
from PIL import Image

from omni_flow.ci.artifacts import ArtifactStore
from omni_flow.ci.context import RunContext
from omni_flow.ci.evaluators import (
    EvaluationContext,
    _conditioning_media,
    _judge_media_content,
)
from omni_flow.ci.manifest import EvaluatorSpec
from omni_flow.ci.media import (
    MediaValidationError,
    canonicalize_videos,
    sample_video_frames,
)


class _TrackedFrame:
    active = 0
    peak = 0

    def __init__(self, value: int) -> None:
        self.array = np.full((2, 3, 3), value, dtype=np.uint8)
        type(self).active += 1
        type(self).peak = max(type(self).peak, type(self).active)

    def __array__(self, dtype=None, copy=None):
        array = np.asarray(self.array, dtype=dtype)
        return array.copy() if copy else array

    def __del__(self) -> None:
        type(self).active -= 1


def _fake_frames(count: int):
    for index in range(count):
        yield _TrackedFrame(index)


def test_video_sampling_is_exact_even_and_bounded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    video = tmp_path / "long.mp4"
    video.write_bytes(b"container")
    passes = []
    _TrackedFrame.active = 0
    _TrackedFrame.peak = 0

    def imiter(path):
        passes.append(Path(path))
        return _fake_frames(101)

    monkeypatch.setattr(iio, "imiter", imiter)
    sampled = sample_video_frames(video, sample_size=5)
    gc.collect()

    assert len(passes) == 2
    assert sampled.frame_count == 101
    assert [index for index, _ in sampled.frames] == [0, 25, 50, 75, 100]
    assert [int(frame[0, 0, 0]) for _, frame in sampled.frames] == [
        0,
        25,
        50,
        75,
        100,
    ]
    # A list(iio.imiter(...)) implementation would retain all 101 wrappers.
    assert _TrackedFrame.peak <= 2
    assert _TrackedFrame.active == 0


@pytest.mark.parametrize("frames", [[], [np.zeros((1,), dtype=np.uint8)]])
def test_video_sampling_fails_closed_on_empty_or_malformed_video(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    frames: list[np.ndarray],
) -> None:
    video = tmp_path / "bad.mp4"
    video.write_bytes(b"container")
    monkeypatch.setattr(iio, "imiter", lambda _path: iter(frames))

    with pytest.raises(MediaValidationError):
        sample_video_frames(video, sample_size=1)


def test_video_sampling_rejects_frame_count_change_between_passes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    video = tmp_path / "changing.mp4"
    video.write_bytes(b"container")
    call_count = 0

    def imiter(_path):
        nonlocal call_count
        call_count += 1
        count = 4 if call_count == 1 else 3
        return iter(np.zeros((2, 2, 3), dtype=np.uint8) for _ in range(count))

    monkeypatch.setattr(iio, "imiter", imiter)
    with pytest.raises(MediaValidationError, match="frame count changed"):
        sample_video_frames(video, sample_size=2)


def test_video_sampling_decodes_unsampled_tail_and_fails_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    video = tmp_path / "corrupt-tail.mp4"
    video.write_bytes(b"container")

    def imiter(_path):
        yield np.zeros((2, 2, 3), dtype=np.uint8)
        yield np.zeros((2, 2, 3), dtype=np.uint8)
        raise RuntimeError("corrupt packet at end of stream")

    monkeypatch.setattr(iio, "imiter", imiter)
    with pytest.raises(MediaValidationError, match="corrupt packet"):
        sample_video_frames(video, sample_size=1)


def test_canonical_video_uses_exact_count_duration_and_storyboard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = RunContext("video-run", tmp_path, "model", "local", "example")
    store = ArtifactStore(context)
    case_dir = store.case_dir("suite", "request", 1)
    source = tmp_path / "generated.mp4"
    source.write_bytes(b"container")
    monkeypatch.setattr(iio, "imiter", lambda _path: _fake_frames(11))
    monkeypatch.setattr(iio, "immeta", lambda _path: {"fps": 5})
    monkeypatch.setattr(
        iio,
        "imwrite",
        lambda path, frame: Image.fromarray(frame).save(path, format="PNG"),
    )

    records = canonicalize_videos(
        store,
        case_dir,
        [source],
        sample_frames=3,
        min_frames=11,
        min_duration_s=2.2,
    )

    assert records[0]["frames"] == 11
    assert records[0]["fps"] == 5.0
    assert records[0]["duration_s"] == pytest.approx(2.2)
    assert records[0]["width"] == 3
    assert records[0]["height"] == 2
    assert [
        Path(item["path"]).stem.rsplit("-", 1)[1]
        for item in records[0]["sampled_frames"]
    ] == ["000000", "000005", "000010"]


def test_conditioning_video_storyboard_uses_evenly_spaced_samples(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    video = tmp_path / "source.mp4"
    video.write_bytes(b"container")
    monkeypatch.setattr(iio, "imiter", lambda _path: _fake_frames(11))

    content = _judge_media_content(video, sample_size=3)
    values = []
    for item in content:
        encoded = item["image_url"]["url"].split(",", 1)[1]
        with Image.open(io.BytesIO(base64.b64decode(encoded))) as frame:
            values.append(int(np.asarray(frame)[0, 0, 0]))

    assert values == [0, 5, 10]


def test_conditioning_video_hash_never_materializes_whole_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case_dir = tmp_path / "case"
    video = case_dir / "outputs/inputs/source.mp4"
    video.parent.mkdir(parents=True)
    video.write_bytes(b"container")
    monkeypatch.setattr(iio, "imiter", lambda _path: _fake_frames(3))
    original_read_bytes = Path.read_bytes

    def guarded_read_bytes(path: Path) -> bytes:
        if path.suffix.casefold() in {".mp4", ".mov", ".mkv", ".webm"}:
            raise AssertionError("video must not be materialized with read_bytes")
        return original_read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", guarded_read_bytes)
    spec = EvaluatorSpec.model_validate(
        {
            "id": "video_edit_quality",
            "kind": "vision_judge",
            "endpoint": "http://judge.invalid/v1/chat/completions",
            "conditioning_media": ["outputs/inputs/source.mp4"],
            "sample_size": 2,
        }
    )

    content, records = _conditioning_media(
        spec,
        EvaluationContext(case_dir=case_dir, repository_root=tmp_path),
    )

    assert len(content) == 2
    assert records[0]["sample_count"] == 2
    assert len(records[0]["sha256"]) == 64
