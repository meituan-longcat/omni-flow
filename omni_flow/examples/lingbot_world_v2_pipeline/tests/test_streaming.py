from threading import Event
import base64
import io

import pytest
import torch

from omni_flow.compute_flow.utils.stream_worker import WorkerStream
from omni_flow.examples.lingbot_world_v2_pipeline.media import VideoSegmentEncoder, pixels_to_rgb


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


def test_rgb_mapping_and_h264_fragment_decode():
    av = pytest.importorskip("av")
    pixels = torch.tensor([-1., 0., 1.]).view(1, 3, 1, 1, 1).expand(1, 3, 5, 32, 48)
    rgb = pixels_to_rgb(pixels)
    assert rgb[0, 0, 0].tolist() == [0, 128, 255]
    event = VideoSegmentEncoder(16).encode_rgb(rgb)
    raw = base64.b64decode(event["data"])
    assert b"moof" in raw and event["frame_count"] == 5
    with av.open(io.BytesIO(raw)) as container:
        frames = list(container.decode(video=0))
        assert len(frames) == 5 and frames[0].key_frame
