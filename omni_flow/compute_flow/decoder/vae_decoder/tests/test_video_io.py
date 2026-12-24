from fractions import Fraction

import av
import numpy as np
import pytest

from omni_flow.compute_flow.decoder.vae_decoder.video_io import write_rgb_video


@pytest.mark.parametrize("fps", [6, 24.0, 12.5])
def test_video_encoder_flushes_multiple_frames_and_preserves_rate(tmp_path, fps):
    path = tmp_path / "video.mp4"
    frames = np.stack(
        [np.full((16, 32, 3), value, np.uint8) for value in [0, 64, 128, 192]]
    )
    write_rgb_video(path, frames, fps)
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        assert stream.average_rate == Fraction(str(fps))
        decoded = list(container.decode(stream))
    assert len(decoded) == len(frames)
    assert all((frame.width, frame.height) == (32, 16) for frame in decoded)


def test_video_writer_rejects_empty_or_odd_frames(tmp_path):
    with pytest.raises(ValueError, match="no frames"):
        write_rgb_video(tmp_path / "empty.mp4", [], 24)
    odd = np.zeros((1, 15, 31, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="dimensions must be even"):
        write_rgb_video(tmp_path / "odd.mp4", odd, 24)
