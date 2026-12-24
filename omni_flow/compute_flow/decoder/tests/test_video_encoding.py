"""Canonical H.264 policy preserves encoding settings and decoded pixels."""

import io
from types import SimpleNamespace

import av
import numpy as np
import pytest

from omni_flow.compute_flow.decoder.video_encoding import configure_canonical_h264


def test_canonical_policy_preserves_other_encoder_options():
    stream = SimpleNamespace(options={
        "crf": "20", "tune": "zerolatency",
        "x264-params": "keyint=30:cpu-independent=0:scenecut=0",
    })
    configure_canonical_h264(stream)
    configure_canonical_h264(stream)
    assert stream.options == {
        "crf": "20", "tune": "zerolatency",
        "x264-params": "keyint=30:scenecut=0:cpu-independent=1",
    }


@pytest.mark.parametrize("streaming", [False, True])
def test_canonical_pixels_repeat_and_match_scalar_reference(streaming):
    rng = np.random.default_rng(42)
    frames = rng.integers(0, 256, size=(12, 64, 96, 3), dtype=np.uint8)

    def encode(scalar):
        buffer = io.BytesIO()
        with av.open(buffer, mode="w", format="mp4") as output:
            stream = output.add_stream("libx264", rate=24)
            stream.width, stream.height = 96, 64
            stream.pix_fmt = "yuv420p"
            stream.codec_context.thread_count = 2
            if streaming:
                stream.codec_context.max_b_frames = 0
                stream.options = {"preset": "veryfast", "tune": "zerolatency",
                                  "profile": "baseline", "crf": "20"}
            if scalar:
                stream.options = {**stream.options, "x264-params": "asm=0"}
            else:
                configure_canonical_h264(stream)
            for pixels in frames:
                for packet in stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")):
                    output.mux(packet)
            for packet in stream.encode():
                output.mux(packet)
        with av.open(io.BytesIO(buffer.getvalue())) as result:
            decoded = np.stack([f.to_ndarray(format="rgb24").copy() for f in result.decode(video=0)])
        assert decoded.shape == frames.shape
        return decoded

    reference = encode(True)
    for _ in range(3):
        np.testing.assert_array_equal(encode(False), reference)
