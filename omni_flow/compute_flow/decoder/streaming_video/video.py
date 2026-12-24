"""Independently playable H264/fMP4 packaging for generated RGB chunks."""

try:
    import pybase64 as _base64_codec
except ImportError:
    import base64 as _base64_codec
from fractions import Fraction
import io

import torch

from omni_flow.compute_flow.decoder.video_encoding import configure_canonical_h264


class VideoSegmentEncoder:
    def __init__(self, fps, *, crf=20, threads=2):
        self.rate = Fraction(str(fps)).limit_denominator(100000)
        self.crf, self.threads = crf, threads

    def encode_rgb(self, pixels):
        import av

        if (pixels.ndim != 4 or pixels.shape[-1] != 3 or not pixels.shape[0]
                or pixels.dtype != torch.uint8):
            raise ValueError("expected nonempty uint8 [T,H,W,3] RGB frames")
        target = io.BytesIO()
        with av.open(target, mode="w", format="mp4", options={
            "movflags": "empty_moov+frag_keyframe+default_base_moof",
        }) as mux:
            stream = mux.add_stream("libx264", rate=self.rate)
            stream.width, stream.height = pixels.shape[2], pixels.shape[1]
            stream.pix_fmt = "yuv420p"
            stream.codec_context.thread_count = self.threads
            stream.codec_context.max_b_frames = 0
            stream.options = {"preset": "veryfast", "tune": "zerolatency",
                              "profile": "baseline", "crf": str(self.crf)}
            configure_canonical_h264(stream)
            pixels_np = pixels.detach().cpu().contiguous().numpy()
            for index, pixel in enumerate(pixels_np):
                frame = av.VideoFrame.from_ndarray(pixel, format="rgb24")
                frame.pts, frame.time_base = index, 1 / self.rate
                for packet in stream.encode(frame):
                    mux.mux(packet)
            for packet in stream.encode(None):
                mux.mux(packet)
        encoded = target.getvalue()
        offset = encoded.find(b"avcC")
        if offset < 0 or encoded[offset + 4] != 1:
            raise RuntimeError("encoder did not produce an AVC configuration box")
        codec = "avc1." + encoded[offset + 5:offset + 8].hex().upper()
        return {"data": _base64_codec.b64encode(encoded).decode("ascii"),
                "mime_type": f'video/mp4; codecs="{codec}"', "encoding": "base64",
                "frame_count": pixels.shape[0], "byte_count": len(encoded)}
