"""Video encoding used by VAE decoder implementations."""

import os
from fractions import Fraction
import torch

from omni_flow.compute_flow.decoder.video_encoding import configure_canonical_h264


def video_tensor_to_rgb_frames(video: torch.Tensor):
    """Quantize a ``[C, T, H, W]`` float tensor in ``[-1, 1]`` to uint8 ``[T, H, W, C]``."""

    tensor = video.detach()
    if tensor.ndim == 5 and int(tensor.shape[0]) == 1:
        tensor = tensor[0]
    if tensor.ndim != 4:
        raise ValueError(
            f"decoded video must be CTHW or 1xCTHW, got {tuple(tensor.shape)}"
        )
    return (
        tensor.float()
        .clamp(-1, 1)
        .add(1.0)
        .mul(127.5)
        .round()
        .to(torch.uint8)
        .permute(1, 2, 3, 0)
        .contiguous()
        .cpu()
        .numpy()
    )


def write_rgb_video(path, frames, fps):
    """Encode a fixed-shape sequence of uint8 RGB frames as H.264."""
    import av

    if len(frames) == 0:
        raise ValueError("video decode produced no frames")
    rate = Fraction(str(fps))
    if rate <= 0:
        raise ValueError("video fps must be positive")
    height, width = map(int, frames[0].shape[:2])
    if height % 2 or width % 2:
        raise ValueError("yuv420p video dimensions must be even")
    os.makedirs(os.path.dirname(os.path.abspath(str(path))), exist_ok=True)
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=rate)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        configure_canonical_h264(stream)
        for pixels in frames:
            if pixels.shape != (height, width, 3):
                raise ValueError("video frames must have a fixed RGB shape")
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def save_video(video: torch.Tensor, path: str, *, fps: float = 24.0) -> None:
    """Quantize a CTHW decoded video tensor and persist it as H.264 MP4."""

    frames = video_tensor_to_rgb_frames(video)
    write_rgb_video(path, frames, fps=fps)
