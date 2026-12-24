"""LingBot pixel normalization before common video segment packaging."""

import torch

from omni_flow.compute_flow.decoder.streaming_video.video import VideoSegmentEncoder


def pixels_to_rgb(pixels):
    if pixels.ndim != 5 or pixels.shape[:2] != (1, 3) or not pixels.shape[2]:
        raise ValueError("expected nonempty [1,3,T,H,W] decoded frames")
    pixels = pixels[0].permute(1, 2, 3, 0).float()
    if not bool(torch.isfinite(pixels).all()):
        raise FloatingPointError("non-finite decoded video")
    return ((pixels + 1).mul_(127.5).clamp_(0, 255).round_().byte()).cpu()
