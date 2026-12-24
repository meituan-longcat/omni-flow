"""Solar-H3 pixel normalization before common video segment packaging."""

import torch

from omni_flow.compute_flow.decoder.streaming_video.video import VideoSegmentEncoder as _VideoSegmentEncoder


class VideoSegmentEncoder(_VideoSegmentEncoder):
    def encode(self, pixels):
        return self.encode_rgb(pixels_to_rgb(pixels))


def pixels_to_rgb(pixels):
    """Postprocess before graph transport: uint8 needs 1/4 of FP32 bandwidth."""
    if pixels.ndim != 5 or pixels.shape[:2] != (1, 3) or not pixels.shape[2]:
        raise ValueError("expected nonempty [1,3,T,H,W] decoded frames")
    mean = torch.tensor((.485, .456, .406)).view(3, 1, 1)
    std = torch.tensor((.229, .224, .225)).view(3, 1, 1)
    rgb = torch.empty((pixels.shape[2], pixels.shape[3], pixels.shape[4], 3), dtype=torch.uint8)
    for index, pixel in enumerate(pixels[0].unbind(1)):
        pixel = pixel.cpu().float()
        if not bool(torch.isfinite(pixel).all()):
            raise FloatingPointError("non-finite decoded video")
        rgb[index] = ((pixel * std + mean).clamp(0, 1) * 255).round().byte().permute(1, 2, 0)
    return rgb
