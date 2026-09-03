import math

import torch
from PIL import Image

from omni_flow.examples.cosmos3.role_impl import vae as vae_module
from omni_flow.examples.cosmos3.role_impl.vae import (
    _load_condition_frames,
    _resize_crop,
)


def test_resize_crop_matches_cosmos_reference_geometry_and_filter():
    image = Image.new("RGB", (7, 5))
    image.putdata(
        [(x * 31, y * 47, (x + y) * 19) for y in range(5) for x in range(7)]
    )
    height, width = 16, 32
    scale = max(width / image.width, height / image.height)
    source = torch.frombuffer(
        bytearray(image.tobytes()), dtype=torch.uint8
    ).reshape(5, 7, 3).permute(2, 0, 1)[None].float()
    resized_height = math.ceil(scale * image.height)
    resized_width = math.ceil(scale * image.width)
    resized = torch.nn.functional.interpolate(
        source,
        size=(resized_height, resized_width),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )
    left = round((resized_width - width) / 2)
    top = round((resized_height - height) / 2)
    expected = resized[:, :, top : top + height, left : left + width]
    expected = expected.round().clamp(0, 255).div_(127.5).sub_(1.0)[0]

    torch.testing.assert_close(_resize_crop(image, height, width), expected)


def test_i2v_condition_uses_lossless_image_loader(monkeypatch):
    frame = Image.new("RGB", (8, 4), color=(1, 2, 3))
    calls = []

    monkeypatch.setattr(vae_module, "load_image", lambda source: frame)
    monkeypatch.setattr(
        vae_module,
        "load_video_frames",
        lambda source: calls.append(source) or [Image.new("RGB", (8, 4))],
    )

    decoded = _load_condition_frames("condition.jpg", "image_to_video")

    assert decoded == [frame]
    assert calls == []
