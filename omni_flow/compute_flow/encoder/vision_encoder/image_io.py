"""Image payload decoding shared by legacy and batched vision roles."""

from __future__ import annotations

import io
from typing import Any

import numpy as np
from PIL import Image
import torch

from omni_flow.compute_flow.encoder.media_io import load_media_bytes
from omni_flow.data_flow.client.media import is_media_uri

try:
    from torchvision.io import ImageReadMode as _TVImageReadMode
    from torchvision.io import decode_image as _tv_decode_image
except Exception:  # pragma: no cover
    _TVImageReadMode = None
    _tv_decode_image = None


def _decode_rgb_array_fast(raw: bytes) -> np.ndarray | None:
    """Fast C++ JPEG/PNG decode to HWC uint8 RGB via torchvision; returns None on fallback."""
    if _tv_decode_image is None or _TVImageReadMode is None:
        return None
    if len(raw) < 4:
        return None
    is_jpeg = raw[:3] == b"\xff\xd8\xff"
    is_png = raw[:8] == b"\x89PNG\r\n\x1a\n"
    if not (is_jpeg or is_png):
        return None
    if is_png and len(raw) >= 26 and raw[25] not in (2, 0):
        return None
    try:
        buf = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
        chw = _tv_decode_image(buf, mode=_TVImageReadMode.RGB)
        if chw.ndim == 3 and chw.shape[0] == 3:
            return chw.permute(1, 2, 0).contiguous().numpy()
    except Exception:
        return None
    return None


def load_image_rgb_array(payload: Any) -> np.ndarray:
    """Load an image payload directly as contiguous HWC uint8 RGB NumPy array."""
    if isinstance(payload, Image.Image):
        rgb = payload if payload.mode == "RGB" else payload.convert("RGB")
        return np.asarray(rgb, dtype=np.uint8)
    if isinstance(payload, dict):
        for key in ("image", "image_url", "url", "path", "data", "bytes"):
            value = payload.get(key)
            if isinstance(value, dict) and "url" in value:
                value = value["url"]
            if value is not None:
                return load_image_rgb_array(value)
        raise ValueError("image payload dict contains no supported source field")
    raw = load_media_bytes(payload, kind="image")
    fast = _decode_rgb_array_fast(raw)
    if fast is not None:
        return fast
    with Image.open(io.BytesIO(raw)) as img:
        rgb = img if img.mode == "RGB" else img.convert("RGB")
        return np.asarray(rgb, dtype=np.uint8)


def image_size(payload: Any) -> tuple[int, int]:
    """Return encoded image size as ``(width, height)`` without pixel tensors."""

    if isinstance(payload, str) and is_media_uri(payload):
        raise ValueError("media URI requires native request materialization before image decoding")
    image = load_image(payload)
    return tuple(int(item) for item in image.size)


def load_image(payload: Any) -> Image.Image:
    """Load PIL/bytes/path/URL/data-URI/base64 input as an RGB image."""

    if isinstance(payload, Image.Image):
        return payload if payload.mode == "RGB" else payload.convert("RGB")
    if isinstance(payload, dict):
        for key in ("image", "image_url", "url", "path", "data", "bytes"):
            value = payload.get(key)
            if isinstance(value, dict):
                value = value.get("url")
            if value is not None:
                return load_image(value)
        raise ValueError("image payload dict contains no supported source field")
    raw = load_media_bytes(payload, kind="image")

    try:
        with Image.open(io.BytesIO(raw)) as image:
            if image.mode == "RGB":
                image.load()
                return image.copy()
            return image.convert("RGB")
    except Exception as exc:
        raise ValueError("unable to decode image payload") from exc
