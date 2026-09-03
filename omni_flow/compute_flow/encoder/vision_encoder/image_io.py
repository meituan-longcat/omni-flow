"""Image payload decoding shared by legacy and batched vision roles."""

from __future__ import annotations

import base64
import io
import os
import urllib.request
from typing import Any

from PIL import Image

from omni_flow.data_flow.media_blob import (
    is_media_uri,
    materialize_media_file,
)


def image_size(payload: Any) -> tuple[int, int]:
    """Return encoded image size as ``(width, height)`` without pixel tensors."""

    if isinstance(payload, str) and is_media_uri(payload):
        try:
            with materialize_media_file(payload) as filename:
                with Image.open(filename) as image:
                    return tuple(int(item) for item in image.size)
        except Exception as exc:
            raise ValueError("unable to read image size") from exc
    image = load_image(payload)
    return tuple(int(item) for item in image.size)


def load_image(payload: Any) -> Image.Image:
    """Load PIL/bytes/path/URL/data-URI/base64 input as an RGB image."""

    if isinstance(payload, Image.Image):
        return payload.convert("RGB")
    if isinstance(payload, dict):
        for key in ("image", "image_url", "url", "path", "data", "bytes"):
            value = payload.get(key)
            if isinstance(value, dict):
                value = value.get("url")
            if value is not None:
                return load_image(value)
        raise ValueError("image payload dict contains no supported source field")
    if isinstance(payload, (bytes, bytearray, memoryview)):
        raw = bytes(payload)
    elif isinstance(payload, str):
        source = payload.strip()
        if is_media_uri(source):
            # PIL can decode directly from the shared-memory file. Avoid
            # copying the encoded object into another Python ``bytes`` first.
            try:
                with materialize_media_file(source) as filename:
                    with Image.open(filename) as image:
                        return image.convert("RGB")
            except Exception as exc:
                raise ValueError("unable to decode image payload") from exc
        elif source.startswith("data:"):
            raw = base64.b64decode(source.partition(",")[2])
        elif source.startswith("http://") or source.startswith("https://"):
            with urllib.request.urlopen(source, timeout=30) as response:
                raw = response.read()
        else:
            if source.startswith("file://"):
                source = source[7:]
            if os.path.exists(source):
                with open(source, "rb") as stream:
                    raw = stream.read()
            else:
                raw = base64.b64decode(source, validate=True)
    else:
        raise TypeError(f"unsupported image payload type: {type(payload)!r}")

    try:
        with Image.open(io.BytesIO(raw)) as image:
            return image.convert("RGB")
    except Exception as exc:
        raise ValueError("unable to decode image payload") from exc
