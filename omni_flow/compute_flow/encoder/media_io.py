"""Shared raw-media byte loading with optional pybase64 acceleration."""

from __future__ import annotations

try:
    import pybase64 as _base64_codec
except ImportError:
    import base64 as _base64_codec
import os
from urllib.parse import unquote, urlsplit
import urllib.request
from typing import Any

from omni_flow.data_flow.client.media import is_media_uri


def b64decode_bytes(encoded: str, *, validate: bool = False) -> bytes:
    """Decode base64 text using pybase64 when available."""
    return _base64_codec.b64decode(encoded, validate=validate)


def load_media_bytes(
    payload: Any,
    *,
    kind: str,
    timeout: float = 30.0,
) -> bytes:
    """Read raw media bytes from bytes/data-URI/HTTP(S)/file path/raw base64."""
    if isinstance(payload, (bytes, bytearray, memoryview)):
        return bytes(payload)
    if not isinstance(payload, str):
        raise TypeError(f"unsupported {kind} payload type: {type(payload)!r}")
    source = (
        payload
        if is_media_uri(payload)
        or (payload and not payload[0].isspace() and not payload[-1].isspace())
        else payload.strip()
    )
    if is_media_uri(source):
        raise ValueError(
            f"media URI requires native request materialization before {kind} decoding"
        )
    if source.startswith("data:"):
        return _base64_codec.b64decode(source.partition(",")[2])
    if source.startswith("http://") or source.startswith("https://"):
        with urllib.request.urlopen(source, timeout=timeout) as response:
            return response.read()
    if source.lower().startswith("file:"):
        parsed = urlsplit(source)
        if parsed.netloc not in ("", "localhost"):
            raise ValueError(f"unsupported remote file URI host: {parsed.netloc!r}")
        source = unquote(parsed.path)
    if os.path.exists(source):
        with open(source, "rb") as stream:
            return stream.read()
    return _base64_codec.b64decode(source, validate=True)


__all__ = ["b64decode_bytes", "load_media_bytes"]
