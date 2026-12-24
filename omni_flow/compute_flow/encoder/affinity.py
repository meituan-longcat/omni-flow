"""Content identity produced by preprocessing for encoder affinity.

This is a business payload adapter; routing and affinity ownership remain in
Control Flow. Include preprocessing controls that affect the encoded result.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping

from .cache import normalize_cache_json_value, UNSUPPORTED_CACHE_VALUE


def encoder_affinity_key(payload) -> str:
    """Hash canonical media identities, controls and ordered binary batches."""
    def binary_values(value):
        if isinstance(value, (bytes, bytearray, memoryview)):
            return {"__binary_sha256__": hashlib.sha256(value).hexdigest()}
        if isinstance(value, Mapping):
            return {key: binary_values(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [binary_values(item) for item in value]
        return value

    normalized = normalize_cache_json_value(binary_values(payload))
    if normalized is UNSUPPORTED_CACHE_VALUE:
        raise TypeError("encoder affinity requires serializable content identity")
    material = json.dumps(normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(material.encode("utf-8")).hexdigest()
