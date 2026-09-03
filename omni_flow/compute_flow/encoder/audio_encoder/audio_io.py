"""Audio payload loading shared by ASR hooks."""

from __future__ import annotations

import base64
import io
import os
import urllib.request
from typing import Any

import numpy as np

from omni_flow.data_flow.media_blob import is_media_uri, read_media_bytes


def load_audio(payload: Any, *, sample_rate: int = 16000) -> np.ndarray:
    """Load path/URL/data-URI/base64/bytes/ndarray as mono float32 audio."""

    if isinstance(payload, np.ndarray):
        audio = payload.astype(np.float32, copy=False)
        return audio.mean(axis=-1) if audio.ndim > 1 else audio
    if isinstance(payload, dict):
        for key in ("audio", "data", "bytes", "path", "url"):
            if payload.get(key) is not None:
                return load_audio(payload[key], sample_rate=sample_rate)
        raise ValueError("audio payload dict contains no supported source field")
    if isinstance(payload, (bytes, bytearray, memoryview)):
        raw = bytes(payload)
    elif isinstance(payload, str):
        source = payload.strip()
        if is_media_uri(source):
            raw = read_media_bytes(source)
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
        raise TypeError(f"unsupported audio payload type: {type(payload)!r}")

    try:
        import soundfile as sf

        audio, source_rate = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
    except Exception as exc:
        raise ValueError("unable to decode audio payload") from exc
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if int(source_rate) != int(sample_rate):
        try:
            import soxr

            audio = soxr.resample(audio, source_rate, sample_rate)
        except ImportError:
            import librosa

            audio = librosa.resample(audio, orig_sr=source_rate, target_sr=sample_rate)
    return np.asarray(audio, dtype=np.float32)
