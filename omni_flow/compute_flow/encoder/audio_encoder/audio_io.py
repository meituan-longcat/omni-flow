"""Audio payload loading shared by ASR hooks."""

from __future__ import annotations

import io
from typing import Any

import numpy as np

from omni_flow.compute_flow.encoder.media_io import load_media_bytes


def _decode_mp4_audio(raw: bytes) -> tuple[np.ndarray, int]:
    """Decode an MP4/M4A audio stream; propagate all decoder errors."""
    import av

    chunks = []
    rate = None
    with av.open(io.BytesIO(raw)) as container:
        converter = av.AudioResampler(format="fltp")
        for frame in container.decode(audio=0):
            if rate is not None and rate != frame.sample_rate:
                raise ValueError("audio sample rate changes within payload")
            rate = frame.sample_rate
            for converted in converter.resample(frame):
                chunks.append(converted.to_ndarray().mean(axis=0))
        for converted in converter.resample(None):
            chunks.append(converted.to_ndarray().mean(axis=0))
    if not chunks or rate is None:
        raise ValueError("audio payload contains no decoded samples")
    return np.concatenate(chunks), rate


def load_audio_with_rate(
    payload: Any, *, default_sample_rate: int = 16000
) -> tuple[np.ndarray, int]:
    """Load an audio payload as mono float32 without resampling, returning ``(waveform, rate)``."""
    if isinstance(payload, np.ndarray):
        audio = payload.astype(np.float32, copy=False)
        mono = audio.mean(axis=-1) if audio.ndim > 1 else audio
        return np.asarray(mono, dtype=np.float32), int(default_sample_rate)
    if isinstance(payload, dict):
        for key in ("audio", "data", "bytes", "path", "url"):
            if payload.get(key) is not None:
                return load_audio_with_rate(
                    payload[key], default_sample_rate=default_sample_rate
                )
        raise ValueError("audio payload dict contains no supported source field")
    raw = load_media_bytes(payload, kind="audio")

    try:
        if raw[4:8] == b"ftyp":
            audio, source_rate = _decode_mp4_audio(raw)
        else:
            import soundfile as sf

            audio, source_rate = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
    except Exception as exc:
        raise ValueError(f"unable to decode audio payload: {exc}") from exc
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return np.asarray(audio, dtype=np.float32), int(source_rate)


def load_audio(payload: Any, *, sample_rate: int = 16000) -> np.ndarray:
    """Load path/URL/data-URI/base64/bytes/ndarray as mono float32 audio at ``sample_rate``."""
    audio, source_rate = load_audio_with_rate(payload, default_sample_rate=sample_rate)
    if int(source_rate) != int(sample_rate):
        try:
            import soxr

            audio = soxr.resample(audio, source_rate, sample_rate)
        except ImportError:
            import librosa

            audio = librosa.resample(audio, orig_sr=source_rate, target_sr=sample_rate)
    return np.asarray(audio, dtype=np.float32)
