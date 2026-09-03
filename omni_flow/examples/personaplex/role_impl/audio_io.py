"""Small PCM-WAV helpers shared by the HTTP adapter and CLI client."""

from __future__ import annotations

import io
import wave

import numpy as np


def _pcm24_to_float(raw: bytes) -> np.ndarray:
    values = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
    signed = values[:, 0] | (values[:, 1] << 8) | (values[:, 2] << 16)
    signed = np.where(signed & 0x800000, signed - 0x1000000, signed)
    return signed.astype(np.float32) / 8388608.0


def decode_pcm_wav(data: bytes) -> tuple[np.ndarray, int]:
    """Decode an uncompressed integer PCM WAV into mono float32 samples."""

    try:
        with wave.open(io.BytesIO(data), "rb") as source:
            channels = source.getnchannels()
            sample_rate = source.getframerate()
            sample_width = source.getsampwidth()
            frame_count = source.getnframes()
            compression = source.getcomptype()
            raw = source.readframes(frame_count)
    except (wave.Error, EOFError) as exc:
        raise ValueError(f"unsupported WAV data: {exc}") from exc
    if compression != "NONE":
        raise ValueError("input WAV must be uncompressed PCM")
    if channels < 1 or sample_rate <= 0:
        raise ValueError("input WAV has an invalid audio format")
    if sample_width == 1:
        samples = (
            np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0
        ) / 128.0
    elif sample_width == 2:
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sample_width == 3:
        samples = _pcm24_to_float(raw)
    elif sample_width == 4:
        samples = (
            np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
        )
    else:
        raise ValueError(f"unsupported PCM sample width: {sample_width * 8} bits")
    if samples.size % channels:
        raise ValueError("input WAV contains a truncated audio frame")
    samples = samples.reshape(-1, channels).mean(axis=1, dtype=np.float32)
    if not np.isfinite(samples).all():
        raise ValueError("input WAV contains NaN or infinity")
    return np.ascontiguousarray(samples, dtype=np.float32), sample_rate


def resample_linear(
    pcm: np.ndarray, source_rate: int, target_rate: int
) -> np.ndarray:
    if source_rate == target_rate or pcm.size == 0:
        return np.ascontiguousarray(pcm, dtype=np.float32)
    output_size = max(1, round(pcm.size * target_rate / source_rate))
    positions = np.arange(output_size, dtype=np.float64) * source_rate / target_rate
    result = np.interp(
        positions,
        np.arange(pcm.size, dtype=np.float64),
        pcm.astype(np.float64, copy=False),
    )
    return np.ascontiguousarray(result, dtype=np.float32)


__all__ = ["decode_pcm_wav", "resample_linear"]
