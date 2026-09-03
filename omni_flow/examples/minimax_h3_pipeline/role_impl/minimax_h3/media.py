# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3 reference media normalization.

This module deliberately uses PyAV rather than shelling out to ffmpeg.  It
keeps request inputs typed, bounded, and testable while producing the exact
24-fps RGB / 32-kHz stereo forms consumed by the H3 example components.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO
from urllib.parse import unquote, urlparse
from urllib.request import urlopen

import numpy as np
import torch
from PIL import Image

from .runtime import H3RuntimeError


H3_REFERENCE_FPS = 24
H3_REFERENCE_SAMPLE_RATE = 32_000
H3_REFERENCE_MIN_SECONDS = 2.0
H3_REFERENCE_MAX_SECONDS = 15.0
H3_IMAGE_MAX_BYTES = 30 * 1024 * 1024
H3_VIDEO_MAX_BYTES = 50 * 1024 * 1024
H3_AUDIO_MAX_BYTES = 15 * 1024 * 1024
_REFERENCE_SHORT_EDGE = 768
_REFERENCE_MAX_PIXELS = 768 * 1344
_MEDIA_LIMITS = {
    "image": (
        H3_IMAGE_MAX_BYTES,
        frozenset({".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}),
    ),
    "video": (H3_VIDEO_MAX_BYTES, frozenset({".mp4", ".mov"})),
    "audio": (H3_AUDIO_MAX_BYTES, frozenset({".wav", ".mp3"})),
}


@dataclass(frozen=True, slots=True)
class H3VideoMedia:
    frames: np.ndarray
    qwen_frames: np.ndarray
    qwen_timestamps: tuple[float, ...]
    audio: torch.Tensor | None
    duration_seconds: float

    def __post_init__(self) -> None:
        if self.frames.ndim != 4 or self.frames.shape[-1] != 3:
            raise H3RuntimeError("normalized video must have shape [T,H,W,3]")
        if self.frames.dtype != np.uint8 or self.frames.shape[0] <= 0:
            raise H3RuntimeError("normalized video must contain uint8 RGB frames")
        if self.qwen_frames.ndim != 4 or self.qwen_frames.shape[-1] != 3:
            raise H3RuntimeError("Qwen video frames must have shape [T,H,W,3]")
        if self.qwen_frames.shape[0] != len(self.qwen_timestamps):
            raise H3RuntimeError("Qwen frame timestamps are not aligned")


def _media_path(uri: str, *, kind: str) -> tuple[Path | None, int, str]:
    if kind not in _MEDIA_LIMITS:
        raise H3RuntimeError(f"unknown reference media kind: {kind}")
    if not isinstance(uri, str) or not uri:
        raise H3RuntimeError("reference URI must be non-empty")
    parsed = urlparse(uri)
    suffix = Path(unquote(parsed.path)).suffix.lower()
    limit, suffixes = _MEDIA_LIMITS[kind]
    if suffix not in suffixes:
        allowed = ", ".join(sorted(value.lstrip(".").upper() for value in suffixes))
        raise H3RuntimeError(f"{kind} reference format must be one of: {allowed}")
    if parsed.scheme in {"http", "https"}:
        return None, limit, suffix
    if parsed.scheme == "file":
        path = Path(unquote(parsed.path)).expanduser().resolve()
    elif not parsed.scheme:
        path = Path(uri).expanduser().resolve()
    else:
        raise H3RuntimeError(f"unsupported media URI scheme: {parsed.scheme}")
    if not path.is_file():
        raise H3RuntimeError(f"reference media does not exist: {path}")
    if path.stat().st_size > limit:
        raise H3RuntimeError(
            f"{kind} reference exceeds the {limit // (1024 * 1024)} MiB input limit"
        )
    return path, limit, suffix


def validate_reference_uri(uri: str, *, kind: str) -> None:
    """Reject unsupported local/remote descriptors before model execution."""

    _media_path(uri, kind=kind)


def _open_uri(uri: str, *, kind: str) -> str | BinaryIO:
    path, limit, _ = _media_path(uri, kind=kind)
    parsed = urlparse(uri)
    if parsed.scheme in {"http", "https"}:
        with urlopen(uri, timeout=60) as response:
            header = response.headers.get("Content-Length")
            if header is not None:
                try:
                    declared = int(header)
                except ValueError as exc:
                    raise H3RuntimeError("reference Content-Length is invalid") from exc
                if declared > limit:
                    raise H3RuntimeError(
                        f"{kind} reference exceeds the "
                        f"{limit // (1024 * 1024)} MiB input limit"
                    )
            payload = response.read(limit + 1)
        if len(payload) > limit:
            raise H3RuntimeError(
                f"{kind} reference exceeds the {limit // (1024 * 1024)} MiB input limit"
            )
        return io.BytesIO(payload)
    assert path is not None
    return str(path)


def reference_size(width: int, height: int) -> tuple[int, int]:
    if width < 256 or height < 256 or width > 5760 or height > 5760:
        raise H3RuntimeError("reference dimensions must be in [256,5760]")
    ratio = width / height
    if not 0.4 <= ratio <= 2.5:
        raise H3RuntimeError("reference aspect ratio must be in [0.4,2.5]")
    scale = _REFERENCE_SHORT_EDGE / min(width, height)
    if width * height * scale * scale > _REFERENCE_MAX_PIXELS:
        scale = math.sqrt(_REFERENCE_MAX_PIXELS / (width * height))
    target_w = max(32, int(round(width * scale / 32)) * 32)
    target_h = max(32, int(round(height * scale / 32)) * 32)
    while target_w * target_h > _REFERENCE_MAX_PIXELS:
        if target_w >= target_h and target_w > 32:
            target_w -= 32
        elif target_h > 32:
            target_h -= 32
        else:
            break
    return target_w, target_h


def _load_image(uri: str, *, resize_reference: bool) -> Image.Image:
    source = _open_uri(uri, kind="image")
    with Image.open(source) as image:
        image_format = str(image.format or "").upper()
        if image_format not in {"JPEG", "PNG", "WEBP", "HEIC", "HEIF"}:
            raise H3RuntimeError(
                f"unsupported decoded image format: {image_format or 'unknown'}"
            )
        rgb = image.convert("RGB")
        size = reference_size(*rgb.size)
        return (
            rgb.resize(size, Image.Resampling.LANCZOS)
            if resize_reference
            else rgb.copy()
        )


def load_keyframe_image(uri: str) -> Image.Image:
    """Load a bounded FL2VA keyframe while preserving its source geometry."""

    return _load_image(uri, resize_reference=False)


def load_reference_image(uri: str) -> Image.Image:
    return _load_image(uri, resize_reference=True)


def _audio_from_container(source: str | BinaryIO) -> torch.Tensor | None:
    try:
        import av
    except ImportError as exc:  # pragma: no cover - production dependency
        raise H3RuntimeError("reference audio/video decoding requires PyAV") from exc
    if hasattr(source, "seek"):
        source.seek(0)
    with av.open(source) as container:
        if not container.streams.audio:
            return None
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(
            format="fltp", layout="stereo", rate=H3_REFERENCE_SAMPLE_RATE
        )
        chunks: list[np.ndarray] = []
        for frame in container.decode(stream):
            converted = resampler.resample(frame)
            converted = converted if isinstance(converted, list) else [converted]
            for item in converted:
                if item is not None:
                    chunks.append(np.asarray(item.to_ndarray(), dtype=np.float32))
        flushed = resampler.resample(None)
        flushed = flushed if isinstance(flushed, list) else [flushed]
        for item in flushed:
            if item is not None:
                chunks.append(np.asarray(item.to_ndarray(), dtype=np.float32))
    if not chunks:
        return None
    waveform = np.concatenate(chunks, axis=-1)
    if waveform.ndim == 1:
        waveform = waveform[None]
    if waveform.shape[0] == 1:
        waveform = np.repeat(waveform, 2, axis=0)
    return torch.from_numpy(waveform[:2].copy())


def load_reference_audio(uri: str) -> torch.Tensor:
    source = _open_uri(uri, kind="audio")
    waveform = _audio_from_container(source)
    if waveform is None:
        raise H3RuntimeError("audio reference has no decodable audio stream")
    _validate_duration(
        waveform.shape[-1] / H3_REFERENCE_SAMPLE_RATE,
        kind="audio",
    )
    return waveform


def _validate_duration(duration: float, *, kind: str) -> None:
    # Codecs may add at most one small decode frame around the declared media
    # boundary, hence the narrow tolerance on the upper limit.
    if not H3_REFERENCE_MIN_SECONDS <= duration <= H3_REFERENCE_MAX_SECONDS + 0.1:
        raise H3RuntimeError(
            f"{kind} references must be between "
            f"{H3_REFERENCE_MIN_SECONDS:g} and {H3_REFERENCE_MAX_SECONDS:g} seconds"
        )


def validate_reference_budget(*, video_seconds: float, audio_seconds: float) -> None:
    """Validate aggregate Ref2VA temporal budgets after media decoding."""

    tolerance = 0.1
    if video_seconds > H3_REFERENCE_MAX_SECONDS + tolerance:
        raise H3RuntimeError("total video reference duration exceeds 15 seconds")
    if audio_seconds > H3_REFERENCE_MAX_SECONDS + tolerance:
        raise H3RuntimeError("total audio reference duration exceeds 15 seconds")


def _load_reference_video(uri: str, *, sample_fps: int) -> H3VideoMedia:
    if sample_fps not in {2, H3_REFERENCE_FPS}:
        raise ValueError("reference video sample_fps must be 2 or 24")
    try:
        import av
    except ImportError as exc:  # pragma: no cover - production dependency
        raise H3RuntimeError("reference video decoding requires PyAV") from exc
    source = _open_uri(uri, kind="video")
    if hasattr(source, "seek"):
        source.seek(0)
    frames: list[np.ndarray] = []
    target_size: tuple[int, int] | None = None
    next_time = 0.0
    last_time = 0.0
    with av.open(source) as container:
        if not container.streams.video:
            raise H3RuntimeError("video reference has no decodable video stream")
        stream = container.streams.video[0]
        for frame in container.decode(stream):
            timestamp = (
                float(frame.time)
                if frame.time is not None
                else float(frame.pts or 0) * float(stream.time_base)
            )
            if timestamp + 1e-6 < next_time:
                continue
            image = frame.to_image().convert("RGB")
            if target_size is None:
                target_size = reference_size(*image.size)
            image = image.resize(target_size, Image.Resampling.LANCZOS)
            while next_time <= timestamp + 1e-6:
                frames.append(np.asarray(image, dtype=np.uint8))
                next_time += 1.0 / sample_fps
            last_time = timestamp
            if next_time > 15.0 + 1.0 / sample_fps:
                break
    if not frames:
        raise H3RuntimeError("video reference contains no frames")
    duration = max(last_time + 1.0 / H3_REFERENCE_FPS, len(frames) / sample_fps)
    _validate_duration(duration, kind="video")
    video = np.stack(frames)
    # The Qwen vision tower sees 2 fps; timestamps represent the sampled
    # source frame and remain stable when the VAE path pads internally.
    qwen_indices = np.arange(0, video.shape[0], sample_fps // 2)
    qwen = video[qwen_indices]
    timestamps = tuple(float(index) / sample_fps for index in qwen_indices)
    if hasattr(source, "seek"):
        source.seek(0)
    audio = _audio_from_container(source)
    return H3VideoMedia(video, qwen, timestamps, audio, duration)


def load_reference_video(uri: str) -> H3VideoMedia:
    """Decode the 24-fps VAE stream plus the exact 2-fps Qwen view."""

    return _load_reference_video(uri, sample_fps=H3_REFERENCE_FPS)


def load_reference_video_for_qwen(uri: str) -> H3VideoMedia:
    """Decode only Qwen's 2-fps view when VAE latents are already cached."""

    return _load_reference_video(uri, sample_fps=2)


__all__ = (
    "H3_AUDIO_MAX_BYTES",
    "H3_IMAGE_MAX_BYTES",
    "H3_REFERENCE_FPS",
    "H3_REFERENCE_MAX_SECONDS",
    "H3_REFERENCE_MIN_SECONDS",
    "H3_REFERENCE_SAMPLE_RATE",
    "H3_VIDEO_MAX_BYTES",
    "H3VideoMedia",
    "load_keyframe_image",
    "load_reference_audio",
    "load_reference_image",
    "load_reference_video",
    "load_reference_video_for_qwen",
    "reference_size",
    "validate_reference_budget",
    "validate_reference_uri",
)
