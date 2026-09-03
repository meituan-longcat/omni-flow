"""Bounded video sampling for realtime multimodal graph work."""

from __future__ import annotations

import base64
import binascii
import math
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Protocol

import numpy as np


class VideoSampler(Protocol):
    def push(self, jpeg: bytes, timestamp_ms: int) -> bool: ...
    def take_for_turn(self, started_ms: int, stopped_ms: int) -> list[bytes]: ...
    def reset(self) -> None: ...


VideoSamplerFactory = Callable[[Mapping[str, Any]], VideoSampler]
_VIDEO_SAMPLER_PROVIDERS: dict[str, VideoSamplerFactory] = {}


def decode_base64_jpeg(value: object, *, max_bytes: int = 4 * 1024 * 1024) -> bytes:
    """Decode one realtime JPEG transport payload with a strict memory bound."""

    if not isinstance(value, str):
        raise ValueError("realtime video frame must be base64 encoded JPEG")
    try:
        image = base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("realtime video frame is not valid base64") from exc
    if not image.startswith(b"\xff\xd8") or not image.endswith(b"\xff\xd9"):
        raise ValueError("realtime video frame must be JPEG")
    if len(image) > int(max_bytes):
        raise ValueError(
            f"realtime video frame exceeds {int(max_bytes) // (1024 * 1024)} MiB"
        )
    return image


def register_video_sampler_provider(name: str, factory: VideoSamplerFactory, *, overwrite: bool = False) -> None:
    key = str(name).strip().lower()
    if not key:
        raise ValueError("video sampler provider name cannot be empty")
    if key in _VIDEO_SAMPLER_PROVIDERS and not overwrite:
        raise ValueError(f"video sampler provider {key!r} is already registered")
    _VIDEO_SAMPLER_PROVIDERS[key] = factory


def create_video_sampler_provider(
    name: str, options: Mapping[str, Any] | None = None
) -> VideoSampler:
    key = str(name).strip().lower()
    factory = _VIDEO_SAMPLER_PROVIDERS.get(key)
    if factory is None:
        raise ValueError(f"unknown video sampler provider {key!r}; available={sorted(_VIDEO_SAMPLER_PROVIDERS)}")
    return factory(dict(options or {}))


@dataclass(frozen=True)
class _Frame:
    timestamp_ms: int
    jpeg: bytes
    signature: np.ndarray | None


class VideoFrameSampler:
    def __init__(self, options: Mapping[str, Any] | None = None) -> None:
        options = dict(options or {})
        self.sample_fps = float(options.get("sample_fps", 1.0))
        self.max_buffered_frames = int(options.get("max_buffered_frames", 48))
        self.max_frames_per_turn = int(options.get("max_frames_per_turn", 8))
        self.pre_roll_ms = int(options.get("pre_roll_ms", 500))
        self.similarity_threshold = float(options.get("similarity_threshold", 3.0))
        if self.sample_fps <= 0 or min(self.max_buffered_frames, self.max_frames_per_turn) <= 0:
            raise ValueError("video sampling rate and frame limits must be positive")
        self._minimum_interval_ms = 1000.0 / self.sample_fps
        # A camera callback can arrive just before speech starts.  Keep at
        # least one complete capture interval as effective pre-roll; otherwise
        # a short utterance can contain no frame purely because the 1 FPS
        # timer and VAD boundary have opposite phase.
        self._effective_pre_roll_ms = max(
            self.pre_roll_ms, int(math.ceil(self._minimum_interval_ms))
        )
        self._frames: deque[_Frame] = deque(maxlen=self.max_buffered_frames)
        self._last_timestamp_ms: int | None = None
        self._last_signature: np.ndarray | None = None

    @staticmethod
    def _signature(jpeg: bytes) -> np.ndarray | None:
        try:
            import cv2

            image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
            if image is None:
                return None
            return cv2.resize(image, (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32)
        except Exception:
            return None

    def push(self, jpeg: bytes, timestamp_ms: int) -> bool:
        timestamp_ms = int(timestamp_ms)
        if self._last_timestamp_ms is not None and timestamp_ms - self._last_timestamp_ms < self._minimum_interval_ms:
            return False
        signature = self._signature(jpeg)
        if signature is not None and self._last_signature is not None:
            if float(np.mean(np.abs(signature - self._last_signature))) < self.similarity_threshold:
                # Similarity suppression bounds model/transport work, but the
                # repeated capture is still proof that this scene is current.
                # Refresh the retained frame instead of allowing a static
                # camera view to age out of every later speech turn.
                if self._frames:
                    self._frames[-1] = _Frame(timestamp_ms, bytes(jpeg), signature)
                self._last_timestamp_ms = timestamp_ms
                self._last_signature = signature
                return False
        self._frames.append(_Frame(timestamp_ms, bytes(jpeg), signature))
        self._last_timestamp_ms = timestamp_ms
        self._last_signature = signature
        return True

    def take_for_turn(self, started_ms: int, stopped_ms: int) -> list[bytes]:
        candidates = [
            frame for frame in self._frames
            if (
                int(started_ms) - self._effective_pre_roll_ms
                <= frame.timestamp_ms
                <= int(stopped_ms)
            )
        ]
        if len(candidates) <= self.max_frames_per_turn:
            return [frame.jpeg for frame in candidates]
        indices = np.linspace(0, len(candidates) - 1, self.max_frames_per_turn, dtype=np.int64)
        return [candidates[int(index)].jpeg for index in indices]

    def reset(self) -> None:
        self._frames.clear()
        self._last_timestamp_ms = None
        self._last_signature = None


register_video_sampler_provider("sampled_frames", lambda options: VideoFrameSampler(options))

__all__ = [
    "VideoFrameSampler",
    "VideoSampler",
    "create_video_sampler_provider",
    "decode_base64_jpeg",
    "register_video_sampler_provider",
]
