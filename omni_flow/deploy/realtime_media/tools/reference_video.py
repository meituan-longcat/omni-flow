"""Offline OpenCV reference for video-selection comparisons; never a runtime provider."""
from __future__ import annotations
from typing import Any, Mapping
import numpy as np

class VideoFrameSampler:
    def __init__(self, options: Mapping[str, Any] | None = None) -> None:
        options = dict(options or {})
        self.sample_fps = float(options.get("sample_fps", 1.0))
        self.max_buffered_frames = int(options.get("max_buffered_frames", 48))
        self.max_frames_per_turn = int(options.get("max_frames_per_turn", 8))
        self.pre_roll_ms = int(options.get("pre_roll_ms", 500))
        self.similarity_threshold = float(options.get("similarity_threshold", 3.0))
        from omni_flow.control_flow import native
        self._native = native().VideoFrameSampler(
            self.sample_fps, self.max_buffered_frames, self.max_frames_per_turn,
            self.pre_roll_ms, self.similarity_threshold,
        )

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
        if not self._native.accepts(timestamp_ms):
            return False
        signature = self._signature(jpeg)
        return self._native.push(
            jpeg, timestamp_ms,
            None if signature is None else np.asarray(signature, dtype="<f4").tobytes(),
        )

    def take_for_turn(self, started_ms: int, stopped_ms: int) -> list[bytes]:
        return self._native.take_for_turn(int(started_ms), int(stopped_ms))

    def reset(self) -> None:
        self._native.reset()
