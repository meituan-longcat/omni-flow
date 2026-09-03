"""Configurable admission policy for speculative realtime input prefill."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class RealtimePrefillPolicy:
    enabled: bool = False
    interval_ms: int = 1000
    min_audio_ms: int = 1000
    min_audio_growth_ms: int = 800
    min_video_frames: int = 0
    min_video_growth_frames: int = 0
    max_prefills_per_turn: int = 16

    @classmethod
    def from_config(cls, value: Mapping[str, Any] | None) -> "RealtimePrefillPolicy":
        config = dict(value or {})
        interval_ms = config.get("interval_ms")
        if interval_ms is None and config.get("interval_s") is not None:
            interval_ms = float(config["interval_s"]) * 1000
        policy = cls(
            enabled=bool(config.get("enabled", False)),
            interval_ms=int(interval_ms if interval_ms is not None else 1000),
            min_audio_ms=int(config.get("min_audio_ms", 1000)),
            min_audio_growth_ms=int(config.get("min_audio_growth_ms", 800)),
            min_video_frames=int(config.get("min_video_frames", 0)),
            min_video_growth_frames=int(config.get("min_video_growth_frames", 0)),
            max_prefills_per_turn=int(config.get("max_prefills_per_turn", 16)),
        )
        if policy.interval_ms <= 0:
            raise ValueError("realtime prefill interval_ms must be positive")
        if min(
            policy.min_audio_ms,
            policy.min_audio_growth_ms,
            policy.min_video_frames,
            policy.min_video_growth_frames,
        ) < 0:
            raise ValueError("realtime prefill thresholds cannot be negative")
        if policy.max_prefills_per_turn <= 0:
            raise ValueError("realtime prefill max_prefills_per_turn must be positive")
        return policy


@dataclass
class RealtimePrefillGate:
    policy: RealtimePrefillPolicy
    started_ms: int | None = None
    last_prefill_ms: int = 0
    last_audio_ms: int = 0
    last_video_frames: int = 0
    count: int = 0

    def begin_turn(self, now_ms: int) -> None:
        self.started_ms = int(now_ms)
        self.last_prefill_ms = int(now_ms)
        self.last_audio_ms = 0
        self.last_video_frames = 0
        self.count = 0

    def should_schedule(
        self, *, now_ms: int, audio_ms: int, video_frames: int
    ) -> bool:
        policy = self.policy
        if not policy.enabled or self.started_ms is None:
            return False
        if self.count >= policy.max_prefills_per_turn:
            return False
        if int(now_ms) - self.last_prefill_ms < policy.interval_ms:
            return False
        if int(audio_ms) < policy.min_audio_ms:
            return False
        if int(audio_ms) - self.last_audio_ms < policy.min_audio_growth_ms:
            return False
        if int(video_frames) < policy.min_video_frames:
            return False
        if (
            policy.min_video_growth_frames > 0
            and int(video_frames) - self.last_video_frames
            < policy.min_video_growth_frames
        ):
            return False
        return True

    def mark_scheduled(
        self, *, now_ms: int, audio_ms: int, video_frames: int
    ) -> None:
        self.last_prefill_ms = int(now_ms)
        self.last_audio_ms = int(audio_ms)
        self.last_video_frames = int(video_frames)
        self.count += 1

    def end_turn(self) -> None:
        self.started_ms = None


__all__ = ["RealtimePrefillGate", "RealtimePrefillPolicy"]
