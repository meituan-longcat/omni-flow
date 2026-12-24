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
        from dataclasses import asdict
        from omni_flow.control_flow import native
        native().validate_realtime_prefill_policy(asdict(policy))
        return policy


class RealtimePrefillGate:
    """Configuration facade; turn counters and admission live in Rust."""
    def __init__(self, policy: RealtimePrefillPolicy):
        from dataclasses import asdict
        from omni_flow.control_flow import native
        self.policy = policy
        self._native = native().RealtimePrefillGate(asdict(policy))

    def begin_turn(self, now_ms):
        self._native.begin_turn(int(now_ms))

    def end_turn(self):
        self._native.end_turn()

    def should_schedule(self, *, now_ms, audio_ms, video_frames):
        return self._native.should_schedule(now_ms=int(now_ms), audio_ms=int(audio_ms), video_frames=int(video_frames))

    def mark_scheduled(self, *, now_ms, audio_ms, video_frames):
        self._native.mark_scheduled(now_ms=int(now_ms), audio_ms=int(audio_ms), video_frames=int(video_frames))


__all__ = ["RealtimePrefillGate", "RealtimePrefillPolicy"]
