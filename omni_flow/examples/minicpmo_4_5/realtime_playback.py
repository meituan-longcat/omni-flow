"""Playback-to-model checkpoints for MiniCPM-o realtime interruption."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


def _ints(value: Any) -> list[int]:
    if value is None:
        return []
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return [int(item) for item in value]
    return [int(value)]


@dataclass
class MiniCPMPlaybackLedger:
    """Map browser playback acknowledgements to both autoregressive roles."""

    generation_id: str
    base_thinker_step: int
    base_talker_step: int
    user_step: int | None = None
    candidate_thinker_step: int | None = None
    candidate_talker_step: int | None = None
    latest_playback_step: int = -1
    played_playback_step: int = -1
    played_thinker_step: int | None = None
    played_talker_step: int | None = None
    done: bool = False
    cancelled: bool = False

    def record_thinker(self, output_tokens: Any, steps: Any) -> None:
        token_ids = _ints(output_tokens)
        absolute_steps = _ints(steps)
        if absolute_steps:
            self.candidate_thinker_step = absolute_steps[-1]
        if token_ids and absolute_steps and self.user_step is None:
            self.user_step = absolute_steps[0] - 1

    def record_audio(
        self,
        *,
        playback_step: int,
        thinker_step: int,
        talker_step: int,
    ) -> None:
        self.latest_playback_step = max(
            self.latest_playback_step, int(playback_step)
        )
        self.candidate_thinker_step = int(thinker_step)
        self.candidate_talker_step = int(talker_step)

    def acknowledge(
        self,
        *,
        playback_step: int,
        thinker_step: int,
        talker_step: int,
    ) -> None:
        playback_step = int(playback_step)
        if playback_step < self.played_playback_step:
            raise ValueError("playback.ack cannot move backwards")
        if playback_step > self.latest_playback_step:
            raise ValueError("playback.ack is ahead of generated audio")
        self.played_playback_step = playback_step
        self.played_thinker_step = int(thinker_step)
        self.played_talker_step = int(talker_step)

    @property
    def rollback_thinker_step(self) -> int:
        if self.played_thinker_step is not None:
            return int(self.played_thinker_step)
        if self.user_step is not None:
            return int(self.user_step)
        return int(self.base_thinker_step)

    @property
    def rollback_talker_step(self) -> int:
        if self.played_talker_step is not None:
            return int(self.played_talker_step)
        return int(self.base_talker_step)

    @property
    def final_thinker_step(self) -> int:
        return int(
            self.candidate_thinker_step
            if self.candidate_thinker_step is not None
            else self.base_thinker_step
        )

    @property
    def final_talker_step(self) -> int:
        return int(
            self.candidate_talker_step
            if self.candidate_talker_step is not None
            else self.base_talker_step
        )


__all__ = ["MiniCPMPlaybackLedger"]
