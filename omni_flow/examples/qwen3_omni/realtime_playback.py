"""Model-specific token/audio checkpoints for Qwen3-Omni realtime calls.

The browser only owns the physical playback clock.  Thinker cache positions and
Talker's text-feedback positions stay server-side so a client cannot move the
session history to an arbitrary cache step.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Mapping


def _ints(value: Any) -> list[int]:
    if value is None:
        return []
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return [int(item) for item in value]
    return [int(value)]


def decoder_alignment_metadata(value: Any) -> dict[str, Any]:
    """Return the furthest model-authored alignment mark in a PCM response."""
    if not value:
        return {}
    if isinstance(value, str):
        value = json.loads(value)
    rows = value if isinstance(value, list) else [value]
    mappings = [dict(row) for row in rows if isinstance(row, Mapping)]
    aligned = [row for row in mappings if row.get("text_token_end") is not None]
    if not aligned:
        return {}
    return max(aligned, key=lambda row: int(row["text_token_end"]))


@dataclass
class QwenPlaybackLedger:
    """Authoritative mapping between Thinker steps and acknowledged PCM chunks."""

    base_step: int
    generated_samples: int = 0
    played_samples: int = 0
    latest_audio_seq: int = -1
    played_audio_seq: int = -1
    sample_rate: int = 24000
    user_step: int | None = None
    candidate_step: int | None = None
    thinker_token_steps: list[int] = field(default_factory=list)
    audio_checkpoints: dict[int, int] = field(default_factory=dict)
    played_token_step: int | None = None
    done: bool = False
    cancelled: bool = False

    def record_thinker(self, output_tokens: Any, steps: Any) -> None:
        token_ids = _ints(output_tokens)
        absolute_steps = _ints(steps)
        if absolute_steps:
            self.candidate_step = absolute_steps[-1]
        if not token_ids:
            return
        if len(absolute_steps) != len(token_ids):
            if not absolute_steps:
                raise ValueError("Thinker output tokens are missing absolute steps")
            end = absolute_steps[-1]
            absolute_steps = list(range(end - len(token_ids) + 1, end + 1))
        if self.user_step is None:
            self.user_step = absolute_steps[0] - 1
        previous = self.thinker_token_steps[-1] if self.thinker_token_steps else None
        for step in absolute_steps:
            if previous is not None and step <= previous:
                # A retried/overlapping stream frame must not duplicate the
                # logical token timeline.
                continue
            self.thinker_token_steps.append(step)
            previous = step

    def record_audio(
        self,
        audio_seq: int,
        *,
        pcm_samples: int,
        sample_rate: int,
        decoder_metadata: Any,
        alignment_lag_tokens: int,
    ) -> dict[str, Any]:
        self.sample_rate = int(sample_rate)
        self.generated_samples += int(pcm_samples)
        self.latest_audio_seq = int(audio_seq)
        alignment = decoder_alignment_metadata(decoder_metadata)
        raw_token_end = int(alignment.get("text_token_end", 0) or 0)
        safe_token_end = max(
            0, raw_token_end - max(0, int(alignment_lag_tokens))
        )
        safe_token_end = min(safe_token_end, len(self.thinker_token_steps))
        checkpoint = self.user_step if self.user_step is not None else self.base_step
        if safe_token_end:
            checkpoint = self.thinker_token_steps[safe_token_end - 1]
        self.audio_checkpoints[int(audio_seq)] = int(checkpoint)
        return {
            "alignment_kind": alignment.get("alignment_kind"),
            "text_token_end": safe_token_end,
            "thinker_step": int(checkpoint),
        }

    def acknowledge(self, audio_seq: int, played_samples: int) -> int:
        audio_seq = int(audio_seq)
        played_samples = int(played_samples)
        if audio_seq < self.played_audio_seq:
            raise ValueError("playback.ack audio_seq cannot move backwards")
        if audio_seq not in self.audio_checkpoints:
            raise ValueError("playback.ack references an unknown audio chunk")
        if not 0 <= played_samples <= self.generated_samples:
            raise ValueError("playback.ack played_samples is outside generated audio")
        self.played_audio_seq = audio_seq
        self.played_samples = max(self.played_samples, played_samples)
        self.played_token_step = self.audio_checkpoints[audio_seq]
        return self.played_token_step

    @property
    def rollback_step(self) -> int:
        if self.played_token_step is not None:
            return int(self.played_token_step)
        if self.user_step is not None:
            return int(self.user_step)
        return int(self.base_step)

    @property
    def still_playing(self) -> bool:
        return not self.cancelled and (
            not self.done or self.played_samples < self.generated_samples
        )


__all__ = [
    "QwenPlaybackLedger",
    "decoder_alignment_metadata",
]
