"""Model-specific token/audio checkpoints for Qwen3-Omni realtime calls.

The browser only owns the physical playback clock.  Thinker cache positions and
Talker's text-feedback positions stay server-side so a client cannot move the
session history to an arbitrary cache step.
"""

from __future__ import annotations

import json
from typing import Any, Mapping

from omni_flow.compute_flow.entry.realtime.playback import (
    NativePlaybackLedgerBase,
    coerce_int_list as _ints,
)


# The pinned Qwen3-Omni template ends in <|im_start|>, assistant, newline.
ASSISTANT_PREFIX_TOKENS = 3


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


class QwenPlaybackLedger(NativePlaybackLedgerBase):
    """Thin adapter to the example's native playback authority."""

    def __init__(self, base_step, base_token_id=None):
        super().__init__(
            "qwen3_omni.playback",
            {"base_step": int(base_step), "base_token_id": base_token_id},
        )

    def token_at_step(self, step):
        return self._native.transform({"op": "token", "step": int(step)})

    def record_audio(self, audio_seq, *, pcm_samples, sample_rate, decoder_metadata, alignment_lag_tokens):
        return self._native.transform({"op": "audio", "audio_seq": int(audio_seq),
            "pcm_samples": int(pcm_samples), "sample_rate": int(sample_rate),
            "decoder_metadata": decoder_metadata, "alignment_lag_tokens": int(alignment_lag_tokens)})

    def acknowledge(self, audio_seq, played_samples):
        return self._native.transform({"op": "ack", "audio_seq": int(audio_seq),
                                       "played_samples": int(played_samples)})


__all__ = ["QwenPlaybackLedger", "decoder_alignment_metadata"]
