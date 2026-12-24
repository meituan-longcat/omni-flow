"""Playback-to-model checkpoints for MiniCPM-o realtime interruption."""

from __future__ import annotations

from omni_flow.compute_flow.entry.realtime.playback import (
    NativePlaybackLedgerBase,
    coerce_int_list as _ints,
)


class MiniCPMPlaybackLedger(NativePlaybackLedgerBase):
    """Thin adapter to the native dual-role playback authority."""

    def __init__(self, generation_id, base_thinker_step, base_talker_step):
        super().__init__(
            "minicpmo.playback",
            {
                "generation_id": generation_id,
                "base_thinker_step": int(base_thinker_step),
                "base_talker_step": int(base_talker_step),
            },
        )

    def record_audio(self, *, playback_step, thinker_step, talker_step):
        self._native.transform({"op": "audio", "playback_step": int(playback_step),
            "thinker_step": int(thinker_step), "talker_step": int(talker_step)})

    def acknowledge(self, *, playback_step, thinker_step, talker_step):
        self._native.transform({"op": "ack", "playback_step": int(playback_step),
            "thinker_step": int(thinker_step), "talker_step": int(talker_step)})


__all__ = ["MiniCPMPlaybackLedger"]
