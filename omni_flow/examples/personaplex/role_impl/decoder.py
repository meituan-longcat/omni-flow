"""PersonaPlex specialization of the common OmniFlow decoder role."""

from __future__ import annotations

from typing import Any, Mapping

from omni_flow.compute_flow.decoder.audio_decoder import StreamKey
from omni_flow.compute_flow.decoder.audio_decoder.omni_role import TtsAudioDecoderRole


class PersonaPlexMimiDecoderRole(TtsAudioDecoderRole):
    """Keep decoder state across the per-frame graph-call ids.

    The common role defaults ``request_id`` to ``meta.gc_id``.  PersonaPlex uses
    a new gc_id per 80 ms call, so both state identity fields must instead
    use the stable generation id while SessionLoadBalance supplies affinity.
    """

    def _stream_key(self, meta: Any, params: Mapping[str, Any]) -> StreamKey:
        generation_id = str(params.get("generation_id") or "")
        if not generation_id:
            raise ValueError("PersonaPlex decoder requires generation_id")
        return StreamKey(
            session_id=str(meta.session_id),
            request_id=generation_id,
            generation_id=generation_id,
            decoder_name=self.decoder_name,
            replica_epoch=self.replica_epoch,
        )


__all__ = ["PersonaPlexMimiDecoderRole"]
