"""MiniCPM-o 4.5 graph HTTP entry with session playback checkpoints."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from typing import Any, Mapping
from omni_flow.compute_flow.entry import EntryImpl
from omni_flow.compute_flow.entry.native_route import RustHttpRoute


@dataclass(frozen=True)
class PlaybackCheckpoint:
    playback_step: int
    thinker_step: int
    talker_step: int
    generation_id: str
    decoder_sequence_no: int


class MiniCPMO45Entry(EntryImpl):
    OUTPUT_PROTOCOLS = {'send_request': {'kind': 'tokens', 'tools': False}}

    MODEL_IDS = ("MiniCPM-o-4_5", "openbmb/MiniCPM-o-4_5")
    WEBUI_API = "openai_chat"
    SERVER_REGISTER_QUERY_INTERVAL = 0.1
    GRAPH_HTTP_PLAYBACK = {
        "graph": "send_request", "input": "input_request", "position": "playback_step",
        "acknowledgement": "played_step", "metadata": "decoder_metadata",
        "sequence": "decoded_sequence_no", "audio_fields": ["audio_parts", "audio"],
        "tracks": {"thinker_step": "step", "talker_step": "talker_step"},
    }
    GRAPH_HTTP_PCM_OUTPUT = {
        "input": "audio_parts", "output": "audio", "sample_rate_field": "sample_rate",
        "default_sample_rate": 24000,
    }
    REALTIME_INPUT_SAMPLE_RATE = 16000
    REALTIME_UNIT_SAMPLES = 16000

    def mount_webui_http(self, http_server, *, mount_models: bool = True) -> None:
        super().mount_webui_http(http_server, mount_models=mount_models)
        http_server.register_route("GET", "/v1/realtime", self._handle_realtime)

    def resolve_played_step(self, session_id: str, played_step: int) -> PlaybackCheckpoint:
        return PlaybackCheckpoint(**self._playback_registry().resolve(session_id, int(played_step)))

    def record_playback_checkpoint(self, session_id: str, *, thinker_step: int,
                                   talker_step: int, generation_id: str,
                                   decoder_sequence_no: int) -> PlaybackCheckpoint:
        return PlaybackCheckpoint(**self._playback_registry().record(
            session_id, {"thinker_step": int(thinker_step), "talker_step": int(talker_step)},
            generation_id, int(decoder_sequence_no)))

    def reset_playback_state(self, session_id: str) -> None:
        self._playback_registry().reset(session_id)

    @staticmethod
    def _audio_url(pcm16: bytes, sample_rate: int) -> str:
        wav = MiniCPMO45Entry.audio_wav_bytes(pcm16, sample_rate)
        return "data:audio/wav;base64," + base64.b64encode(wav).decode("ascii")

    @classmethod
    async def _official_system_message(
        cls, realtime_config: Mapping[str, Any]
    ) -> dict[str, Any] | None:
        from omni_flow.control_flow import native
        from omni_flow.compute_flow.entry.media import load_media
        prompt = dict(realtime_config.get("system_prompt") or {})
        reference = str(prompt.get("reference_audio") or "").strip()
        media = None
        if reference:
            parts = await load_media([reference], {}, default_mime="audio/wav")
            if len(parts) != 1:
                raise FileNotFoundError(f"reference audio is not a readable file: {reference}")
            media = parts[0]
        return native().RustImplementation("minicpmo.system_prompt", {}).transform({
            "prompt": prompt, "media": media,
        })

    def _native_realtime_assets(self):
        from omni_flow.deploy.realtime_media.config import speech_assets
        if not hasattr(self, '_speech_assets'):
            config = dict(self.config.get('realtime') or {})
            config['playback_schema'] = self.GRAPH_HTTP_PLAYBACK
            self._speech_assets = speech_assets(self, config, model=self.MODEL_IDS[0])
        return self._speech_assets

    _handle_realtime = RustHttpRoute(
        'minicpmo.realtime.v1', graphs=('send_request',),
        config=lambda entry: entry._native_realtime_assets()[0],
        services=lambda entry: entry._native_realtime_assets()[1],
    )


__all__ = ['MiniCPMO45Entry', 'PlaybackCheckpoint']
