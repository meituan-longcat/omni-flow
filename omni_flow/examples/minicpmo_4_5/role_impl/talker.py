"""MiniCPM Talker startup binding; generate/cancel run in native Compute Flow."""
from __future__ import annotations

import json
from omni_flow.compute_flow.llm.tts.backend import TtsSglangBackend
from omni_flow.compute_flow.llm.request_schema import parse_positive_int_param
from omni_flow.examples.minicpmo_4_5.role_impl.official import ensure_official_remote_code_compat
from omni_flow.examples.minicpmo_4_5.role_impl.sampling import (
    apply_repetition_penalty, apply_top_k_top_p, max_audio_tokens,
)

ensure_official_remote_code_compat()


class MiniCPMO45TalkerRole(TtsSglangBackend):
    """Typed conditions and codec framing bind to the original Rust generate."""

    model_family = "minicpmo_4_5"
    audio_code_width = 1
    stream_audio_codes = True

    def __init__(self, name, graph_path, config, **kwargs):
        params = config["backend_params"]
        self._streaming_segment_max_new_tokens = parse_positive_int_param(
            params, "streaming_segment_max_new_tokens", 500
        )
        super().__init__(name=name, graph_path=graph_path, config=config, **kwargs)

    def _native_business_hook(self):
        from omni_minicpmo_bridge_native import talker_service

        tts = self._runtime_model_config.hf_config.tts_config
        config = dict(
            thinker_width=int(tts.llm_dim), talker_width=int(tts.hidden_size),
            text_vocab=int(tts.num_text_tokens), text_eos=int(tts.text_eos_token_id),
            audio_bos=int(tts.audio_bos_token_id), context=int(tts.max_position_embeddings),
            segment_budget=self._streaming_segment_max_new_tokens,
            chunk=self.codec_chunk_frames, initial_chunk=self.initial_codec_chunk_frames,
            stream_interval=int(self.server_args.stream_interval),
        )
        return talker_service(json.dumps(config), self.memory_manager._resources.export_output_service())


__all__ = ["MiniCPMO45TalkerRole", "apply_repetition_penalty", "apply_top_k_top_p", "max_audio_tokens"]
