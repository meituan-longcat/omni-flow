"""Fish Speech S2-Pro hooks for the shared native SGLang backend."""

from omni_flow.compute_flow.llm.tts.backend import TtsSglangBackend
from omni_flow.examples.fish_speech_s2_pro.request import (
    normalize_fish_speech_request,
)


class FishSpeechS2ProTalkerRole(TtsSglangBackend):
    model_family = "fish_speech"
    # semantic row plus ten codec rows
    audio_code_width = 11
    stream_audio_codes = True

    def normalize_request(self, raw):
        return normalize_fish_speech_request(raw)

    def configure_runtime(self) -> None:
        # AutoConfig registries are process-local. Register before ServerArgs
        # reads the checkpoint here and in every spawned scheduler interpreter.
        from omni_flow.examples.fish_speech_s2_pro.compat import (
            configure_fish_speech_spawn_compat,
            register_fish_speech_hf_configs,
        )

        configure_fish_speech_spawn_compat()
        register_fish_speech_hf_configs()

    def family_aliases(self) -> set[str]:
        return {"fish_speech", "fish_speech_s2_pro", "s2_pro"}

    def sampling_overrides(self, request, sampling):
        del request, sampling
        eos = int(self._sglang_model_config.hf_config.eos_token_id)
        return {"stop_token_ids": [eos]}


__all__ = ["FishSpeechS2ProTalkerRole"]
