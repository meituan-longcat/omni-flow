"""Qwen3-TTS hooks for the shared native SGLang backend."""


from omni_flow.compute_flow.llm.tts.backend import TtsSglangBackend
from omni_flow.examples.qwen3_tts.request import normalize_qwen3_tts_request


class Qwen3TTSTalkerRole(TtsSglangBackend):
    def normalize_request(self, raw):
        return normalize_qwen3_tts_request(raw, default_voice=self.default_voice)

    model_family = "qwen3_tts"
    audio_code_width = 16
    stream_audio_codes = True

    def __init__(self, name, graph_path, config, **kwargs):
        self.default_voice = str(
            config["backend_params"].pop("default_qwen_voice", "Vivian")
        )
        super().__init__(name=name, graph_path=graph_path, config=config, **kwargs)


    def configure_runtime(self) -> None:
        # SGLang constructs ModelConfig in super().__init__, so the official
        # nested talker config must be registered first. Its scheduler uses
        # multiprocessing spawn, so install the pre-unpickle sitecustomize path
        # before Engine creates subprocesses.
        from omni_flow.examples.qwen3_tts.compat import (
            configure_qwen_tts_spawn_compat,
            register_qwen3_tts_hf_config,
        )

        configure_qwen_tts_spawn_compat()
        register_qwen3_tts_hf_config()

    def family_aliases(self) -> set[str]:
        return {"qwen3_tts", "qwen"}


__all__ = ["Qwen3TTSTalkerRole"]
