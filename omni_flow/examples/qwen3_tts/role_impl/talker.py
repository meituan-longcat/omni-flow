"""Qwen3-TTS hooks for the shared native SGLang backend."""

from omni_flow.compute_flow.llm.tts.backend import TtsSglangBackend
from omni_flow.examples.qwen3_tts.request import normalize_qwen3_tts_request


class Qwen3TTSTalkerRole(TtsSglangBackend):
    model_family = "qwen3_tts"
    audio_code_width = 16
    stream_audio_codes = True

    def __init__(self, name, graph_path, config, **kwargs):
        self.default_voice = str(
            config["backend_params"].pop("default_qwen_voice", "Vivian")
        )
        super().__init__(name=name, graph_path=graph_path, config=config, **kwargs)

    def normalize_request(self, raw):
        return normalize_qwen3_tts_request(raw, default_voice=self.default_voice)

    def conditioning_aux_info(self, requests):
        return {"requests": requests, "default_qwen_voice": self.default_voice}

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

    def sampling_overrides(self, request, sampling):
        del sampling
        from omni_flow.examples.qwen3_tts.role_impl.sampling import (
            derive_qwen3_tts_sampling_seeds,
        )

        talker_config = self._sglang_model_config.hf_config.talker_config
        overrides = {
            "stop_token_ids": [int(talker_config.codec_eos_token_id)],
            # Qwen prompt IDs encode text/codec pairs and do not belong to the
            # codec LM-head vocabulary. SGLang overlap scheduling may feed a
            # prompt-tail ID into its native penalizer before the first output
            # is committed. The model hook applies the requested penalty only
            # to generated codec IDs, so disable the native path here.
            "repetition_penalty": 1.0,
        }
        checkpoint_defaults = {
            "temperature": 0.9,
            "top_p": 1.0,
            "top_k": 50,
        }
        for name, value in checkpoint_defaults.items():
            if getattr(request.sampling, name) is None:
                overrides[name] = value
        if request.sampling.seed is not None:
            semantic_seed, _ = derive_qwen3_tts_sampling_seeds(
                request.sampling.seed
            )
            overrides["sampling_seed"] = semantic_seed
        return overrides


__all__ = ["Qwen3TTSTalkerRole"]
