"""SGLang decoder role for split Whisper ASR."""

from __future__ import annotations

import json
from typing import Dict


from omni_flow.compute_flow.llm.llm_backend import SglangBackend
from omni_flow.compute_flow.llm.request_schema import register_sglang_model_package

_MODEL_PACKAGE = "omni_flow.examples.whisper_asr.role_impl.modeling"
# The actor can import SGLang's registry before Ray applies the environment to
# engine subprocesses. Register explicitly here; subprocesses use
# SGLANG_EXTERNAL_MODEL_PACKAGE from resource.yaml.
register_sglang_model_package(_MODEL_PACKAGE)


class WhisperSglangBackend(SglangBackend):
    """Stream Whisper decoder tokens from precomputed encoder hidden states."""

    def __init__(self, name: str, graph_path: str, config: Dict, **kwargs) -> None:
        params = config["backend_params"]
        self.default_max_new_tokens = int(params.pop("default_max_new_tokens", 256))
        super().__init__(name=name, graph_path=graph_path, config=config, **kwargs)

    def _configure_server_args_before_model_metadata(self) -> None:
        # Generic split-tower SGLang startup is language-only. Whisper still
        # needs native encoder-decoder scheduler metadata and the MM processor,
        # even though the expensive audio encoder runs in a separate role.
        self.server_args.enable_multimodal = True
        # SGLang disables its native Whisper radix cache because the scheduler
        # normally expands encoder positions internally. OmniFlow has already
        # exposed that complete layout before allocating Global Param KV, so the
        # external OmniFlow radix adapter must remain enabled to consume it.
        self.server_args.disable_radix_cache = False
        if hasattr(self.server_args, "model_config"):
            delattr(self.server_args, "model_config")

    def _install_native_generate(self):
        self.config["scheduler_multimodal_inputs"] = [dict(
            source="encoder_hidden_states", modality="audio",
            model_specific_data={"kv_layout_expanded": bool(self._has_kv_cache)},
        )]
        super()._install_native_generate()

    def _native_business_hook(self):
        # Freeze token metadata once. Request-time prefix/hash preparation is
        # Rust; the entry parser continues using the same SGLang tokenizer.
        from sglang.srt.hf_transformers.tokenizer import get_tokenizer
        from sglang.srt.multimodal.processors.whisper import LANG_NAME_TO_CODE
        from sglang.srt.entrypoints.openai.transcription_adapters.whisper import WHISPER_LANG_TOKEN_CODES
        from omni_whisper_input_native import service

        options = self.server_args
        tokenizer = get_tokenizer(
            options.tokenizer_path or options.model_path,
            tokenizer_mode=options.tokenizer_mode,
            trust_remote_code=options.trust_remote_code,
            tokenizer_revision=getattr(options, "revision", None),
            tokenizer_backend=getattr(options, "tokenizer_backend", "huggingface"),
        )
        def token_id(value):
            result = tokenizer.convert_tokens_to_ids(value)
            if result is None or int(result) < 0:
                raise ValueError(f"Whisper tokenizer does not define {value!r}")
            return int(result)

        language_ids = {code: token_id(f"<|{code}|>") for code in WHISPER_LANG_TOKEN_CODES}
        language_ids.update({name: language_ids[code] for name, code in LANG_NAME_TO_CODE.items()})
        hf = self._runtime_model_config.hf_config
        return service(json.dumps(dict(
            external_kv=bool(self._has_kv_cache),
            encoder_len=int(hf.max_source_positions), page_size=int(self.kv_page_size),
            decoder_start=int(getattr(hf, "decoder_start_token_id", 50258)),
            hash_field=self.sequence_hash_ids_key,
            language_ids=language_ids,
            task_ids={name: token_id(f"<|{name}|>") for name in ("transcribe", "translate")},
            timestamp_id=token_id("<|0.00|>"), no_timestamp_id=token_id("<|notimestamps|>"),
        )), self.memory_manager._resources.export_output_service())


__all__ = ["WhisperSglangBackend"]
