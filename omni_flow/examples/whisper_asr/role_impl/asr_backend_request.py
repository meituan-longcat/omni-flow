"""Startup-only assets for the native Whisper Entry request node."""
from omni_flow.compute_flow.entry.preprocess.runtime import RequestParser
from omni_flow.compute_flow.entry.preprocess.native_graph import require_default_runtime_hooks


class WhisperRequestParser(RequestParser):
    def native_graph_config(self):
        require_default_runtime_hooks(self)
        # Metadata is exported once from the pinned SGLang/tokenizer assets.
        from sglang.srt.multimodal.processors.whisper import ISO639_1_SUPPORTED_LANGS
        from sglang.srt.entrypoints.openai.transcription_adapters.whisper import WHISPER_LANG_TOKEN_CODES
        aliases = {code: code for code in set(WHISPER_LANG_TOKEN_CODES) | ISO639_1_SUPPORTED_LANGS.keys()}
        aliases.update({name.lower(): code for code, name in ISO639_1_SUPPORTED_LANGS.items()})
        vocab = self._get_tokenizer().get_vocab()
        names = {f"<|{code}|>" for code in aliases.values()} | {
            "<|transcribe|>", "<|translate|>", "<|notimestamps|>", "<|0.00|>",
        }
        return "whisper.parse_request", {
            "decoder_start_token_id": int(getattr(self._get_request_hf_config(), "decoder_start_token_id", 50258)),
            "default_max_new_tokens": int(self.backend_params.get("default_max_new_tokens", 256)),
            "tokens": {name: int(vocab[name]) for name in names if name in vocab},
            "language_aliases": aliases,
        }
