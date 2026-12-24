"""Startup-only assets for the native Qwen3 ASR request policy."""
from omni_flow.compute_flow.entry.preprocess.runtime import RequestParser
from omni_flow.compute_flow.entry.preprocess.native_graph import tokenizer_config, require_default_runtime_hooks


class Qwen3ASRRequestParser(RequestParser):
    def _resolve_token_id_by_name(self, tokenizer, attr: str):
        if attr in ("audio_token_id", "audio_token_index"):
            return tokenizer.convert_tokens_to_ids("<|audio_pad|>")
        return None



    _MODALITY_TOKEN_KEYS = {"image": (), "video": (), "audio": ("audio_token_id", "audio_token_index")}

    def native_graph_config(self):
        require_default_runtime_hooks(self)
        if self._COMPOSITE_MODALITIES:
            raise TypeError("native ASR request adapter requires explicit composite policy")
        return "qwen3_asr.parse_request", {
            "tokenizer": tokenizer_config(self, require_template=False),
            "modality_tokens": {kind: sorted(ids) for kind, ids in self._resolve_modality_token_ids().items()},
        }
