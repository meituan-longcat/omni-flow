"""Startup-only configuration for shared native TTS request parsing."""
from omni_flow.compute_flow.entry.preprocess.runtime import RequestParser
from omni_flow.compute_flow.entry.preprocess.native_graph import require_default_runtime_hooks


class TtsRequestParser(RequestParser):
    requires_tokenizer = False

    def initialize_request_assets(self):
        self.default_max_new_tokens = int(self.backend_params.get("default_max_new_tokens", 2048))


def native_tts_config(parser, implementation, eos_token_id):
    require_default_runtime_hooks(parser)
    for name in ("normalize_request", "sampling_overrides", "_tts_request_steps", "_raw_request"):
        if hasattr(parser, name):
            raise TypeError(f"native TTS request adapter cannot bypass custom {name}")
    return implementation, {"default_max_new_tokens": parser.default_max_new_tokens,
                            "eos_token_id": int(eos_token_id)}
