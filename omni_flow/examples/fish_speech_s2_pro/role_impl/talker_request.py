"""Startup-only metadata for the native fish_speech request policy."""
from omni_flow.compute_flow.entry.preprocess.native_graph import tokenizer_config
from omni_flow.compute_flow.entry.preprocess.tts import TtsRequestParser, native_tts_config


class FishSpeechS2ProTalkerRequestParser(TtsRequestParser):
    requires_tokenizer = True

    def native_graph_config(self):
        name, config = native_tts_config(
            self,
            "fish_speech.parse_request",
            self._get_request_hf_config().eos_token_id,
        )
        tokenizer = tokenizer_config(self, require_template=False)
        config["tokenizer_json"] = tokenizer["tokenizer_json"]
        return name, config
