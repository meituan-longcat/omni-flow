"""Startup-only metadata for the native qwen3_tts request policy."""
from omni_flow.compute_flow.entry.preprocess.native_graph import tokenizer_config
from omni_flow.compute_flow.entry.preprocess.tts import TtsRequestParser, native_tts_config


class Qwen3TTSTalkerRequestParser(TtsRequestParser):
    requires_tokenizer = True

    @staticmethod
    def _as_dict(value):
        if value is None:
            return {}
        if isinstance(value, dict):
            return value
        return vars(value)

    def native_graph_config(self):
        root = self._get_request_hf_config()
        talker = root.talker_config
        name, config = native_tts_config(
            self,
            "qwen3_tts.parse_request",
            talker.codec_eos_token_id,
        )
        tokenizer = tokenizer_config(self, require_template=False)
        spk_id = {
            str(key).lower(): int(val)
            for key, val in self._as_dict(getattr(talker, "spk_id", None)).items()
        }
        codec_language_id = {
            str(key).lower(): int(val)
            for key, val in self._as_dict(getattr(talker, "codec_language_id", None)).items()
        }
        spk_is_dialect = {
            str(key).lower(): str(val)
            for key, val in self._as_dict(getattr(talker, "spk_is_dialect", None)).items()
            if isinstance(val, str) and val
        }
        config.update(
            {
                "tokenizer_json": tokenizer["tokenizer_json"],
                "default_voice": str(
                    self.backend_params.get("default_qwen_voice", "Vivian")
                ),
                "tts_model_type": str(
                    getattr(root, "tts_model_type", "custom_voice") or "custom_voice"
                ),
                "vocab_size": int(talker.vocab_size),
                "text_vocab_size": int(talker.text_vocab_size),
                "tts_bos_token_id": int(root.tts_bos_token_id),
                "tts_eos_token_id": int(root.tts_eos_token_id),
                "tts_pad_token_id": int(root.tts_pad_token_id),
                "codec_pad_id": int(talker.codec_pad_id),
                "codec_bos_id": int(talker.codec_bos_id),
                "codec_think_id": int(talker.codec_think_id),
                "codec_nothink_id": int(talker.codec_nothink_id),
                "codec_think_bos_id": int(talker.codec_think_bos_id),
                "codec_think_eos_id": int(talker.codec_think_eos_id),
                "spk_id": spk_id,
                "codec_language_id": codec_language_id,
                "spk_is_dialect": spk_is_dialect,
            }
        )
        return name, config
