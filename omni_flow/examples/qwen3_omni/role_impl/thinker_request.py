"""Startup-only tokenizer assets for native Qwen3 Omni graph requests."""
from omni_flow.compute_flow.entry.preprocess.runtime import RequestParser
from omni_flow.compute_flow.entry.preprocess.native_graph import tokenizer_config, require_default_runtime_hooks


class Qwen3OmniTokenizerAssets:
    def _get_tokenizer(self):
        tokenizer = super()._get_tokenizer()
        if tokenizer is None:
            return tokenizer
        source = getattr(tokenizer, "_source", tokenizer)
        if getattr(tokenizer, "chat_template", None):
            if not getattr(source, "chat_template", None):
                source.chat_template = tokenizer.chat_template
            return tokenizer
        template = getattr(self, "_qwen3_omni_chat_template", None)
        if template is None:
            from transformers import AutoProcessor

            processor = AutoProcessor.from_pretrained(
                self._get_request_model_options().model_path,
                trust_remote_code=bool(self._get_request_model_options().trust_remote_code),
            )
            template = getattr(processor, "chat_template", None)
            if not template:
                raise RuntimeError("Qwen3-Omni processor has no chat template")
            self._qwen3_omni_chat_template = template
        tokenizer.chat_template = template
        # Keep startup reference validation in sync with the native snapshot.
        source.chat_template = template
        return tokenizer



class Qwen3OmniThinkerRequestParser(Qwen3OmniTokenizerAssets, RequestParser):
    def _resolve_token_id_by_name(self, tokenizer, attr: str):
        tokens = {
            "image_token_id": "<|image_pad|>",
            "image_token_index": "<|image_pad|>",
            "video_token_id": "<|video_pad|>",
            "video_token_index": "<|video_pad|>",
            "audio_token_id": "<|audio_pad|>",
            "audio_token_index": "<|audio_pad|>",
        }
        token = tokens.get(attr)
        return tokenizer.convert_tokens_to_ids(token) if token else None



    _MODALITY_TOKEN_KEYS = {
        "image": ("image_token_id", "image_token_index"),
        "video": ("video_token_id", "video_token_index"),
        "audio": ("audio_token_id", "audio_token_index"),
    }

    def native_graph_config(self):
        require_default_runtime_hooks(self)
        if self._COMPOSITE_MODALITIES:
            raise TypeError("native request adapter requires an explicit composite layout policy")
        return "qwen3_omni.parse_request", {
            "tokenizer": tokenizer_config(self),
            "modality_tokens": {kind: sorted(ids) for kind, ids in self._resolve_modality_token_ids().items()},
            "im_end_token_id": self._get_tokenizer().convert_tokens_to_ids("<|im_end|>"),
        }
