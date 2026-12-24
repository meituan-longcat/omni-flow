"""Startup metadata for Lance's native request policy."""
from omni_flow.compute_flow.entry.preprocess.runtime import RequestParser
from omni_flow.compute_flow.entry.preprocess.native_graph import tokenizer_config, require_default_runtime_hooks
from .backend_common import _LANCE_SYSTEM_PROMPTS


class LanceRequestParser(RequestParser):
    def native_graph_config(self):
        require_default_runtime_hooks(self)
        config = {"tokenizer": tokenizer_config(self, require_template=False),
                  "system_prompts": dict(_LANCE_SYSTEM_PROMPTS)}
        vocab = self._get_tokenizer().get_vocab()
        for key, literal in (("im_start", "<|im_start|>"), ("im_end", "<|im_end|>"),
                             ("vision_start", "<|vision_start|>"), ("vision_end", "<|vision_end|>")):
            if literal not in vocab:
                raise ValueError(f"Lance tokenizer is missing {literal}")
            config[key] = int(vocab[literal])
        config["placeholder"] = int(vocab.get("<|video_pad|>", 151656))
        return "lance.parse_request", config
