"""Startup-only assets for native Cosmos generator requests."""
from omni_flow.compute_flow.entry.preprocess.runtime import RequestParser
from omni_flow.compute_flow.entry.preprocess.native_graph import tokenizer_config, require_default_runtime_hooks


class Cosmos3RequestParser(RequestParser):
    def native_graph_config(self):
        require_default_runtime_hooks(self)
        tokenizer = self._get_tokenizer()
        vocab = tokenizer.get_vocab()
        if "<|vision_start|>" not in vocab or tokenizer.eos_token_id is None:
            raise ValueError("Cosmos tokenizer requires EOS and vision_start tokens")
        return "cosmos3.parse_request", {"tokenizer": tokenizer_config(self),
            "eos_token_id": int(tokenizer.eos_token_id),
            "vision_start_token_id": int(vocab["<|vision_start|>"])}
