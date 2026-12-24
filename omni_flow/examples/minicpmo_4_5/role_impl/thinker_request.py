"""Startup-only tokenizer assets for the native MiniCPM request policy."""
from omni_flow.compute_flow.entry.preprocess.runtime import RequestParser
from omni_flow.compute_flow.entry.preprocess.native_graph import tokenizer_config, require_default_runtime_hooks


class MiniCPMO45ThinkerRequestParser(RequestParser):
    _MODALITY_TOKEN_KEYS = {"image": (), "video": (), "audio": ()}

    def native_graph_config(self):
        require_default_runtime_hooks(self)
        tokenizer = self._get_tokenizer()
        vocab = tokenizer.get_vocab()
        end = {151704, 151645}
        for token in ("<|tts_eos|>", "<|im_end|>"):
            value = vocab.get(token)
            if value is not None and value != tokenizer.unk_token_id:
                end.add(int(value))
        if tokenizer.eos_token_id is not None:
            end.add(int(tokenizer.eos_token_id))
        return "minicpmo.parse_request", {"tokenizer": tokenizer_config(self),
            "unk_token_id": int(tokenizer.unk_token_id or 128244),
            "tts_end_token_ids": sorted(end)}
