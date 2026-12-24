"""Startup-only tokenizer/template assets for the native Next graph policy."""
from pathlib import Path
from omni_flow.compute_flow.entry.preprocess.runtime import RequestParser
from omni_flow.compute_flow.entry.preprocess.native_graph import tokenizer_config, require_default_runtime_hooks


class NextRequestParser(RequestParser):
    def _get_tokenizer(self):
        tokenizer = super()._get_tokenizer()
        if tokenizer is not None:
            tokenizer.chat_template = (Path(__file__).parents[1] / "chat_tmp.jinja").read_text(encoding="utf-8")
        return tokenizer

    def native_graph_config(self):
        require_default_runtime_hooks(self)
        config = tokenizer_config(self)
        vocab = self._get_tokenizer().get_vocab()
        tokens = self._resolve_modality_token_ids()
        for kind, literal in (("image", "<longcat_img_pad>"), ("audio", "<longcat_audio_pad>")):
            if literal not in vocab:
                raise ValueError(f"Next tokenizer is missing {literal}")
            tokens[kind].add(int(vocab[literal]))
        return "longcat_next.parse_request", {"tokenizer": config,
            "modality_tokens": {kind: sorted(ids) for kind, ids in tokens.items()}}
