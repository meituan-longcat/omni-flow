"""Startup-only assets for native Cosmos reasoner requests."""
from omni_flow.compute_flow.entry.preprocess.runtime import RequestParser
from omni_flow.compute_flow.entry.preprocess.native_graph import tokenizer_config, require_default_runtime_hooks


class Cosmos3ReasonerRequestParser(RequestParser):
    def native_graph_config(self):
        require_default_runtime_hooks(self)
        return "cosmos3.reasoner_parse_request", {"tokenizer": tokenizer_config(self),
            "modality_tokens": {kind: sorted(ids) for kind, ids in self._resolve_modality_token_ids().items()}}
