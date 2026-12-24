"""Startup declaration for the native duplex request policy."""
from omni_flow.compute_flow.entry.preprocess.runtime import RequestParser


class PersonaPlexMoshiRequestParser(RequestParser):
    requires_tokenizer = False

    def native_graph_config(self):
        from omni_flow.compute_flow.entry.preprocess.native_graph import require_default_runtime_hooks
        require_default_runtime_hooks(self)
        return "personaplex.parse_request", {}
