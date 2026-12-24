"""Startup tokenizer assets for BAGEL's native request policy."""
from omni_flow.compute_flow.entry.preprocess.runtime import RequestParser
from omni_flow.compute_flow.entry.preprocess.native_graph import tokenizer_config, require_default_runtime_hooks


class BagelRequestParser(RequestParser):
    def native_graph_config(self):
        require_default_runtime_hooks(self)
        return "bagel.parse_request", {"tokenizer": tokenizer_config(self, require_template=False)}
