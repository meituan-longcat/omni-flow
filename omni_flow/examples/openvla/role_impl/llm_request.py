"""Startup assets for native VLA request parsing."""
from omni_flow.compute_flow.entry.preprocess.runtime import RequestParser
from omni_flow.compute_flow.entry.preprocess.native_graph import require_default_runtime_hooks


class OpenVLARequestParser(RequestParser):
    def initialize_request_assets(self):
        import os
        from pathlib import Path
        from .sentencepiece_tokenizer import LlamaSentencePieceTokenizer
        from omni_flow.compute_flow.llm.vla.checkpoint import load_json_object

        assets = Path(self.backend_params.get("assets_path") or os.environ.get("OMNI_FLOW_OPENVLA_ASSETS") or self.request_model_options.model_path)
        self.checkpoint_config = load_json_object(Path(self.request_model_options.model_path) / "config.json")
        self.tokenizer = LlamaSentencePieceTokenizer(
            assets / "tokenizer.model", pad_token_id=int(self.checkpoint_config.get("pad_token_id", 32000)),
        )

    def native_graph_config(self):
        require_default_runtime_hooks(self)
        config = self.checkpoint_config
        return "openvla.parse_request", {
            "tokenizer_json": self.tokenizer.export_native_tokenizer(),
            "pad_token_id": int(self.tokenizer.pad_token_id),
            "stats": config.get("norm_stats") or {},
            "vocab_size": int((config.get("text_config") or {}).get("vocab_size", 32064)) - int(config.get("pad_to_multiple_of", 64)),
            "n_action_bins": int(config["n_action_bins"]),
        }
