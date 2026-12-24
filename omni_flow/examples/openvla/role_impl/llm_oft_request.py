"""Startup assets for native VLA request parsing."""
from omni_flow.compute_flow.entry.preprocess.runtime import RequestParser
from omni_flow.compute_flow.entry.preprocess.native_graph import require_default_runtime_hooks


class OpenVLAOFTRequestParser(RequestParser):
    def initialize_request_assets(self):
        import os
        from pathlib import Path
        from .sentencepiece_tokenizer import LlamaSentencePieceTokenizer
        from omni_flow.examples.openvla.checkpoint_oft import load_openvla_oft_checkpoint

        self.checkpoint = load_openvla_oft_checkpoint(self.request_model_options.model_path)
        assets = Path(self.backend_params.get("assets_path") or os.environ.get("OMNI_FLOW_OPENVLA_ASSETS") or "")
        self.tokenizer = LlamaSentencePieceTokenizer(assets / "tokenizer.model", pad_token_id=32000)

    def native_graph_config(self):
        require_default_runtime_hooks(self)
        stats = {key: value for key, value in self.checkpoint.dataset_stats.items()
                 if isinstance(value, dict) and "action" in value}
        return "openvla_oft.parse_request", {
            "tokenizer_json": self.tokenizer.export_native_tokenizer(),
            "pad_token_id": int(self.tokenizer.pad_token_id), "stats": stats,
        }
