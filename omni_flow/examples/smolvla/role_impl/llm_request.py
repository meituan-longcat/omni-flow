"""Startup assets for native VLA request parsing."""
from omni_flow.compute_flow.entry.preprocess.runtime import RequestParser
from omni_flow.compute_flow.entry.preprocess.native_graph import require_default_runtime_hooks


class SmolVLARequestParser(RequestParser):
    def initialize_request_assets(self):
        import os
        from omni_flow.examples.smolvla.role_impl.gpt2_tokenizer import GPT2BPETokenizer
        from omni_flow.examples.smolvla.checkpoint import load_smolvla_checkpoint

        assets = self.backend_params.get("vlm_model_path") or os.environ.get("OMNI_FLOW_SMOLVLM_ROOT")
        if not assets:
            raise ValueError("SmolVLA requires vlm_model_path/OMNI_FLOW_SMOLVLM_ROOT")
        self.checkpoint = load_smolvla_checkpoint(self.request_model_options.model_path)
        self.tokenizer = GPT2BPETokenizer(assets, pad_token_id=2)

    def native_graph_config(self):
        require_default_runtime_hooks(self)
        config = self.checkpoint.config
        return "smolvla.parse_request", {
            "tokenizer_json": self.tokenizer.export_native_tokenizer(),
            "tokenizer_max_length": int(config["tokenizer_max_length"]),
            "camera_names": list(self.checkpoint.camera_names),
            "num_steps": int(config["num_steps"]), "action_dim": int(self.checkpoint.action_dim),
            "adapt_to_pi_aloha": bool(config.get("adapt_to_pi_aloha", False)),
            "stats": self.checkpoint.dataset_stats,
        }


class SmolVLAPackedRequestParser(SmolVLARequestParser):
    def native_graph_config(self):
        _, payload = super().native_graph_config()
        return "smolvla.parse_request_packed", payload
