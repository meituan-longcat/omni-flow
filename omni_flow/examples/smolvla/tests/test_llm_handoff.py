"""The prefix producer declares handoff fields to shared native generate.

Native export/grant lifetime is exercised in test_native_sequence_generate and
native resource integration; this adapter must declare the consumer's fields.
"""
from copy import deepcopy
from types import SimpleNamespace

from omni_flow.examples.smolvla.role_impl import llm


def test_diffusion_handoff_declares_native_completion_contract(monkeypatch):
    captured = {}

    def initialize(self, **kwargs):
        captured.update(kwargs)
        self.server_args = SimpleNamespace(model_path="checkpoint")

    monkeypatch.setattr(llm.SglangBackend, "__init__", initialize)
    monkeypatch.setattr(llm, "load_smolvla_checkpoint", lambda path: object())
    monkeypatch.setattr(llm, "GPT2BPETokenizer", lambda *args, **kwargs: object())
    config = {"backend_params": {"vlm_model_path": "assets"}}
    original = deepcopy(config)
    llm.SmolVLALlmBackend("llm", "graph", config)
    declared = captured["config"]
    assert declared["completion_page_ids_output_field"] == "prefix_page_ids"
    assert declared["completion_metadata_output_fields"] == {
        "/omni_flow/prefix_valid_mask": "prefix_valid_mask",
    }
    assert declared["completion_input_exports"] == {
        name: {"sources": [name]}
        for name in ("decode_context", "action_seed", "diffusion_params")
    }
    assert config == original
    assert "_generate_with_inputs" not in vars(llm.SmolVLALlmBackend)
