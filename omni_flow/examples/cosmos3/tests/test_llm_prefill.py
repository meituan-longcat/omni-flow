import json

import pytest
import torch

from omni_flow.examples.cosmos3.role_impl.llm import Cosmos3LlmBackend
from omni_flow.examples.cosmos3.role_impl.modeling.cosmos3 import Cosmos3ForCausalLM


def test_generator_model_returns_placeholder_without_sampling_empty_logits():
    batch = type(
        "Batch",
        (),
        {"batch_size": 2, "seq_lens": torch.tensor([3, 4], device="cpu")},
    )()
    output = type("Output", (), {"next_token_logits": None})()

    ids, cache = Cosmos3ForCausalLM.sample(
        object(), batch, lambda *_args: pytest.fail("sampler must not run"), output
    )

    assert ids.tolist() == [0, 0]
    assert cache == {}


def test_prefill_declares_completion_exports_on_native_generate(monkeypatch):
    from omni_flow.compute_flow.llm.llm_backend import SglangBackend
    captured = {}
    def initialize(self, **kwargs):
        captured.update(kwargs)
    monkeypatch.setattr(SglangBackend, '__init__', initialize)
    original = {'model': 'fixture'}
    Cosmos3LlmBackend('llm', 'graph', original)
    exports = captured['config']['completion_input_exports']
    assert exports['prefix_hash_ids'] == dict(
        sources=['joined_hash_ids', 'joined_input_ids', 'input_ids'], retain_input=True)
    assert set(exports) == {'prefix_hash_ids', 'negative_input_ids', 'diffusion_params', 'decode_context'}
    assert original == {'model': 'fixture'}
    assert '_generate_with_inputs' not in vars(Cosmos3LlmBackend)
