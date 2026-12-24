"""Talker adapters against the installed SGLang MoE forward contract."""

from types import SimpleNamespace

import torch
from torch import nn


def test_shared_expert_precedes_mutating_routed_forward(monkeypatch):
    from omni_flow.examples.qwen3_omni.role_impl.modeling import talker

    reductions = []

    class Shared(nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            reductions.append(kwargs["reduce_results"])

        def forward(self, value):
            return value * 2

    def initialize(self, *, layer_id, config, prefix, quant_config=None):
        nn.Module.__init__(self)

    # The base has only these two forward inputs. Mutation exercises
    # the routed kernel's allowed scratch reuse without requiring CUDA here.
    def routed(self, hidden_states, forward_batch=None):
        assert forward_batch is batch
        hidden_states.fill_(100)
        return hidden_states + 3

    monkeypatch.setattr(talker.Qwen3MoeSparseMoeBlock, "__init__", initialize)
    monkeypatch.setattr(talker.Qwen3MoeSparseMoeBlock, "forward", routed)
    monkeypatch.setattr(talker, "Qwen3MoeMLP", Shared)
    block = talker._TalkerSparseMoeBlock(
        0, SimpleNamespace(shared_expert_intermediate_size=8,
                           hidden_size=4, hidden_act="silu"), "test"
    )
    nn.init.zeros_(block.shared_expert_gate.weight)
    batch = object()
    original = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    actual = block(original.clone(), batch)
    torch.testing.assert_close(actual, original + 103)
    assert reductions == [False]
