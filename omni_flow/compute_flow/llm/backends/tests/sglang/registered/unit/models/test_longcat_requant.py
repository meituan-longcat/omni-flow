"""Expert requantization must visit each layer exactly once."""
from types import SimpleNamespace as NS

import pytest

from sglang.srt.models import longcat_flash as module


@pytest.mark.parametrize("q_lora_rank", [None, 8])
def test_requant_visits_every_expert_layer(monkeypatch, q_lora_rank):
    class Experts:
        def __init__(self):
            self.w13_weight, self.w13_weight_scale_inv = object(), object()
            self.w2_weight, self.w2_weight_scale_inv = object(), object()

    class MLP:
        gate_up_proj = NS()
        down_proj = NS()

    monkeypatch.setattr(module, "DeepEPMoE", Experts)
    monkeypatch.setattr(module, "LongcatFlashMLP", MLP)
    calls = []
    monkeypatch.setattr(module, "requant_weight_ue8m0_inplace", lambda *args: calls.append(args))
    layers = [NS(
        self_attn=[NS(**{name: NS() for name in (
            "kv_b_proj", "o_proj", "fused_qkv_a_proj_with_mqa",
            "q_b_proj", "kv_a_proj_with_mqa", "q_proj",
        )}) for _ in range(2)],
        mlps=[MLP(), MLP()], mlp=NS(experts=Experts()),
    ) for _ in range(3)]
    block_size = [128, 128]
    model = NS(config=NS(num_hidden_layers=3, q_lora_rank=q_lora_rank),
               quant_config=NS(weight_block_size=block_size), model=NS(layers=layers))
    module.LongcatFlashForCausalLM._weight_requant_ue8m0(model)
    expected = []
    for layer in layers:
        experts = layer.mlp.experts
        expected.extend([(experts.w13_weight, experts.w13_weight_scale_inv, block_size),
                         (experts.w2_weight, experts.w2_weight_scale_inv, block_size)])
    assert calls == expected
