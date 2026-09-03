import pytest
import torch

from omni_flow.compute_flow.llm.modeling.modeling_mot import (
    ContinuousMRotaryEmbedding,
    FP32RMSNorm,
)
from omni_flow.examples.cosmos3.role_impl.modeling.cosmos3 import (
    Cosmos3ForCausalLM,
    DomainAwareLinear,
)
from omni_flow.examples.cosmos3.role_impl.diffusion_v2_adapter import (
    combine_cosmos3_guidance,
)


def test_continuous_mrope_matches_direct_fractional_reference():
    rotary = ContinuousMRotaryEmbedding(12, 10000.0, [2, 2, 2])
    positions = torch.tensor([[0.0, 0.25], [3.0, 4.0], [5.0, 6.0]], dtype=torch.float32)
    query = torch.arange(24, dtype=torch.float32).reshape(2, 12) / 10
    key = query + 1

    actual_q, actual_k = rotary(positions, query, key)

    inv = 1.0 / (10000.0 ** (torch.arange(0, 12, 2, dtype=torch.float32) / 12))
    frequencies = positions[..., None] * inv
    interleaved = frequencies[0].clone()
    interleaved[:, 1:6:3] = frequencies[1, :, 1:6:3]
    interleaved[:, 2:6:3] = frequencies[2, :, 2:6:3]
    phase = torch.cat((interleaved, interleaved), dim=-1)
    cos, sin = phase.cos(), phase.sin()

    def reference(value):
        first, second = value.chunk(2, dim=-1)
        return value * cos + torch.cat((-second, first), dim=-1) * sin

    torch.testing.assert_close(actual_q, reference(query))
    torch.testing.assert_close(actual_k, reference(key))


def test_domain_aware_linear_selects_per_token_domains():
    layer = DomainAwareLinear(2, 1, domains=2)
    with torch.no_grad():
        layer.fc.copy_(torch.tensor([[1.0, 0.0], [0.0, 2.0]]))
        layer.bias.copy_(torch.tensor([[3.0], [4.0]]))
    output = layer(torch.tensor([[5.0, 7.0], [5.0, 7.0]]), torch.tensor([0, 1]))
    assert output.tolist() == [[8.0], [18.0]]


def test_cosmos_cfg_is_anchored_at_unconditional_prediction():
    conditional = torch.tensor([3.0, -1.0])
    unconditional = torch.tensor([1.0, 2.0])
    torch.testing.assert_close(
        combine_cosmos3_guidance(conditional, unconditional, 2.0),
        torch.tensor([5.0, -4.0]),
    )


def test_cosmos_fp32_rms_norm_keeps_fp32_scale_and_statistics():
    norm = FP32RMSNorm(2, eps=1e-5)
    assert norm.weight.dtype == torch.float32
    value = torch.tensor([[1000.0, 1001.0]], dtype=torch.bfloat16)
    expected = norm.forward_native(value)
    torch.testing.assert_close(norm.forward_cuda(value), expected)


def test_cosmos_weight_mapping_covers_two_attention_routes_and_action_heads():
    mapped = Cosmos3ForCausalLM._mapped_weight
    assert mapped("layers.2.self_attn.to_k.weight") == (
        "model.layers.2.self_attn.qkv_proj.weight",
        "k",
    )
    assert mapped("layers.2.self_attn.add_v_proj.weight") == (
        "model.layers.2.self_attn.qkv_proj_moe_gen.weight",
        "v",
    )
    assert mapped("layers.2.mlp_moe_gen.gate_proj.weight") == (
        "model.layers.2.mlp_moe_gen.gate_up_proj.weight",
        0,
    )
    assert mapped("action_proj_out.fc.weight") == ("action_proj_out.fc", None)


def test_cosmos_diffusion_route_rejects_missing_checkpoint_weights():
    with pytest.raises(RuntimeError, match="diffusion checkpoint is incomplete"):
        Cosmos3ForCausalLM._validate_missing_weights(
            {"model.layers.0.self_attn.qkv_proj_moe_gen.weight"},
            diffusion_enabled=True,
        )


def test_cosmos_prefill_route_reports_missing_weights_to_caller():
    missing = {"model.layers.0.self_attn.qkv_proj_moe_gen.weight"}
    assert Cosmos3ForCausalLM._validate_missing_weights(
        missing, diffusion_enabled=False
    ) == missing
