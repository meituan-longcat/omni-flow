from types import SimpleNamespace

import pytest
import torch

import omni_flow.compute_flow.utils.modeling.layers as modeling_layers
from omni_flow.compute_flow.utils.modeling.layers import RMSNorm, rms_norm


def test_rms_norm_supports_noncontiguous_higher_rank_float32_with_residual():
    layer = RMSNorm(4, eps=2e-5)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([0.5, 1.0, 1.5, 2.0]))

    hidden_states = torch.arange(240, dtype=torch.float32).reshape(2, 3, 5, 8)[
        ..., ::2
    ]
    residual = torch.tensor([1.0, 2.0, 3.0, 4.0])
    post_residual = torch.full((1, 1, 1, 4), 0.25)
    assert hidden_states.shape == (2, 3, 5, 4)
    assert hidden_states.stride(-1) != 1

    output, residual_output = layer(hidden_states, residual, post_residual)

    expected_residual = hidden_states + residual + post_residual
    expected_output = rms_norm(
        expected_residual,
        layer.weight,
        eps=layer.variance_epsilon,
    )
    assert output.shape == hidden_states.shape
    assert residual_output.shape == hidden_states.shape
    assert output.dtype == torch.float32
    assert residual_output.dtype == torch.float32
    torch.testing.assert_close(output, expected_output)
    torch.testing.assert_close(residual_output, expected_residual)


def test_rms_norm_fused_dispatch_is_limited_to_supported_dtypes():
    cuda_half = SimpleNamespace(
        device=SimpleNamespace(type="cuda"), dtype=torch.float16
    )
    cuda_bfloat = SimpleNamespace(
        device=SimpleNamespace(type="cuda"), dtype=torch.bfloat16
    )
    cuda_float = SimpleNamespace(
        device=SimpleNamespace(type="cuda"), dtype=torch.float32
    )

    assert not modeling_layers._requires_native_rms_norm(cuda_half)
    assert not modeling_layers._requires_native_rms_norm(cuda_bfloat)
    assert modeling_layers._requires_native_rms_norm(cuda_float)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_rms_norm_flattens_fused_inputs_and_restores_residual_shape(
    monkeypatch, dtype
):
    layer = RMSNorm(4).to(dtype=dtype)
    hidden_states = torch.arange(48, dtype=dtype).reshape(2, 3, 8)[..., ::2]
    residual = torch.ones_like(hidden_states)
    post_residual = torch.full_like(hidden_states, 2)
    seen = []

    def fake_fused_backend(flattened, flattened_residual, flattened_post_residual):
        for value in (flattened, flattened_residual, flattened_post_residual):
            assert value.shape == (6, 4)
            assert value.is_contiguous()
        seen.append(flattened.dtype)
        return flattened + 3, flattened_residual + flattened_post_residual

    monkeypatch.setattr(modeling_layers, "_requires_native_rms_norm", lambda _: False)
    layer._forward_method = fake_fused_backend

    output, residual_output = layer(hidden_states, residual, post_residual)

    assert seen == [dtype]
    assert output.shape == hidden_states.shape
    assert residual_output.shape == hidden_states.shape
    torch.testing.assert_close(output, hidden_states + 3)
    torch.testing.assert_close(residual_output, residual + post_residual)
