# SPDX-License-Identifier: Apache-2.0

import torch
import torch.nn as nn
import torch.nn.functional as F
import pytest
import sys
import types

import omni_flow.compute_flow.utils.modeling.layers as modeling_layers
from omni_flow.compute_flow.utils.modeling import (
    ColumnParallelLinear,
    FlashAttention3PackedAttentionBackend,
    PackedAttention,
    PackedAttentionBackend,
    materialize_packed_sequence_metadata,
    ParallelLMHead,
    ParallelPackedAttention,
    RMSNorm,
    rms_norm,
    RowParallelLinear,
    TensorParallelContext,
    VocabParallelEmbedding,
    iter_safetensor_weights,
    load_model,
    load_module_from_safetensors,
    load_module_from_torch_checkpoint,
    load_parameter,
    load_parameter_part,
    register_attention_backend,
    shared_weights_enabled,
)
from omni_flow.compute_flow.utils.modeling.loader import ModelLoadMixin
from omni_flow.compute_flow.utils.shared_weight_v2 import make_shared_weight_name


def test_column_parallel_loads_rank_local_packed_parts():
    context = TensorParallelContext(world_size=2, rank=1)
    layer = ColumnParallelLinear(
        2,
        8,
        bias=False,
        context=context,
        output_parts=(4, 4),
    )
    full = torch.arange(16, dtype=torch.float32).reshape(8, 2)
    load_parameter(layer.weight, full)
    expected = torch.cat((full[2:4], full[6:8]), dim=0)
    torch.testing.assert_close(layer.weight, expected)
    assert make_shared_weight_name("proj.weight", layer.weight).endswith(
        "dim0_rank1_of2"
    )


def test_column_parallel_loads_separate_checkpoint_parts_into_fused_shard():
    context = TensorParallelContext(world_size=2, rank=1)
    layer = ColumnParallelLinear(
        2,
        12,
        bias=False,
        context=context,
        output_parts=(4, 4, 4),
    )
    parts = [
        torch.arange(offset, offset + 8, dtype=torch.float32).reshape(4, 2)
        for offset in (0, 20, 40)
    ]
    for index, part in enumerate(parts):
        load_parameter_part(layer.weight, part, part_index=index)

    expected = torch.cat([part[2:4] for part in parts], dim=0)
    torch.testing.assert_close(layer.weight, expected)


def test_row_parallel_loads_input_shard_and_computes_local_partial():
    context = TensorParallelContext(world_size=2, rank=0)
    layer = RowParallelLinear(
        4,
        2,
        bias=False,
        context=context,
        input_is_parallel=True,
        reduce_results=False,
    )
    full = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    load_parameter(layer.weight, full)
    inputs = torch.tensor([[2.0, 3.0]])
    torch.testing.assert_close(layer(inputs), inputs @ full[:, :2].T)


def test_vocab_parallel_loader_zero_pads_last_rank():
    context = TensorParallelContext(world_size=2, rank=1)
    embedding = VocabParallelEmbedding(5, 2, context=context)
    full = torch.arange(10, dtype=torch.float32).reshape(5, 2)
    load_parameter(embedding.weight, full)
    torch.testing.assert_close(embedding.weight[:2], full[3:5])
    torch.testing.assert_close(embedding.weight[2], torch.zeros(2))


def test_load_model_switch_uses_local_path(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_SHARED_WEIGHT", "0")
    events = []

    model = load_model(
        build_model=lambda: nn.Linear(2, 2),
        load_weights=lambda value: events.append(("load", value)),
        postprocess=lambda value: events.append(("post", value)),
        weight_root="/models/tiny",
        target_device="cpu",
    )

    assert [event[0] for event in events] == ["load", "post"]
    assert all(event[1] is model for event in events)


def test_load_model_switch_routes_to_global_param_loader(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_SHARED_WEIGHT", "0")
    calls = []

    def fake_shared_loader(**kwargs):
        calls.append(kwargs)
        return "shared-model"

    monkeypatch.setattr(
        "omni_flow.compute_flow.utils.shared_weight_v2.load_model_shared",
        fake_shared_loader,
    )

    class DirectManager:
        acquire_device_load_lock = lambda *args, **kwargs: None
        release_device_load_lock = lambda *args, **kwargs: None
        alloc_shared_weight = lambda *args, **kwargs: None
        mark_shared_weight_loaded = lambda *args, **kwargs: None
        get_shared_weight = lambda *args, **kwargs: None

    direct_manager = DirectManager()
    result = load_model(
        build_model=lambda: nn.Linear(2, 2),
        load_weights=lambda model: None,
        weight_root="/models/tiny",
        target_device="cpu",
        manager=direct_manager,
        shared_weights=True,
    )

    assert result == "shared-model"
    assert calls[0]["weight_root"] == "/models/tiny"
    assert calls[0]["manager"].params_manager is direct_manager


def test_explicit_switch_overrides_global_value(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_SHARED_WEIGHT", "1")
    assert shared_weights_enabled(False) is False
    monkeypatch.setenv("OMNI_FLOW_SHARED_WEIGHT", "0")
    assert shared_weights_enabled(True) is True


def test_model_config_switch_overrides_environment(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_SHARED_WEIGHT", "1")

    class Owner(ModelLoadMixin):
        config = {"shared_weights": False}

    owner = Owner()
    owner.initialize_model_loader(None)
    model = owner.load_managed_model(
        build_model=lambda: nn.Linear(2, 2),
        load_weights=lambda value: None,
        weight_root="/models/tiny",
        target_device="cpu",
    )
    assert isinstance(model, nn.Linear)


def test_role_backend_params_switch_overrides_outer_config(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_SHARED_WEIGHT", "1")

    class Owner(ModelLoadMixin):
        config = {"backend_params": {"shared_weights": False}}
        backend_params = {"shared_weights": False}

    owner = Owner()
    owner.initialize_model_loader(None)
    model = owner.load_managed_model(
        build_model=lambda: nn.Linear(2, 2),
        load_weights=lambda value: None,
        weight_root="/models/tiny",
        target_device="cpu",
    )
    assert isinstance(model, nn.Linear)


def test_parallel_lm_head_loads_vocab_shard_and_padding():
    context = TensorParallelContext(world_size=2, rank=1)
    head = ParallelLMHead(5, 2, bias=True, context=context)
    weight = torch.arange(10, dtype=torch.float32).reshape(5, 2)
    bias = torch.arange(5, dtype=torch.float32)
    load_parameter(head.weight, weight)
    load_parameter(head.bias, bias)

    hidden = torch.tensor([[2.0, 3.0]])
    expected = F.linear(
        hidden,
        torch.cat((weight[3:5], torch.zeros(1, 2))),
        torch.tensor([3.0, 4.0, 0.0]),
    )
    torch.testing.assert_close(head(hidden), expected)


def test_parallel_lm_head_can_tie_embedding_weight():
    context = TensorParallelContext()
    embedding = VocabParallelEmbedding(7, 4, context=context)
    head = ParallelLMHead(7, 4, context=context).tie_weights(embedding)
    assert head.weight is embedding.weight


def test_sdpa_packed_attention_matches_per_sequence_reference():
    torch.manual_seed(1)
    query = torch.randn(5, 4, 8)
    key = torch.randn(5, 2, 8)
    value = torch.randn(5, 2, 8)
    attention = PackedAttention(8, backend="sdpa", device="cpu")
    output = attention(query, key, value, (2, 3))

    expanded_key = key.repeat_interleave(2, dim=1)
    expanded_value = value.repeat_interleave(2, dim=1)
    expected = []
    offset = 0
    for length in (2, 3):
        end = offset + length
        expected.append(
            F.scaled_dot_product_attention(
                query[offset:end].transpose(0, 1).unsqueeze(0),
                expanded_key[offset:end].transpose(0, 1).unsqueeze(0),
                expanded_value[offset:end].transpose(0, 1).unsqueeze(0),
                dropout_p=0.0,
                scale=8**-0.5,
            )
            .squeeze(0)
            .transpose(0, 1)
        )
        offset = end
    torch.testing.assert_close(output, torch.cat(expected))


def test_packed_sequence_metadata_has_explicit_batch_lifetime():
    first = materialize_packed_sequence_metadata(
        (2, 3), token_count=5, device=torch.device("cpu")
    )
    second = materialize_packed_sequence_metadata(
        (2, 3), token_count=5, device=torch.device("cpu")
    )

    assert second is not first
    assert materialize_packed_sequence_metadata(
        first, token_count=5, device=torch.device("cpu")
    ) is first
    assert first.cu_seqlens.tolist() == [0, 2, 5]
    assert first.max_seqlen == 3


def test_fa3_backend_uses_precomputed_packed_metadata(monkeypatch):
    captured = {}

    def fake_flash_attention(query, key, value, **kwargs):
        del key, value
        captured.update(kwargs)
        return query.clone()

    parent = types.ModuleType("sgl_kernel")
    flash_attn = types.ModuleType("sgl_kernel.flash_attn")
    flash_attn.flash_attn_varlen_func = fake_flash_attention
    parent.flash_attn = flash_attn
    monkeypatch.setitem(sys.modules, "sgl_kernel", parent)
    monkeypatch.setitem(sys.modules, "sgl_kernel.flash_attn", flash_attn)

    query = torch.randn(5, 2, 8)
    metadata = materialize_packed_sequence_metadata(
        (2, 3), token_count=5, device=query.device
    )
    output = FlashAttention3PackedAttentionBackend().forward(
        query,
        query,
        query,
        metadata,
        causal=False,
        scale=8**-0.5,
    )

    torch.testing.assert_close(output, query)
    assert captured["cu_seqlens_q"] is metadata.cu_seqlens
    assert captured["cu_seqlens_k"] is metadata.cu_seqlens
    assert captured["max_seqlen_q"] == 3
    assert captured["max_seqlen_k"] == 3


def test_flash_attention_backend_uses_precomputed_cu_seqlens(monkeypatch):
    from omni_flow.compute_flow.utils.modeling.attention import (
        FlashAttentionPackedAttentionBackend,
    )

    captured = {}

    def fake_flash_attention(**kwargs):
        captured.update(kwargs)
        return kwargs["qkv"][:, 0].clone()

    parent = types.ModuleType("flash_attn")
    interface = types.ModuleType("flash_attn.flash_attn_interface")
    interface.flash_attn_varlen_qkvpacked_func = fake_flash_attention
    parent.flash_attn_interface = interface
    monkeypatch.setitem(sys.modules, "flash_attn", parent)
    monkeypatch.setitem(sys.modules, "flash_attn.flash_attn_interface", interface)

    query = torch.randn(5, 2, 8)
    metadata = materialize_packed_sequence_metadata(
        (2, 3), token_count=5, device=query.device
    )
    output = FlashAttentionPackedAttentionBackend().forward(
        query,
        query,
        query,
        metadata,
        causal=False,
        scale=8**-0.5,
    )

    torch.testing.assert_close(output, query)
    assert captured["cu_seqlens"] is metadata.cu_seqlens
    assert captured["max_seqlen"] == 3


def test_attention_registry_supports_accelerator_plugins():
    class DoubleBackend(PackedAttentionBackend):
        name = "test_double"

        def forward(self, query, key, value, sequence_lengths, *, causal, scale):
            del key, value, sequence_lengths, causal, scale
            return query * 2

    register_attention_backend("test_double", DoubleBackend, replace=True)
    attention = PackedAttention(4, backend="test_double", device="cpu")
    query = torch.ones(2, 1, 4)
    torch.testing.assert_close(attention(query, query, query, (2,)), query * 2)


def test_explicit_triton_backend_does_not_silently_fallback_on_cpu():
    with pytest.raises(RuntimeError, match="unavailable"):
        PackedAttention(8, backend="triton", device="cpu")


def test_flashinfer_backend_builds_element_offsets_for_packed_batch(monkeypatch):
    from omni_flow.compute_flow.utils.modeling.attention import (
        FlashInferPackedAttentionBackend,
    )

    captured = {}

    def fake_prefill(query, key, value, scale, workspace, **kwargs):
        del key, value, scale, workspace
        captured.update(kwargs)
        return torch.zeros_like(query), None

    parent = types.ModuleType("flashinfer")
    prefill = types.ModuleType("flashinfer.prefill")
    prefill.cudnn_batch_prefill_with_kv_cache = fake_prefill
    parent.prefill = prefill
    monkeypatch.setitem(sys.modules, "flashinfer", parent)
    monkeypatch.setitem(sys.modules, "flashinfer.prefill", prefill)

    backend = FlashInferPackedAttentionBackend(workspace_bytes=1)
    query = torch.randn(5, 4, 8)
    key = torch.randn(5, 2, 8)
    value = torch.randn(5, 2, 8)
    output = backend.forward(
        query,
        key,
        value,
        (2, 3),
        causal=False,
        scale=8**-0.5,
    )

    assert output.shape == query.shape
    assert captured["batch_offsets_q"].reshape(-1).tolist() == [0, 64, 160]
    assert captured["batch_offsets_k"].reshape(-1).tolist() == [0, 32, 80]
    assert captured["batch_offsets_v"].reshape(-1).tolist() == [0, 32, 80]
    assert captured["actual_seq_lens_q"].reshape(-1).tolist() == [2, 3]


def test_flashinfer_workspace_is_shared_across_layers_on_one_stream():
    from omni_flow.compute_flow.utils.modeling.attention import (
        FlashInferPackedAttentionBackend,
    )

    first = FlashInferPackedAttentionBackend(workspace_bytes=16)
    second = FlashInferPackedAttentionBackend(workspace_bytes=16)
    first_workspace = first._workspace_for(torch.device("cpu"))
    second_workspace = second._workspace_for(torch.device("cpu"))
    assert first_workspace.data_ptr() == second_workspace.data_ptr()


def test_parallel_attention_declares_packed_qkv_and_row_shards():
    context = TensorParallelContext(world_size=2, rank=1)
    attention = ParallelPackedAttention(
        hidden_size=8,
        num_heads=4,
        context=context,
        attention_backend="sdpa",
        device="cpu",
        dtype=torch.float32,
    )
    full_qkv = torch.arange(24 * 8, dtype=torch.float32).reshape(24, 8)
    full_proj = torch.arange(8 * 8, dtype=torch.float32).reshape(8, 8)
    load_parameter(attention.qkv.weight, full_qkv)
    load_parameter(attention.proj.weight, full_proj)

    expected_qkv = torch.cat((full_qkv[4:8], full_qkv[12:16], full_qkv[20:24]), dim=0)
    torch.testing.assert_close(attention.qkv.weight, expected_qkv)
    torch.testing.assert_close(attention.proj.weight, full_proj[:, 4:8])


def test_indexed_checkpoint_opens_only_shards_matching_prefix(tmp_path):
    import json

    from safetensors.torch import save_file

    selected = tmp_path / "selected.safetensors"
    save_file({"vae.weight": torch.arange(4).reshape(2, 2)}, selected)
    # The unrelated shard deliberately does not exist. Prefix resolution must
    # happen from the index before files are opened.
    index = {
        "weight_map": {
            "vae.weight": selected.name,
            "language_model.weight": "missing-unrelated.safetensors",
        }
    }
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(index), encoding="utf-8"
    )

    weights = dict(
        iter_safetensor_weights(tmp_path, prefixes="vae.", strip_prefix=True)
    )
    assert tuple(weights) == ("weight",)
    torch.testing.assert_close(weights["weight"], torch.arange(4).reshape(2, 2))


def test_load_module_from_standalone_safetensors_prefix(tmp_path):
    from safetensors.torch import save_file

    checkpoint = tmp_path / "decoder.safetensors"
    expected_weight = torch.arange(4, dtype=torch.float32).reshape(2, 2)
    expected_bias = torch.tensor([4.0, 5.0])
    save_file(
        {
            "image_decoder.weight": expected_weight,
            "image_decoder.bias": expected_bias,
            "other.weight": torch.ones(1),
        },
        checkpoint,
    )
    module = nn.Linear(2, 2)
    report = load_module_from_safetensors(
        module, checkpoint, prefix="image_decoder.", strict=True
    )

    torch.testing.assert_close(module.weight, expected_weight)
    torch.testing.assert_close(module.bias, expected_bias)
    assert report.tensor_count == 2
    assert report.checkpoint_files == (str(checkpoint),)
    assert not report.missing_keys
    assert not report.unexpected_keys


def test_load_module_from_torch_checkpoint_selects_decoder_only(tmp_path):
    checkpoint = tmp_path / "codec.pth"
    expected_weight = torch.arange(4, dtype=torch.float32).reshape(2, 2)
    expected_bias = torch.tensor([4.0, 5.0])
    torch.save(
        {
            "decoder.weight": expected_weight,
            "decoder.bias": expected_bias,
            "encoder.weight": torch.ones(1),
        },
        checkpoint,
    )
    module = nn.Linear(2, 2)
    report = load_module_from_torch_checkpoint(
        module, checkpoint, prefix="decoder.", strict=True
    )

    torch.testing.assert_close(module.weight, expected_weight)
    torch.testing.assert_close(module.bias, expected_bias)
    assert report.tensor_count == 2
    assert report.checkpoint_files == (str(checkpoint),)


def test_rms_norm_is_dtype_stable_and_checkpoint_compatible():
    layer = RMSNorm(4, eps=1e-6).to(dtype=torch.bfloat16)
    inputs = torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.bfloat16)
    output = layer(inputs)
    expected = inputs.float() * torch.rsqrt(
        inputs.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6
    )

    assert output.dtype == torch.bfloat16
    assert tuple(layer.state_dict()) == ("weight",)
    torch.testing.assert_close(output.float(), expected, atol=0.02, rtol=0.02)


def test_rms_norm_can_round_before_weight_like_llama_reference():
    inputs = torch.tensor([[1000.0, -3.0, 2.0, 1.0]], dtype=torch.bfloat16)
    weight = torch.tensor([[0.009, 0.02, -0.03, 0.04]], dtype=torch.bfloat16)
    normalized = inputs.float() * torch.rsqrt(
        inputs.float().pow(2).mean(dim=-1, keepdim=True) + 1e-5
    )
    expected = weight * normalized.to(torch.bfloat16)

    actual = rms_norm(
        inputs,
        weight,
        eps=1e-5,
        cast_normalized_before_weight=True,
    )

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_rms_norm_uses_sglang_backend_when_available():
    from sglang.srt.layers.layernorm import RMSNorm as SGLangRMSNorm

    assert issubclass(RMSNorm, SGLangRMSNorm)
    layer = RMSNorm(4, elementwise_affine=False)
    inputs = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    assert layer.state_dict() == {}
    torch.testing.assert_close(
        layer(inputs), rms_norm(inputs, eps=layer.variance_epsilon)
    )


def test_rms_norm_without_affine_moves_identity_weight_with_module():
    layer = RMSNorm(4, elementwise_affine=False)

    assert "weight" in dict(layer.named_buffers())
    assert layer.state_dict() == {}
    layer.to(dtype=torch.bfloat16)

    assert layer.weight.dtype == torch.bfloat16
    assert layer(torch.ones(1, 4, dtype=torch.bfloat16)).dtype == torch.bfloat16


def test_rms_norm_supports_batch_invariant_epsilon_contract():
    inputs = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    layer = RMSNorm(4, eps=0.25, eps_outside_sqrt=True)
    expected = inputs / (
        torch.sqrt(inputs.pow(2).mean(dim=-1, keepdim=True)) + 0.25
    )

    torch.testing.assert_close(layer(inputs), expected)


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
    cuda_half = types.SimpleNamespace(
        device=types.SimpleNamespace(type="cuda"), dtype=torch.float16
    )
    cuda_bfloat = types.SimpleNamespace(
        device=types.SimpleNamespace(type="cuda"), dtype=torch.bfloat16
    )
    cuda_float = types.SimpleNamespace(
        device=types.SimpleNamespace(type="cuda"), dtype=torch.float32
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
