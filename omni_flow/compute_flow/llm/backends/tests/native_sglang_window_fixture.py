"""Actual alternating full/window kernels for the SGLang cache adapter."""


def build_checkpoint(directory, tp_size):
    import torch
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
    # Mellum shares Qwen3-MoE's parameter schema and supplies actual per-layer
    # window kernels. Construct random weights with that schema; this fixture
    # tests the adapter's cold/warm invariant, not pretrained model accuracy.
    config = Qwen3MoeConfig(hidden_size=128, intermediate_size=256,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
        head_dim=64, vocab_size=128, max_position_embeddings=128,
        num_experts=2, num_experts_per_tok=1, moe_intermediate_size=64,
        mlp_only_layers=[0, 1], sliding_window=32, use_sliding_window=True,
        layer_types=['sliding_attention', 'full_attention'])
    torch.manual_seed(7)
    model = Qwen3MoeForCausalLM(config)
    model.save_pretrained(directory)
    import json
    from pathlib import Path
    path = Path(directory) / 'config.json'
    document = json.loads(path.read_text())
    document.update(architectures=['MellumForCausalLM'], sliding_window=32,
        mlp_layer_types=['dense', 'dense'],
        layer_types=['sliding_attention', 'full_attention'],
        rope_parameters={kind: dict(rope_type='default', rope_theta=10000.0)
                         for kind in ('sliding_attention', 'full_attention')})
    path.write_text(json.dumps(document))
    return model.get_input_embeddings().weight.detach().to(torch.bfloat16).clone()


def sglang_engine_kwargs(tp_size):
    if tp_size not in (1, 2):
        raise ValueError('window fixture requires TP1 or TP2')
    return dict(max_total_tokens=512, moe_runner_backend='triton')


def configure_sglang_native(config):
    # Includes both KV planes, File replicas and checkpoint arena blocks for
    # the explicit 256-token concurrent-pressure workload.
    config['registration']['max_slots'] = 32768


def configure_native(config):
    config['weights']['max_weight_bytes'] = 256 * 1024


def validate_sglang_startup(adapter):
    rows = adapter._serving_descriptors()
    assert len(rows) in (1, 2)
    for row in rows:
        fields = row['state_checkpoint_fields']
        assert fields, 'fixture did not declare actual window state'
        print('SHARED_BACKEND_WINDOW_SCHEMA', row['participant'], fields, flush=True)
