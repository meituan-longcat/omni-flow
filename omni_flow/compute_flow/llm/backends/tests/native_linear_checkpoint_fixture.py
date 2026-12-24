"""Random checkpoint exercising native full/linear attention working sets."""


def build_checkpoint(directory, tp_size):
    import torch
    from transformers import Qwen3_5MoeTextConfig, Qwen3_5MoeForCausalLM

    config = Qwen3_5MoeTextConfig(
        hidden_size=128, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=1, head_dim=64, vocab_size=128,
        max_position_embeddings=128, linear_conv_kernel_dim=4,
        linear_key_head_dim=32, linear_value_head_dim=32,
        linear_num_key_heads=tp_size, linear_num_value_heads=2,
        moe_intermediate_size=64, shared_expert_intermediate_size=64,
        num_experts=2, num_experts_per_tok=1,
        layer_types=['linear_attention', 'full_attention'],
        architectures=['Qwen3_5MoeForCausalLM'])
    torch.manual_seed(7)
    model = Qwen3_5MoeForCausalLM(config)
    model.save_pretrained(directory)
    return model.get_input_embeddings().weight.detach().to(torch.bfloat16).clone()


def engine_kwargs(tp_size):
    if tp_size != 1:
        raise ValueError('hybrid working-set fixture currently requires TP1')
    # Eight physical parents cover private padding plus disjoint full KV and rotating input/live
    # state. Exercise the registered Triton MoE path used by CPU-built tests.
    return {'moe_backend': 'triton', 'max_total_tokens': 2048}


def configure_native(config):
    # Packed projection weights exceed the generic fixture's 64 KiB item cap.
    config['weights']['max_weight_bytes'] = 256 * 1024


def configure_sglang_native(config):
    # 2048 token rows in each K/V component, state planes, and weight pools
    # require 4484 registered slots; preserve the existing 64 MiB byte bound.
    # Explicit test bound also admits a 512-row KV pool with a 16x File tier.
    config['registration']['max_slots'] = 32768


def sglang_engine_kwargs(tp_size):
    if tp_size not in (1, 2):
        raise ValueError('linear working-set fixture requires TP1 or TP2')
    # Matches the explicit [linear_attention, full_attention] fixture layers.
    # The installed Transformers config omits the interval consumed by SGLang.
    return dict(moe_runner_backend='triton', max_total_tokens=2048,
                max_mamba_cache_size=16,
                json_model_override_args='{"full_attention_interval": 2}')


def validate_sglang_startup(adapter):
    rows = adapter._serving_descriptors()
    assert len(rows) in (1, 2)
    for row in rows:
        fields = row['state_checkpoint_fields']
        assert len(fields) == 2, fields  # One linear layer's conv and temporal state.
        assert all(spec['dtype'] in ('bf16', 'f32') and spec['shape']
                   and all(type(n) is int and n > 0 for n in spec['shape'])
                   for spec in fields.values()), fields
        print('SHARED_BACKEND_STATE_SCHEMA', row['participant'], fields, flush=True)
