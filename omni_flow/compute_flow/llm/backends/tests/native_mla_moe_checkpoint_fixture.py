"""Real tiny DeepSeek checkpoint for distributed MLA/MoE lifecycle validation.

Random initialized weights test actual loading and execution, not pretrained
model accuracy. The same checkpoint is used for TP and attention-replica runs.
"""


def build_checkpoint(directory, tp_size, *, context_length=128, num_hidden_layers=1):
    import torch
    from transformers import DeepseekV3Config, DeepseekV3ForCausalLM

    if tp_size not in (1, 2):
        raise ValueError('this fixture supports TP1/TP2 with eight attention heads')
    config = DeepseekV3Config(
        hidden_size=128, intermediate_size=256, moe_intermediate_size=128,
        num_hidden_layers=num_hidden_layers, num_attention_heads=8, num_key_value_heads=8,
        kv_lora_rank=512, q_lora_rank=64, qk_nope_head_dim=128,
        qk_rope_head_dim=64, v_head_dim=128, vocab_size=128,
        max_position_embeddings=context_length, first_k_dense_replace=0,
        moe_layer_freq=1, topk_method='noaux_tc',
        n_routed_experts=2, n_shared_experts=1, num_experts_per_tok=1,
        n_group=1, topk_group=1, routed_scaling_factor=1.0,
        bos_token_id=0, eos_token_id=127, pad_token_id=0,
        architectures=['DeepseekV3ForCausalLM'])
    torch.manual_seed(7)
    model = DeepseekV3ForCausalLM(config)
    model.save_pretrained(directory)
    return model.get_input_embeddings().weight.detach().to(torch.bfloat16).clone()


def engine_kwargs(tp_size):
    return {'attention_backend': 'mla', 'moe_backend': 'triton'}


def configure_native(config):
    # The compressed MLA projection is larger than the dense fixture's item cap.
    # kv_b_proj: 8 heads * (128 key + 128 value) * 512 rank * 2 BF16 bytes.
    config['weights']['max_weight_bytes'] = 4 * 1024 * 1024
