"""Tiny MLA geometry for the shared native GPU lifecycle fixture.

Generated dummy parameters exercise the real model/cache kernels, not checkpoint
accuracy. The fixture selects the generic MLA backend and its registered
hardware-compatible kernels explicitly.
"""
def configure_model(directory, tp_size):
    if tp_size not in (1, 2):
        raise ValueError('this fixture validates MLA storage at TP1 and TP2')
    from transformers import DeepseekV3Config
    config = DeepseekV3Config(
        hidden_size=128, intermediate_size=256, num_hidden_layers=1,
        num_attention_heads=8, num_key_value_heads=8,
        kv_lora_rank=512, q_lora_rank=64, qk_nope_head_dim=128,
        qk_rope_head_dim=64, v_head_dim=128, vocab_size=128,
        max_position_embeddings=128, first_k_dense_replace=1,
        n_routed_experts=2, n_shared_experts=1, num_experts_per_tok=1,
        n_group=1, topk_group=1,
        bos_token_id=0, eos_token_id=127, pad_token_id=0,
    )
    config.architectures = ['DeepseekV3ForCausalLM']
    config.save_pretrained(directory)


def engine_kwargs(tp_size):
    return {'attention_backend': 'mla'}


def request_tensors(prompt, prefix_tokens):
    return {}


def validate(result, views, prefix):
    assert len(result['output_ids']) == 2
    assert result['meta_info']['finish_reason']['type'] == 'length'
