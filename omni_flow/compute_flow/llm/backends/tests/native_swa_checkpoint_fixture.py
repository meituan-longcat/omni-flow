"""Random checkpoint for full/sliding attention native working-set admission."""
def build_checkpoint(directory, tp_size):
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM
    config = Qwen3Config(hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=1, num_key_value_heads=1, head_dim=64, vocab_size=128,
        max_position_embeddings=128, sliding_window=32, use_sliding_window=True,
        layer_types=['full_attention', 'sliding_attention'],
        architectures=['Qwen3ForCausalLM'])
    torch.manual_seed(7)
    model = Qwen3ForCausalLM(config)
    model.save_pretrained(directory)
    return model.get_input_embeddings().weight.detach().to(torch.bfloat16).clone()


def engine_kwargs(tp_size):
    if tp_size != 1:
        raise ValueError('hybrid working-set fixture currently requires TP1')
    return {"max_total_tokens": 512}
