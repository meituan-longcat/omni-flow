"""Tiny real attention fixture with more TP ranks than canonical KV heads."""
def configure_model(directory, tp_size):
    from transformers import Qwen3Config
    config = Qwen3Config(hidden_size=128, intermediate_size=256,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
        head_dim=64, vocab_size=128, max_position_embeddings=128)
    config.architectures = ['Qwen3ForCausalLM']
    config.save_pretrained(directory)


def engine_kwargs(tp_size):
    return {}


def request_tensors(prompt, prefix_tokens):
    return {}


def validate(result, views, prefix):
    assert len(result['output_ids']) == 2
    assert result['meta_info']['finish_reason']['type'] == 'length'
