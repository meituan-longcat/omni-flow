"""Two dense MLA stages for native PP resource tests, not checkpoint accuracy."""
import json
import torch

_cold_embedding = None

def configure_model(directory, tp_size):
    from .native_mla_fixture import configure_model as configure
    from transformers import DeepseekV3Config
    configure(directory, tp_size)
    config = DeepseekV3Config.from_pretrained(directory)
    config.num_hidden_layers = config.first_k_dense_replace = 2
    config.save_pretrained(directory)


def engine_kwargs(tp_size):
    return dict(attention_backend='mla', chunked_prefill_size=64,
        request_cache_config=json.dumps(dict(
            request_cache_name_dtype_dim=['sequence_input_ids,int32,1',
                'sequence_hash_ids,int32,1', 'input_embs,bfloat16,128'],
            request_cache_input_names=[])))


def request_tensors(prompt, prefix_tokens):
    return dict(outputs={
        'sequence_input_ids': torch.full((1, 1), -1, dtype=torch.int32),
        'sequence_hash_ids': torch.full((1, 1), -1, dtype=torch.int32),
        'input_embs': torch.full((1, 128), float('nan'), dtype=torch.bfloat16)})


def validate(result, views, prefix):
    global _cold_embedding
    assert len(result['output_ids']) == 1
    assert result['meta_info']['finish_reason']['type'] == 'length'
    expected = torch.tensor(result['output_ids'], dtype=torch.int32).reshape(1, 1)
    torch.testing.assert_close(views['outputs', 'sequence_input_ids'], expected)
    torch.testing.assert_close(views['outputs', 'sequence_hash_ids'], expected)
    embedding = views['outputs', 'input_embs']
    assert torch.isfinite(embedding).all(), 'first-stage embedding output was not written'
    if prefix:
        torch.testing.assert_close(embedding, _cold_embedding, atol=0, rtol=0)
    else:
        _cold_embedding = embedding.clone()
