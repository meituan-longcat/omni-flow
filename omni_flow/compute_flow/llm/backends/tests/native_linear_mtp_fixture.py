"""Small deterministic checkpoint with real target + MTP weight tensors."""
from . import native_linear_checkpoint_fixture as base


def build_checkpoint(directory, tp_size):
    import torch
    from safetensors.torch import load_file, save_file
    embeddings = base.build_checkpoint(directory, tp_size)
    path = directory / 'model.safetensors'
    weights = load_file(path)
    for name, tensor in list(weights.items()):
        if name.startswith('model.layers.1.'):
            weights[name.replace('model.layers.1.', 'mtp.layers.0.', 1)] = tensor.clone()
    weights['mtp.norm.weight'] = weights['model.norm.weight'].clone()
    width = embeddings.shape[1]
    generator = torch.Generator().manual_seed(17)
    weights['mtp.fc.weight'] = torch.randn(width, width * 2, generator=generator) * 0.02
    weights['mtp.pre_fc_norm_embedding.weight'] = torch.zeros(width)
    weights['mtp.pre_fc_norm_hidden.weight'] = torch.zeros(width)
    save_file(weights, path, metadata={'format': 'pt'})
    return embeddings


configure_native = base.configure_native
def configure_sglang_native(config):
    base.configure_sglang_native(config)
    config['registration']['max_slots'] = 32768

engine_kwargs = base.engine_kwargs
validate_sglang_startup = base.validate_sglang_startup


def sglang_engine_kwargs(tp_size):
    result = base.sglang_engine_kwargs(tp_size)
    result.update(speculative_algorithm='EAGLE', speculative_num_steps=2,
                  speculative_eagle_topk=1, speculative_num_draft_tokens=3,
                  disable_cuda_graph=True)
    return result
