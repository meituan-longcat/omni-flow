"""MTP acceptance workload: tied output rows make greedy tokens deterministic."""
from .native_linear_mtp_fixture import (
    configure_native, configure_sglang_native, engine_kwargs,
    sglang_engine_kwargs, validate_sglang_startup,
)
from . import native_linear_mtp_fixture as base


def build_checkpoint(directory, tp_size):
    from safetensors.torch import load_file, save_file
    embeddings = base.build_checkpoint(directory, tp_size)
    path = directory / 'model.safetensors'
    weights = load_file(path)
    head = weights['lm_head.weight']
    weights['lm_head.weight'] = head[:1].expand_as(head).contiguous()
    save_file(weights, path, metadata={'format': 'pt'})
    return embeddings
