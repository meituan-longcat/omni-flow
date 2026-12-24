# SPDX-License-Identifier: Apache-2.0
"""Model construction contracts and explicitly requested numerical components.

Importing topology or backend contracts must not import numerical layers.
Some exported components are still SGLang-backed; they load only when requested.
"""
from importlib import import_module

_EXPORTS = {
    name: module
    for module, names in {
        'backend': ('ModelBackend', 'ModelParallelBinding', 'get_model_backend', 'model_forward',
            'resolve_parallel_binding', 'tensor_parallel_context',),
        'layers': ('ColumnParallelLinear', 'ParallelLMHead', 'RMSNorm', 'rms_norm',
            'RowParallelLinear', 'VocabParallelEmbedding',),
        'attention': ('FlashAttention3PackedAttentionBackend', 'PackedAttention',
            'PackedAttentionBackend', 'PackedSequenceInput', 'PackedSequenceMetadata',
            'ParallelPackedAttention', 'create_attention_backend',
            'materialize_packed_sequence_metadata', 'use_packed_sequence_metadata',
            'register_attention_backend',),
        'loader': ('ModelLoadMixin', 'load_model', 'shared_weights_enabled',),
        'checkpoint': ('ModuleLoadReport', 'iter_safetensor_weights',
            'load_module_from_safetensors', 'load_module_from_torch_checkpoint',
            'load_safetensor_state_dict', 'load_torch_state_dict',),
        'module': ('ParallelModule',),
        'weights': ('ParameterShard', 'load_named_weights', 'load_parameter',
            'load_parameter_part',),
        'parallel': ('TensorParallelContext',),
    }.items()
    for name in names
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    try:
        module = _EXPORTS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    value = getattr(import_module(f".{module}", __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
