# SPDX-License-Identifier: Apache-2.0
"""Declared pure tensor regions shared by model execution backends.

A declaration promises no request/cache mutation, MM IO, random sampling or
hidden per-call tensor inputs. Parameter/buffer layout is fixed while captured.
Only explicitly declared regions are lowered; module names never select code.
"""
from functools import wraps
import math


def tensor_graph_region(module_or_class):
    """Declare a numerical module safe for repeated capture warmup/replay."""
    module_or_class._omni_tensor_graph_region = True
    return module_or_class


def _encode(value, tensors):
    import torch
    if isinstance(value, torch.Tensor):
        key = str(len(tensors))
        tensors[key] = value
        return ('tensor', key)
    if value is None or type(value) in (str, bool, int):
        return ('literal', type(value).__name__, value)
    if type(value) is float and math.isfinite(value):
        return ('literal', 'float', value)
    if isinstance(value, (torch.dtype, torch.device)):
        return ('literal', type(value).__name__, value)
    if type(value) in (tuple, list):
        return (type(value).__name__, tuple(_encode(item, tensors) for item in value))
    if type(value) is dict and all(type(key) is str for key in value):
        return ('dict', tuple((key, _encode(value[key], tensors)) for key in sorted(value)))
    raise TypeError(f'graph region accepts tensor trees and immutable scalars, got {type(value).__name__}')


def _decode(schema, tensors):
    kind = schema[0]
    if kind == 'tensor':
        return tensors[schema[1]]
    if kind == 'literal':
        return schema[2]
    if kind == 'dict':
        return {key: _decode(value, tensors) for key, value in schema[1]}
    values = [_decode(item, tensors) for item in schema[1]]
    return tuple(values) if kind == 'tuple' else values


def _storage_signature(module):
    # A storage replacement invalidates capture even if shape is unchanged.
    # In-place weight updates with identical layout remain visible to replay.
    if not callable(getattr(module, 'named_parameters', None)):
        return ()
    return tuple((name, value.data_ptr(), tuple(value.shape), tuple(value.stride()),
                  value.dtype, value.device)
                 for name, value in (*module.named_parameters(), *module.named_buffers()))


class TensorGraphRegions:
    """One bounded graph cache across all declared regions of a loaded model.

    The supplied runner owns only graph buffers, never model weights or MM
    resources. Bind after final shared-weight layout; capture happens lazily.
    Cache-DiT decisions stay in the surrounding eager model loop.
    """
    def __init__(self, model, runner):
        from .storage_policy import require_static_storage
        require_static_storage(model)
        self.runner = runner
        self._originals = []
        self._signatures = {}
        selected = []
        for name, module in model.named_modules():
            if not getattr(module, '_omni_tensor_graph_region', False):
                continue
            # A declared parent already includes its children.
            if any(not parent or name.startswith(parent + '.') for parent, _ in selected):
                continue
            selected.append((name, module))
        if not selected:
            raise ValueError('model declares no pure tensor CUDA graph regions')
        if any(getattr(module, '_omni_graph_storage_bound', False) for _, module in selected):
            raise ValueError('model already has a graph storage binding')
        for name, module in selected:
            original = module.forward
            self._originals.append((module, original))
            for child in module.modules():
                child._omni_graph_storage_bound = True
            module.forward = self._wrap(name, module, original)

    def _wrap(self, name, module, original):
        @wraps(original)
        def forward(*args, **kwargs):
            tensors = {}
            schema = _encode((args, kwargs), tensors)
            signature = _storage_signature(module)
            previous = self._signatures.get(name)
            if previous is not None and previous != signature:
                self.runner.clear()  # Fence all old buffers before rebinding.
            self._signatures[name] = signature
            layout = tuple((key, tuple(value.shape), tuple(value.stride()),
                            value.dtype, value.device) for key, value in tensors.items())
            key = (name, module.training, schema, layout)

            def numerical(values):
                positional, keywords = _decode(schema, values)
                return original(*positional, **keywords)

            return self.runner.run(key, tensors, numerical)
        return forward

    def close(self):
        self.runner.clear()
        for module, original in self._originals:
            module.forward = original
            for child in module.modules():
                child._omni_graph_storage_bound = False
        self._originals.clear()
        self._signatures.clear()
