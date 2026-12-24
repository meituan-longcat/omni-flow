"""Inference-only tensor regions backed by the existing bounded graph owner."""
from __future__ import annotations
import math
import logging
import torch
from omni_flow.compute_flow.utils.compile import CUDAGraphBucketRunner
from omni_flow.compute_flow.utils.compile_config import CompileConfig, CompileMode
from omni_flow.compute_flow.utils.device import get_device_backend


class TensorRegion:
    """Read-only tensor arguments and immutable scalar layout; no hidden state/RNG/IO.

    The caller owns frozen weights and must clear after physical compute drain.
    All non-tensor values and tensor metadata participate in the bucket key.
    """
    def __init__(self, target, config):
        self.target = target
        policy = CompileConfig.from_mapping(config)
        if policy.mode is not CompileMode.CUDA_GRAPH:
            raise ValueError('tensor_graph requires cuda_graph mode')
        self.runner = CUDAGraphBucketRunner(policy)

    def __call__(self, *args, **kwargs):
        if torch.is_grad_enabled():
            raise RuntimeError('tensor graph regions require inference/no_grad execution')
        tensors = {}
        def pack(value):
            if isinstance(value, torch.Tensor):
                name = str(len(tensors)); tensors[name] = value
                return ('tensor', name, tuple(value.shape), tuple(value.stride()), str(value.dtype), str(value.device))
            if type(value) is tuple:
                return ('tuple', tuple(pack(item) for item in value))
            if type(value) is dict and all(type(key) is str for key in value):
                return ('dict', tuple((key, pack(item)) for key, item in value.items()))
            if value is None or type(value) in (bool, int, str) or type(value) is float and math.isfinite(value):
                return ('scalar', type(value), value)
            raise TypeError(f'unsupported tensor region layout value: {type(value)!r}')
        tree = pack((args, kwargs))
        devices = {value.device for value in tensors.values()}
        if not tensors or len(devices) != 1:
            raise ValueError('tensor region requires tensor inputs on one accelerator device')
        device = next(iter(devices))
        if device.type == 'cpu':
            raise ValueError('tensor region requires tensor inputs on one accelerator device')
        backend = get_device_backend(device)
        if not backend.supports_graph_capture():
            raise ValueError(f'tensor region requires a graph-capable accelerator device, got {device.type!r}')
        if backend.is_current_stream_capturing(device):
            raise RuntimeError('tensor region cannot nest inside another device graph capture')
        def unpack(node, values):
            kind = node[0]
            if kind == 'tensor': return values[node[1]]
            if kind == 'scalar': return node[2]
            if kind == 'tuple': return tuple(unpack(item, values) for item in node[1])
            return {key: unpack(item, values) for key, item in node[1]}
        def forward(values):
            positional, keyword = unpack(tree, values)
            return self.target(*positional, **keyword)
        before = self.runner.capture_count
        try:
            return self.runner.run(tree, tensors, forward)
        except Exception:
            logging.getLogger(__name__).exception(
                'tensor region failed: captures=%d buckets=%r requested=%r',
                self.runner.capture_count, self.runner.captured_keys, tree)
            raise
        finally:
            if self.runner.capture_count != before:
                logging.getLogger(__name__).info(
                    'tensor region capture: count=%d key=%r', self.runner.capture_count, tree)

    def clear(self):
        self.runner.clear()
