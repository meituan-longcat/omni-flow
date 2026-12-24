"""Shared decoder runtimes.

Model-independent decoder lifecycle, transport and output handling live here.
Model-specific hooks and role subclasses stay with their examples.
"""

from .graph import (
    DecoderCUDAGraphRunner,
    DecoderGraphBucket,
    DecoderGraphRunner,
    DecoderNPUGraphRunner,
    EagerDecoderGraphRunner,
    StaticDecoderGraphRunner,
    create_decoder_graph_runner,
    register_decoder_graph_runner,
)
from .depth_transformer import (
    DepthTransformerBucket,
    DepthTransformerGraphRunner,
)
from omni_flow.compute_flow.utils.torch_compile import (
    DecoderCompileConfig,
    DecoderCompileResult,
    DecoderCompileRunner,
    DecoderCompileSpec,
)

_ACTION_EXPORTS = (
    "ActionDecoderBatch", "ActionDecoderHook", "ActionDecoderOutput",
    "ActionDecoderRequest", "ActionDecoderRole", "create_action_decoder_hook",
    "register_action_decoder_hook", "registered_action_decoder_hooks",
)

__all__ = [
    "DecoderGraphRunner",
    "DecoderGraphBucket",
    "DecoderCUDAGraphRunner",
    "DecoderNPUGraphRunner",
    "EagerDecoderGraphRunner",
    "StaticDecoderGraphRunner",
    "create_decoder_graph_runner",
    "register_decoder_graph_runner",
    *_ACTION_EXPORTS,
    "DepthTransformerBucket",
    "DepthTransformerGraphRunner",
    "DecoderCompileConfig",
    "DecoderCompileResult",
    "DecoderCompileRunner",
    "DecoderCompileSpec",
]


def __getattr__(name):
    # Graph-only consumers do not need action transport or Control Flow startup.
    if name in _ACTION_EXPORTS:
        from . import action_decoder
        value = getattr(action_decoder, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
