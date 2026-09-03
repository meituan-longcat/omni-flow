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
from .action_decoder import (
    ActionDecoderBatch,
    ActionDecoderHook,
    ActionDecoderOutput,
    ActionDecoderRequest,
    ActionDecoderRole,
    create_action_decoder_hook,
    register_action_decoder_hook,
    registered_action_decoder_hooks,
)
from .depth_transformer import (
    DepthTransformerBucket,
    DepthTransformerGraphRunner,
)
from .compile import (
    DecoderCompileConfig,
    DecoderCompileResult,
    DecoderCompileRunner,
    DecoderCompileSpec,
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
    "ActionDecoderBatch",
    "ActionDecoderHook",
    "ActionDecoderOutput",
    "ActionDecoderRequest",
    "ActionDecoderRole",
    "create_action_decoder_hook",
    "register_action_decoder_hook",
    "registered_action_decoder_hooks",
    "DepthTransformerBucket",
    "DepthTransformerGraphRunner",
    "DecoderCompileConfig",
    "DecoderCompileResult",
    "DecoderCompileRunner",
    "DecoderCompileSpec",
]
