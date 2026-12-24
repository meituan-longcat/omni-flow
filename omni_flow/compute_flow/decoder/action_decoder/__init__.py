"""Common robot-action decoder interface and model hook registry."""

from omni_flow.compute_flow.utils.graph_io import (
    parse_optional_json_mapping,
    unwrap_singleton,
)
from .base import (
    ActionDecoderBatch,
    ActionDecoderHook,
    ActionDecoderOutput,
    ActionDecoderRequest,
)
from .normalization import transform_action_tensor
from .registry import (
    create_action_decoder_hook,
    register_action_decoder_hook,
    registered_action_decoder_hooks,
)
from .role import ActionDecoderRole

__all__ = [
    "ActionDecoderBatch",
    "ActionDecoderHook",
    "ActionDecoderOutput",
    "ActionDecoderRequest",
    "ActionDecoderRole",
    "create_action_decoder_hook",
    "parse_optional_json_mapping",
    "register_action_decoder_hook",
    "registered_action_decoder_hooks",
    "transform_action_tensor",
    "unwrap_singleton",
]
