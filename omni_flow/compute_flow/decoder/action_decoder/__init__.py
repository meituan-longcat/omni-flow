"""Common robot-action decoder interface and model hook registry."""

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
    "register_action_decoder_hook",
    "registered_action_decoder_hooks",
    "transform_action_tensor",
]
