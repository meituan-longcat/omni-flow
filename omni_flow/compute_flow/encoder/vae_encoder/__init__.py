"""Hook-backed VAE encoder contracts and runtime."""

from .base import VaeEncoderBatch, VaeEncoderHook, VaeEncoderResult
from .registry import create_vae_encoder_hook, register_vae_encoder_hook
from .role import BatchedVaeEncoderRole

__all__ = [
    "BatchedVaeEncoderRole",
    "VaeEncoderBatch",
    "VaeEncoderHook",
    "VaeEncoderResult",
    "create_vae_encoder_hook",
    "register_vae_encoder_hook",
]
