"""Common VAE/image decoder contracts and diffusion integration."""

from .base import (
    ImageDecoderBatch,
    ImageDecoderOutput,
    ImageDecoderRequest,
    ImageDecoderRole,
    VaeDecoderBatch,
    VaeDecoderOutput,
    VaeDecoderRequest,
    VaeDecoderRole,
    save_image,
)
from .diffusion import DiffusionVaeDecoderRole, configure_vae_memory_format

__all__ = [
    "DiffusionVaeDecoderRole",
    "configure_vae_memory_format",
    "ImageDecoderBatch",
    "ImageDecoderOutput",
    "ImageDecoderRequest",
    "ImageDecoderRole",
    "VaeDecoderOutput",
    "VaeDecoderBatch",
    "VaeDecoderRequest",
    "VaeDecoderRole",
    "save_image",
]
