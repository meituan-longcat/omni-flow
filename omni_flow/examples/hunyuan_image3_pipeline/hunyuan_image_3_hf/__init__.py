# HunyuanImage-3.0: A Powerful Native Multimodal Model for T2T, T2I, TI2T, TI2I
"""
HunyuanImage-3.0 Package

This package provides the implementation of HunyuanImage-3.0, a unified multimodal model
that supports multiple generation tasks:
- Text-to-Text: Text generation from text prompts
- Text-to-Image: Image generation from text prompts
- Text & Image to Text: Text generation from text and image inputs
- Text & Image to Image: Image generation from text and image inputs
"""

from .configuration_hunyuan_image_3 import *
# VAE/processor actors do not require the monolithic HF language model.  Some
# deployments intentionally install only the encoder attention backends, so an
# incomplete optional flash_attn package must not make these independent
# submodules unimportable.
try:
    from .modeling_hunyuan_image_3 import *
except ImportError as exc:
    if "flash_attn" not in str(exc):
        raise
from .autoencoder_kl_3d import *
from .image_processor import *
from .siglip2 import *
from .tokenization_hunyuan_image_3 import *
