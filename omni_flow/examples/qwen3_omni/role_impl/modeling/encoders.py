"""Local tensor-parallel encoder definitions for Qwen3-Omni.

Qwen3-Omni uses the same dense vision transformer and audio transformer
layouts as the independently served Qwen3-VL and Qwen3-ASR towers.  Keep the
model-specific names here while reusing those already verified definitions;
the runtime never constructs a Transformers encoder model.
"""

from __future__ import annotations

from omni_flow.examples.qwen3_asr.role_impl.modeling.audio_encoder import (
    Qwen3ASRAudioEncoder,
    Qwen3ASRAudioEncoderOutput,
)
from omni_flow.examples.qwen3_vl.role_impl.qwen3_vl_vision import (
    Qwen3VLVisionModel,
)


class Qwen3OmniAudioEncoder(Qwen3ASRAudioEncoder):
    """Qwen3-Omni audio tower with packed attention and TP linear layers."""


class Qwen3OmniVisionEncoder(Qwen3VLVisionModel):
    """Qwen3-Omni visual tower with packed attention and TP mergers."""


Qwen3OmniAudioEncoderOutput = Qwen3ASRAudioEncoderOutput


__all__ = [
    "Qwen3OmniAudioEncoder",
    "Qwen3OmniAudioEncoderOutput",
    "Qwen3OmniVisionEncoder",
]
