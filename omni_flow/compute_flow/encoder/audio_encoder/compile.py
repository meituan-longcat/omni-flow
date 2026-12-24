"""Audio-encoder names for the shared startup ``torch.compile`` lifecycle.

The implementation is intentionally shared with decoder regions: both use
model-owned tensor callables, one startup warmup, state reset, and eager
fallback.  Modality-specific aliases keep hook APIs and diagnostics clear.
"""

from omni_flow.compute_flow.utils.torch_compile import (
    DecoderCompileConfig as AudioEncoderCompileConfig,
    DecoderCompileResult as AudioEncoderCompileResult,
    DecoderCompileRunner as AudioEncoderCompileRunner,
    DecoderCompileSpec as AudioEncoderCompileSpec,
)

__all__ = [
    "AudioEncoderCompileConfig",
    "AudioEncoderCompileResult",
    "AudioEncoderCompileRunner",
    "AudioEncoderCompileSpec",
]
