# SPDX-License-Identifier: Apache-2.0
"""Shared GPU acoustic frontend, PCM16 quantization, and SnakeBeta operators."""

from .frontend import (
    DeviceAudioMelFrontend,
    extract_log_mel_batched,
    quantize_pcm16,
    resample_waveforms_batched,
)
from .snake_beta import (
    SnakeBetaCoefficients,
    SnakeBetaParameters,
    fused_bias_snake_beta,
    run_fused_snake_beta,
)

__all__ = (
    "DeviceAudioMelFrontend",
    "SnakeBetaCoefficients",
    "SnakeBetaParameters",
    "extract_log_mel_batched",
    "fused_bias_snake_beta",
    "quantize_pcm16",
    "resample_waveforms_batched",
    "run_fused_snake_beta",
)
