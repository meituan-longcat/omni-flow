"""MiniCPM-o decoder model definitions."""

from .token2wav import (
    MiniCPMToken2WavModules,
    load_token2wav_weights,
    prepare_token2wav_modules,
    wrap_token2wav_runtime,
)

__all__ = [
    "MiniCPMToken2WavModules",
    "load_token2wav_weights",
    "prepare_token2wav_modules",
    "wrap_token2wav_runtime",
]
