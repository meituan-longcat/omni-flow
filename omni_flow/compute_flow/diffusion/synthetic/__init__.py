# SPDX-License-Identifier: Apache-2.0
"""Non-production synthetic vertical slice for diffusion V2 validation."""

from .runtime import (
    SYNTHETIC_MODEL_ID,
    SyntheticDiffusionRole,
    SyntheticRuntimeError,
    make_synthetic_request,
)

__all__ = (
    "SYNTHETIC_MODEL_ID",
    "SyntheticDiffusionRole",
    "SyntheticRuntimeError",
    "make_synthetic_request",
)
