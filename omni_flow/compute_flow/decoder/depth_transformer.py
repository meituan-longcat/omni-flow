"""Shared graph runtime for autoregressive multi-codebook decoder heads.

Depth transformers (LongCat-Next's audio/image heads and Moshi's Depformer)
run a short, fixed-shape autoregressive loop after the temporal language model.
The model family owns that loop; this module owns its capture/replay lifecycle.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Hashable

import torch

from .graph import DecoderGraphBucket, StaticDecoderGraphRunner


@dataclass(frozen=True)
class DepthTransformerBucket(DecoderGraphBucket):
    """Stable graph key shared by depth-transformer implementations."""

    variant: Hashable | None = None


class DepthTransformerGraphRunner(StaticDecoderGraphRunner):
    """Capture static tensor inputs and replay a model-owned codebook loop.

    ``forward`` must depend only on the supplied tensor mapping and immutable
    module state. Python request objects, dynamic shapes, and host-side tensor
    construction stay outside this boundary. Capture failure is bucket-local
    and transparently falls back to eager execution.
    """

    pass


__all__ = ["DepthTransformerBucket", "DepthTransformerGraphRunner"]
