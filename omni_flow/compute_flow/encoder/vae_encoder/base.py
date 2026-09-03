"""Model-independent contracts for VAE image encoders."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Sequence

import torch

from omni_flow.compute_flow.encoder.hook import EncoderHookBase


@dataclass
class VaeEncoderBatch:
    """A collated VAE batch plus request-order split metadata."""

    tensors: Dict[str, torch.Tensor]
    lengths: torch.Tensor
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def size(self) -> int:
        return int(self.lengths.numel())


@dataclass
class VaeEncoderResult:
    """One model-ready embedding sequence and its explicit token grid.

    Raw convolutional latents needed for edit initialization are named
    auxiliary tensors; the primary output is always ready for LLM joining.
    """

    embeddings: torch.Tensor
    spatial_shapes: torch.Tensor
    token_count: int
    auxiliary: Dict[str, torch.Tensor] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


class VaeEncoderHook(EncoderHookBase, ABC):
    """Boundary between the common VAE actor and one model implementation."""

    model_family = "unknown"

    @abstractmethod
    def prepare(self, payload: Any, options: Mapping[str, Any]) -> Any:
        """Decode, resize and normalize one image on CPU."""

    @abstractmethod
    def collate(self, prepared: Sequence[Any]) -> VaeEncoderBatch:
        """Build one batch; implementations may group mixed resolutions."""

    @abstractmethod
    def forward(self, batch: VaeEncoderBatch) -> Any:
        """Run VAE encode and any model-specific projection."""

    @abstractmethod
    def split(self, output: Any, batch: VaeEncoderBatch) -> List[VaeEncoderResult]:
        """Restore request order."""

    def graph_key(self, batch: VaeEncoderBatch) -> tuple[Any, ...] | None:
        """Return a static graph bucket, or ``None`` for eager execution."""

        return None

    def graph_forward(self, tensors: Dict[str, torch.Tensor]) -> Any:
        raise NotImplementedError
