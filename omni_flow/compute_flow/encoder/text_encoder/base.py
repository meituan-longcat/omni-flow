"""Model-independent contracts for dynamically batched text encoders."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence

import torch

from omni_flow.compute_flow.encoder.hook import EncoderHookBase


@dataclass
class TextEncoderBatch:
    prompts: List[str]
    lengths: torch.Tensor
    tensors: Dict[str, torch.Tensor] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def size(self) -> int:
        return len(self.prompts)


@dataclass
class TextEncoderResult:
    """One request's graph-visible tensors and pre-flattening shapes."""

    tensors: Dict[str, torch.Tensor]
    original_shapes: Dict[str, List[int]] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


class TextEncoderHook(EncoderHookBase, ABC):
    """Text model boundary owned by the common batching/cache role."""

    @abstractmethod
    def prepare(self, payload: Any, options) -> str:
        """Normalize one prompt without touching the accelerator."""

    @abstractmethod
    def collate(self, prepared: Sequence[str]) -> TextEncoderBatch:
        """Create one prompt batch."""

    @abstractmethod
    def forward(self, batch: TextEncoderBatch) -> Any:
        """Encode all prompts in one model forward per configured encoder."""

    @abstractmethod
    def split(
        self, output: Any, batch: TextEncoderBatch
    ) -> List[TextEncoderResult]:
        """Restore request order while preserving a singleton batch axis."""

    def graph_key(self, batch: TextEncoderBatch):
        return None

    def graph_forward(self, tensors: Dict[str, torch.Tensor]):
        raise NotImplementedError


__all__ = ["TextEncoderBatch", "TextEncoderHook", "TextEncoderResult"]
