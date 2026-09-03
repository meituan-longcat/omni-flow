"""Model-independent contracts for batched continuous-action encoders."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Sequence

import torch

from omni_flow.compute_flow.encoder.hook import EncoderHookBase


@dataclass
class ActionEncoderBatch:
    """One homogeneous action batch and the metadata needed to split it."""

    tensors: Dict[str, torch.Tensor]
    lengths: torch.Tensor
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def size(self) -> int:
        return int(self.lengths.numel())


@dataclass
class ActionEncoderResult:
    """One model-ready action sequence and explicitly named side tensors."""

    embedding: torch.Tensor
    token_count: int
    auxiliary: Dict[str, torch.Tensor] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


class ActionEncoderHook(EncoderHookBase, ABC):
    """Boundary between Compute Flow batching and one action representation."""

    model_family = "action"

    @abstractmethod
    def prepare(self, payload: Any, options: Mapping[str, Any]) -> Any:
        """Validate and normalize one CPU-side ``[T,D]`` payload."""

    @abstractmethod
    def collate(self, prepared: Sequence[Any]) -> ActionEncoderBatch:
        """Build one padded device batch."""

    @abstractmethod
    def forward(self, batch: ActionEncoderBatch) -> Any:
        """Run exactly one device-side encoder forward."""

    @abstractmethod
    def split(
        self, output: Any, batch: ActionEncoderBatch
    ) -> List[ActionEncoderResult]:
        """Split the output in request order."""

    def graph_key(self, batch: ActionEncoderBatch) -> tuple[Any, ...] | None:
        return None

    def graph_forward(self, tensors: Dict[str, torch.Tensor]) -> Any:
        raise NotImplementedError


__all__ = ["ActionEncoderBatch", "ActionEncoderHook", "ActionEncoderResult"]
