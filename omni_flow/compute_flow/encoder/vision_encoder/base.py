"""Model-independent contracts for dynamically batched vision encoders."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Sequence

import torch

from omni_flow.compute_flow.encoder.hook import EncoderHookBase


@dataclass
class VisionEncoderBatch:
    """One packed device batch and the metadata required to split it."""

    tensors: Dict[str, torch.Tensor]
    token_lengths: torch.Tensor
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def size(self) -> int:
        return int(self.token_lengths.numel())


@dataclass
class VisionEncoderResult:
    """One request's visual tokens plus model-specific side tensors."""

    embedding: torch.Tensor
    token_count: int
    auxiliary: Dict[str, torch.Tensor] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


class VisionEncoderHook(EncoderHookBase, ABC):
    """Boundary between OmniFlow batching and a model-family implementation.

    ``prepare`` is request-local, may run on CPU or the configured processor
    device, and may be called concurrently for different requests. ``collate``
    packs all prepared requests, while
    ``forward`` must issue one device-side encoder forward.
    Packed variable-length encoders should concatenate patches and carry
    cumulative sequence metadata instead of padding every image to the largest
    resolution in the batch.
    """

    model_family: str = "unknown"
    supported_processor_accelerators: tuple[str, ...] = ()
    processor_device = torch.device("cpu")

    @abstractmethod
    def prepare(self, payload: Any, options: Mapping[str, Any]) -> Any:
        """Decode and featurize one payload without mutating shared state."""

    @abstractmethod
    def collate(self, prepared: Sequence[Any]) -> VisionEncoderBatch:
        """Pack prepared items into one model input batch."""

    @abstractmethod
    def forward(self, batch: VisionEncoderBatch) -> Any:
        """Run exactly one device-side vision encoder forward."""

    @abstractmethod
    def split(
        self, output: Any, batch: VisionEncoderBatch
    ) -> List[VisionEncoderResult]:
        """Split packed output in the same order as ``prepared``."""

    def graph_key(self, batch: VisionEncoderBatch) -> tuple[Any, ...] | None:
        """Static-shape key for the generic graph runner, or ``None``.

        Hooks whose model owns CUDA Graph capture return ``None`` and enable
        capture inside ``forward``.
        """

        return None

    def graph_forward(self, tensors: Dict[str, torch.Tensor]) -> Any:
        """Tensor-only forward used by the optional generic graph runner."""

        raise NotImplementedError

    def prepared_token_count(self, prepared_item: Any) -> int | None:
        """Optional fast token-count query from a prepared item before ViT forward.

        Enables two-level encoder caching (`inspect_meta` -> `encode`) without
        running device ViT inference during the first-stage routing probe.
        """

        return None


def split_by_lengths(value: torch.Tensor, lengths: Sequence[int]) -> List[torch.Tensor]:
    """Split a packed first dimension and fail on stale length metadata."""

    normalized = [int(length) for length in lengths]
    if any(length < 0 for length in normalized):
        raise ValueError("packed token lengths must be non-negative")
    if sum(normalized) != int(value.shape[0]):
        raise ValueError(
            f"packed tensor has {value.shape[0]} rows but lengths sum to "
            f"{sum(normalized)}"
        )
    return list(value.split(normalized, dim=0))


IMAGE_GRID_THW_KEY = "image_grid_thw"
VIDEO_GRID_THW_KEY = "video_grid_thw"


def merged_token_lengths(grid_thw: torch.Tensor, spatial_merge_size: int) -> torch.Tensor:
    """Return post-merger token counts for packed 3D ``[T, H, W]`` vision grids."""
    grid = torch.as_tensor(grid_thw, dtype=torch.long).reshape(-1, 3)
    divisor = int(spatial_merge_size) ** 2
    raw = grid.prod(dim=1)
    if torch.any(raw % divisor):
        raise ValueError(
            f"grid_thw must be divisible by spatial_merge_size^2={divisor}: "
            f"{grid.tolist()}"
        )
    return raw // divisor


def split_main_and_deepstack(
    embedding: torch.Tensor, *, hidden_size: int, deepstack_count: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split packed ``[main, deepstack_0, ...]`` embeddings along the last dimension."""
    expected = int(hidden_size) * (1 + int(deepstack_count))
    if embedding.ndim != 2 or int(embedding.shape[1]) != expected:
        raise ValueError(
            f"packed vision output must be [tokens,{expected}], got "
            f"{tuple(embedding.shape)}"
        )
    return embedding[:, :hidden_size], embedding[:, hidden_size:]
