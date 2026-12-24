"""Hook contract for model-specific streaming codec decoders."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, List, Mapping, Sequence

import torch

from omni_flow.compute_flow.utils.device import DeviceBoundMixin
from omni_flow.compute_flow.utils.modeling import ModelLoadMixin
from omni_flow.compute_flow.utils.torch_compile import DecoderCompileSpec

from .types import AudioDecoderBatch, AudioDecoderResult, BatchKey, CodecChunk


@dataclass(frozen=True)
class AudioDecoderGraphSpec:
    """One static input shape to capture before serving starts."""

    key: BatchKey
    tensors: Mapping[str, torch.Tensor]


class AudioDecoderHook(DeviceBoundMixin, ModelLoadMixin, ABC):
    """Model adapter used by the common streaming decoder engine.

    Stream state is deliberately opaque to the engine. A hook may use a
    dataclass, dictionary, model cache object, or any other mutable value.
    Implementations must not retain batch-local tensors after ``apply_result``
    unless they intentionally own their lifetime.
    """

    model_family: str = "unknown"

    def __init__(
        self,
        model_path: str,
        *,
        device: torch.device,
        dtype: torch.dtype,
        config: Mapping[str, Any] | None = None,
        weight_manager=None,
        tp_group=None,
        parallel_binding=None,
    ) -> None:
        self.model_path = model_path
        self.initialize_device(device)
        self.dtype = dtype
        self.config = dict(config or {})
        self.initialize_model_loader(weight_manager, tp_group=tp_group,
                                     parallel_binding=parallel_binding)

    async def materialize_context_media(self, context: Mapping[str, Any]) -> Mapping[str, Any]:
        """Consume localized media via native async IO before worker computation.

        Return owned values without media references. The role retains the
        native request lease through this call, then releases it before begin.
        """
        raise ValueError("decoder hook does not support media in its context")

    @abstractmethod
    def create_state(self, context: Mapping[str, Any]) -> Any:
        """Create private state before the first codec chunk arrives."""

    @abstractmethod
    def batch_key(self, chunk: CodecChunk, state: Any) -> BatchKey:
        """Return a compatibility key; only equal keys share a device batch."""

    @abstractmethod
    def collate(
        self, chunks: Sequence[CodecChunk], states: Sequence[Any]
    ) -> AudioDecoderBatch:
        """Pad/collate chunks and stream context into one device batch."""

    @abstractmethod
    def decode_batch(self, batch: AudioDecoderBatch) -> Any:
        """Run one eager model forward for the complete batch."""

    @abstractmethod
    def split(self, output: Any, batch: AudioDecoderBatch) -> List[AudioDecoderResult]:
        """Split output in exactly the same order as ``collate`` inputs."""

    def apply_result(
        self, state: Any, chunk: CodecChunk, result: AudioDecoderResult
    ) -> None:
        """Commit hook-specific cache/overlap changes after a successful batch."""

    def finalize(self, state: Any) -> AudioDecoderResult | None:
        """Flush buffered PCM for a final chunk, if any."""

        return None

    def abort(self, state: Any) -> None:
        """Release hook-owned resources after cancellation or expiration."""

    def graph_key(self, batch: AudioDecoderBatch) -> BatchKey | None:
        """Return a static accelerator-graph bucket key, or ``None``."""

        return None

    def compile_specs(self) -> Sequence[DecoderCompileSpec]:
        """Declare tensor callables eligible for startup-time compilation."""

        return ()

    def cuda_graph_capture_specs(
        self, max_batch_size: int
    ) -> Sequence[AudioDecoderGraphSpec]:
        """Deprecated CUDA-named alias for existing model hooks."""

        return ()

    def graph_capture_specs(
        self, max_batch_size: int
    ) -> Sequence[AudioDecoderGraphSpec]:
        """Declare static graph inputs for the selected device runner.

        Existing hooks overriding ``cuda_graph_capture_specs`` continue to
        work. New accelerator-neutral hooks should override this method.
        """

        return self.cuda_graph_capture_specs(max_batch_size)

    def graph_forward(self, tensors: Mapping[str, torch.Tensor]) -> Any:
        """Tensor-only forward used for accelerator graph capture/replay."""

        raise NotImplementedError

    def reset_after_graph_capture(self) -> None:
        """Restore mutable model state after startup graph warmup/capture."""
