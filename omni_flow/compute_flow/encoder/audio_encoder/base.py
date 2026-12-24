"""Model-independent contracts for batched audio encoders."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Sequence, TypeAlias

import torch

from omni_flow.compute_flow.encoder.hook import EncoderHookBase
from omni_flow.compute_flow.encoder.audio_encoder.compile import AudioEncoderCompileSpec

AUDIO_ENCODER_INFO_OUTPUT = "audio_encoder_info"
AUDIO_REFERENCE_INFO_OUTPUT = "audio_reference_info"
AUDIO_REFERENCE_SCHEMA_VERSION = 1


@dataclass
class AudioEncoderBatch:
    """A collated device batch plus metadata required to split its output."""

    tensors: Dict[str, torch.Tensor]
    lengths: torch.Tensor
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def size(self) -> int:
        return int(self.lengths.numel())


@dataclass
class AudioReferenceArtifact:
    """Reusable model-owned reference-audio tensors for a downstream TTS role.

    ``tensors`` maps graph-visible output names to tensors. The contract does
    not prescribe a codec layout: hooks may publish codec codes, prompt tokens,
    speaker embeddings, or a combination of them. The downstream model hook
    interprets the names according to ``kind`` and ``metadata``. The common
    encoder role only publishes the explicitly named tensors. A graph that
    needs this descriptor must expose it through an explicit graph output.

    ``cache_key`` is an optional content-addressed identity. A safe key must
    cover the audio, relevant text/options, preprocessing configuration, and
    model revision. Cache storage and lifetime remain graph responsibilities.
    """

    tensors: Dict[str, torch.Tensor]
    kind: str = "reference_audio"
    token_count: int = 0
    frame_count: int | None = None
    cache_key: str | None = None
    reference_hash: str | None = None
    model_revision: str | None = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.tensors = dict(self.tensors)
        self.metadata = dict(self.metadata)
        self.kind = str(self.kind).strip()
        if not self.kind:
            raise ValueError("audio reference artifact kind cannot be empty")
        if self.token_count < 0:
            raise ValueError("audio reference artifact token_count cannot be negative")
        if self.frame_count is not None and self.frame_count < 0:
            raise ValueError("audio reference artifact frame_count cannot be negative")
        if not self.tensors:
            raise ValueError(
                "audio reference artifact must contain at least one tensor"
            )
        reserved = {AUDIO_ENCODER_INFO_OUTPUT, AUDIO_REFERENCE_INFO_OUTPUT}
        for name, tensor in self.tensors.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError(
                    "audio reference artifact tensor names must be non-empty"
                )
            if name in reserved:
                raise ValueError(f"audio reference tensor name {name!r} is reserved")
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(
                    f"audio reference tensor {name!r} must be torch.Tensor, "
                    f"got {type(tensor)!r}"
                )

    def detach_cpu(self) -> "AudioReferenceArtifact":
        """Return an artifact whose tensor storage is safe to publish/share."""

        return AudioReferenceArtifact(
            tensors={
                name: tensor.detach().to("cpu").contiguous()
                for name, tensor in self.tensors.items()
            },
            kind=self.kind,
            token_count=self.token_count,
            frame_count=self.frame_count,
            cache_key=self.cache_key,
            reference_hash=self.reference_hash,
            model_revision=self.model_revision,
            metadata=self.metadata,
        )

    def info(self) -> Dict[str, Any]:
        """Return the descriptor for graph-specific consumers or diagnostics."""

        result: Dict[str, Any] = {
            "schema_version": AUDIO_REFERENCE_SCHEMA_VERSION,
            "kind": self.kind,
            "token_count": int(self.token_count),
            "tensor_names": list(self.tensors),
        }
        if self.cache_key is not None:
            result["cache_key"] = self.cache_key
        if self.frame_count is not None:
            result["frame_count"] = int(self.frame_count)
        if self.reference_hash is not None:
            result["reference_hash"] = self.reference_hash
        if self.model_revision is not None:
            result["model_revision"] = self.model_revision
        if self.metadata:
            result["metadata"] = dict(self.metadata)
        return result


@dataclass
class AudioEncoderResult:
    """Per-request embedding consumed by an OmniFlow multimodal join.

    ``embedding`` remains the required primary ASR/multimodal output.
    ``metadata`` is hook-local diagnostic/splitting information and is not an
    implicit graph output. ``auxiliary`` contains explicitly named tensors
    published beside the primary embedding (for example full input IDs needed
    by a model-specific multimodal join). Hooks that also produce a TTS prompt
    can attach it without changing existing consumers. Codec-only hooks may return
    ``AudioReferenceArtifact`` from ``split`` directly.
    """

    embedding: torch.Tensor
    token_count: int
    metadata: Dict[str, Any] = field(default_factory=dict)
    reference_artifact: AudioReferenceArtifact | None = None
    auxiliary: Dict[str, torch.Tensor] = field(default_factory=dict)


AudioEncoderOutput: TypeAlias = AudioEncoderResult | AudioReferenceArtifact


def pad_last_dim(
    values: Sequence[torch.Tensor], *, value: float = 0.0, multiple: int = 1
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad tensors with identical leading dimensions along their last axis."""

    if not values:
        raise ValueError("pad_last_dim requires at least one tensor")
    if multiple < 1:
        raise ValueError("multiple must be >= 1")
    prefix = tuple(values[0].shape[:-1])
    if any(tuple(item.shape[:-1]) != prefix for item in values):
        raise ValueError("all tensors must have identical leading dimensions")
    lengths = torch.tensor([item.shape[-1] for item in values], dtype=torch.long)
    max_len = int(lengths.max().item())
    max_len = ((max_len + multiple - 1) // multiple) * multiple
    output = values[0].new_full((len(values), *prefix, max_len), value)
    for index, item in enumerate(values):
        output[index, ..., : item.shape[-1]].copy_(item)
    return output, lengths


class AudioEncoderHook(EncoderHookBase, ABC):
    """Model hook used by :class:`BatchedAudioEncoderRole`.

    ``prepare`` handles one CPU payload. ``collate`` makes one padded device
    batch, and ``forward`` must issue exactly one encoder forward for it.
    """

    model_family: str = "unknown"
    # Stateless hooks can prepare independent requests during admission.
    # Hooks that inspect or advance stream state must prepare in batch order.
    prepare_in_admission: bool = True

    def compile_specs(self) -> Sequence[AudioEncoderCompileSpec]:
        """Declare tensor-only regions eligible for startup compilation."""

        return ()

    @abstractmethod
    def prepare(self, payload: Any, options: Mapping[str, Any]) -> Any:
        """Decode and featurize one request on CPU."""

    @abstractmethod
    def collate(self, prepared: Sequence[Any]) -> AudioEncoderBatch:
        """Build one padded device batch."""

    @abstractmethod
    def forward(self, batch: AudioEncoderBatch) -> Any:
        """Run one device-side encoder forward."""

    @abstractmethod
    def split(self, output: Any, batch: AudioEncoderBatch) -> List[AudioEncoderOutput]:
        """Split a batched output in request order."""

    def graph_key(self, batch: AudioEncoderBatch) -> tuple[Any, ...] | None:
        """Return a static shape key eligible for CUDA Graph, or ``None``."""

        return None

    def graph_forward(self, tensors: Dict[str, torch.Tensor]) -> Any:
        """Tensor-only forward used during CUDA Graph capture/replay."""

        raise NotImplementedError

    async def align_async(self, inputs: Mapping[str, Any], *, resource_context) -> Mapping[str, Any]:
        """Optionally align model-specific inputs into graph-visible outputs.

        Hooks whose graphs do not use alignment need not override this method.
        resource_context borrows (memory_manager, native_request) from the
        graph call; hooks must not create or end a second request lifetime.
        """

        del inputs
        raise NotImplementedError(
            f"audio hook {type(self).__name__} does not support alignment"
        )
