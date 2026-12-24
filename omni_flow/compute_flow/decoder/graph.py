"""Device-neutral graph-runner extension point for decoders."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from threading import RLock
from omni_flow.compute_flow.utils.cuda_graph import (
    BoundedKeys, CapturedGraph as _CapturedCudaGraph, capture_tensor_graph,
    replay_tensor_graph, drain_graph, inputs_match, DeviceGraphCacheBase,
)
from omni_flow.compute_flow.utils.device import get_device_backend
from typing import Any, Callable, Dict, Hashable, Mapping, Protocol, Sequence

import torch

from omni_flow.compute_flow.utils.modeling.attention import (
    PackedSequenceMetadata,
    materialize_packed_sequence_metadata,
    use_packed_sequence_metadata,
)

logger = logging.getLogger(__name__)


class DecoderGraphRunner(Protocol):
    @property
    def captured_keys(self) -> tuple[Hashable, ...]: ...

    @property
    def disabled_keys(self) -> tuple[Hashable, ...]: ...

    def is_captured(self, key: Hashable | None) -> bool: ...

    def capture(
        self,
        key: Hashable,
        tensors: Mapping[str, torch.Tensor],
        forward: Callable[[Mapping[str, torch.Tensor]], Any],
    ) -> bool: ...

    def run(
        self,
        key: Hashable | None,
        tensors: Mapping[str, torch.Tensor],
        forward: Callable[[Mapping[str, torch.Tensor]], Any],
    ) -> Any: ...


@dataclass(frozen=True)
class DecoderGraphBucket:
    """Common static-graph key for decoder subgraphs."""

    family: str
    task: str
    batch_size: int
    variant: Hashable | None = None

    def __post_init__(self) -> None:
        if not self.family or not self.task:
            raise ValueError("decoder graph family and task must be non-empty")
        if self.batch_size <= 0:
            raise ValueError("decoder graph batch_size must be positive")


class StaticDecoderGraphRunner:
    """Shared validated capture/replay lifecycle for decoder subgraphs.

    Depformer/depth-transformer loops and audio codec decoders differ only in
    their bucket definitions and tensor-only forwards. Device graph ownership,
    input validation, bucket-local fallback, and replay live here.
    """

    def __init__(
        self,
        device: torch.device | str,
        *,
        enabled: bool,
        warmup_steps: int = 2,
        graph_runner: DecoderGraphRunner | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.enabled = bool(enabled)
        self._runner = graph_runner or create_decoder_graph_runner(
            self.device,
            enabled=self.enabled,
            warmup_steps=warmup_steps,
        )
        self._packed_sequence_metadata: Dict[
            Hashable, PackedSequenceMetadata
        ] = {}

    @property
    def captured_keys(self) -> tuple[Hashable, ...]:
        return self._runner.captured_keys

    @property
    def disabled_keys(self) -> tuple[Hashable, ...]:
        return self._runner.disabled_keys

    def is_captured(self, bucket: Hashable | None) -> bool:
        return self._runner.is_captured(bucket)

    def prepare_packed_sequence_inputs(
        self,
        bucket: Hashable,
        tensors: Mapping[str, torch.Tensor],
        sequence_lengths: Sequence[int],
        *,
        token_count: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """Add bucket-owned packed-attention metadata as graph inputs.

        The metadata allocation happens before capture and is reused by every
        replay of the bucket. During the forward, ``PackedAttention`` consumes
        the cloned static tensors through a context-local binding.
        """

        self._validate_inputs(tensors)
        collisions = PackedSequenceMetadata.GRAPH_KEYS.intersection(tensors)
        if collisions:
            raise ValueError(
                "decoder graph inputs use reserved packed-attention names: "
                f"{sorted(collisions)}"
            )
        lengths = tuple(int(value) for value in sequence_lengths)
        expected_tokens = (
            sum(lengths) if token_count is None else int(token_count)
        )
        device = next(iter(tensors.values())).device
        metadata = self._packed_sequence_metadata.get(bucket)
        if metadata is None:
            metadata = materialize_packed_sequence_metadata(
                lengths,
                token_count=expected_tokens,
                device=device,
            )
            self._packed_sequence_metadata[bucket] = metadata
        elif (
            metadata.sequence_lengths != lengths
            or metadata.token_count != expected_tokens
            or metadata.cu_seqlens.device != device
        ):
            raise ValueError(
                f"decoder graph bucket {bucket!r} already owns packed layout "
                f"{metadata.sequence_lengths} on {metadata.cu_seqlens.device}; "
                f"cannot replace it with {lengths} on {device}"
            )
        return {**tensors, **metadata.to_graph_tensors()}

    @staticmethod
    def _validate_inputs(tensors: Mapping[str, torch.Tensor]) -> None:
        if not tensors:
            raise ValueError("decoder graph inputs cannot be empty")
        for name, value in tensors.items():
            if not isinstance(name, str) or not name:
                raise ValueError("decoder graph input names must be non-empty")
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"decoder graph input {name!r} must be a tensor")

    def _bind_packed_sequence_forward(self, bucket, tensors, forward):
        metadata = self._packed_sequence_metadata.get(bucket)
        graph_keys = PackedSequenceMetadata.GRAPH_KEYS.intersection(tensors)
        if metadata is None:
            if graph_keys:
                raise ValueError(
                    "packed-attention graph tensors must be registered with "
                    "prepare_packed_sequence_inputs"
                )
            return forward
        missing = PackedSequenceMetadata.GRAPH_KEYS.difference(tensors)
        if missing:
            raise ValueError(
                f"decoder graph bucket {bucket!r} is missing packed-attention "
                f"inputs: {sorted(missing)}"
            )

        def bound_forward(values):
            current = PackedSequenceMetadata.from_graph_tensors(
                metadata.sequence_lengths, values
            )
            with use_packed_sequence_metadata(current):
                return forward(values)

        return bound_forward

    def capture(self, bucket, tensors, forward) -> bool:
        self._validate_inputs(tensors)
        prepared_forward = self._bind_packed_sequence_forward(
            bucket, tensors, forward
        )
        return self._runner.capture(bucket, tensors, prepared_forward)

    def run(self, bucket, tensors, forward) -> Any:
        self._validate_inputs(tensors)
        prepared_forward = self._bind_packed_sequence_forward(
            bucket, tensors, forward
        )
        return self._runner.run(bucket, tensors, prepared_forward)

    def clear(self) -> None:
        clear_fn = getattr(self._runner, "clear", None)
        if callable(clear_fn):
            clear_fn()
        self._packed_sequence_metadata.clear()


class EagerDecoderGraphRunner:
    """Portable fallback used when a device has no registered graph runner."""

    captured_keys: tuple[Hashable, ...] = ()
    disabled_keys: tuple[Hashable, ...] = ()

    def is_captured(self, key: Hashable | None) -> bool:
        del key
        return False

    def capture(self, key, tensors, forward) -> bool:
        del key, tensors, forward
        return False

    def run(self, key, tensors, forward):
        del key
        return forward(tensors)

    def clear(self) -> None:
        return None


class DeviceDecoderGraphRunner(DeviceGraphCacheBase):
    """Device-neutral capture/replay runner backed by ``DeviceBackend``."""

    device_type: str | None = None

    def __init__(
        self,
        *,
        enabled: bool = False,
        warmup_steps: int = 2,
        device_type: str | None = None,
    ) -> None:
        super().__init__(
            enabled=enabled,
            warmup_steps=warmup_steps,
            disabled_capacity=128,
        )
        if device_type is not None:
            self.device_type = str(device_type).strip().lower()

    def _resolve_batch_device(
        self, tensors: Mapping[str, torch.Tensor]
    ) -> torch.device | None:
        return self.resolve_single_accelerator_device(
            tensors, expected_device_type=self.device_type
        )

    def run(self, key, tensors, forward):
        with self._lock:
            return self._run(key, tensors, forward)

    def capture(self, key, tensors, forward):
        with self._lock:
            return self._capture_key(key, tensors, forward)

    def _run(self, key, tensors, forward):
        if (
            not self.enabled
            or key is None
            or key in self._disabled_keys
        ):
            return forward(tensors)
        device = self._resolve_batch_device(tensors)
        if device is None:
            return forward(tensors)
        backend = get_device_backend(device)
        if (
            not backend.supports_graph_capture()
            or backend.is_current_stream_capturing(device)
        ):
            return forward(tensors)
        captured = self._graphs.get(key)
        if captured is None:
            return forward(tensors)
        if not inputs_match(captured, tensors):
            drain_graph(captured)
            self._graphs.pop(key, None)
            self._disabled_keys.add(key)
            return forward(tensors)
        return replay_tensor_graph(captured, tensors)

    def _capture_key(self, key, tensors, forward) -> bool:
        if not self.enabled or key in self._disabled_keys:
            return False
        if key in self._graphs:
            return True
        device = self._resolve_batch_device(tensors)
        if device is None:
            return False
        backend = get_device_backend(device)
        if not backend.supports_graph_capture():
            return False
        try:
            # Static buffers must remain ordinary tensors. Inference tensors
            # cannot be updated later from a graph replay launched outside
            # InferenceMode, and they can also poison a parent runtime's next
            # CUDA graph capture (for example SGLang's model graph buckets).
            with torch.no_grad():
                self._graphs[key] = self._capture(tensors, forward)
        except Exception:
            self._disabled_keys.add(key)
            logger.exception(
                "decoder %s Graph capture failed for key=%r; using eager",
                device.type.upper(),
                key,
            )
            return False
        logger.info("captured decoder %s Graph key=%r", device.type.upper(), key)
        return True

    def _capture(self, tensors, forward) -> _CapturedCudaGraph:
        return capture_tensor_graph(tensors, forward, warmup_steps=self.warmup_steps)


class DecoderCUDAGraphRunner(DeviceDecoderGraphRunner):
    """CUDA specialization of :class:`DeviceDecoderGraphRunner`."""

    device_type = "cuda"


class DecoderNPUGraphRunner(DeviceDecoderGraphRunner):
    """Ascend NPU specialization of :class:`DeviceDecoderGraphRunner`."""

    device_type = "npu"


GraphRunnerFactory = Callable[..., DecoderGraphRunner]
_GRAPH_RUNNERS: Dict[str, GraphRunnerFactory] = {}


def register_decoder_graph_runner(
    device_type: str, factory: GraphRunnerFactory | None = None
):
    """Register a graph runner factory for one accelerator type."""

    key = str(device_type).strip().lower()
    if not key:
        raise ValueError("decoder graph-runner device type cannot be empty")

    def decorator(candidate: GraphRunnerFactory) -> GraphRunnerFactory:
        # Registration is intentionally replaceable: editable installs and
        # pytest import modes can reload a plugin class, and deployments may
        # install a vendor-optimized runner after the built-in fallback.
        _GRAPH_RUNNERS[key] = candidate
        return candidate

    return decorator(factory) if factory is not None else decorator


def create_decoder_graph_runner(
    device: torch.device,
    *,
    enabled: bool,
    **kwargs: Any,
) -> DecoderGraphRunner:
    if not enabled:
        return EagerDecoderGraphRunner()
    factory = _GRAPH_RUNNERS.get(device.type)
    if factory is None:
        try:
            if get_device_backend(device).supports_graph_capture():
                return DeviceDecoderGraphRunner(
                    enabled=True, device_type=device.type, **kwargs
                )
        except ValueError:
            pass
        return EagerDecoderGraphRunner()
    return factory(enabled=True, **kwargs)


register_decoder_graph_runner("cuda", DecoderCUDAGraphRunner)
register_decoder_graph_runner("npu", DecoderNPUGraphRunner)


__all__ = [
    "DecoderGraphBucket",
    "DecoderGraphRunner",
    "DecoderCUDAGraphRunner",
    "DecoderNPUGraphRunner",
    "DeviceDecoderGraphRunner",
    "EagerDecoderGraphRunner",
    "StaticDecoderGraphRunner",
    "create_decoder_graph_runner",
    "register_decoder_graph_runner",
]
