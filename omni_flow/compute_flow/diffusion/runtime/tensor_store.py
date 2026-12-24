# SPDX-License-Identifier: Apache-2.0
"""Process-local tensor handles used at the graph/V2 runtime boundary."""

from __future__ import annotations

from typing import Any
from omni_flow_data_flow_v2_native import NativeOwnedValues, NativeOwnedValuesError

from ..artifacts import (
    ArtifactKind,
    ArtifactSpec,
    FenceRef,
    Ownership,
    TensorHandle,
)
from ..identity import RequestGeneration, stable_digest


class RuntimeTensorStoreError(RuntimeError):
    pass


class RuntimeTensorStore:
    """Own framework tensors without placing them in immutable contracts.

    Canonical requests and output frames carry only ``TensorHandle`` values.
    Actual tensors remain process-local and are released explicitly after the
    graph boundary copies them into MemoryManager-owned output storage.
    """

    def __init__(self, *, producer: str) -> None:
        if not isinstance(producer, str) or not producer:
            raise RuntimeTensorStoreError("producer must be non-empty")
        self.producer = producer
        self._native = NativeOwnedValues()

    @staticmethod
    def _shape(value: Any) -> tuple[int, ...]:
        try:
            return tuple(int(item) for item in value.shape)
        except (AttributeError, TypeError, ValueError) as exc:
            raise RuntimeTensorStoreError("stored value must expose a shape") from exc

    @staticmethod
    def _dtype(value: Any) -> str:
        dtype = getattr(value, "dtype", None)
        if dtype is None:
            raise RuntimeTensorStoreError("stored value must expose a dtype")
        return str(dtype).removeprefix("torch.")

    @staticmethod
    def _device(value: Any) -> str:
        device = getattr(value, "device", None)
        return "cpu" if device is None else str(device)

    @staticmethod
    def _nbytes(value: Any) -> int:
        element_size = getattr(value, "element_size", None)
        numel = getattr(value, "numel", None)
        if not callable(element_size) or not callable(numel):
            raise RuntimeTensorStoreError(
                "stored tensor must expose element_size() and numel()"
            )
        return int(element_size()) * int(numel())

    def put(
        self,
        generation: RequestGeneration,
        *,
        name: str,
        kind: ArtifactKind,
        value: Any,
        sequence: int = 0,
        owned: bool = True,
    ) -> TensorHandle:
        if not isinstance(generation, RequestGeneration):
            raise RuntimeTensorStoreError("tensor requires RequestGeneration")
        if not isinstance(name, str) or not name:
            raise RuntimeTensorStoreError("tensor name must be non-empty")
        handle_id = "diffusion-v2-tensor:" + stable_digest(
            "diffusion-v2/runtime-tensor",
            generation,
            name,
            sequence,
            self._shape(value),
            self._dtype(value),
        )
        handle = TensorHandle(
            handle_id,
            ArtifactSpec(name, kind, self._shape(value), self._dtype(value)),
            self._device(value),
            ownership=Ownership.OWNED if owned else Ownership.BORROWED,
            ready_fence=FenceRef(
                f"ready:{handle_id}", sequence, producer=self.producer
            ),
            nbytes=self._nbytes(value),
        )
        # Validate the complete descriptor before transferring retention.
        try:
            self._native.insert(handle_id, generation.digest, value)
        except NativeOwnedValuesError as exc:
            raise RuntimeTensorStoreError(str(exc)) from exc
        return handle

    def resolve(self, handle: TensorHandle) -> Any:
        if not isinstance(handle, TensorHandle):
            raise RuntimeTensorStoreError("resolve requires TensorHandle")
        value = self._native.get(handle.handle_id)
        if value is None:
            raise RuntimeTensorStoreError(f"tensor handle is not live: {handle.handle_id}")
        return value

    def release(self, handle: TensorHandle, *, reason: str) -> None:
        del reason
        if not isinstance(handle, TensorHandle):
            raise RuntimeTensorStoreError("release requires TensorHandle")
        self._native.remove(handle.handle_id)

    def release_generation(self, generation: RequestGeneration) -> int:
        if not isinstance(generation, RequestGeneration):
            raise RuntimeTensorStoreError("generation is invalid")
        return self._native.remove_group(generation.digest)


__all__ = (
    "RuntimeTensorStore",
    "RuntimeTensorStoreError",
)
