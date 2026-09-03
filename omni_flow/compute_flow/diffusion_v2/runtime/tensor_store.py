# SPDX-License-Identifier: Apache-2.0
"""Process-local tensor handles used at the graph/V2 runtime boundary."""

from __future__ import annotations

from threading import RLock
from typing import Any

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
        self._values: dict[str, Any] = {}
        self._generations: dict[str, str] = {}
        self._lock = RLock()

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
        with self._lock:
            if handle_id in self._values:
                raise RuntimeTensorStoreError(
                    f"tensor handle already exists: {handle_id}"
                )
            self._values[handle_id] = value
            self._generations[handle_id] = generation.digest
        return TensorHandle(
            handle_id,
            ArtifactSpec(name, kind, self._shape(value), self._dtype(value)),
            self._device(value),
            ownership=Ownership.OWNED if owned else Ownership.BORROWED,
            ready_fence=FenceRef(
                f"ready:{handle_id}", sequence, producer=self.producer
            ),
            nbytes=self._nbytes(value),
        )

    def resolve(self, handle: TensorHandle) -> Any:
        if not isinstance(handle, TensorHandle):
            raise RuntimeTensorStoreError("resolve requires TensorHandle")
        with self._lock:
            try:
                return self._values[handle.handle_id]
            except KeyError as exc:
                raise RuntimeTensorStoreError(
                    f"tensor handle is not live: {handle.handle_id}"
                ) from exc

    def release(self, handle: TensorHandle, *, reason: str) -> None:
        del reason
        if not isinstance(handle, TensorHandle):
            raise RuntimeTensorStoreError("release requires TensorHandle")
        with self._lock:
            self._values.pop(handle.handle_id, None)
            self._generations.pop(handle.handle_id, None)

    def release_generation(self, generation: RequestGeneration) -> int:
        if not isinstance(generation, RequestGeneration):
            raise RuntimeTensorStoreError("generation is invalid")
        with self._lock:
            handles = tuple(
                handle_id
                for handle_id, digest in self._generations.items()
                if digest == generation.digest
            )
            for handle_id in handles:
                self._values.pop(handle_id, None)
                self._generations.pop(handle_id, None)
            return len(handles)


__all__ = (
    "RuntimeTensorStore",
    "RuntimeTensorStoreError",
)
