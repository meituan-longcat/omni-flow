# SPDX-License-Identifier: Apache-2.0
"""Explicit lazy registries for model adapters and leaf executors."""

from __future__ import annotations

from collections.abc import Callable
from threading import RLock

from .backbone.protocol import BackboneExecutor
from .components import ComponentHandle
from .domains import ExecutionDomainSpec
from .models.adapter import ModelAdapter


class RegistryError(ValueError):
    """Raised for duplicate, missing, or dishonest registrations."""


ModelAdapterFactory = Callable[[], ModelAdapter]
ExecutorFactory = Callable[
    [ExecutionDomainSpec, tuple[ComponentHandle, ...]], BackboneExecutor
]


class DiffusionRegistry:
    """Process-local registration; imports remain explicit at composition time."""

    def __init__(self) -> None:
        self._model_factories: dict[tuple[str, str], ModelAdapterFactory] = {}
        self._executor_factories: dict[tuple[str, str], ExecutorFactory] = {}
        self._model_instances: dict[tuple[str, str], ModelAdapter] = {}
        self._frozen = False
        self._lock = RLock()

    def register_model(
        self, model_id: str, revision: str, factory: ModelAdapterFactory
    ) -> None:
        if not callable(factory):
            raise RegistryError("model factory must be callable")
        key = model_id, revision
        with self._lock:
            self._require_mutable()
            if key in self._model_factories:
                raise RegistryError(f"duplicate model registration: {key!r}")
            self._model_factories[key] = factory

    def register_executor(
        self, backend_id: str, version: str, factory: ExecutorFactory
    ) -> None:
        if not callable(factory):
            raise RegistryError("executor factory must be callable")
        key = backend_id, version
        with self._lock:
            self._require_mutable()
            if key in self._executor_factories:
                raise RegistryError(f"duplicate executor registration: {key!r}")
            self._executor_factories[key] = factory

    def freeze(self) -> None:
        with self._lock:
            self._frozen = True

    def _require_mutable(self) -> None:
        if self._frozen:
            raise RegistryError("registry is frozen")

    def model(self, model_id: str, revision: str) -> ModelAdapter:
        key = model_id, revision
        with self._lock:
            if key in self._model_instances:
                return self._model_instances[key]
            try:
                factory = self._model_factories[key]
            except KeyError as exc:
                raise RegistryError(f"model is not registered: {key!r}") from exc
            adapter = factory()
            if (
                adapter.manifest.model_id != model_id
                or adapter.manifest.model_revision != revision
            ):
                raise RegistryError(
                    "model factory manifest does not match registration"
                )
            self._model_instances[key] = adapter
            return adapter

    def executor(
        self,
        domain: ExecutionDomainSpec,
        handles: tuple[ComponentHandle, ...],
    ) -> BackboneExecutor:
        key = domain.backend_ref.backend_id, domain.backend_ref.version
        with self._lock:
            try:
                factory = self._executor_factories[key]
            except KeyError as exc:
                raise RegistryError(f"executor is not registered: {key!r}") from exc
        executor = factory(domain, handles)
        if executor.backend_ref != domain.backend_ref:
            raise RegistryError("executor backend_ref does not match registration")
        if executor.execution_domain.digest != domain.digest:
            raise RegistryError("executor execution domain does not match request")
        return executor

    def registrations(self) -> dict[str, tuple[tuple[str, str], ...]]:
        with self._lock:
            return {
                "models": tuple(sorted(self._model_factories)),
                "executors": tuple(sorted(self._executor_factories)),
            }


__all__ = (
    "DiffusionRegistry",
    "ExecutorFactory",
    "ModelAdapterFactory",
    "RegistryError",
)
