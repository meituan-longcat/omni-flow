# SPDX-License-Identifier: Apache-2.0
"""Explicit checkpoint frontend registry; frontends never own global storage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from ..components import ComponentHandle, ComponentState
from ..identity import stable_digest
from .checkpoint import (
    CheckpointFormat,
    CheckpointTensor,
    ResolvedLoadPlan,
    TiedParameterAlias,
)


class LoaderDispatchError(RuntimeError):
    """Raised when a frontend result cannot prove complete loading."""


@dataclass(frozen=True, slots=True)
class LoaderFrontendDescriptor:
    frontend_id: str
    version: str
    backend_id: str
    formats: tuple[CheckpointFormat, ...]
    shared_weight_capable: bool = False

    def __post_init__(self) -> None:
        for name in ("frontend_id", "version", "backend_id"):
            value = getattr(self, name)
            if (
                not isinstance(value, str)
                or not value
                or any(char.isspace() for char in value)
            ):
                raise LoaderDispatchError(f"{name} must be a non-empty token")
        formats = tuple(
            item if isinstance(item, CheckpointFormat) else CheckpointFormat(item)
            for item in self.formats
        )
        if not formats or len(set(formats)) != len(formats):
            raise LoaderDispatchError("frontend formats must be non-empty and unique")
        object.__setattr__(self, "formats", formats)
        if not isinstance(self.shared_weight_capable, bool):
            raise LoaderDispatchError("shared_weight_capable must be a bool")

    @property
    def digest(self) -> str:
        return stable_digest(
            "diffusion-v2/loader-frontend",
            self.frontend_id,
            self.version,
            self.backend_id,
            self.formats,
            self.shared_weight_capable,
        )


@dataclass(frozen=True, slots=True)
class FrontendLoadResult:
    handle: ComponentHandle
    load_plan_digest: str
    checkpoint_manifest_digest: str
    transform_plan_digest: str
    loaded_tensors: tuple[CheckpointTensor, ...]
    write_set: tuple[str, ...]
    tied_aliases: tuple[TiedParameterAlias, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.handle, ComponentHandle):
            raise LoaderDispatchError("frontend result requires ComponentHandle")
        for name in (
            "load_plan_digest",
            "checkpoint_manifest_digest",
            "transform_plan_digest",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or len(value) != 64:
                raise LoaderDispatchError(f"{name} must be a stable digest")
        tensors = tuple(self.loaded_tensors)
        if not tensors or not all(
            isinstance(item, CheckpointTensor) for item in tensors
        ):
            raise LoaderDispatchError("loaded_tensors must be non-empty")
        if len({item.name for item in tensors}) != len(tensors):
            raise LoaderDispatchError("loaded_tensors must be unique")
        object.__setattr__(
            self, "loaded_tensors", tuple(sorted(tensors, key=lambda item: item.name))
        )
        write_set = tuple(self.write_set)
        if not write_set or not all(
            isinstance(item, str) and item for item in write_set
        ):
            raise LoaderDispatchError("write_set must be non-empty")
        if len(set(write_set)) != len(write_set):
            raise LoaderDispatchError("write_set must be unique")
        object.__setattr__(self, "write_set", tuple(sorted(write_set)))
        aliases = tuple(self.tied_aliases)
        if not all(isinstance(item, TiedParameterAlias) for item in aliases):
            raise LoaderDispatchError("tied_aliases contains invalid entries")
        if len({item.alias for item in aliases}) != len(aliases):
            raise LoaderDispatchError("tied_aliases must be unique")
        object.__setattr__(
            self, "tied_aliases", tuple(sorted(aliases, key=lambda item: item.alias))
        )

    @property
    def loaded_parameters(self) -> tuple[str, ...]:
        return tuple(tensor.name for tensor in self.loaded_tensors)


class LoaderFrontend(Protocol):
    descriptor: LoaderFrontendDescriptor

    def load(self, plan: ResolvedLoadPlan) -> FrontendLoadResult: ...


class LoaderFrontendRegistry:
    def __init__(self) -> None:
        self._frontends: dict[str, LoaderFrontend] = {}

    def register(self, frontend: LoaderFrontend) -> None:
        descriptor = getattr(frontend, "descriptor", None)
        if not isinstance(descriptor, LoaderFrontendDescriptor) or not callable(
            getattr(frontend, "load", None)
        ):
            raise LoaderDispatchError("frontend does not implement loader protocol")
        if descriptor.frontend_id in self._frontends:
            raise LoaderDispatchError("loader frontend id is already registered")
        self._frontends[descriptor.frontend_id] = frontend

    def resolve(self, plan: ResolvedLoadPlan) -> LoaderFrontend:
        try:
            frontend = self._frontends[plan.frontend_id]
        except KeyError as error:
            raise LoaderDispatchError(
                "requested loader frontend is not registered"
            ) from error
        descriptor = frontend.descriptor
        if plan.checkpoint.format not in descriptor.formats:
            raise LoaderDispatchError("frontend does not support checkpoint format")
        if plan.load_spec.shared_weight and not descriptor.shared_weight_capable:
            raise LoaderDispatchError("frontend does not support shared weights")
        return frontend

    def load(self, plan: ResolvedLoadPlan) -> FrontendLoadResult:
        frontend = self.resolve(plan)
        result = frontend.load(plan)
        self._validate_result(plan, frontend.descriptor, result)
        return result

    @staticmethod
    def _validate_result(
        plan: ResolvedLoadPlan,
        descriptor: LoaderFrontendDescriptor,
        result: FrontendLoadResult,
    ) -> None:
        if not isinstance(result, FrontendLoadResult):
            raise LoaderDispatchError("frontend returned an invalid result")
        if result.load_plan_digest != plan.digest:
            raise LoaderDispatchError("frontend result belongs to another load plan")
        if result.checkpoint_manifest_digest != plan.checkpoint.digest:
            raise LoaderDispatchError("frontend result has another checkpoint manifest")
        if result.transform_plan_digest != plan.transform_plan.digest:
            raise LoaderDispatchError("frontend result has another transform plan")
        expected = tuple(sorted(plan.selected_parameter_names))
        if result.loaded_tensors != plan.tensors or result.write_set != expected:
            raise LoaderDispatchError(
                "frontend parameter/write-set coverage is incomplete"
            )
        if result.tied_aliases != plan.tied_aliases:
            raise LoaderDispatchError("frontend tied-alias coverage is incomplete")
        handle = result.handle
        if handle.component_ref != plan.load_spec.component_ref:
            raise LoaderDispatchError("frontend handle has another component identity")
        if handle.backend_id != descriptor.backend_id:
            raise LoaderDispatchError(
                "frontend handle backend does not match descriptor"
            )
        if handle.load_spec_digest != plan.load_spec.digest:
            raise LoaderDispatchError("frontend handle has another component load spec")
        if handle.state is not ComponentState.READY or handle.ready_fence is None:
            raise LoaderDispatchError("frontend handle is not readiness fenced")


__all__ = (
    "FrontendLoadResult",
    "LoaderDispatchError",
    "LoaderFrontend",
    "LoaderFrontendDescriptor",
    "LoaderFrontendRegistry",
)
