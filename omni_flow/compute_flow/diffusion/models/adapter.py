# SPDX-License-Identifier: Apache-2.0
"""Immutable model manifests and typed adapter boundary."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Protocol

from ..capabilities import CapabilityManifest
from ..contracts import DiffusionRequest
from ..domains import ComponentRef
from ..identity import FrozenParams, stable_digest
from ..program.ir import DiffusionProgram


class ModelAdapterError(ValueError):
    """Raised when a request does not match its declared model manifest."""


_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:/+~-]{0,159}$")


def _token(value: object, name: str) -> str:
    if not isinstance(value, str) or not _TOKEN_RE.fullmatch(value):
        raise ModelAdapterError(f"{name} is not a valid token: {value!r}")
    return value


def _tokens(values: object, name: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise ModelAdapterError(f"{name} must be a sequence")
    try:
        result = tuple(_token(value, f"{name}[]") for value in values)  # type: ignore[arg-type]
    except TypeError as exc:
        raise ModelAdapterError(f"{name} must be a sequence") from exc
    if not result or len(set(result)) != len(result):
        raise ModelAdapterError(f"{name} must be non-empty and unique")
    return tuple(sorted(result))


@dataclass(frozen=True, slots=True)
class ModelVariantManifest:
    variant_id: str
    tasks: tuple[str, ...]
    component_ids: tuple[str, ...]
    program_ids: tuple[str, ...]
    required_capabilities: tuple[str, ...] = ()
    metadata: FrozenParams = field(default_factory=FrozenParams)

    def __post_init__(self) -> None:
        _token(self.variant_id, "variant_id")
        object.__setattr__(self, "tasks", _tokens(self.tasks, "tasks"))
        object.__setattr__(
            self, "component_ids", _tokens(self.component_ids, "component_ids")
        )
        object.__setattr__(
            self, "program_ids", _tokens(self.program_ids, "program_ids")
        )
        capabilities = tuple(
            sorted(
                _token(value, "required_capabilities[]").lower()
                for value in self.required_capabilities
            )
        )
        if len(set(capabilities)) != len(capabilities):
            raise ModelAdapterError("required_capabilities contains duplicates")
        object.__setattr__(self, "required_capabilities", capabilities)
        if not isinstance(self.metadata, FrozenParams):
            object.__setattr__(self, "metadata", FrozenParams(self.metadata))

    def to_dict(self) -> dict[str, object]:
        return {
            "variant_id": self.variant_id,
            "tasks": list(self.tasks),
            "component_ids": list(self.component_ids),
            "program_ids": list(self.program_ids),
            "required_capabilities": list(self.required_capabilities),
            "metadata": self.metadata.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class ModelManifest:
    model_id: str
    model_revision: str
    implementation: str
    implementation_version: str
    component_refs: tuple[ComponentRef, ...]
    variants: tuple[ModelVariantManifest, ...]
    capabilities: CapabilityManifest
    metadata: FrozenParams = field(default_factory=FrozenParams)

    def __post_init__(self) -> None:
        for name in (
            "model_id",
            "model_revision",
            "implementation",
            "implementation_version",
        ):
            _token(getattr(self, name), name)
        if not isinstance(self.capabilities, CapabilityManifest):
            raise ModelAdapterError("capabilities must be CapabilityManifest")
        components = tuple(self.component_refs)
        if not components or not all(
            isinstance(item, ComponentRef) for item in components
        ):
            raise ModelAdapterError("component_refs must contain ComponentRef")
        component_ids = {item.component_id for item in components}
        if len(component_ids) != len(components):
            raise ModelAdapterError("component_refs contains duplicate component_id")
        object.__setattr__(
            self,
            "component_refs",
            tuple(sorted(components, key=lambda item: item.component_id)),
        )
        variants = tuple(self.variants)
        if not variants or not all(
            isinstance(item, ModelVariantManifest) for item in variants
        ):
            raise ModelAdapterError("variants must contain ModelVariantManifest")
        if len({item.variant_id for item in variants}) != len(variants):
            raise ModelAdapterError("variants contains duplicate variant_id")
        for variant in variants:
            if not set(variant.component_ids).issubset(component_ids):
                raise ModelAdapterError(
                    f"variant {variant.variant_id!r} names an unknown component"
                )
            if variant.required_capabilities:
                self.capabilities.require(variant.required_capabilities)
        object.__setattr__(
            self, "variants", tuple(sorted(variants, key=lambda item: item.variant_id))
        )
        if not isinstance(self.metadata, FrozenParams):
            object.__setattr__(self, "metadata", FrozenParams(self.metadata))

    @property
    def digest(self) -> str:
        return stable_digest("diffusion-v2/model-manifest", self.to_dict())

    def to_dict(self) -> dict[str, object]:
        return {
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "implementation": self.implementation,
            "implementation_version": self.implementation_version,
            "component_refs": [item.to_canonical() for item in self.component_refs],
            "variants": [item.to_dict() for item in self.variants],
            "capabilities": self.capabilities.to_canonical(),
            "metadata": self.metadata.to_dict(),
        }

    def variant(self, variant_id: str) -> ModelVariantManifest:
        for variant in self.variants:
            if variant.variant_id == variant_id:
                return variant
        raise ModelAdapterError(f"unknown model variant: {variant_id!r}")

    def validate_request(self, request: DiffusionRequest) -> ModelVariantManifest:
        if not isinstance(request, DiffusionRequest):
            raise ModelAdapterError("adapter requires DiffusionRequest")
        if request.model_id != self.model_id:
            raise ModelAdapterError("request model_id does not match manifest")
        if request.model_revision != self.model_revision:
            raise ModelAdapterError("request model_revision does not match manifest")
        if request.model_manifest_digest != self.digest:
            raise ModelAdapterError("request model_manifest_digest does not match")
        variant = self.variant(request.model_variant)
        if request.task not in variant.tasks:
            raise ModelAdapterError(
                f"task {request.task!r} is unsupported by {variant.variant_id!r}"
            )
        return variant


class ModelAdapter(Protocol):
    @property
    def manifest(self) -> ModelManifest: ...

    def build_program(self, request: DiffusionRequest) -> DiffusionProgram: ...


def build_validated_program(
    adapter: ModelAdapter, request: DiffusionRequest
) -> DiffusionProgram:
    adapter.manifest.validate_request(request)
    program = adapter.build_program(request)
    if not isinstance(program, DiffusionProgram):
        raise ModelAdapterError("adapter build_program must return DiffusionProgram")
    variant = adapter.manifest.variant(request.model_variant)
    if program.program_id not in variant.program_ids:
        raise ModelAdapterError("adapter returned a program outside variant manifest")
    if not set(variant.required_capabilities).issubset(program.required_capabilities):
        raise ModelAdapterError("program omits variant required capabilities")
    return program


__all__ = (
    "ModelAdapter",
    "ModelAdapterError",
    "ModelManifest",
    "ModelVariantManifest",
    "build_validated_program",
)
