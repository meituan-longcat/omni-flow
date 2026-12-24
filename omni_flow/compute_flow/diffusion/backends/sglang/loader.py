# SPDX-License-Identifier: Apache-2.0
"""Audited SGLang-compatible loader frontend using OmniFlow MemoryManager."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from threading import RLock

from ...artifacts import FenceRef, LeaseRef, Ownership
from ...components import ComponentContractError, ComponentHandle, ComponentLoadSpec
from ...identity import FrozenParams, stable_digest
from ...loading.checkpoint import CheckpointFormat, ResolvedLoadPlan
from ...loading.frontends import (
    FrontendLoadResult,
    LoaderFrontendDescriptor,
)
from ...loading.manifest import ResolvedSharedLoadProfile
from ...loading.shared_weights import load_exact_shared_model


class SglangLoaderError(RuntimeError):
    """Raised when a load recipe cannot prove safe ownership semantics."""


@dataclass(frozen=True, slots=True)
class SglangLoadRecipe:
    spec: ComponentLoadSpec
    weight_root: str
    build_model: Callable[[], object]
    load_weights: Callable[[object], None]
    postprocess: Callable[[object], None] | None = None
    shared_load_profile: ResolvedSharedLoadProfile | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.spec, ComponentLoadSpec):
            raise SglangLoaderError("recipe requires ComponentLoadSpec")
        path = Path(self.weight_root)
        if not path.is_absolute() or str(path) != str(path.resolve(strict=False)):
            raise SglangLoaderError("weight_root must be an absolute canonical path")
        for name in ("build_model", "load_weights"):
            if not callable(getattr(self, name)):
                raise SglangLoaderError(f"{name} must be callable")
        if self.postprocess is not None and not callable(self.postprocess):
            raise SglangLoaderError("postprocess must be callable")
        if self.spec.shared_weight:
            if not isinstance(self.shared_load_profile, ResolvedSharedLoadProfile):
                raise SglangLoaderError(
                    "shared load requires ResolvedSharedLoadProfile"
                )
            if self.weight_root != self.shared_load_profile.existing_mm_weight_root:
                raise SglangLoaderError(
                    "weight_root must match the resolved shared load profile"
                )
            if (
                self.spec.source_manifest_digest
                != self.shared_load_profile.storage_identity_digest
            ):
                raise SglangLoaderError(
                    "component source_manifest_digest must bind the exact shared profile"
                )
            if (
                self.shared_load_profile.finalize_before_follower_bind
                and self.postprocess is None
            ):
                raise SglangLoaderError(
                    "finalize_before_follower_bind requires postprocess"
                )
        elif self.shared_load_profile is not None:
            raise SglangLoaderError(
                "shared_load_profile is invalid when shared_weight is disabled"
            )


class SglangLoaderFrontend:
    """Owns backend modules privately and exposes only typed component handles."""

    def __init__(
        self,
        *,
        manager: object | None = None,
        manager_identity: str = "memory-manager",
        synchronize: Callable[[], None] | None = None,
        load_model_fn: Callable[..., object] | None = None,
    ) -> None:
        if not isinstance(manager_identity, str) or not manager_identity:
            raise SglangLoaderError("manager_identity must be non-empty")
        self._manager = manager
        self._manager_identity = manager_identity
        self._synchronize = synchronize
        if load_model_fn is not None and not callable(load_model_fn):
            raise SglangLoaderError("load_model_fn must be callable")
        self._load_model_fn = load_model_fn
        self._modules: dict[str, object] = {}
        self._handles: dict[str, ComponentHandle] = {}
        self._loading: dict[str, str] = {}
        self._lock = RLock()

    def load(
        self, recipe: SglangLoadRecipe, *, target_device: object
    ) -> ComponentHandle:
        if not isinstance(recipe, SglangLoadRecipe):
            raise SglangLoaderError("load requires SglangLoadRecipe")
        handle_ref = f"sglang-component/{recipe.spec.component_ref.component_id}"
        if recipe.spec.shared_weight:
            if self._manager is None:
                raise SglangLoaderError("shared load requires MemoryManager")
            if self._synchronize is None:
                raise SglangLoaderError(
                    "shared load requires producer synchronization before READY"
                )
        with self._lock:
            if handle_ref in self._handles:
                handle = self._handles[handle_ref]
                if handle.load_spec_digest != recipe.spec.digest:
                    raise SglangLoaderError(
                        "component is already loaded with another spec"
                    )
                return handle
            if handle_ref in self._loading:
                raise SglangLoaderError("component load is already in progress")
            # Loading can allocate most of a device.  Reserve the stable handle
            # before leaving the lock so concurrent graph startup cannot build
            # a duplicate private module and leak its weights.
            self._loading[handle_ref] = recipe.spec.digest

        # Kept inside the method so importing the V2 contract package remains
        # torch/SGLang-free.  This is the existing audited OmniFlow facade.
        load_model = self._load_model_fn
        if load_model is None:
            from omni_flow.compute_flow.utils.modeling.loader import load_model

        try:
            if recipe.spec.shared_weight:
                assert recipe.shared_load_profile is not None
                assert self._synchronize is not None
                module = load_exact_shared_model(
                    profile=recipe.shared_load_profile,
                    manager=self._manager,
                    target_device=target_device,
                    build_model=recipe.build_model,
                    load_weights=recipe.load_weights,
                    synchronize=self._synchronize,
                    postprocess=recipe.postprocess,
                    finalize_before_follower_bind=(
                        recipe.shared_load_profile.finalize_before_follower_bind
                    ),
                    load_model_fn=load_model,
                )
            else:
                module = load_model(
                    build_model=recipe.build_model,
                    load_weights=recipe.load_weights,
                    weight_root=recipe.weight_root,
                    target_device=target_device,
                    manager=None,
                    shared_weights=False,
                    postprocess=recipe.postprocess,
                )
            if self._synchronize is not None:
                self._synchronize()
            generation = 0
            fence = FenceRef(
                f"component-ready:{stable_digest('diffusion-v2/sglang-load', recipe.spec.digest)}",
                generation,
                self._manager_identity if recipe.spec.shared_weight else "sglang-loader",
            )
            lease = (
                LeaseRef(
                    f"process-lifetime:{stable_digest('diffusion-v2/shared-weight-lease', recipe.spec.digest)}",
                    generation,
                    self._manager_identity,
                )
                if recipe.spec.shared_weight
                else None
            )
            handle = ComponentHandle(
                handle_ref,
                recipe.spec.component_ref,
                "sglang",
                str(target_device),
                recipe.spec.digest,
                generation=generation,
                ownership=(
                    Ownership.SHARED_READ_ONLY
                    if recipe.spec.shared_weight
                    else Ownership.OWNED
                ),
                lease=lease,
                ready_fence=fence,
                metadata=FrozenParams(
                    {
                        "weight_root": recipe.weight_root,
                        "shared_weight": recipe.spec.shared_weight,
                        "shared_eviction": (
                            "memory_manager_process_lifetime"
                            if recipe.spec.shared_weight
                            else "component_release"
                        ),
                        "shared_profile_digest": (
                            None
                            if recipe.shared_load_profile is None
                            else recipe.shared_load_profile.storage_identity_digest
                        ),
                    }
                ),
            )
        except BaseException:
            with self._lock:
                self._loading.pop(handle_ref, None)
            raise
        with self._lock:
            existing = self._handles.get(handle_ref)
            if existing is not None:
                self._loading.pop(handle_ref, None)
                raise SglangLoaderError("concurrent duplicate component load")
            self._modules[handle_ref] = module
            self._handles[handle_ref] = handle
            self._loading.pop(handle_ref, None)
        return handle

    def module_for_leaf(self, handle: ComponentHandle) -> object:
        """Backend-private lookup; callers must not publish the object to core."""
        if not isinstance(handle, ComponentHandle):
            raise ComponentContractError("module lookup requires ComponentHandle")
        with self._lock:
            try:
                registered = self._handles[handle.handle_ref]
                module = self._modules[handle.handle_ref]
            except KeyError as exc:
                raise SglangLoaderError("component handle is not resident") from exc
            if registered.digest != handle.digest:
                raise SglangLoaderError("component handle generation/identity mismatch")
            return module

    def release(self, handle: ComponentHandle) -> bool:
        with self._lock:
            registered = self._handles.get(handle.handle_ref)
            if registered is None:
                return False
            if registered.digest != handle.digest:
                raise SglangLoaderError("component handle generation/identity mismatch")
            del self._handles[handle.handle_ref]
            del self._modules[handle.handle_ref]
            return True


class SglangResolvedLoaderFrontend:
    """Adapts the audited generic loader to the common resolved-plan ABI."""

    descriptor = LoaderFrontendDescriptor(
        "sglang",
        "1",
        "sglang",
        (
            CheckpointFormat.SAFETENSORS,
            CheckpointFormat.PYTORCH_BIN,
            CheckpointFormat.PYTORCH_PT,
        ),
        shared_weight_capable=True,
    )

    def __init__(
        self,
        frontend: SglangLoaderFrontend,
        recipe_factory: Callable[[ResolvedLoadPlan], SglangLoadRecipe],
        *,
        target_device: object,
    ) -> None:
        if not isinstance(frontend, SglangLoaderFrontend):
            raise SglangLoaderError("resolved adapter requires SglangLoaderFrontend")
        if not callable(recipe_factory):
            raise SglangLoaderError("recipe_factory must be callable")
        self._frontend = frontend
        self._recipe_factory = recipe_factory
        self._target_device = target_device

    def load(self, plan: ResolvedLoadPlan) -> FrontendLoadResult:
        if not isinstance(plan, ResolvedLoadPlan) or plan.frontend_id != "sglang":
            raise SglangLoaderError("SGLang frontend received another load plan")
        recipe = self._recipe_factory(plan)
        if not isinstance(recipe, SglangLoadRecipe):
            raise SglangLoaderError("recipe_factory returned an invalid recipe")
        if recipe.spec != plan.load_spec:
            raise SglangLoaderError("recipe component spec differs from load plan")
        if recipe.weight_root != plan.checkpoint.resolved_root:
            raise SglangLoaderError("recipe weight_root differs from checkpoint root")
        handle = self._frontend.load(recipe, target_device=self._target_device)
        names = plan.selected_parameter_names
        return FrontendLoadResult(
            handle,
            plan.digest,
            plan.checkpoint.digest,
            plan.transform_plan.digest,
            plan.tensors,
            names,
            plan.tied_aliases,
        )


__all__ = (
    "SglangLoadRecipe",
    "SglangLoaderError",
    "SglangLoaderFrontend",
    "SglangResolvedLoaderFrontend",
)
