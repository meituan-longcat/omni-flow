# SPDX-License-Identifier: Apache-2.0
"""Readiness-fenced adapter for the existing OmniFlow shared-weight loader."""

from __future__ import annotations

from collections.abc import Callable

from .manifest import ResolvedSharedLoadProfile, SharedWeightManifestError


class SharedWeightLoadError(RuntimeError):
    """Raised when the current MemoryManager protocol cannot load safely."""


class _ReadyFencedParamsManager:
    def __init__(self, manager: object, synchronize: Callable[[], None]) -> None:
        self._manager = manager
        self._synchronize = synchronize

    def acquire_device_load_lock(self, *args, **kwargs):
        return self._manager.acquire_device_load_lock(*args, **kwargs)

    def release_device_load_lock(self, *args, **kwargs):
        return self._manager.release_device_load_lock(*args, **kwargs)

    def alloc_shared_weight(self, *args, **kwargs):
        return self._manager.alloc_shared_weight(*args, **kwargs)

    def get_shared_weight(self, *args, **kwargs):
        return self._manager.get_shared_weight(*args, **kwargs)

    def mark_shared_weight_loaded(self, *args, **kwargs):
        self._synchronize()
        result = self._manager.mark_shared_weight_loaded(*args, **kwargs)
        if result is False:
            raise SharedWeightLoadError("MemoryManager rejected READY transition")
        return result


class _ReadyFencedManager:
    def __init__(self, manager: object, synchronize: Callable[[], None]) -> None:
        params_manager = getattr(manager, "params_manager", manager)
        required = (
            "acquire_device_load_lock",
            "release_device_load_lock",
            "alloc_shared_weight",
            "get_shared_weight",
            "mark_shared_weight_loaded",
        )
        if any(not callable(getattr(params_manager, name, None)) for name in required):
            raise SharedWeightLoadError(
                "manager does not expose the MemoryManager shared-weight interface"
            )
        self.params_manager = _ReadyFencedParamsManager(params_manager, synchronize)


def load_exact_shared_model(
    *,
    profile: ResolvedSharedLoadProfile,
    manager: object,
    target_device: object,
    build_model: Callable[[], object],
    load_weights: Callable[[object], None],
    synchronize: Callable[[], None],
    postprocess: Callable[[object], None] | None = None,
    finalize_before_follower_bind: bool = False,
    load_model_fn: Callable[..., object] | None = None,
) -> object:
    """Load via the existing MM owner/follower path after strict gating.

    No direct ``get_shared_weight`` path is exposed.  Every READY transition
    is preceded by the caller-provided producer completion fence.
    """

    if not isinstance(profile, ResolvedSharedLoadProfile):
        raise SharedWeightManifestError("profile must be ResolvedSharedLoadProfile")
    if manager is None:
        raise SharedWeightLoadError("shared loading requires MemoryManager")
    for name, function in (
        ("build_model", build_model),
        ("load_weights", load_weights),
        ("synchronize", synchronize),
    ):
        if not callable(function):
            raise SharedWeightLoadError(f"{name} must be callable")
    if postprocess is not None and not callable(postprocess):
        raise SharedWeightLoadError("postprocess must be callable")
    if not isinstance(finalize_before_follower_bind, bool):
        raise SharedWeightLoadError(
            "finalize_before_follower_bind must be a boolean"
        )
    if finalize_before_follower_bind and postprocess is None:
        raise SharedWeightLoadError(
            "finalize_before_follower_bind requires postprocess"
        )
    if (
        finalize_before_follower_bind
        != profile.finalize_before_follower_bind
    ):
        raise SharedWeightLoadError(
            "finalize_before_follower_bind differs from the shared profile"
        )
    if load_model_fn is None:
        from omni_flow.compute_flow.utils.modeling.loader import load_model

        load_model_fn = load_model
    if not callable(load_model_fn):
        raise SharedWeightLoadError("load_model_fn must be callable")
    fenced_manager = _ReadyFencedManager(manager, synchronize)
    model = load_model_fn(
        build_model=build_model,
        load_weights=load_weights,
        weight_root=profile.existing_mm_weight_root,
        target_device=target_device,
        manager=fenced_manager,
        shared_weights=True,
        postprocess=postprocess,
        finalize_before_follower_bind=finalize_before_follower_bind,
    )
    synchronize()
    return model


__all__ = (
    "SharedWeightLoadError",
    "load_exact_shared_model",
)
