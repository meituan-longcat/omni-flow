# SPDX-License-Identifier: Apache-2.0
"""One model-load entry point with optional global-parameter weight sharing."""

from __future__ import annotations

from typing import Callable, Optional, TypeVar

import torch.nn as nn

ModelT = TypeVar("ModelT", bound=nn.Module)


class _DirectManagerAdapter:
    """Present a Role's MemoryManagerClient as the shared-weight facade."""

    def __init__(self, params_manager) -> None:
        self.params_manager = params_manager


def _shared_weight_manager(manager):
    if hasattr(manager, "params_manager"):
        return manager
    required = (
        "acquire_device_load_lock",
        "release_device_load_lock",
        "alloc_shared_weight",
        "mark_shared_weight_loaded",
        "get_shared_weight",
    )
    missing = [name for name in required if not callable(getattr(manager, name, None))]
    if missing:
        raise TypeError(
            "global parameter manager does not support shared weights; "
            f"missing={missing}"
        )
    return _DirectManagerAdapter(manager)


class ModelLoadMixin:
    """Give model-owning hooks one shared local/global load entry point."""

    def initialize_model_loader(self, manager=None) -> None:
        self._model_weight_manager = manager

    def load_managed_model(
        self,
        *,
        build_model: Callable[[], ModelT],
        load_weights: Callable[[ModelT], None],
        weight_root: str,
        target_device,
        shared_weights: Optional[bool] = None,
        postprocess: Optional[Callable[[ModelT], None]] = None,
        finalize_before_follower_bind: bool = False,
    ) -> ModelT:
        if shared_weights is None:
            value = None
            has_override = False
            for config in (
                getattr(self, "backend_params", None),
                getattr(self, "config", None),
            ):
                if config is not None and "shared_weights" in config:
                    value = config["shared_weights"]
                    has_override = True
                    break
            if has_override:
                if isinstance(value, str):
                    normalized = value.strip().lower()
                    if normalized in ("1", "true", "yes", "on"):
                        value = True
                    elif normalized in ("0", "false", "no", "off"):
                        value = False
                    else:
                        raise ValueError(f"invalid shared_weights value: {value!r}")
                if not isinstance(value, bool):
                    raise TypeError("shared_weights must be a boolean")
                shared_weights = value
        return load_model(
            build_model=build_model,
            load_weights=load_weights,
            weight_root=weight_root,
            target_device=target_device,
            manager=getattr(self, "_model_weight_manager", None),
            shared_weights=shared_weights,
            postprocess=postprocess,
            finalize_before_follower_bind=finalize_before_follower_bind,
        )


def shared_weights_enabled(explicit: Optional[bool] = None) -> bool:
    """Resolve the per-model override against OmniFlow's global switch.

    ``explicit=True/False`` wins.  ``None`` follows
    ``OMNI_FLOW_SHARED_WEIGHT`` and the existing SGLang compatibility fallback.
    """
    if explicit is not None:
        return explicit
    from omni_flow.compute_flow.utils.shared_kv_and_weight import (
        SharedKVAndWeightManager,
    )

    return SharedKVAndWeightManager.is_shared_weight_enabled()


def load_model(
    *,
    build_model: Callable[[], ModelT],
    load_weights: Callable[[ModelT], None],
    weight_root: str,
    target_device,
    manager=None,
    shared_weights: Optional[bool] = None,
    postprocess: Optional[Callable[[ModelT], None]] = None,
    finalize_before_follower_bind: bool = False,
) -> ModelT:
    """Build and load a model locally or through the global shared-weight pool.

    The enabled path delegates to ``shared_weight_v2`` so owner/follower
    arbitration, load-time discrimination, no-double-peak publication and
    global parameter lifecycle stay centralized.
    """
    if shared_weights_enabled(shared_weights):
        if manager is None:
            raise ValueError(
                "shared weight loading is enabled but no global parameter "
                "manager was provided"
            )
        from omni_flow.compute_flow.utils.shared_weight_v2 import load_model_shared

        return load_model_shared(
            manager=_shared_weight_manager(manager),
            weight_root=weight_root,
            target_device=target_device,
            build_model=build_model,
            load_weights=load_weights,
            postprocess=postprocess,
            finalize_before_follower_bind=finalize_before_follower_bind,
        )

    model = build_model()
    load_weights(model)
    if postprocess is not None:
        postprocess(model)
    return model


__all__ = ["ModelLoadMixin", "load_model", "shared_weights_enabled"]
