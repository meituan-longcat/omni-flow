# SPDX-License-Identifier: Apache-2.0
"""One model-load entry point with optional global-parameter weight sharing."""

from __future__ import annotations

from typing import Callable, Optional, TypeVar
from functools import partial
from types import SimpleNamespace

from .backend import (ModelParallelBinding, get_model_backend, resolve_parallel_binding,
                      tensor_parallel_context, construction_backend)

import torch.nn as nn

ModelT = TypeVar("ModelT", bound=nn.Module)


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
    return SimpleNamespace(params_manager=manager)


class ModelLoadMixin:
    """Give model-owning hooks one shared local/global load entry point."""

    def initialize_model_loader(self, manager=None, *, tp_group=None,
                                parallel_binding=None, backend=None) -> None:
        self._model_weight_manager = manager
        if backend is None:
            # Serving-engine selection belongs to LLM. Encoders/decoders and
            # other standalone numerical components retain SGLang semantics.
            backend = "sglang"
        # Bind once at component initialization; numerical calls never re-read
        # process environment or inherit another engine's runtime globals.
        self._model_backend = get_model_backend(backend)
        config = getattr(self, "backend_params", None)
        if config is None:
            config = getattr(self, "config", None)
        self._model_parallel_binding = parallel_binding or resolve_parallel_binding(
            tp_group=tp_group, config=config)
        self._model_backend.initialize_parallel(self._model_parallel_binding)

    @property
    def model_parallel_context(self):
        binding = getattr(self, "_model_parallel_binding", None)
        return binding.tensor if binding is not None else tensor_parallel_context()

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
            for config in (
                getattr(self, "backend_params", None),
                getattr(self, "config", None),
            ):
                if config is None or "shared_weights" not in config:
                    continue
                value = config["shared_weights"]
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
                break
        return load_model(
            build_model=build_model,
            parallel_binding=getattr(self, "_model_parallel_binding", None),
            backend=getattr(self, "_model_backend", None),
            load_weights=load_weights,
            weight_root=weight_root,
            target_device=target_device,
            manager=getattr(self, "_model_weight_manager", None),
            shared_weights=shared_weights,
            postprocess=postprocess,
            finalize_before_follower_bind=finalize_before_follower_bind,
        )


def shared_weights_enabled(explicit: Optional[bool] = None, *, backend=None) -> bool:
    """Resolve the per-model override against OmniFlow's global switch.

    ``explicit=True/False`` wins.  ``None`` follows
    ``OMNI_FLOW_SHARED_WEIGHT`` and the explicitly selected backend policy.
    """
    if explicit is not None:
        return explicit
    from omni_flow.compute_flow.utils.shared_weight import is_shared_weight_enabled

    adapter = construction_backend(backend)
    policy = getattr(adapter, "shared_weights_default", None)
    return is_shared_weight_enabled(
        default=policy if policy is not None else False)


def load_model(
    *,
    build_model: Callable[[], ModelT],
    parallel_binding: Optional[ModelParallelBinding] = None,
    backend=None,
    load_weights: Callable[[ModelT], None],
    weight_root: str,
    target_device,
    manager=None,
    shared_weights: Optional[bool] = None,
    postprocess: Optional[Callable[[ModelT], None]] = None,
    finalize_before_follower_bind: bool = False,
) -> ModelT:
    """Build and load a model locally or through the global shared-weight pool.

    The enabled path delegates to ``shared_weight`` so owner/follower
    arbitration, load-time discrimination, no-double-peak publication and
    global parameter lifecycle stay centralized.
    """
    backend = construction_backend(backend)
    binding = parallel_binding or ModelParallelBinding(tensor=tensor_parallel_context())
    backend.initialize_parallel(binding)
    build_model = partial(backend.build_model, build_model, binding)
    if shared_weights_enabled(shared_weights, backend=backend):
        if manager is None:
            raise ValueError(
                "shared weight loading is enabled but no global parameter "
                "manager was provided"
            )
        from omni_flow.compute_flow.utils.shared_weight import load_model_shared

        return load_model_shared(
            manager=_shared_weight_manager(manager),
            weight_root=weight_root,
            target_device=target_device,
            build_model=build_model,
            load_weights=load_weights,
            postprocess=postprocess,
            finalize_before_follower_bind=finalize_before_follower_bind,
            parallel_binding=binding,
        )

    model = build_model()
    load_weights(model)
    if postprocess is not None:
        postprocess(model)
    return model


__all__ = ["ModelLoadMixin", "load_model", "shared_weights_enabled"]
