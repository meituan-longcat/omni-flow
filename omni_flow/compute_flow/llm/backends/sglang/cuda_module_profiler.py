# SPDX-License-Identifier: Apache-2.0
"""Opt-in CUDA-event timing for resident Transformer model forwards.

The profiler intentionally follows common module names instead of importing a
specific model implementation.  It can therefore be attached at the external
forward boundary used by every diffusion-v2 SGLang backbone.  Hooks are
installed once and are inert outside an active measurement.
"""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator

import torch


def _module_profile_category(name: str) -> str | None:
    """Classify non-overlapping layer components plus an attention subset."""

    parts = name.split(".")
    leaf = parts[-1]
    in_layer = "layers" in parts
    if not in_layer:
        return None
    if leaf == "self_attn":
        return "attention"
    if leaf == "attn" and "self_attn" in parts:
        return "attention_kernel"
    if leaf == "mlp":
        return "mlp"
    if leaf == "mlp_moe_gen" and "mlp" not in parts[:-1]:
        return "mlp"
    normalized_leaf = leaf.lower()
    if (
        "self_attn" not in parts
        and "mlp" not in parts
        and "mlp_moe_gen" not in parts
        and (
            "layernorm" in normalized_leaf
            or normalized_leaf.startswith("norm")
            or normalized_leaf.endswith("norm")
        )
    ):
        return "layer_norm"
    return None


@dataclass(slots=True)
class _EventSpan:
    category: str
    name: str
    start: Any
    end: Any | None = None


class CudaModuleForwardProfiler:
    """Aggregate one model forward using CUDA events.

    ``attention_kernel`` is nested inside ``attention`` and is reported only
    as a diagnostic subset.  ``attention``, ``mlp``, ``layer_norm`` and
    ``other`` form the mutually exclusive end-to-end model distribution.
    """

    def __init__(self, model: torch.nn.Module, *, device: Any = None) -> None:
        from omni_flow.compute_flow.utils.device import (
            default_accelerator_type,
            get_device_backend,
        )
        self._active = False
        self._spans: list[_EventSpan] = []
        self._stacks: dict[int, list[_EventSpan]] = defaultdict(list)
        self._handles = []
        if device is None:
            first_param = next(model.parameters(), None)
            device = first_param.device if first_param is not None else (default_accelerator_type() or "cuda")
        device_type = torch.device(device).type
        self._backend = get_device_backend("cuda" if device_type == "cpu" else device_type)
        for name, module in model.named_modules():
            category = _module_profile_category(name)
            if category is None:
                continue
            module_id = id(module)
            self._handles.append(
                module.register_forward_pre_hook(
                    self._make_pre_hook(module_id, name, category)
                )
            )
            self._handles.append(
                module.register_forward_hook(self._make_post_hook(module_id))
            )

    def _get_backend(self) -> Any:
        backend = getattr(self, "_backend", None)
        if backend is None:
            from omni_flow.compute_flow.utils.device import (
                default_accelerator_type,
                get_device_backend,
            )
            backend = get_device_backend(default_accelerator_type() or "cuda")
            self._backend = backend
        return backend

    def _new_timing_event(self) -> Any:
        backend = self._get_backend()
        event = backend.create_timing_event()
        if event is None:
            raise RuntimeError(
                f"device backend {backend.device_type!r} does not support timing events"
            )
        return event

    def _make_pre_hook(self, module_id: int, name: str, category: str):
        def hook(_module, _args) -> None:
            if not self._active:
                return
            event = self._new_timing_event()
            event.record()
            span = _EventSpan(category, name, event)
            self._spans.append(span)
            self._stacks[module_id].append(span)

        return hook

    def _make_post_hook(self, module_id: int):
        def hook(_module, _args, _output) -> None:
            if not self._active:
                return
            stack = self._stacks[module_id]
            if not stack:
                raise RuntimeError("CUDA module profiler hook stack is empty")
            span = stack.pop()
            span.end = self._new_timing_event()
            span.end.record()

        return hook

    @property
    def instrumented_modules(self) -> int:
        return len(self._handles) // 2

    def begin(self) -> Any:
        if self._active:
            raise RuntimeError("CUDA module profiler measurement is already active")
        self._spans.clear()
        self._stacks.clear()
        self._active = True
        event = self._new_timing_event()
        event.record()
        return event

    def cancel(self) -> None:
        """Discard an incomplete measurement after a failed model forward."""

        self._active = False
        self._spans.clear()
        self._stacks.clear()

    @contextmanager
    def measurement(self) -> Iterator[Any]:
        """Keep profiler state reusable when the measured body raises."""

        model_start = self.begin()
        try:
            yield model_start
        finally:
            if self._active:
                self.cancel()

    def finish(self, model_start: Any) -> dict[str, Any]:
        model_end = self._new_timing_event()
        model_end.record()
        self._active = False
        model_end.synchronize()
        if any(stack for stack in self._stacks.values()):
            raise RuntimeError("CUDA module profiler has unfinished module spans")

        model_ms = float(model_start.elapsed_time(model_end))
        totals: dict[str, float] = defaultdict(float)
        layer_totals: dict[str, dict[str, float]] = defaultdict(
            lambda: defaultdict(float)
        )
        for span in self._spans:
            if span.end is None:
                raise RuntimeError("CUDA module profiler span has no end event")
            elapsed = float(span.start.elapsed_time(span.end))
            totals[span.category] += elapsed
            layer_totals[span.name][span.category] += elapsed

        accounted = sum(
            totals.get(category, 0.0)
            for category in ("attention", "mlp", "layer_norm")
        )
        totals["other"] = max(0.0, model_ms - accounted)
        return {
            "model_ms": model_ms,
            "totals_ms": dict(totals),
            "module_ms": {
                name: dict(values) for name, values in layer_totals.items()
            },
        }


__all__ = ("CudaModuleForwardProfiler", "_module_profile_category")
