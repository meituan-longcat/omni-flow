# SPDX-License-Identifier: Apache-2.0
"""Common regional-compile and CUDA Graph execution primitives."""

from __future__ import annotations

from threading import RLock
from typing import Any, Callable, Hashable, Mapping

from .compile_config import CompileConfig, CompileMode, FallbackPolicy


class CompileRuntimeError(RuntimeError):
    """Raised when the configured compile policy cannot be honored."""


from .cuda_graph import (
    BoundedKeys, CapturedGraph as _Captured, capture_tensor_graph,
    replay_tensor_graph, drain_graph, inputs_match,
)


def RegionalCompiledModule(
    module: Any,
    *,
    fallback_policy: FallbackPolicy | str = FallbackPolicy.ERROR,
    dynamic: bool = True,
) -> Any:
    """Build a compiled nn.Module without importing torch in the control plane."""

    import torch
    from torch import nn

    if not isinstance(module, nn.Module):
        raise CompileRuntimeError("regional compile target must be nn.Module")

    class _RegionalCompiledModule(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.eager = module
            self.fallback_policy = FallbackPolicy(fallback_policy)
            self.compiled: Callable[..., Any] | None = torch.compile(
                module,
                dynamic=dynamic,
                fullgraph=False,
            )
            self.train(module.training)

        def forward(self, *args: Any, **kwargs: Any) -> Any:
            if self.compiled is None:
                return self.eager(*args, **kwargs)
            try:
                return self.compiled(*args, **kwargs)
            except Exception as error:
                compile_failure = type(error).__module__.startswith(
                    ("torch._dynamo", "torch._inductor")
                )
                if self.fallback_policy is FallbackPolicy.ERROR or not compile_failure:
                    raise
                self.compiled = None
                return self.eager(*args, **kwargs)

    return _RegionalCompiledModule()


class CUDAGraphBucketRunner:
    """Bounded, exact-shape CUDA Graph cache for any numerical model adapter.

    Buckets are selected by the adapter and must encode every non-tensor value
    that changes graph behavior (layout, sequence boundaries, CFG and cache
    mode). Input metadata is checked again at replay, so an invalid key cannot
    corrupt a request. The callable must be a pure tensor region: cache
    decisions, counters, MM writes and RNG ownership belong outside capture.
    """

    def __init__(self, config: CompileConfig, *, warmup_steps: int = 2) -> None:
        if not isinstance(config, CompileConfig):
            raise CompileRuntimeError("CUDA Graph runner requires CompileConfig")
        if config.mode is CompileMode.CUDA_GRAPH and not config.single_flight:
            raise CompileRuntimeError("shared CUDA Graph buffers require single_flight")
        self.config = config
        self.enabled = config.mode is CompileMode.CUDA_GRAPH
        self.warmup_steps = max(1, int(warmup_steps))
        self._graphs: dict[Hashable, _Captured] = {}
        self._disabled = BoundedKeys(config.max_capture_buckets)
        self._lock = RLock()
        self.capture_count = 0
        self.replay_count = 0
        self.eager_count = 0
        self.resident_bytes = 0

    @property
    def captured_keys(self) -> tuple[Hashable, ...]:
        with self._lock:
            return tuple(self._graphs)

    def _fallback_or_raise(
        self,
        key: Hashable,
        inputs: Mapping[str, torch.Tensor],
        forward: Callable[[Mapping[str, torch.Tensor]], Any],
        error: BaseException | None = None,
    ) -> Any:
        if self.config.fallback_policy is FallbackPolicy.ERROR:
            if error is not None:
                raise CompileRuntimeError(
                    f"CUDA Graph bucket {key!r} failed"
                ) from error
            raise CompileRuntimeError(f"CUDA Graph bucket {key!r} is unavailable")
        self._disabled.add(key)
        self.eager_count += 1
        return forward(inputs)

    def run(
        self,
        key: Hashable | None,
        inputs: Mapping[str, torch.Tensor],
        forward: Callable[[Mapping[str, torch.Tensor]], Any],
    ) -> Any:
        from omni_flow.compute_flow.utils.device import DeviceAdapter

        values = dict(inputs)
        if not self.enabled or key is None or not values:
            self.eager_count += 1
            return forward(values)
        devices = {value.device for value in values.values()}
        if len(devices) != 1:
            self.eager_count += 1
            return forward(values)
        adapter = DeviceAdapter(next(iter(devices)))
        if not adapter.supports_graph_capture():
            self.eager_count += 1
            return forward(values)
        with self._lock:
            if key in self._disabled:
                self.eager_count += 1
                return forward(values)
            captured = self._graphs.get(key)
            if captured is None:
                if len(self._graphs) >= self.config.max_capture_buckets:
                    return self._fallback_or_raise(key, values, forward)
                try:
                    captured = self._capture(values, forward)
                except Exception as error:
                    return self._fallback_or_raise(key, values, forward, error)
                if (
                    self.config.max_capture_bytes
                    and self.resident_bytes + captured.resident_bytes
                    > self.config.max_capture_bytes
                ):
                    drain_graph(captured)
                    return self._fallback_or_raise(key, values, forward)
                self._graphs[key] = captured
                self.resident_bytes += captured.resident_bytes
                self.capture_count += 1
            if not inputs_match(captured, values):
                drain_graph(captured)
                self._graphs.pop(key, None)
                self.resident_bytes = max(0, self.resident_bytes - captured.resident_bytes)
                return self._fallback_or_raise(key, values, forward)
            result = replay_tensor_graph(captured, values)
            self.replay_count += 1
            return result

    def _capture(
        self,
        inputs: dict[str, torch.Tensor],
        forward: Callable[[Mapping[str, torch.Tensor]], Any],
    ) -> _Captured:
        return capture_tensor_graph(inputs, forward, warmup_steps=self.warmup_steps)

    def clear(self) -> None:
        with self._lock:
            for captured in self._graphs.values():
                drain_graph(captured)
            self._graphs.clear()
            self._disabled.clear()
            self.resident_bytes = 0


__all__ = (
    "CUDAGraphBucketRunner",
    "CompileRuntimeError",
    "RegionalCompiledModule",
)
