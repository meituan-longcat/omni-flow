# SPDX-License-Identifier: Apache-2.0
"""Common regional-compile and CUDA Graph execution primitives."""

from __future__ import annotations

from dataclasses import dataclass
from threading import RLock
from typing import Any, Callable, Hashable, Iterator, Mapping

from ..config import CompileConfig, CompileMode, FallbackPolicy


class CompileRuntimeError(RuntimeError):
    """Raised when the configured compile policy cannot be honored."""


def _tensor_tree(value: Any) -> Iterator[torch.Tensor]:
    import torch

    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _tensor_tree(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _tensor_tree(item)
    else:
        raise CompileRuntimeError(
            f"CUDA Graph outputs must be tensor trees, received {type(value)!r}"
        )


def _clone_tree(value: Any) -> Any:
    import torch

    if isinstance(value, torch.Tensor):
        return value.clone()
    if isinstance(value, tuple):
        return tuple(_clone_tree(item) for item in value)
    if isinstance(value, list):
        return [_clone_tree(item) for item in value]
    if isinstance(value, dict):
        return {name: _clone_tree(item) for name, item in value.items()}
    raise CompileRuntimeError("CUDA Graph output contains a non-tensor leaf")


def _tree_bytes(value: Any) -> int:
    return sum(item.numel() * item.element_size() for item in _tensor_tree(value))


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


@dataclass(slots=True)
class _Captured:
    graph: torch.cuda.CUDAGraph
    inputs: dict[str, torch.Tensor]
    output: Any
    resident_bytes: int


class CUDAGraphBucketRunner:
    """Bounded, exact-shape CUDA Graph cache for any diffusion model adapter.

    Buckets are selected by the adapter and must encode every non-tensor value
    that changes graph behavior (layout, sequence boundaries, CFG and cache
    mode). Input metadata is checked again at replay, so an invalid key cannot
    corrupt a request.
    """

    def __init__(self, config: CompileConfig, *, warmup_steps: int = 2) -> None:
        if not isinstance(config, CompileConfig):
            raise CompileRuntimeError("CUDA Graph runner requires CompileConfig")
        self.config = config
        self.enabled = config.mode is CompileMode.CUDA_GRAPH
        self.warmup_steps = max(1, int(warmup_steps))
        self._graphs: dict[Hashable, _Captured] = {}
        self._disabled: set[Hashable] = set()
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
        import torch

        values = dict(inputs)
        if (
            not self.enabled
            or key is None
            or not values
            or not torch.cuda.is_available()
            or any(value.device.type != "cuda" for value in values.values())
        ):
            self.eager_count += 1
            return forward(values)
        lock = self._lock if self.config.single_flight else _NullLock()
        with lock:
            if key in self._disabled:
                self.eager_count += 1
                return forward(values)
            captured = self._graphs.get(key)
            if captured is None:
                if len(self._graphs) >= self.config.max_capture_buckets:
                    return self._fallback_or_raise(key, values, forward)
                try:
                    captured = self._capture(values, forward)
                except BaseException as error:
                    return self._fallback_or_raise(key, values, forward, error)
                if (
                    self.config.max_capture_bytes
                    and self.resident_bytes + captured.resident_bytes
                    > self.config.max_capture_bytes
                ):
                    return self._fallback_or_raise(key, values, forward)
                self._graphs[key] = captured
                self.resident_bytes += captured.resident_bytes
                self.capture_count += 1
            if set(captured.inputs) != set(values):
                return self._fallback_or_raise(key, values, forward)
            for name, value in values.items():
                static = captured.inputs[name]
                if (
                    static.shape != value.shape
                    or static.stride() != value.stride()
                    or static.dtype != value.dtype
                    or static.device != value.device
                ):
                    return self._fallback_or_raise(key, values, forward)
                static.copy_(value)
            captured.graph.replay()
            self.replay_count += 1
            return _clone_tree(captured.output)

    def _capture(
        self,
        inputs: dict[str, torch.Tensor],
        forward: Callable[[Mapping[str, torch.Tensor]], Any],
    ) -> _Captured:
        import torch

        static = {name: value.clone() for name, value in inputs.items()}
        device = next(iter(static.values())).device
        stream = torch.cuda.Stream(device=device)
        current = torch.cuda.current_stream(device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for _ in range(self.warmup_steps):
                forward(static)
        current.wait_stream(stream)
        torch.cuda.synchronize(device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = forward(static)
        tuple(_tensor_tree(output))
        current.wait_stream(stream)
        resident = sum(
            value.numel() * value.element_size() for value in static.values()
        ) + _tree_bytes(output)
        return _Captured(graph, static, output, resident)

    def clear(self) -> None:
        with self._lock:
            self._graphs.clear()
            self._disabled.clear()
            self.resident_bytes = 0


class _NullLock:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *args: object) -> None:
        return None


__all__ = (
    "CUDAGraphBucketRunner",
    "CompileRuntimeError",
    "RegionalCompiledModule",
)
