"""Startup-time ``torch.compile`` lifecycle for decoder submodules."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import logging
import os
from pathlib import Path
from typing import Any

import torch

from omni_flow.compute_flow.utils.device import get_device_backend

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DecoderCompileConfig:
    """Deployment-owned options for compiling model-declared decoder regions."""

    enabled: bool = False
    fullgraph: bool = True
    dynamic: bool = False
    backend: str | None = None
    mode: str | None = None
    cache_dir: str | None = None
    fallback_to_eager: bool = True
    options: Mapping[str, Any] = field(default_factory=dict)
    tensor_graph: Mapping[str, Any] | None = None

    @classmethod
    def from_mapping(
        cls, value: Mapping[str, Any] | bool | None
    ) -> "DecoderCompileConfig":
        if value is None:
            return cls()
        if isinstance(value, bool):
            return cls(enabled=value)
        if not isinstance(value, Mapping):
            raise TypeError("decoder compile configuration must be a mapping or boolean")
        values = dict(value)
        options = values.pop("options", {})
        if not isinstance(options, Mapping):
            raise TypeError("decoder compile options must be a mapping")
        unknown = set(values).difference(
            {
                "tensor_graph",
                "enabled",
                "fullgraph",
                "dynamic",
                "backend",
                "mode",
                "cache_dir",
                "fallback_to_eager",
            }
        )
        if unknown:
            raise ValueError(f"unknown decoder compile settings: {sorted(unknown)}")
        return cls(options=dict(options), **values)


@dataclass(frozen=True)
class DecoderCompileSpec:
    """One model-owned callable that can be compiled before serving starts."""

    name: str
    target: Callable[..., Any]
    example_args: tuple[Any, ...]
    install: Callable[[Callable[..., Any]], None]
    example_kwargs: Mapping[str, Any] = field(default_factory=dict)
    reset_after_warmup: Callable[[], None] | None = None
    mutable_module_state: bool = False
    compatible_with_device_graph: bool = False
    # Additional model-owned shapes, using the same example_kwargs. Warm
    # singleton and batched specializations before accepting requests.
    additional_example_args: tuple[tuple[Any, ...], ...] = ()
    tensor_graph_safe: bool = False
    install_tensor_graph: Callable[[Callable[..., Any]], None] | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("decoder compile spec name cannot be empty")
        if not callable(self.target) or not callable(self.install):
            raise TypeError("decoder compile target and install must be callable")
        if not isinstance(self.example_args, tuple):
            raise TypeError("decoder compile example_args must be a tuple")
        if not _tensor_devices((self.example_args, self.example_kwargs)):
            raise ValueError("compile examples must contain a tensor")
        for args in self.additional_example_args:
            if not isinstance(args, tuple):
                raise TypeError("additional compile example args must be tuples")
            if not _tensor_devices((args, self.example_kwargs)):
                raise ValueError("additional compile examples must contain a tensor")


@dataclass(frozen=True)
class DecoderCompileResult:
    name: str
    compiled: bool
    error: str | None = None


def _tensor_devices(value: Any) -> set[torch.device]:
    if isinstance(value, torch.Tensor):
        return {value.device}
    if isinstance(value, (tuple, list)):
        result: set[torch.device] = set()
        for item in value:
            result.update(_tensor_devices(item))
        return result
    if isinstance(value, Mapping):
        result = set()
        for item in value.values():
            result.update(_tensor_devices(item))
        return result
    return set()


def _same_device(left: torch.device, right: torch.device) -> bool:
    if left.type != right.type:
        return False
    return left.index is None or right.index is None or left.index == right.index


class DecoderCompileRunner:
    """Compile model-declared regions once and install eager fallback on failure."""

    def __init__(
        self,
        device: torch.device | str,
        config: DecoderCompileConfig | Mapping[str, Any] | bool | None = None,
        *,
        device_graph_enabled: bool = False,
    ) -> None:
        self.device = torch.device(device)
        self.config = (
            config
            if isinstance(config, DecoderCompileConfig)
            else DecoderCompileConfig.from_mapping(config)
        )
        self.device_graph_enabled = bool(device_graph_enabled)
        self._results: dict[str, DecoderCompileResult] = {}
        self._environment_initialized = False
        self._tensor_regions = []
        self._tensor_region_restores = []

    @property
    def results(self) -> tuple[DecoderCompileResult, ...]:
        return tuple(self._results.values())

    def _initialize_environment(self) -> None:
        if self._environment_initialized:
            return
        self._environment_initialized = True
        cache_dir = self.config.cache_dir
        if not cache_dir:
            return
        path = str(Path(cache_dir).expanduser().resolve())
        Path(path).mkdir(parents=True, exist_ok=True)
        for name in ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR"):
            current = os.environ.get(name)
            if current and str(Path(current).expanduser().resolve()) != path:
                logger.warning(
                    "%s already points to %s; keeping it instead of requested %s",
                    name,
                    current,
                    path,
                )
                continue
            os.environ[name] = path

    def clear(self):
        # Keep bindings and model ownership intact if any physical drain fails.
        for region in self._tensor_regions:
            region.clear()
        for install, target in self._tensor_region_restores:
            install(target)
        self._tensor_regions.clear()
        self._tensor_region_restores.clear()

    def compile(self, spec: DecoderCompileSpec) -> bool:
        if spec.name in self._results:
            raise ValueError(f"duplicate decoder compile spec {spec.name!r}")
        if not self.config.enabled:
            spec.install(spec.target)
            self._results[spec.name] = DecoderCompileResult(spec.name, False)
            return False
        if self.device_graph_enabled and not spec.compatible_with_device_graph:
            raise ValueError(
                f"decoder compile spec {spec.name!r} is incompatible with device graph"
            )
        devices = _tensor_devices(
            (spec.example_args, spec.additional_example_args, spec.example_kwargs)
        )
        if devices and any(not _same_device(device, self.device) for device in devices):
            raise ValueError(
                f"decoder compile spec {spec.name!r} uses devices {devices}, "
                f"expected {self.device}"
            )
        if self.config.tensor_graph is not None:
            if not spec.tensor_graph_safe or spec.mutable_module_state or self.device_graph_enabled:
                raise ValueError(f'{spec.name}: tensor graph requires a declared pure region without mutable state or an outer graph')
            if self.device.type == 'cpu' or not get_device_backend(self.device).supports_graph_capture():
                raise ValueError(f'tensor graph regions require a graph-capable accelerator, got {self.device.type!r}')
            from omni_flow.compute_flow.utils.tensor_region import TensorRegion
            region = TensorRegion(spec.target, self.config.tensor_graph)
            try:
                region(*spec.example_args, **dict(spec.example_kwargs))
                for args in spec.additional_example_args:
                    region(*args, **dict(spec.example_kwargs))
            except BaseException:
                region.clear()
                raise
            compiled = region.runner.capture_count > 0
            if not compiled and not self.config.fallback_to_eager:
                region.clear()
                raise RuntimeError(f'{spec.name}: startup tensor graph capture unavailable')
            try:
                (spec.install_tensor_graph or spec.install)(region)
            except BaseException:
                region.clear()
                raise
            self._tensor_regions.append(region)
            self._tensor_region_restores.append((spec.install, spec.target))
            self._results[spec.name] = DecoderCompileResult(
                spec.name, compiled, None if compiled else 'startup tensor graph capture unavailable')
            return compiled
        self._initialize_environment()
        eager = spec.target
        try:
            options = dict(self.config.options)
            resolved_backend = self.config.backend
            device_backend = (
                get_device_backend(self.device) if self.device.type != "cpu" else None
            )
            if resolved_backend is None and device_backend is not None:
                backend_default = device_backend.default_compile_backend()
                if backend_default != "inductor":
                    resolved_backend = backend_default
            is_inductor = resolved_backend is None or resolved_backend == "inductor"
            supports_inductor = getattr(device_backend, "supports_inductor_options", None)
            if (
                is_inductor
                and callable(supports_inductor)
                and not supports_inductor()
            ):
                is_inductor = False
                resolved_backend = device_backend.default_compile_backend()
            if resolved_backend == "eager":
                spec.install(eager)
                self._results[spec.name] = DecoderCompileResult(spec.name, False)
                return False
            if is_inductor:
                if self.config.mode is not None:
                    from torch._inductor import list_mode_options
                    options = {
                        **list_mode_options(self.config.mode, self.config.dynamic),
                        **options,
                    }
                # Fusion must preserve the low-precision rounding boundaries
                # of the declared eager region. Otherwise upgrading Inductor
                # can change encoder/decoder outputs even with fixed weights.
                # Explicit deployment options still take precedence.
                options.setdefault("emulate_precision_casts", True)
            else:
                options = {
                    key: value
                    for key, value in options.items()
                    if not str(key).startswith("triton.")
                    and str(key) != "emulate_precision_casts"
                }
            kwargs: dict[str, Any] = {
                "fullgraph": self.config.fullgraph,
                "dynamic": self.config.dynamic,
                "options": options,
            }
            if resolved_backend is not None:
                kwargs["backend"] = resolved_backend
            if not is_inductor:
                if self.config.mode is not None:
                    kwargs["mode"] = self.config.mode
                    if not options:
                        kwargs.pop("options", None)
            compiled = torch.compile(eager, **kwargs)
            compiled(*spec.example_args, **dict(spec.example_kwargs))
            for args in spec.additional_example_args:
                compiled(*args, **dict(spec.example_kwargs))
            if self.device.type != "cpu":
                get_device_backend(self.device).synchronize(self.device)
            if spec.reset_after_warmup is not None:
                spec.reset_after_warmup()
            spec.install(compiled)
        except Exception as exc:
            if spec.reset_after_warmup is not None:
                spec.reset_after_warmup()
            spec.install(eager)
            self._results[spec.name] = DecoderCompileResult(
                spec.name, False, f"{type(exc).__name__}: {exc}"
            )
            if not self.config.fallback_to_eager:
                raise
            logger.exception(
                "decoder compile failed name=%s; using eager", spec.name
            )
            return False
        self._results[spec.name] = DecoderCompileResult(spec.name, True)
        logger.info("compiled decoder region name=%s", spec.name)
        return True

    def compile_all(self, specs: Sequence[DecoderCompileSpec]) -> int:
        return sum(bool(self.compile(spec)) for spec in specs)


__all__ = [
    "DecoderCompileConfig",
    "DecoderCompileResult",
    "DecoderCompileRunner",
    "DecoderCompileSpec",
]
