# SPDX-License-Identifier: Apache-2.0
"""Post-load quantization for eager, TP and SP diffusion modules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

from ..config import QuantizationConfig


class QuantizationRuntimeError(RuntimeError):
    """Raised when an enabled quantization profile cannot be installed."""


@dataclass(frozen=True, slots=True)
class QuantizationReport:
    profile: str
    module_names: tuple[str, ...]
    logical_weight_bytes: int

    @property
    def quantized_modules(self) -> int:
        return len(self.module_names)


def _profile(config: QuantizationConfig) -> str | None:
    weight = None if config.weight is None else config.weight.lower().replace("-", "_")
    activation = (
        None
        if config.activation is None
        else config.activation.lower().replace("-", "_")
    )
    if weight in (None, "none"):
        if activation not in (None, "none"):
            raise QuantizationRuntimeError(
                "activation quantization requires weight quantization"
            )
        return None
    if weight in {"int8", "int8_weight_only", "w8"}:
        if activation in (None, "none"):
            return "int8_weight_only"
        if activation in {"int8", "dynamic_int8"}:
            return "int8_dynamic"
        raise QuantizationRuntimeError(
            f"INT8 weights do not support activation scheme {config.activation!r}"
        )
    if weight in {"float8", "fp8", "fp8_weight_only"}:
        if activation in (None, "none"):
            return "fp8_weight_only"
        if activation in {"float8", "fp8", "dynamic_fp8"}:
            return "fp8_dynamic"
        raise QuantizationRuntimeError(
            f"FP8 weights do not support activation scheme {config.activation!r}"
        )
    raise QuantizationRuntimeError(
        f"unsupported diffusion weight quantization: {config.weight!r}"
    )


def _torchao_config(profile: str):
    try:
        from torchao.quantization import (
            Float8DynamicActivationFloat8WeightConfig,
            Float8WeightOnlyConfig,
            Int8DynamicActivationInt8WeightConfig,
            Int8WeightOnlyConfig,
        )
    except ImportError as error:
        raise QuantizationRuntimeError(
            "enabled quantization requires torchao"
        ) from error
    return {
        "int8_weight_only": Int8WeightOnlyConfig,
        "int8_dynamic": Int8DynamicActivationInt8WeightConfig,
        "fp8_weight_only": Float8WeightOnlyConfig,
        "fp8_dynamic": Float8DynamicActivationFloat8WeightConfig,
    }[profile]()


def _linear_like(module: nn.Module) -> bool:
    import torch

    weight = getattr(module, "weight", None)
    return (
        isinstance(weight, torch.Tensor)
        and weight.ndim == 2
        and hasattr(module, "in_features")
        and hasattr(module, "out_features")
    )


def quantize_linear_modules(
    model: nn.Module,
    config: QuantizationConfig,
    *,
    exclude: Iterable[str] = (),
    filter_fn: Callable[[str, nn.Module], bool] | None = None,
) -> QuantizationReport:
    """Quantize linear weights after checkpoint/shard loading.

    torchao's tensor-subclass linear dispatch also works for OmniFlow's
    ColumnParallelLinear and RowParallelLinear because their forward uses
    ``torch.nn.functional.linear``. Quantized tied weights are installed once
    and the same Parameter object is rebound to every consumer.
    """

    import torch
    from torch import nn

    if not isinstance(model, nn.Module) or not isinstance(config, QuantizationConfig):
        raise QuantizationRuntimeError("invalid quantization target or configuration")
    profile = _profile(config)
    if profile is None:
        return QuantizationReport("none", (), 0)
    from omni_flow.compute_flow.utils.modeling.storage_policy import require_mutable_storage
    require_mutable_storage(model)
    excluded = tuple(str(value) for value in exclude)
    ao_config = _torchao_config(profile)
    try:
        from torchao.quantization import quantize_
    except ImportError as error:  # pragma: no cover - guarded above
        raise QuantizationRuntimeError(
            "enabled quantization requires torchao"
        ) from error

    converted: dict[int, nn.Parameter] = {}
    names: list[str] = []
    logical_bytes = 0
    for name, module in model.named_modules():
        if not _linear_like(module):
            continue
        public_name = name or "<root>"
        if any(
            public_name == prefix or public_name.startswith(prefix + ".")
            for prefix in excluded
        ):
            continue
        if filter_fn is not None and not filter_fn(public_name, module):
            continue
        weight = module.weight
        weight_attributes = dict(vars(weight))
        identity = id(weight)
        if identity in converted:
            module.weight = converted[identity]
            names.append(public_name)
            continue
        logical_bytes += weight.numel() * weight.element_size()
        if isinstance(module, nn.Linear):
            quantize_(module, ao_config)
            quantized = module.weight
        else:
            # Quantize a view through nn.Linear, then retain the tensor subclass
            # in the original TP module. No model forward behavior is replaced.
            # Allocate the temporary shell on meta to avoid duplicating full
            # weight memory on the accelerator before rebinding ``weight``.
            temporary = nn.Linear(
                weight.shape[1],
                weight.shape[0],
                bias=False,
                device="meta",
                dtype=weight.dtype,
            )
            temporary.weight = weight
            quantize_(temporary, ao_config)
            quantized = temporary.weight
            module.weight = quantized
        # TP/EP shard metadata participates in MemoryManager's global name.
        # torchao replaces the Parameter object, so carry public/runtime
        # attributes to the packed Parameter explicitly.
        for key, value in weight_attributes.items():
            if key == "tensor_impl":
                continue
            try:
                setattr(quantized, key, value)
            except Exception:
                pass
        converted[identity] = quantized
        names.append(public_name)
    if not names:
        raise QuantizationRuntimeError(
            "quantization selected no compatible linear modules"
        )
    return QuantizationReport(profile, tuple(names), logical_bytes)


__all__ = (
    "QuantizationReport",
    "QuantizationRuntimeError",
    "quantize_linear_modules",
)
