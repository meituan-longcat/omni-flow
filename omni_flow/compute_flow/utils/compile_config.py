# SPDX-License-Identifier: Apache-2.0
"""Immutable compile policy shared by numerical Compute backends.

No diffusion, model registry, or framework imports are needed to parse policy.
"""
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from typing import Any, ClassVar, Mapping, TypeVar

class CompileConfigError(ValueError):
    """Invalid numerical compile policy."""

_T = TypeVar("_T")

class CompileMode(str, Enum):
    EAGER = "eager"
    REGIONAL = "regional"
    CUDA_GRAPH = "cuda_graph"

class FallbackPolicy(str, Enum):
    ERROR = "error"
    EAGER = "eager"

def _as_mapping(value: object, field_name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise CompileConfigError(f"{field_name} must be a mapping")
    if not all(isinstance(key, str) for key in value):
        raise CompileConfigError(f"{field_name} keys must be strings")
    return value

def _strict_values(
    value: object,
    field_name: str,
    allowed: set[str] | frozenset[str],
) -> dict[str, Any]:
    mapping = _as_mapping(value, field_name)
    unknown = sorted(set(mapping) - set(allowed))
    if unknown:
        raise CompileConfigError(f"unknown {field_name} field(s): {', '.join(unknown)}")
    return dict(mapping)

def _enum_value(enum_type: type[_T], value: object, field_name: str) -> _T:
    if isinstance(value, enum_type):
        return value
    try:
        return enum_type(value)  # type: ignore[call-arg]
    except (TypeError, ValueError) as error:
        choices = ", ".join(member.value for member in enum_type)  # type: ignore[attr-defined]
        raise CompileConfigError(f"{field_name} must be one of: {choices}") from error

def _integer(
    value: object,
    field_name: str,
    *,
    minimum: int = 0,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CompileConfigError(f"{field_name} must be an integer")
    if value < minimum:
        qualifier = "positive" if minimum == 1 else f">= {minimum}"
        raise CompileConfigError(f"{field_name} must be {qualifier}")
    return value

@dataclass(frozen=True, slots=True)
class CompileConfig:
    mode: CompileMode = CompileMode.EAGER
    fallback_policy: FallbackPolicy = FallbackPolicy.ERROR
    max_capture_bytes: int = 0
    max_capture_buckets: int = 0
    single_flight: bool = True

    _FIELDS: ClassVar[frozenset[str]] = frozenset(
        {
            "mode",
            "fallback_policy",
            "max_capture_bytes",
            "max_capture_buckets",
            "single_flight",
        }
    )

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "mode", _enum_value(CompileMode, self.mode, "compile.mode")
        )
        object.__setattr__(
            self,
            "fallback_policy",
            _enum_value(
                FallbackPolicy, self.fallback_policy, "compile.fallback_policy"
            ),
        )
        for name in ("max_capture_bytes", "max_capture_buckets"):
            object.__setattr__(self, name, _integer(getattr(self, name), name))
        if not isinstance(self.single_flight, bool):
            raise CompileConfigError("compile.single_flight must be a boolean")
        if self.mode is CompileMode.CUDA_GRAPH and self.max_capture_buckets < 1:
            raise CompileConfigError("cuda_graph mode requires max_capture_buckets >= 1")

    @classmethod
    def from_mapping(cls, value: object) -> "CompileConfig":
        if isinstance(value, cls):
            return value
        return cls(**_strict_values(value, "compile", cls._FIELDS))

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode.value,
            "fallback_policy": self.fallback_policy.value,
            "max_capture_bytes": self.max_capture_bytes,
            "max_capture_buckets": self.max_capture_buckets,
            "single_flight": self.single_flight,
        }

