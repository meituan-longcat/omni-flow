# SPDX-License-Identifier: Apache-2.0
"""Shared framework-free primitive validators for Diffusion V2 contracts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import Enum
import re
from typing import Any, TypeVar

from .identity import FrozenParams

_EnumT = TypeVar("_EnumT", bound=Enum)

DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")
PROGRAM_ID_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.:/-]{0,159}$")
VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+~-]{0,63}$")
UNPINNED_VERSIONS = frozenset({"latest", "main", "master", "head"})


def require_token(value: object, name: str, error_cls: type[Exception]) -> str:
    if not isinstance(value, str) or not value or any(char.isspace() for char in value):
        raise error_cls(f"{name} must be a non-empty token")
    return value


def require_digest(value: object, name: str, error_cls: type[Exception]) -> str:
    if not isinstance(value, str) or not DIGEST_RE.fullmatch(value):
        raise error_cls(f"{name} must be a BLAKE2b-256 digest")
    return value


def require_identifier(value: object, field_name: str, error_cls: type[Exception]) -> str:
    if not isinstance(value, str) or not PROGRAM_ID_RE.fullmatch(value):
        raise error_cls(f"{field_name} is not a valid identifier: {value!r}")
    return value


def require_version(value: object, field_name: str, error_cls: type[Exception]) -> str:
    if not isinstance(value, str) or not VERSION_RE.fullmatch(value):
        raise error_cls(f"{field_name} is not a pinned version: {value!r}")
    if value.lower() in UNPINNED_VERSIONS:
        raise error_cls(f"{field_name} must be pinned")
    return value


def require_boolean(value: object, field_name: str, error_cls: type[Exception]) -> bool:
    if not isinstance(value, bool):
        raise error_cls(f"{field_name} must be a boolean")
    return value


def require_non_negative_int(
    value: object, field_name: str, error_cls: type[Exception], *, suffix: str = "non-negative"
) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise error_cls(f"{field_name} must be {suffix}")
    return value


def require_positive_int(
    value: object, field_name: str, error_cls: type[Exception], *, suffix: str = "positive"
) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise error_cls(f"{field_name} must be {suffix}")
    return value


def require_mapping(
    value: object, field_name: str, error_cls: type[Exception], *, detail: str = "a string-keyed mapping"
) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise error_cls(f"{field_name} must be {detail}")
    return value


def require_sequence(value: object, field_name: str, error_cls: type[Exception]) -> Sequence[Any]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise error_cls(f"{field_name} must be a sequence")
    return value


def require_strict_mapping(
    value: object,
    field_name: str,
    required: set[str] | frozenset[str],
    optional: set[str] | frozenset[str],
    error_cls: type[Exception],
) -> dict[str, Any]:
    data = dict(require_mapping(value, field_name, error_cls))
    missing = sorted(set(required) - set(data))
    unknown = sorted(set(data) - set(required) - set(optional))
    if missing:
        raise error_cls(f"missing {field_name} fields: {', '.join(missing)}")
    if unknown:
        raise error_cls(f"unknown {field_name} fields: {', '.join(unknown)}")
    return data


def require_string_enum(
    enum_type: type[_EnumT], value: object, field_name: str, error_cls: type[Exception]
) -> _EnumT:
    if isinstance(value, enum_type):
        return value
    if not isinstance(value, str):
        raise error_cls(f"{field_name} must be a string enum value")
    try:
        return enum_type(value)
    except ValueError as exc:
        raise error_cls(f"unsupported {field_name}: {value!r}") from exc


def require_frozen_params(
    value: object, field_name: str, error_cls: type[Exception]
) -> FrozenParams:
    if isinstance(value, FrozenParams):
        return value
    try:
        return FrozenParams(require_mapping(value, field_name, error_cls))
    except ValueError as exc:
        raise error_cls(str(exc)) from exc
