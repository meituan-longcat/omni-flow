"""Explicit, task-local framework context for legacy forward adapters."""

from __future__ import annotations

import contextvars
from dataclasses import dataclass
from typing import Any, Mapping

from ..protocol import RequestKey, TokenPath


@dataclass(frozen=True)
class ForwardInvocation:
    request: RequestKey
    node_key: str
    activation_id: str
    group_id: str
    user_meta: Mapping[str, Any]
    config: Mapping[str, Any]
    base_path: TokenPath


_CURRENT: contextvars.ContextVar[ForwardInvocation | None] = contextvars.ContextVar(
    "omni_flow_control_flow_forward_invocation", default=None
)


def current_forward_invocation() -> ForwardInvocation:
    value = _CURRENT.get()
    if value is None:
        raise RuntimeError("no token-path forward invocation is active")
    return value


__all__ = ["ForwardInvocation", "current_forward_invocation"]
