"""Opt-in runtime diagnostics for node, bucket, and ordering decisions."""

from __future__ import annotations

import os
from collections.abc import Iterable

from omni_flow.utils import logging


logger = logging.getLogger(__name__)

_ENV_KEY = "OMNI_FLOW_RUNTIME_DIAGNOSTICS"
_LIST_LIMIT = 16


def runtime_diagnostics_enabled() -> bool:
    return os.environ.get(_ENV_KEY, "").strip().lower() in {
        "1", "true", "yes", "on",
    }


def runtime_diagnostic(message: str, *args: object) -> None:
    """Write one diagnostic line only when the dedicated switch is enabled."""

    if runtime_diagnostics_enabled():
        logger.info(message, *args)


def bounded(values: Iterable[object], limit: int = _LIST_LIMIT) -> tuple[object, ...]:
    """Materialize a stable-size diagnostic sequence.

    Callers must invoke this only inside ``runtime_diagnostics_enabled`` guards
    so disabled diagnostics allocate nothing on the runtime hot path.
    """

    iterator = iter(values)
    items: list[object] = []
    for _index in range(limit):
        try:
            items.append(next(iterator))
        except StopIteration:
            return tuple(items)
    try:
        next(iterator)
    except StopIteration:
        return tuple(items)
    return tuple(items) + ("...+more",)


__all__ = ["bounded", "runtime_diagnostic", "runtime_diagnostics_enabled"]
