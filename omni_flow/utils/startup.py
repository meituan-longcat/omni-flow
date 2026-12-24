"""Interpreter setup for process-lifetime service owners, before admission.

This does not disable cyclic collection: allocations after freezing continue
through normal GC. Frozen startup objects stay outside GC until process exit;
callers must not use this operation during request handling or service reload.
"""

import gc
from collections.abc import Mapping


def startup_gc_enabled(config: Mapping[str, object]) -> bool:
    enabled = config.get("freeze_gc_on_start", True)
    if not isinstance(enabled, bool):
        raise ValueError("freeze_gc_on_start must be a boolean")
    return enabled


def freeze_startup_heap(enabled: bool) -> tuple[int, int] | None:
    """Return frozen-object counts, without changing automatic GC enablement."""
    if not isinstance(enabled, bool):
        raise ValueError("freeze_gc_on_start must be a boolean")
    if not enabled:
        return None
    before = gc.get_freeze_count()
    gc.freeze()
    return before, gc.get_freeze_count()
