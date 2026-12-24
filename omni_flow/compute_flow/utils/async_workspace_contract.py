"""Startup validation of the explicit async parent-workspace business API.

No request dispatcher, resource map or fallback is implemented here. Actual
async inherited/instance overrides remain the bound methods the caller uses.
"""
import inspect


def require_async_workspace_contract(runtime):
    missing = object()
    for name in ("prepare_workspace", "forward", "release_workspace"):
        # A sync override must not be bypassed by an inherited default async
        # implementation. Default runtimes no longer define sync aliases.
        if inspect.getattr_static(runtime, name, missing) is not missing:
            raise TypeError(f"{name}: synchronous workspace hooks are unsupported; migrate the actual override to {name}_async")
        callback = getattr(runtime, name + "_async", None)
        if not inspect.iscoroutinefunction(callback):
            raise TypeError(f"{name}_async: an explicit async workspace implementation is required")
