"""Release framework-held numerical bindings after the real compute fence.

This is tensor-reference cleanup at the numerical boundary. It performs no MM
operation, marks no receipt complete, clears no original request owner, and
cannot authorize retirement. Native close still checks escaped live views.
"""


def numerical_runners(runners, *, caches=()):
    """Enumerate startup-declared auxiliary compute planes before fencing."""
    result = []
    pending = list(runners)
    for cache in caches:
        if cache is not None:
            pending.extend(view.model_runner for view in getattr(cache, "_native_draft_views", ()))
    while pending:
        runner = pending.pop()
        if runner is None or any(runner is old for old in result):
            continue
        result.append(runner)
        cache = getattr(runner, "request_cache", None)
        if cache is not None:
            pending.extend(view.model_runner for view in getattr(cache, "_native_draft_views", ()))
    return result


def release_numerical_bindings(*, workers, runners, caches):
    """Detach known numerical roots; caller already fenced actual devices.

    The draft views themselves remain attached until external_pool drops their
    registered numerical planes. Never clear that list before its views have
    been visited, and never forcibly clear an escaped invocation/execution.
    """
    for worker in workers:
        if hasattr(worker, "_omni_numerical_bundle"):
            worker._omni_numerical_bundle = None
    for runner in runners:
        if hasattr(runner, "_omni_numerical_sampler"):
            runner._omni_numerical_sampler = None
    seen = []
    for cache in caches:
        for view in (cache, *getattr(cache, "_native_draft_views", ())):
            if any(view is old for old in seen):
                continue
            seen.append(view)
            for name in ("_native_numerical_driver", "_native_numerical_driver_scheduler",
                         "_native_numerical_layout"):
                if hasattr(view, name):
                    setattr(view, name, None)
