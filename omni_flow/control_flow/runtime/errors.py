"""Runtime-only invariant and lifecycle errors."""


class RuntimeInvariantError(RuntimeError):
    """The deterministic runtime observed an impossible state transition."""


class GraphAlreadySettledError(RuntimeError):
    """Business work was submitted after the graph's final result."""


class DynamicCountConflictError(RuntimeInvariantError):
    """Two events supplied different values for one ABC dynamic threshold."""


__all__ = [
    "DynamicCountConflictError",
    "GraphAlreadySettledError",
    "RuntimeInvariantError",
]
