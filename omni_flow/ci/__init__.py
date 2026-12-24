"""Platform-independent CI harness primitives for Omni-Flow examples."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "ArtifactStore": (".artifacts", "ArtifactStore"),
    "BaselineStore": (".baseline", "BaselineStore"),
    "DatasetProgress": (".progress", "DatasetProgress"),
    "EvaluationContext": (".evaluators", "EvaluationContext"),
    "ExecutionPlan": (".planner", "ExecutionPlan"),
    "Manifest": (".manifest", "Manifest"),
    "ManifestError": (".manifest", "ManifestError"),
    "RunContext": (".context", "RunContext"),
    "baseline_key": (".baseline", "baseline_key"),
    "build_execution_plan": (".planner", "build_execution_plan"),
    "evaluate": (".evaluators", "evaluate"),
    "load_manifest": (".manifest", "load_manifest"),
    "register_evaluator": (".evaluators", "register_evaluator"),
}

__all__ = [
    "ArtifactStore",
    "BaselineStore",
    "DatasetProgress",
    "ExecutionPlan",
    "EvaluationContext",
    "Manifest",
    "ManifestError",
    "RunContext",
    "build_execution_plan",
    "baseline_key",
    "evaluate",
    "load_manifest",
    "register_evaluator",
]


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(import_module(module_name, __name__), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
