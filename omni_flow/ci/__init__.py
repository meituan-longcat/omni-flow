"""Platform-independent CI harness primitives for Omni-Flow examples."""

from .artifacts import ArtifactStore
from .baseline import BaselineStore, baseline_key
from .context import RunContext
from .evaluators import EvaluationContext, evaluate, register_evaluator
from .manifest import Manifest, ManifestError, load_manifest
from .planner import ExecutionPlan, build_execution_plan
from .progress import DatasetProgress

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
