"""Standalone, optional Kubernetes integration adapters for OmniFlow.

Strictly isolated from `omni_flow.control_flow` and `omni_flow.deploy.launch`:
core scheduling, multi-node draining, and stateful scale-in work identically
without Kubernetes or without Kubernetes API RBAC permissions.
"""

from .pod_deletion_cost import (
    DELETION_COST_ANNOTATION,
    K8sApiError,
    K8sPermissionDenied,
    K8sPodAnnotationClient,
    PodDeletionCostSyncer,
    build_pod_disruption_budget,
    build_prestop_drain_hook,
    build_probes,
)
from .scale_in_controller import K8sScaleInController

__all__ = [
    "DELETION_COST_ANNOTATION",
    "K8sApiError",
    "K8sPermissionDenied",
    "K8sPodAnnotationClient",
    "K8sScaleInController",
    "PodDeletionCostSyncer",
    "build_pod_disruption_budget",
    "build_prestop_drain_hook",
    "build_probes",
]
