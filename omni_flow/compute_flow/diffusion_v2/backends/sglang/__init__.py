# SPDX-License-Identifier: Apache-2.0
"""Narrow adapters for audited SGLang foundation capabilities."""

from .executor import (
    EXTERNAL_FORWARD_ABI_VERSION,
    SglangExecutionBackend,
    SglangExternalForwardEndpoint,
    SglangExternalForwardError,
)
from .paged_kv import (
    PagedKVBranch,
    PagedKVPlannerError,
    PagedKVPrefixMiss,
    PagedKVSlotPlan,
    PrefixResidency,
    SglangPagedKVPlanner,
)
from .runtime_endpoint import (
    BatchForward,
    BatchForwardResult,
    ResidentSglangEndpoint,
)

__all__ = (
    "EXTERNAL_FORWARD_ABI_VERSION",
    "SglangExecutionBackend",
    "SglangExternalForwardEndpoint",
    "SglangExternalForwardError",
    "PagedKVBranch",
    "PagedKVPlannerError",
    "PagedKVPrefixMiss",
    "PagedKVSlotPlan",
    "PrefixResidency",
    "SglangPagedKVPlanner",
    "BatchForward",
    "BatchForwardResult",
    "ResidentSglangEndpoint",
)
