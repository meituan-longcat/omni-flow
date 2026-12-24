# SPDX-License-Identifier: Apache-2.0
"""Request-scoped diffusion acceleration contracts and reference policies."""

from .base import (
    AccelerationBackend,
    CacheAction,
    CacheDecision,
    CacheFeatureEntry,
    CacheFeatureRole,
    CacheFeatureValue,
    CacheObservation,
    CachePhase,
    CacheStateKey,
    CacheStateStore,
)
from .cache_dit import CacheDitPolicy, CacheDitRuntime
from .decision import (
    CacheDecisionBatch,
    DecisionConsensus,
    LocalDecisionConsensus,
    converge_decision,
)
from .profiles import (
    CacheBlockRole,
    CacheDitProfileEvaluator,
    CacheDitTopology,
    FeatureSnapshot,
    FeatureVector,
    TaylorFeaturePredictor,
    TransformerBlockPlan,
    relative_l1_change,
)

__all__ = (
    "AccelerationBackend",
    "CacheAction",
    "CacheBlockRole",
    "CacheDecision",
    "CacheDecisionBatch",
    "CacheDitPolicy",
    "CacheDitProfileEvaluator",
    "CacheDitRuntime",
    "CacheDitTopology",
    "CacheFeatureEntry",
    "CacheFeatureRole",
    "CacheFeatureValue",
    "CacheObservation",
    "CachePhase",
    "CacheStateKey",
    "CacheStateStore",
    "DecisionConsensus",
    "FeatureSnapshot",
    "FeatureVector",
    "LocalDecisionConsensus",
    "TaylorFeaturePredictor",
    "TransformerBlockPlan",
    "converge_decision",
    "relative_l1_change",
)
