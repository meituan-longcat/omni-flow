# SPDX-License-Identifier: Apache-2.0
"""Numerical-oracle profiles for Cache-DiT feature decisions.

The module deliberately operates on immutable host vectors. Model adapters may
lower the same contracts to device kernels after numerical parity is proven.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

from ..config import CacheDitConfig
from .base import CacheAccelerationError


class CacheBlockRole(str, Enum):
    FRONT_PROBE = "front_probe"
    BACK_CAPTURE = "back_capture"


@dataclass(frozen=True, slots=True)
class TransformerBlockPlan:
    component_id: str
    front_blocks: tuple[str, ...]
    back_blocks: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.component_id, str) or not self.component_id.strip():
            raise CacheAccelerationError("transformer component_id must be non-empty")
        front = _names(self.front_blocks, "front_blocks")
        back = _names(self.back_blocks, "back_blocks")
        if not front or not back:
            raise CacheAccelerationError(
                "Cache-DiT transformer requires front and back block lists"
            )
        if set(front).intersection(back):
            raise CacheAccelerationError("front and back blocks must not overlap")
        object.__setattr__(self, "front_blocks", front)
        object.__setattr__(self, "back_blocks", back)

    def qualified(self, role: CacheBlockRole) -> tuple[str, ...]:
        blocks = (
            self.front_blocks
            if role is CacheBlockRole.FRONT_PROBE
            else self.back_blocks
        )
        return tuple(f"{self.component_id}:{block}" for block in blocks)


@dataclass(frozen=True, slots=True)
class CacheDitTopology:
    transformers: tuple[TransformerBlockPlan, ...]

    def __post_init__(self) -> None:
        transformers = tuple(self.transformers)
        if not transformers or not all(
            isinstance(item, TransformerBlockPlan) for item in transformers
        ):
            raise CacheAccelerationError(
                "Cache-DiT topology requires transformer block plans"
            )
        component_ids = tuple(item.component_id for item in transformers)
        if len(set(component_ids)) != len(component_ids):
            raise CacheAccelerationError("transformer component ids must be unique")
        qualified = tuple(
            name
            for transformer in transformers
            for role in (CacheBlockRole.FRONT_PROBE, CacheBlockRole.BACK_CAPTURE)
            for name in transformer.qualified(role)
        )
        if len(set(qualified)) != len(qualified):
            raise CacheAccelerationError("qualified cache block names must be unique")
        object.__setattr__(self, "transformers", transformers)

    @classmethod
    def single_transformer(
        cls, component_id: str, config: CacheDitConfig
    ) -> CacheDitTopology:
        if not isinstance(config, CacheDitConfig):
            raise CacheAccelerationError("topology factory requires CacheDitConfig")
        return cls(
            (
                TransformerBlockPlan(
                    component_id,
                    config.front_blocks,
                    config.back_blocks,
                ),
            )
        )

    def blocks(self, role: CacheBlockRole) -> tuple[str, ...]:
        return tuple(
            name
            for transformer in self.transformers
            for name in transformer.qualified(role)
        )


@dataclass(frozen=True, slots=True)
class FeatureVector:
    name: str
    values: tuple[float, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise CacheAccelerationError("feature vector name must be non-empty")
        if isinstance(self.values, (str, bytes, bytearray)):
            raise CacheAccelerationError("feature vector values must be numeric")
        try:
            values = tuple(float(value) for value in self.values)
        except (TypeError, ValueError) as error:
            raise CacheAccelerationError(
                "feature vector values must be numeric"
            ) from error
        if not values or not all(math.isfinite(value) for value in values):
            raise CacheAccelerationError(
                "feature vector values must be non-empty and finite"
            )
        object.__setattr__(self, "values", values)


@dataclass(frozen=True, slots=True)
class FeatureSnapshot:
    step_index: int
    features: tuple[FeatureVector, ...]

    def __post_init__(self) -> None:
        if (
            isinstance(self.step_index, bool)
            or not isinstance(self.step_index, int)
            or self.step_index < 0
        ):
            raise CacheAccelerationError("feature step_index must be non-negative")
        features = tuple(self.features)
        if not features or not all(
            isinstance(item, FeatureVector) for item in features
        ):
            raise CacheAccelerationError("feature snapshot must be non-empty")
        if len({item.name for item in features}) != len(features):
            raise CacheAccelerationError("feature names must be unique per snapshot")
        object.__setattr__(
            self, "features", tuple(sorted(features, key=lambda item: item.name))
        )

    def select(self, names: tuple[str, ...]) -> FeatureSnapshot:
        by_name = {item.name: item for item in self.features}
        if not set(names).issubset(by_name):
            missing = sorted(set(names) - set(by_name))
            raise CacheAccelerationError(
                f"feature topology mismatch: missing={missing}"
            )
        return FeatureSnapshot(self.step_index, tuple(by_name[name] for name in names))


def relative_l1_change(
    reference: FeatureSnapshot,
    current: FeatureSnapshot,
    *,
    epsilon: float = 1e-12,
) -> float:
    """Conservative maximum normalized L1 change across named features."""

    if not math.isfinite(epsilon) or epsilon <= 0.0:
        raise CacheAccelerationError("relative change epsilon must be positive")
    reference_by_name = {item.name: item for item in reference.features}
    current_by_name = {item.name: item for item in current.features}
    if set(reference_by_name) != set(current_by_name):
        raise CacheAccelerationError("feature snapshots have different names")
    changes: list[float] = []
    for name in sorted(reference_by_name):
        before = reference_by_name[name].values
        after = current_by_name[name].values
        if len(before) != len(after):
            raise CacheAccelerationError("feature snapshots have different shapes")
        numerator = sum(abs(right - left) for left, right in zip(before, after))
        denominator = max(sum(abs(value) for value in before), epsilon)
        changes.append(numerator / denominator)
    return max(changes)


class TaylorFeaturePredictor:
    """Lagrange extrapolation oracle over exact refresh snapshots."""

    def __init__(self, *, order: int = 2) -> None:
        if isinstance(order, bool) or not isinstance(order, int) or not 1 <= order <= 3:
            raise CacheAccelerationError("Taylor predictor order must be in [1, 3]")
        self.order = order
        self._history: list[FeatureSnapshot] = []

    @property
    def ready(self) -> bool:
        return len(self._history) >= self.order + 1

    def record(self, snapshot: FeatureSnapshot) -> None:
        self.validate_record(snapshot)
        self._history.append(snapshot)
        del self._history[: -(self.order + 1)]

    def validate_record(self, snapshot: FeatureSnapshot) -> None:
        if not isinstance(snapshot, FeatureSnapshot):
            raise CacheAccelerationError("Taylor history requires FeatureSnapshot")
        if self._history and snapshot.step_index <= self._history[-1].step_index:
            raise CacheAccelerationError("Taylor history steps must be increasing")
        if self._history:
            _require_same_schema(self._history[-1], snapshot)

    def predict(self, step_index: int) -> FeatureSnapshot:
        if not self.ready:
            raise CacheAccelerationError("Taylor predictor history is not ready")
        if (
            isinstance(step_index, bool)
            or not isinstance(step_index, int)
            or step_index <= self._history[-1].step_index
        ):
            raise CacheAccelerationError("Taylor prediction must target a future step")
        points = self._history[-(self.order + 1) :]
        weights = tuple(
            _lagrange_weight(
                tuple(item.step_index for item in points), index, step_index
            )
            for index in range(len(points))
        )
        features: list[FeatureVector] = []
        for feature_index, feature in enumerate(points[0].features):
            values = tuple(
                sum(
                    weights[point_index]
                    * points[point_index].features[feature_index].values[value_index]
                    for point_index in range(len(points))
                )
                for value_index in range(len(feature.values))
            )
            features.append(FeatureVector(feature.name, values))
        return FeatureSnapshot(step_index, tuple(features))

    def clear(self) -> None:
        self._history.clear()


class CacheDitProfileEvaluator:
    """Profile-specific statistic state, isolated from skip scheduling state."""

    def __init__(
        self,
        config: CacheDitConfig,
        topology: CacheDitTopology,
        *,
        taylor_order: int = 2,
    ) -> None:
        if not isinstance(config, CacheDitConfig) or not isinstance(
            topology, CacheDitTopology
        ):
            raise CacheAccelerationError(
                "profile evaluator requires config and topology"
            )
        self.config = config
        self.topology = topology
        self._reference: FeatureSnapshot | None = None
        self._last_probe: FeatureSnapshot | None = None
        self._scm_accumulated = 0.0
        self._taylor = TaylorFeaturePredictor(order=taylor_order)

    def statistic(self, probe: FeatureSnapshot) -> float | None:
        probe = probe.select(self.topology.blocks(CacheBlockRole.FRONT_PROBE))
        if self.config.profile == "taylorseer":
            if not self._taylor.ready:
                return None
            predicted = self._taylor.predict(probe.step_index)
            return relative_l1_change(predicted, probe)
        if self.config.profile == "scm":
            if self._last_probe is None:
                self._last_probe = probe
                return None
            change = relative_l1_change(self._last_probe, probe)
            self._last_probe = probe
            self._scm_accumulated += change
            return self._scm_accumulated
        if self._reference is None:
            return None
        return relative_l1_change(self._reference, probe)

    def record_refresh(self, snapshot: FeatureSnapshot) -> None:
        snapshot = self.validate_refresh(snapshot)
        self._reference = snapshot
        self._last_probe = snapshot
        self._scm_accumulated = 0.0
        self._taylor.record(snapshot)

    def validate_refresh(self, snapshot: FeatureSnapshot) -> FeatureSnapshot:
        if not isinstance(snapshot, FeatureSnapshot):
            raise CacheAccelerationError("refresh requires FeatureSnapshot")
        selected = snapshot.select(self.topology.blocks(CacheBlockRole.FRONT_PROBE))
        self._taylor.validate_record(selected)
        return selected

    def predict(self, step_index: int) -> FeatureSnapshot:
        if self.config.profile != "taylorseer":
            raise CacheAccelerationError(
                "feature prediction is only defined for taylorseer profile"
            )
        return self._taylor.predict(step_index)

    def invalidate(self) -> None:
        self._reference = None
        self._last_probe = None
        self._scm_accumulated = 0.0
        self._taylor.clear()


def _names(values: tuple[str, ...], label: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes, bytearray)):
        raise CacheAccelerationError(f"{label} must be a sequence")
    try:
        result = tuple(values)
    except TypeError as error:
        raise CacheAccelerationError(f"{label} must be a sequence") from error
    if not all(isinstance(item, str) and item.strip() for item in result):
        raise CacheAccelerationError(f"{label} must contain non-empty names")
    if len(set(result)) != len(result):
        raise CacheAccelerationError(f"{label} must contain unique names")
    return result


def _require_same_schema(left: FeatureSnapshot, right: FeatureSnapshot) -> None:
    if tuple(item.name for item in left.features) != tuple(
        item.name for item in right.features
    ) or tuple(len(item.values) for item in left.features) != tuple(
        len(item.values) for item in right.features
    ):
        raise CacheAccelerationError("feature history schema changed")


def _lagrange_weight(points: tuple[int, ...], index: int, target: int) -> float:
    numerator = 1.0
    denominator = 1.0
    origin = points[index]
    for other_index, other in enumerate(points):
        if other_index == index:
            continue
        numerator *= target - other
        denominator *= origin - other
    return numerator / denominator


__all__ = (
    "CacheBlockRole",
    "CacheDitProfileEvaluator",
    "CacheDitTopology",
    "FeatureSnapshot",
    "FeatureVector",
    "TaylorFeaturePredictor",
    "TransformerBlockPlan",
    "relative_l1_change",
)
