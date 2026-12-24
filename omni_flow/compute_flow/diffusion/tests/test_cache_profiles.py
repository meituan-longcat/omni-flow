from __future__ import annotations

import pytest

from ..cache_acceleration import (
    CacheBlockRole,
    CacheDitProfileEvaluator,
    CacheDitTopology,
    FeatureSnapshot,
    FeatureVector,
    TaylorFeaturePredictor,
    TransformerBlockPlan,
    relative_l1_change,
)
from ..cache_acceleration.base import CacheAccelerationError
from ..config import CacheDitConfig


def _snapshot(step: int, **features: tuple[float, ...]) -> FeatureSnapshot:
    return FeatureSnapshot(
        step,
        tuple(FeatureVector(name, values) for name, values in features.items()),
    )


def _topology() -> CacheDitTopology:
    return CacheDitTopology(
        (
            TransformerBlockPlan("high", ("front",), ("back",)),
            TransformerBlockPlan("low", ("front",), ("back",)),
        )
    )


def _probe(step: int, high: float, low: float) -> FeatureSnapshot:
    return _snapshot(
        step,
        **{
            "high:front": (high, high),
            "low:front": (low, low),
        },
    )


def test_topology_supports_multiple_transformers_without_name_aliasing() -> None:
    topology = _topology()
    assert topology.blocks(CacheBlockRole.FRONT_PROBE) == (
        "high:front",
        "low:front",
    )
    assert topology.blocks(CacheBlockRole.BACK_CAPTURE) == (
        "high:back",
        "low:back",
    )
    with pytest.raises(CacheAccelerationError, match="must not overlap"):
        TransformerBlockPlan("dit", ("block",), ("block",))
    with pytest.raises(CacheAccelerationError, match="component ids"):
        CacheDitTopology(
            (
                TransformerBlockPlan("dit", ("a",), ("b",)),
                TransformerBlockPlan("dit", ("c",), ("d",)),
            )
        )


def test_single_transformer_topology_consumes_typed_config_lists() -> None:
    topology = CacheDitTopology.single_transformer(
        "dit",
        CacheDitConfig(front_blocks=("block.0",), back_blocks=("block.1",)),
    )
    assert topology.blocks(CacheBlockRole.FRONT_PROBE) == ("dit:block.0",)
    with pytest.raises(CacheAccelerationError, match="front and back"):
        CacheDitTopology.single_transformer("dit", CacheDitConfig())


def test_relative_l1_is_shape_and_name_strict_and_uses_worst_feature() -> None:
    reference = _probe(0, 1.0, 2.0)
    current = _probe(1, 1.1, 3.0)
    assert relative_l1_change(reference, current) == pytest.approx(0.5)
    with pytest.raises(CacheAccelerationError, match="different names"):
        relative_l1_change(reference, _snapshot(1, **{"high:front": (1.0,)}))
    with pytest.raises(CacheAccelerationError, match="different shapes"):
        relative_l1_change(
            reference,
            _snapshot(
                1,
                **{"high:front": (1.0,), "low:front": (2.0, 2.0)},
            ),
        )


def test_taylor_predictor_handles_nonuniform_steps_and_quadratic_signal() -> None:
    predictor = TaylorFeaturePredictor(order=2)
    predictor.record(_snapshot(0, feature=(0.0,)))
    predictor.record(_snapshot(2, feature=(4.0,)))
    predictor.record(_snapshot(3, feature=(9.0,)))
    predicted = predictor.predict(4)
    assert predicted.features[0].values == pytest.approx((16.0,))
    with pytest.raises(CacheAccelerationError, match="increasing"):
        predictor.record(_snapshot(3, feature=(9.0,)))


def test_dbcache_profile_compares_probe_to_last_refresh_only() -> None:
    evaluator = CacheDitProfileEvaluator(
        CacheDitConfig(
            profile="dbcache",
            front_blocks=("ignored",),
            back_blocks=("ignored-back",),
        ),
        _topology(),
    )
    assert evaluator.statistic(_probe(0, 1.0, 1.0)) is None
    evaluator.record_refresh(_probe(0, 1.0, 1.0))
    assert evaluator.statistic(_probe(1, 1.05, 1.0)) == pytest.approx(0.05)
    assert evaluator.statistic(_probe(2, 1.10, 1.0)) == pytest.approx(0.10)


def test_scm_accumulates_probe_change_until_refresh() -> None:
    evaluator = CacheDitProfileEvaluator(CacheDitConfig(profile="scm"), _topology())
    assert evaluator.statistic(_probe(0, 1.0, 1.0)) is None
    assert evaluator.statistic(_probe(1, 1.1, 1.0)) == pytest.approx(0.1)
    assert evaluator.statistic(_probe(2, 1.21, 1.0)) == pytest.approx(0.2)
    evaluator.record_refresh(_probe(2, 1.21, 1.0))
    assert evaluator.statistic(_probe(3, 1.21, 1.0)) == pytest.approx(0.0)


def test_taylorseer_profile_reports_prediction_error_and_can_invalidate() -> None:
    evaluator = CacheDitProfileEvaluator(
        CacheDitConfig(profile="taylorseer"), _topology(), taylor_order=1
    )
    evaluator.record_refresh(_probe(0, 0.0, 0.0))
    evaluator.record_refresh(_probe(1, 1.0, 2.0))
    assert evaluator.predict(2).features[0].values == pytest.approx((2.0, 2.0))
    assert evaluator.statistic(_probe(2, 2.0, 4.0)) == pytest.approx(0.0)
    assert evaluator.statistic(_probe(2, 3.0, 4.0)) == pytest.approx(0.5)
    evaluator.invalidate()
    assert evaluator.statistic(_probe(3, 3.0, 6.0)) is None
