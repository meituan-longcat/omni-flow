"""Absolute visual diagnostics must have a gate or a blocking historical A/B."""
from pathlib import Path

import pytest

from omni_flow.ci.evaluators import evaluate_accuracy_tolerance
from omni_flow.ci.manifest import load_manifest


@pytest.mark.parametrize("example", ["cosmos3", "lance_pipeline", "hunyuan_image3_pipeline"])
def test_blocking_visual_evaluators_have_effective_quality_checks(example):
    root = Path(__file__).resolve().parents[3]
    manifest = load_manifest(root / "omni_flow" / "examples" / example / "ci/ci.yaml")
    checked = 0
    for suite in manifest.suites:
        for run in suite.runs:
            evaluators = run.assertions.evaluators
            for spec in evaluators:
                if spec.kind != "vision_judge" or not spec.blocking:
                    continue
                checked += 1
                if spec.tolerance.absolute_floor is None:
                    assert any(
                        other.kind == "vision_pairwise_judge" and other.blocking
                        for other in evaluators
                    ), (suite.id, run.id, spec.id)
                else:
                    floor = spec.tolerance.absolute_floor
                    assert floor > 0, (suite.id, run.id, spec.id)
                    assert evaluate_accuracy_tolerance(floor, spec.tolerance)["passed"]
                    assert not evaluate_accuracy_tolerance(floor - 0.01, spec.tolerance)["passed"]
    assert checked > 0
