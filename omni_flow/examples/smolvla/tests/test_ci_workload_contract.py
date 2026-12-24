"""Keep the functional release workload comparable to its promoted baseline."""

import json
from pathlib import Path

from omni_flow.ci.manifest import load_manifest
from omni_flow.ci.mixed_schedule import build_schedule
from omni_flow.ci.planner import build_execution_plan
from omni_flow.ci.workload_profile import apply_workload_profile


def test_release_functional_batch_preserves_promoted_observation_coverage():
    example = Path(__file__).resolve().parents[1]
    selected = ["diffusion_v2_action_functional", "policy_contract"]
    manifest = apply_workload_profile(
        load_manifest(example / "ci/ci.yaml"), "release", suite_ids=selected,
    )
    plan = build_execution_plan(
        manifest, "smoke", suite_ids=selected, allow_mixed_levels=True,
    )
    schedule = build_schedule(
        plan.suites, mode=manifest.execution.schedule,
        modality_weights=manifest.execution.modality_weights,
    )
    baseline = json.loads((example / "ci/baselines/promoted/performance" /
        "smolvla--gpu--local--performance--mixed_batch--selected_suites--"
        "diffusion_v2_action_functional--policy_contract.json").read_text())
    expected = {
        (row["suite"], row["run"]): row["declared_samples"]
        for row in baseline["dimensions"]["batch_workload"]
    }
    actual = {
        (row.plan.suite.id, row.instance.run_id): row.declared_samples
        for row in schedule
    }
    assert actual == expected
    assert sum(actual.values()) == 17
