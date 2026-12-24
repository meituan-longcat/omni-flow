from __future__ import annotations

from pathlib import Path

from omni_flow.ci.manifest import load_manifest


ROOT = Path(__file__).resolve().parents[2]


def _manifest(example: str):
    return load_manifest(ROOT / "examples" / example / "ci" / "ci.yaml")


def test_vla_performance_cases_publish_action_evidence() -> None:
    expected = {
        "smolvla": {"policy_perf/fixed_so100_observation": 300},
        "openvla": {
            "vanilla_perf/fixed_bridge_observation": 7,
            "oft_perf/fixed_libero_goal_observation": 56,
        },
    }
    for example, runs in expected.items():
        manifest = _manifest(example)
        by_id = {
            f"{suite.id}/{run.id}": run
            for suite in manifest.suites
            for run in suite.runs
        }
        for run_id, minimum in runs.items():
            run = by_id[run_id]
            assert run.case_type == "performance"
            assert run.output_evidence_metrics == {"action": "action_values"}
            assert run.performance is not None
            assert run.performance.missing_baseline == "record"
            assert run.performance.metrics["action_values"].minimum == minimum
            assert "--result-json" in run.command
            assert '--result-json "{request_dir}/actions.json"' in run.command
            assert '--metrics-file "{request_dir}/actions.json"' in run.command
            assert '--require-file "{request_dir}/actions.json"' in run.command


def test_cosmos3_reasoner_and_vllm_omni_shapes_are_integrated() -> None:
    manifest = _manifest("cosmos3")
    suites = {suite.id: suite for suite in manifest.suites}
    assert {"edge_reasoner_quality", "nano_reasoner_quality"} <= set(suites)
    assert {"edge_reasoner_perf", "nano_reasoner_perf", "nano_generator_perf"} <= set(
        suites
    )
    for suite_id in ("edge_reasoner_quality", "nano_reasoner_quality"):
        commands = "\n".join(run.command for run in suites[suite_id].runs)
        assert "--graph-name reason" in commands
        assert "realworldqa" in commands
        assert "mmmu" in commands

    generator = suites["nano_generator_perf"]
    generator_start = manifest.deployments["nano_generator"].nodes[0].start
    assert "OMNI_FLOW_COSMOS_MAX_TOTAL_TOKENS" not in generator_start
    assert 'OMNI_FLOW_COSMOS_MAX_RUNNING_REQUESTS="2"' in generator_start
    assert 'OMNI_FLOW_COSMOS_MAX_INFLIGHT_REQUESTS="32"' in generator_start
    assert {run.id for run in generator.runs} == {
        "text_to_video_720p",
        "image_to_video_720p",
    }
    for run in generator.runs:
        assert "--steps 35" in run.command
        assert "--frames 189" in run.command
        assert "--height 384 --width 672" in run.command
        assert "--guidance 6 --flow-shift 10" in run.command
        seed = 123 if run.id == "text_to_video_720p" else 1111
        assert f"--seed {seed} --fps 24" in run.command
        assert '--concurrency "4"' in run.command
        assert run.output_evidence_metrics == {"video": "generated_media_bytes"}
        assert run.performance is not None
        assert run.performance.missing_baseline == "record"


def test_cosmos3_videomme_stays_license_gated() -> None:
    manifest = _manifest("cosmos3")
    tasks = {task.id: task for task in manifest.coverage.tasks}
    for task_id in ("edge_video_reasoning", "nano_video_reasoning"):
        tier = tasks[task_id].tiers.accuracy
        assert tier.status == "planned"
        assert tier.blocked_by == "license_review"
        assert tier.data_sources == ["dataset:videomme"]
