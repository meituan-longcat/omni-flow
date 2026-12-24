from __future__ import annotations

import json
from pathlib import Path

import pytest

from omni_flow.ci import baseline as baseline_module
from omni_flow.ci.baseline import (
    BaselineStore,
    baseline_key,
    finalize_prepared_updates,
)
from omni_flow.ci.context import RunContext
from omni_flow.ci.executor import NodeBinding
from omni_flow.ci.manifest import Manifest
from omni_flow.ci.metrics import assess_baseline_improvement
from omni_flow.ci.planner import build_execution_plan
from omni_flow.ci.runner import SuiteRunner


SHA = "d" * 40
POLICIES = {
    "latency_ms": {
        "direction": "lower",
        "required": True,
        "statistic": "p50",
    },
    "success_rate": {
        "direction": "higher",
        "required": True,
        "statistic": "value",
    },
    "output_tokens": {
        "direction": "neutral",
        "required": True,
        "statistic": "value",
    },
}


def _metrics(*, latency: float, success: float, tokens: float = 64) -> dict:
    return {
        "latency_ms": {"p50": latency},
        "success_rate": {"value": success},
        "output_tokens": {"value": tokens},
    }


def _prepare(
    store: BaselineStore,
    *,
    key: str,
    candidate_id: str,
    latency: float,
    success: float,
) -> dict:
    return store.prepare_update(
        kind="performance",
        key=key,
        git_sha=SHA,
        metrics=_metrics(latency=latency, success=success),
        dimensions={"model": "fixture", "platform": "cpu", "topology": "local"},
        metadata={"run_id": candidate_id},
        metric_policies=POLICIES,
        candidate_id=candidate_id,
    )


def test_strict_improvement_rejects_equal_partial_and_pareto_regression(tmp_path):
    baseline = tmp_path / "baseline.json"
    baseline.write_text(
        json.dumps(
            {
                "schema_version": "2.0",
                "kind": "performance",
                "baseline_key": "key",
                "metric_policies": POLICIES,
                "metrics": _metrics(latency=10, success=0.9),
            }
        )
    )

    equal = assess_baseline_improvement(
        _metrics(latency=10, success=0.9),
        baseline,
        expected_key="key",
        metric_policies=POLICIES,
    )
    assert equal["better"] is False
    assert sorted(equal["equal"]) == ["latency_ms.p50", "success_rate.value"]

    mixed = assess_baseline_improvement(
        _metrics(latency=9, success=0.8),
        baseline,
        expected_key="key",
        metric_policies=POLICIES,
    )
    assert mixed["better"] is False
    assert mixed["improved"] == ["latency_ms.p50"]
    assert mixed["regressed"] == ["success_rate.value"]

    with pytest.raises(ValueError, match="missing declared blocking metric"):
        assess_baseline_improvement(
            {"latency_ms": {"p50": 9}, "success_rate": {"value": 1.0}},
            baseline,
            expected_key="key",
            metric_policies=POLICIES,
        )
    with pytest.raises(ValueError, match="finite"):
        assess_baseline_improvement(
            _metrics(latency=float("nan"), success=1.0),
            baseline,
            expected_key="key",
            metric_policies=POLICIES,
        )


def test_lower_sample_count_cannot_win_even_when_metric_value_improves(tmp_path):
    baseline = tmp_path / "baseline.json"
    baseline_metrics = _metrics(latency=10, success=0.9)
    candidate_metrics = _metrics(latency=9, success=1.0)
    for metric in baseline_metrics.values():
        metric["count"] = 50
    for metric in candidate_metrics.values():
        metric["count"] = 10
    baseline.write_text(
        json.dumps(
            {
                "schema_version": "2.0",
                "kind": "performance",
                "baseline_key": "key",
                "metric_policies": POLICIES,
                "metrics": baseline_metrics,
            }
        )
    )

    result = assess_baseline_improvement(
        candidate_metrics,
        baseline,
        expected_key="key",
        metric_policies=POLICIES,
    )
    assert result["better"] is False
    assert sorted(result["regressed"]) == [
        "latency_ms.count",
        "output_tokens.count",
        "success_rate.count",
    ]


def test_accuracy_update_requires_exact_key_and_every_blocking_evaluator(tmp_path):
    store = BaselineStore(tmp_path / "source", audit_root=tmp_path / "audit")
    policies = {
        "answer": {"direction": "higher", "required": True, "statistic": "score"},
        "caption": {"direction": "higher", "required": True, "statistic": "score"},
    }
    with pytest.raises(ValueError, match="missing declared blocking metric: caption"):
        store.prepare_update(
            kind="accuracy",
            key="accuracy-key",
            git_sha=SHA,
            metrics={"answer": {"score": 1.0, "count": 1}},
            dimensions={"model": "fixture"},
            metadata={},
            metric_policies=policies,
            candidate_id="missing-caption",
        )

    wrong = store.promoted_path(kind="accuracy", key="accuracy-key")
    wrong.parent.mkdir(parents=True)
    wrong.write_text(
        json.dumps(
            {
                "schema_version": "2.0",
                "kind": "accuracy",
                "baseline_key": "another-key",
                "metric_policies": policies,
                "metrics": {
                    "answer": {"score": 1.0, "count": 1},
                    "caption": {"score": 1.0, "count": 1},
                },
            }
        )
    )
    with pytest.raises(ValueError, match="baseline key mismatch"):
        store.prepare_update(
            kind="accuracy",
            key="accuracy-key",
            git_sha=SHA,
            metrics={
                "answer": {"score": 1.0, "count": 1},
                "caption": {"score": 1.0, "count": 1},
            },
            dimensions={"model": "fixture"},
            metadata={},
            metric_policies=policies,
            candidate_id="wrong-key",
        )


def test_prepare_is_audited_outside_source_and_finalize_is_atomic(tmp_path):
    source_root = tmp_path / "example/ci/baselines"
    audit_root = tmp_path / "artifacts/run/baseline-audit"
    source_root.mkdir(parents=True)
    (source_root / "index.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "example": "example",
                "active": [],
                "provisional": [{"id": "preserved-provisional"}],
                "planned": [{"id": "preserved-planned"}],
            }
        )
    )
    store = BaselineStore(source_root, audit_root=audit_root)
    decision = _prepare(
        store, key="fixture-key", candidate_id="first", latency=10, success=0.9
    )

    assert decision["status"] == "prepared"
    assert decision["would_update"] is True
    assert Path(decision["candidate"]).is_relative_to(audit_root)
    promoted = store.promoted_path(kind="performance", key="fixture-key")
    assert not promoted.exists()

    finalized = finalize_prepared_updates([decision["decision"]])
    assert finalized[0]["status"] == "initialized"
    assert finalized[0]["updated"] is True
    assert json.loads(promoted.read_text())["metrics"] == _metrics(
        latency=10, success=0.9
    )
    catalog = json.loads((source_root / "index.json").read_text())
    assert catalog["provisional"] == [{"id": "preserved-provisional"}]
    assert catalog["planned"] == [{"id": "preserved-planned"}]
    assert catalog["active"] == [
        {
            "path": "promoted/performance/fixture-key.json",
            "kind": "performance",
            "key": "fixture-key",
            "git_sha": SHA,
            "sha256": finalized[0]["baseline_after_sha256"],
        }
    ]
    assert finalized[0]["index_after_sha256"]


def test_only_strict_pareto_improvement_overwrites_authoritative_baseline(tmp_path):
    store = BaselineStore(
        tmp_path / "source", audit_root=tmp_path / "artifacts/baseline-audit"
    )
    initial = _prepare(
        store, key="fixture-key", candidate_id="initial", latency=10, success=0.9
    )
    finalize_prepared_updates([initial["decision"]])
    promoted = store.promoted_path(kind="performance", key="fixture-key")
    original = promoted.read_bytes()

    mixed = _prepare(
        store, key="fixture-key", candidate_id="mixed", latency=9, success=0.8
    )
    assert mixed["status"] == "not_better"
    assert mixed["assessment"]["regressed"] == ["success_rate.value"]
    assert finalize_prepared_updates([mixed["decision"]])[0]["updated"] is False
    assert promoted.read_bytes() == original

    better = _prepare(
        store, key="fixture-key", candidate_id="better", latency=9, success=1.0
    )
    assert better["status"] == "prepared"
    updated = finalize_prepared_updates([better["decision"]])
    assert updated[0]["status"] == "updated"
    assert json.loads(promoted.read_text())["metrics"] == _metrics(
        latency=9, success=1.0
    )


def test_finalize_validates_whole_batch_before_first_write(tmp_path):
    first_store = BaselineStore(
        tmp_path / "first/source", audit_root=tmp_path / "first/audit"
    )
    second_store = BaselineStore(
        tmp_path / "second/source", audit_root=tmp_path / "second/audit"
    )
    first = _prepare(
        first_store, key="first-key", candidate_id="first", latency=10, success=1
    )
    second = _prepare(
        second_store, key="second-key", candidate_id="second", latency=10, success=1
    )
    Path(second["candidate"]).write_text("{}\n")

    with pytest.raises(ValueError, match="candidate changed"):
        finalize_prepared_updates([first["decision"], second["decision"]])
    assert not first_store.promoted_path(kind="performance", key="first-key").exists()
    assert not second_store.promoted_path(kind="performance", key="second-key").exists()


def test_finalize_rejects_duplicate_key_decisions_under_global_lock(tmp_path):
    store = BaselineStore(tmp_path / "source", audit_root=tmp_path / "audit")
    initial = _prepare(
        store, key="shared-key", candidate_id="initial", latency=10, success=0.9
    )
    finalize_prepared_updates([initial["decision"]])
    original = store.promoted_path(kind="performance", key="shared-key").read_bytes()
    first = _prepare(
        store, key="shared-key", candidate_id="first", latency=9, success=1.0
    )
    second = _prepare(
        store, key="shared-key", candidate_id="second", latency=8, success=1.0
    )

    with pytest.raises(ValueError, match="same baseline"):
        finalize_prepared_updates([first["decision"], second["decision"]])
    assert (
        store.promoted_path(kind="performance", key="shared-key").read_bytes()
        == original
    )


def test_finalize_rolls_back_prior_write_when_later_write_fails(tmp_path, monkeypatch):
    first_store = BaselineStore(
        tmp_path / "first/source", audit_root=tmp_path / "first/audit"
    )
    second_store = BaselineStore(
        tmp_path / "second/source", audit_root=tmp_path / "second/audit"
    )
    first_initial = _prepare(
        first_store, key="first-key", candidate_id="initial", latency=10, success=0.9
    )
    second_initial = _prepare(
        second_store, key="second-key", candidate_id="initial", latency=10, success=0.9
    )
    finalize_prepared_updates([first_initial["decision"], second_initial["decision"]])
    first_path = first_store.promoted_path(kind="performance", key="first-key")
    second_path = second_store.promoted_path(kind="performance", key="second-key")
    first_original = first_path.read_bytes()
    second_original = second_path.read_bytes()
    first = _prepare(
        first_store, key="first-key", candidate_id="better", latency=9, success=1.0
    )
    second = _prepare(
        second_store, key="second-key", candidate_id="better", latency=9, success=1.0
    )
    atomic_json = baseline_module._atomic_json

    def fail_second(path, value):
        if Path(path).resolve() == second_path.resolve():
            raise OSError("injected second baseline write failure")
        return atomic_json(path, value)

    monkeypatch.setattr(baseline_module, "_atomic_json", fail_second)
    with pytest.raises(OSError, match="injected second"):
        finalize_prepared_updates([first["decision"], second["decision"]])
    assert first_path.read_bytes() == first_original
    assert second_path.read_bytes() == second_original


def test_finalize_rolls_back_prior_write_when_interrupted(tmp_path, monkeypatch):
    first_store = BaselineStore(
        tmp_path / "first/source", audit_root=tmp_path / "first/audit"
    )
    second_store = BaselineStore(
        tmp_path / "second/source", audit_root=tmp_path / "second/audit"
    )
    first_initial = _prepare(
        first_store, key="first-key", candidate_id="initial", latency=10, success=0.9
    )
    second_initial = _prepare(
        second_store, key="second-key", candidate_id="initial", latency=10, success=0.9
    )
    finalize_prepared_updates([first_initial["decision"], second_initial["decision"]])
    first_path = first_store.promoted_path(kind="performance", key="first-key")
    second_path = second_store.promoted_path(kind="performance", key="second-key")
    first_original = first_path.read_bytes()
    second_original = second_path.read_bytes()
    first = _prepare(
        first_store, key="first-key", candidate_id="better", latency=9, success=1.0
    )
    second = _prepare(
        second_store, key="second-key", candidate_id="better", latency=9, success=1.0
    )
    atomic_json = baseline_module._atomic_json

    def interrupt_second(path, value):
        if Path(path).resolve() == second_path.resolve():
            raise KeyboardInterrupt("injected baseline interruption")
        return atomic_json(path, value)

    monkeypatch.setattr(baseline_module, "_atomic_json", interrupt_second)
    with pytest.raises(KeyboardInterrupt, match="baseline interruption"):
        finalize_prepared_updates([first["decision"], second["decision"]])
    assert first_path.read_bytes() == first_original
    assert second_path.read_bytes() == second_original
    for store in (first_store, second_store):
        catalog = json.loads((store.root / "index.json").read_text())
        baseline_module._validate_catalog_consistency(store.root, catalog)


def test_finalization_audit_failure_rolls_back_baselines_indexes_and_audits(
    tmp_path, monkeypatch
):
    first_store = BaselineStore(
        tmp_path / "first/source", audit_root=tmp_path / "first/audit"
    )
    second_store = BaselineStore(
        tmp_path / "second/source", audit_root=tmp_path / "second/audit"
    )
    first = _prepare(
        first_store, key="first-key", candidate_id="first", latency=10, success=1
    )
    second = _prepare(
        second_store, key="second-key", candidate_id="second", latency=10, success=1
    )
    immutable_json = baseline_module._write_immutable_json
    audit_writes = 0

    def fail_second_audit(path, value):
        nonlocal audit_writes
        if "/finalizations/" in Path(path).as_posix():
            audit_writes += 1
            if audit_writes == 2:
                raise OSError("injected finalization audit failure")
        return immutable_json(path, value)

    monkeypatch.setattr(baseline_module, "_write_immutable_json", fail_second_audit)
    with pytest.raises(OSError, match="finalization audit"):
        finalize_prepared_updates([first["decision"], second["decision"]])

    for store in (first_store, second_store):
        assert list(store.root.glob("promoted/**/*.json")) == []
        assert not (store.root / "index.json").exists()
        assert list(store.audit_root.glob("finalizations/**/*.json")) == []


def test_artifact_writer_failure_rolls_back_and_decision_can_resume(tmp_path):
    store = BaselineStore(tmp_path / "source", audit_root=tmp_path / "audit")
    decision = _prepare(
        store, key="fixture-key", candidate_id="first", latency=10, success=1
    )
    artifact = tmp_path / "pipeline-summary.json"
    attempted: list[dict] = []

    def fail_artifact(results):
        attempted.extend(results)
        artifact.write_text(json.dumps(results))
        raise OSError("injected pipeline artifact failure")

    with pytest.raises(OSError, match="pipeline artifact"):
        finalize_prepared_updates([decision["decision"]], artifact_writer=fail_artifact)
    assert attempted[0]["transaction_id"]
    assert attempted[0]["finalization_marker_sha256"]
    assert not Path(attempted[0]["baseline"]).exists()
    assert not Path(attempted[0]["index"]).exists()
    assert not Path(attempted[0]["finalization"]).exists()

    recovered: list[dict] = []

    def write_recovered(results):
        recovered.extend(results)
        artifact.write_text(json.dumps(results))

    finalized = finalize_prepared_updates(
        [decision["decision"]], artifact_writer=write_recovered
    )
    assert finalized == recovered
    assert finalized[0]["transaction_id"] == attempted[0]["transaction_id"]
    assert Path(finalized[0]["baseline"]).is_file()
    assert Path(finalized[0]["index"]).is_file()
    marker = Path(finalized[0]["finalization"])
    assert marker.is_file()
    assert (
        baseline_module._file_sha256(marker)
        == finalized[0]["finalization_marker_sha256"]
    )


def test_missing_index_rejects_non_batch_promoted_files(tmp_path):
    store = BaselineStore(tmp_path / "source", audit_root=tmp_path / "audit")
    decision = _prepare(
        store, key="fixture-key", candidate_id="first", latency=10, success=1
    )
    orphan = store.root / "promoted/accuracy/orphan.json"
    orphan.parent.mkdir(parents=True)
    orphan.write_text("{}\n")

    with pytest.raises(ValueError, match="non-batch promoted"):
        finalize_prepared_updates([decision["decision"]])
    assert orphan.is_file()
    assert not Path(decision["baseline"]).exists()
    assert not (store.root / "index.json").exists()


def _runner_manifest(marker: Path) -> Manifest:
    command = (
        f'touch {marker}; mkdir -p "$OMNI_CI_OUTPUT_DIR"; '
        'printf \'%s\' \'{"latency":10,"success":1,"tokens":64,'
        '"warmup_success_count":1,"warmup_failure_count":0,'
        '"measurement_policy":{"warmup_excluded_from_samples":true}}\' '
        '> "$OMNI_CI_OUTPUT_DIR/performance.json"'
    )
    return Manifest.model_validate(
        {
            "name": "baseline-update-fixture",
            "runtime": {
                "accelerator_cleanup": False,
                "model_revision": "fixture-r1",
            },
            "deployments": {
                "local": {
                    "managed_redis": False,
                    "nodes": [{"id": "service", "start": "true"}],
                }
            },
            "coverage": {
                "tasks": [
                    {
                        "id": "performance_load",
                        "support_status": "supported",
                        "input_signature": {
                            "modalities": ["text"],
                            "cardinality": {"text": {"minimum": 1, "maximum": 1}},
                            "transport": "raw",
                        },
                        "output_modalities": ["text"],
                        "output_cardinality": {"text": 1},
                        "tiers": {
                            "accuracy": {
                                "status": "not_applicable",
                                "reason": "fixture",
                            },
                            "functional": {
                                "status": "not_applicable",
                                "reason": "fixture",
                            },
                            "performance": {
                                "status": "covered",
                                "runs": ["performance/load"],
                                "evidence": "synthetic_workload",
                                "data_sources": [
                                    "reference:fixtures/baseline-update-load"
                                ],
                            },
                        },
                    }
                ]
            },
            "suites": [
                {
                    "id": "performance",
                    "trigger": "nightly",
                    "level": "perf",
                    "deployment": "local",
                    "restart_policy": "never",
                    "runs": [
                        {
                            "id": "load",
                            "command": command,
                            "case_type": "performance",
                            "input_modalities": ["text"],
                            "input_cardinality": {"text": 1},
                            "input_transport": "raw",
                            "output_modalities": ["text"],
                            "output_cardinality": {"text": 1},
                            "output_evidence_metrics": {"text": "output_tokens"},
                            "performance": {
                                "blocking": True,
                                "missing_baseline": "fail",
                                "warmup": {"minimum_successes": 1},
                                "result_path": "${OMNI_CI_OUTPUT_DIR}/performance.json",
                                "metrics": {
                                    "latency_ms": {
                                        "path": "latency",
                                        "direction": "lower",
                                        "statistic": "p50",
                                    },
                                    "success_rate": {
                                        "path": "success",
                                        "direction": "higher",
                                        "statistic": "p50",
                                    },
                                    "output_tokens": {
                                        "path": "tokens",
                                        "direction": "neutral",
                                        "statistic": "p50",
                                    },
                                },
                            },
                        }
                    ],
                }
            ],
        }
    )


def test_runner_update_requires_clean_exact_source_before_execution(tmp_path):
    marker = tmp_path / "executed"
    manifest = _runner_manifest(marker)
    runner = SuiteRunner(
        manifest,
        RunContext(
            "dirty-update", tmp_path / "artifacts", manifest.name, "local", "perf"
        ),
        baseline_root=tmp_path / "example/ci/baselines",
        baseline_mode="update",
        baseline_source_state={"dirty": True, "git_sha": SHA},
        git_sha=SHA,
    )

    summary = runner.run("perf")
    assert summary["verdict"] == "failed"
    assert "clean source worktree" in summary["failure"]
    assert not marker.exists()
    assert summary["baseline_updates"] == []


def test_runner_deferred_update_prepares_only_after_all_gates_pass(tmp_path):
    marker = tmp_path / "executed"
    manifest = _runner_manifest(marker)
    baseline_root = tmp_path / "example/ci/baselines"
    runner = SuiteRunner(
        manifest,
        RunContext(
            "deferred-update", tmp_path / "artifacts", manifest.name, "local", "perf"
        ),
        baseline_root=baseline_root,
        baseline_mode="update",
        defer_baseline_updates=True,
        baseline_source_state={"dirty": False, "git_sha": SHA},
        git_sha=SHA,
    )

    summary = runner.run("perf")
    assert summary["verdict"] == "passed"
    assert marker.is_file()
    assert len(summary["baseline_updates"]) == 1
    update = summary["baseline_updates"][0]
    assert update["status"] == "prepared"
    assert update["updated"] is False
    assert update["would_update"] is True
    assert not Path(update["baseline"]).exists()
    assert summary["cleanup"]["passed"] is True
    assert all(
        not report["enabled"] or report["status"] in {"stopped", "not_required"}
        for report in (
            summary["managed_redis"],
            summary["owned_shm"],
            summary["owned_ray_tmp"],
        )
    )


def test_runner_failed_case_only_records_skipped_update(tmp_path):
    marker = tmp_path / "executed"
    manifest = _runner_manifest(marker)
    # Preserve valid warmup/performance evidence so this exercises the final
    # all-gates-pass guard, while the command itself still fails.
    manifest.suites[0].runs[0].command += "; exit 7"
    baseline_root = tmp_path / "example/ci/baselines"
    runner = SuiteRunner(
        manifest,
        RunContext(
            "failed-update", tmp_path / "artifacts", manifest.name, "local", "perf"
        ),
        baseline_root=baseline_root,
        baseline_mode="update",
        baseline_source_state={"dirty": False, "git_sha": SHA},
        git_sha=SHA,
    )

    summary = runner.run("perf")
    assert summary["verdict"] == "failed"
    assert summary["baseline_updates"][0]["status"] == "skipped"
    assert summary["baseline_updates"][0]["updated"] is False
    assert list(baseline_root.glob("promoted/**/*.json")) == []
    assert (
        list(
            (tmp_path / "artifacts/failed-update/baseline-audit").glob(
                "captures/**/*.json"
            )
        )
        == []
    )


def test_runner_immediate_update_initializes_authoritative_baseline(tmp_path):
    marker = tmp_path / "executed"
    manifest = _runner_manifest(marker)
    baseline_root = tmp_path / "example/ci/baselines"
    runner = SuiteRunner(
        manifest,
        RunContext(
            "immediate-update", tmp_path / "artifacts", manifest.name, "local", "perf"
        ),
        baseline_root=baseline_root,
        baseline_mode="update",
        baseline_source_state={"dirty": False, "git_sha": SHA},
        git_sha=SHA,
    )

    summary = runner.run("perf")
    assert summary["verdict"] == "passed"
    update = summary["baseline_updates"][0]
    assert update["status"] == "initialized"
    assert update["updated"] is True
    payload = json.loads(Path(update["baseline"]).read_text())
    assert payload["schema_version"] == "2.0"
    assert payload["metric_policies"]["latency_ms"]["direction"] == "lower"


def _accuracy_manifest() -> Manifest:
    return Manifest.model_validate(
        {
            "name": "accuracy-baseline-fixture",
            "runtime": {
                "accelerator_cleanup": False,
                "model_revision": "fixture-r1",
            },
            "deployments": {
                "local": {
                    "managed_redis": False,
                    "nodes": [{"id": "service", "start": "true"}],
                }
            },
            "coverage": {
                "tasks": [
                    {
                        "id": "answer_accuracy",
                        "support_status": "supported",
                        "input_signature": {
                            "modalities": ["text"],
                            "cardinality": {"text": {"minimum": 1, "maximum": 1}},
                            "transport": "raw",
                        },
                        "output_modalities": ["text"],
                        "output_cardinality": {"text": 1},
                        "tiers": {
                            "accuracy": {
                                "status": "covered",
                                "runs": ["accuracy/answer"],
                                "evidence": "reference_parity",
                                "data_sources": ["reference:fixtures/answer-score"],
                            },
                            "functional": {
                                "status": "not_applicable",
                                "reason": "fixture",
                            },
                            "performance": {
                                "status": "not_applicable",
                                "reason": "fixture",
                            },
                        },
                    }
                ]
            },
            "suites": [
                {
                    "id": "accuracy",
                    "trigger": "nightly",
                    "level": "quality",
                    "deployment": "local",
                    "restart_policy": "never",
                    "runs": [
                        {
                            "id": "answer",
                            "command": "true",
                            "case_type": "accuracy",
                            "input_modalities": ["text"],
                            "input_cardinality": {"text": 1},
                            "input_transport": "raw",
                            "output_modalities": ["text"],
                            "output_cardinality": {"text": 1},
                            "assertions": {
                                "evaluators": [
                                    {
                                        "id": "answer_score",
                                        "kind": "direct_score",
                                        "metric": "exact_match",
                                        "reference": "ok",
                                        "blocking": True,
                                        "tolerance": {"max_relative_regression": 0.0},
                                    }
                                ]
                            },
                        }
                    ],
                }
            ],
        }
    )


def test_accuracy_capture_defers_missing_model_judge_until_finalize(tmp_path):
    payload = _accuracy_manifest().model_dump(mode="json")
    evaluator = payload["suites"][0]["runs"][0]["assertions"]["evaluators"][0]
    evaluator.update(
        {
            "kind": "vision_judge",
            "endpoint": "http://127.0.0.1:8181/v1/chat/completions",
            "protocol": "openai_chat",
            "model": "judge-fixture",
            "model_revision": "judge-r1",
        }
    )
    manifest = Manifest.model_validate(payload)
    inventory = {"service": NodeBinding("service", "localhost")}
    plan = build_execution_plan(manifest, "quality").suites[0]
    runner = SuiteRunner(
        manifest,
        RunContext(
            "deferred-accuracy",
            tmp_path / "artifacts",
            manifest.name,
            "local",
            "quality",
        ),
        baseline_root=tmp_path / "baselines",
        baseline_mode="capture",
        defer_model_judges=True,
    )

    result = runner._evaluate_suite_accuracy(plan, inventory)

    assert result["status"] == "pending_deferred_accuracy"
    assert len(runner._pending_baseline_captures) == 1
    candidate = runner._pending_baseline_captures[0]
    assert candidate["metrics"] == {}
    assert candidate["metadata"]["deferred_accuracy_expected_counts"] == {
        "answer_score": 1
    }


def test_accuracy_compare_rejects_wrong_key_and_missing_blocking_evaluator(tmp_path):
    manifest = _accuracy_manifest()
    inventory = {"service": NodeBinding("service", "localhost")}
    plan = build_execution_plan(manifest, "quality").suites[0]

    missing_runner = SuiteRunner(
        manifest,
        RunContext(
            "missing-accuracy",
            tmp_path / "artifacts",
            manifest.name,
            "local",
            "quality",
        ),
        baseline_root=tmp_path / "missing-baselines",
    )
    with pytest.raises(ValueError, match="missing blocking evaluator metrics"):
        missing_runner._evaluate_suite_accuracy(plan, inventory)

    runner = SuiteRunner(
        manifest,
        RunContext(
            "wrong-key", tmp_path / "artifacts", manifest.name, "local", "quality"
        ),
        baseline_root=tmp_path / "wrong-key-baselines",
    )
    case_dir = runner.store.case_dir("accuracy", "answer", 1)
    runner.store.atomic_write_json(
        case_dir / "metrics/evaluations.json",
        {
            "evaluations": [
                {
                    "id": "answer_score",
                    "score": 1.0,
                    "accuracy_eligible": True,
                }
            ],
        },
    )
    dimensions = {**runner._baseline_dimensions(plan, inventory), "kind": "accuracy"}
    key = baseline_key(dimensions)
    promoted = runner.baseline_store.promoted_path(kind="accuracy", key=key)
    promoted.parent.mkdir(parents=True)
    promoted.write_text(
        json.dumps(
            {
                "schema_version": "2.0",
                "kind": "accuracy",
                "baseline_key": "wrong-key",
                "metrics": {"answer_score": {"score": 1.0, "count": 1}},
            }
        )
    )
    with pytest.raises(ValueError, match="baseline key mismatch"):
        runner._evaluate_suite_accuracy(plan, inventory)


def test_accuracy_missing_baseline_record_keeps_current_aggregate(tmp_path):
    payload = _accuracy_manifest().model_dump(mode="json")
    evaluator = payload["suites"][0]["runs"][0]["assertions"]["evaluators"][0]
    evaluator["missing_baseline"] = "record"
    manifest = Manifest.model_validate(payload)
    inventory = {"service": NodeBinding("service", "localhost")}
    plan = build_execution_plan(manifest, "quality").suites[0]
    runner = SuiteRunner(
        manifest,
        RunContext(
            "record-missing-accuracy",
            tmp_path / "artifacts",
            manifest.name,
            "local",
            "quality",
        ),
        baseline_root=tmp_path / "baselines",
    )
    case_dir = runner.store.case_dir("accuracy", "answer", 1)
    runner.store.atomic_write_json(
        case_dir / "metrics/evaluations.json",
        {
            "evaluations": [
                {
                    "id": "answer_score",
                    "score": 1.0,
                    "accuracy_eligible": True,
                }
            ]
        },
    )

    result = runner._evaluate_suite_accuracy(plan, inventory)

    assert result["status"] == "record_only"
    assert result["missing_baseline"] is True
    assert result["regressed"] is False
    aggregate = runner.store.run_root / "aggregate/accuracy/accuracy.json"
    assert json.loads(aggregate.read_text())["metrics"] == {
        "answer_score": {"score": 1.0, "count": 1}
    }


def test_mixed_suite_performance_uses_only_exact_declared_case_dirs(tmp_path):
    manifest = Manifest.model_validate(
        {
            "name": "mixed-performance-fixture",
            "runtime": {"accelerator_cleanup": False, "model_revision": "fixture-r1"},
            "deployments": {
                "local": {
                    "managed_redis": False,
                    "nodes": [{"id": "service", "start": "true"}],
                }
            },
            "suites": [
                {
                    "id": "mixed",
                    "trigger": "nightly",
                    "level": "perf",
                    "deployment": "local",
                    "restart_policy": "never",
                    "runs": [
                        {
                            "id": "functional",
                            "command": "true",
                            "case_type": "functional",
                        },
                        {
                            "id": "measured",
                            "command": "true",
                            "case_type": "performance",
                            "performance": {
                                "blocking": True,
                                "missing_baseline": "record",
                                "warmup": {"minimum_successes": 1},
                                "field_map": {"request_duration_ms": "duration"},
                            },
                        },
                    ],
                }
            ],
        }
    )
    runner = SuiteRunner(
        manifest,
        RunContext(
            "mixed-performance", tmp_path / "artifacts", manifest.name, "local", "perf"
        ),
    )
    plan = build_execution_plan(manifest, "perf")
    suite = plan.suites[0]
    functional = runner.store.case_dir("mixed", "functional", 1)
    measured = runner.store.case_dir("mixed", "measured", 1)
    rogue = runner.store.case_dir("mixed", "rogue", 1)
    runner.store.atomic_write_json(
        functional / "metrics/performance.json",
        {
            "statistics": {
                "request_duration_ms": {"value": 9999},
                "functional_only": {"value": 1},
            },
        },
    )
    runner.store.atomic_write_json(
        measured / "metrics/performance.json",
        {
            "statistics": {"request_duration_ms": {"value": 10}},
        },
    )
    runner.store.atomic_write_json(
        rogue / "metrics/performance.json",
        {
            "statistics": {"request_duration_ms": {"value": 7777}},
        },
    )

    result = runner._evaluate_suite_performance(
        suite, {"service": NodeBinding("service", "localhost")}
    )
    assert result is not None
    aggregate = json.loads(
        (runner.store.run_root / "aggregate/mixed/performance.json").read_text()
    )
    assert aggregate["metrics"]["request_duration_ms"]["count"] == 1
    assert aggregate["metrics"]["request_duration_ms"]["p50"] == 10
    assert "functional_only" not in aggregate["metrics"]

    summary = {"verdict": "passed", "failure": None}
    runner._finalize_run_gates(summary, plan=plan)
    assert summary["verdict"] == "passed"
    assert (
        summary["aggregate_performance"]["metrics"]["request_duration_ms"]["p50"] == 10
    )


def test_suite_performance_runs_keep_independent_metrics_baselines_and_keys(tmp_path):
    fast_baseline = tmp_path / "fast-baseline.json"
    slow_baseline = tmp_path / "slow-baseline.json"

    def performance_run(run_id: str, latency: int, baseline: Path) -> dict:
        return {
            "id": run_id,
            "case_type": "performance",
            "input_modalities": ["text"],
            "input_cardinality": {"text": 1},
            "input_transport": "raw",
            "output_modalities": ["text"],
            "output_cardinality": {"text": 1},
            "output_evidence_metrics": {"text": "request_duration_ms"},
            "command": (
                'mkdir -p "$OMNI_CI_OUTPUT_DIR"; '
                'printf \'%s\' \'{"request_duration_ms":{"count":10,'
                f'"p50":{latency},"p95":{latency},"p99":{latency}}},'
                '"warmup_success_count":1,"warmup_failure_count":0,'
                '"measurement_policy":{'
                '"warmup_excluded_from_samples":true}}\' '
                '> "$OMNI_CI_OUTPUT_DIR/performance.json"'
            ),
            "performance": {
                "baseline": str(baseline),
                "blocking": True,
                "missing_baseline": "fail",
                "warmup": {"minimum_successes": 1},
                "result_path": "${OMNI_CI_OUTPUT_DIR}/performance.json",
                "metrics": {
                    "request_duration_ms": {
                        "path": "request_duration_ms",
                        "direction": "lower",
                        "statistic": "p50",
                        "percentiles": ["p50"],
                    },
                },
            },
        }

    manifest = Manifest.model_validate(
        {
            "name": "independent-performance-fixture",
            "runtime": {
                "accelerator_cleanup": False,
                "model_revision": "fixture-r1",
            },
            "deployments": {
                "local": {
                    "managed_redis": False,
                    "nodes": [{"id": "service", "start": "true"}],
                }
            },
            "coverage": {
                "tasks": [
                    {
                        "id": "fast_load",
                        "support_status": "supported",
                        "input_signature": {
                            "modalities": ["text"],
                            "cardinality": {"text": {"minimum": 1, "maximum": 1}},
                            "transport": "raw",
                        },
                        "output_modalities": ["text"],
                        "output_cardinality": {"text": 1},
                        "tiers": {
                            "accuracy": {
                                "status": "not_applicable",
                                "reason": "fixture",
                            },
                            "functional": {
                                "status": "not_applicable",
                                "reason": "fixture",
                            },
                            "performance": {
                                "status": "covered",
                                "runs": ["mixed/fast"],
                                "evidence": "synthetic_workload",
                                "data_sources": ["reference:fixtures/fast-load"],
                            },
                        },
                    },
                    {
                        "id": "slow_load",
                        "support_status": "supported",
                        "input_signature": {
                            "modalities": ["text"],
                            "cardinality": {"text": {"minimum": 1, "maximum": 1}},
                            "transport": "raw",
                        },
                        "output_modalities": ["text"],
                        "output_cardinality": {"text": 1},
                        "tiers": {
                            "accuracy": {
                                "status": "not_applicable",
                                "reason": "fixture",
                            },
                            "functional": {
                                "status": "not_applicable",
                                "reason": "fixture",
                            },
                            "performance": {
                                "status": "covered",
                                "runs": ["mixed/slow"],
                                "evidence": "synthetic_workload",
                                "data_sources": ["reference:fixtures/slow-load"],
                            },
                        },
                    },
                ]
            },
            "suites": [
                {
                    "id": "mixed",
                    "trigger": "nightly",
                    "level": "perf",
                    "deployment": "local",
                    "restart_policy": "never",
                    # The mean of 1 ms and 20 ms is only 5% above the 10 ms baseline.
                    # A suite-wide aggregate would therefore hide the slow regression.
                    "runs": [
                        performance_run("fast", 1, fast_baseline),
                        performance_run("slow", 20, slow_baseline),
                    ],
                }
            ],
        }
    )
    inventory = {"service": NodeBinding("service", "localhost")}
    runner = SuiteRunner(
        manifest,
        RunContext(
            "independent-performance",
            tmp_path / "artifacts",
            manifest.name,
            "local",
            "perf",
        ),
        inventory=inventory,
    )
    suite = build_execution_plan(manifest, "perf").suites[0]
    keys = []
    for instance, path in zip(suite.run_instances, (fast_baseline, slow_baseline)):
        dimensions = runner._baseline_dimensions(
            suite, inventory, workload_instances=(instance,)
        )
        dimensions["kind"] = "performance"
        key = baseline_key(dimensions)
        keys.append(key)
        path.write_text(
            json.dumps(
                {
                    "schema_version": "2.0",
                    "kind": "performance",
                    "baseline_key": key,
                    "metrics": {
                        "request_duration_ms": {
                            "count": 10,
                            "p50": 10,
                            "p95": 10,
                            "p99": 10,
                        },
                    },
                }
            )
        )

    assert len(set(keys)) == 2
    summary = runner.run("perf")

    assert summary["verdict"] == "failed"
    regression = summary["suites"][0]["performance_regression"]
    assert regression["baseline_keys"] == keys
    assert regression["blocking_regressed"] is True
    by_run = {item["run_id"]: item for item in regression["runs"]}
    assert by_run["fast"]["baselines"][0]["regressed"] is False
    assert by_run["slow"]["baselines"][0]["regressed"] is True
    assert by_run["fast"]["baselines"][0]["baseline"] == str(fast_baseline)
    assert by_run["slow"]["baselines"][0]["baseline"] == str(slow_baseline)
    assert (
        json.loads((runner.store.run_root / by_run["fast"]["aggregate"]).read_text())[
            "metrics"
        ]["request_duration_ms"]["p50"]
        == 1
    )
    assert (
        json.loads((runner.store.run_root / by_run["slow"]["aggregate"]).read_text())[
            "metrics"
        ]["request_duration_ms"]["p50"]
        == 20
    )


def test_repeated_performance_run_aggregates_into_one_workload_baseline(tmp_path):
    manifest = Manifest.model_validate(
        {
            "name": "repeated-performance-fixture",
            "runtime": {
                "accelerator_cleanup": False,
                "model_revision": "fixture-r1",
            },
            "deployments": {
                "local": {
                    "managed_redis": False,
                    "nodes": [{"id": "service", "start": "true"}],
                }
            },
            "coverage": {
                "tasks": [
                    {
                        "id": "repeated_load",
                        "support_status": "supported",
                        "input_signature": {
                            "modalities": ["text"],
                            "cardinality": {"text": {"minimum": 1, "maximum": 1}},
                            "transport": "raw",
                        },
                        "output_modalities": ["text"],
                        "output_cardinality": {"text": 1},
                        "tiers": {
                            "accuracy": {
                                "status": "not_applicable",
                                "reason": "fixture",
                            },
                            "functional": {
                                "status": "not_applicable",
                                "reason": "fixture",
                            },
                            "performance": {
                                "status": "covered",
                                "runs": ["repeated/load"],
                                "evidence": "synthetic_workload",
                                "data_sources": ["reference:fixtures/repeated-load"],
                            },
                        },
                    }
                ]
            },
            "suites": [
                {
                    "id": "repeated",
                    "trigger": "nightly",
                    "level": "perf",
                    "deployment": "local",
                    "restart_policy": "never",
                    "runs": [
                        {
                            "id": "load",
                            "repeat": 2,
                            "case_type": "performance",
                            "input_modalities": ["text"],
                            "input_cardinality": {"text": 1},
                            "input_transport": "raw",
                            "output_modalities": ["text"],
                            "output_cardinality": {"text": 1},
                            "output_evidence_metrics": {"text": "request_duration_ms"},
                            "command": (
                                'mkdir -p "$OMNI_CI_OUTPUT_DIR"; '
                                'printf \'%s\' \'{"request_duration_ms":{"count":10,'
                                '"p50":7,"p95":8,"p99":9},'
                                '"warmup_success_count":1,"warmup_failure_count":0,'
                                '"measurement_policy":{'
                                '"warmup_excluded_from_samples":true}}\' '
                                '> "$OMNI_CI_OUTPUT_DIR/performance.json"'
                            ),
                            "performance": {
                                "blocking": True,
                                "missing_baseline": "fail",
                                "warmup": {"minimum_successes": 1},
                                "result_path": "${OMNI_CI_OUTPUT_DIR}/performance.json",
                                "metrics": {
                                    "request_duration_ms": {
                                        "path": "request_duration_ms",
                                        "direction": "lower",
                                        "statistic": "p50",
                                    },
                                },
                            },
                        }
                    ],
                }
            ],
        }
    )
    runner = SuiteRunner(
        manifest,
        RunContext(
            "repeated-performance",
            tmp_path / "artifacts",
            manifest.name,
            "local",
            "perf",
        ),
        baseline_root=tmp_path / "baselines",
        record_baselines=True,
        git_sha=SHA,
    )

    summary = runner.run("perf")

    assert summary["verdict"] == "passed"
    regression = summary["suites"][0]["performance_regression"]
    assert regression["scope"] == "run"
    assert regression["run_id"] == "load"
    assert regression["run_instance_ids"] == [
        "repeated.load.001",
        "repeated.load.002",
    ]
    assert regression["status"] == "captured"
    aggregate = json.loads(
        (runner.store.run_root / regression["aggregate"]).read_text()
    )
    assert aggregate["metrics"]["request_duration_ms"]["count"] == 20
    assert aggregate["metrics"]["request_duration_ms"]["p50"] == 7
    captures = list((runner.store.run_root / "baseline-audit/captures").rglob("*.json"))
    assert len(captures) == 1


@pytest.mark.parametrize('changed_field', ['batch_suites', 'batch_workload', 'batch_parallel_runs'])
def test_mixed_batch_update_rejects_changed_workload(tmp_path, changed_field):
    dimensions = {
        'model': 'fixture', 'platform': 'cpu', 'topology': 'local',
        'kind': 'performance', 'suite': 'mixed_batch',
        'batch_scope': ['all_suites'], 'batch_suites': ['quality'],
        'batch_workload': [{'suite': 'quality', 'run': 'sample', 'iteration': 1,
                            'declared_samples': 16}],
        'batch_parallel_runs': 1,
        'service_request_queue': {'policy': 'fifo', 'max_concurrency': 4},
    }
    key = baseline_key(dimensions)
    store = BaselineStore(tmp_path / 'baselines')
    prepared = store.prepare_update(
        kind='performance', key=key, git_sha=SHA,
        metrics=_metrics(latency=10, success=1), dimensions=dimensions,
        metadata={}, metric_policies=POLICIES, candidate_id='initial',
    )
    finalize_prepared_updates([prepared['decision']])
    before = store.promoted_path(kind='performance', key=key).read_bytes()
    changed = {**dimensions, changed_field: 2 if changed_field == 'batch_parallel_runs' else ['changed']}
    with pytest.raises(ValueError, match=f'{changed_field} differs'):
        store.prepare_update(
            kind='performance', key=key, git_sha=SHA,
            metrics=_metrics(latency=1, success=1), dimensions=changed,
            metadata={}, metric_policies=POLICIES, candidate_id='changed',
        )
    assert store.promoted_path(kind='performance', key=key).read_bytes() == before


def test_scoped_batch_initialization_requires_workload_evidence(tmp_path):
    store = BaselineStore(tmp_path / 'baselines')
    dimensions = {'model': 'fixture', 'platform': 'cpu', 'topology': 'local',
                  'kind': 'performance', 'suite': 'mixed_batch',
                  'batch_scope': ['all_suites']}
    with pytest.raises(ValueError, match='batch_suites differs'):
        store.prepare_update(
            kind='performance', key=baseline_key(dimensions), git_sha=SHA,
            metrics=_metrics(latency=10, success=1), dimensions=dimensions,
            metadata={}, metric_policies=POLICIES, candidate_id='incomplete',
        )
    assert not list((tmp_path / 'baselines').rglob('*.json'))


def test_unobserved_optional_promotion_metrics_bootstrap_and_existing_coverage(tmp_path):
    store = BaselineStore(tmp_path / "baselines", audit_root=tmp_path / "audit")
    optional = "mixed_batch_output_throughput_tokens_s"
    policies = {**POLICIES, optional: {
        "direction": "higher", "required": False, "statistic": "value",
    }}

    def prepare(metrics, candidate_id, policy=policies):
        return store.prepare_update(
            kind="performance", key="optional", git_sha=SHA,
            metrics=metrics, dimensions={"model": "fixture"}, metadata={},
            metric_policies=policy, candidate_id=candidate_id,
        )

    first = prepare(_metrics(latency=10, success=1), "initial")
    captured = json.loads(Path(first["candidate"]).read_text())
    assert captured["metric_policies"] == POLICIES
    assert optional not in captured["metrics"]
    assert optional in policies  # The deferred/source declaration remains intact.
    finalize_prepared_updates([first["decision"]])
    second = prepare(_metrics(latency=9, success=1), "improved")
    assert second["would_update"] is True
    # A newly observed field does not silently change an existing contract.
    with pytest.raises(ValueError, match="policies do not exactly match"):
        prepare({**_metrics(latency=9, success=1), optional: 2.0}, "new-field")

    other = BaselineStore(tmp_path / "observed")
    initial = other.prepare_update(
        kind="performance", key="observed", git_sha=SHA,
        metrics={**_metrics(latency=10, success=1), optional: 2.0},
        dimensions={"model": "fixture"}, metadata={}, metric_policies=policies,
        candidate_id="initial",
    )
    finalize_prepared_updates([initial["decision"]])
    before = other.promoted_path(kind="performance", key="observed").read_bytes()
    with pytest.raises(ValueError, match=f"missing declared blocking metric: {optional}"):
        other.prepare_update(
            kind="performance", key="observed", git_sha=SHA,
            metrics=_metrics(latency=9, success=1), dimensions={"model": "fixture"},
            metadata={}, metric_policies=policies, candidate_id="lost-coverage",
        )
    assert other.promoted_path(kind="performance", key="observed").read_bytes() == before


@pytest.mark.parametrize("value", [None, float("nan"), float("inf")])
def test_observed_invalid_optional_promotion_metric_still_fails(tmp_path, value):
    with pytest.raises(ValueError):
        BaselineStore(tmp_path).prepare_update(
            kind="performance", key="invalid", git_sha=SHA,
            metrics={**_metrics(latency=10, success=1), "optional": value},
            dimensions={"model": "fixture"}, metadata={},
            metric_policies={**POLICIES, "optional": {
                "direction": "higher", "required": False, "statistic": "value",
            }}, candidate_id="invalid",
        )
    assert not list(tmp_path.rglob("*.json"))


@pytest.mark.parametrize("stored_ratio,current_ratio", [(None, 0.2), (0.1, 0.2), (0.2, None)])
def test_promotion_ignores_only_execution_tolerance_and_remains_strict(tmp_path, stored_ratio, current_ratio):
    import copy

    path = tmp_path / "baseline.json"
    stored = copy.deepcopy(POLICIES)
    current = copy.deepcopy(POLICIES)
    if stored_ratio is not None:
        stored["latency_ms"]["max_regression_ratio"] = stored_ratio
    if current_ratio is not None:
        current["latency_ms"]["max_regression_ratio"] = current_ratio
    path.write_text(json.dumps({
        "baseline_key": "key", "metric_policies": stored,
        "metrics": _metrics(latency=10, success=1),
    }))
    before = path.read_bytes()
    original_current = copy.deepcopy(current)
    for latency, better in [(10, False), (9, True), (11, False)]:
        result = assess_baseline_improvement(
            _metrics(latency=latency, success=1), path,
            expected_key="key", metric_policies=current,
        )
        assert result["better"] is better
        if latency == 11:
            assert result["regressed"] == ["latency_ms.p50"]
    assert path.read_bytes() == before
    assert current == original_current


@pytest.mark.parametrize("field,value", [
    ("direction", "higher"), ("required", False), ("statistic", "mean"),
    ("percentiles", ["p50", "p95"]), ("minimum", 0.9), ("maximum", 100),
    ("absolute_slack", 5), ("future_contract_guard", True),
])
def test_promotion_rejects_other_policy_drift_with_execution_tolerance(tmp_path, field, value):
    import copy

    path = tmp_path / "baseline.json"
    path.write_text(json.dumps({
        "baseline_key": "key", "metric_policies": POLICIES,
        "metrics": _metrics(latency=10, success=1),
    }))
    current = copy.deepcopy(POLICIES)
    current["latency_ms"].update(max_regression_ratio=0.2, **{field: value})
    with pytest.raises(ValueError, match="policies do not exactly match"):
        assess_baseline_improvement(
            _metrics(latency=9, success=1), path,
            expected_key="key", metric_policies=current,
        )


def test_promotion_capture_keeps_execution_tolerance_policy(tmp_path):
    import copy

    store = BaselineStore(tmp_path / "baselines", audit_root=tmp_path / "audit")
    initial = _prepare(store, key="key", candidate_id="initial", latency=10, success=1)
    finalize_prepared_updates([initial["decision"]])
    policies = copy.deepcopy(POLICIES)
    policies["latency_ms"]["max_regression_ratio"] = 0.2
    updated = store.prepare_update(
        kind="performance", key="key", git_sha=SHA,
        metrics=_metrics(latency=9, success=1), dimensions={"model": "fixture"},
        metadata={}, metric_policies=policies, candidate_id="improved",
    )
    assert updated["would_update"] is True
    capture = json.loads(Path(updated["candidate"]).read_text())
    assert capture["metric_policies"] == policies
    finalize_prepared_updates([updated["decision"]])
    promoted = json.loads(store.promoted_path(kind="performance", key="key").read_text())
    assert promoted["metric_policies"] == policies


def test_failed_repeat_never_aggregates_or_captures_only_successful_iterations(tmp_path):
    import shlex
    marker=tmp_path/'executed'
    manifest=_runner_manifest(marker)
    manifest.execution.schedule='ordered'
    run=manifest.suites[0].runs[0]
    run.repeat=2
    run.command=f'if test -e {shlex.quote(str(marker))}; then exit 7; fi; '+run.command
    root=tmp_path/'baselines'
    runner=SuiteRunner(manifest,RunContext('partial-repeat',tmp_path/'artifacts',manifest.name,'local','perf'),
        baseline_root=root,baseline_mode='update',baseline_source_state={'dirty':False,'git_sha':SHA},git_sha=SHA)
    summary=runner.run('perf')
    assert summary['verdict']=='failed'
    assert [r['verdict'] for r in summary['suites'][0]['runs']]==['passed','failed']
    regression=summary['suites'][0]['performance_regression']
    assert regression['measurement_available'] is False
    assert regression['status']=='update_skipped' and regression['capture'] is None
    assert summary['baseline_updates'][0]['status']=='skipped'
    assert not list(root.glob('promoted/**/*.json'))
