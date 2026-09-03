from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import yaml

from omni_flow.ci.coverage import (
    _dataset_provenance_issues,
    build_coverage_report,
    render_coverage_markdown,
)
from omni_flow.ci.baseline import baseline_key
from omni_flow.ci.context import RunContext
from omni_flow.ci.discovery import discover_example_stages
from omni_flow.ci.manifest import Manifest
from omni_flow.ci.planner import build_execution_plan
from omni_flow.ci.runner import SuiteRunner


ROOT = Path(__file__).resolve().parents[2]


def _manifest() -> dict:
    return {
        "name": "fixture_model",
        "runtime": {"accelerator_cleanup": False},
        "deployments": {
            "local": {
                "managed_redis": False,
                "nodes": [{"id": "service", "start": "true"}],
            }
        },
        "coverage": {
            "tasks": [
                {
                    "id": "text_generation",
                    "status": "covered",
                    "runs": ["quality/exact", "perf/load"],
                    "input_modalities": ["text"],
                    "output_modalities": ["text"],
                    "case_types": ["accuracy", "performance"],
                    "required_metrics": ["request_throughput_rps"],
                },
                {
                    "id": "video",
                    "status": "planned",
                    "input_modalities": ["video", "text"],
                    "output_modalities": ["text"],
                    "reason": "fixture has no video client",
                },
            ]
        },
        "suites": [
            {
                "id": "quality",
                "trigger": "nightly",
                "level": "quality",
                "deployment": "local",
                "runs": [
                    {
                        "id": "exact",
                        "command": "true",
                        "case_type": "accuracy",
                        "input_modalities": ["text"],
                        "assertions": {
                            "evaluators": [
                                {
                                    "id": "exact",
                                    "kind": "direct_score",
                                    "metric": "exact",
                                    "reference": "ok",
                                    "blocking": True,
                                }
                            ],
                            "text_nonempty": True,
                        },
                    }
                ],
            },
            {
                "id": "perf",
                "trigger": "nightly",
                "level": "perf",
                "deployment": "local",
                "runs": [
                    {
                        "id": "load",
                        "command": "true",
                        "case_type": "performance",
                        "input_modalities": ["text"],
                        "performance": {
                            "missing_baseline": "record",
                            "warmup": {"minimum_successes": 1},
                            "field_map": {"request_throughput_rps": "rps"},
                        },
                    }
                ],
            },
        ],
    }


def _v11_manifest() -> dict:
    return {
        "name": "fixture_v11",
        "runtime": {"accelerator_cleanup": False},
        "deployments": {
            "local": {
                "managed_redis": False,
                "nodes": [{"id": "service", "start": "true"}],
            }
        },
        "datasets": {
            "gold": {
                "uri": "fixture.jsonl",
                "revision": "fixture-revision",
                "checksum": "sha256:fixture-content",
                "limit": 100,
            }
        },
        "coverage": {
            "tasks": [
                {
                    "id": "text_generation",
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
                            "runs": ["quality/exact"],
                            "evidence": "reference_parity",
                            "data_sources": ["reference:fixtures/exact"],
                        },
                        "functional": {
                            "status": "not_applicable",
                            "reason": "the accuracy case includes protocol assertions",
                        },
                        "performance": {
                            "status": "covered",
                            "runs": ["perf/load"],
                            "evidence": "synthetic_workload",
                            "data_sources": ["reference:workloads/text-load"],
                        },
                    },
                    "required_metrics": ["request_throughput_rps"],
                }
            ]
        },
        "suites": [
            {
                "id": "quality",
                "trigger": "nightly",
                "level": "quality",
                "deployment": "local",
                "runs": [
                    {
                        "id": "exact",
                        "command": "true",
                        "dataset": "gold",
                        "case_type": "accuracy",
                        "input_modalities": ["text"],
                        "input_cardinality": {"text": 1},
                        "input_transport": "raw",
                        "output_modalities": ["text"],
                        "output_cardinality": {"text": 1},
                        "assertions": {
                            "text_nonempty": True,
                            "evaluators": [
                                {
                                    "id": "exact",
                                    "kind": "direct_score",
                                    "metric": "exact",
                                    "reference": "ok",
                                    "blocking": True,
                                    "tolerance": {"absolute_floor": 1.0},
                                }
                            ],
                        },
                    }
                ],
            },
            {
                "id": "perf",
                "trigger": "nightly",
                "level": "perf",
                "deployment": "local",
                "runs": [
                    {
                        "id": "load",
                        "command": "true",
                        "dataset": "gold",
                        "case_type": "performance",
                        "input_modalities": ["text"],
                        "input_cardinality": {"text": 1},
                        "input_transport": "raw",
                        "output_modalities": ["text"],
                        "output_cardinality": {"text": 1},
                        "output_evidence_metrics": {"text": "output_tokens"},
                        "concurrency": {"requests": 100, "concurrency": 4},
                        "assertions": {},
                        "performance": {
                            "blocking": True,
                            "missing_baseline": "record",
                            "warmup": {"minimum_successes": 1},
                            "field_map": {
                                "request_throughput_rps": "rps",
                                "output_tokens": "output_tokens",
                            },
                        },
                    }
                ],
            },
        ],
    }


def _write_v11_dataset_provenance(repository_root: Path) -> None:
    """Create the pinned registry and immutable receipt required by strict mode."""

    data_root = repository_root / "benchmark-data"
    source_root = data_root / "gold"
    source_root.mkdir(parents=True)
    payload = b"pinned fixture payload\n"
    payload_path = source_root / "payload.bin"
    payload_path.write_bytes(payload)
    payload_sha256 = hashlib.sha256(payload).hexdigest()
    registry_path = repository_root / "omni_flow/examples/benchmark/sources.yaml"
    registry_path.parent.mkdir(parents=True)
    registry_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "data_root": {
                    "environment": "OMNI_FLOW_TEST_BENCHMARK_DATA_ROOT",
                    "local_default": str(data_root),
                },
                "sources": {
                    "gold": {
                        "data_subdir": "gold",
                        "required_globs": ["payload.bin"],
                        "size_class": "small",
                        "license": {
                            "name": "fixture-license",
                            "review_required": False,
                        },
                        "evaluation": {
                            "status": "ready",
                            "plugin": "fixture",
                            "method": "exact_match",
                        },
                        "download": {
                            "type": "huggingface_snapshot",
                            "repo_id": "fixture/gold",
                            "revision": "fixture-revision",
                        },
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (source_root / ".omni-flow-source-receipt.json").write_text(
        json.dumps(
            {
                "contract_version": 2,
                "dataset": "gold",
                "source_revision": "fixture-revision",
                "source_type": "huggingface_snapshot",
                "source_identity": {"repo_id": "fixture/gold"},
                "content": {
                    "algorithm": "sha256",
                    "file_count": 1,
                    "total_bytes": len(payload),
                    "files": [
                        {
                            "path": "payload.bin",
                            "bytes": len(payload),
                            "sha256": payload_sha256,
                        }
                    ],
                },
            }
        ),
        encoding="utf-8",
    )


def _write_active_baselines(
    manifest_path: Path,
    report: dict,
    *,
    stale_workload: bool = False,
) -> None:
    baseline_root = manifest_path.parent / "baselines"
    active = []
    for run in report["baseline_readiness"]["runs"]:
        workload = "0" * 64 if stale_workload else "f" * 64
        dimensions = {
            "model": run["model"],
            "suite": run["suite"],
            "run_ids": [run["run_id"]],
            "model_revision": "fixture-model-revision",
            "variant": "local",
            "platform": "cpu",
            "devices": [],
            "topology": "local",
            "strategy": "local",
            "configuration": {},
            "deployment_identity": {},
            "model_ready_identity": {},
            "environment_identity": {},
            "shared_contracts": {},
            "datasets": {},
            "workload": workload,
        }
        dimensions["kind"] = run["tier"]
        key = baseline_key(dimensions)
        relative = Path("promoted") / run["tier"] / f"{key}.json"
        destination = baseline_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "2.0",
            "kind": run["tier"],
            "baseline_key": key,
            "git_sha": "a" * 40,
            "dimensions": dimensions,
            "metadata": {},
            "metrics": {},
        }
        destination.write_text(json.dumps(payload), encoding="utf-8")
        active.append(
            {
                "path": relative.as_posix(),
                "kind": run["tier"],
                "key": key,
                "git_sha": "a" * 40,
                "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
            }
        )
    (baseline_root / "index.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "example": "fixture_v11",
                "active": active,
                "provisional": [],
                "planned": [],
            }
        ),
        encoding="utf-8",
    )


def _v11_image_manifest() -> dict:
    value = _v11_manifest()
    value["name"] = "fixture_v11_image"
    task = value["coverage"]["tasks"][0]
    task.update(
        {
            "id": "text_to_image",
            "output_modalities": ["image"],
            "output_cardinality": {"image": 1},
            "tiers": {
                "accuracy": {
                    "status": "covered",
                    "runs": ["quality/exact"],
                    "evidence": "model_judge",
                    "data_sources": ["reference:prompts/red-square"],
                },
                "functional": {
                    "status": "not_applicable",
                    "reason": "the accuracy run includes media protocol assertions",
                },
                "performance": {
                    "status": "not_applicable",
                    "reason": "this focused fixture has no performance workload",
                },
            },
            "required_metrics": [],
        }
    )
    run = value["suites"][0]["runs"][0]
    run.pop("dataset")
    run["output_modalities"] = ["image"]
    run["output_cardinality"] = {"image": 1}
    run["assertions"] = {
        "output_modalities": ["image"],
        "image_openable": True,
        "evaluators": [
            {
                "id": "vision",
                "kind": "vision_judge",
                "endpoint": "http://127.0.0.1:8190/v1/chat/completions",
                "model": "fixture-judge",
                "model_revision": "fixture-revision",
                "reference": "A red square on a blue background.",
                "quality_dimensions": ["prompt_alignment", "visual_quality"],
                "all_media": True,
                "blocking": True,
                "tolerance": {"absolute_floor": 0.7},
            }
        ],
    }
    value["suites"] = [value["suites"][0]]
    return value


def _v11_audio_manifest(*, include_naturalness: bool) -> dict:
    value = _v11_image_manifest()
    value["name"] = "fixture_v11_audio"
    task = value["coverage"]["tasks"][0]
    task.update(
        {
            "id": "text_to_speech",
            "output_modalities": ["audio"],
            "output_cardinality": {"audio": 1},
            "audio_generation_profile": "tts",
            "tiers": {
                **task["tiers"],
                "accuracy": {
                    "status": "covered",
                    "runs": ["quality/exact"],
                    "evidence": "model_judge",
                    "data_sources": ["reference:utterances/hello"],
                },
            },
        }
    )
    run = value["suites"][0]["runs"][0]
    run["output_modalities"] = ["audio"]
    run["output_cardinality"] = {"audio": 1}
    evaluators = [
        {
            "id": "asr",
            "kind": "asr_judge",
            "endpoint": "http://127.0.0.1:8191/v1/audio/transcriptions",
            "protocol": "openai_audio",
            "model": "fixture-asr",
            "model_revision": "fixture-revision",
            "metric": "cer",
            "reference": "hello",
            "all_media": True,
            "blocking": True,
            "tolerance": {"absolute_floor": 0.8},
        }
    ]
    if include_naturalness:
        evaluators.append(
            {
                "id": "naturalness",
                "kind": "direct_score",
                "quality_dimensions": ["naturalness"],
                "all_media": True,
                "blocking": True,
                "tolerance": {"absolute_floor": 0.6},
            }
        )
    run["assertions"] = {
        "output_modalities": ["audio"],
        "audio_decodable": True,
        "evaluators": evaluators,
    }
    return value


def _v11_video_manifest() -> dict:
    value = _v11_image_manifest()
    value["name"] = "fixture_v11_video"
    task = value["coverage"]["tasks"][0]
    task["id"] = "text_to_video"
    task["output_modalities"] = ["video"]
    task["output_cardinality"] = {"video": 1}
    run = value["suites"][0]["runs"][0]
    run["output_modalities"] = ["video"]
    run["output_cardinality"] = {"video": 1}
    run["assertions"].update(
        {
            "output_modalities": ["video"],
            "image_openable": False,
            "video_decodable": True,
            "video_min_frames": 1,
            "video_min_duration_s": 0.01,
        }
    )
    evaluator = run["assertions"]["evaluators"][0]
    evaluator["quality_dimensions"] = [
        "prompt_alignment",
        "visual_quality",
        "temporal_consistency",
    ]
    evaluator["sample_size"] = 2
    return value


def test_coverage_contract_rejects_missing_metric_and_unassigned_run():
    value = _manifest()
    value["coverage"]["tasks"][0]["required_metrics"].append("ttft_ms")
    with pytest.raises(ValueError, match="missing metrics"):
        Manifest.model_validate(value)

    value = _manifest()
    value["coverage"]["tasks"][0]["runs"] = ["quality/exact"]
    value["coverage"]["tasks"][0]["case_types"] = ["accuracy"]
    value["coverage"]["tasks"][0]["required_metrics"] = []
    with pytest.raises(ValueError, match="does not assign executable runs"):
        Manifest.model_validate(value)


def test_repository_coverage_report_keeps_planned_gap_visible(tmp_path):
    manifest_path = tmp_path / "omni_flow/examples/fixture/ci.yaml"
    manifest_path.parent.mkdir(parents=True)
    # JSON is valid YAML and keeps this focused on coverage aggregation.
    manifest_path.write_text(json.dumps(_manifest()), encoding="utf-8")
    report = build_coverage_report(
        tmp_path,
        [{"manifest": "omni_flow/examples/fixture/ci.yaml"}],
    )
    assert report["valid"] is True
    assert report["complete"] is False
    assert report["totals"] == {
        "covered": 1,
        "expected_failure": 0,
        "planned": 1,
        "unsupported": 0,
    }
    assert report["gaps"] == [
        {
            "model": "fixture_model",
            "task": "video",
            "status": "planned",
            "reason": "fixture has no video client",
        }
    ]


def test_coverage_policy_can_block_selected_gap_status(tmp_path):
    path = tmp_path / "ci.yaml"
    path.write_text(json.dumps(_manifest()), encoding="utf-8")
    report = build_coverage_report(
        tmp_path,
        [{"manifest": "ci.yaml"}],
        fail_on_status=["planned"],
    )
    assert report["valid"] is False
    assert "video=planned" in report["errors"][0]


def test_one_click_config_requires_valid_coverage_for_every_example():
    config = yaml.safe_load((ROOT / "omni_flow/ci/pipeline.yaml").read_text())
    assert config["coverage"]["enabled"] is True
    assert config["coverage"]["require_declared"] is True
    stages = discover_example_stages(ROOT, config["discovery"])
    report = build_coverage_report(
        ROOT,
        stages,
        require_declared=config["coverage"]["require_declared"],
        fail_on_status=config["coverage"]["fail_on_status"],
    )
    assert report["valid"] is True
    manifest_count = len(list((ROOT / "omni_flow/examples").glob("*/ci/ci.yaml")))
    assert report["model_count"] == manifest_count
    assert all(model["declared"] for model in report["models"])


def test_v11_structured_modalities_require_and_bound_tensor_shapes():
    value = _v11_manifest()
    task = value["coverage"]["tasks"][0]
    task["input_signature"] = {
        "modalities": ["text", "image", "state"],
        "cardinality": {
            "text": {"minimum": 1, "maximum": 1},
            "image": {"minimum": 2, "maximum": 2},
            "state": {"minimum": 1, "maximum": 1},
        },
        "shapes": {
            "state": {
                "dimensions": [{"minimum": 8, "maximum": 8, "label": "dimension"}]
            }
        },
        "transport": "raw",
    }
    task["output_modalities"] = ["action"]
    task["output_cardinality"] = {"action": 1}
    task["output_shapes"] = {
        "action": {
            "dimensions": [
                {"minimum": 1, "maximum": 8, "label": "horizon"},
                {"minimum": 7, "maximum": 7, "label": "dimension"},
            ]
        }
    }
    task["tiers"] = {
        "accuracy": {
            "status": "planned",
            "candidate_runs": ["quality/exact"],
            "reason": "reference policy is pending",
            "blocked_by": "missing_reference",
        },
        "functional": {
            "status": "not_applicable",
            "reason": "this fixture focuses on scored and measured contracts",
        },
        "performance": {
            "status": "planned",
            "candidate_runs": ["perf/load"],
            "reason": "candidate latency baseline is not promoted",
            "blocked_by": "missing_baseline",
        },
    }
    for suite in value["suites"]:
        run = suite["runs"][0]
        run["input_modalities"] = ["text", "image", "state"]
        run["input_cardinality"] = {"text": 1, "image": 2, "state": 1}
        run["input_shapes"] = {"state": [8]}
        run["output_modalities"] = ["action"]
        run["output_cardinality"] = {"action": 1}
        run["output_shapes"] = {"action": [8, 7]}
        run["output_evidence_metrics"] = {}
        run["assertions"].pop("text_nonempty", None)

    manifest = Manifest.model_validate(value)
    assert manifest.coverage.tasks[0].output_shapes["action"].contains([8, 7])

    value["suites"][0]["runs"][0]["output_shapes"] = {"action": [9, 7]}
    with pytest.raises(ValueError, match="outside the declared bounds"):
        Manifest.model_validate(value)


def test_v11_contract_is_strictly_auditable(tmp_path):
    path = tmp_path / "ci.yaml"
    path.write_text(json.dumps(_v11_manifest()), encoding="utf-8")
    report = build_coverage_report(tmp_path, [{"manifest": "ci.yaml"}], strict=True)
    assert report["valid"] is True
    assert report["complete"] is False
    assert report["baseline_readiness"]["ready"] is False
    assert report["baseline_readiness"]["required_run_count"] == 2
    assert report["baseline_readiness"]["missing_run_count"] == 2
    assert report["deprecated_task_count"] == 0
    assert report["strict_issues"] == []
    task = report["models"][0]["tasks"][0]
    assert task["contract"] == "v1.1"
    assert task["support_status"] == "supported"
    assert task["tiers"]["accuracy"]["evidence"] == "reference_parity"
    assert task["run_evidence"][0]["output_source"] == "declared"


def test_baseline_readiness_accepts_stable_suite_and_run_identity(tmp_path):
    path = tmp_path / "ci.yaml"
    path.write_text(json.dumps(_v11_manifest()), encoding="utf-8")
    missing = build_coverage_report(tmp_path, [{"manifest": "ci.yaml"}], strict=True)
    _write_active_baselines(path, missing)

    active = build_coverage_report(tmp_path, [{"manifest": "ci.yaml"}], strict=True)

    assert active["valid"] is True
    assert active["complete"] is True
    readiness = active["baseline_readiness"]
    assert readiness["ready"] is True
    assert readiness["ready_run_count"] == 2
    assert readiness["missing_run_count"] == 0
    assert readiness["status_totals"]["active"] == 2
    assert all(run["status"] == "active" for run in readiness["runs"])
    assert all(len(run["active"]) == 1 for run in readiness["runs"])


def test_baseline_readiness_ignores_stale_workload_fingerprint(tmp_path):
    path = tmp_path / "ci.yaml"
    path.write_text(json.dumps(_v11_manifest()), encoding="utf-8")
    missing = build_coverage_report(tmp_path, [{"manifest": "ci.yaml"}], strict=True)
    _write_active_baselines(path, missing, stale_workload=True)

    report = build_coverage_report(tmp_path, [{"manifest": "ci.yaml"}], strict=True)

    assert report["valid"] is True
    assert report["complete"] is True
    assert report["baseline_readiness"]["ready"] is True
    assert report["baseline_readiness"]["status_totals"]["active"] == 2


def test_baseline_readiness_surfaces_provisional_and_planned_catalog_rows(
    tmp_path,
):
    path = tmp_path / "ci.yaml"
    path.write_text(json.dumps(_v11_manifest()), encoding="utf-8")
    baseline_root = tmp_path / "baselines"
    baseline_root.mkdir()
    (baseline_root / "index.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "example": "fixture_v11",
                "active": [],
                "provisional": [{"kind": "accuracy", "suite": "quality"}],
                "planned": [{"kind": "performance", "suite": "perf"}],
            }
        ),
        encoding="utf-8",
    )

    report = build_coverage_report(tmp_path, [{"manifest": "ci.yaml"}], strict=True)

    runs = {run["tier"]: run for run in report["baseline_readiness"]["runs"]}
    assert runs["accuracy"]["status"] == "provisional"
    assert runs["performance"]["status"] == "planned"
    assert report["baseline_readiness"]["ready"] is False
    assert report["baseline_readiness"]["status_totals"]["provisional"] == 1
    assert report["baseline_readiness"]["status_totals"]["planned"] == 1


def test_baseline_readiness_ignores_functional_only_coverage(tmp_path):
    value = _v11_manifest()
    task = value["coverage"]["tasks"][0]
    task["tiers"] = {
        "accuracy": {
            "status": "not_applicable",
            "reason": "this fixture exercises protocol only",
        },
        "functional": {
            "status": "covered",
            "runs": ["quality/exact"],
        },
        "performance": {
            "status": "not_applicable",
            "reason": "this fixture has no measured workload",
        },
    }
    value["suites"] = [value["suites"][0]]
    value["suites"][0]["runs"][0]["case_type"] = "functional"
    path = tmp_path / "ci.yaml"
    path.write_text(json.dumps(value), encoding="utf-8")

    report = build_coverage_report(tmp_path, [{"manifest": "ci.yaml"}], strict=True)

    assert report["valid"] is True
    assert report["complete"] is False
    assert report["baseline_readiness"]["ready"] is True
    assert report["benchmark_readiness"]["ready"] is False
    assert report["baseline_readiness"] == {
        "ready": True,
        "required_run_count": 0,
        "ready_run_count": 0,
        "missing_run_count": 0,
        "status_totals": {
            "active": 0,
            "provisional": 0,
            "planned": 0,
            "missing": 0,
            "catalog_invalid": 0,
        },
        "catalog_error_count": 0,
        "catalog_errors": [],
        "runs": [],
    }


def test_baseline_readiness_malformed_catalog_fails_closed_not_schema_validity(
    tmp_path,
):
    path = tmp_path / "ci.yaml"
    path.write_text(json.dumps(_v11_manifest()), encoding="utf-8")
    baseline_root = tmp_path / "baselines"
    baseline_root.mkdir()
    (baseline_root / "index.json").write_text("{not-json", encoding="utf-8")

    report = build_coverage_report(tmp_path, [{"manifest": "ci.yaml"}], strict=True)

    assert report["valid"] is True
    assert report["strict_issues"] == []
    assert report["complete"] is False
    readiness = report["baseline_readiness"]
    assert readiness["ready"] is False
    assert readiness["catalog_error_count"] == 1
    assert readiness["status_totals"]["catalog_invalid"] == 2


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda value: value["suites"][0]["runs"][0].update(
                {
                    "input_modalities": ["text", "image"],
                    "input_cardinality": {"text": 1, "image": 1},
                }
            ),
            "input modalities must exactly match",
        ),
        (
            lambda value: value["suites"][0]["runs"][0].update(
                {
                    "input_cardinality": None,
                }
            ),
            "must explicitly declare input_cardinality",
        ),
        (
            lambda value: value["suites"][0]["runs"][0].update(
                {
                    "input_transport": None,
                }
            ),
            "must explicitly declare input_transport",
        ),
        (
            lambda value: value["suites"][0]["runs"][0].update(
                {
                    "input_cardinality": {"text": 2},
                }
            ),
            "input cardinality for 'text' must be within",
        ),
        (
            lambda value: value["suites"][0]["runs"][0].update(
                {
                    "assertions": {
                        **value["suites"][0]["runs"][0]["assertions"],
                        "output_modalities": ["audio"],
                    },
                }
            ),
            "assertion evidence must be a subset of output_modalities",
        ),
        (
            lambda value: value["suites"][0]["runs"][0].update(
                {
                    "input_transport": "precomputed_embedding",
                }
            ),
            "input transport must exactly match",
        ),
        (
            lambda value: value["suites"][0]["runs"][0].update(
                {
                    "output_modalities": [],
                    "output_cardinality": None,
                }
            ),
            "must explicitly declare output_modalities",
        ),
        (
            lambda value: value["suites"][0]["runs"][0].update(
                {
                    "output_modalities": ["text", "audio"],
                    "output_cardinality": {"text": 1, "audio": 1},
                    "assertions": {
                        **value["suites"][0]["runs"][0]["assertions"],
                        "output_modalities": ["audio"],
                    },
                }
            ),
            "output modalities must exactly match",
        ),
        (
            lambda value: value["suites"][0]["runs"][0].update(
                {
                    "case_type": "functional",
                }
            ),
            "with case_type 'functional'",
        ),
    ],
)
def test_v11_covered_tier_requires_exact_run_signature(mutate, message):
    value = _v11_manifest()
    mutate(value)
    with pytest.raises(ValueError, match=message):
        Manifest.model_validate(value)


def test_v11_tier_evidence_and_data_sources_fail_closed():
    value = _v11_manifest()
    del value["coverage"]["tasks"][0]["tiers"]["accuracy"]["evidence"]
    with pytest.raises(ValueError, match="covered accuracy tier requires evidence"):
        Manifest.model_validate(value)

    value = _v11_manifest()
    value["coverage"]["tasks"][0]["tiers"]["performance"]["data_sources"] = []
    with pytest.raises(
        ValueError,
        match="covered performance tier requires evidence and data_sources",
    ):
        Manifest.model_validate(value)

    value = _v11_manifest()
    value["coverage"]["tasks"][0]["tiers"]["accuracy"]["data_sources"] = [
        "dataset:missing"
    ]
    with pytest.raises(ValueError, match="unknown dataset data sources"):
        Manifest.model_validate(value)

    value = _v11_manifest()
    accuracy = value["coverage"]["tasks"][0]["tiers"]["accuracy"]
    accuracy.update(
        {
            "status": "planned",
            "runs": [],
            "evidence": None,
            "data_sources": [],
            "reason": "gold labels are not curated yet",
        }
    )
    with pytest.raises(ValueError, match="planned coverage tier requires blocked_by"):
        Manifest.model_validate(value)


def test_planned_tier_keeps_candidate_run_visible_without_claiming_coverage(
    tmp_path,
):
    value = _v11_manifest()
    accuracy = value["coverage"]["tasks"][0]["tiers"]["accuracy"]
    accuracy.update(
        {
            "status": "planned",
            "runs": [],
            "candidate_runs": ["quality/exact"],
            "evidence": None,
            "data_sources": [],
            "reason": "the dataset receipt is missing",
            "blocked_by": "missing_provenance",
        }
    )
    path = tmp_path / "ci.yaml"
    path.write_text(json.dumps(value), encoding="utf-8")
    report = build_coverage_report(tmp_path, [{"manifest": "ci.yaml"}], strict=True)
    assert report["valid"] is True
    assert report["complete"] is False
    task = report["models"][0]["tasks"][0]
    assert task["tiers"]["accuracy"]["status"] == "planned"
    assert task["tiers"]["accuracy"]["runs"] == []
    assert task["tiers"]["accuracy"]["candidate_runs"] == ["quality/exact"]


def test_legacy_inference_is_display_only_and_strictly_rejected(tmp_path):
    path = tmp_path / "ci.yaml"
    path.write_text(json.dumps(_manifest()), encoding="utf-8")
    normal = build_coverage_report(tmp_path, [{"manifest": "ci.yaml"}])
    strict = build_coverage_report(tmp_path, [{"manifest": "ci.yaml"}], strict=True)
    assert normal["valid"] is True
    assert normal["deprecated_task_count"] == 2
    assert normal["models"][0]["tasks"][0]["contract"] == "legacy"
    inferred = normal["models"][0]["tasks"][0]["run_evidence"][0]
    assert inferred["output_modalities"] == ["text"]
    assert inferred["output_source"] == "legacy_inferred"
    assert strict["valid"] is False
    assert any(
        "legacy coverage contract cannot prove" in item for item in strict["errors"]
    )
    assert any("output_modalities is not declared" in item for item in strict["errors"])


def test_strict_t2i_requires_complete_quality_dimensions(tmp_path):
    path = tmp_path / "ci.yaml"
    path.write_text(json.dumps(_v11_image_manifest()), encoding="utf-8")
    report = build_coverage_report(tmp_path, [{"manifest": "ci.yaml"}], strict=True)
    assert report["valid"] is True

    value = _v11_image_manifest()
    evaluator = value["suites"][0]["runs"][0]["assertions"]["evaluators"][0]
    evaluator["quality_dimensions"] = ["prompt_alignment"]
    path.write_text(json.dumps(value), encoding="utf-8")
    report = build_coverage_report(tmp_path, [{"manifest": "ci.yaml"}], strict=True)
    assert report["valid"] is False
    assert any("visual_quality" in issue for issue in report["strict_issues"])


def test_v11_video_requires_decoding_bounds_and_temporal_judge(tmp_path):
    value = _v11_video_manifest()
    path = tmp_path / "ci.yaml"
    path.write_text(json.dumps(value), encoding="utf-8")
    report = build_coverage_report(tmp_path, [{"manifest": "ci.yaml"}], strict=True)
    assert report["valid"] is True

    del value["suites"][0]["runs"][0]["assertions"]["video_min_frames"]
    with pytest.raises(ValueError, match="video_min_frames"):
        Manifest.model_validate(value)

    value = _v11_video_manifest()
    value["suites"][0]["runs"][0]["assertions"]["evaluators"][0][
        "quality_dimensions"
    ] = ["prompt_alignment", "visual_quality"]
    path.write_text(json.dumps(value), encoding="utf-8")
    report = build_coverage_report(tmp_path, [{"manifest": "ci.yaml"}], strict=True)
    assert report["valid"] is False
    assert any("temporal_consistency" in issue for issue in report["strict_issues"])


def test_strict_dataset_evidence_must_bind_every_accuracy_run(tmp_path):
    value = _v11_manifest()
    value["datasets"]["other"] = {"uri": "other.jsonl"}
    accuracy = value["coverage"]["tasks"][0]["tiers"]["accuracy"]
    accuracy["evidence"] = "dataset"
    accuracy["data_sources"] = ["dataset:gold"]
    value["suites"][0]["runs"][0]["dataset"] = "other"
    path = tmp_path / "ci.yaml"
    path.write_text(json.dumps(value), encoding="utf-8")
    report = build_coverage_report(tmp_path, [{"manifest": "ci.yaml"}], strict=True)
    assert report["valid"] is False
    assert any("run.dataset must bind" in issue for issue in report["strict_issues"])


def test_strict_audio_rejects_fake_naturalness_dimensions(tmp_path):
    path = tmp_path / "ci.yaml"
    path.write_text(
        json.dumps(_v11_audio_manifest(include_naturalness=False)),
        encoding="utf-8",
    )
    report = build_coverage_report(tmp_path, [{"manifest": "ci.yaml"}], strict=True)
    assert report["valid"] is False
    assert any(
        "independent blocking naturalness evaluator" in issue
        for issue in report["strict_issues"]
    )

    path.write_text(
        json.dumps(_v11_audio_manifest(include_naturalness=True)),
        encoding="utf-8",
    )
    report = build_coverage_report(tmp_path, [{"manifest": "ci.yaml"}], strict=True)
    assert report["valid"] is False
    assert any(
        "independent blocking naturalness evaluator" in issue
        for issue in report["strict_issues"]
    )


def test_asset_provenance_blocks_unresolved_accuracy_source(tmp_path):
    value = _v11_image_manifest()
    value["coverage"]["tasks"][0]["tiers"]["accuracy"]["data_sources"] = [
        "asset:image/woman-and-dog-on-beach"
    ]
    path = tmp_path / "ci.yaml"
    path.write_text(json.dumps(value), encoding="utf-8")
    report = build_coverage_report(ROOT, [{"manifest": str(path)}], strict=True)
    assert report["valid"] is False
    assert any(
        "redistribution review is unresolved" in issue
        for issue in report["strict_issues"]
    )
    assert any("license is unknown" in issue for issue in report["strict_issues"])


def test_external_source_cannot_prove_covered_tier_provenance(tmp_path):
    value = _v11_manifest()
    performance = value["coverage"]["tasks"][0]["tiers"]["performance"]
    performance["data_sources"] = ["external:private-load-fixture"]
    path = tmp_path / "ci.yaml"
    path.write_text(json.dumps(value), encoding="utf-8")

    report = build_coverage_report(tmp_path, [{"manifest": "ci.yaml"}], strict=True)

    assert report["valid"] is False
    assert any(
        "external data source" in issue and "acquisition receipt" in issue
        for issue in report["strict_issues"]
    )


def test_markdown_report_is_a_compact_capability_matrix(tmp_path):
    path = tmp_path / "ci.yaml"
    path.write_text(json.dumps(_v11_manifest()), encoding="utf-8")
    report = build_coverage_report(tmp_path, [{"manifest": "ci.yaml"}], strict=True)
    markdown = render_coverage_markdown(report)
    assert "| Model | Task | Input signature | Output |" in markdown
    assert "text×1 (raw)" in markdown
    assert "covered (reference_parity)" in markdown
    assert "reference:fixtures/exact" in markdown
    assert "Baseline ready: `False` · Active: `0/2` · Missing: `2`" in markdown
    assert "## Baseline readiness" in markdown
    assert "| fixture_v11 | accuracy | quality/exact | missing |" in markdown
    assert "Benchmark ready: `True` · Tasks: `1/1` · Issues: `0`" in markdown
    assert "## Benchmark readiness" in markdown


def test_benchmark_readiness_requires_two_sources_16_cases_and_concurrency_four(
    tmp_path,
):
    value = _v11_manifest()
    value["datasets"]["gold"]["limit"] = 15
    value["suites"][1]["runs"][0]["concurrency"] = {
        "requests": 100,
        "concurrency": 3,
    }
    performance = value["coverage"]["tasks"][0]["tiers"]["performance"]
    performance["data_sources"] = ["reference:fixtures/exact"]
    path = tmp_path / "ci.yaml"
    path.write_text(json.dumps(value), encoding="utf-8")

    report = build_coverage_report(
        tmp_path,
        [{"manifest": "ci.yaml"}],
        require_benchmark_readiness=True,
    )

    assert report["benchmark_readiness"]["ready"] is False
    assert report["benchmark_readiness"]["issue_count"] == 3
    assert report["valid"] is False
    assert {item["code"] for item in report["benchmark_readiness"]["issues"]} == {
        "insufficient_benchmark_sources",
        "insufficient_accuracy_cases",
        "insufficient_performance_concurrency",
    }


def test_benchmark_readiness_accepts_literal_cli_dimensions(tmp_path):
    value = _v11_manifest()
    value["datasets"]["gold"].pop("limit")
    value["suites"][0]["runs"][0]["command"] = "bench --limit '16'"
    value["suites"][1]["runs"][0].pop("concurrency")
    value["suites"][1]["runs"][0][
        "command"
    ] = 'bench --num-requests "100" --concurrency "4"'
    path = tmp_path / "ci.yaml"
    path.write_text(json.dumps(value), encoding="utf-8")

    report = build_coverage_report(tmp_path, [{"manifest": "ci.yaml"}])

    assert report["benchmark_readiness"]["ready"] is True


def test_strict_dataset_evidence_requires_registry_and_receipt(tmp_path):
    value = _v11_manifest()
    accuracy = value["coverage"]["tasks"][0]["tiers"]["accuracy"]
    accuracy.update(
        {
            "evidence": "dataset",
            "data_sources": ["dataset:gold"],
        }
    )
    path = tmp_path / "ci.yaml"
    path.write_text(json.dumps(value), encoding="utf-8")

    missing = build_coverage_report(tmp_path, [{"manifest": "ci.yaml"}], strict=True)
    assert missing["valid"] is False
    assert any(
        "pinned dataset source registry is missing" in issue
        for issue in missing["strict_issues"]
    )

    _write_v11_dataset_provenance(tmp_path)
    complete = build_coverage_report(tmp_path, [{"manifest": "ci.yaml"}], strict=True)
    assert complete["valid"] is True
    assert complete["strict_issues"] == []


def test_dataset_receipt_hash_is_reused_only_within_one_coverage_report(
    tmp_path, monkeypatch
):
    _write_v11_dataset_provenance(tmp_path)
    registry = yaml.safe_load(
        (tmp_path / "omni_flow/examples/benchmark/sources.yaml").read_text()
    )
    monkeypatch.setenv("OMNI_FLOW_TEST_BENCHMARK_DATA_ROOT", str(tmp_path / "benchmark-data"))
    calls = 0

    def verify_source(*args, **kwargs):
        nonlocal calls
        calls += 1
        return {"receipt_status": "valid", "receipt_integrity_errors": []}

    monkeypatch.setattr(
        "omni_flow.examples.benchmark.dataset_manager.verify_source", verify_source
    )
    manifest = Manifest.model_validate(_v11_manifest())
    cache = {}
    catalogs = {"source_registry": registry}

    for context in ("first task", "second task"):
        assert _dataset_provenance_issues(
            manifest,
            catalogs,
            context=context,
            dataset_id="gold",
            source_state_cache=cache,
        ) == []

    assert calls == 1


def test_normal_coverage_does_not_hash_complete_dataset_receipts(
    tmp_path, monkeypatch
):
    value = _v11_manifest()
    value["coverage"]["tasks"][0]["tiers"]["accuracy"].update(
        {"evidence": "dataset", "data_sources": ["dataset:gold"]}
    )
    (tmp_path / "ci.yaml").write_text(json.dumps(value), encoding="utf-8")
    _write_v11_dataset_provenance(tmp_path)
    observed = []

    def verify_source(*args, **kwargs):
        observed.append(kwargs["hash_receipt_content"])
        return {"receipt_status": "valid", "receipt_integrity_errors": []}

    monkeypatch.setattr(
        "omni_flow.examples.benchmark.dataset_manager.verify_source", verify_source
    )
    build_coverage_report(tmp_path, [{"manifest": "ci.yaml"}])
    build_coverage_report(tmp_path, [{"manifest": "ci.yaml"}], strict=True)

    assert observed == [False, True]


def test_planned_dataset_can_name_received_source_with_pending_evaluator(
    tmp_path,
):
    value = _v11_manifest()
    accuracy = value["coverage"]["tasks"][0]["tiers"]["accuracy"]
    accuracy.update(
        {
            "status": "planned",
            "runs": [],
            "candidate_runs": ["quality/exact"],
            "evidence": "dataset",
            "data_sources": ["dataset:gold"],
            "reason": "the received source still needs its deterministic adapter",
            "blocked_by": "missing_evaluator",
        }
    )
    path = tmp_path / "ci.yaml"
    path.write_text(json.dumps(value), encoding="utf-8")
    _write_v11_dataset_provenance(tmp_path)
    registry_path = tmp_path / "omni_flow/examples/benchmark/sources.yaml"
    registry = yaml.safe_load(registry_path.read_text(encoding="utf-8"))
    registry["sources"]["gold"]["evaluation"]["status"] = "planned"
    registry_path.write_text(yaml.safe_dump(registry), encoding="utf-8")

    report = build_coverage_report(tmp_path, [{"manifest": "ci.yaml"}], strict=True)

    assert report["valid"] is True
    assert report["strict_issues"] == []
    assert report["models"][0]["tasks"][0]["tiers"]["accuracy"] == {
        "status": "planned",
        "runs": [],
        "candidate_runs": ["quality/exact"],
        "evidence": "dataset",
        "data_sources": ["dataset:gold"],
        "reason": "the received source still needs its deterministic adapter",
        "blocked_by": "missing_evaluator",
    }


def test_covered_dataset_still_requires_ready_evaluator(tmp_path):
    value = _v11_manifest()
    accuracy = value["coverage"]["tasks"][0]["tiers"]["accuracy"]
    accuracy.update(
        {
            "evidence": "dataset",
            "data_sources": ["dataset:gold"],
        }
    )
    path = tmp_path / "ci.yaml"
    path.write_text(json.dumps(value), encoding="utf-8")
    _write_v11_dataset_provenance(tmp_path)
    registry_path = tmp_path / "omni_flow/examples/benchmark/sources.yaml"
    registry = yaml.safe_load(registry_path.read_text(encoding="utf-8"))
    registry["sources"]["gold"]["evaluation"]["status"] = "planned"
    registry_path.write_text(yaml.safe_dump(registry), encoding="utf-8")

    report = build_coverage_report(tmp_path, [{"manifest": "ci.yaml"}], strict=True)

    assert report["valid"] is False
    assert any(
        "dataset 'gold' evaluator is not ready" in issue
        for issue in report["strict_issues"]
    )


def test_planned_dataset_blocker_must_match_source_state(tmp_path):
    value = _v11_manifest()
    accuracy = value["coverage"]["tasks"][0]["tiers"]["accuracy"]
    accuracy.update(
        {
            "status": "planned",
            "runs": [],
            "candidate_runs": ["quality/exact"],
            "evidence": "dataset",
            "data_sources": ["dataset:gold"],
            "reason": "incorrectly claims that data is absent",
            "blocked_by": "missing_dataset",
        }
    )
    path = tmp_path / "ci.yaml"
    path.write_text(json.dumps(value), encoding="utf-8")
    _write_v11_dataset_provenance(tmp_path)
    registry_path = tmp_path / "omni_flow/examples/benchmark/sources.yaml"
    registry = yaml.safe_load(registry_path.read_text(encoding="utf-8"))
    registry["sources"]["gold"]["evaluation"]["status"] = "planned"
    registry_path.write_text(yaml.safe_dump(registry), encoding="utf-8")

    report = build_coverage_report(tmp_path, [{"manifest": "ci.yaml"}], strict=True)

    assert report["valid"] is False
    assert any(
        "source state requires" in issue and "missing_evaluator" in issue
        for issue in report["strict_issues"]
    )


def test_planned_dataset_license_review_is_visible_without_false_coverage(
    tmp_path,
):
    value = _v11_manifest()
    accuracy = value["coverage"]["tasks"][0]["tiers"]["accuracy"]
    accuracy.update(
        {
            "status": "planned",
            "runs": [],
            "candidate_runs": ["quality/exact"],
            "evidence": "dataset",
            "data_sources": ["dataset:gold"],
            "reason": "the source license requires explicit use review",
            "blocked_by": "license_review",
        }
    )
    path = tmp_path / "ci.yaml"
    path.write_text(json.dumps(value), encoding="utf-8")
    _write_v11_dataset_provenance(tmp_path)
    registry_path = tmp_path / "omni_flow/examples/benchmark/sources.yaml"
    registry = yaml.safe_load(registry_path.read_text(encoding="utf-8"))
    registry["sources"]["gold"]["license"]["review_required"] = True
    registry_path.write_text(yaml.safe_dump(registry), encoding="utf-8")

    report = build_coverage_report(tmp_path, [{"manifest": "ci.yaml"}], strict=True)

    assert report["valid"] is True
    assert report["strict_issues"] == []
    instance = (
        build_execution_plan(Manifest.model_validate(value), "quality")
        .suites[0]
        .run_instances[0]
    )
    assert instance.accuracy_baseline_eligible is False


@pytest.mark.parametrize("baseline_mode", ["capture", "update"])
def test_planned_candidates_are_excluded_from_all_baseline_state(
    tmp_path, baseline_mode
):
    value = _v11_manifest()
    task = value["coverage"]["tasks"][0]
    for tier_name, reference in (
        ("accuracy", "quality/exact"),
        ("performance", "perf/load"),
    ):
        tier = task["tiers"][tier_name]
        tier.update(
            {
                "status": "planned",
                "runs": [],
                "candidate_runs": [reference],
                "reason": "candidate evidence is not certified",
                "blocked_by": "missing_provenance",
            }
        )
    manifest = Manifest.model_validate(value)

    accuracy_plan = build_execution_plan(manifest, "quality").suites[0]
    accuracy_instance = accuracy_plan.run_instances[0]
    assert accuracy_instance.accuracy_baseline_eligible is False
    assert accuracy_instance.accuracy_baseline_exclusion_reason == (
        "run is a planned accuracy tier candidate"
    )
    accuracy_runner = SuiteRunner(
        manifest,
        RunContext(
            "planned-accuracy",
            tmp_path / "artifacts",
            manifest.name,
            "local",
            "quality",
        ),
        baseline_root=tmp_path / "baselines",
        baseline_mode=baseline_mode,
        git_sha="a" * 40,
    )
    accuracy_case = accuracy_runner.store.case_dir("quality", "exact", 1)
    accuracy_runner.store.atomic_write_json(
        accuracy_case / "metrics/evaluations.json",
        {
            "evaluations": [
                {
                    "id": "exact",
                    "score": 1.0,
                    "accuracy_eligible": True,
                }
            ]
        },
    )
    accuracy = accuracy_runner._evaluate_suite_accuracy(
        accuracy_plan, {"service": None}
    )
    assert accuracy["status"] == "excluded_from_baseline"
    assert accuracy["baseline_key"] is None
    assert accuracy_runner._pending_baseline_captures == []
    assert not (
        accuracy_runner.store.run_root / "aggregate/quality/accuracy.json"
    ).exists()

    performance_plan = build_execution_plan(manifest, "perf").suites[0]
    performance_instance = performance_plan.run_instances[0]
    assert performance_instance.performance_baseline_eligible is False
    assert performance_instance.performance_baseline_exclusion_reason == (
        "run is a planned performance tier candidate"
    )
    performance_runner = SuiteRunner(
        manifest,
        RunContext(
            "planned-performance",
            tmp_path / "artifacts",
            manifest.name,
            "local",
            "perf",
        ),
        baseline_root=tmp_path / "baselines",
        baseline_mode=baseline_mode,
        git_sha="a" * 40,
    )
    performance_case = performance_runner.store.case_dir("perf", "load", 1)
    performance_runner.store.atomic_write_json(
        performance_case / "metrics/performance.json",
        {
            "schema_version": "1.0",
            "statistics": {
                "request_throughput_rps": {"count": 1, "p50": 1.0},
                "output_tokens": {"count": 1, "p50": 8.0},
            },
        },
    )
    performance = performance_runner._evaluate_suite_performance(
        performance_plan, {"service": None}
    )
    assert performance["status"] == "excluded_from_baseline"
    assert performance["baseline_key"] is None
    assert performance["baseline_eligible"] is False
    assert performance_runner._pending_baseline_captures == []
    assert not list((tmp_path / "baselines").glob("**/*.json"))


def test_missing_and_legacy_coverage_fail_closed_for_baselines():
    value = _v11_manifest()
    value.pop("coverage")
    missing = Manifest.model_validate(value)
    instance = build_execution_plan(missing, "quality").suites[0].run_instances[0]
    assert instance.accuracy_baseline_eligible is False
    assert instance.accuracy_baseline_exclusion_reason == (
        "coverage declaration is missing"
    )

    legacy_value = _manifest()
    legacy = Manifest.model_validate(legacy_value)
    legacy_instance = build_execution_plan(legacy, "quality").suites[0].run_instances[0]
    assert legacy_instance.accuracy_baseline_eligible is False
    assert legacy_instance.accuracy_baseline_exclusion_reason == (
        "legacy coverage cannot authorize baseline promotion"
    )
