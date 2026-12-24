from pathlib import Path

import yaml


EXAMPLE_ROOT = Path(__file__).resolve().parents[1]


def test_local_ci_bounds_shared_memory_without_cpu_l2() -> None:
    resource = yaml.safe_load((EXAMPLE_ROOT / "resource.yaml").read_text())
    manifest = yaml.safe_load((EXAMPLE_ROOT / "ci" / "ci.yaml").read_text())

    assert "object_store_memory_bytes" not in resource["resources"].get("ray", {})
    memory = resource["resources"]["resource_groups"][0]["memory_manager"]
    assert memory["cpu_capacity_gb"] == 8
    assert memory["global_params_cpu_radio"] == 0.0

    deployment = manifest["deployments"]["local"]
    assert deployment["nodes"][0]["resources"]["shared_memory_gb"] >= 11


def test_perf_contract_keeps_warmup_and_observable_nonstream_metrics() -> None:
    manifest = yaml.safe_load((EXAMPLE_ROOT / "ci" / "ci.yaml").read_text())
    suite = next(item for item in manifest["suites"] if item["id"] == "asr_quality")
    run = suite["runs"][0]

    assert '--prewarmup "${QWEN3_ASR_CI_PERF_WARMUP:-8}"' in run["command"]
    assert run["performance"]["warmup"]["minimum_successes"] == 8
    assert set(run["performance"]["metrics"]) == {
        "output_text_characters",
        "success_rate",
        "audio_rtf",
        "audio_rtf_coverage",
    }
    assert run["id"] == "librispeech_test_clean"
    assert run["output_evidence_metrics"] == {"text": "output_text_characters"}
    assert run["performance"]["missing_baseline"] in {"fail", "record"}
    batch = manifest["execution"]["batch_performance"]
    assert batch["missing_baseline"] == "fail"
    assert "baselines/promoted/performance/" in batch["baseline"]
    assert batch["scope_by_suite_selection"] is True
    assert "baselines/promoted/performance/" in run["performance"]["baseline"]
