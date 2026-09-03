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


def test_perf_contract_keeps_warmup_and_latency_token_metrics() -> None:
    manifest = yaml.safe_load((EXAMPLE_ROOT / "ci" / "ci.yaml").read_text())
    suite = next(item for item in manifest["suites"] if item["id"] == "asr_perf")
    run = suite["runs"][0]

    assert '--prewarmup "${QWEN3_ASR_CI_PERF_WARMUP:-4}"' in run["command"]
    assert run["performance"]["warmup"]["minimum_successes"] == 4
    assert set(run["performance"]["metrics"]) == {
        "output_tokens",
        "ttft_ms",
        "tpot_ms",
        "audio_rtf",
    }
