from pathlib import Path

import yaml


ROOT = Path(__file__).parents[1]


def _load_yaml(relative_path: str) -> dict:
    return yaml.safe_load((ROOT / relative_path).read_text(encoding="utf-8"))


def test_local_profile_bounds_shared_memory_without_cpu_l2_kv_mirror():
    resource = _load_yaml("resource.yaml")
    memory_manager = resource["resources"]["resource_groups"][0]["memory_manager"]

    assert "object_store_memory_bytes" not in resource["resources"].get("ray", {})
    assert memory_manager["cpu_capacity_gb"] == 4
    assert memory_manager["global_params_cpu_radio"] == 0.0


def test_ci_preflight_reserves_tmp_plasma_and_runtime_headroom():
    manifest = _load_yaml("ci/ci.yaml")
    node = manifest["deployments"]["local"]["nodes"][0]

    # CI adds another 1 GiB host reserve, so this profile requires 10 GiB free.
    assert node["resources"]["shared_memory_gb"] == 9


def test_decoder_kv_capacity_is_profiled_from_available_memory():
    config = _load_yaml("config.yaml")
    backend = config["decoder"]["backend_params"]
    assert "max_total_tokens" not in backend
    assert backend["mem_fraction_static"] == 0.72


def test_perf_contract_keeps_warmup_and_structured_asr_metrics():
    manifest = _load_yaml("ci/ci.yaml")
    suite = next(item for item in manifest["suites"] if item["id"] == "asr_quality")
    run = suite["runs"][0]
    performance = run["performance"]

    assert '--prewarmup "${WHISPER_ASR_CI_PERF_WARMUP:-8}"' in run["command"]
    assert performance["warmup"]["minimum_successes"] == 8
    assert {
        "output_text_characters",
        "success_rate",
        "audio_rtf_coverage",
        "audio_rtf",
    } <= performance["metrics"].keys()
    assert {
        "request_throughput_rps",
        "request_duration_ms",
    } <= performance["field_map"].keys()


def test_accuracy_declares_fixed16_c8_librispeech_contract():
    manifest = _load_yaml("ci/ci.yaml")
    suite = next(item for item in manifest["suites"] if item["id"] == "asr_quality")
    command = suite["runs"][0]["command"]

    # This is a configuration contract only: Whisper end-to-end baseline
    # generation stays deferred until its known performance issue is fixed.
    assert 'WHISPER_ASR_CI_LIBRISPEECH_LIMIT:-16' in command
    assert "--concurrency 8" in command
