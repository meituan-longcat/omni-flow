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


def test_decoder_token_budget_covers_the_default_perf_concurrency():
    config = _load_yaml("config.yaml")
    backend = config["decoder"]["backend_params"]

    encoder_tokens = 1500
    decoder_prefix_tokens = 4
    default_concurrency = 8
    per_request_tokens = (
        encoder_tokens + decoder_prefix_tokens + backend["default_max_new_tokens"]
    )
    assert backend["max_total_tokens"] >= default_concurrency * per_request_tokens


def test_perf_contract_keeps_warmup_and_structured_asr_metrics():
    manifest = _load_yaml("ci/ci.yaml")
    suite = next(item for item in manifest["suites"] if item["id"] == "asr_perf")
    run = suite["runs"][0]
    performance = run["performance"]

    assert '--warmup "${WHISPER_ASR_CI_PERF_WARMUP:-4}"' in run["command"]
    assert performance["warmup"]["minimum_successes"] == 4
    assert {
        "output_tokens",
        "ttft_ms",
        "tpot_ms",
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
