"""Black-box contracts for the local remote TP stress runner."""

import json

import pytest

import omni_flow.data_flow.global_params_memory_pool.benchmarks.remote_tp_stress.benchmark as benchmark_module
from omni_flow.data_flow.global_params_memory_pool.benchmarks.remote_tp_stress.benchmark import (
    BENCHMARK_NAME,
    CASE_NAMES,
    FULL_TRANSPORT,
    RUNTIME_TRANSPORT,
    BenchmarkConfig,
    build_parser,
    main,
    run_benchmark,
)


def _small_config(**overrides) -> BenchmarkConfig:
    values = {
        "iterations": 4,
        "concurrency": 2,
        "device": "cpu",
        "transport": RUNTIME_TRANSPORT,
        "cases": CASE_NAMES,
        "staging_bytes": 4 * 64 * 1024,
        "chunk_bytes": 64 * 1024,
        "reserve_timeout_s": 2.0,
        "page_size": 2,
        "head_dim": 2,
    }
    values.update(overrides)
    return BenchmarkConfig(**values)


def test_all_tp_modes_preserve_semantics_and_release_fixed_staging() -> None:
    summary = run_benchmark(_small_config())

    assert summary["schema_version"] == 1
    assert summary["benchmark"] == BENCHMARK_NAME
    assert summary["transport"] == "loopback_staging_copy"
    assert summary["status"] == "passed"
    assert [case["name"] for case in summary["cases"]] == list(CASE_NAMES)
    assert {
        (case["source_tp"], case["target_tp"])
        for case in summary["cases"]
    } == {(1, 1), (1, 2), (2, 1), (2, 2), (2, 4), (4, 2)}
    assert summary["totals"] == {
        **summary["totals"],
        "operations": 4 * len(CASE_NAMES),
        "successes": 4 * len(CASE_NAMES),
        "failures": 0,
        "lease_leaks": 0,
    }
    for case in summary["cases"]:
        assert case["failures"] == 0
        assert case["correctness_checks"] > 0
        assert case["lease_leaks"] == 0
        assert case["zero_pre_admission_physical_resources"] is True
        assert case["admission"] == {
            "submitted": 4,
            "admitted": 4,
            "completed": 4,
            "queued_without_physical_resources": True,
        }
        assert case["peak_staging_leased_chunks"] > 0
        assert case["transferred_bytes"] > 0
        assert case["scheduler"]["queued_before_start"]["states"] == {
            "queued": 4
        }
        assert case["scheduler"]["after_shutdown"]["flights"] == 0
        assert case["scheduler"]["after_shutdown"]["states"] == {}
        assert case["scheduler"]["live_workers_after_shutdown"] == 0
        assert case["staging_after"]["leased_chunks"] == 0
        assert case["staging_after"]["quarantined_chunks"] == 0
        assert case["staging_after"]["free_chunks"] == 4
        assert 1 <= case["max_inflight"] <= 2


def test_full_two_phase_path_executes_planned_placement_and_drains() -> None:
    summary = run_benchmark(_small_config(
        iterations=2,
        transport=FULL_TRANSPORT,
    ))

    assert summary["status"] == "passed"
    assert summary["transport"] == FULL_TRANSPORT
    assert summary["execution_device"] == "cpu"
    expected_placement = {
        "tp1_to_1": "direct",
        "tp1_to_2": "sender",
        "tp2_to_1": "receiver",
        "tp2_reorder": "receiver",
        "tp2_to_4": "sender",
        "tp4_to_2": "receiver",
    }
    for case in summary["cases"]:
        assert case["executed_placement"] == expected_placement[case["name"]]
        assert case["placement_counts"] == {
            expected_placement[case["name"]]: 2,
        }
        assert case["successes"] == 2
        assert case["failures"] == 0
        assert case["lease_leaks"] == 0
        assert case["resource_cleanup"] == {
            "staging_lease_leaks": 0,
            "provider_pin_leaks": 0,
            "provider_slot_balance": 0,
            "admission_leaks": 0,
            "provider_lock_balance": 0,
        }
        assert case["admission"]["registry_after"]["total"] == 0
        assert case["admission"]["logical_queue_violations"] == 0
        assert case["scheduler"]["live_workers_after_shutdown"] == 0
        assert case["staging_after"]["requester"]["leased_chunks"] == 0
        assert case["staging_after"]["provider"]["leased_chunks"] == 0


def test_full_two_phase_rejects_explicit_cuda_instead_of_hiding_cpu() -> None:
    with pytest.raises(ValueError, match="only supports device=cpu"):
        run_benchmark(_small_config(
            device="cuda:0",
            transport=FULL_TRANSPORT,
        ))


def test_selected_cases_and_json_output(tmp_path) -> None:
    output = tmp_path / "remote-tp-summary.json"
    exit_code = main([
        "--iterations", "2",
        "--concurrency", "2",
        "--device", "cpu",
        "--transport", FULL_TRANSPORT,
        "--cases", "tp1_to_2,tp2_to_1,tp1_to_2",
        "--staging-bytes", str(4 * 64 * 1024),
        "--chunk-bytes", str(64 * 1024),
        "--page-size", "2",
        "--head-dim", "2",
        "--output", str(output),
    ])

    assert exit_code == 0
    summary = json.loads(output.read_text(encoding="utf-8"))
    assert summary["status"] == "passed"
    assert summary["transport"] == FULL_TRANSPORT
    assert [case["name"] for case in summary["cases"]] == [
        "tp1_to_2", "tp2_to_1"
    ]
    assert summary["totals"]["operations"] == 4


def test_unknown_case_is_rejected_by_argparse() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["--cases", "tp1_to_2,tp4_to_8"])
    assert exc_info.value.code == 2


def test_staging_capacity_validation_fails_before_allocating() -> None:
    with pytest.raises(ValueError, match="at least one chunk"):
        run_benchmark(_small_config(staging_bytes=1024, chunk_bytes=2048))


def test_main_persists_failed_summary_and_returns_nonzero(
    tmp_path, monkeypatch,
) -> None:
    output = tmp_path / "failed.json"
    failed = {
        "schema_version": 1,
        "benchmark": BENCHMARK_NAME,
        "transport": "loopback_staging_copy",
        "status": "failed",
        "config": {},
        "cases": [{"name": "tp1_to_1", "failures": 1, "lease_leaks": 0}],
        "totals": {
            "operations": 1,
            "successes": 0,
            "failures": 1,
            "lease_leaks": 0,
            "scheduler_leaks": 0,
            "pre_admission_violations": 0,
            "transferred_bytes": 0,
            "elapsed_s": 0.01,
            "throughput_ops_s": 0.0,
            "throughput_bytes_s": 0.0,
        },
    }
    monkeypatch.setattr(benchmark_module, "run_benchmark", lambda _config: failed)

    assert main(["--output", str(output)]) == 1
    assert json.loads(output.read_text(encoding="utf-8")) == failed
