"""Black-box contracts for the local three-lane transfer stress runner."""

from __future__ import annotations

import json

import pytest

from omni_flow.data_flow.global_params_memory_pool.benchmarks.global_params_transfer_stress import (
    benchmark,
)


def _config(**overrides) -> benchmark.BenchmarkConfig:
    values = {
        "iterations_per_lane": 6,
        "workers_per_lane": 1,
        "page_bytes": 4096,
        "copy_delay_ms": 0.1,
        "offload_batch_window_ms": 1.0,
        "upload_batch_window_ms": 2.0,
        "remote_copy_batch_window_ms": 3.0,
        "offload_timeout_s": 0.02,
        "run_remote_tp": False,
        "remote_tp_iterations": 2,
        "remote_tp_concurrency": 2,
        "device": "cpu",
        "staging_bytes": 4 * 64 * 1024,
        "staging_chunk_bytes": 64 * 1024,
    }
    values.update(overrides)
    return benchmark.BenchmarkConfig(**values)


def test_three_lanes_overlap_honor_fixed_waves_and_drain() -> None:
    summary = benchmark.run_benchmark(_config())

    assert summary["status"] == "passed"
    assert summary["transport"] == "local_synthetic_copy_no_rdma"
    assert summary["environment"] == {"local_only": True, "real_rdma": False}
    assert summary["invariants"] == {
        "three_lane_overlap": True,
        "fixed_wave_alignment": True,
        "deadline_probes": True,
        "all_primary_operations_completed": True,
        "transport_disclosure": "local_synthetic_copy_no_rdma",
    }
    assert set(summary["lanes"]) == {
        "offload", "upload", "remote_copy_to",
    }
    assert summary["lanes"]["offload"]["reasons"] == {
        "request": 3, "watermark": 3,
    }
    assert summary["lanes"]["upload"]["reasons"] == {
        "demand": 3, "preload": 3,
    }
    for lane in summary["lanes"].values():
        assert (lane["submitted"], lane["admitted"], lane["completed"]) == (
            6, 6, 6,
        )
        assert lane["failed"] == lane["expired"] == 0
        assert lane["max_inflight"] == 1
        assert lane["fixed_wave"]["all_ready_at_aligned"] is True
        assert lane["fixed_wave"]["wave_count"] >= 1

    probes = summary["deadline_probes"]
    assert probes["queued_before_admission"] == {
        "waiter_expired": True,
        "copy_launched": False,
    }
    assert probes["running_copy"] == {
        "waiter_expired": True,
        "drained_and_fenced": True,
        "completed_after_deadline": True,
    }
    assert summary["cleanup"] == {
        "passed": True,
        "accepting": False,
        "flights": 0,
        "states": {},
        "running": 0,
        "alive_workers": 0,
        "physical_lease_check": "not_applicable_synthetic_primary",
    }


def test_remote_tp_subbenchmark_reports_loopback_not_rdma() -> None:
    summary = benchmark.run_benchmark(_config(
        iterations_per_lane=2,
        run_remote_tp=True,
        tp_modes=("1:2", "4:2"),
    ))

    assert summary["status"] == "passed"
    remote = summary["remote_tp"]
    assert remote["status"] == "passed"
    assert remote["transport"] == "full_two_phase_loopback"
    assert remote["execution_device"] == "cpu"
    assert [case["name"] for case in remote["cases"]] == [
        "tp1_to_2", "tp4_to_2",
    ]
    assert [case["executed_placement"] for case in remote["cases"]] == [
        "sender", "receiver",
    ]
    assert remote["totals"]["failures"] == 0
    assert remote["totals"]["lease_leaks"] == 0
    assert remote["totals"]["scheduler_leaks"] == 0


def test_main_returns_nonzero_and_persists_remote_failure(
    monkeypatch,
    tmp_path,
) -> None:
    monkeypatch.setattr(
        benchmark,
        "run_remote_tp_benchmark",
        lambda _config: {
            "status": "failed",
            "transport": "loopback_staging_copy",
            "cases": [],
            "totals": {"failures": 1, "lease_leaks": 0},
        },
    )
    output = tmp_path / "failed.json"
    exit_code = benchmark.main([
        "--iterations-per-lane", "2",
        "--workers-per-lane", "1",
        "--copy-delay-ms", "0",
        "--offload-timeout-s", "0.01",
        "--remote-tp-iterations", "1",
        "--remote-tp-concurrency", "1",
        "--device", "cpu",
        "--staging-bytes", str(4 * 64 * 1024),
        "--staging-chunk-bytes", str(64 * 1024),
        "--tp-modes", "1:2",
        "--output", str(output),
    ])

    assert exit_code == 1
    persisted = json.loads(output.read_text(encoding="utf-8"))
    assert persisted["status"] == "failed"
    assert persisted["remote_tp"]["status"] == "failed"
    # The primary scheduler must still be drained on a downstream TP failure.
    assert persisted["cleanup"]["passed"] is True


def test_cleanup_failure_is_a_hard_failure(monkeypatch) -> None:
    original = benchmark._scheduler_cleanup

    def failed_cleanup(scheduler):
        result = original(scheduler)
        result["passed"] = False
        result["alive_workers"] = 1
        return result

    monkeypatch.setattr(benchmark, "_scheduler_cleanup", failed_cleanup)
    summary = benchmark.run_benchmark(_config(iterations_per_lane=2))

    assert summary["status"] == "failed"
    assert summary["cleanup"]["alive_workers"] == 1


def test_unknown_tp_mode_is_rejected() -> None:
    parser = benchmark.build_parser()
    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["--tp-modes", "1:2,8:16"])
    assert exc_info.value.code == 2
