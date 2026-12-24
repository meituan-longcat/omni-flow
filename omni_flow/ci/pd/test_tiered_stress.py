from pathlib import Path

from omni_flow.ci.pd.tiered_stress import (
    build_parser,
    canary_passed,
    evaluate_gates,
    extract_delta_text,
    make_text_block,
    offload_probe_passed,
    scan_anomalies_text,
    scan_diagnostics_text,
)


def test_make_text_block_and_extract_delta_text():
    block = make_text_block("probe", 120)
    assert len(block.split()) >= 120
    assert "[probe-0]" in block
    assert extract_delta_text("hello") == "hello"
    assert extract_delta_text([{"text": "ab"}, {"text": "cd"}, None]) == "abcd"
    assert extract_delta_text(None) == ""


def test_canary_and_offload_probe_matchers():
    ref = {"short_arith": "42", "long_needle": "74291", "multiturn": "ORBITAL-99"}
    assert canary_passed(ref, {"short_arith": "The answer is 42.", "long_needle": "74291", "multiturn": "ORBITAL-99"})
    assert not canary_passed(ref, {"short_arith": "41", "long_needle": "74291", "multiturn": "ORBITAL-99"})
    assert offload_probe_passed("310000", "620000", "310000,620000")
    assert not offload_probe_passed("310000", "620000", "310000,999999")


def test_scan_diagnostics_and_anomalies():
    log_text = "\n".join(
        [
            'INFO [TRANSFER-DIAG] {"event":"offload_wave","elapsed_ms":12.5}',
            'INFO [TRANSFER-DIAG] {"event":"offload_wave","elapsed_ms":25.0}',
            "INFO ttft.v2.preload.staged_wave elapsed_ms=3.2",
            "INFO ttft.v2.preload.staged_adopt elapsed_ms=1.1",
            "[INFO] sglang.srt.utils.common - Fixing v5 tokenizer component mismatch for DeepSeek-V2-Lite-Chat",
            "WARN normal message",
            "ERROR Quarantined slot detected",
            "ERROR checksum mismatch in block 7",
        ]
    )
    diag = scan_diagnostics_text(log_text)
    assert diag["offload_wave"]["count"] == 2
    assert diag["offload_wave"]["max_ms"] == 25.0
    assert diag["ttft.v2.preload.staged_wave"]["count"] == 1
    assert diag["ttft.v2.preload.staged_adopt"]["count"] == 1
    anomalies = scan_anomalies_text(log_text)
    assert len(anomalies) == 2
    assert "Quarantined" in anomalies[0]
    assert "checksum mismatch" in anomalies[1]


def test_evaluate_gates_passes_and_fails_closed():
    healthy = {
        "ok_total": 120,
        "err_total": 0,
        "all_canaries_passed": True,
        "all_offload_probes_passed": True,
        "max_stall_s": 4.2,
        "redis_final": {"raw_eval_calls": 0},
        "mm_local_final": [{"ready": True, "quarantined_pages": 0, "quarantined_bytes": 0}],
        "mm_remote_final": [{"ready": True, "quarantined_pages": 0, "quarantined_bytes": 0}],
        "ssd_local_final": {"files": 2, "mib": 512.0},
        "ssd_remote_final": {"files": 1, "mib": 256.0},
        "ssd_peak_mib": 768.0,
        "log_diagnostics_local": {"ttft.v2.preload.staged_wave": {"count": 10}},
        "log_diagnostics_remote": {"ttft.v2.preload.staged_adopt": {"count": 10}},
        "log_anomalies_local": [],
        "log_anomalies_remote": [],
    }
    ok, failures = evaluate_gates(
        healthy,
        require_zero_raw_eval=True,
        max_stall_limit_s=30.0,
        require_ssd_activity=True,
        require_layerwise_activity=True,
    )
    assert ok is True
    assert failures == []

    broken = dict(healthy)
    broken["err_total"] = 2
    broken["all_offload_probes_passed"] = False
    broken["redis_final"] = {"raw_eval_calls": 3}
    broken["mm_local_final"] = [{"ready": True, "quarantined_pages": 1, "quarantined_bytes": 0}]
    broken["ssd_local_final"] = {"files": 0, "mib": 0.0}
    broken["ssd_remote_final"] = {"files": 0, "mib": 0.0}
    broken["ssd_peak_mib"] = 0.0
    broken["log_diagnostics_local"] = {}
    broken["log_diagnostics_remote"] = {}
    broken["log_anomalies_local"] = ["L10: PANIC"]
    ok_broken, broken_failures = evaluate_gates(
        broken,
        require_zero_raw_eval=True,
        max_stall_limit_s=3.0,
        require_ssd_activity=True,
        require_layerwise_activity=True,
    )
    assert ok_broken is False
    assert len(broken_failures) >= 7


def test_build_parser_defaults():
    args = build_parser().parse_args(
        ["--tag", "t1", "--model", "m1", "--output", "/tmp/report.json"]
    )
    assert args.tag == "t1"
    assert args.model == "m1"
    assert args.duration_s == 300
    assert args.offload_probes == 6


def test_run_dist_tiered_stress_shares_service_version_and_polls_ready():
    script = (Path(__file__).resolve().parent / "run_dist_tiered_stress.sh").read_text(encoding="utf-8")
    assert script.count("--service-version 1") >= 2
    assert "/ready" in script
    assert "/health" not in script
