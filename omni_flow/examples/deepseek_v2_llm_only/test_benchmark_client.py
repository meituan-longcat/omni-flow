from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


MODULE_PATH = Path(__file__).with_name("benchmark_client.py")
SPEC = importlib.util.spec_from_file_location("deepseek_ci_bench_client", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
bench = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = bench
SPEC.loader.exec_module(bench)


def test_summary_reports_real_tail_latency_and_output_token_count():
    results = [
        bench.ReqResult(
            idx=index,
            ok=True,
            status=200,
            ttft_ms=float(value),
            tpot_ms=float(value) / 10,
            e2e_ms=float(value) * 2,
            n_tokens=10 + index,
            output_events=10 + index,
            output="ok",
        )
        for index, value in enumerate((10, 20, 30, 40, 100))
    ]
    summary = bench.summarize(
        results,
        warmup=0,
        wall_ms=1000,
        backend="omniflow",
        concurrency=2,
        num_requests=len(results),
        max_new_tokens=128,
    )
    assert summary["ttft_ms"]["p99"] > summary["ttft_ms"]["p95"]
    assert summary["tpot_ms"]["p99"] > summary["tpot_ms"]["p95"]
    assert summary["output_tokens"]["p50"] == 12
    assert summary["total_output_tokens"] == 60


def test_explicit_warmup_is_excluded_and_failure_blocks_measurement():
    measured = [
        bench.ReqResult(
            idx=1, ok=True, status=200, ttft_ms=10, tpot_ms=2,
            e2e_ms=30, n_tokens=8, output_events=8,
        )
    ]
    failed_warmup = [
        bench.ReqResult(idx=-1, ok=False, status=500, error="warming failed")
    ]
    summary = bench.summarize(
        measured,
        warmup=0,
        wall_ms=100,
        backend="omniflow",
        concurrency=1,
        num_requests=1,
        max_new_tokens=32,
        warmup_results=failed_warmup,
        prewarmup_results=[],
    )
    assert summary["passed"] is False
    assert summary["warmup"]["failure_count"] == 1
    assert summary["ttft_ms"]["p50"] == 10
    assert summary["throughput_req_per_s"] == 10


def test_one_token_measurement_cannot_publish_zero_tpot():
    summary = bench.summarize(
        [bench.ReqResult(
            idx=0, ok=True, status=200, ttft_ms=10, tpot_ms=None,
            e2e_ms=20, n_tokens=1, output_events=1, output="x",
        )],
        warmup=0,
        wall_ms=100,
        backend="omniflow",
        concurrency=1,
        num_requests=1,
        max_new_tokens=32,
        warmup_results=[],
        prewarmup_results=[],
    )
    assert summary["passed"] is False
    assert summary["tpot_ms"]["count"] == 0
    assert summary["tpot_ms"]["p50"] is None
    assert summary["tpot_observed_count"] == 0
    assert summary["tpot_missing_count"] == 1


def test_zero_tpot_is_excluded_and_fails_sample_coverage():
    summary = bench.summarize(
        [bench.ReqResult(
            idx=0, ok=True, status=200, ttft_ms=10, tpot_ms=0.0,
            e2e_ms=20, n_tokens=2, output_events=2, output="ok",
        )],
        warmup=0,
        wall_ms=100,
        backend="omniflow",
        concurrency=1,
        num_requests=1,
        max_new_tokens=32,
        warmup_results=[],
        prewarmup_results=[],
    )

    assert summary["passed"] is False
    assert summary["tpot_ms"]["count"] == 0
    assert summary["tpot_ms"]["p50"] is None
    assert summary["tpot_missing_count"] == 1


def _install_stream(monkeypatch, frames, times):
    def stream(_url, _payload, _timeout):
        for frame in frames:
            yield 200, frame

    clock = iter(times)
    monkeypatch.setattr(bench, "_post_stream", stream)
    monkeypatch.setattr(bench, "_now_ms", lambda: next(clock))


def _run_omniflow():
    return bench.run_omniflow(
        "http://127.0.0.1:8181/request",
        idx=7,
        prompt="hello",
        max_new_tokens=8,
        timeout=1.0,
    )


def test_omniflow_malformed_ndjson_fails_without_consuming_more(monkeypatch):
    def stream(_url, _payload, _timeout):
        yield 200, b"not-json\n"
        raise AssertionError("client consumed a frame after malformed NDJSON")

    monkeypatch.setattr(bench, "_post_stream", stream)
    monkeypatch.setattr(bench, "_now_ms", lambda: 0.0)

    result = _run_omniflow()

    assert result.ok is False
    assert "invalid NDJSON event" in result.error


def test_omniflow_requires_exactly_one_terminal_finish(monkeypatch):
    _install_stream(
        monkeypatch,
        [
            b'{"kind":"wait","data":{"output_text":"a","output_tokens":[1]}}\n',
            b'{"kind":"wait","data":{"output_text":"b","output_tokens":[2]}}\n',
        ],
        [0.0, 10.0, 30.0, 40.0],
    )

    result = _run_omniflow()

    assert result.ok is False
    assert "exactly one terminal finish" in result.error


def test_omniflow_finish_must_be_last_frame(monkeypatch):
    _install_stream(
        monkeypatch,
        [
            b'{"kind":"wait","data":{"output_text":"a","output_tokens":[1]}}\n',
            b'{"kind":"wait","data":{"output_text":"b","output_tokens":[2]}}\n',
            b'{"kind":"finish","data":{"full_output_text":"ab"}}\n',
            b'{"kind":"wait","data":{"output_text":"late","output_tokens":[3]}}\n',
        ],
        [0.0, 10.0, 30.0],
    )

    result = _run_omniflow()

    assert result.ok is False
    assert "finish must be the last" in result.error


def test_omniflow_empty_wait_frames_do_not_count_as_output(monkeypatch):
    _install_stream(
        monkeypatch,
        [
            b'{"kind":"wait","data":{"output_text":"","output_tokens":[]}}\n',
            b'{"kind":"wait","data":{"output_text":"real","output_tokens":[1]}}\n',
            b'{"kind":"finish","data":{"full_output_text":"real"}}\n',
        ],
        [0.0, 10.0, 20.0],
    )

    result = _run_omniflow()

    assert result.ok is False
    assert result.output_events == 1
    assert result.n_tokens == 1
    assert "events=1, tokens=1" in result.error


def test_omniflow_two_nonempty_events_publish_positive_tpot(monkeypatch):
    _install_stream(
        monkeypatch,
        [
            b'{"kind":"wait","data":{"output_text":"a","output_tokens":[1]}}\n',
            b'{"kind":"wait","data":{}}\n',
            b'{"kind":"wait","data":{"output_text":"b","output_tokens":[2]}}\n',
            b'{"kind":"finish","data":{"full_output_text":"ab"}}\n',
            b"\n",
        ],
        [0.0, 10.0, 30.0, 40.0],
    )

    result = _run_omniflow()

    assert result.ok is True
    assert result.output == "ab"
    assert result.output_events == 2
    assert result.n_tokens == 2
    assert result.tpot_ms == pytest.approx(20.0)


def test_omniflow_batched_first_event_uses_the_decode_window(monkeypatch):
    _install_stream(
        monkeypatch,
        [
            b'{"kind":"wait","data":{"output_text":"ab","output_tokens":[1,2]}}\n',
            b'{"kind":"wait","data":{"output_text":"cde","output_tokens":[3,4,5]}}\n',
            b'{"kind":"finish","data":{"full_output_text":"abcde","full_output_tokens":[1,2,3,4,5]}}\n',
        ],
        [0.0, 10.0, 70.0, 80.0],
    )

    result = _run_omniflow()

    assert result.ok is True
    assert result.n_tokens == 5
    assert result.output_events == 2
    assert result.tpot_ms == pytest.approx(20.0)
    assert result.output_throughput_tokens_s == pytest.approx(50.0)


def test_omniflow_zero_output_interval_cannot_publish_tpot(monkeypatch):
    _install_stream(
        monkeypatch,
        [
            b'{"kind":"wait","data":{"output_text":"a","output_tokens":[1]}}\n',
            b'{"kind":"wait","data":{"output_text":"b","output_tokens":[2]}}\n',
            b'{"kind":"finish","data":{"full_output_text":"ab"}}\n',
        ],
        [0.0, 10.0, 10.0, 20.0],
    )

    result = _run_omniflow()

    assert result.ok is False
    assert result.tpot_ms is None
    assert "positive output interval" in result.error


def test_sglang_completion_token_count_cannot_replace_output_events(monkeypatch):
    _install_stream(
        monkeypatch,
        [
            b'data: {"text":"whole answer","meta_info":{"completion_tokens":10}}\n',
            b'data: {"text":"whole answer","meta_info":{"completion_tokens":10,"finish_reason":"stop"}}\n',
        ],
        [0.0, 10.0, 20.0],
    )

    result = bench.run_sglang(
        "http://127.0.0.1:8188/generate",
        idx=1,
        prompt="hello",
        max_new_tokens=16,
        timeout=1.0,
    )

    assert result.ok is False
    assert result.output_events == 1
    assert result.n_tokens == 10
    assert "events=1, tokens=10" in result.error


def test_sglang_cumulative_token_counts_preserve_batched_first_event(monkeypatch):
    _install_stream(
        monkeypatch,
        [
            b'data: {"text":"ab","meta_info":{"completion_tokens":2}}\n',
            b'data: {"text":"abcde","meta_info":{"completion_tokens":5}}\n',
            b'data: {"text":"abcde","meta_info":{"completion_tokens":5,"finish_reason":"stop"}}\n',
        ],
        [0.0, 10.0, 70.0, 80.0],
    )

    result = bench.run_sglang(
        "http://127.0.0.1:8188/generate",
        idx=1,
        prompt="hello",
        max_new_tokens=16,
        timeout=1.0,
    )

    assert result.ok is True
    assert result.n_tokens == 5
    assert result.output_events == 2
    assert result.tpot_ms == pytest.approx(20.0)
    assert result.output_throughput_tokens_s == pytest.approx(50.0)
