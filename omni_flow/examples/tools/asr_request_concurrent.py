#!/usr/bin/env python3
"""Concurrent smoke/load client for OpenAI Audio Transcriptions endpoints."""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from urllib.parse import unquote, urlparse


try:
    from omni_flow.utils.audio_metadata import (
        WavMetadataError,
        wav_duration_seconds,
    )
except ModuleNotFoundError:
    # Manifests intentionally execute this file by path.  Preserve that public
    # entry point without requiring callers to preconfigure PYTHONPATH.
    repository_root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(repository_root))
    from omni_flow.utils.audio_metadata import (
        WavMetadataError,
        wav_duration_seconds,
    )



def normalize_audio_url(value: str) -> str:
    if value.startswith(("file://", "http://", "https://", "data:")):
        return value
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"audio file not found: {path}")
    return path.as_uri()


def audio_duration_seconds(value: str) -> float | None:
    parsed = urlparse(value)
    if parsed.scheme not in {"", "file"}:
        return None
    path = Path(unquote(parsed.path) if parsed.scheme == "file" else value).expanduser()
    try:
        return wav_duration_seconds(path)
    except (OSError, WavMetadataError):
        return None



def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low, high = math.floor(position), math.ceil(position)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def metric_summary(results: list[dict], name: str) -> dict | None:
    values = [
        float(result[name]) for result in results
        if isinstance(result.get(name), (int, float))
        and not isinstance(result.get(name), bool)
    ]
    if not values:
        return None
    return {
        "count": len(values), "mean": sum(values) / len(values),
        "min": min(values), "max": max(values),
        "p50": percentile(values, 0.50),
        "p95": percentile(values, 0.95),
        "p99": percentile(values, 0.99),
    }


def atomic_write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def run(args, *, directory=None):
    """Prepare once, send the complete load with Rust, then analyze arrivals."""
    from omni_flow.utils.client import batch as native_client
    from omni_flow.ci.benchmark.audio_native import asr_spec, asr_result
    audio_url = normalize_audio_url(args.audio)
    duration_s = audio_duration_seconds(audio_url)
    model = args.model or native_client.discover_model(args.url)
    specification = asr_spec(args, audio_url, model)
    directory = Path(directory) if directory else (
        args.output.with_suffix(".native") if args.output else Path(tempfile.mkdtemp(prefix="omni-asr-native-")))
    directory = native_client.invocation_directory(directory)
    raw = native_client.run_batch([specification for _ in range(args.requests)], [],
        concurrency=args.concurrency, warmup_concurrency=1, timeout_s=args.timeout, directory=directory)
    results = []
    for row in raw["requests"]:
        value = asr_result(row, stream=args.stream)
        results.append(dict(passed=value["ok"], transcript=value["prediction"],
            **{key: value[key] for key in ("e2e_ms", "ttft_ms", "tpot_ms", "output_tokens")},
            audio_duration_s=duration_s, rtf=value["e2e_ms"]/1000/duration_s if duration_s else None,
            error=value["error"] or None))
    success_count = sum(bool(item["passed"]) for item in results)
    summaries = {name: summary for name in ("e2e_ms", "ttft_ms", "tpot_ms", "output_tokens", "rtf")
                 if (summary := metric_summary(results, name)) is not None}
    elapsed = native_client.measured_wall_s(raw)
    report = dict(contract_version=1, passed=raw["passed"] and success_count == args.requests,
        requests=args.requests, concurrency=args.concurrency, success_count=success_count,
        failure_count=args.requests-success_count, elapsed_s=elapsed,
        request_throughput_rps=success_count/elapsed if elapsed else 0.0,
        statistics=summaries, metrics={name: summary["p50"] for name,summary in summaries.items()},
        results=results, timing_identity=native_client.TIMING_IDENTITY,
        timing_boundaries=native_client.TIMING_BOUNDARIES, native_events_file=raw["raw_events_file"])
    if args.output:
        atomic_write_json(args.output, report)
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8181/v1/audio/transcriptions")
    parser.add_argument("--model")
    parser.add_argument("--audio", required=True, help="local path or file:// URL")
    parser.add_argument("--language", default="en")
    parser.add_argument("--requests", type=int, default=32)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stream", action="store_true", help="Measure first output and token timing through OpenAI Chat SSE")
    args = parser.parse_args(argv)
    if args.requests < 1 or args.concurrency < 1:
        parser.error("requests and concurrency must be positive")
    return args


def main():
    args = parse_args()
    report = run(args)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    if not report["passed"]:
        raise SystemExit(f"{report['failure_count']} request(s) failed")


def prepare_native(options, requests, warmup, *, directory):
    from omni_flow.ci.benchmark.audio_native import prepare_asr
    return prepare_asr(options, requests, warmup, directory=directory, parser=parse_args)


if __name__ == "__main__":
    main()
