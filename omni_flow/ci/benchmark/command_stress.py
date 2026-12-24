#!/usr/bin/env python3
"""Prepare immutable example inputs, execute one Rust batch, and score offline.

The required ``--prepare`` mode selects the offline input adapter
outside the measured window. The shared Rust client owns all request IO,
concurrency, deadlines, cancellation and clocks. Python retains input adaptation,
raw-event decoding and canonical report statistics.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import sys
from pathlib import Path
from typing import Any

try:
    from omni_flow.compute_flow.entry.stream_protocol import (
        FRAME_KINDS,
        TimedTokenAccumulator,
        canonical_output_token_ids,
    )
except ModuleNotFoundError:
    repository_root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(repository_root))
    from omni_flow.compute_flow.entry.stream_protocol import (  # type: ignore[no-redef]
        FRAME_KINDS,
        TimedTokenAccumulator,
        canonical_output_token_ids,
    )



ENVIRONMENT_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
PLACEHOLDERS = ("request_id", "request_dir", "phase")
OMNI_FLOW_FRAME_KINDS = FRAME_KINDS


class StressConfigurationError(ValueError):
    """Invalid CLI input that must fail before any subprocess is started."""




def percentile(values: list[float], fraction: float) -> float:
    if not values:
        raise ValueError("latency samples cannot be empty")
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def latency_summary(values: list[float]) -> dict[str, float | int]:
    if not values:
        return {
            "count": 0,
            "mean": 0.0,
            "min": 0.0,
            "max": 0.0,
            "p50": 0.0,
            "p95": 0.0,
            "p99": 0.0,
        }
    return {
        "count": len(values),
        "mean": statistics.fmean(values),
        "min": min(values),
        "max": max(values),
        "p50": percentile(values, 0.50),
        "p95": percentile(values, 0.95),
        "p99": percentile(values, 0.99),
    }


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        )
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)




def parse_environment(values: list[str]) -> dict[str, str]:
    environment: dict[str, str] = {}
    for value in values:
        name, separator, content = value.partition("=")
        if not separator or not ENVIRONMENT_NAME.fullmatch(name):
            raise StressConfigurationError(
                f"--env must be NAME=VALUE with a valid environment name: {value!r}"
            )
        environment[name] = content
    return environment


def warmup_command(command: list[str], values: list[str]) -> list[str]:
    """Apply explicit warmup-only argv/assignment overrides.

    ``steps=8`` rewrites ``--steps 50``, ``--steps=50`` or ``STEPS=50`` in
    the wrapped command. This lets diffusion workloads use one cheap warmup
    request while preserving the reviewed step count for measured accuracy
    and performance requests.
    """

    overrides: dict[str, str] = {}
    for value in values:
        name, separator, replacement = value.partition("=")
        normalized = name.lstrip("-").casefold()
        if not separator or not normalized or not replacement:
            raise StressConfigurationError(
                "--warmup-override must be NAME=VALUE: " + repr(value)
            )
        overrides[normalized] = replacement
    if not overrides:
        return list(command)

    result = list(command)
    matched: set[str] = set()
    for index, token in enumerate(result):
        if token.startswith("--"):
            option, separator, _current = token.partition("=")
            name = option.lstrip("-").casefold()
            if name not in overrides:
                continue
            matched.add(name)
            if separator:
                result[index] = f"{option}={overrides[name]}"
            elif index + 1 < len(result):
                result[index + 1] = overrides[name]
            else:
                raise StressConfigurationError(
                    f"warmup option {option!r} has no value"
                )
            continue
        name, separator, _current = token.partition("=")
        normalized = name.casefold()
        if separator and normalized in overrides:
            result[index] = f"{name}={overrides[normalized]}"
            matched.add(normalized)
    missing = sorted(set(overrides) - matched)
    if missing:
        raise StressConfigurationError(
            "warmup override did not match wrapped command: " + ", ".join(missing)
        )
    return result


def normalize_command(command: list[str]) -> list[str]:
    values = list(command)
    if values and values[0] == "--":
        values.pop(0)
    if not values:
        raise StressConfigurationError("a command is required after `--`")
    if not values[0].strip():
        raise StressConfigurationError("the command executable cannot be empty")
    return values


def validate_protocol_stdout(
    stdout: str,
    *,
    required: bool,
    received_at_ms: list[float] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Validate recognized OmniFlow NDJSON frames in one client stdout.

    Ordinary text and JSON summaries remain valid in automatic mode.  Explicit
    ``--protocol ndjson`` requires every non-empty stdout line to be one
    recognized frame.  Client diagnostics must use stderr so malformed and
    unknown frames cannot be silently removed from the measured stream.
    """

    frames: list[dict[str, Any]] = []
    errors: list[str] = []
    for line_number, line in enumerate(stdout.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            value = json.loads(stripped)
        except json.JSONDecodeError as error:
            if required:
                errors.append(
                    f"invalid NDJSON at stdout line {line_number}: {error}"
                )
            continue
        if not isinstance(value, dict):
            if required:
                errors.append(
                    f"NDJSON stdout line {line_number} must be an object"
                )
            continue
        if value.get("kind") not in OMNI_FLOW_FRAME_KINDS:
            if required:
                errors.append(
                    f"unknown frame kind at stdout line {line_number}: "
                    f"{value.get('kind')!r}"
                )
            continue
        frames.append({
            "index": len(frames),
            "line_number": line_number,
            "kind": value["kind"],
            "data": value.get("data"),
            "received_at_ms": (
                received_at_ms[line_number - 1]
                if received_at_ms is not None
                and line_number <= len(received_at_ms)
                else None
            ),
        })

    if not frames:
        if required:
            errors.append("command produced no OmniFlow NDJSON frames")
        return ({
            "mode": "ndjson" if required else "auto",
            "applicable": False,
            "passed": not errors,
            "frame_count": 0,
            "frames": [],
        }, errors)

    error_frames = [frame for frame in frames if frame["kind"] == "error"]
    if error_frames:
        errors.append(
            f"stream contains error frame: {error_frames[0]['data']}"
        )
    malformed = [
        frame for frame in frames
        if frame["kind"] in {"ack", "wait", "finish"}
        and not isinstance(frame.get("data"), dict)
    ]
    if malformed:
        errors.append(f"{malformed[0]['kind']} frame data must be an object")
    finish_indexes = [
        int(frame["index"]) for frame in frames if frame["kind"] == "finish"
    ]
    if len(finish_indexes) != 1:
        errors.append(
            f"expected exactly one finish frame, got {len(finish_indexes)}"
        )
    elif finish_indexes[0] != len(frames) - 1:
        errors.append("finish frame must terminate the stream")
    return ({
        "mode": "ndjson" if required else "auto",
        "applicable": True,
        "passed": not errors,
        "frame_count": len(frames),
        "frames": frames,
    }, errors)


def protocol_performance(
    validation: dict[str, Any], duration_ms: float,
) -> dict[str, float | int]:
    """Derive client-observed token timing from timestamped NDJSON frames."""

    if not validation.get("applicable") or not validation.get("passed"):
        return {}
    frames = validation.get("frames", [])
    from omni_flow.utils.client.tokens import TokenCounter
    token_timing = TimedTokenAccumulator()
    counter = TokenCounter()
    complete_timing = True
    first_output_ms = None
    for frame in frames:
        data = frame.get("data") or {}
        if frame.get("kind") == "finish":
            counter.observe(data, has_output=False, terminal=True)
        if frame.get("kind") != "wait":
            continue
        received_at_ms = frame.get("received_at_ms")
        if not isinstance(received_at_ms, (int, float)):
            continue
        has_output = bool(data.get("output_text") or data.get("reasoning_content") or data.get("output_tokens"))
        delta_count = counter.observe(data, has_output=has_output)
        if has_output:
            if first_output_ms is None:
                first_output_ms = float(received_at_ms)
            if delta_count is None:
                complete_timing = False
        # A nonterminal usage-only frame can report a newly emitted EOS token.
        # Its arrival is measured; terminal aggregate counts remain untimed.
        if delta_count is not None:
            token_timing.record(delta_count, float(received_at_ms) / 1000.0)

    canonical_tokens = canonical_output_token_ids(frames)
    token_count = len(canonical_tokens) if canonical_tokens else counter.total
    result: dict[str, float | int] = {}
    if first_output_ms is not None:
        ttft_ms = first_output_ms
        result["ttft_ms"] = ttft_ms
    else:
        finish = next(
            (frame for frame in reversed(frames) if frame.get("kind") == "finish"),
            None,
        )
        finish_received_at_ms = (
            finish.get("received_at_ms") if isinstance(finish, dict) else None
        )
        ttft_ms = (
            float(finish_received_at_ms)
            if token_count and isinstance(finish_received_at_ms, (int, float))
            else duration_ms
        )
        if token_count:
            result["ttft_ms"] = ttft_ms
    if token_count is None or token_count <= 0:
        return result
    result["output_tokens"] = token_count
    if complete_timing and token_count == token_timing.total and token_timing.tpot_ms is not None:
        result["tpot_ms"] = token_timing.tpot_ms
    if complete_timing and token_count == token_timing.total and token_timing.decode_throughput_tokens_s is not None:
        result["output_throughput_tokens_s"] = (
            token_timing.decode_throughput_tokens_s
        )
    return result


def parse_metric_fields(values: list[str]) -> dict[str, str]:
    fields: dict[str, str] = {}
    for value in values:
        name, separator, path = value.partition("=")
        if (
            not separator
            or not ENVIRONMENT_NAME.fullmatch(name)
            or not path.strip()
        ):
            raise StressConfigurationError(
                f"--metric must be NAME=JSON.PATH: {value!r}"
            )
        if name in fields:
            raise StressConfigurationError(f"duplicate --metric name: {name}")
        fields[name] = path
    return fields


def parse_json_contains(values: list[str]) -> list[tuple[str, str]]:
    expectations: list[tuple[str, str]] = []
    for value in values:
        path, separator, expected = value.partition("=")
        if not separator or not path.strip() or not expected.strip():
            raise StressConfigurationError(
                "--expect-json-field-contains must be JSON.PATH=TEXT: "
                f"{value!r}"
            )
        expectations.append((path.strip(), expected.strip()))
    return expectations


def nested_value(value: Any, path: str) -> Any:
    current = value
    for part in path.split("."):
        if not isinstance(current, dict) or part not in current:
            raise KeyError(path)
        current = current[part]
    return current










def build_report(
    args: argparse.Namespace,
    command: list[str],
    warmups: list[dict[str, Any]],
    results: list[dict[str, Any]],
    wall_time_s: float,
    artifacts_dir: Path,
) -> dict[str, Any]:
    successes = [result for result in results if result["ok"]]
    failures = [result for result in results if not result["ok"]]
    latencies = [float(result["duration_ms"]) for result in results]
    successful_latencies = [float(result["duration_ms"]) for result in successes]
    warmup_failures = [result for result in warmups if not result["ok"]]
    warmup_latencies = [float(result["duration_ms"]) for result in warmups]
    base_passed = (
        not failures
        and not warmup_failures
        and len(results) == args.requests
    )
    report = {
        "contract_version": 1,
        "tool": "omni_flow_command_stress",
        "protocol": args.protocol or "auto",
        "command": command,
        "requests": args.requests,
        "concurrency": args.concurrency,
        "warmup": args.warmup,
        "warmup_concurrency": getattr(args, "warmup_concurrency", 1),
        "warmup_schedule": "fixed-waves-v1",
        "measurement_policy": {
            "warmup_excluded_from_samples": True,
            "warmup_excluded_from_wall_time": True,
            "measured_request_count": args.requests,
            "measured_concurrency": args.concurrency,
        },
        "count": len(results),
        "success_count": len(successes),
        "success_rate": len(successes) / len(results) if results else 0.0,
        "failure_count": len(failures) + len(warmup_failures),
        "measured_failure_count": len(failures),
        "warmup_failure_count": len(warmup_failures),
        "warmup_success_count": len(warmups) - len(warmup_failures),
        "warmup_duration_ms": latency_summary(warmup_latencies),
        "passed": base_passed,
        "wall_time_s": wall_time_s,
        "request_throughput_rps": len(successes) / wall_time_s if wall_time_s else 0.0,
        "attempt_throughput_rps": len(results) / wall_time_s if wall_time_s else 0.0,
        "request_duration_ms": latency_summary(latencies),
        "successful_request_duration_ms": latency_summary(successful_latencies),
        "artifacts_dir": str(artifacts_dir),
        "warmup_results": warmups,
        "results": results,
    }
    metric_names = sorted({
        name for result in successes for name in result.get("metrics", {})
    })
    if args.allow_partial_metrics:
        # Explicitly requested metrics may have no interval samples at all.
        metric_names = sorted(set(metric_names) | set(parse_metric_fields(getattr(args, "metric", []))))
    metric_coverage: dict[str, dict[str, Any]] = {}
    metric_coverage_errors: list[str] = []
    for name in metric_names:
        available = [
            result
            for result in successes
            if isinstance(result.get("metrics", {}).get(name), (int, float))
            and not isinstance(result.get("metrics", {}).get(name), bool)
            and math.isfinite(float(result["metrics"][name]))
        ]
        values = [float(result["metrics"][name]) for result in available]
        available_ids = {int(result["request_id"]) for result in available}
        missing_ids = [
            int(result["request_id"])
            for result in successes
            if int(result["request_id"]) not in available_ids
        ]
        complete = len(available) == len(successes)
        metric_coverage[name] = {
            "observed_count": len(available),
            "expected_count": len(successes),
            "complete": complete,
            "missing_request_ids": missing_ids,
        }
        if not complete:
            metric_coverage_errors.append(
                f"metric {name} is missing or non-finite for successful "
                f"requests {missing_ids}"
            )
        if values:
            report[name] = {**latency_summary(values), "total": sum(values)}
    report["metric_coverage"] = metric_coverage
    report["metric_coverage_errors"] = metric_coverage_errors
    report["metric_coverage_policy"] = (
        "partial_allowed" if args.allow_partial_metrics else "complete_required"
    )
    report["passed"] = base_passed and (
        args.allow_partial_metrics or not metric_coverage_errors
    )
    return report


def stdout_summary(report: dict[str, Any], output: Path) -> dict[str, Any]:
    """Return a bounded console record; the full report remains in ``output``.

    Attempt stdout can contain base64 media. Re-emitting every attempt inside
    the parent command's stdout duplicates large payloads and can trip CI log
    truncation even when all requests passed. Per-request stdout and the full
    structured JSON are already retained under the run-owned artifact tree.
    """

    return {
        "tool": report.get("tool"),
        "passed": report.get("passed"),
        "success_count": report.get("success_count"),
        "failure_count": report.get("failure_count"),
        "warmup_success_count": report.get("warmup_success_count"),
        "warmup_failure_count": report.get("warmup_failure_count"),
        "request_throughput_rps": report.get("request_throughput_rps"),
        "request_duration_ms": report.get("request_duration_ms"),
        "measurement_policy": report.get("measurement_policy"),
        "report_path": str(output),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", required=True, help="Offline input adapter; all request IO runs in the shared Rust client")
    parser.add_argument("--prepare-options", default="{}", help="JSON configuration for the offline input adapter")
    parser.add_argument("--requests", required=True, type=int)
    parser.add_argument("--concurrency", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--warmup-concurrency", type=int, default=1)
    parser.add_argument(
        "--min-duration-s",
        type=float,
        default=None,
        help="optional sustained measured duration floor in seconds; Rust cycles templates in closed loop until reached",
    )
    parser.add_argument("--command-timeout-s", type=float, default=600)
    parser.add_argument("--working-directory", type=Path, default=Path.cwd())
    parser.add_argument("--artifacts-dir", type=Path)
    parser.add_argument("--env", action="append", default=[])
    parser.add_argument(
        "--warmup-override",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help=(
            "replace a wrapped --name value, --name=value, or NAME=value only "
            "for warmup attempts"
        ),
    )
    parser.add_argument("--require-file", action="append", default=[])
    parser.add_argument("--minimum-file-bytes", type=int, default=1)
    parser.add_argument("--require-stdout", action="store_true")
    parser.add_argument(
        "--expect-stdout-contains",
        action="append",
        default=[],
        metavar="TEXT",
        help="fail each request whose stdout does not contain TEXT (case-insensitive)",
    )
    parser.add_argument(
        "--metrics-file",
        help="per-request JSON path; supports request_dir/request_id/phase placeholders",
    )
    parser.add_argument(
        "--metric", action="append", default=[], metavar="NAME=JSON.PATH",
        help="extract a numeric model-specific metric from --metrics-file",
    )
    parser.add_argument(
        "--allow-partial-metrics",
        action="store_true",
        help=(
            "permit partial protocol metrics and explicit null custom metrics; "
            "missing fields and invalid values remain errors, and coverage gaps are recorded"
        ),
    )
    parser.add_argument(
        "--expect-json-field-contains",
        action="append",
        default=[],
        metavar="JSON.PATH=TEXT",
        help=(
            "fail each request unless a field in --metrics-file contains TEXT "
            "(case-insensitive)"
        ),
    )
    parser.add_argument(
        "--protocol",
        choices=("ndjson", "openai-sse"),
        help=(
            "require and validate an NDJSON or OpenAI SSE stream in every "
            "subprocess stdout; automatic mode still validates detected frames"
        ),
    )
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.requests < 1:
        parser.error("--requests must be at least 1")
    if args.concurrency < 1:
        parser.error("--concurrency must be at least 1")
    if args.concurrency > args.requests:
        parser.error("--concurrency cannot exceed --requests")
    if args.warmup < 0:
        parser.error("--warmup cannot be negative")
    if args.warmup_concurrency < 1:
        parser.error("--warmup-concurrency must be positive")
    if args.min_duration_s is not None and (not math.isfinite(args.min_duration_s) or args.min_duration_s <= 0):
        parser.error("--min-duration-s must be a positive finite number")
    if args.command_timeout_s <= 0:
        parser.error("--command-timeout-s must be positive")
    if args.minimum_file_bytes < 0:
        parser.error("--minimum-file-bytes cannot be negative")
    if not args.working_directory.is_dir():
        parser.error(f"working directory does not exist: {args.working_directory}")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    from omni_flow.ci.benchmark.native_command import run
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
