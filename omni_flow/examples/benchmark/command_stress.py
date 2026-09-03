#!/usr/bin/env python3
"""Run an argv command concurrently and write canonical performance JSON.

Everything after ``--`` is executed directly with ``shell=False``. The command
and ``--env`` values may use ``{request_id}``, ``{request_dir}``, and
``{phase}`` placeholders. Each attempt receives a private artifact directory
and process session, so clients that emit WAV/images/JSON do not race on files.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import signal
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from omni_flow.compute_flow.entry.stream_protocol import (
        FRAME_KINDS,
        TimedTokenAccumulator,
        canonical_output_token_ids,
        output_token_delta_count,
    )
except ModuleNotFoundError:
    repository_root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(repository_root))
    from omni_flow.compute_flow.entry.stream_protocol import (  # type: ignore[no-redef]
        FRAME_KINDS,
        TimedTokenAccumulator,
        canonical_output_token_ids,
        output_token_delta_count,
    )


ENVIRONMENT_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
PLACEHOLDERS = ("request_id", "request_dir", "phase")
OMNI_FLOW_FRAME_KINDS = FRAME_KINDS


class StressConfigurationError(ValueError):
    """Invalid CLI input that must fail before any subprocess is started."""


@dataclass(frozen=True)
class Attempt:
    request_id: int
    phase: str
    command: list[str]
    request_dir: Path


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
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def expand(value: str, attempt: Attempt) -> str:
    replacements = {
        "request_id": str(attempt.request_id),
        "request_dir": str(attempt.request_dir),
        "phase": attempt.phase,
    }
    rendered = value
    for name in PLACEHOLDERS:
        rendered = rendered.replace("{" + name + "}", replacements[name])
    return rendered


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
    token_timing = TimedTokenAccumulator()
    for frame in frames:
        if frame.get("kind") != "wait":
            continue
        received_at_ms = frame.get("received_at_ms")
        if not isinstance(received_at_ms, (int, float)):
            continue
        delta_count = output_token_delta_count(
            frame.get("data"), text_fallback=True,
        )
        token_timing.record(delta_count, float(received_at_ms) / 1000.0)

    canonical_tokens = canonical_output_token_ids(frames)
    token_count = len(canonical_tokens) or token_timing.total
    result: dict[str, float | int] = {}
    if token_timing.first_ts is not None:
        ttft_ms = token_timing.first_ts * 1000.0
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
    if token_count <= 0:
        return result
    result["output_tokens"] = token_count
    if token_timing.tpot_ms is not None:
        result["tpot_ms"] = token_timing.tpot_ms
    if token_timing.decode_throughput_tokens_s is not None:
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


def _drain_stream(
    stream,
    chunks: list[str],
    started: float,
    timestamps_ms: list[float] | None = None,
) -> None:
    try:
        for line in iter(stream.readline, ""):
            chunks.append(line)
            if timestamps_ms is not None:
                timestamps_ms.append((time.perf_counter() - started) * 1000)
    finally:
        stream.close()


def terminate_process_group(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=2)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def execute_attempt(
    attempt: Attempt,
    *,
    base_environment: dict[str, str],
    configured_environment: dict[str, str],
    required_files: list[str],
    minimum_file_bytes: int,
    require_stdout: bool,
    protocol: str | None,
    metrics_file: str | None,
    metric_fields: dict[str, str],
    expected_stdout_contains: list[str],
    expected_json_contains: list[tuple[str, str]],
    timeout_s: float,
    working_directory: Path,
) -> dict[str, Any]:
    attempt.request_dir.mkdir(parents=True, exist_ok=True)
    command = [expand(value, attempt) for value in attempt.command]
    environment = dict(base_environment)
    environment.update(
        {name: expand(value, attempt) for name, value in configured_environment.items()}
    )
    environment.update(
        {
            "OMNI_STRESS_REQUEST_ID": str(attempt.request_id),
            "OMNI_STRESS_REQUEST_DIR": str(attempt.request_dir),
            "OMNI_STRESS_PHASE": attempt.phase,
        }
    )
    started = time.perf_counter()
    return_code: int | None = None
    stdout = ""
    stderr = ""
    timed_out = False
    error: str | None = None
    stdout_chunks: list[str] = []
    stderr_chunks: list[str] = []
    stdout_received_at_ms: list[float] = []
    try:
        process = subprocess.Popen(
            command,
            cwd=working_directory,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            start_new_session=True,
        )
        stdout_thread = threading.Thread(
            target=_drain_stream,
            args=(process.stdout, stdout_chunks, started, stdout_received_at_ms),
            daemon=True,
        )
        stderr_thread = threading.Thread(
            target=_drain_stream,
            args=(process.stderr, stderr_chunks, started),
            daemon=True,
        )
        stdout_thread.start()
        stderr_thread.start()
        try:
            process.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            terminate_process_group(process)
        stdout_thread.join(timeout=5)
        stderr_thread.join(timeout=5)
        if stdout_thread.is_alive() or stderr_thread.is_alive():
            validation_error = "subprocess output pipe remained open after exit"
            error = validation_error if error is None else f"{error}; {validation_error}"
        stdout = "".join(stdout_chunks)
        stderr = "".join(stderr_chunks)
        return_code = process.returncode
    except OSError as exception:
        error = f"{type(exception).__name__}: {exception}"
    duration_ms = (time.perf_counter() - started) * 1000
    (attempt.request_dir / "stdout.txt").write_text(stdout, encoding="utf-8")
    (attempt.request_dir / "stderr.txt").write_text(stderr, encoding="utf-8")
    validation_errors: list[str] = []
    if timed_out:
        validation_errors.append(f"command timed out after {timeout_s:.3f}s")
    if error:
        validation_errors.append(error)
    if return_code not in (0, None):
        validation_errors.append(f"command exited with status {return_code}")
    if require_stdout and not stdout.strip():
        validation_errors.append("command produced no stdout")
    quality_expectations: list[dict[str, Any]] = []
    for expected in expected_stdout_contains:
        matched = expected.casefold() in stdout.casefold()
        quality_expectations.append(
            {"source": "stdout", "expected_contains": expected, "matched": matched}
        )
        if not matched:
            validation_errors.append(
                f"stdout does not contain required text: {expected!r}"
            )
    protocol_validation, protocol_errors = validate_protocol_stdout(
        stdout,
        required=protocol == "ndjson",
        received_at_ms=stdout_received_at_ms,
    )
    validation_errors.extend(protocol_errors)
    observed_metrics = protocol_performance(protocol_validation, duration_ms)
    required_file_results = []
    for configured in required_files:
        required = Path(expand(configured, attempt))
        if not required.is_absolute():
            required = working_directory / required
        exists = required.is_file()
        size = required.stat().st_size if exists else 0
        required_file_results.append(
            {"path": str(required), "exists": exists, "bytes": size}
        )
        if not exists:
            validation_errors.append(f"required output file is missing: {required}")
        elif size < minimum_file_bytes:
            validation_errors.append(
                f"required output file is too small: {required} ({size} bytes)"
            )
    custom_metrics: dict[str, float] = {}
    if metrics_file or metric_fields or expected_json_contains:
        if not metrics_file:
            validation_errors.append(
                "--metric/--expect-json-field-contains requires --metrics-file"
            )
        else:
            metrics_path = Path(expand(metrics_file, attempt))
            if not metrics_path.is_absolute():
                metrics_path = working_directory / metrics_path
            try:
                metrics_payload = json.loads(metrics_path.read_text(encoding="utf-8"))
                for name, path in metric_fields.items():
                    selected = nested_value(metrics_payload, path)
                    if not isinstance(selected, (int, float)) or isinstance(
                        selected, bool
                    ):
                        raise TypeError(
                            f"metric {name} at {path} is not numeric"
                        )
                    numeric = float(selected)
                    if not math.isfinite(numeric):
                        raise ValueError(
                            f"metric {name} at {path} is not finite"
                        )
                    custom_metrics[name] = numeric
                for path, expected in expected_json_contains:
                    selected = nested_value(metrics_payload, path)
                    matched = expected.casefold() in str(selected).casefold()
                    quality_expectations.append(
                        {
                            "source": f"json:{path}",
                            "expected_contains": expected,
                            "matched": matched,
                        }
                    )
                    if not matched:
                        validation_errors.append(
                            f"JSON field {path!r} does not contain required text: "
                            f"{expected!r}"
                        )
            except Exception as exception:
                validation_errors.append(
                    f"metrics extraction failed from {metrics_path}: {exception}"
                )
    observed_metrics.update(custom_metrics)
    result = {
        "request_id": attempt.request_id,
        "phase": attempt.phase,
        "ok": not validation_errors,
        "return_code": return_code,
        "timed_out": timed_out,
        "duration_ms": duration_ms,
        "command": command,
        "request_dir": str(attempt.request_dir),
        "stdout_bytes": len(stdout.encode("utf-8")),
        "stderr_bytes": len(stderr.encode("utf-8")),
        "required_files": required_file_results,
        "protocol_validation": protocol_validation,
        "quality_expectations": quality_expectations,
        "metrics": observed_metrics,
        "errors": validation_errors,
    }
    atomic_write_json(attempt.request_dir / "result.json", result)
    return result


def run_measured(
    attempts: list[Attempt],
    concurrency: int,
    execute,
) -> tuple[list[dict[str, Any]], float]:
    results: list[dict[str, Any]] = []
    iterator = iter(attempts)
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        pending = {}
        for _ in range(min(concurrency, len(attempts))):
            attempt = next(iterator, None)
            if attempt is not None:
                pending[pool.submit(execute, attempt)] = attempt
        completed = 0
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                attempt = pending.pop(future)
                try:
                    result = future.result()
                except Exception as exception:  # Preserve a report for harness bugs.
                    result = {
                        "request_id": attempt.request_id,
                        "phase": attempt.phase,
                        "ok": False,
                        "return_code": None,
                        "timed_out": False,
                        "duration_ms": 0.0,
                        "command": attempt.command,
                        "request_dir": str(attempt.request_dir),
                        "stdout_bytes": 0,
                        "stderr_bytes": 0,
                        "required_files": [],
                        "errors": [f"{type(exception).__name__}: {exception}"],
                    }
                    atomic_write_json(attempt.request_dir / "result.json", result)
                results.append(result)
                completed += 1
                print(
                    f"[stress] {completed}/{len(attempts)} "
                    f"request={attempt.request_id} "
                    f"status={'ok' if result['ok'] else 'failed'} "
                    f"latency={result['duration_ms']:.1f}ms",
                    file=sys.stderr,
                    flush=True,
                )
                replacement = next(iterator, None)
                if replacement is not None:
                    pending[pool.submit(execute, replacement)] = replacement
    return (
        sorted(results, key=lambda item: int(item["request_id"])),
        time.perf_counter() - started,
    )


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
    parser.add_argument("--requests", required=True, type=int)
    parser.add_argument("--concurrency", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--warmup", type=int, default=1)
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
            "permit protocol-derived metrics to exist for only the request "
            "modalities that emit them; coverage gaps remain recorded"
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
        choices=("ndjson",),
        help=(
            "require and validate an OmniFlow NDJSON frame stream in every "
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
    if args.command_timeout_s <= 0:
        parser.error("--command-timeout-s must be positive")
    if args.minimum_file_bytes < 0:
        parser.error("--minimum-file-bytes cannot be negative")
    if not args.working_directory.is_dir():
        parser.error(f"working directory does not exist: {args.working_directory}")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        command = normalize_command(args.command)
        warmup_argv = warmup_command(command, args.warmup_override)
        configured_environment = parse_environment(args.env)
        metric_fields = parse_metric_fields(args.metric)
        expected_json_contains = parse_json_contains(
            args.expect_json_field_contains
        )
    except StressConfigurationError as exception:
        print(f"command stress: {exception}", file=sys.stderr)
        return 2
    output = args.output.expanduser().absolute()
    artifacts_root = (
        args.artifacts_dir.expanduser().absolute()
        if args.artifacts_dir
        else output.with_suffix("").with_name(output.stem + ".requests")
    )
    artifacts_dir = artifacts_root / f"run-{time.time_ns()}-{os.getpid()}"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    base_environment = dict(os.environ)

    def attempt_for(request_id: int, phase: str) -> Attempt:
        prefix = "warmup" if phase == "warmup" else "request"
        request_dir = artifacts_dir / f"{prefix}-{request_id:06d}"
        attempt_command = warmup_argv if phase == "warmup" else command
        return Attempt(request_id, phase, attempt_command, request_dir)

    def execute(attempt: Attempt) -> dict[str, Any]:
        return execute_attempt(
            attempt,
            base_environment=base_environment,
            configured_environment=configured_environment,
            required_files=args.require_file,
            minimum_file_bytes=args.minimum_file_bytes,
            require_stdout=args.require_stdout,
            protocol=args.protocol,
            metrics_file=args.metrics_file,
            metric_fields=metric_fields,
            expected_stdout_contains=args.expect_stdout_contains,
            expected_json_contains=expected_json_contains,
            timeout_s=args.command_timeout_s,
            working_directory=args.working_directory.absolute(),
        )

    warmups: list[dict[str, Any]] = []
    for index in range(args.warmup):
        result = execute(attempt_for(index, "warmup"))
        warmups.append(result)
        print(
            f"[stress] warmup {index + 1}/{args.warmup} "
            f"status={'ok' if result['ok'] else 'failed'} "
            f"latency={result['duration_ms']:.1f}ms",
            file=sys.stderr,
            flush=True,
        )
        if not result["ok"]:
            report = build_report(args, command, warmups, [], 0.0, artifacts_dir)
            atomic_write_json(output, report)
            print(
                json.dumps(
                    stdout_summary(report, output),
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
            return 1

    attempts = [attempt_for(index, "measured") for index in range(args.requests)]
    results, wall_time_s = run_measured(attempts, args.concurrency, execute)
    report = build_report(args, command, warmups, results, wall_time_s, artifacts_dir)
    atomic_write_json(output, report)
    print(
        json.dumps(
            stdout_summary(report, output), ensure_ascii=False, sort_keys=True
        )
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
