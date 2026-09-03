#!/usr/bin/env python3
"""Evaluate a running multimodal model service on a local dataset or fixture suite.

The client deliberately uses the same messages and greedy decoding parameters for
all API formats. Predictions are appended to JSONL as soon as they finish, so an
interrupted run can be continued with ``--resume``.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import statistics
import sys
import threading
import time
import urllib.error
from collections.abc import Iterable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import Any

try:
    from omni_flow.compute_flow.entry.stream_protocol import TimedTokenAccumulator
    from omni_flow.examples.benchmark.utils import backends
    from omni_flow.examples.benchmark.utils.dataset_utils import Sample, load_dataset
except ModuleNotFoundError:  # Direct execution by an absolute script path.
    repository_root = Path(__file__).resolve().parents[3]
    if str(repository_root) not in sys.path:
        sys.path.insert(0, str(repository_root))
    from omni_flow.compute_flow.entry.stream_protocol import TimedTokenAccumulator
    from utils import backends
    from utils.dataset_utils import Sample, load_dataset

DEFAULT_BENCHMARK_ROOT = Path(
    os.environ.get(
        "OMNI_FLOW_BENCHMARK_DATA_ROOT",
        "benchmark_data",
    )
)
DATASETS = tuple(
    path.parent.name for path in sorted(Path(__file__).parent.glob("*/benchmark.py"))
)


def log(message: str) -> None:
    """Write human-readable progress without contaminating NDJSON stdout."""

    print(message, file=sys.stderr, flush=True)


def representative_prediction(output: Path) -> str:
    """Return measured text evidence for the batch terminal frame.

    The CI command protocol requires one terminal finish frame, while text
    workloads also require that frame to retain actual model output.  Use the
    first successful non-empty prediction from the persisted JSONL rather than
    progress text or an invented batch summary.
    """

    if not output.is_file():
        return ""
    with output.open(encoding="utf-8") as stream:
        for line in stream:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(record, dict) or record.get("ok") is not True:
                continue
            prediction = record.get("prediction")
            if isinstance(prediction, str) and prediction.strip():
                return prediction
    return ""


def emit_finish(report: dict[str, Any], output: Path, summary: Path) -> None:
    """Emit the batch driver's single terminal OmniFlow protocol frame."""

    data = {
        "full_output_text": representative_prediction(output),
        "benchmark": {
            "dataset": report["dataset"],
            "sample_count": report["sample_count"],
            "success_count": report["success_count"],
            "completion_count": report["completion_count"],
            "metric": report.get("metric"),
            "score": report.get("score"),
            "prediction_file": str(output),
            "summary_file": str(summary),
        },
    }
    print(
        json.dumps({"kind": "finish", "data": data}, ensure_ascii=False),
        flush=True,
    )


@dataclass
class InferenceResult:
    ok: bool
    prediction: str = ""
    status: int = 0
    ttft_ms: float = 0.0
    tpot_ms: float = 0.0
    e2e_ms: float = 0.0
    output_tokens: int = 0
    error: str = ""
    completed: bool | None = None

    @property
    def request_completed(self) -> bool:
        return self.ok if self.completed is None else self.completed


def _record_completed(record: dict[str, Any]) -> bool:
    """Read the completion bit while accepting records from older runs."""
    return bool(record.get("completed", record.get("ok", False)))


def data_uri(data: bytes, mime_type: str) -> str:
    encoded = base64.b64encode(data).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def make_messages(sample: Sample) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = [
        {
            "type": f"{media.kind}_url",
            f"{media.kind}_url": {"url": data_uri(media.data, media.mime_type)},
        }
        for media in sample.media
    ]
    # Audio-only ASR clients intentionally send no synthetic text part.  Keep
    # the existing multimodal/text shape unchanged for non-empty prompts.
    if sample.prompt:
        content.append({"type": "text", "text": sample.prompt})
    if not content:
        raise ValueError(
            f"benchmark sample {sample.sample_id!r} has no request content"
        )
    return [{"role": "user", "content": content}]


def make_payload(args: argparse.Namespace, sample: Sample) -> dict[str, Any]:
    payload = backends.make_payload(
        args.backend,
        args.model,
        make_messages(sample),
        args.max_new_tokens,
        args.timeout,
        omniflow_graph=getattr(args, "omniflow_graph", "send_request"),
        omniflow_task=getattr(args, "omniflow_task", None),
        omniflow_mode=getattr(args, "omniflow_mode", None),
        omniflow_output_modalities=getattr(args, "omniflow_output_modalities", None),
        omniflow_layout=getattr(args, "omniflow_layout", "input_request"),
    )
    plugin = getattr(args, "dataset_plugin", None)
    adapter = getattr(plugin, "adapt_payload", None)
    if callable(adapter):
        payload = adapter(
            payload,
            backend=args.backend,
            model_profile=getattr(args, "model_profile", None),
            sample=sample,
        )
        if not isinstance(payload, dict):
            raise TypeError("dataset adapt_payload must return a request mapping")
    return payload


class OrderedDispatch:
    """Let concurrent workers enter the HTTP dispatch point in sample order."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._next_sequence = 0

    def wait_for_turn(self, sequence: int) -> None:
        with self._condition:
            self._condition.wait_for(lambda: sequence == self._next_sequence)
            self._next_sequence += 1
            self._condition.notify_all()


def infer(
    args: argparse.Namespace,
    sample: Sample,
    *,
    before_dispatch=None,
) -> InferenceResult:
    if args.backend == "longcat-lion-chunk":
        return infer_longcat_lion_chunk(args, sample)
    payload = make_payload(args, sample)
    if before_dispatch is not None:
        before_dispatch()
    started = time.perf_counter()
    chunks: list[str] = []
    full_text = ""
    status = 0
    output_tokens = 0
    event_tokens = 0
    timed_tokens = TimedTokenAccumulator()
    first_text_at: float | None = None
    last_text_at: float | None = None
    business_finished_at: float | None = None
    terminal_seen = False
    try:
        for status, line in backends.post_lines(args.url, payload, args.timeout):
            if terminal_seen:
                return InferenceResult(
                    False,
                    status=status,
                    error="received data after the terminal stream frame",
                )
            try:
                event = backends.parse_event(args.backend, line)
            except (json.JSONDecodeError, TypeError, ValueError) as error:
                return InferenceResult(
                    False,
                    status=status,
                    error=f"malformed stream frame: {type(error).__name__}: {error}",
                )
            if event.tokens is not None:
                output_tokens = event.tokens
            current = time.perf_counter()
            if event.token_delta is not None:
                timed_tokens.record(event.token_delta, current)
            if event.text:
                if first_text_at is None:
                    first_text_at = current
                last_text_at = current
                if event.replace_text:
                    full_text = event.text
                else:
                    chunks.append(event.text)
                    event_tokens += 1
            if event.error:
                return InferenceResult(False, status=status, error=line)
            if event.finished:
                if business_finished_at is None:
                    business_finished_at = time.perf_counter()
            if event.terminal:
                terminal_seen = True
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        return InferenceResult(
            False, status=error.code, error=f"HTTP {error.code}: {detail}"
        )
    # A benchmark run must retain a per-sample failure and continue with the
    # remaining dataset, including transport/runtime exceptions from urlopen.
    except Exception as error:  # noqa: BLE001
        return InferenceResult(
            False, status=status, error=f"{type(error).__name__}: {error}"
        )
    if not terminal_seen:
        return InferenceResult(
            False,
            status=status,
            error="stream ended before a terminal finish frame",
        )
    prediction = (full_text or "".join(chunks)).strip()
    finished_at = business_finished_at or time.perf_counter()
    if not prediction or first_text_at is None or last_text_at is None:
        return InferenceResult(
            False,
            status=status,
            e2e_ms=(finished_at - started) * 1000,
            error="no generated text received",
            completed=True,
        )
    token_count = output_tokens or timed_tokens.total or event_tokens
    measured_tpot = timed_tokens.tpot_ms
    if measured_tpot is None and event_tokens >= 2:
        measured_tpot = (last_text_at - first_text_at) * 1000 / (event_tokens - 1)
    return InferenceResult(
        ok=True,
        prediction=prediction,
        status=status,
        ttft_ms=(first_text_at - started) * 1000,
        tpot_ms=measured_tpot or 0.0,
        e2e_ms=(finished_at - started) * 1000,
        output_tokens=token_count,
    )


def infer_with_retries(
    args: argparse.Namespace, sample: Sample, *, before_dispatch=None
) -> InferenceResult:
    """Retry a failed measured request with a fresh backend session.

    Distributed streaming can occasionally lose the terminal frame after the
    backend has otherwise remained healthy. Accuracy CI requires every sample
    to complete, so configured retries replace the failed sample result rather
    than silently accepting a reduced success rate. Each ``infer`` invocation
    rebuilds the payload and therefore receives a new OmniFlow session id.
    """
    result = InferenceResult(False, error="request was not attempted")
    for attempt in range(args.request_attempts):
        attempt_sample = sample
        if attempt:
            retry_adapter = getattr(
                getattr(args, "dataset_plugin", None),
                "adapt_retry_sample",
                None,
            )
            if callable(retry_adapter):
                attempt_sample = retry_adapter(
                    sample,
                    attempt=attempt,
                    backend=args.backend,
                    model_profile=getattr(args, "model_profile", None),
                    previous_result=result,
                )
                if not all(
                    hasattr(attempt_sample, field)
                    for field in ("sample_id", "prompt", "media", "reference")
                ):
                    raise TypeError(
                        "dataset adapt_retry_sample must return a Sample"
                    )
        if attempt == 0 and before_dispatch is not None:
            result = infer(args, attempt_sample, before_dispatch=before_dispatch)
        else:
            result = infer(args, attempt_sample)
        # A terminal frame proves transport completion, not a usable model
        # answer.  In particular, an empty terminal response is an inference
        # failure and must receive the same fresh-session retry as a truncated
        # stream.  Incorrect but non-empty answers still have ``ok=True`` and
        # remain valid accuracy samples.
        if result.ok:
            break
    return result


def infer_longcat_lion_chunk(
    args: argparse.Namespace, sample: Sample
) -> InferenceResult:
    """Run a dataset sample through LongCat-Lion's segmented Triton session."""
    try:
        from omni_flow.examples.longcat_lion.chunk.request_chunk_text import (
            RequestChunk,
            run_chunks,
        )
    except ModuleNotFoundError:  # Direct runner.py execution from benchmark/.
        from longcat_lion.chunk.request_chunk_text import RequestChunk, run_chunks

    final_parameters = {
        "max_tokens": args.max_new_tokens,
        "temperature": 0.0,
        "top_k": 1,
        "top_p": 1.0,
        "ignore_eos": False,
    }
    chunks = [
        RequestChunk(
            messages=[
                {
                    "role": "system",
                    "content": "Answer the user's request accurately and concisely.",
                }
            ],
            is_last=False,
        ),
        RequestChunk(
            messages=make_messages(sample),
            is_last=True,
            parameters=final_parameters,
        ),
    ]
    started = time.perf_counter()
    try:
        report = run_chunks(
            args.url,
            f"benchmark_{args.dataset}_{sample.sample_id}",
            chunks,
            require_text=True,
        )
    except Exception as error:  # noqa: BLE001
        return InferenceResult(
            False,
            error=f"{type(error).__name__}: {error}",
        )
    final = report["chunks"][-1]
    prediction = str(report.get("text") or "").strip()
    return InferenceResult(
        ok=bool(report.get("passed")) and bool(prediction),
        prediction=prediction,
        status=200,
        ttft_ms=float(final.get("ttft_ms") or 0.0),
        tpot_ms=float(final.get("tpot_ms") or 0.0),
        e2e_ms=(time.perf_counter() - started) * 1000,
        output_tokens=int(report.get("output_tokens") or 0),
    )


def run_warmup(args: argparse.Namespace, sample: Sample) -> None:
    """Warm both model paths without contaminating persisted measurements."""
    for index in range(args.prewarmup):
        result = infer(args, sample)
        if not result.ok:
            raise RuntimeError(
                f"warmup {index + 1}/{args.prewarmup} failed: {result.error}"
            )
        log(
            f"[warmup] {index + 1}/{args.prewarmup} id={sample.sample_id} "
            f"ttft={result.ttft_ms:.1f}ms e2e={result.e2e_ms:.1f}ms"
        )


def record_for(
    service: str,
    dataset: str,
    model_profile: str | None,
    dataset_plugin,
    sample: Sample,
    result: InferenceResult,
) -> dict[str, Any]:
    parsed: Any = None
    correct: bool | None = None
    if result.ok:
        parsed, correct = dataset_plugin.evaluate(sample, result.prediction)
    audio_duration_s = (sample.metadata or {}).get("audio_duration_s")
    audio_rtf = None
    if (
        result.ok
        and isinstance(audio_duration_s, (int, float))
        and not isinstance(audio_duration_s, bool)
        and audio_duration_s > 0
    ):
        audio_rtf = result.e2e_ms / (float(audio_duration_s) * 1000.0)
    record = {
        "service": service,
        "dataset": dataset,
        "model_profile": model_profile,
        "sample_id": sample.sample_id,
        "reference": sample.reference,
        "prediction": result.prediction,
        "parsed_prediction": parsed,
        "correct": correct,
        "ok": result.ok,
        "status": result.status,
        "ttft_ms": round(result.ttft_ms, 3),
        "tpot_ms": round(result.tpot_ms, 3),
        "e2e_ms": round(result.e2e_ms, 3),
        "output_tokens": result.output_tokens,
        "error": result.error,
        "completed": result.request_completed,
        "metadata": sample.metadata,
    }
    if audio_duration_s is not None:
        record["audio_duration_s"] = audio_duration_s
    if audio_rtf is not None:
        record["audio_rtf"] = round(audio_rtf, 6)
    return record


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    position = (len(values) - 1) * fraction
    low = int(position)
    high = min(low + 1, len(values) - 1)
    return values[low] + (values[high] - values[low]) * (position - low)


def timing_stats(values: Iterable[float]) -> dict[str, float | int]:
    samples = [float(value) for value in values]
    if not samples:
        return {
            "count": 0,
            "avg": 0.0,
            "p50": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "min": 0.0,
            "max": 0.0,
        }
    return {
        "count": len(samples),
        "avg": statistics.fmean(samples),
        "p50": percentile(samples, 0.5),
        "p95": percentile(samples, 0.95),
        "p99": percentile(samples, 0.99),
        "min": min(samples),
        "max": max(samples),
    }


def summarize(
    args: argparse.Namespace,
    dataset_plugin,
    records: list[dict[str, Any]],
    wall_s: float,
    run_records: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    successes = [record for record in records if record["ok"]]
    completions = [record for record in records if _record_completed(record)]
    parsed = [record for record in successes if record["parsed_prediction"] is not None]
    latencies = [float(record["e2e_ms"]) for record in successes]
    ttfts = [float(record["ttft_ms"]) for record in successes if "ttft_ms" in record]
    tpots = [
        float(record["tpot_ms"])
        for record in successes
        if "tpot_ms" in record and int(record.get("output_tokens") or 0) >= 2
    ]
    output_tokens = [
        float(record["output_tokens"])
        for record in successes
        if int(record.get("output_tokens") or 0) > 0
    ]
    audio_rtfs = [
        float(record["audio_rtf"])
        for record in successes
        if isinstance(record.get("audio_rtf"), (int, float))
        and not isinstance(record.get("audio_rtf"), bool)
    ]
    measured_records = records if run_records is None else run_records
    run_successes = [record for record in measured_records if record["ok"]]
    run_completions = [
        record for record in measured_records if _record_completed(record)
    ]
    summary: dict[str, Any] = {
        "contract_version": 2,
        "service": args.service,
        "backend": args.backend,
        "dataset": args.dataset,
        "model_profile": getattr(args, "model_profile", None),
        "split": args.split,
        "model": args.model,
        "concurrency": int(getattr(args, "concurrency", 1)),
        "prewarmup": int(getattr(args, "prewarmup", 0)),
        "warmup_success_count": int(getattr(args, "prewarmup", 0)),
        "warmup_failure_count": 0,
        "measurement_policy": {
            "warmup_excluded_from_samples": True,
            "warmup_excluded_from_wall_time": True,
            "measured_request_count": len(measured_records),
            "measured_concurrency": int(getattr(args, "concurrency", 1)),
        },
        "sample_count": len(records),
        "success_count": len(successes),
        "success_rate": len(successes) / len(records) if records else 0.0,
        "completion_count": len(completions),
        "completion_rate": len(completions) / len(records) if records else 0.0,
        "parse_rate": len(parsed) / len(records) if records else 0.0,
        "wall_time_s": round(wall_s, 3),
        "measured_request_count": len(measured_records),
        "request_throughput_rps": len(run_completions) / wall_s if wall_s else 0.0,
        "output_token_throughput_tps": (
            sum(int(record.get("output_tokens") or 0) for record in run_successes)
            / wall_s
            if wall_s
            else 0.0
        ),
        "ttft_ms": timing_stats(ttfts),
        "tpot_ms": timing_stats(tpots),
        "e2e_ms": timing_stats(latencies),
        "prediction_file": str(Path(args.output).resolve()),
    }
    if output_tokens:
        summary["output_tokens"] = timing_stats(output_tokens)
    if audio_rtfs:
        summary["audio_rtf"] = timing_stats(audio_rtfs)
    summary.update(dataset_plugin.summarize(records))
    return summary


def read_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records = []
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as error:
            raise ValueError(
                f"invalid JSONL at {path}:{line_number}: {error}"
            ) from error
    return records


def latest_records(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the last attempt for each sample while preserving stable order."""
    latest: dict[str, dict[str, Any]] = {}
    for record in records:
        latest[str(record["sample_id"])] = record
    return list(latest.values())


def select_judge_samples(
    records: Iterable[dict[str, Any]], count: int
) -> list[dict[str, Any]]:
    """Choose a stable, order-independent diagnostic subset for offline judges."""
    if count <= 0:
        return []
    successful = [record for record in records if record.get("ok")]
    return sorted(
        successful,
        key=lambda record: hashlib.sha256(
            str(record.get("sample_id", "")).encode("utf-8")
        ).digest(),
    )[:count]


def default_result_dir(dataset: str) -> Path:
    artifact_root = os.environ.get("OMNI_FLOW_CI_ARTIFACT_DIR") or os.environ.get(
        "CI_ARTIFACT_DIR"
    )
    if artifact_root:
        return Path(artifact_root).expanduser() / "benchmark" / dataset
    return Path(__file__).parent / dataset / "result"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend",
        choices=backends.BACKENDS,
        required=True,
        help="serving framework; its HTTP protocol is selected automatically",
    )
    parser.add_argument(
        "--run-name",
        help="optional result label; defaults to <backend>_<served-model>",
    )
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_BENCHMARK_ROOT,
        help=f"parent directory containing datasets (default: {DEFAULT_BENCHMARK_ROOT})",
    )
    parser.add_argument(
        "--split",
        help="default: testmini for MathVision, validation for MMMU, test otherwise",
    )
    parser.add_argument(
        "--url", help="request URL; defaults to the selected backend's local port"
    )
    parser.add_argument(
        "--served-model",
        dest="model",
        help="served model ID; defaults to discovery through /v1/models",
    )
    parser.add_argument(
        "--omniflow-graph",
        default="send_request",
        help="native OmniFlow graph name (default: send_request)",
    )
    parser.add_argument(
        "--omniflow-task",
        help="optional task field added to the native OmniFlow request",
    )
    parser.add_argument(
        "--omniflow-mode",
        help="optional mode field added to the native OmniFlow request",
    )
    parser.add_argument(
        "--omniflow-output-modality",
        action="append",
        choices=("text", "audio"),
        dest="omniflow_output_modalities",
        help=(
            "repeat to set native OmniFlow output modalities; omit to use "
            "the example default"
        ),
    )
    parser.add_argument(
        "--omniflow-layout",
        choices=("input_request", "direct"),
        default="input_request",
        help="place messages under input_request or directly under input_params",
    )
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument(
        "--prewarmup",
        type=int,
        default=2,
        help="number of serial warmup requests before evaluation (default: 2; 0 disables)",
    )
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument(
        "--request-attempts",
        type=int,
        default=1,
        help="maximum attempts for each measured sample (default: 1)",
    )
    parser.add_argument("--resume", action="store_true")
    result_group = parser.add_mutually_exclusive_group()
    result_group.add_argument(
        "--result-dir",
        type=Path,
        help=(
            "result directory; defaults to $OMNI_FLOW_CI_ARTIFACT_DIR/benchmark/"
            "<dataset> in CI, otherwise <benchmark>/<dataset>/result"
        ),
    )
    result_group.add_argument(
        "--output",
        help="explicit per-sample JSONL output path",
    )
    parser.add_argument("--summary", help="summary JSON; defaults next to --output")
    parser.add_argument(
        "--judge-sample-count",
        type=int,
        default=0,
        help="persist a deterministic diagnostic subset for an offline VLM/ASR judge",
    )
    parser.add_argument("--judge-samples-output", type=Path)
    parser.add_argument(
        "--gate-config",
        type=Path,
        help="tolerance YAML (direct block, datasets.yaml, or cases.yaml)",
    )
    parser.add_argument("--baseline-summary", type=Path)
    parser.add_argument("--model-profile", help="model-specific tolerance profile")
    parser.add_argument("--verdict", type=Path, help="machine-readable gate JSON")
    args = parser.parse_args()
    args.dataset_plugin = load_dataset(args.dataset)
    configure_dataset = getattr(args.dataset_plugin, "configure", None)
    if callable(configure_dataset):
        configure_dataset(model_profile=args.model_profile)
    args.url = args.url or backends.default_url(args.backend)
    args.split = args.split or args.dataset_plugin.DEFAULT_SPLIT
    args.max_new_tokens = args.max_new_tokens or args.dataset_plugin.DEFAULT_MAX_TOKENS
    if (
        args.concurrency < 1
        or args.prewarmup < 0
        or args.request_attempts < 1
        or args.offset < 0
        or args.judge_sample_count < 0
        or (args.limit is not None and args.limit < 1)
    ):
        parser.error(
            "concurrency >= 1, prewarmup >= 0, request-attempts >= 1, offset >= 0, "
            "judge-sample-count >= 0, and limit must be positive"
        )
    if args.baseline_summary and not args.gate_config:
        parser.error("--baseline-summary requires --gate-config")
    if args.verdict and not args.gate_config:
        parser.error("--verdict requires --gate-config")
    if args.backend != "omniflow" and (
        args.omniflow_graph != "send_request"
        or args.omniflow_task
        or args.omniflow_mode
        or args.omniflow_output_modalities
        or args.omniflow_layout != "input_request"
    ):
        parser.error("--omniflow-* options require --backend omniflow")
    return args


def main() -> int:
    args = parse_args()
    if backends.requires_served_model(args.backend) and not args.model:
        args.model = backends.discover_served_model(args.url)
        log(f"[discovered] served_model={args.model}")
    args.service = args.run_name or "_".join(
        part for part in (args.backend, args.model) if part
    )
    args.service = re.sub(r"[^A-Za-z0-9._-]+", "_", args.service).strip("_")
    if not args.service:
        raise SystemExit("could not derive a valid result name; set --run-name")
    output = (
        Path(args.output).expanduser()
        if args.output
        else (args.result_dir or default_result_dir(args.dataset))
        / f"{args.service}_{args.dataset}_c{args.concurrency}.jsonl"
    ).resolve()
    args.output = str(output)
    summary_path = (
        Path(args.summary).expanduser().resolve()
        if args.summary
        else output.with_name(f"{output.stem}_summary.json")
    )
    if output.exists() and not args.resume:
        raise SystemExit(
            f"output already exists: {output}; use --resume or choose another file"
        )
    records = latest_records(read_records(output)) if args.resume else []
    for record in records:
        if record.get("dataset") != args.dataset:
            raise SystemExit(
                f"resume file contains another dataset: {record.get('dataset')}"
            )
        if record.get("model_profile") != args.model_profile:
            raise SystemExit(
                "resume file contains another model profile: "
                f"{record.get('model_profile')!r}"
            )
        if record.get("service", record.get("backend")) not in (None, args.service):
            raise SystemExit("resume file contains results from another service")
    record_by_id = {str(record["sample_id"]): record for record in records}
    completed_ids = {
        key for key, record in record_by_id.items() if _record_completed(record)
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    log(
        f"[benchmark] service={args.service} dataset={args.dataset}/{args.split} "
        f"C={args.concurrency} prewarmup={args.prewarmup} resumed={len(records)}"
    )
    sample_iterator = args.dataset_plugin.iter_samples(
        args.data_root, args.split, args.offset, args.limit
    )
    first_sample = next(sample_iterator, None)
    if first_sample is None:
        raise SystemExit("dataset selection contains no samples")
    run_warmup(args, first_sample)
    samples = chain((first_sample,), sample_iterator)

    started = time.perf_counter()
    run_records: list[dict[str, Any]] = []
    with (
        output.open("a", encoding="utf-8") as result_file,
        ThreadPoolExecutor(max_workers=args.concurrency) as executor,
    ):
        pending = {}

        def drain(done) -> None:
            for future in done:
                sample = pending.pop(future)
                record = record_for(
                    args.service,
                    args.dataset,
                    args.model_profile,
                    args.dataset_plugin,
                    sample,
                    future.result(),
                )
                record_by_id[sample.sample_id] = record
                run_records.append(record)
                result_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                result_file.flush()
                count = len(record_by_id)
                status = "ok" if record["ok"] else f"error={record['error']}"
                log(f"[progress] completed={count} id={sample.sample_id} {status}")

        dispatcher = OrderedDispatch()
        request_sequence = 0
        for sample in samples:
            if sample.sample_id in completed_ids:
                continue
            while len(pending) >= args.concurrency:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                drain(done)
            sequence = request_sequence
            request_sequence += 1
            pending[
                executor.submit(
                    infer_with_retries,
                    args,
                    sample,
                    before_dispatch=lambda sequence=sequence: dispatcher.wait_for_turn(
                        sequence
                    ),
                )
            ] = sample
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            drain(done)

    records = list(record_by_id.values())
    report = summarize(
        args,
        args.dataset_plugin,
        records,
        time.perf_counter() - started,
        run_records,
    )
    judge_samples = select_judge_samples(records, args.judge_sample_count)
    if judge_samples:
        judge_path = (
            args.judge_samples_output.expanduser().resolve()
            if args.judge_samples_output
            else output.with_name(f"{output.stem}_judge_samples.jsonl")
        )
        judge_path.parent.mkdir(parents=True, exist_ok=True)
        judge_path.write_text(
            "".join(
                json.dumps(record, ensure_ascii=False) + "\n"
                for record in judge_samples
            ),
            encoding="utf-8",
        )
        report["judge_sample_file"] = str(judge_path)
        report["judge_sample_count"] = len(judge_samples)

    gate_failed = False
    if args.gate_config:
        import yaml

        try:
            from omni_flow.examples.benchmark.utils.gate import (
                evaluate_gate,
                resolve_tolerances,
            )
        except ModuleNotFoundError:  # Direct execution by an absolute script path.
            from utils.gate import evaluate_gate, resolve_tolerances

        config = yaml.safe_load(args.gate_config.read_text(encoding="utf-8"))
        tolerances = resolve_tolerances(
            config, dataset=args.dataset, model_profile=args.model_profile
        )
        baseline = (
            json.loads(args.baseline_summary.read_text(encoding="utf-8"))
            if args.baseline_summary
            else None
        )
        verdict = evaluate_gate(report, baseline, tolerances)
        verdict_path = (
            args.verdict.expanduser().resolve()
            if args.verdict
            else output.with_name(f"{output.stem}_verdict.json")
        )
        verdict_path.parent.mkdir(parents=True, exist_ok=True)
        verdict_path.write_text(
            json.dumps(verdict, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        report["verdict_file"] = str(verdict_path)
        report["verdict"] = verdict["status"]
        gate_failed = not verdict["passed"]
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    score = report.get("score", "unavailable")
    log(
        f"[result] samples={report['sample_count']} success={report['success_count']} "
        f"metric={report['metric']} score={score}\n[saved] {output}\n[saved] {summary_path}"
    )
    emit_finish(report, output, summary_path)
    return (
        0
        if report["success_count"] == report["sample_count"] and not gate_failed
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
