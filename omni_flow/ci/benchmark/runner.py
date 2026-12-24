#!/usr/bin/env python3
"""Evaluate a running multimodal model service on a local dataset or fixture suite.

The client deliberately uses the same messages and greedy decoding parameters for
all API formats. Predictions are appended to JSONL as soon as they finish, so an
interrupted run can be continued with ``--resume``.
"""

from __future__ import annotations

from omni_flow.ci.benchmark.native_report import command_report

import argparse
import base64
import hashlib
import json
import math
import os
import re
import statistics
import sys
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from itertools import chain, islice
from pathlib import Path
from typing import Any

try:
    from omni_flow.compute_flow.entry.stream_protocol import TimedTokenAccumulator
    from omni_flow.ci.benchmark.utils import backends
    from omni_flow.ci.benchmark.utils.dataset_utils import Sample, load_dataset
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
        "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-hldy-nlp/IA/xiaobin14/benchmark",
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
    ttft_ms: float | None = None
    tpot_ms: float | None = None
    e2e_ms: float = 0.0
    output_tokens: int | None = None
    output_events: int = 0
    error: str = ""
    completed: bool | None = None
    initial_frames: list[str] = field(default_factory=list)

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
        graph_name=getattr(args, "graph_name", "send_request"),
        task=getattr(args, "task", None),
        mode=getattr(args, "mode", None),
        output_modalities=getattr(args, "output_modalities", None),
        request_layout=getattr(args, "request_layout", "input_request"),
        chat_template_kwargs=getattr(args, "chat_template_kwargs", None),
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
        "ttft_ms": round(result.ttft_ms, 3) if result.ttft_ms is not None else None,
        "tpot_ms": round(result.tpot_ms, 3) if result.tpot_ms is not None else None,
        "e2e_ms": round(result.e2e_ms, 3),
        "output_tokens": result.output_tokens,
        "output_events": result.output_events,
        "output_text_characters": len(result.prediction),
        "token_accounting": "explicit-generated-counts-v1",
        "error": result.error,
        "initial_frames": list(result.initial_frames),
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
    accuracy_records: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    successes = [record for record in records if record["ok"]]
    completions = [record for record in records if _record_completed(record)]
    parsed = [record for record in successes if record["parsed_prediction"] is not None]
    latencies = [float(record["e2e_ms"]) for record in successes]
    ttfts = [float(record["ttft_ms"]) for record in successes if record.get("ttft_ms") is not None]
    tpots = [
        float(record["tpot_ms"])
        for record in successes
        if record.get("tpot_ms") is not None and int(record.get("output_tokens") or 0) >= 2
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
    warmup_records = list(getattr(args, "warmup_records", []))
    effective_concurrency = int(getattr(args, "concurrency", 1))
    effective_warmup_concurrency = min(
        int(getattr(args, "warmup_concurrency", 1)),
        effective_concurrency,
    )
    summary: dict[str, Any] = {
        "contract_version": 2,
        "service": args.service,
        "backend": args.backend,
        "dataset": args.dataset,
        "model_profile": getattr(args, "model_profile", None),
        "split": args.split,
        "model": args.model,
        "concurrency": effective_concurrency,
        "prewarmup": int(getattr(args, "prewarmup", 0)),
        "warmup_concurrency": effective_warmup_concurrency,
        "warmup_schedule": "fixed-waves-v1",
        "warmup_selection": getattr(args, "warmup_samples", "first"),
        "warmup_records": warmup_records,
        "warmup_success_count": sum(bool(row.get("ok")) for row in warmup_records),
        "warmup_failure_count": sum(not row.get("ok") for row in warmup_records),
        "measurement_policy": {
            "token_accounting": "explicit-generated-counts-v1",
            "tpot": "output-window-ms / tokens-after-first-batch; null without aligned counts",
            "warmup_excluded_from_samples": True,
            "warmup_excluded_from_wall_time": True,
            "measured_request_count": len(measured_records),
            "measured_concurrency": effective_concurrency,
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
            if wall_s and run_successes and all(record.get("output_tokens") is not None for record in run_successes)
            else None
        ),
        "ttft_ms": timing_stats(ttfts),
        "tpot_ms": timing_stats(tpots),
        "tpot_observed_count": len(tpots),
        "tpot_missing_count": len(successes) - len(tpots),
        "token_count_observed_count": sum(record.get("output_tokens") is not None for record in successes),
        "e2e_ms": timing_stats(latencies),
        "prediction_file": str(Path(args.output).resolve()),
    }
    if output_tokens:
        summary["output_tokens"] = timing_stats(output_tokens)
    if audio_rtfs:
        summary["audio_rtf"] = timing_stats(audio_rtfs)
    if getattr(args, "exclude_samples", None):
        summary["excluded_sample_ids"] = sorted(dict.fromkeys(args.exclude_samples))
    score_records = records if accuracy_records is None else accuracy_records
    plugin_summary = dict(dataset_plugin.summarize(score_records))
    if accuracy_records is not None:
        plugin_summary.pop("sample_count", None)
        plugin_summary.pop("success_count", None)
    summary.update(plugin_summary)
    if args.backend == "openai-audio":
        # The audio adapter returns a complete JSON transcription, not token
        # events. Synthetic adapter frames cannot establish first-token timing.
        summary["performance_contract"] = "nonstream_asr_v1"
        summary["contract_version"] = 3
        for key in ("ttft_ms", "tpot_ms", "tpot_observed_count", "tpot_missing_count"):
            summary.pop(key, None)
        summary["measurement_policy"].update({
            "observer": "independent-http-client",
            "response_mode": "nonstream",
            "e2e": "rust-client-send-to-drain-v1: wire request send to complete transcription response drain (encoding precedes measurement)",
            "tpot": "unavailable: nonstream response",
            "ttft": "unavailable: nonstream response",
            "request_throughput": "successful measured requests / measured wall seconds",
            "audio_rtf": "per-request E2E seconds / input audio seconds",
            "output_text_characters": "Unicode code points in stripped transcription; not model tokens",
        })
        summary["request_throughput_rps"] = len(run_successes) / wall_s if wall_s else 0.0
        summary["output_text_characters"] = timing_stats(
            len(record.get("prediction", "")) for record in successes
        )
        summary["audio_rtf_observed_count"] = len(audio_rtfs)
        summary["audio_rtf_coverage"] = len(audio_rtfs) / len(records) if records else 0.0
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
        "--graph-name",
        default="send_request",
        help="optional graph name carried by the OpenAI request (default: send_request)",
    )
    parser.add_argument(
        "--task",
        help="optional task extension added to the OpenAI request",
    )
    parser.add_argument(
        "--mode",
        help="optional mode extension added to the OpenAI request",
    )
    parser.add_argument(
        "--output-modality",
        action="append",
        choices=("text", "audio"),
        dest="output_modalities",
        help=(
            "repeat to set requested output modalities; omit to use "
            "the example default"
        ),
    )
    parser.add_argument(
        "--request-layout",
        choices=("input_request", "direct"),
        default="input_request",
        help="place messages under input_request or directly under input_params",
    )
    parser.add_argument(
        "--chat-template-kwargs-json",
        dest="chat_template_kwargs_json",
        help="optional JSON object passed as chat_template_kwargs on OpenAI chat requests",
    )
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--warmup-concurrency", type=int, default=1)
    parser.add_argument("--warmup-samples", choices=("first", "prefix"), default="first")
    parser.add_argument(
        "--prewarmup",
        type=int,
        default=2,
        help="number of warmup requests before evaluation (default: 2; 0 disables)",
    )
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--exclude-sample",
        action="append",
        default=[],
        dest="exclude_samples",
        help="repeatable sample_id to skip and backfill from the deterministic dataset stream",
    )
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument(
        "--request-attempts",
        type=int,
        default=1,
        help="maximum attempts for each measured sample (default: 1)",
    )
    parser.add_argument(
        "--min-duration-s",
        type=float,
        default=None,
        help="optional sustained measured duration floor in seconds; Rust cycles samples in closed loop until reached",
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
    raw_template_kwargs = getattr(args, "chat_template_kwargs_json", None)
    if raw_template_kwargs:
        try:
            parsed_kwargs = json.loads(raw_template_kwargs)
        except json.JSONDecodeError as exc:
            parser.error(f"invalid --chat-template-kwargs-json: {exc}")
        if not isinstance(parsed_kwargs, dict):
            parser.error("--chat-template-kwargs-json must decode to a JSON object")
        args.chat_template_kwargs = parsed_kwargs
    else:
        args.chat_template_kwargs = None
    if (
        args.concurrency < 1
        or args.warmup_concurrency < 1
        or args.prewarmup < 0
        or args.request_attempts < 1
        or args.offset < 0
        or args.judge_sample_count < 0
        or (args.limit is not None and args.limit < 1)
        or (args.min_duration_s is not None and (not math.isfinite(args.min_duration_s) or args.min_duration_s <= 0))
    ):
        parser.error(
            "concurrency >= 1, prewarmup >= 0, request-attempts >= 1, offset >= 0, "
            "judge-sample-count >= 0, limit and min-duration-s must be positive"
        )
    if args.baseline_summary and not args.gate_config:
        parser.error("--baseline-summary requires --gate-config")
    if args.verdict and not args.gate_config:
        parser.error("--verdict requires --gate-config")
    return args


def select_samples(
    dataset_plugin: Any,
    data_root: Path,
    split: str,
    offset: int,
    limit: int | None,
    exclude_samples: Iterable[str] = (),
) -> Iterator[Sample]:
    excluded = {str(sample_id) for sample_id in exclude_samples if str(sample_id)}
    if not excluded:
        yield from dataset_plugin.iter_samples(data_root, split, offset, limit)
        return
    selected = 0
    for sample in dataset_plugin.iter_samples(data_root, split, offset, None):
        if str(sample.sample_id) in excluded:
            continue
        yield sample
        selected += 1
        if limit is not None and selected >= limit:
            return


def main() -> int:
    args = parse_args()
    if backends.requires_served_model(args.backend) and not args.model:
        from omni_flow.utils.client.batch import discover_model
        args.model = discover_model(args.url)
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
        if record.get("timing_identity") != "rust-client-send-to-drain-v1":
            raise SystemExit("resume timing identity differs from the Rust client contract")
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
    sample_iterator = select_samples(
        args.dataset_plugin,
        args.data_root,
        args.split,
        args.offset,
        args.limit,
        args.exclude_samples,
    )
    first_sample = next(sample_iterator, None)
    if first_sample is None:
        raise SystemExit("dataset selection contains no samples")
    prefix = [first_sample]
    if args.warmup_samples == "prefix":
        prefix.extend(islice(sample_iterator, max(0, args.prewarmup - 1)))
    # All input encoding and dataset reads precede the single Rust batch.
    # Python evaluates completed raw events; it never schedules measured IO.
    from omni_flow.utils.client import batch as native_client
    samples = [sample for sample in chain(prefix, sample_iterator)
               if sample.sample_id not in completed_ids]
    if not samples:
        raise SystemExit("no uncompleted samples in selection")
    audio = args.backend == "openai-audio"
    def prepare(sample):
        return native_client.http_spec(args.url, make_payload(args, sample), audio=audio)
    specs = []
    retry_adapter = getattr(args.dataset_plugin, "adapt_retry_sample", None)
    for sample in samples:
        spec = prepare(sample)
        spec["retry_bodies"], spec["empty_output_retry_bodies"] = [], []
        if args.request_attempts > 1 and not audio:
            spec["empty_output_json_pointers"] = ["/choices/0/delta/content"]
        for attempt in range(1, args.request_attempts):
            spec["retry_bodies"].append(spec["body"] if audio else prepare(sample)["body"])
            alternate = retry_adapter(sample, attempt=attempt, backend=args.backend,
                model_profile=args.model_profile,
                previous_result=InferenceResult(False, error="no generated text received")) if callable(retry_adapter) else sample
            spec["empty_output_retry_bodies"].append(spec["body"] if audio else prepare(alternate)["body"])
        specs.append(spec)
    warmup_specs = [prepare(prefix[index % len(prefix)]) for index in range(args.prewarmup)]
    native_directory=native_client.invocation_directory(output.with_suffix(".native"))
    effective_warmup_concurrency = min(args.warmup_concurrency, args.concurrency)
    raw = native_client.run_batch(specs, warmup_specs, concurrency=args.concurrency,
        warmup_concurrency=effective_warmup_concurrency, timeout_s=args.timeout,
        directory=native_directory, min_duration_s=args.min_duration_s)
    args.warmup_records = [native_client.openai_result(row, audio=audio) for row in raw["warmup"]]
    output.with_suffix(".warmup.json").write_text(json.dumps({
        "count": args.prewarmup, "concurrency": effective_warmup_concurrency,
        "selection": args.warmup_samples, "schedule": raw["warmup_schedule"],
        "records": args.warmup_records, "timing_identity": native_client.TIMING_IDENTITY,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    sample_by_id = {f"requests-{index}": sample for index, sample in enumerate(samples)}
    run_records = []
    native_values = []
    with output.open("a", encoding="utf-8") as result_file:
        for row in raw["requests"]:
            template_key = row.get("template_id") or row["id"]
            pass_index = int(row.get("pass_index") or 0)
            sample = sample_by_id[template_key]
            value = native_client.openai_result(row, audio=audio)
            native_values.append(value)
            result = InferenceResult(**{key: value[key] for key in
                ("ok", "prediction", "status", "ttft_ms", "tpot_ms", "e2e_ms", "output_tokens", "output_events", "error", "completed", "initial_frames")})
            record = record_for(args.service, args.dataset, args.model_profile, args.dataset_plugin, sample, result)
            if args.min_duration_s is not None:
                record["template_sample_id"] = str(sample.sample_id)
                record["pass_index"] = pass_index
                if pass_index > 0:
                    record["sample_id"] = f"{sample.sample_id}#p{pass_index}"
            record.update(timing_identity=native_client.TIMING_IDENTITY, native_request_id=row["id"],
                          native_attempt_count=1+len(row["attempts"]), raw_events_file=raw["raw_events_file"])
            record_by_id[str(record["sample_id"])] = record
            run_records.append(record)
            result_file.write(json.dumps(record, ensure_ascii=False) + "\n")
    records = list(record_by_id.values())
    by_pass: dict[int, list[dict[str, Any]]] = {}
    accuracy_records: list[dict[str, Any]] | None = None
    complete_pass_indices: list[int] = []
    if args.min_duration_s is not None:
        for rec in run_records:
            by_pass.setdefault(int(rec.get("pass_index", 0)), []).append(rec)
        complete_pass_indices = sorted(
            pass_idx for pass_idx, pass_rows in by_pass.items() if len(pass_rows) == len(samples)
        )
        if complete_pass_indices:
            accuracy_records = [
                rec for pass_idx in complete_pass_indices for rec in by_pass[pass_idx]
            ]
    report = summarize(
        args,
        args.dataset_plugin,
        records,
        native_client.measured_wall_s(raw),
        run_records,
        accuracy_records=accuracy_records,
    )
    if args.min_duration_s is not None:
        pass_scores: dict[int, float] = {}
        for p_idx, p_recs in sorted(by_pass.items()):
            if len(p_recs) < len(samples):
                continue
            p_sum = args.dataset_plugin.summarize(p_recs)
            metric_name = p_sum.get("metric")
            score_val = p_sum.get("score")
            if score_val is None and metric_name and isinstance(p_sum.get(metric_name), (int, float)):
                score_val = float(p_sum[metric_name])
            if isinstance(score_val, (int, float)) and not isinstance(score_val, bool):
                pass_scores[p_idx] = float(score_val)
        first_pass_by_tpl = {
            str(rec.get("template_sample_id", rec["sample_id"])): rec
            for rec in by_pass.get(0, [])
        }
        repeated = [rec for rec in run_records if int(rec.get("pass_index", 0)) > 0]
        pred_matches = 0
        correct_matches = 0
        comparable_correct = 0
        for rec in repeated:
            base = first_pass_by_tpl.get(str(rec.get("template_sample_id", "")))
            if base is None:
                continue
            if rec.get("prediction") == base.get("prediction"):
                pred_matches += 1
            if rec.get("correct") is not None and base.get("correct") is not None:
                comparable_correct += 1
                if rec.get("correct") == base.get("correct"):
                    correct_matches += 1
        first_score = pass_scores.get(0)
        final_score = pass_scores[max(pass_scores)] if pass_scores else None
        min_score = min(pass_scores.values()) if pass_scores else None
        max_score = max(pass_scores.values()) if pass_scores else None
        report["sustained_duration_policy"] = {
            "min_duration_s": float(args.min_duration_s),
            "template_sample_count": len(samples),
            "measured_request_count": len(run_records),
            "completed_passes": (max(by_pass) + 1) if by_pass else 0,
            "complete_pass_count": len(complete_pass_indices),
            "wall_time_s": report["wall_time_s"],
        }
        report["concurrent_correctness"] = {
            "first_pass_score": first_score,
            "overall_score": report.get("score"),
            "pass_count": len(by_pass),
            "complete_pass_count": len(complete_pass_indices),
            "min_pass_score": min_score,
            "max_pass_score": max_score,
            "final_pass_score": final_score,
            "max_pass_score_drop": (
                round(first_score - min_score, 6)
                if first_score is not None and min_score is not None
                else None
            ),
            "repeated_sample_count": len(repeated),
            "prediction_exact_match_rate": (
                round(pred_matches / len(repeated), 6) if repeated else None
            ),
            "correctness_agreement_rate": (
                round(correct_matches / comparable_correct, 6) if comparable_correct else None
            ),
        }
    report.update(timing_identity=native_client.TIMING_IDENTITY, timing_boundaries=native_client.TIMING_BOUNDARIES,
                  raw_events_file=raw["raw_events_file"], client_runtime="rust",
                  initialization_ms=raw["initialization_ns"]/1e6, cleanup_ms=raw["cleanup_ns"]/1e6,
                  lifecycle_errors=raw["errors"], native_passed=raw["passed"], resumed_success_count=len(completed_ids))
    report["passed"] = raw["passed"] and all(value["ok"] for value in args.warmup_records) and report["success_count"] == report["sample_count"]
    report["not_started_request_count"] = raw["not_started_request_count"]
    measured_count = raw["requested_count"] if args.min_duration_s is not None else len(samples)
    report["native_client"] = command_report(raw, native_values, args.warmup_records,
        requests=measured_count, concurrency=args.concurrency, warmup=args.prewarmup,
        warmup_concurrency=effective_warmup_concurrency,
        directory=native_directory, metrics=(), allow_partial_metrics=True)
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
            from omni_flow.ci.benchmark.utils.gate import (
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
        and raw["passed"] and all(value["ok"] for value in args.warmup_records)
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
