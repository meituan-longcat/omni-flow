#!/usr/bin/env python3
"""Shared image-generation runner and pairwise-judge artifact helpers."""

from __future__ import annotations

from omni_flow.ci.benchmark.native_report import command_report

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

try:
    from omni_flow.ci.benchmark.utils import image_generation_backends as backends
except ModuleNotFoundError:  # Direct execution by an absolute script path.
    repository_root = Path(__file__).resolve().parents[4]
    sys.path.insert(0, str(repository_root))
    from omni_flow.ci.benchmark.utils import image_generation_backends as backends


DEFAULT_DATA_ROOT = Path(
    os.environ.get(
        "OMNI_FLOW_BENCHMARK_DATA_ROOT",
        "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-hldy-nlp/IA/xiaobin14/benchmark",
    )
)


def default_output_dir(dataset: str, run_name: str, local_directory: Path) -> Path:
    """Follow the repository's CI/local result-directory convention."""

    artifact_root = os.environ.get("OMNI_FLOW_CI_ARTIFACT_DIR") or os.environ.get(
        "CI_ARTIFACT_DIR"
    )
    if artifact_root:
        return Path(artifact_root).expanduser() / "benchmark" / dataset / run_name
    return local_directory / "result" / run_name


@dataclass(frozen=True)
class GenerationSample:
    sample_id: str
    prompt: str
    metadata: dict[str, str]
    input_images: tuple[Path, ...] = ()


SamplePreparer = Callable[[list[GenerationSample], Path], list[GenerationSample]]


def select_samples(
    samples: list[GenerationSample],
    *,
    offset: int,
    limit: int | None,
    repeat_to_limit: bool = False,
) -> list[GenerationSample]:
    available = samples[offset:]
    if not available:
        raise ValueError("benchmark selection contains no samples")
    selected = available if limit is None else available[:limit]
    if repeat_to_limit and limit is not None:
        occurrences: dict[str, int] = {sample.sample_id: 0 for sample in selected}
        while len(selected) < limit:
            sample = available[len(selected) % len(available)]
            occurrences[sample.sample_id] = occurrences.get(sample.sample_id, 0) + 1
            selected.append(
                GenerationSample(
                    sample_id=(
                        f"{sample.sample_id}--repeat-"
                        f"{occurrences[sample.sample_id]:04d}"
                    ),
                    prompt=sample.prompt,
                    metadata=sample.metadata,
                    input_images=sample.input_images,
                )
            )
    ids = [sample.sample_id for sample in selected]
    if len(ids) != len(set(ids)):
        raise ValueError("benchmark selection contains duplicate sample IDs")
    return selected


def selection_contract(
    dataset: str, samples: list[GenerationSample], seed_base: int
) -> dict[str, Any]:
    """Build the immutable sample contract shared by baseline and candidate."""

    return {
        "schema_version": "1.0",
        "dataset": dataset,
        "sample_count": len(samples),
        "seed_base": seed_base,
        "samples": [
            {
                "sample_id": sample.sample_id,
                "prompt": sample.prompt,
                "metadata": sample.metadata,
                "seed": seed_for(sample.sample_id, seed_base),
            }
            for sample in samples
        ],
    }


def select_from_manifest(
    path: Path,
    *,
    dataset: str,
    available_samples: list[GenerationSample],
    seed_base: int,
) -> list[GenerationSample]:
    """Resolve an exact baseline selection and reject any dataset drift."""

    source = path.expanduser().resolve(strict=True)
    payload = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != "1.0":
        raise ValueError(f"invalid selection manifest schema: {source}")
    if payload.get("dataset") != dataset:
        raise ValueError(
            f"selection manifest dataset differs: expected={dataset!r}, "
            f"actual={payload.get('dataset')!r}"
        )
    if payload.get("seed_base") != seed_base:
        raise ValueError(
            "selection manifest seed_base differs: "
            f"expected={seed_base}, actual={payload.get('seed_base')!r}"
        )
    rows = payload.get("samples")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"selection manifest has no samples: {source}")
    if payload.get("sample_count") != len(rows):
        raise ValueError(f"selection manifest sample_count mismatch: {source}")

    available = {sample.sample_id: sample for sample in available_samples}
    selected: list[GenerationSample] = []
    seen: set[str] = set()
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"selection manifest row {index + 1} is not an object")
        sample_id = str(row.get("sample_id") or "")
        if not sample_id or sample_id in seen:
            raise ValueError(
                f"selection manifest sample ID is empty or duplicated: {sample_id!r}"
            )
        seen.add(sample_id)
        sample = available.get(sample_id)
        if sample is None:
            match = re.fullmatch(r"(.+)--repeat-(\d{4})", sample_id)
            original = available.get(match.group(1)) if match else None
            if original is not None:
                sample = GenerationSample(
                    sample_id=sample_id,
                    prompt=original.prompt,
                    metadata=original.metadata,
                    input_images=original.input_images,
                )
        if sample is None:
            raise ValueError(
                f"selection sample is missing from the dataset: {sample_id}"
            )
        expected = {
            "sample_id": sample.sample_id,
            "prompt": sample.prompt,
            "metadata": sample.metadata,
            "seed": seed_for(sample.sample_id, seed_base),
        }
        if row != expected:
            raise ValueError(f"selection sample changed in the dataset: {sample_id}")
        selected.append(sample)
    return selected


def seed_for(sample_id: str, seed_base: int) -> int:
    digest = hashlib.sha256(sample_id.encode("utf-8")).digest()
    return (seed_base + int.from_bytes(digest[:4], "big")) % (2**31)




def generation_identity(args: argparse.Namespace) -> dict[str, int | float | str]:
    return {
        "height": args.height,
        "width": args.width,
        "steps": args.steps,
        "guidance_scale": args.guidance_scale,
        "seed_base": args.seed_base,
        "task": args.task,
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def image_records(paths: tuple[Path, ...]) -> list[dict[str, str]]:
    return [
        {"path": str(path.resolve()), "sha256": sha256_file(path)} for path in paths
    ]


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def metric_summary(values: Iterable[float]) -> dict[str, float | int]:
    selected = [float(value) for value in values]
    if not selected:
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
        "count": len(selected),
        "mean": statistics.fmean(selected),
        "min": min(selected),
        "max": max(selected),
        "p50": percentile(selected, 0.50),
        "p95": percentile(selected, 0.95),
        "p99": percentile(selected, 0.99),
    }


def atomic_write_json(path: Path, payload: Any) -> None:
    atomic_write_text(
        path, json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )


def atomic_write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    atomic_write_text(
        path,
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
        ),
    )


def atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"invalid JSONL at {path}:{line_number}: {error}"
            ) from error
        if not isinstance(value, dict):
            raise ValueError(f"JSONL row at {path}:{line_number} is not an object")
        rows.append(value)
    return rows


def valid_resume_record(
    record: dict[str, Any], sample: GenerationSample, args: argparse.Namespace
) -> bool:
    if not record.get("ok") or record.get("dataset") != args.dataset:
        return False
    if record.get("prompt") != sample.prompt:
        return False
    if record.get("seed") != seed_for(sample.sample_id, args.seed_base):
        return False
    if record.get("generation") != generation_identity(args):
        return False
    if args.task == "auto_split" and not str(
        record.get("output_text") or ""
    ).strip():
        return False
    if record.get("input_images") != image_records(sample.input_images):
        return False
    path = Path(str(record.get("path") or ""))
    if not path.is_file() or record.get("sha256") != sha256_file(path):
        return False
    return True


def run_configuration(
    args: argparse.Namespace, samples: list[GenerationSample]
) -> dict[str, Any]:
    prompt_contract = [
        {"sample_id": sample.sample_id, "prompt": sample.prompt} for sample in samples
    ]
    prompt_sha256 = hashlib.sha256(
        json.dumps(
            prompt_contract,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    return {
        "schema_version": "1.0",
        "timing_identity": "rust-client-send-to-drain-v1",
        "dataset": args.dataset,
        "run_name": args.run_name,
        "backend": args.backend,
        "url": args.url,
        "sample_ids": [sample.sample_id for sample in samples],
        "prompt_contract_sha256": prompt_sha256,
        "selection_contract_sha256": hashlib.sha256(
            json.dumps(
                selection_contract(args.dataset, samples, args.seed_base),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest(),
        "generation": generation_identity(args),
        "timeout_s": args.timeout,
        "concurrency": args.concurrency,
        "warmup_count": args.warmup,
        "repeat_to_limit": bool(getattr(args, "repeat_to_limit", False)),
    }


def run(
    args: argparse.Namespace,
    available_samples: list[GenerationSample],
    prepare_samples: SamplePreparer | None = None,
) -> int:
    backend = backends.get_backend(args.backend)
    output_dir = args.output_dir.expanduser().resolve()
    records_path = output_dir / "generation-results.jsonl"
    summary_path = output_dir / "summary.json"
    judge_samples_path = output_dir / "generated-samples.jsonl"
    configuration_path = output_dir / "run-config.json"
    selection_path = output_dir / "selection.json"
    progress_path = output_dir / "progress.json"
    if output_dir.exists() and not args.resume:
        raise FileExistsError(
            f"output directory already exists: {output_dir}; use --resume or another path"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    image_dir = output_dir / "images"
    image_dir.mkdir(exist_ok=True)

    samples = (
        select_from_manifest(
            args.selection_manifest,
            dataset=args.dataset,
            available_samples=available_samples,
            seed_base=args.seed_base,
        )
        if args.selection_manifest is not None
        else select_samples(
            available_samples,
            offset=args.offset,
            limit=args.limit,
            repeat_to_limit=bool(getattr(args, "repeat_to_limit", False)),
        )
    )
    contract = selection_contract(args.dataset, samples, args.seed_base)
    if selection_path.exists():
        if json.loads(selection_path.read_text(encoding="utf-8")) != contract:
            raise ValueError("selection differs from the existing selection.json")
    else:
        atomic_write_json(selection_path, contract)
    if prepare_samples is not None:
        prepared = prepare_samples(samples, output_dir / "inputs")
        expected = [
            (sample.sample_id, sample.prompt, sample.metadata) for sample in samples
        ]
        actual = [
            (sample.sample_id, sample.prompt, sample.metadata) for sample in prepared
        ]
        if actual != expected:
            raise ValueError("sample preparation changed the benchmark selection")
        samples = prepared
    configuration = run_configuration(args, samples)
    if configuration_path.exists():
        previous_configuration = json.loads(
            configuration_path.read_text(encoding="utf-8")
        )
        if previous_configuration != configuration:
            raise ValueError(
                "resume configuration differs from the existing run-config.json"
            )
    else:
        atomic_write_json(configuration_path, configuration)
    previous_progress = (
        json.loads(progress_path.read_text(encoding="utf-8"))
        if args.resume and progress_path.exists()
        else {}
    )
    prior_wall_time_s = float(previous_progress.get("wall_time_s") or 0.0)
    old_records = {str(row.get("sample_id")): row for row in read_jsonl(records_path)}
    records: dict[str, dict[str, Any]] = {}
    pending_samples: list[GenerationSample] = []
    for sample in samples:
        previous = old_records.get(sample.sample_id)
        if args.resume and previous and valid_resume_record(previous, sample, args):
            records[sample.sample_id] = previous
        else:
            pending_samples.append(sample)

    from omni_flow.utils.client import batch as native_client
    measured, warmup_records, raw, native_report = [], [], None, None
    if pending_samples:
        if not callable(getattr(backend, "payload", None)) or not callable(getattr(backend, "evaluate_native", None)):
            raise TypeError("generation adapters must prepare wire payloads and evaluate native events; Python generate callbacks are not a benchmark runtime")
        model = getattr(args, "served_model", None) or getattr(backend, "model", None) or native_client.discover_model(args.url)
        def prepare(sample, phase):
            request = backends.GenerationRequest(prompt=sample.prompt,
                session_id=f"{args.run_name}-{phase}-{sample.sample_id}", height=args.height, width=args.width,
                steps=args.steps, guidance_scale=args.guidance_scale, seed=seed_for(sample.sample_id,args.seed_base),
                timeout_s=args.timeout, task=args.task, input_images=sample.input_images)
            payload = backends.graph_envelope_to_chat(backend.payload(request), args.url, model=model)
            return native_client.http_spec(args.url, payload)
        warm_samples = [pending_samples[index % len(pending_samples)] for index in range(args.warmup)]
        native_directory=native_client.invocation_directory(output_dir / "native")
        raw = native_client.run_batch([prepare(sample, "measured") for sample in pending_samples],
            [prepare(sample, "warmup") for sample in warm_samples], concurrency=args.concurrency,
            warmup_concurrency=1, timeout_s=args.timeout, directory=native_directory)
        def evaluate(sample, row, phase, target):
            record = dict(dataset=args.dataset, sample_id=sample.sample_id, prompt=sample.prompt, reference=sample.prompt,
                seed=seed_for(sample.sample_id,args.seed_base), phase=phase, ok=False,
                e2e_ms=(row["drained_ns"]-row["start_ns"])/1e6, path=str(target.resolve()),
                error="", metadata=sample.metadata, input_images=image_records(sample.input_images),
                generation=generation_identity(args), timing_identity=native_client.TIMING_IDENTITY)
            try:
                result = backend.evaluate_native(row, target)
                if args.task == "generate" and (result.width,result.height) != (args.width,args.height):
                    raise ValueError("generated image dimensions differ from the benchmark contract")
                record.update(ok=True, ttft_ms=result.ttft_ms, media_bytes=result.media_bytes,
                    width=result.width,height=result.height,output_text=result.output_text,sha256=sha256_file(target))
            except Exception as error:
                record.update(error=f"{type(error).__name__}: {error}")
            return record
        for row in raw["warmup"]:
            index = int(row["id"].rsplit("-",1)[1])
            target = output_dir / "warmup" / f"warmup-{index:03d}.png"
            warmup_records.append(evaluate(warm_samples[index],row,"warmup",target))
        for row in raw["requests"]:
            index = int(row["id"].rsplit("-",1)[1]);sample=pending_samples[index]
            record = evaluate(sample,row,"measured",image_dir / f"{sample.sample_id}.png")
            records[sample.sample_id] = record;measured.append(record)
        native_report = command_report(raw, measured, warmup_records,
            requests=len(pending_samples),concurrency=args.concurrency,warmup=args.warmup,warmup_concurrency=1,
            directory=native_directory,metrics=())
        atomic_write_jsonl(records_path,(records[sample.sample_id] for sample in samples if sample.sample_id in records))
    wall_time_s = prior_wall_time_s + (native_client.measured_wall_s(raw) if raw else 0.0)

    ordered = [
        records[sample.sample_id] for sample in samples if sample.sample_id in records
    ]
    successes = [record for record in ordered if record.get("ok")]
    judge_rows = [
        {
            "sample_id": record["sample_id"],
            "path": os.path.relpath(record["path"], judge_samples_path.parent),
            "reference": record["reference"],
            "prompt": record["prompt"],
            "output_text": record["output_text"],
            "input_paths": [
                os.path.relpath(item["path"], judge_samples_path.parent)
                for item in record["input_images"]
            ],
            "metadata": record["metadata"],
        }
        for record in successes
    ]
    atomic_write_jsonl(judge_samples_path, judge_rows)
    summary = {
        "schema_version": "1.0",
        "dataset": args.dataset,
        "run_name": args.run_name,
        "sample_count": len(samples),
        "success_count": len(successes),
        "failure_count": len(samples) - len(successes),
        "success_rate": len(successes) / len(samples),
        "concurrency": args.concurrency,
        "warmup_count": args.warmup,
        "warmup_success_count": sum(row["ok"] for row in warmup_records),
        "warmup_failure_count": sum(not row["ok"] for row in warmup_records),
        "warmup_excluded_from_measurement": True,
        "measurement_policy": {
            "warmup_excluded_from_samples": True,
            "warmup_excluded_from_wall_time": True,
            "measured_request_count": len(samples),
            "measured_concurrency": args.concurrency,
        },
        "measured_request_count": len(samples),
        "invocation_request_count": len(measured),
        "resumed_success_count": len(samples) - len(pending_samples),
        "wall_time_s": wall_time_s,
        "request_throughput_rps": len(successes) / wall_time_s if wall_time_s else 0.0,
        "request_duration_ms": metric_summary(record["e2e_ms"] for record in successes),
        "generated_media_bytes": metric_summary(
            record["media_bytes"] for record in successes
        ),
        "input_image_count_distribution": {
            str(count): sum(
                1 for sample in samples if len(sample.input_images) == count
            )
            for count in sorted({len(sample.input_images) for sample in samples})
        },
        "generation": generation_identity(args),
        "generation_results": str(records_path),
        "generated_samples": str(judge_samples_path),
        "run_configuration": str(configuration_path),
        "selection_manifest": str(selection_path),
    }
    summary.update(timing_identity=native_client.TIMING_IDENTITY, timing_boundaries=native_client.TIMING_BOUNDARIES,
                   client_runtime="rust", passed=len(successes)==len(samples) and (native_report is None or native_report["passed"]))
    if native_report is not None:
        summary["native_client"] = native_report
    atomic_write_json(summary_path, summary)
    atomic_write_json(
        progress_path,
        {
            "schema_version": "1.0",
            "completed_count": len(ordered),
            "wall_time_s": wall_time_s,
        },
    )
    print(
        f"[result] samples={len(samples)} success={len(successes)} "
        f"throughput={summary['request_throughput_rps']:.6f} req/s\n"
        f"[saved] {records_path}\n[saved] {judge_samples_path}\n[saved] {summary_path}",
        flush=True,
    )
    return 0 if summary["passed"] else 1


def add_runner_arguments(parser: argparse.ArgumentParser) -> None:
    """Add options shared by all image-generation benchmark entry points."""

    parser.add_argument(
        "--url",
        default=os.environ.get(
            "OMNI_CI_SERVICE_ENDPOINT", "http://127.0.0.1:8181/v1/chat/completions"
        ),
    )
    parser.add_argument(
        "--backend", choices=sorted(backends.BACKENDS), default="openai"
    )
    parser.add_argument(
        "--task", choices=("generate", "auto_split"), default="generate"
    )
    parser.add_argument("--served-model", help="explicit served model ID; skips /v1/models discovery")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--limit", type=int, default=128)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument(
        "--repeat-to-limit",
        action="store_true",
        help="cycle deterministically through the selected dataset to emit exactly limit requests",
    )
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--guidance-scale", type=float, default=2.5)
    parser.add_argument("--seed-base", type=int, default=42)
    parser.add_argument(
        "--selection-manifest",
        type=Path,
        help="frozen baseline selection.json; overrides offset/limit selection",
    )
    parser.add_argument("--timeout", type=float, default=1800.0)
    parser.add_argument("--resume", action="store_true")


def validate_runner_arguments(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> None:
    """Validate shared generation-runner options after argument parsing."""

    if (
        args.limit < 1
        or args.offset < 0
        or args.concurrency < 1
        or args.warmup < 0
        or args.height < 1
        or args.width < 1
        or args.steps < 1
        or args.timeout <= 0
    ):
        parser.error(
            "limit, concurrency, dimensions, steps and timeout must be positive; "
            "offset and warmup must be non-negative"
        )
