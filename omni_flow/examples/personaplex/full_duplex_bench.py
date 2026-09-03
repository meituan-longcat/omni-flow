#!/usr/bin/env python3
"""Replay a deterministic FullDuplexBench v1 subset against PersonaPlex.

The benchmark inputs are streamed on their original wall clock.  Outputs retain
the same clock, so the open, timing-based FullDuplexBench metrics can be derived
without collapsing the interaction into an utterance-at-a-time request.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


CASUAL_PERSONA = "You enjoy having a good conversation."
TEACHER_PERSONA = (
    "You are a wise and friendly teacher. Answer questions or provide advice "
    "in a clear and engaging way."
)
CATEGORIES = (
    "synthetic_pause_handling",
    "candor_pause_handling",
    "icc_backchannel",
    "candor_turn_taking",
    "synthetic_user_interruption",
)


@dataclass(frozen=True)
class Sample:
    sequence: int
    category: str
    sample_id: str
    source_dir: Path


def natural_key(value: str) -> tuple[tuple[int, Any], ...]:
    parts: list[tuple[int, Any]] = []
    current = ""
    digit = value[:1].isdigit()
    for character in value:
        if character.isdigit() == digit:
            current += character
            continue
        parts.append((0, int(current)) if digit else (1, current))
        current = character
        digit = character.isdigit()
    if current:
        parts.append((0, int(current)) if digit else (1, current))
    return tuple(parts)


def select_samples(dataset_root: Path, limit: int) -> list[Sample]:
    pools: dict[str, list[Path]] = {}
    for category in CATEGORIES:
        category_root = dataset_root / "v1.0" / category
        values = [
            path
            for path in category_root.iterdir()
            if path.is_dir() and (path / "input.wav").is_file()
        ]
        pools[category] = sorted(values, key=lambda path: natural_key(path.name))
        if not values:
            raise ValueError(f"FullDuplexBench category has no samples: {category_root}")

    selected: list[Sample] = []
    offsets = {category: 0 for category in CATEGORIES}
    while len(selected) < limit:
        progressed = False
        for category in CATEGORIES:
            offset = offsets[category]
            if offset >= len(pools[category]) or len(selected) >= limit:
                continue
            source_dir = pools[category][offset]
            offsets[category] += 1
            selected.append(
                Sample(len(selected), category, source_dir.name, source_dir)
            )
            progressed = True
        if not progressed:
            break
    if len(selected) != limit:
        raise ValueError(
            f"requested {limit} FullDuplexBench samples, found only {len(selected)}"
        )
    return selected


def load_pcm(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as source:
        channels = source.getnchannels()
        sample_width = source.getsampwidth()
        sample_rate = source.getframerate()
        frames = source.readframes(source.getnframes())
    if sample_width == 2:
        pcm = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    elif sample_width == 4:
        pcm = np.frombuffer(frames, dtype="<f4").astype(np.float32)
    else:
        raise ValueError(f"unsupported WAV sample width {sample_width}: {path}")
    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1)
    return pcm, sample_rate


def speech_segments(path: Path) -> tuple[list[tuple[float, float]], float]:
    """Return deterministic energy-VAD segments on the output clock."""
    pcm, sample_rate = load_pcm(path)
    duration = pcm.size / sample_rate
    frame_samples = max(1, round(sample_rate * 0.02))
    frame_count = math.ceil(pcm.size / frame_samples)
    padded = np.pad(pcm, (0, frame_count * frame_samples - pcm.size))
    rms = np.sqrt(np.mean(np.square(padded.reshape(frame_count, frame_samples)), axis=1))
    active = rms >= max(0.006, float(np.percentile(rms, 90)) * 0.12)

    # Bridge gaps up to 200 ms and discard bursts shorter than 100 ms.  These
    # constants are fixed in the artifact to make baseline comparisons stable.
    bridge = 10
    active_indexes = np.flatnonzero(active)
    if active_indexes.size:
        for left, right in zip(active_indexes[:-1], active_indexes[1:]):
            if right - left <= bridge + 1:
                active[left : right + 1] = True
    segments: list[tuple[float, float]] = []
    start: int | None = None
    for index, enabled in enumerate(np.append(active, False)):
        if enabled and start is None:
            start = index
        elif not enabled and start is not None:
            if index - start >= 5:
                segments.append(
                    (start * frame_samples / sample_rate, index * frame_samples / sample_rate)
                )
            start = None
    return segments, duration


def event_end(sample: Sample) -> float | None:
    if sample.category == "candor_turn_taking":
        path, field = sample.source_dir / "turn_taking.json", "timestamp"
    elif sample.category == "synthetic_user_interruption":
        path, field = sample.source_dir / "interrupt.json", "timestamp"
    else:
        return None
    value = json.loads(path.read_text(encoding="utf-8"))[0][field]
    return float(value[-1])


def score_sample(sample: Sample, output_wav: Path) -> dict[str, Any]:
    segments, output_duration = speech_segments(output_wav)
    long_turn = any(end - start > 3.0 for start, end in segments)
    result: dict[str, Any] = {
        "speech_segments": [[start, end] for start, end in segments],
        "output_duration_s": output_duration,
        "turn_over": float(long_turn),
        "backchannel_frequency_hz": (
            sum(end - start <= 3.0 for start, end in segments) / output_duration
            if output_duration
            else 0.0
        ),
    }
    boundary = event_end(sample)
    if boundary is not None:
        onsets = [start for start, _ in segments if start >= boundary]
        result["event_end_s"] = boundary
        result["post_event_turn_over"] = float(bool(onsets))
        result["response_latency_s"] = max(0.0, onsets[0] - boundary) if onsets else None
    return result


def run_sample(args: argparse.Namespace, sample: Sample) -> dict[str, Any]:
    output_dir = args.output_dir / sample.category / sample.sample_id
    output_dir.mkdir(parents=True, exist_ok=True)
    output_wav = output_dir / "output.wav"
    metrics_json = output_dir / "request_metrics.json"
    persona = TEACHER_PERSONA if sample.category == "synthetic_user_interruption" else CASUAL_PERSONA
    command = [
        sys.executable,
        str(Path(__file__).with_name("request.py")),
        "--url",
        args.url,
        "--input",
        str(sample.source_dir / "input.wav"),
        "--output",
        str(output_wav),
        "--result-json",
        str(metrics_json),
        "--persona",
        persona,
        "--voice",
        args.voice,
        "--tail-seconds",
        str(args.tail_seconds),
        "--require-text",
    ]
    started = time.monotonic()
    completed = subprocess.run(
        command,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=args.request_timeout,
        check=False,
        env=os.environ.copy(),
    )
    record: dict[str, Any] = {
        "sequence": sample.sequence,
        "category": sample.category,
        "sample_id": sample.sample_id,
        "input_wav": str(sample.source_dir / "input.wav"),
        "output_wav": str(output_wav),
        "duration_ms": (time.monotonic() - started) * 1000.0,
        "returncode": completed.returncode,
        "passed": completed.returncode == 0 and output_wav.is_file(),
        "persona": persona,
        "stdout": completed.stdout[-4096:],
        "stderr": completed.stderr[-4096:],
    }
    if record["passed"]:
        record.update(score_sample(sample, output_wav))
    return record


def mean(records: list[dict[str, Any]], field: str) -> float:
    values = [float(record[field]) for record in records if record.get(field) is not None]
    return sum(values) / len(values) if values else 0.0


def summarize(records: list[dict[str, Any]], elapsed_s: float) -> dict[str, Any]:
    passed = [record for record in records if record["passed"]]
    by_category = {
        category: [record for record in passed if record["category"] == category]
        for category in CATEGORIES
    }
    category_metrics: dict[str, Any] = {}
    for category, values in by_category.items():
        category_metrics[category] = {
            "count": len(values),
            "turn_over_rate": mean(values, "turn_over"),
            "post_event_turn_over_rate": mean(values, "post_event_turn_over"),
            "response_latency_s": mean(values, "response_latency_s"),
            "backchannel_frequency_hz": mean(values, "backchannel_frequency_hz"),
        }
    components = [
        1.0 - category_metrics["synthetic_pause_handling"]["turn_over_rate"],
        1.0 - category_metrics["candor_pause_handling"]["turn_over_rate"],
        1.0 - category_metrics["icc_backchannel"]["turn_over_rate"],
        category_metrics["candor_turn_taking"]["post_event_turn_over_rate"],
        category_metrics["synthetic_user_interruption"]["post_event_turn_over_rate"],
    ]
    return {
        "schema_version": "1.0",
        "benchmark": "FullDuplexBench-v1.0",
        "scoring_profile": "fdb-v1-audio-timing-v1",
        "sample_count": len(records),
        "success_count": len(passed),
        "transport_success_rate": len(passed) / len(records) if records else 0.0,
        "fdb_v1_audio_timing_score": sum(components) / len(components),
        "category_metrics": category_metrics,
        "request_throughput_rps": len(passed) / elapsed_s if elapsed_s else 0.0,
        "elapsed_s": elapsed_s,
        "results": records,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--summary", required=True, type=Path)
    parser.add_argument("--url", default="ws://127.0.0.1:8181/v1/realtime")
    parser.add_argument("--limit", type=int, default=48)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--tail-seconds", type=float, default=5.0)
    parser.add_argument("--request-timeout", type=float, default=1200.0)
    parser.add_argument("--voice", default="NATF2.pt")
    args = parser.parse_args()
    if args.limit <= 0 or args.concurrency <= 0:
        parser.error("--limit and --concurrency must be positive")
    return args


def main() -> int:
    args = parse_args()
    samples = select_samples(args.dataset_root.expanduser().resolve(), args.limit)
    args.output_dir = args.output_dir.expanduser().resolve()
    args.summary = args.summary.expanduser().resolve()
    started = time.monotonic()
    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures = {executor.submit(run_sample, args, sample): sample for sample in samples}
        for future in as_completed(futures):
            sample = futures[future]
            try:
                record = future.result()
            except Exception as error:
                record = {
                    "sequence": sample.sequence,
                    "category": sample.category,
                    "sample_id": sample.sample_id,
                    "passed": False,
                    "error": f"{type(error).__name__}: {error}",
                }
            records.append(record)
            print(
                f"[{len(records)}/{len(samples)}] {sample.category}/{sample.sample_id} "
                f"passed={record['passed']}",
                flush=True,
            )
    records.sort(key=lambda value: int(value["sequence"]))
    report = summarize(records, time.monotonic() - started)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.summary.with_name(f".{args.summary.name}.tmp.{os.getpid()}")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, args.summary)
    print(
        json.dumps(
            {key: value for key, value in report.items() if key != "results"},
            sort_keys=True,
        )
    )
    return 0 if len(records) == report["success_count"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
