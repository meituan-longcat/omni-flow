#!/usr/bin/env python3
"""Replay a deterministic FullDuplexBench v1 subset against PersonaPlex.

The benchmark inputs are streamed on their original wall clock.  Outputs retain
the same clock, so the open, timing-based FullDuplexBench metrics can be derived
without collapsing the interaction into an utterance-at-a-time request.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import wave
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
EVENT_TIMING_PROFILE = "fdb-v1-event-timing-v2"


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


def event_timing_v2(
    sample: Sample, segments: list[tuple[float, float]], output_duration: float,
) -> dict[str, Any]:
    """Annotation-scoped acoustic observations; these do not establish semantics."""
    sources = {}
    epsilon = 1e-8  # Ignore floating-point noise, far below the 20ms VAD grid.

    def overlap_seconds(start: float, end: float, left: float, right: float) -> float:
        overlap = min(end, right) - max(start, left)
        return overlap if overlap > epsilon else 0.0

    def intervals(filename: str) -> list[tuple[float, float]]:
        path = sample.source_dir / filename
        raw = path.read_bytes()
        records = json.loads(raw)
        if not isinstance(records, list) or not records:
            raise ValueError(f"empty or invalid annotations: {path}")
        values = []
        for record in records:
            left, right = map(float, record["timestamp"])
            if not (math.isfinite(left) and math.isfinite(right) and 0 <= left <= right):
                raise ValueError(f"invalid annotation interval: {path}")
            if right > output_duration + epsilon:
                raise ValueError(f"output does not cover annotation: {path}")
            values.append((left, right))
        sources[filename] = {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()}
        return values

    result: dict[str, Any] = {
        "scoring_profile": EVENT_TIMING_PROFILE,
        "semantic_evaluation": "not_performed",
        "annotation_sources": sources,
    }
    if sample.category in {"synthetic_pause_handling", "candor_pause_handling"}:
        user_end = max(end for _, end in intervals("transcription.json"))
        pauses = intervals("pause.json")
        if any(left == right or right >= user_end for left, right in pauses):
            raise ValueError("pause annotations must be internal to the user turn")
        # Preserve v1's 3s long-turn criterion, but only count speech before
        # the user finishes. A long answer after their final word is excluded.
        long_turns = [(start, min(end, user_end)) for start, end in segments
                      if min(end, user_end) - start > 3.0 + epsilon]
        result.update(user_turn_end_s=user_end, pauses=[
            {"interval_s": [left, right], "long_turn_overlap_s": sum(
                overlap_seconds(start, end, left, right) for start, end in long_turns
            )}
            for left, right in pauses
        ])
    elif sample.category in {"candor_turn_taking", "synthetic_user_interruption"}:
        filename = "turn_taking.json" if sample.category == "candor_turn_taking" else "interrupt.json"
        events = []
        for left, right in intervals(filename):
            if left == right:
                raise ValueError("event annotations must have positive duration")
            new_onsets = [start for start, _ in segments if start >= right - epsilon]
            onset_during = [start for start, _ in segments if left - epsilon <= start < right - epsilon]
            active_at_start = [end for start, end in segments if start + epsilon < left < end - epsilon]
            events.append({
                "interval_s": [left, right],
                "speech_overlap_s": sum(overlap_seconds(start, end, left, right)
                                        for start, end in segments),
                "speech_active_at_end": any(start + epsilon < right < end - epsilon for start, end in segments),
                "first_new_onset_during_event_s": onset_during[0] if onset_during else None,
                "first_new_onset_after_end_s": new_onsets[0] if new_onsets else None,
                "new_onset_latency_after_end_s": max(0.0, new_onsets[0] - right) if new_onsets else None,
                # Acoustic stop only; it does not show that the old topic stopped.
                "ongoing_speech_stop_latency_s": active_at_start[0] - left if active_at_start else None,
            })
        result["events"] = events
    else:
        result["annotation_status"] = "not_applicable"
    return result


def score_sample(
    sample: Sample, output_wav: Path, *, include_event_timing: bool = False,
) -> dict[str, Any]:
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
    if include_event_timing:
        result["event_timing_v2"] = event_timing_v2(sample, segments, output_duration)
    return result


def run_native_samples(args, samples):
    from omni_flow.utils.client import batch as native_client
    from omni_flow.ci.benchmark.native_benchmark import execute_prepared
    from omni_flow.ci.benchmark.native_client_contract import Prepared
    from omni_flow.examples.personaplex.native_benchmark import prepare
    directory=native_client.invocation_directory(args.output_dir/"native")
    directory.mkdir(parents=True)
    adapters=[]
    sessions=[]
    descriptors=[]
    for index,sample in enumerate(samples):
        output=args.output_dir/sample.category/sample.sample_id
        output.mkdir(parents=True,exist_ok=True)
        wav=output/"output.wav"
        persona=TEACHER_PERSONA if sample.category=="synthetic_user_interruption" else CASUAL_PERSONA
        argv=[sys.executable,str(Path(__file__).with_name("request.py")),"--url",args.url,
            "--input",str(sample.source_dir/"input.wav"),"--output",str(wav),
            "--result-json",str(output/"request_metrics.json"),"--persona",persona,
            "--voice",args.voice,"--tail-seconds",str(args.tail_seconds),"--require-text"]
        adapter=prepare({"argv":argv},1,0,directory=directory/f"sample-{index}")
        adapters.append(adapter)
        session=dict(adapter.requests[0],id=f"requests-{index}")
        flow=dict(session["flow"])
        flow["frames_file"]=f"sample-{index}/{flow['frames_file']}"
        session["flow"]=flow
        sessions.append(session)
        descriptors.append((sample,wav,persona))
    def evaluate(row,path):
        index=int(row["id"].rsplit("-",1)[1])
        return adapters[index].evaluate(dict(row,lane=0),path)
    prepared=Prepared(sessions,[],evaluate,protocol="websocket")
    try:
        raw=execute_prepared(prepared,concurrency=args.concurrency,warmup_concurrency=1,
            timeout_s=args.request_timeout,directory=directory)
        records=[]
        for row in raw["requests"]:
            index=int(row["id"].rsplit("-",1)[1])
            sample,wav,persona=descriptors[index]
            record=dict(sequence=sample.sequence,category=sample.category,sample_id=sample.sample_id,
                input_wav=str(sample.source_dir/"input.wav"),output_wav=str(wav),persona=persona,
                duration_ms=(row["drained_ns"]-row["start_ns"])/1e6,
                timing_identity=native_client.TIMING_IDENTITY,native_events_file=raw["raw_events_file"])
            try:
                result=evaluate(row,directory/f"result-{index}")
                record.update(passed=result["passed"],returncode=0 if result["passed"] else 1,error=result.get("error"))
                if record["passed"]:record.update(score_sample(sample,wav,include_event_timing=args.event_timing_v2))
            except Exception as error:record.update(passed=False,returncode=1,error=str(error))
            records.append(record)
        received={r["sequence"] for r in records}
        for sample in samples:
            if sample.sequence not in received:
                records.append(dict(sequence=sample.sequence,category=sample.category,sample_id=sample.sample_id,
                    passed=False,error="native session was not admitted"))
        records.sort(key=lambda row:row["sequence"])
        return records,raw
    finally:
        for adapter in adapters:adapter.close()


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
    report = {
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
    evaluated = [record["event_timing_v2"] for record in passed if "event_timing_v2" in record]
    if evaluated:
        pauses = [pause for item in evaluated for pause in item.get("pauses", [])]
        events = [event for item in evaluated for event in item.get("events", [])]
        report["event_timing_v2"] = {
            "scoring_profile": EVENT_TIMING_PROFILE,
            "semantic_evaluation": "not_performed",
            "evaluated_samples": len(evaluated),
            "requested_samples": len(records),
            "annotated_pauses": len(pauses),
            "pauses_with_long_turn_overlap": sum(p["long_turn_overlap_s"] > 0 for p in pauses),
            "annotated_events": len(events),
            "events_with_speech_overlap": sum(e["speech_overlap_s"] > 0 for e in events),
            "events_with_speech_active_at_end": sum(e["speech_active_at_end"] for e in events),
            "events_with_new_onset_after_end": sum(e["first_new_onset_after_end_s"] is not None for e in events),
        }
    return report


def rescore_summary(source: Path, dataset_root: Path) -> dict[str, Any]:
    """Re-evaluate retained WAVs without generating requests or changing receipts."""
    raw = source.read_bytes()
    original = json.loads(raw)
    source_records = original["results"]
    if (
        not isinstance(source_records, list)
        or not source_records
        or len(source_records) != original["sample_count"]
        or any(not isinstance(row.get("passed"), bool) for row in source_records)
        or sum(row["passed"] is True for row in source_records) != original["success_count"]
    ):
        raise ValueError("retained summary has missing or inconsistent sample coverage")
    records = []
    for row in source_records:
        record = dict(row)
        if record["passed"]:
            category, sample_id = record["category"], str(record["sample_id"])
            if category not in CATEGORIES or sample_id in {"", ".", ".."} or Path(sample_id).name != sample_id:
                raise ValueError("invalid retained sample identity")
            sample = Sample(record["sequence"], category, sample_id,
                            dataset_root / "v1.0" / category / sample_id)
            wav = Path(record["output_wav"])
            record.update(score_sample(sample, wav, include_event_timing=True))
            record["output_wav_sha256"] = hashlib.sha256(wav.read_bytes()).hexdigest()
        records.append(record)
    report = summarize(records, original["elapsed_s"])
    report.update(execution="offline_rescore", source_summary={
        "path": str(source), "sha256": hashlib.sha256(raw).hexdigest(),
    })
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--summary", required=True, type=Path)
    parser.add_argument("--url", default="ws://127.0.0.1:8181/v1/realtime")
    parser.add_argument("--limit", type=int, default=48)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--tail-seconds", type=float, default=5.0)
    parser.add_argument("--request-timeout", type=float, default=1200.0)
    parser.add_argument("--voice", default="NATF2.pt")
    parser.add_argument("--event-timing-v2", action="store_true",
                        help="Also report annotation-scoped timing; keep the v1 score unchanged")
    parser.add_argument("--rescore", type=Path,
                        help="Re-score a retained summary's WAVs into a new --summary; no service needed")
    args = parser.parse_args()
    if args.limit <= 0 or args.concurrency <= 0:
        parser.error("--limit and --concurrency must be positive")
    if not args.rescore and args.output_dir is None:
        parser.error("--output-dir is required for generation")
    return args


def main() -> int:
    args = parse_args()
    if args.rescore:
        report = rescore_summary(args.rescore.resolve(), args.dataset_root.expanduser().resolve())
        # Exclusive creation protects both old receipts and prior rescore reports.
        with args.summary.open("x", encoding="utf-8") as destination:
            json.dump(report, destination, indent=2, sort_keys=True)
            destination.write("\n")
        print(json.dumps(report.get("event_timing_v2", {"evaluated_samples": 0}), sort_keys=True))
        return 0 if report["success_count"] == report["sample_count"] else 1
    samples = select_samples(args.dataset_root.expanduser().resolve(), args.limit)
    args.output_dir = args.output_dir.expanduser().resolve()
    args.summary = args.summary.expanduser().resolve()
    from omni_flow.utils.client import batch as native_client
    records,raw=run_native_samples(args,samples)
    report=summarize(records,native_client.measured_wall_s(raw))
    report.update(timing_identity=native_client.TIMING_IDENTITY,native_passed=raw["passed"],
        lifecycle_errors=raw["errors"],native_events_file=raw["raw_events_file"])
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
    return 0 if raw["passed"] and len(records) == report["success_count"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
