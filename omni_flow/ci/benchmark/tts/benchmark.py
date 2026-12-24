#!/usr/bin/env python3
"""Run a fixed TTS selection through either repository TTS request client."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

try:
    from omni_flow.ci.benchmark.tts.selection import load_selection, sha256_file
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    from omni_flow.ci.benchmark.tts.selection import load_selection, sha256_file


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def run(args: argparse.Namespace) -> dict[str, Any]:
    selection = load_selection(args.selection.resolve(), args.selection_receipt.resolve())
    if args.requests != selection["sample_count"]:
        raise ValueError(
            f"formal TTS run must execute every selected sample: "
            f"requests={args.requests}, selection={selection['sample_count']}"
        )
    if args.requests < 101 or args.concurrency < 4:
        raise ValueError("formal TTS run requires requests > 100 and concurrency >= 4")
    from omni_flow.ci.benchmark.tts import native
    artifacts = args.artifacts_dir or args.output.parent / "service_outputs"
    report = native.run(selection, args, artifacts)
    exit_code = 0 if report["passed"] else 1
    measured = report.get("results", [])
    audio_seconds = sum(
        float(item.get("metrics", {}).get("audio_duration_s", 0.0))
        for item in measured if item.get("ok")
    )
    wall_time = float(report.get("wall_time_s", 0.0))
    report.update(
        {
            "tool": "omni_flow_tts_benchmark",
            "benchmark": selection["selection_id"],
            "selection_path": str(args.selection),
            "selection_sha256": sha256_file(args.selection),
            "source_revision": selection["source_revision"],
            "sample_ids_sha256": selection["sample_ids_sha256"],
            "language_counts": selection["language_counts"],
            "streaming": args.streaming,
            "model_revision": args.model_revision,
            "audio_throughput_s_per_s": audio_seconds / wall_time if wall_time else 0.0,
            "judge_time_included": False,
        }
    )
    if any(
        not isinstance(value, (int, float)) or not math.isfinite(float(value))
        for value in (report["audio_throughput_s_per_s"],)
    ):
        report["passed"] = False
        report.setdefault("errors", []).append("non-finite TTS aggregate metric")
    _atomic_json(args.output, report)
    if exit_code or not report.get("passed"):
        raise RuntimeError("one or more TTS benchmark requests failed")
    _write_generated_samples(args.output, report)
    return report


def _write_generated_samples(output: Path, report: dict[str, Any]) -> None:
    """Expose measured audio and its reference to the CI media evaluators."""
    rows = []
    for result in report["results"]:
        request_dir = Path(result["request_dir"]).resolve()
        metadata = json.loads((request_dir / "metadata.json").read_text(encoding="utf-8"))
        rows.append({
            **metadata,
            "prompt": metadata["text"],
            "path": os.path.relpath(request_dir / "audio.wav", output.parent.resolve()),
        })
    manifest = output.parent / "generated_samples.jsonl"
    temporary = manifest.with_name(f".{manifest.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            "".join(json.dumps(row, ensure_ascii=True) + "\n" for row in rows),
            encoding="utf-8",
        )
        os.replace(temporary, manifest)
    finally:
        temporary.unlink(missing_ok=True)
    _atomic_json(output.parent / "summary.json", {
        "measurement_policy": report["measurement_policy"],
        "measured_request_count": report["requests"],
        "sample_count": len(rows),
        "success_count": report["success_count"],
        "failure_count": report["measured_failure_count"],
        "generated_samples": manifest.name,
    })


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--selection-receipt", type=Path, required=True)
    parser.add_argument("--request-config", type=Path, required=True)
    parser.add_argument("--url")
    parser.add_argument("--warmup-concurrency", type=int, default=1)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--requests", type=int, default=128)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--min-duration-s", type=float, default=None)
    parser.add_argument("--command-timeout-s", type=float, default=900)
    parser.add_argument("--streaming", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--artifacts-dir", type=Path)
    args = parser.parse_args(argv)
    if args.min_duration_s is not None and (not math.isfinite(args.min_duration_s) or args.min_duration_s <= 0):
        parser.error("--min-duration-s must be a positive finite number")
    try:
        run(args)
    except Exception as error:
        print(f"TTS benchmark failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
