#!/usr/bin/env python3
"""Compare fixed128 streaming and non-streaming retained TTS artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import wave
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load(path: Path) -> tuple[Path, dict[str, dict[str, Any]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    samples = payload.get("samples")
    if payload.get("sample_count") != 128 or not isinstance(samples, list) or len(samples) != 128:
        raise ValueError(f"consistency requires a complete fixed128 manifest: {path}")
    indexed = {}
    for sample in samples:
        sample_id = str(sample.get("sample_id", ""))
        if not sample_id or sample_id in indexed:
            raise ValueError(f"missing/duplicate sample ID in {path}: {sample_id!r}")
        audio = (path.parent / str(sample.get("path", ""))).resolve(strict=True)
        if not audio.is_relative_to(path.parent.resolve()) or audio.is_symlink():
            raise ValueError(f"retained audio escapes its manifest: {audio}")
        if _sha256(audio) != sample.get("sha256"):
            raise ValueError(f"retained audio hash mismatch: {audio}")
        with wave.open(str(audio), "rb") as reader:
            duration = reader.getnframes() / reader.getframerate()
        indexed[sample_id] = {**sample, "duration_s": duration}
    return path, indexed


def _asr_rates(path: Path | None) -> dict[str, float]:
    if path is None:
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    rates = {}
    for evaluation in payload.get("evaluations", []):
        if evaluation.get("kind") != "asr_judge":
            continue
        for sample in evaluation.get("media_evaluations", []):
            sample_id = sample.get("sample_id")
            rate = sample.get("error_rate")
            if isinstance(sample_id, str) and isinstance(rate, (int, float)):
                rates[sample_id] = float(rate)
    return rates


def compare(
    nonstream: Path,
    stream: Path,
    nonstream_evaluation: Path | None = None,
    stream_evaluation: Path | None = None,
) -> dict[str, Any]:
    nonstream_path, left = _load(nonstream.resolve())
    stream_path, right = _load(stream.resolve())
    if set(left) != set(right):
        raise ValueError(
            f"stream/non-stream sample coverage differs: "
            f"only_nonstream={sorted(set(left)-set(right))}, only_stream={sorted(set(right)-set(left))}"
        )
    left_asr = _asr_rates(nonstream_evaluation)
    right_asr = _asr_rates(stream_evaluation)
    if bool(left_asr) != bool(right_asr) or (left_asr and set(left_asr) != set(right_asr)):
        raise ValueError("stream/non-stream ASR evaluation coverage differs")
    differences = []
    passed = True
    for sample_id in sorted(left):
        first, second = left[sample_id], right[sample_id]
        identity_fields = ("reference", "prompt", "language", "speaker_id")
        identity_match = all(first.get(field) == second.get(field) for field in identity_fields)
        delta = float(second["duration_s"]) - float(first["duration_s"])
        denominator = max(float(first["duration_s"]), 0.001)
        relative = abs(delta) / denominator
        duration_ok = relative <= 0.75 and abs(delta) <= 10.0
        passed = passed and identity_match and duration_ok
        differences.append(
            {
                "sample_id": sample_id,
                "identity_match": identity_match,
                "nonstream_duration_s": first["duration_s"],
                "stream_duration_s": second["duration_s"],
                "duration_delta_s": delta,
                "duration_relative_delta": relative,
                "duration_check_passed": duration_ok,
                "asr_error_rate_delta": (
                    right_asr[sample_id] - left_asr[sample_id]
                    if sample_id in left_asr else None
                ),
            }
        )
    ordered = sorted(differences, key=lambda item: abs(item["duration_delta_s"]), reverse=True)
    deltas = sorted(abs(float(item["duration_delta_s"])) for item in differences)
    p95 = deltas[math.ceil(0.95 * len(deltas)) - 1]
    asr_ordered = sorted(
        (item for item in differences if item["asr_error_rate_delta"] is not None),
        key=lambda item: abs(float(item["asr_error_rate_delta"])),
        reverse=True,
    )
    return {
        "contract_version": 1,
        "passed": passed,
        "sample_count": 128,
        "nonstream_manifest": {"path": str(nonstream_path), "sha256": _sha256(nonstream_path)},
        "stream_manifest": {"path": str(stream_path), "sha256": _sha256(stream_path)},
        "duration_delta_s": {"mean": sum(deltas) / len(deltas), "p95": p95, "max": max(deltas)},
        "largest_duration_differences": ordered[:10],
        "largest_asr_error_differences": asr_ordered[:10],
        "samples": differences,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nonstream-manifest", type=Path, required=True)
    parser.add_argument("--stream-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--nonstream-evaluation", type=Path)
    parser.add_argument("--stream-evaluation", type=Path)
    args = parser.parse_args()
    try:
        report = compare(
            args.nonstream_manifest,
            args.stream_manifest,
            args.nonstream_evaluation,
            args.stream_evaluation,
        )
    except Exception as error:
        parser.error(str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, args.output)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
