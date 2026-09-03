"""VoiceBench MMSU audio-question benchmark with deterministic topic balance."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from pathlib import Path
from typing import Any

try:
    from omni_flow.examples.benchmark.utils.answer_utils import (
        accuracy_summary,
        evaluate_answer,
    )
    from omni_flow.examples.benchmark.utils.dataset_utils import (
        Media,
        Sample,
        parquet_rows,
    )
except ModuleNotFoundError:  # Direct execution from benchmark/.
    from utils.answer_utils import accuracy_summary, evaluate_answer
    from utils.dataset_utils import Media, Sample, parquet_rows

DEFAULT_SPLIT = "mmsu"
DEFAULT_MAX_TOKENS = 64
DATA_DIR = "VoiceBench"
SELECTION_SALT = "omni-flow-voicebench-mmsu-fixed100-v1"
_SUPPORTED_MODEL_PROFILES = {"qwen3_omni", "minicpmo", "longcat_next"}
_MODEL_PROFILE: str | None = None


def configure(*, model_profile: str | None = None) -> None:
    global _MODEL_PROFILE
    if model_profile is not None and model_profile not in _SUPPORTED_MODEL_PROFILES:
        raise ValueError(f"unknown VoiceBench model profile {model_profile!r}")
    _MODEL_PROFILE = model_profile


def _stable_key(row: dict[str, Any]) -> tuple[str, str]:
    sample_id = str(row.get("question_id", ""))
    digest = hashlib.sha256(
        f"{SELECTION_SALT}:{row.get('category', '')}:{sample_id}".encode()
    ).hexdigest()
    return digest, sample_id


def _balanced_rows(files: list[Path]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in parquet_rows(files):
        grouped[str(row.get("category") or "unknown")].append(row)
    for rows in grouped.values():
        rows.sort(key=_stable_key)
    ordered: list[dict[str, Any]] = []
    cursor = 0
    while True:
        emitted = False
        for category in sorted(grouped):
            values = grouped[category]
            if cursor < len(values):
                ordered.append(values[cursor])
                emitted = True
        if not emitted:
            return ordered
        cursor += 1


def _audio(value: Any) -> bytes:
    if not isinstance(value, dict) or value.get("bytes") is None:
        raise ValueError("VoiceBench MMSU row has no embedded audio bytes")
    payload = bytes(value["bytes"])
    if not payload:
        raise ValueError("VoiceBench MMSU row has empty audio")
    return payload


def iter_samples(data_root: Path, split: str, offset: int, limit: int | None):
    if split != DEFAULT_SPLIT:
        raise ValueError(f"VoiceBench adapter supports only {DEFAULT_SPLIT!r}")
    files = sorted((data_root / DATA_DIR / "mmsu").glob("*-*.parquet"))
    if not files:
        raise FileNotFoundError("VoiceBench MMSU Parquet shards are missing")
    rows = _balanced_rows(files)
    stop = None if limit is None else offset + limit
    for row in rows[offset:stop]:
        audio = _audio(row.get("audio"))
        yield Sample(
            sample_id=str(row["question_id"]),
            prompt=(
                f"{row['prompt']}\n"
                "Use the audio as evidence and give only the final option letter."
            ),
            media=[Media("audio", audio, "audio/wav")],
            reference=str(row["reference"]),
            metadata={
                "category": str(row.get("category") or "unknown"),
                "source": str(row.get("src") or "unknown"),
                "audio_sha256": hashlib.sha256(audio).hexdigest(),
                "input_modalities": ["audio"],
            },
        )


def evaluate(sample: Sample, prediction: str):
    return evaluate_answer(sample, prediction)


def adapt_payload(
    payload: dict[str, Any],
    *,
    backend: str,
    model_profile: str | None,
    sample: Sample,
) -> dict[str, Any]:
    del sample
    if backend != "omniflow":
        return payload
    if model_profile == "qwen3_omni":
        # Qwen3-Omni exposes its generic graph HTTP adapter as ``chat``.  Its
        # OpenAI endpoint already selects that graph, but the dataset runner
        # intentionally uses the generic NDJSON transport so it must name the
        # same graph explicitly.
        payload["name"] = "chat"
    if model_profile in {"qwen3_omni", "minicpmo"}:
        payload["input_params"]["input_request"]["modalities"] = ["text"]
    return payload


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    result = accuracy_summary(records)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        category = str((record.get("metadata") or {}).get("category", "unknown"))
        grouped[category].append(record)
    result["category_accuracy"] = {
        name: accuracy_summary(rows)["score"] for name, rows in sorted(grouped.items())
    }
    result["selection_protocol"] = "voicebench_mmsu_category_round_robin_sha256_v1"
    return result
