"""Pinned LibriSpeech test-clean subset with deterministic WER/CER scoring."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

try:
    from omni_flow.examples.benchmark.utils.asr_metrics import (
        corpus_error_summary,
        evaluate_transcript,
    )
    from omni_flow.examples.benchmark.utils.dataset_utils import Media, Sample
except ModuleNotFoundError:  # Direct execution from benchmark/.
    from utils.asr_metrics import corpus_error_summary, evaluate_transcript
    from utils.dataset_utils import Media, Sample


DEFAULT_SPLIT = "test-clean"
DEFAULT_MAX_TOKENS = 256
DATA_DIR = "LibriSpeech-ASR"
SELECTION_PATH = Path(__file__).with_name("selection.json")
_SAFE_SAMPLE_ID = re.compile(r"[0-9]+-[0-9]+-[0-9]+")
_SUPPORTED_MODEL_PROFILES = {
    "qwen3_asr",
    "whisper_asr",
    "llama_moe_asr",
    "longcat_lion",
}
_MODEL_PROFILE: str | None = None


def _task_prompt(model_profile: str | None) -> str:
    if model_profile == "longcat_lion":
        return (
            "Transcribe this English speech verbatim in English. "
            "Do not translate it into another language."
        )
    return ""


def configure(*, model_profile: str | None = None) -> None:
    global _MODEL_PROFILE
    if model_profile is not None and model_profile not in _SUPPORTED_MODEL_PROFILES:
        raise ValueError(f"unknown LibriSpeech ASR model profile {model_profile!r}")
    _MODEL_PROFILE = model_profile


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _flac_duration_seconds(payload: bytes) -> float:
    """Read the exact duration from the mandatory FLAC STREAMINFO block."""

    if not payload.startswith(b"fLaC") or len(payload) < 42:
        raise ValueError("LibriSpeech audio has no complete FLAC STREAMINFO block")
    block_type = payload[4] & 0x7F
    block_length = int.from_bytes(payload[5:8], "big")
    if block_type != 0 or block_length != 34 or len(payload) < 8 + block_length:
        raise ValueError("LibriSpeech FLAC must start with a 34-byte STREAMINFO block")
    packed = int.from_bytes(payload[18:26], "big")
    sample_rate_hz = (packed >> 44) & 0xFFFFF
    total_samples = packed & ((1 << 36) - 1)
    if sample_rate_hz <= 0 or total_samples <= 0:
        raise ValueError("LibriSpeech FLAC STREAMINFO has an invalid duration")
    return total_samples / sample_rate_hz


def _load_selection() -> dict[str, Any]:
    value = json.loads(SELECTION_PATH.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("contract_version") != 1:
        raise ValueError("LibriSpeech selection must use contract_version=1")
    samples = value.get("samples")
    if not isinstance(samples, list) or not samples:
        raise ValueError("LibriSpeech selection contains no samples")
    ids = [str(item.get("id", "")) for item in samples if isinstance(item, dict)]
    if len(ids) != len(samples) or len(ids) != len(set(ids)):
        raise ValueError("LibriSpeech selection sample IDs must be unique")
    if any(_SAFE_SAMPLE_ID.fullmatch(sample_id) is None for sample_id in ids):
        raise ValueError("LibriSpeech selection contains an unsafe sample ID")
    ids_digest = _sha256_bytes("\n".join(ids).encode("utf-8"))
    if ids_digest != value.get("sample_ids_sha256"):
        raise ValueError("LibriSpeech selection sample ID digest does not match")
    relative = Path(str(value.get("dataset_file", "")))
    if (
        relative.is_absolute()
        or ".." in relative.parts
        or relative.suffix != ".parquet"
    ):
        raise ValueError("LibriSpeech selection dataset_file is unsafe")
    return value


def _validate_receipt(root: Path, selection: dict[str, Any]) -> None:
    receipt_path = root / ".omni-flow-source-receipt.json"
    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(
            f"LibriSpeech pinned-source receipt is missing or invalid: {receipt_path}"
        ) from error
    expected_identity = {"repo_id": selection["source_repo_id"]}
    if not (
        receipt.get("contract_version") == 2
        and receipt.get("dataset") == "librispeech_asr"
        and receipt.get("source_type") == "huggingface_snapshot"
        and receipt.get("source_revision") == selection["source_revision"]
        and receipt.get("source_identity") == expected_identity
    ):
        raise ValueError(
            "LibriSpeech pinned-source receipt does not match the selection"
        )
    content = receipt.get("content")
    files = content.get("files") if isinstance(content, dict) else None
    matching = [
        item
        for item in files or []
        if isinstance(item, dict) and item.get("path") == selection["dataset_file"]
    ]
    if matching != [
        {
            "path": selection["dataset_file"],
            "bytes": selection["dataset_file_bytes"],
            "sha256": selection["dataset_file_sha256"],
        }
    ]:
        raise ValueError(
            "LibriSpeech receipt does not pin the selected Parquet content"
        )


def _selected_rows(
    dataset_file: Path, selection: dict[str, Any]
) -> list[dict[str, Any]]:
    try:
        from pyarrow import parquet
    except ImportError as error:
        raise SystemExit(
            "LibriSpeech benchmark requires pyarrow; install dependencies with "
            "`python3 -m pip install -r omni_flow/examples/benchmark/requirements.txt`"
        ) from error

    expected = {str(item["id"]): item for item in selection["samples"]}
    found: dict[str, dict[str, Any]] = {}
    parquet_file = parquet.ParquetFile(dataset_file)
    columns = ["id", "text", "speaker_id", "chapter_id", "audio"]
    for batch in parquet_file.iter_batches(batch_size=32, columns=columns):
        for row in batch.to_pylist():
            sample_id = str(row.get("id", ""))
            if sample_id not in expected:
                continue
            if sample_id in found:
                raise ValueError(f"LibriSpeech row {sample_id!r} is duplicated")
            found[sample_id] = row
    missing = [sample_id for sample_id in expected if sample_id not in found]
    if missing:
        raise ValueError(f"LibriSpeech selection rows are missing: {missing}")
    return [found[str(item["id"])] for item in selection["samples"]]


def _validated_sample(row: dict[str, Any], contract: dict[str, Any]) -> Sample:
    sample_id = str(contract["id"])
    transcript = str(row.get("text", ""))
    audio_value = row.get("audio")
    audio = audio_value.get("bytes") if isinstance(audio_value, dict) else None
    if not isinstance(audio, (bytes, bytearray, memoryview)):
        raise ValueError(f"LibriSpeech row {sample_id!r} has no embedded audio bytes")
    audio_bytes = bytes(audio)
    checks = {
        "speaker_id": row.get("speaker_id") == contract.get("speaker_id"),
        "chapter_id": row.get("chapter_id") == contract.get("chapter_id"),
        "transcript_sha256": _sha256_bytes(transcript.encode("utf-8"))
        == contract.get("transcript_sha256"),
        "audio_sha256": _sha256_bytes(audio_bytes) == contract.get("audio_sha256"),
        "audio_bytes": len(audio_bytes) == contract.get("audio_bytes"),
        "flac_signature": audio_bytes.startswith(b"fLaC"),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValueError(
            f"LibriSpeech row {sample_id!r} violates its pinned contract: {failed}"
        )
    return Sample(
        sample_id=sample_id,
        prompt=_task_prompt(_MODEL_PROFILE),
        media=[Media("audio", audio_bytes, "audio/flac")],
        reference=transcript,
        metadata={
            "speaker_id": int(contract["speaker_id"]),
            "chapter_id": int(contract["chapter_id"]),
            "transcript_sha256": contract["transcript_sha256"],
            "audio_sha256": contract["audio_sha256"],
            "audio_duration_s": _flac_duration_seconds(audio_bytes),
            "input_modalities": ["audio"],
            "language": "en",
            "transport": "embedded_parquet_bytes_as_data_uri",
        },
    )


def iter_samples(data_root: Path, split: str, offset: int, limit: int | None):
    if split != DEFAULT_SPLIT:
        raise ValueError(
            f"LibriSpeech adapter supports only {DEFAULT_SPLIT!r}, got {split!r}"
        )
    selection = _load_selection()
    root = data_root / DATA_DIR
    _validate_receipt(root, selection)
    dataset_file = root / str(selection["dataset_file"])
    if not dataset_file.is_file():
        raise FileNotFoundError(f"LibriSpeech Parquet file not found: {dataset_file}")
    actual_digest = _sha256_file(dataset_file)
    if actual_digest != selection["dataset_file_sha256"]:
        raise ValueError(
            "LibriSpeech Parquet digest mismatch: "
            f"expected={selection['dataset_file_sha256']} actual={actual_digest}"
        )
    samples = [
        _validated_sample(row, contract)
        for row, contract in zip(
            _selected_rows(dataset_file, selection), selection["samples"]
        )
    ]
    stop = None if limit is None else offset + limit
    yield from samples[offset:stop]


def adapt_payload(
    payload: dict[str, Any],
    *,
    backend: str,
    model_profile: str | None,
    sample: Sample,
) -> dict[str, Any]:
    """Apply only the fields used by each checked-in ASR request client."""
    del sample
    if backend != "omniflow":
        return payload
    request = payload["input_params"]["input_request"]
    if model_profile in {"qwen3_asr", "whisper_asr"}:
        request["language"] = "en"
    if model_profile == "whisper_asr":
        request["task"] = "transcribe"
    return payload


def evaluate(sample: Sample, prediction: str):
    return evaluate_transcript(sample.reference, prediction)


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    return corpus_error_summary(
        records,
        score_protocol="librispeech_test_clean_speaker_balanced_fixed100_v2",
    )
