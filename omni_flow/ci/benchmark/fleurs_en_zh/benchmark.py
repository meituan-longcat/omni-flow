"""Speaker-balanced English and Mandarin FLEURS ASR benchmark."""

from __future__ import annotations

import csv
import hashlib
import struct
import tarfile
from collections import defaultdict
from pathlib import Path
from typing import Any

try:
    from omni_flow.ci.benchmark.utils.asr_metrics import (
        corpus_error_summary,
        evaluate_transcript,
    )
    from omni_flow.ci.benchmark.utils.dataset_utils import Media, Sample
except ModuleNotFoundError:  # Direct execution from benchmark/.
    from utils.asr_metrics import corpus_error_summary, evaluate_transcript
    from utils.dataset_utils import Media, Sample


DEFAULT_SPLIT = "test-en-zh"
DEFAULT_MAX_TOKENS = 256
DATA_DIR = "FLEURS-en-zh"
SELECTION_SALT = "omni-flow-fleurs-en-zh-fixed100-v1"
LANGUAGES = {"en_us": "en", "cmn_hans_cn": "zh"}
_MODEL_PROFILE: str | None = None
_SUPPORTED_MODEL_PROFILES = {
    "qwen3_asr",
    "whisper_asr",
    "llama_moe_asr",
    "llama_asr",
}


def _task_prompt(model_profile: str | None, language: str | None = None) -> str:
    return ""


def configure(*, model_profile: str | None = None) -> None:
    global _MODEL_PROFILE
    if model_profile is not None and model_profile not in _SUPPORTED_MODEL_PROFILES:
        raise ValueError(f"unknown FLEURS ASR model profile {model_profile!r}")
    _MODEL_PROFILE = model_profile


def _key(row: dict[str, Any]) -> tuple[str, str]:
    filename = str(row["filename"])
    return (
        hashlib.sha256(f"{SELECTION_SALT}:{filename}".encode("utf-8")).hexdigest(),
        filename,
    )


def _rows(path: Path) -> list[dict[str, Any]]:
    result = []
    with path.open("r", encoding="utf-8", newline="") as stream:
        for values in csv.reader(stream, delimiter="\t"):
            # One pinned English row quotes the normalized text and phoneme
            # columns together around an embedded tab.  Recover that exact
            # upstream representation instead of silently dropping the row.
            if len(values) == 6 and "\t" in values[3]:
                normalized, phonemes = values[3].split("\t", 1)
                values = values[:3] + [normalized, phonemes] + values[4:]
            if len(values) != 7:
                raise ValueError(f"unexpected FLEURS TSV row width in {path}")
            result.append(
                {
                    "speaker_id": values[0],
                    "filename": values[1],
                    "raw_text": values[2],
                    "normalized_text": values[3],
                    "num_samples": int(values[5]),
                    "gender": values[6],
                }
            )
    return result


def _speaker_balanced(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row["speaker_id"])].append(row)
    for values in groups.values():
        values.sort(key=_key)
    selected = []
    cursor = 0
    while len(selected) < limit:
        emitted = False
        for speaker in sorted(groups):
            values = groups[speaker]
            if cursor < len(values):
                selected.append(values[cursor])
                emitted = True
                if len(selected) == limit:
                    return selected
        if not emitted:
            raise ValueError(f"FLEURS split contains fewer than {limit} rows")
        cursor += 1
    return selected


def _audio_members(archive: Path, filenames: set[str]) -> dict[str, bytes]:
    result: dict[str, bytes] = {}
    if not filenames:
        return result
    with tarfile.open(archive, "r:gz") as source:
        for member in source:
            if not member.isfile():
                continue
            name = Path(member.name)
            if name.parent.as_posix() != "test" or name.name not in filenames:
                continue
            extracted = source.extractfile(member)
            if extracted is None:
                raise ValueError(f"cannot extract FLEURS member {member.name!r}")
            payload = extracted.read()
            if not payload.startswith(b"RIFF") or payload[8:12] != b"WAVE":
                raise ValueError(f"FLEURS member is not WAV: {member.name!r}")
            result[name.name] = payload
            if len(result) == len(filenames):
                break
    missing = sorted(filenames - set(result))
    if missing:
        raise ValueError(f"FLEURS archive is missing selected audio: {missing}")
    return result


def _wav_duration_seconds(payload: bytes) -> float:
    if len(payload) < 12 or payload[:4] != b"RIFF" or payload[8:12] != b"WAVE":
        raise ValueError("FLEURS audio payload is not a valid RIFF WAVE file")
    byte_rate = 0
    data_bytes = 0
    cursor = 12
    total = len(payload)
    while cursor + 8 <= total:
        chunk_id = payload[cursor : cursor + 4]
        chunk_size = struct.unpack_from("<I", payload, cursor + 4)[0]
        chunk_start = cursor + 8
        chunk_end = chunk_start + chunk_size
        if chunk_end > total:
            raise ValueError(f"truncated WAV chunk {chunk_id!r}")
        if chunk_id == b"fmt " and chunk_size >= 16:
            _fmt_tag, channels, sample_rate, avg_bytes_per_sec, _align, bits_per_sample = (
                struct.unpack_from("<HHIIHH", payload, chunk_start)
            )
            byte_rate = avg_bytes_per_sec or (sample_rate * channels * (bits_per_sample // 8))
        elif chunk_id == b"data":
            data_bytes = chunk_size
        cursor = chunk_end + (chunk_size & 1)
    if byte_rate <= 0 or data_bytes <= 0:
        raise ValueError(
            f"invalid FLEURS WAV header: byte_rate={byte_rate}, data_bytes={data_bytes}"
        )
    return data_bytes / float(byte_rate)


def iter_samples(data_root: Path, split: str, offset: int, limit: int | None):
    if split != DEFAULT_SPLIT:
        raise ValueError(f"FLEURS adapter supports only {DEFAULT_SPLIT!r}")
    root = data_root / DATA_DIR / "data"
    per_language = 50
    selected: list[tuple[str, str, dict[str, Any]]] = []
    for locale, language in LANGUAGES.items():
        rows = _speaker_balanced(_rows(root / locale / "test.tsv"), per_language)
        selected.extend((locale, language, row) for row in rows)
    selected.sort(key=lambda item: _key(item[2]))
    stop = None if limit is None else offset + limit
    selected = selected[offset:stop]
    audio_by_locale = {}
    for locale in LANGUAGES:
        filenames = {str(row["filename"]) for loc, _, row in selected if loc == locale}
        if filenames:
            audio_by_locale[locale] = _audio_members(
                root / locale / "audio" / "test.tar.gz", filenames,
            )
    for locale, language, row in selected:
        filename = str(row["filename"])
        audio = audio_by_locale[locale][filename]
        yield Sample(
            sample_id=f"{language}:{filename.removesuffix('.wav')}",
            prompt=_task_prompt(_MODEL_PROFILE, language),
            media=[Media("audio", audio, "audio/wav")],
            reference=str(row["normalized_text"]),
            metadata={
                "language": language,
                "speaker_id": str(row["speaker_id"]),
                "gender": str(row["gender"]),
                "input_modalities": ["audio"],
                "audio_duration_s": _wav_duration_seconds(audio),
                "transport": "pinned_tar_member_as_data_uri",
            },
        )


def adapt_payload(
    payload: dict[str, Any],
    *,
    backend: str,
    model_profile: str | None,
    sample: Sample,
) -> dict[str, Any]:
    if backend != "openai-audio":
        return payload
    if model_profile in {"qwen3_asr", "whisper_asr"}:
        payload["language"] = sample.metadata["language"]
    if model_profile == "whisper_asr":
        payload["task"] = "transcribe"
    return payload


def evaluate(sample: Sample, prediction: str):
    return evaluate_transcript(sample.reference, prediction)


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_language: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_language[str((record.get("metadata") or {}).get("language"))].append(record)
    english = corpus_error_summary(
        by_language.get("en", []), score_protocol="fleurs_en_wer_v1"
    )
    mandarin = corpus_error_summary(
        by_language.get("zh", []), score_protocol="fleurs_zh_cer_v1"
    )
    # Mandarin references are unsegmented characters; word splitting reduces
    # almost every sentence to one token and makes WER meaningless.  Preserve
    # the diagnostic WER fields, but expose CER as the canonical language
    # score used by the bilingual aggregate.
    mandarin["metric"] = "cer_score"
    mandarin["score"] = mandarin["cer_score"]
    score = (english["wer_score"] + mandarin["cer_score"]) / 2
    return {
        "metric": "bilingual_asr_score",
        "score_protocol": "fleurs_en_wer_zh_cer_fixed100_v1",
        "score": score,
        "english": english,
        "mandarin": mandarin,
        "sample_count": len(records),
    }
