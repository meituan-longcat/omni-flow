#!/usr/bin/env python3
"""Rebuild the pinned, speaker-balanced LibriSpeech test-clean selection."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


SOURCE_REPO_ID = "openslr/librispeech_asr"
SOURCE_REVISION = "71cacbfb7e2354c4226d01e70d77d5fca3d04ba1"
DATASET_FILE = Path("clean/test/0000.parquet")
SELECTION_SALT = "omni-flow-librispeech-test-clean-v2"


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_key(row: dict[str, Any]) -> tuple[str, str]:
    sample_id = str(row["id"])
    return sha256_bytes(f"{SELECTION_SALT}:{sample_id}".encode("utf-8")), sample_id


def selected_rows(dataset_file: Path, limit: int) -> list[dict[str, Any]]:
    from pyarrow import parquet

    groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
    columns = ["id", "text", "speaker_id", "chapter_id", "audio"]
    for batch in parquet.ParquetFile(dataset_file).iter_batches(
        batch_size=64, columns=columns
    ):
        for row in batch.to_pylist():
            groups[int(row["speaker_id"])].append(row)
    for rows in groups.values():
        rows.sort(key=stable_key)
    result: list[dict[str, Any]] = []
    speakers = sorted(groups)
    cursor = 0
    while len(result) < limit:
        emitted = False
        for speaker in speakers:
            rows = groups[speaker]
            if cursor < len(rows):
                result.append(rows[cursor])
                emitted = True
                if len(result) == limit:
                    return result
        if not emitted:
            raise ValueError(f"requested {limit} rows, dataset has only {len(result)}")
        cursor += 1
    return result


def build(data_root: Path, limit: int) -> dict[str, Any]:
    root = data_root / "LibriSpeech-ASR"
    dataset_file = root / DATASET_FILE
    rows = selected_rows(dataset_file, limit)
    samples = []
    for row in rows:
        audio = row["audio"]["bytes"]
        transcript = str(row["text"])
        samples.append(
            {
                "id": str(row["id"]),
                "speaker_id": int(row["speaker_id"]),
                "chapter_id": int(row["chapter_id"]),
                "transcript_sha256": sha256_bytes(transcript.encode("utf-8")),
                "audio_sha256": sha256_bytes(audio),
                "audio_bytes": len(audio),
            }
        )
    sample_ids = [item["id"] for item in samples]
    return {
        "contract_version": 1,
        "selection_id": f"librispeech-test-clean-fixed{limit}-v2",
        "source_repo_id": SOURCE_REPO_ID,
        "source_revision": SOURCE_REVISION,
        "dataset_file": DATASET_FILE.as_posix(),
        "dataset_file_bytes": dataset_file.stat().st_size,
        "dataset_file_sha256": sha256_file(dataset_file),
        "selection_policy": (
            f"speaker round-robin after sha256('{SELECTION_SALT}:' + id), "
            f"first {limit} rows"
        ),
        "sample_ids_sha256": sha256_bytes("\n".join(sample_ids).encode("utf-8")),
        "samples": samples,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.limit < 100:
        parser.error("--limit must be at least 100")
    payload = build(args.data_root.expanduser().resolve(), args.limit)
    args.output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
