#!/usr/bin/env python3
"""Build and verify the Seed-TTS/FLEURS fixed128 TTS selections."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import tarfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


ALGORITHM_VERSION = "tts-fixed128-speaker-round-robin-v1"
RANDOM_SEED = 20260826
SEED_TTS_REVISION = "752f4297f090c46bb1a55a1f7439e5944ddefe8d"
FLEURS_REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
LANGUAGE_COUNTS = {"en": 64, "zh": 64}


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stable_key(dataset: str, sample_id: str) -> tuple[str, str]:
    material = f"{ALGORITHM_VERSION}:{RANDOM_SEED}:{dataset}:{sample_id}"
    return sha256_bytes(material.encode("utf-8")), sample_id


def _speaker_balanced(
    rows: Iterable[dict[str, Any]], *, dataset: str, limit: int
) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row["speaker_id"])].append(row)
    if not groups:
        raise ValueError(f"{dataset} has no samples")
    for values in groups.values():
        values.sort(key=lambda item: _stable_key(dataset, str(item["sample_id"])))
    selected: list[dict[str, Any]] = []
    cursor = 0
    while len(selected) < limit:
        emitted = False
        for speaker in sorted(groups):
            values = groups[speaker]
            if cursor >= len(values):
                continue
            selected.append(values[cursor])
            emitted = True
            if len(selected) == limit:
                return selected
        if not emitted:
            raise ValueError(f"{dataset} contains fewer than {limit} samples")
        cursor += 1
    return selected


def _seed_rows(extracted: Path, language: str) -> list[dict[str, Any]]:
    rows = []
    meta = extracted / language / "meta.lst"
    for line_number, line in enumerate(meta.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        values = line.split("|")
        if len(values) != 4:
            raise ValueError(f"unexpected Seed-TTS row width at {meta}:{line_number}")
        sample_id, prompt_text, prompt_path, target_text = values
        target_path = Path(language) / "wavs" / f"{sample_id}.wav"
        prompt_relative = Path(language) / prompt_path
        target = extracted / target_path
        prompt = extracted / prompt_relative
        if not target.is_file() or not prompt.is_file():
            raise FileNotFoundError(f"Seed-TTS media missing for {sample_id}")
        rows.append(
            {
                "sample_id": f"seed-{language}-{sample_id}",
                "language": language,
                "speaker_id": prompt_relative.stem,
                "text": target_text.strip(),
                "reference": target_text.strip(),
                "source_path": (Path("seedtts_testset") / target_path).as_posix(),
                "source_sha256": sha256_file(target),
                "reference_audio_path": (
                    Path("seedtts_testset") / prompt_relative
                ).as_posix(),
                "reference_audio_sha256": sha256_file(prompt),
                "reference_audio_text": prompt_text.strip(),
            }
        )
    return rows


def build_seed_tts(dataset_root: Path, extracted_root: Path) -> dict[str, Any]:
    source_root = dataset_root / "Seed-TTS-Eval"
    archive = source_root / "seedtts_testset.tar"
    receipt = source_root / ".omni-flow-source-receipt.json"
    samples = []
    for language, limit in LANGUAGE_COUNTS.items():
        samples.extend(
            _speaker_balanced(
                _seed_rows(extracted_root, language),
                dataset=f"seed_tts_eval:{language}",
                limit=limit,
            )
        )
    return _selection(
        selection_id="seed-tts-eval-fixed128-v1",
        dataset="seed_tts_eval",
        revision=SEED_TTS_REVISION,
        source_files={
            "seedtts_testset.tar": sha256_file(archive),
            "README.md": sha256_file(source_root / "README.md"),
        },
        source_receipt=receipt,
        samples=samples,
    )


def _fleurs_rows(tsv: Path, locale: str, language: str) -> list[dict[str, Any]]:
    result = []
    with tsv.open("r", encoding="utf-8", newline="") as stream:
        for line_number, values in enumerate(csv.reader(stream, delimiter="\t"), 1):
            if len(values) == 6 and "\t" in values[3]:
                normalized, phonemes = values[3].split("\t", 1)
                values = values[:3] + [normalized, phonemes] + values[4:]
            if len(values) != 7:
                raise ValueError(f"unexpected FLEURS row width at {tsv}:{line_number}")
            speaker_id, filename, raw_text, normalized_text, _, _, gender = values
            result.append(
                {
                    "sample_id": f"fleurs-{locale}-{Path(filename).stem}",
                    "language": language,
                    "locale": locale,
                    "speaker_id": speaker_id,
                    "gender": gender,
                    "text": normalized_text.strip(),
                    "reference": normalized_text.strip(),
                    "raw_text": raw_text.strip(),
                    "filename": filename,
                }
            )
    return result


def _fleurs_member_hashes(archive: Path, filenames: set[str]) -> dict[str, str]:
    hashes: dict[str, str] = {}
    with tarfile.open(archive, "r:gz") as source:
        for member in source:
            name = Path(member.name)
            if not member.isfile() or name.name not in filenames:
                continue
            extracted = source.extractfile(member)
            if extracted is None:
                raise ValueError(f"cannot read FLEURS archive member {member.name}")
            hashes[name.name] = sha256_bytes(extracted.read())
    missing = filenames - set(hashes)
    if missing:
        raise ValueError(f"FLEURS archive is missing {sorted(missing)}")
    return hashes


def build_fleurs(dataset_root: Path) -> dict[str, Any]:
    source_root = dataset_root / "FLEURS-en-zh"
    samples = []
    source_files: dict[str, str] = {}
    for locale, language in (("en_us", "en"), ("cmn_hans_cn", "zh")):
        tsv_relative = Path("data") / locale / "test.tsv"
        archive_relative = Path("data") / locale / "audio" / "test.tar.gz"
        tsv = source_root / tsv_relative
        archive = source_root / archive_relative
        chosen = _speaker_balanced(
            _fleurs_rows(tsv, locale, language),
            dataset=f"fleurs:{locale}",
            limit=LANGUAGE_COUNTS[language],
        )
        member_hashes = _fleurs_member_hashes(
            archive, {str(item["filename"]) for item in chosen}
        )
        for item in chosen:
            filename = str(item.pop("filename"))
            item["source_path"] = f"{archive_relative.as_posix()}::test/{filename}"
            item["source_sha256"] = member_hashes[filename]
            samples.append(item)
        source_files[tsv_relative.as_posix()] = sha256_file(tsv)
        source_files[archive_relative.as_posix()] = sha256_file(archive)
    return _selection(
        selection_id="fleurs-tts-fixed128-v1",
        dataset="fleurs_en_zh",
        revision=FLEURS_REVISION,
        source_files=source_files,
        source_receipt=source_root / ".omni-flow-source-receipt.json",
        samples=samples,
    )


def _selection(
    *,
    selection_id: str,
    dataset: str,
    revision: str,
    source_files: dict[str, str],
    source_receipt: Path,
    samples: list[dict[str, Any]],
) -> dict[str, Any]:
    samples.sort(key=lambda item: (str(item["language"]), _stable_key(dataset, str(item["sample_id"]))))
    script = Path(__file__).resolve()
    payload = {
        "contract_version": 1,
        "selection_id": selection_id,
        "dataset": dataset,
        "source_revision": revision,
        "source_receipt_sha256": sha256_file(source_receipt),
        "source_files": source_files,
        "selection_algorithm": ALGORITHM_VERSION,
        "random_seed": RANDOM_SEED,
        "generator": {
            "path": "omni_flow/ci/benchmark/tts/selection.py",
            "sha256": sha256_file(script),
        },
        "sample_count": len(samples),
        "language_counts": dict(LANGUAGE_COUNTS),
        "sample_ids_sha256": sha256_bytes(
            "\n".join(str(item["sample_id"]) for item in samples).encode("utf-8")
        ),
        "samples": samples,
    }
    verify_selection(payload)
    return payload


def verify_selection(payload: dict[str, Any]) -> None:
    samples = payload.get("samples")
    if not isinstance(samples, list) or len(samples) != 128:
        raise ValueError("formal TTS selection must contain exactly 128 samples")
    ids = [str(item.get("sample_id", "")) for item in samples]
    if any(not value for value in ids) or len(ids) != len(set(ids)):
        raise ValueError("TTS selection sample IDs must be non-empty and unique")
    counts = {language: 0 for language in LANGUAGE_COUNTS}
    for item in samples:
        language = item.get("language")
        if language not in counts:
            raise ValueError(f"unsupported TTS selection language: {language!r}")
        counts[str(language)] += 1
        for field in ("text", "reference", "speaker_id", "source_path", "source_sha256"):
            if not isinstance(item.get(field), str) or not item[field].strip():
                raise ValueError(f"sample {item.get('sample_id')!r} has no {field}")
        if len(str(item["source_sha256"])) != 64:
            raise ValueError(f"sample {item['sample_id']!r} has invalid source_sha256")
    if counts != LANGUAGE_COUNTS or payload.get("language_counts") != LANGUAGE_COUNTS:
        raise ValueError(f"TTS language strata mismatch: {counts}")
    expected_ids_hash = sha256_bytes("\n".join(ids).encode("utf-8"))
    if payload.get("sample_ids_sha256") != expected_ids_hash:
        raise ValueError("TTS selection sample ID hash mismatch")


def load_selection(path: Path, receipt_path: Path | None = None) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    verify_selection(payload)
    if receipt_path is not None:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if receipt.get("selection_sha256") != sha256_file(path):
            raise ValueError("TTS selection receipt hash mismatch")
        if receipt.get("selection_id") != payload.get("selection_id"):
            raise ValueError("TTS selection receipt identity mismatch")
    return payload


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


def write_selection(path: Path, receipt_path: Path, payload: dict[str, Any]) -> None:
    _atomic_json(path, payload)
    _atomic_json(
        receipt_path,
        {
            "contract_version": 1,
            "selection_id": payload["selection_id"],
            "selection_sha256": sha256_file(path),
            "source_revision": payload["source_revision"],
            "source_receipt_sha256": payload["source_receipt_sha256"],
            "generator_sha256": payload["generator"]["sha256"],
            "sample_count": payload["sample_count"],
            "language_counts": payload["language_counts"],
        },
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("seed_tts_eval", "fleurs_en_zh"))
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--seed-extracted-root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--verify", type=Path)
    parser.add_argument("--verify-receipt", type=Path)
    args = parser.parse_args()
    if args.verify:
        load_selection(args.verify, args.verify_receipt)
        return 0
    if not all((args.dataset, args.data_root, args.output, args.receipt)):
        parser.error("build mode requires --dataset, --data-root, --output and --receipt")
    root = args.data_root.expanduser().resolve()
    if args.dataset == "seed_tts_eval":
        if args.seed_extracted_root is None:
            parser.error("Seed-TTS build requires --seed-extracted-root")
        payload = build_seed_tts(root, args.seed_extracted_root.expanduser().resolve())
    else:
        payload = build_fleurs(root)
    write_selection(args.output, args.receipt, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
