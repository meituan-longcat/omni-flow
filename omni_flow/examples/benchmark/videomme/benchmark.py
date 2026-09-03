"""VideoMME loading, video formatting, prompting and scoring."""

from __future__ import annotations

import zipfile
from pathlib import Path

try:
    from omni_flow.examples.benchmark.utils.answer_utils import accuracy_summary, evaluate_answer
    from omni_flow.examples.benchmark.utils.dataset_utils import (
        Media,
        Sample,
        format_options,
        parse_options,
        selected_rows,
    )
except ModuleNotFoundError:  # Direct execution from benchmark/.
    from utils.answer_utils import accuracy_summary, evaluate_answer
    from utils.dataset_utils import Media, Sample, format_options, parse_options, selected_rows

DEFAULT_SPLIT = "test"
DEFAULT_MAX_TOKENS = 64
DATA_DIR = "VideoMME"

_ARCHIVE_INDEX: dict[Path, dict[str, tuple[Path, str]]] = {}


def archive_index(root: Path) -> dict[str, tuple[Path, str]]:
    if root in _ARCHIVE_INDEX:
        return _ARCHIVE_INDEX[root]
    index = {}
    for archive in sorted(root.glob("videos_chunked_*.zip")):
        with zipfile.ZipFile(archive) as zipped:
            for member in zipped.namelist():
                if member.endswith(".mp4"):
                    index[Path(member).stem] = (archive, member)
    _ARCHIVE_INDEX[root] = index
    return index


def video_bytes(root: Path, video_id: str) -> bytes:
    extracted = root / "data" / f"{video_id}.mp4"
    if extracted.is_file():
        return extracted.read_bytes()
    location = archive_index(root).get(video_id)
    if location is None:
        raise FileNotFoundError(f"video {video_id!r} not found under {root}")
    archive, member = location
    with zipfile.ZipFile(archive) as zipped:
        return zipped.read(member)


def iter_samples(data_root: Path, split: str, offset: int, limit: int | None):
    root = data_root / DATA_DIR
    files = sorted((root / "videomme").glob(f"{split}-*.parquet"))
    if not files:
        raise FileNotFoundError(f"no {split!r} Parquet files found under {root}")
    for index, row in selected_rows(files, offset, limit):
        options = parse_options(row.get("options"))
        prompt = (
            f"Question: {row['question']}\nOptions:\n{format_options(options)}\n"
            "Answer with only the option letter."
        )
        video_id = str(row.get("videoID") or row.get("video_id"))
        yield Sample(
            str(row.get("question_id", index)),
            prompt,
            [Media("video", video_bytes(root, video_id), "video/mp4")],
            row["answer"],
            options,
            {
                "video_id": video_id,
                "duration": row.get("duration"),
                "domain": row.get("domain"),
                "sub_category": row.get("sub_category"),
                "task_type": row.get("task_type"),
            },
        )


def evaluate(sample: Sample, prediction: str):
    return evaluate_answer(sample, prediction)


def summarize(records: list[dict]):
    return accuracy_summary(records)
