"""MathVision loading, prompting and deterministic scoring."""

from __future__ import annotations

from pathlib import Path

try:
    from omni_flow.examples.benchmark.utils.answer_utils import accuracy_summary, evaluate_answer
    from omni_flow.examples.benchmark.utils.dataset_utils import (
        Sample,
        format_options,
        image_bytes,
        image_media,
        parse_options,
        selected_rows,
    )
except ModuleNotFoundError:  # Direct execution from benchmark/.
    from utils.answer_utils import accuracy_summary, evaluate_answer
    from utils.dataset_utils import Sample, format_options, image_bytes, image_media, parse_options, selected_rows

DEFAULT_SPLIT = "testmini"
DEFAULT_MAX_TOKENS = 1024
DATA_DIR = "MathVision"


def iter_samples(data_root: Path, split: str, offset: int, limit: int | None):
    root = data_root / DATA_DIR
    files = sorted((root / "data").glob(f"{split}-*.parquet"))
    if not files:
        raise FileNotFoundError(f"no {split!r} Parquet files found under {root}")
    for index, row in selected_rows(files, offset, limit):
        options = parse_options(row.get("options"))
        option_block = f"\nOptions:\n{format_options(options)}" if options else ""
        prompt = (
            f"Question: {row['question']}{option_block}\n"
            "Solve the problem and give only the final answer. "
            "For multiple choice, give only the option letter."
        )
        image = row.get("decoded_image") or row.get("image")
        yield Sample(
            str(row.get("id", index)),
            prompt,
            [image_media(image_bytes(image, root))],
            row["answer"],
            options,
            {"subject": row.get("subject"), "level": row.get("level")},
        )


def evaluate(sample: Sample, prediction: str):
    return evaluate_answer(sample, prediction)


def summarize(records: list[dict]):
    return accuracy_summary(records)
