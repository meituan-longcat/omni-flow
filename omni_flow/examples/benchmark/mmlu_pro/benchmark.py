"""MMLU-Pro loading with deterministic category-balanced ordering."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from pathlib import Path
from typing import Any

try:
    from omni_flow.examples.benchmark.utils.answer_utils import (
        accuracy_summary,
        evaluate_answer,
        extract_choice,
    )
    from omni_flow.examples.benchmark.utils.dataset_utils import (
        Sample,
        format_options,
        parquet_rows,
    )
except ModuleNotFoundError:  # Direct execution from benchmark/.
    from utils.answer_utils import accuracy_summary, evaluate_answer
    from utils.answer_utils import extract_choice
    from utils.dataset_utils import Sample, format_options, parquet_rows


DEFAULT_SPLIT = "test"
# Match the official MMLU-Pro local CoT evaluator.  Reasoning models often
# need more than 512 tokens before emitting the required final answer marker.
DEFAULT_MAX_TOKENS = 2048
DATA_DIR = "MMLU-Pro"
_DEEPSEEK_BASE_PROFILE = "deepseek_v2_base_8shot"
_MODEL_PROFILE: str | None = None


def configure(*, model_profile: str | None = None) -> None:
    global _MODEL_PROFILE
    if model_profile not in (None, _DEEPSEEK_BASE_PROFILE):
        raise ValueError(f"unsupported MMLU-Pro model profile: {model_profile!r}")
    _MODEL_PROFILE = model_profile


def adapt_payload(payload, *, backend: str, model_profile: str | None, sample):
    """Keep DeepSeek-V2-Lite base prompts out of a chat template."""

    if backend == "omniflow" and model_profile == _DEEPSEEK_BASE_PROFILE:
        request = payload["input_params"]["input_request"]
        request["raw_text"] = True
        # The base checkpoint continues the few-shot document by inventing the
        # next question instead of emitting EOS.  Stop after the first answer;
        # otherwise every sample needlessly runs to 2048 tokens and repeats it.
        request["sampling_params"]["stop"] = ["\n\nQuestion:"]
    return payload


def _stable_row_key(row: dict[str, Any]) -> tuple[str, int]:
    question_id = int(row.get("question_id", -1))
    digest = hashlib.sha256(
        f"{row.get('category', '')}\0{question_id}\0{row.get('question', '')}".encode(
            "utf-8"
        )
    ).hexdigest()
    return digest, question_id


def _balanced_rows(files: list[Path]) -> list[dict[str, Any]]:
    """Round-robin categories after stable within-category shuffling.

    The upstream Parquet order groups topics unevenly.  A plain first-100 slice
    therefore changes the benchmark into a topic-specific smoke test.  This
    ordering is deterministic at the pinned dataset revision and keeps every
    prefix category-balanced without introducing a random seed dependency.
    """

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in parquet_rows(files):
        grouped[str(row.get("category") or "unknown")].append(row)
    for rows in grouped.values():
        rows.sort(key=_stable_row_key)
    ordered: list[dict[str, Any]] = []
    categories = sorted(grouped)
    cursor = 0
    while True:
        emitted = False
        for category in categories:
            rows = grouped[category]
            if cursor < len(rows):
                ordered.append(rows[cursor])
                emitted = True
        if not emitted:
            return ordered
        cursor += 1


def _format_question(row: dict[str, Any]) -> str:
    options = [str(option) for option in row.get("options") or []]
    if not options:
        raise ValueError(
            f"MMLU-Pro question {row.get('question_id')!r} has no options"
        )
    return f"Question: {row['question']}\nOptions:\n{format_options(options)}"


def _deepseek_base_prompt(
    row: dict[str, Any], demonstrations: list[dict[str, Any]]
) -> str:
    category = str(row.get("category") or "unknown")
    blocks = [
        "The following are multiple choice questions (with answers) about "
        f"{category}. Think step by step and finish each answer with "
        '"The answer is (X).", where X is the correct letter choice.'
    ]
    for demonstration in demonstrations:
        blocks.append(
            f"{_format_question(demonstration)}\n"
            f"{str(demonstration['cot_content']).strip()}"
        )
    blocks.append(f"{_format_question(row)}\nA: Let's think step by step.")
    return "\n\n".join(blocks)


def iter_samples(data_root: Path, split: str, offset: int, limit: int | None):
    root = data_root / DATA_DIR
    files = sorted((root / "data").glob(f"{split}-*.parquet"))
    if not files:
        raise FileNotFoundError(f"no {split!r} Parquet files found under {root}")
    rows = _balanced_rows(files)
    demonstrations_by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if _MODEL_PROFILE == _DEEPSEEK_BASE_PROFILE:
        validation_files = sorted((root / "data").glob("validation-*.parquet"))
        if not validation_files:
            raise FileNotFoundError(
                f"no 'validation' Parquet files found under {root}"
            )
        for demonstration in parquet_rows(validation_files):
            category = str(demonstration.get("category") or "unknown")
            demonstrations_by_category[category].append(demonstration)
        invalid = {
            category: len(category_rows)
            for category, category_rows in demonstrations_by_category.items()
            if len(category_rows) != 5
        }
        if invalid:
            raise ValueError(
                "deepseek_v2_base_8shot requires exactly five pinned MMLU-Pro "
                f"validation demonstrations per category, got {invalid}"
            )
    stop = None if limit is None else offset + limit
    for row in rows[offset:stop]:
        options = [str(option) for option in row.get("options") or []]
        if not options:
            raise ValueError(
                f"MMLU-Pro question {row.get('question_id')!r} has no options"
            )
        category = str(row.get("category") or "unknown")
        prompt = (
            _deepseek_base_prompt(row, demonstrations_by_category[category])
            if _MODEL_PROFILE == _DEEPSEEK_BASE_PROFILE
            else (
                f"{_format_question(row)}\n"
                "Reason carefully, then end with `Final answer: <letter>`."
            )
        )
        yield Sample(
            sample_id=str(row["question_id"]),
            prompt=prompt,
            media=[],
            reference=str(row["answer"]),
            choices=options,
            metadata={
                "category": category,
                "source": row.get("src"),
            },
        )


def evaluate(sample: Sample, prediction: str):
    if _MODEL_PROFILE == _DEEPSEEK_BASE_PROFILE:
        parsed = extract_choice(
            prediction, sample.choices, prefer_first_explicit=True
        )
        return parsed, parsed == str(sample.reference).strip().upper()
    return evaluate_answer(sample, prediction)


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    summary = accuracy_summary(records)
    categories: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        metadata = record.get("metadata") or {}
        categories[str(metadata.get("category") or "unknown")].append(record)
    summary["category_accuracy"] = {
        category: accuracy_summary(rows)["score"]
        for category, rows in sorted(categories.items())
    }
    summary["category_count"] = len(categories)
    summary["selection_protocol"] = "category_round_robin_sha256_v1"
    return summary
