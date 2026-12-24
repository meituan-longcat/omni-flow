"""GSM8K text-only loading and deterministic final-answer scoring."""

from __future__ import annotations

import re
from pathlib import Path

try:
    from omni_flow.ci.benchmark.utils.answer_utils import (
        accuracy_summary,
        answers_equal,
    )
    from omni_flow.ci.benchmark.utils.dataset_utils import Sample, selected_rows
except ModuleNotFoundError:  # Direct execution from benchmark/.
    from utils.answer_utils import accuracy_summary, answers_equal
    from utils.dataset_utils import Sample, selected_rows


DEFAULT_SPLIT = "test"
DEFAULT_MAX_TOKENS = 128
DATA_DIR = "GSM8K"
_MODEL_PROFILE: str | None = None
_DEEPSEEK_BASE_PROFILE = "deepseek_v2_base_8shot"


def configure(*, model_profile: str | None = None) -> None:
    """Select the prompting protocol appropriate for the served checkpoint."""

    global _MODEL_PROFILE
    if model_profile not in (None, _DEEPSEEK_BASE_PROFILE):
        raise ValueError(f"unsupported GSM8K model profile: {model_profile!r}")
    _MODEL_PROFILE = model_profile


def adapt_payload(payload, *, backend: str, model_profile: str | None, sample):
    """Use the base checkpoint's raw completion prompt through Chat Completions."""

    if backend == "openai" and model_profile == _DEEPSEEK_BASE_PROFILE:
        payload["raw_text"] = True
        # The base checkpoint often continues the few-shot document with a
        # fabricated next question.  Only the first answer belongs to the
        # measured sample; stop there instead of spending the remaining token
        # budget on unrelated repetitions.
        payload["stop"] = ["\n\nQuestion:"]
    return payload


def _few_shot_prompt(question: str, demonstrations: list[tuple[str, str]]) -> str:
    blocks = [
        f"Question: {demo_question}\nAnswer: {demo_answer.strip()}"
        for demo_question, demo_answer in demonstrations
    ]
    blocks.append(f"Question: {question}\nAnswer:")
    return "\n\n".join(blocks)


def reference_answer(value: str) -> str:
    """Extract the official numeric answer following GSM8K's #### marker."""
    matches = re.findall(r"####\s*([^\r\n]+)", str(value))
    if not matches:
        raise ValueError("GSM8K answer does not contain the official #### marker")
    return matches[-1].strip()


_NUMERIC_ANSWER = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:/\d+)?%?")


def prediction_answer(value: str) -> str:
    """Extract a final GSM8K number without treating prose as the answer.

    The benchmark asks for the canonical ``####`` marker.  The fallbacks keep
    older chat checkpoints scoreable when they wrap the answer in a final
    sentence, while never searching the full chain of thought for a matching
    reference value.
    """

    text = str(value).strip()
    marked = re.findall(r"####\s*(" + _NUMERIC_ANSWER.pattern + r")", text)
    if marked:
        return marked[0] if _MODEL_PROFILE == _DEEPSEEK_BASE_PROFILE else marked[-1]
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return ""
    final_line = lines[-1]
    numbers = _NUMERIC_ANSWER.findall(final_line)
    if not numbers:
        return ""
    if re.match(r"^(?:final\s+answer|answer|therefore|so)\b", final_line, re.I):
        return numbers[0]
    if "=" in final_line:
        rhs = _NUMERIC_ANSWER.findall(final_line.rsplit("=", 1)[-1])
        if rhs:
            return rhs[0]
    return numbers[-1]


def iter_samples(data_root: Path, split: str, offset: int, limit: int | None):
    root = data_root / DATA_DIR
    files = sorted((root / "main").glob(f"{split}-*.parquet"))
    if not files:
        raise FileNotFoundError(f"no {split!r} Parquet files found under {root}")
    demonstrations: list[tuple[str, str]] = []
    if _MODEL_PROFILE == _DEEPSEEK_BASE_PROFILE:
        train_files = sorted((root / "main").glob("train-*.parquet"))
        if not train_files:
            raise FileNotFoundError(f"no 'train' Parquet files found under {root}")
        demonstrations = [
            (str(row["question"]), str(row["answer"]))
            for _, row in selected_rows(train_files, 0, 8)
        ]
        if len(demonstrations) != 8:
            raise ValueError(
                "deepseek_v2_base_8shot requires exactly 8 pinned GSM8K "
                f"training demonstrations, found {len(demonstrations)}"
            )
    for index, row in selected_rows(files, offset, limit):
        question = str(row["question"])
        prompt = (
            _few_shot_prompt(question, demonstrations)
            if demonstrations
            else (
                f"Problem: {question}\n"
                "Return only the final numeric answer on one line in the exact "
                "form `#### <number>`. Do not include reasoning, explanation, "
                "units, or any other text."
            )
        )
        yield Sample(
            sample_id=str(index),
            prompt=prompt,
            media=[],
            reference=reference_answer(str(row["answer"])),
            metadata={"official_answer_format": "gsm8k_hash_marker"},
        )


def evaluate(sample: Sample, prediction: str):
    # The numeric answer has already been extracted. Sending it through the
    # prose parser again can split a decimal into sentences (2.5 -> 5) and
    # accidentally award credit for a wrong answer.
    parsed = prediction_answer(prediction)
    return parsed or None, bool(parsed) and answers_equal(parsed, sample.reference)


def summarize(records: list[dict]):
    return accuracy_summary(records)
