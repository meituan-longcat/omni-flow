"""Deterministic corpus-level ASR normalization and error metrics."""

from __future__ import annotations

import re
import unicodedata
from typing import Any


def normalized_words(value: Any) -> list[str]:
    normalized = unicodedata.normalize("NFKC", str(value)).casefold()
    return re.findall(r"[^\W_]+(?:'[^\W_]+)?", normalized, flags=re.UNICODE)


def edit_distance(reference: list[str], hypothesis: list[str]) -> int:
    row = list(range(len(hypothesis) + 1))
    for index, expected in enumerate(reference, 1):
        previous, row = row, [index] + [0] * len(hypothesis)
        for column, actual in enumerate(hypothesis, 1):
            row[column] = min(
                previous[column] + 1,
                row[column - 1] + 1,
                previous[column - 1] + (expected != actual),
            )
    return row[-1]


def evaluate_transcript(reference: Any, prediction: str) -> tuple[str, bool]:
    expected = normalized_words(reference)
    actual = normalized_words(prediction)
    return " ".join(actual), actual == expected


def corpus_error_summary(
    records: list[dict[str, Any]], *, score_protocol: str
) -> dict[str, Any]:
    word_errors = 0
    character_errors = 0
    reference_word_count = 0
    reference_character_count = 0
    exact_count = 0
    for record in records:
        reference = normalized_words(record.get("reference", ""))
        hypothesis = (
            normalized_words(record.get("prediction", "")) if record.get("ok") else []
        )
        reference_characters = list("".join(reference))
        hypothesis_characters = list("".join(hypothesis))
        word_errors += edit_distance(reference, hypothesis)
        character_errors += edit_distance(reference_characters, hypothesis_characters)
        reference_word_count += len(reference)
        reference_character_count += len(reference_characters)
        exact_count += hypothesis == reference
    wer = word_errors / reference_word_count if reference_word_count else 0.0
    cer = (
        character_errors / reference_character_count
        if reference_character_count
        else 0.0
    )
    return {
        "metric": "wer_score",
        "score_protocol": score_protocol,
        "score": max(0.0, 1.0 - wer),
        "wer": wer,
        "cer": cer,
        "wer_score": max(0.0, 1.0 - wer),
        "cer_score": max(0.0, 1.0 - cer),
        "word_error_count": word_errors,
        "reference_word_count": reference_word_count,
        "character_error_count": character_errors,
        "reference_character_count": reference_character_count,
        "exact_transcript_rate": exact_count / len(records) if records else 0.0,
    }
