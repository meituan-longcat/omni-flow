"""Reusable deterministic parsing for answer-style datasets."""

from __future__ import annotations

import re
from fractions import Fraction
from typing import Any

try:
    from omni_flow.examples.benchmark.utils.dataset_utils import Sample
except ModuleNotFoundError:  # Direct execution from benchmark/.
    from utils.dataset_utils import Sample


def strip_reasoning(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = text.replace("```json", "").replace("```", "").strip()
    boxed_start = text.rfind(r"\boxed{")
    if boxed_start >= 0:
        depth = 1
        value_start = boxed_start + len(r"\boxed{")
        for index in range(value_start, len(text)):
            if text[index] == "{":
                depth += 1
            elif text[index] == "}":
                depth -= 1
                if depth == 0:
                    return text[value_start:index].strip()
    match = re.search(
        r"(?:final\s+answer|answer)\s*(?:is|:)?\s*(.+)$",
        text,
        re.IGNORECASE | re.MULTILINE,
    )
    if match:
        return match.group(1).strip()
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else ""


def normalize_answer(value: Any) -> str:
    text = strip_reasoning(str(value)).casefold()
    text = text.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    text = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"\1/\2", text)
    text = re.sub(r"\\text\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"[\s`*_{}$\\]", "", text)
    return re.sub(r"[.!?,;:]+$", "", text)


def answer_candidates(text: str) -> list[str]:
    """Return concise candidates only from explicit or terminal answer positions."""

    visible = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    candidates: list[str] = []
    for match in re.finditer(
        r"(?:final\s+answer|answer|答案)\s*(?:is|:|：|是|为)?\s*([^\n]+)",
        visible,
        flags=re.IGNORECASE,
    ):
        value = match.group(1).strip()
        candidates.extend((value, re.split(r"[,，。;；:]", value, maxsplit=1)[0]))

    lines = [line.strip() for line in visible.splitlines() if line.strip()]
    terminal = lines[-1] if lines else visible.strip()
    sentences = [
        value.strip()
        for value in re.split(r"(?<=[.!?。！？])\s*", terminal)
        if value.strip()
    ]
    if sentences:
        terminal = sentences[-1]
    candidates.append(terminal)
    words = re.findall(r"[A-Za-z]+|[-+]?\d+(?:[./]\d+)?%?", terminal)
    if words:
        candidates.append(words[0])
        if len(words) == 1 or re.match(
            r"(?:thus|therefore|hence|so\b|最终|所以|结论)",
            terminal,
            flags=re.IGNORECASE,
        ):
            candidates.append(words[-1])
    return [candidate for candidate in candidates if candidate]


def extract_choice(
    text: str, choices: list[str], *, prefer_first_explicit: bool = False
) -> str | None:
    valid = (
        "".join(chr(65 + index) for index in range(len(choices)))
        or "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    )
    # Prefer an explicit answer marker before strip_reasoning removes that
    # marker.  Models commonly append the selected option text, for example
    # ``Final answer: G. exactly 3 years``; the letter remains unambiguous and
    # must not be discarded merely because explanatory text follows it.
    visible = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    explicit = re.findall(
        rf"(?:final\s+answer|answer|option|choice|答案|选项|选择)\s*"
        rf"(?:is|:|：|是|为)?\s*[\(\[（]?([{valid}])"
        rf"(?=[\)\]）】.,，。:：;；\s]|是|为|正确|$)",
        visible,
        flags=re.IGNORECASE,
    )
    if explicit:
        selected = explicit[0] if prefer_first_explicit else explicit[-1]
        return str(selected).upper()

    cleaned = strip_reasoning(text)
    patterns = [
        rf"^\s*[\(\[]?([{valid}])[\)\].,:]?\s*$",
        rf"\b([{valid}])\b\s*$",
    ]
    for pattern in patterns:
        matches = re.findall(pattern, cleaned, flags=re.IGNORECASE)
        if matches:
            return str(matches[-1]).upper()
    for candidate in (cleaned, *answer_candidates(text)):
        normalized = normalize_answer(candidate)
        for index, choice in enumerate(choices):
            if normalized == normalize_answer(choice):
                return chr(65 + index)
    return None


def numeric_value(value: Any) -> Fraction | None:
    text = normalize_answer(value).replace(",", "")
    percent = text.endswith("%")
    if percent:
        text = text[:-1]
    text = re.sub(r"^(?:usd|rmb|￥|¥|\$)", "", text)
    try:
        result = Fraction(text)
    except (ValueError, ZeroDivisionError):
        return None
    return result / 100 if percent else result


def answers_equal(prediction: str, reference: Any) -> bool:
    if normalize_answer(prediction) == normalize_answer(reference):
        return True
    left, right = numeric_value(prediction), numeric_value(reference)
    return left is not None and right is not None and left == right


def evaluate_answer(sample: Sample, prediction: str) -> tuple[Any, bool]:
    if sample.choices or re.fullmatch(
        r"[A-Z]", str(sample.reference).strip(), re.IGNORECASE
    ):
        parsed = extract_choice(prediction, sample.choices)
        return (
            parsed,
            parsed is not None and parsed == str(sample.reference).strip().upper(),
        )
    parsed = strip_reasoning(prediction)
    if parsed and answers_equal(parsed, sample.reference):
        return parsed, True
    for candidate in answer_candidates(prediction):
        if answers_equal(candidate, sample.reference):
            return candidate, True
    return parsed or None, False


def accuracy_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    correct = sum(record["correct"] is True for record in records)
    return {
        "metric": "rule_accuracy",
        "score_protocol": "deterministic_rule_v1",
        "score": correct / len(records) if records else 0.0,
        "correct_count": correct,
        "accuracy": correct / len(records) if records else 0.0,
    }
