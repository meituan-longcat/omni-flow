"""Reusable deterministic parsing for answer-style datasets."""

from __future__ import annotations

import re
from fractions import Fraction
from typing import Any

try:
    from omni_flow.ci.benchmark.utils.dataset_utils import Sample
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
    # Paired Markdown emphasis can wrap the marker, the letter, or both.
    # Preserve letter boundaries and answer precedence after removing formatting.
    formatted = re.sub(
        r"(\*\*|__)([^\n]+?)\1",
        lambda match: "  " + match.group(2) + "  ",
        visible,
    )
    statement_start = (
        r"(?:^|(?<=[.!?;。！？；,，]))[ \t]*"
        r"(?:#{1,6}[ \t]+|[-*+][ \t]+|[✓✔✅][ \t]*)?"
        r"(?:(?:thus|therefore|hence|so)[,，]?[ \t]+|(?:所以|因此|故)[,，]?[ \t]*)?"
        r"(?:the[ \t]+)?"
    )
    explicit = re.finditer(
        statement_start + rf"(?:final\s+answer|(?:correct\s+)?answer|(?:最终|正确)?答案)\s*"
        rf"(?:(?:is|是|为)\s*)?(?:[:：]\s*)?[\(\[（]?([{valid}])"
        rf"(?=[\)\]）】.,，。:：;；\s]|是|为|正确|$)",
        formatted,
        flags=re.IGNORECASE | re.MULTILINE,
    )
    # Mentioning an option during reasoning is not selecting it. In particular,
    # a truncated response must not score from "Looking at option C" or from
    # "Option C is false". Accept bare option labels and affirmative selections.
    option_answers = re.finditer(
        statement_start + rf"(?:option|choice|选项|选择)\s*"
        rf"(?:is|:|：|是|为)?\s*[\(\[（]?([{valid}])[\)\]）]?"
        rf"(?:[ \t]+is[ \t]+(?:correct|the[ \t]+answer))?[.!。]?[ \t]*$",
        formatted,
        flags=re.IGNORECASE | re.MULTILINE,
    )
    chinese_selections = re.finditer(
        rf"(?:^|(?<=[。！？；])|所以|因此|故)[ \t]*"
        rf"(?:(?:选项|选择)\s*([{valid}])\s*(?:是|为)?正确|选\s*([{valid}])(?=[。！？!.\s]|$))",
        formatted,
        flags=re.IGNORECASE | re.MULTILINE,
    )
    # Keep source offsets so explicit forms share the first/last selection
    # contract even when headings or emphasis surround the answer.
    candidates = sorted(
        (match.start(), (match.group(1) or match.group(2)).upper())
        for match in (*explicit, *option_answers, *chinese_selections)
    )
    if candidates:
        return candidates[0 if prefer_first_explicit else -1][1]

    # A complete single-line labeled option is also an answer position.
    # Do not scan reasoning or select from a list of competing options.
    labeled = re.fullmatch(
        rf"\s*([{valid}])[.):,][ \t]+([^\n]+)", formatted, re.IGNORECASE
    )
    if labeled and not re.search(
        r"(?:^|\s)[A-Z][.):,]\s", labeled.group(2)
    ):
        return labeled.group(1).upper()

    trailing_labeled = re.search(
        rf"(?<=[.!?;。！？；])[ \t]+([{valid}])[.):,][ \t]+([^\n]+)\s*$",
        formatted,
    )
    if trailing_labeled and not re.search(
        r"(?:^|\s)[A-Z][.):,]\s", trailing_labeled.group(2)
    ):
        return trailing_labeled.group(1).upper()
    trailing_letter = re.search(
        rf"(?<=[.!?;。！？；])[ \t]+[\(\[]?([{valid}])[\)\].,:]?\s*$",
        formatted,
    )
    if trailing_letter:
        return trailing_letter.group(1).upper()

    lines = [line.strip() for line in formatted.splitlines() if line.strip()]
    terminal = lines[-1] if lines else ""
    # strip_reasoning scans earlier prose for the word "answer". Only an
    # explicit box or the terminal line may supply this fallback, otherwise a
    # rejected tentative answer could be reintroduced after the checks above.
    cleaned = strip_reasoning(formatted) if r"\boxed{" in formatted else terminal
    patterns = [
        rf"^\s*[\(\[]?([{valid}])[\)\].,:]?\s*$",
    ]
    for pattern in patterns:
        matches = re.findall(pattern, cleaned, flags=re.IGNORECASE)
        if matches:
            return str(matches[-1]).upper()
    # An incidental prose phrase such as "the best and correct answer."
    # makes strip_reasoning return ".", hiding a valid terminal answer line.
    # Recover only a standalone, in-range letter; do not scan reasoning for
    # arbitrary option letters or change explicit-answer precedence above.
    lines = [line.strip() for line in visible.splitlines() if line.strip()]
    terminal = lines[-1] if lines else ""
    terminal_match = re.fullmatch(
        rf"\s*[\(\[]?([{valid}])[\)\].,:]?\s*", terminal, re.IGNORECASE
    )
    if terminal_match:
        return terminal_match.group(1).upper()
    normalized = normalize_answer(cleaned)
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
