"""Long-text segmentation shared by TTS HTTP entries."""

from __future__ import annotations

import re


_BOUNDARIES = {
    "sentence": re.compile(r".*?[.!?。！？]+(?:[\"'’”」』】）)]*)|.+$", re.S),
    "clause": re.compile(r".*?[,;:，；：、.!?。！？]+(?:[\"'’”」』】）)]*)|.+$", re.S),
}


def split_tts_text(
    text: str,
    *,
    granularity: str = "none",
    max_segment_chars: int = 0,
) -> list[str]:
    """Split text at natural boundaries, with an optional hard size cap."""

    value = str(text or "").strip()
    if not value:
        raise ValueError("input cannot be empty")
    mode = str(granularity or "none").strip().lower()
    if mode not in {"none", "sentence", "clause"}:
        raise ValueError("split_granularity must be none, sentence, or clause")
    limit = int(max_segment_chars or 0)
    if limit < 0:
        raise ValueError("max_segment_chars must be >= 0")

    natural = (
        [match.group(0).strip() for match in _BOUNDARIES[mode].finditer(value)]
        if mode != "none"
        else [value]
    )
    natural = [part for part in natural if part]
    if not limit:
        return natural

    output: list[str] = []
    for part in natural:
        output.extend(_split_at_limit(part, limit))
    return output


def _split_at_limit(text: str, limit: int) -> list[str]:
    output: list[str] = []
    rest = text.strip()
    while len(rest) > limit:
        candidate = rest[: limit + 1]
        split_at = max(
            candidate.rfind(" "),
            candidate.rfind("\n"),
            candidate.rfind("\t"),
        )
        if split_at <= 0:
            split_at = limit
        output.append(rest[:split_at].strip())
        rest = rest[split_at:].strip()
    if rest:
        output.append(rest)
    return output


__all__ = ["split_tts_text"]
