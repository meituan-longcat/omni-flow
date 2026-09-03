# SPDX-License-Identifier: Apache-2.0
"""Deterministic Ref2VA condition labels and Context-IR fallback."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import re
from typing import Any

from .runtime import H3RuntimeError


_HEADINGS = (
    "subject_definitions:",
    "summary:",
    "retention_analysis:",
    "detailed_description:",
    "overall_soundscape:",
    "non_diegetic_music:",
)

_SPEAKER_ID = re.compile(r"\(S[1-9]\d*(?:,S[1-9]\d*)*\)")


def canonicalize_references(
    references: Sequence[Mapping[str, Any]],
) -> tuple[Mapping[str, Any], ...]:
    """Return H3's canonical image, video, standalone-audio condition order."""

    rows = tuple(references)
    if any(item.get("kind") not in {"image", "video", "audio"} for item in rows):
        raise H3RuntimeError("Ref2VA references contain an unknown kind")
    return tuple(
        item
        for kind in ("image", "video", "audio")
        for item in rows
        if item["kind"] == kind
    )


def reference_labels(
    references: Sequence[Mapping[str, Any]],
) -> tuple[str, ...]:
    """Return the exact labels emitted into the Qwen presentation."""

    counters = {"image": 0, "video": 0, "audio": 0}
    labels: list[str] = []
    for item in canonicalize_references(references):
        kind = str(item["kind"])
        if kind == "image":
            counters["image"] += 1
            labels.append(f"<Picture {counters['image']}>")
        elif kind == "video":
            if item.get("waveform") is not None:
                counters["audio"] += 1
                labels.append(f"<Audio {counters['audio']}>")
            counters["video"] += 1
            labels.append(f"<Video {counters['video']}>")
        else:
            counters["audio"] += 1
            labels.append(f"<Audio {counters['audio']}>")
    return tuple(labels)


def ensure_ref2va_context_ir(
    prompt: str,
    references: Sequence[Mapping[str, Any]],
) -> str:
    """Validate a supplied Context-IR or wrap a plain prompt conservatively."""

    if not isinstance(prompt, str) or not prompt.strip():
        raise H3RuntimeError("Ref2VA prompt must be non-empty")
    prompt = prompt.strip()
    labels = reference_labels(references)
    present_headings = tuple(heading for heading in _HEADINGS if heading in prompt)
    if present_headings:
        missing_headings = tuple(
            heading for heading in _HEADINGS if heading not in prompt
        )
        if missing_headings:
            raise H3RuntimeError(
                "Ref2VA Context-IR is missing sections: "
                + ", ".join(missing_headings)
            )
        missing = tuple(label for label in labels if label not in prompt)
        if missing:
            raise H3RuntimeError(
                "Ref2VA Context-IR does not mention condition labels: "
                + ", ".join(missing)
            )
        if ("<d>" in prompt) != ("</d>" in prompt):
            raise H3RuntimeError("Ref2VA Context-IR contains an unbalanced <d> block")
        if "<d>" in prompt and _SPEAKER_ID.search(prompt) is None:
            raise H3RuntimeError(
                "Ref2VA dialogue requires a stable speaker ID such as (S1)"
            )
        return prompt

    definitions = []
    retention = []
    for label in labels:
        if label.startswith("<Picture"):
            definitions.append(f"{label} is the visual identity and appearance reference.")
            retention.append(f"{label}: reference - preserve its subject identity and appearance.")
        elif label.startswith("<Video"):
            definitions.append(f"{label} is the visual motion and scene reference.")
            retention.append(f"{label}: reference - follow its relevant motion and scene cues.")
        else:
            definitions.append(f"{label} is the audio performance reference.")
            retention.append(f"{label}: reference - follow its audible content, timing, and character.")
    audio_labels = [label for label in labels if label.startswith("<Audio")]
    soundscape = (
        "The target audio follows " + ", ".join(audio_labels) + " and remains synchronized with visible action."
        if audio_labels
        else "Generate natural synchronized sound for the visible action."
    )
    return "\n\n".join(
        (
            "subject_definitions:\n" + "\n".join(definitions),
            "summary:\n[reference generation] " + prompt,
            "retention_analysis:\n" + "\n".join(retention),
            "detailed_description:\n" + prompt,
            "overall_soundscape:\n" + soundscape,
            "non_diegetic_music:\nUse music only when requested or present in an audio reference.",
        )
    )


__all__ = (
    "canonicalize_references",
    "ensure_ref2va_context_ir",
    "reference_labels",
)
