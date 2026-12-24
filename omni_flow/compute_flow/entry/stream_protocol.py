"""Strict, dependency-light helpers for OmniFlow NDJSON streams.

The wire contract is shared by Entry clients, example smoke tests, and CI.
Keeping parsing and terminal validation here prevents those consumers from
silently accepting different definitions of a successful stream.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral
from typing import Any


FRAME_KINDS = frozenset({"ack", "wait", "finish", "error"})
SYSTEM_FINISH = "__system_finish__"


class StreamProtocolError(RuntimeError):
    """The response is not a complete, valid OmniFlow NDJSON stream."""


@dataclass
class TimedTokenAccumulator:
    """Measure token deltas over the observable decode window.

    ``record`` accepts one positive token *delta* and its callback arrival
    timestamp in seconds from one consistent clock (preferably monotonic).
    The first callback may contain more than one token, so it is excluded as a
    whole from both the TPOT denominator and decode throughput.  Terminal
    frames and process teardown must not be recorded: they do not reveal when
    a generated token arrived.
    """

    first_batch_count: int = 0
    total: int = 0
    first_ts: float | None = None
    last_ts: float | None = None
    event_count: int = 0

    def record(self, token_count: int, timestamp_s: float) -> None:
        """Record one non-empty output callback."""

        if isinstance(token_count, bool) or not isinstance(token_count, Integral):
            raise TypeError("token_count must be an integer")
        count = int(token_count)
        if count < 0:
            raise ValueError("token_count cannot be negative")
        if count == 0:
            return
        timestamp = float(timestamp_s)
        if not math.isfinite(timestamp):
            raise ValueError("timestamp_s must be finite")
        if self.last_ts is not None and timestamp < self.last_ts:
            raise ValueError("token callback timestamps must be monotonic")
        if self.first_ts is None:
            self.first_ts = timestamp
            self.first_batch_count = count
        self.last_ts = timestamp
        self.total += count
        self.event_count += 1

    @property
    def decode_tokens(self) -> int:
        """Tokens observed after the first callback's complete batch."""

        return self.total - self.first_batch_count

    @property
    def decode_duration_s(self) -> float | None:
        """Time from the first token callback through the last token callback."""

        if (
            self.event_count < 2
            or self.decode_tokens <= 0
            or self.first_ts is None
            or self.last_ts is None
            or self.last_ts <= self.first_ts
        ):
            return None
        return self.last_ts - self.first_ts

    @property
    def tpot_ms(self) -> float | None:
        duration = self.decode_duration_s
        if duration is None:
            return None
        return duration * 1000.0 / self.decode_tokens

    @property
    def decode_throughput_tokens_s(self) -> float | None:
        duration = self.decode_duration_s
        if duration is None:
            return None
        return self.decode_tokens / duration

    def require_tpot_ms(self, *, label: str = "output") -> float:
        """Return TPOT or fail when the stream exposes no decode interval."""

        value = self.tpot_ms
        if value is None:
            raise RuntimeError(
                f"{label} TPOT requires at least 2 positively separated timed "
                f"output callbacks and a token after the first batch; got "
                f"callbacks={self.event_count} tokens={self.total} "
                f"first_batch_tokens={self.first_batch_count}"
            )
        return value


def token_ids(value: object, *, field: str = "output_tokens") -> list[int]:
    """Flatten a JSON token-id value and reject ambiguous metadata."""

    if value is None:
        return []
    if isinstance(value, bool):
        raise StreamProtocolError(f"{field} must contain only integer token ids")
    if isinstance(value, Integral):
        return [int(value)]
    if isinstance(value, (list, tuple)):
        flattened: list[int] = []
        for item in value:
            flattened.extend(token_ids(item, field=field))
        return flattened
    raise StreamProtocolError(f"{field} must be an integer token id or a list of ids")


def output_token_delta_count(
    data: object,
    *,
    text_fallback: bool = False,
) -> int:
    """Count one frame's explicit token delta.

    Text-only legacy streams may opt into a conservative one-token-per-output
    callback fallback.  Empty bookkeeping frames remain unobserved.
    """

    if not isinstance(data, Mapping):
        if data is None:
            return 0
        raise StreamProtocolError("stream frame data must be an object")
    count = len(token_ids(data.get("output_tokens"), field="output_tokens"))
    if count or not text_fallback:
        return count
    text = data.get("output_text")
    if isinstance(text, str):
        return int(bool(text))
    if isinstance(text, list) and all(isinstance(item, str) for item in text):
        return int(any(text))
    if text is None:
        return 0
    raise StreamProtocolError("output_text must be a string or a list of strings")


def canonical_output_token_ids(
    frames: Iterable[Mapping[str, object]],
) -> list[int]:
    """Return one generated-token sequence from validated protocol frames.

    WAIT ``output_tokens`` values are deltas.  ``full_output_tokens`` on the
    terminal frame is authoritative when present.  A legacy terminal
    ``output_tokens`` list is treated as cumulative when it starts with every
    observed WAIT delta, and otherwise as one final delta.
    """

    wait_tokens: list[int] = []
    finish_data: Mapping[str, object] | None = None
    for frame in frames:
        data = frame.get("data")
        if frame.get("kind") == "wait" and isinstance(data, Mapping):
            wait_tokens.extend(
                token_ids(data.get("output_tokens"), field="wait.data.output_tokens")
            )
        elif frame.get("kind") == "finish" and isinstance(data, Mapping):
            finish_data = data

    if finish_data is None:
        return wait_tokens
    if "full_output_tokens" in finish_data:
        return token_ids(
            finish_data.get("full_output_tokens"),
            field="finish.data.full_output_tokens",
        )
    finish_tokens = token_ids(
        finish_data.get("output_tokens"),
        field="finish.data.output_tokens",
    )
    if not wait_tokens:
        return finish_tokens
    if finish_tokens[: len(wait_tokens)] == wait_tokens:
        return finish_tokens
    return wait_tokens + finish_tokens


def validate_frame(frame: object, *, line_number: int) -> dict[str, Any]:
    """Validate one already-decoded protocol frame."""

    if not isinstance(frame, dict):
        raise StreamProtocolError(f"NDJSON line {line_number} must be an object")
    kind = frame.get("kind")
    if kind not in FRAME_KINDS:
        raise StreamProtocolError(
            f"NDJSON line {line_number} has unknown frame kind {kind!r}"
        )
    if kind in {"ack", "wait", "finish"} and not isinstance(frame.get("data"), dict):
        raise StreamProtocolError(
            f"NDJSON line {line_number} {kind} frame data must be an object "
            "(received non-object data)"
        )
    return frame


def parse_frame(raw: bytes | str, *, line_number: int) -> dict[str, Any]:
    """Decode and validate one non-empty NDJSON line."""

    if isinstance(raw, bytes):
        try:
            text = raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError as error:
            raise StreamProtocolError(
                f"NDJSON line {line_number} is not valid UTF-8"
            ) from error
    else:
        text = raw
    try:
        frame = json.loads(text)
    except (json.JSONDecodeError, TypeError) as error:
        raise StreamProtocolError(
            f"invalid NDJSON at line {line_number}: {error}"
        ) from error
    return validate_frame(frame, line_number=line_number)


def validate_frames(frames: Sequence[object]) -> None:
    """Require one physical SYSTEM_FINISH, allow earlier business finishes."""

    if not frames:
        raise StreamProtocolError("empty OmniFlow NDJSON stream")
    validated = [
        validate_frame(frame, line_number=index)
        for index, frame in enumerate(frames, start=1)
    ]
    for index, frame in enumerate(validated, start=1):
        if frame["kind"] == "error":
            raise StreamProtocolError(
                f"server error frame {index}: "
                f"{frame.get('data') or 'backend failed'}"
            )
    terminal_indexes = []
    for index, frame in enumerate(validated):
        data = frame.get("data")
        if isinstance(data, Mapping) and SYSTEM_FINISH in data:
            if frame["kind"] != "finish" or data[SYSTEM_FINISH] != []:
                raise StreamProtocolError("invalid physical SYSTEM_FINISH marker")
            terminal_indexes.append(index)
    if len(terminal_indexes) != 1:
        raise StreamProtocolError(
            "expected exactly one finish frame with the physical "
            f"SYSTEM_FINISH marker, got {len(terminal_indexes)}"
        )
    if terminal_indexes[0] != len(validated) - 1:
        raise StreamProtocolError("physical finish frame must terminate the stream")



def parse_stream(lines: Iterable[bytes | str]) -> list[dict[str, Any]]:
    """Parse a complete stream without ignoring malformed non-empty lines."""

    frames: list[dict[str, Any]] = []
    for line_number, raw in enumerate(lines, start=1):
        if not raw.strip():
            continue
        frames.append(parse_frame(raw, line_number=line_number))
    validate_frames(frames)
    return frames


__all__ = [
    "FRAME_KINDS",
    "StreamProtocolError",
    "TimedTokenAccumulator",
    "canonical_output_token_ids",
    "output_token_delta_count",
    "parse_frame",
    "parse_stream",
    "token_ids",
    "validate_frame",
    "validate_frames",
]
