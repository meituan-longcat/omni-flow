#!/usr/bin/env python3
"""Backward-compatible ASR entrypoint for the shared stream contract."""

from __future__ import annotations

import json
from pathlib import Path
import sys

try:
    from omni_flow.compute_flow.entry.stream_protocol import (
        FRAME_KINDS,
        StreamProtocolError,
        parse_frame,
        parse_stream,
        validate_frame,
        validate_frames,
    )
except ModuleNotFoundError:
    repository_root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(repository_root))
    from omni_flow.compute_flow.entry.stream_protocol import (  # type: ignore[no-redef]
        FRAME_KINDS,
        StreamProtocolError,
        parse_frame,
        parse_stream,
        validate_frame,
        validate_frames,
    )


# Preserve the public exception imported by existing ASR clients and tests.
ASRStreamProtocolError = StreamProtocolError

__all__ = [
    "ASRStreamProtocolError",
    "FRAME_KINDS",
    "parse_frame",
    "parse_stream",
    "validate_frame",
    "validate_frames",
]


def main() -> int:
    try:
        frames = parse_stream(sys.stdin.buffer)
    except StreamProtocolError as error:
        print(f"ASR protocol validation failed: {error}", file=sys.stderr)
        return 1
    # The compatibility filter remains transactional: downstream assertions
    # see no partial stream if a later line is malformed.
    for frame in frames:
        print(json.dumps(frame, ensure_ascii=False, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
