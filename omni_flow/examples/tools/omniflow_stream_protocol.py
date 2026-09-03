#!/usr/bin/env python3
"""Generic fail-closed validator for an OmniFlow NDJSON stream on stdin.

The implementation is shared with the ASR clients, but this neutral entrypoint
lets any example validate HTTP status *and* the complete response protocol
before releasing canonical frames to CI assertions.
"""

from __future__ import annotations

import sys
import json
from pathlib import Path

try:
    from omni_flow.compute_flow.entry.stream_protocol import (
        FRAME_KINDS,
        StreamProtocolError,
        parse_frame,
        parse_stream,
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
        validate_frames,
    )

__all__ = [
    "FRAME_KINDS",
    "StreamProtocolError",
    "parse_frame",
    "parse_stream",
    "validate_frames",
]


def main() -> int:
    """Validate and forward frames immediately so client timing stays real.

    A malformed/post-finish frame may arrive after earlier valid frames were
    forwarded, but the process then exits non-zero.  Load clients treat that as
    a failed request, while retaining true per-frame arrival timestamps.
    """

    frames: list[dict] = []
    finished = False
    try:
        for line_number, raw in enumerate(sys.stdin.buffer, start=1):
            if not raw.strip():
                continue
            if finished:
                raise StreamProtocolError("finish frame must terminate the stream")
            frame = parse_frame(raw, line_number=line_number)
            if frame.get("kind") == "error":
                raise StreamProtocolError(
                    f"server error at frame {line_number}: "
                    f"{frame.get('data') or 'backend failed'}"
                )
            frames.append(frame)
            print(
                json.dumps(frame, ensure_ascii=False, separators=(",", ":")),
                flush=True,
            )
            finished = frame.get("kind") == "finish"
        validate_frames(frames)
    except StreamProtocolError as error:
        print(f"OmniFlow protocol validation failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
