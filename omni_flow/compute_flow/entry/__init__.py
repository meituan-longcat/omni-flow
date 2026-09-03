"""Reusable OmniFlow Entry compute node.

The wire-protocol helpers are intentionally dependency-light because request
clients import them in measured subprocesses.  Keep the server implementation
lazy so importing ``entry.stream_protocol`` does not also import Torch,
SGLang, aiohttp, and the complete Entry runtime.
"""

from typing import Any

from .stream_protocol import (
    FRAME_KINDS,
    StreamProtocolError,
    TimedTokenAccumulator,
    canonical_output_token_ids,
    output_token_delta_count,
    parse_frame,
    parse_stream,
    token_ids,
    validate_frame,
    validate_frames,
)
from .terminal import GraphHttpTerminalPolicy


def __getattr__(name: str) -> Any:
    if name in {"EntryImpl", "TtsEntry"}:
        from .entry import EntryImpl, TtsEntry

        return {"EntryImpl": EntryImpl, "TtsEntry": TtsEntry}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "EntryImpl",
    "FRAME_KINDS",
    "GraphHttpTerminalPolicy",
    "StreamProtocolError",
    "TimedTokenAccumulator",
    "TtsEntry",
    "canonical_output_token_ids",
    "output_token_delta_count",
    "parse_frame",
    "parse_stream",
    "token_ids",
    "validate_frame",
    "validate_frames",
]
