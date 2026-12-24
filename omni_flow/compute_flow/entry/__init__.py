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


def __getattr__(name: str) -> Any:
    if name == "GraphHttpTerminalPolicy":
        from .terminal import GraphHttpTerminalPolicy

        return GraphHttpTerminalPolicy
    if name in {"AsrEntry", "build_asr_output_protocols"}:
        from .asr import AsrEntry, build_asr_output_protocols

        return {
            "AsrEntry": AsrEntry,
            "build_asr_output_protocols": build_asr_output_protocols,
        }[name]
    if name in {"StreamingVideoEntry", "VideoEntry"}:
        from .video_entry import StreamingVideoEntry, VideoEntry

        return {
            "StreamingVideoEntry": StreamingVideoEntry,
            "VideoEntry": VideoEntry,
        }[name]
    if name in {"EntryImpl", "TtsEntry"}:
        from .entry import EntryImpl, TtsEntry

        return {"EntryImpl": EntryImpl, "TtsEntry": TtsEntry}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "AsrEntry",
    "EntryImpl",
    "FRAME_KINDS",
    "GraphHttpTerminalPolicy",
    "StreamProtocolError",
    "StreamingVideoEntry",
    "TimedTokenAccumulator",
    "TtsEntry",
    "VideoEntry",
    "build_asr_output_protocols",
    "canonical_output_token_ids",
    "output_token_delta_count",
    "parse_frame",
    "parse_stream",
    "token_ids",
    "validate_frame",
    "validate_frames",
]
