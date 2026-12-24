"""Shared realtime compute-flow primitives.

The package owns realtime framing and ordered finite graph-call execution. Model
examples retain only their graph-request and output-projection adapters.
"""

from .pcm import PcmFrame, PcmFrameBuffer, decode_base64_pcm
from .playback import NativePlaybackLedgerBase, coerce_int_list
from .prefill import RealtimePrefillGate, RealtimePrefillPolicy
from .session import (
    OrderedRealtimeGraphQueue,
    RealtimeSessionAttachment,
    RealtimeSessionPhase,
    RealtimeSessionRegistry,
    RealtimeWork,
    resolve_realtime_session_id,
)
from .websocket import RealtimeJsonWriter

# Startup bindings only; deployed Rust media services own runtime processing.
from .vad import (
    SERVER_VAD_PROFILE_NAMES,
    SERVER_VAD_PROFILE_OPTIONS,
    register_vad_provider,
    resolve_server_vad_options,
)
from .video import decode_base64_jpeg

__all__ = [
    "NativePlaybackLedgerBase",
    "OrderedRealtimeGraphQueue",
    "PcmFrame",
    "PcmFrameBuffer",
    "RealtimeJsonWriter",
    "RealtimePrefillGate",
    "RealtimePrefillPolicy",
    "RealtimeSessionAttachment",
    "RealtimeSessionPhase",
    "RealtimeSessionRegistry",
    "RealtimeWork",
    "SERVER_VAD_PROFILE_NAMES",
    "SERVER_VAD_PROFILE_OPTIONS",
    "coerce_int_list",
    "decode_base64_jpeg",
    "decode_base64_pcm",
    "register_vad_provider",
    "resolve_realtime_session_id",
    "resolve_server_vad_options",
]
