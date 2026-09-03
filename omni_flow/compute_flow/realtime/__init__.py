"""Shared realtime compute-flow primitives.

The package owns realtime framing and ordered finite graph-call execution. Model
examples retain only their graph-request and output-projection adapters.
"""

from .pcm import PcmFrame, PcmFrameBuffer, decode_base64_pcm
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

# VAD and video providers live beside the framing/session primitives so there is
# one public realtime package and one provider registry per process.
from .vad import (
    SERVER_VAD_PROFILE_NAMES,
    SERVER_VAD_PROFILE_OPTIONS,
    StreamingVad,
    TenVad,
    VadEvent,
    create_vad_provider,
    register_vad_provider,
    resolve_server_vad_options,
)
from .video import (
    VideoFrameSampler,
    VideoSampler,
    create_video_sampler_provider,
    decode_base64_jpeg,
    register_video_sampler_provider,
)

__all__ = [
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
    "StreamingVad",
    "TenVad",
    "VadEvent",
    "VideoFrameSampler",
    "VideoSampler",
    "create_vad_provider",
    "create_video_sampler_provider",
    "decode_base64_jpeg",
    "decode_base64_pcm",
    "register_vad_provider",
    "register_video_sampler_provider",
    "resolve_realtime_session_id",
    "resolve_server_vad_options",
]
