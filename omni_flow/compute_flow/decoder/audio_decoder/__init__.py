"""Shared streaming and offline audio decoder contracts and runtimes."""

from .base import AudioDecoderGraphSpec, AudioDecoderHook
from omni_flow.compute_flow.utils.torch_compile import DecoderCompileSpec
from .offline_role import (
    OfflineAudioDecoderOutput,
    OfflineAudioDecoderRole,
    save_audio,
)
from .registry import (
    create_audio_decoder_hook,
    register_audio_decoder_hook,
    registered_audio_decoder_hooks,
)
from .role import StreamingAudioDecoderEngine
from .state_store import StreamStateStore
from .types import (
    AudioDecoderBatch,
    AudioDecoderResult,
    CodecChunk,
    DecodeResponse,
    StreamKey,
)

__all__ = [
    "AudioDecoderBatch",
    "AudioDecoderHook",
    "AudioDecoderGraphSpec",
    "AudioDecoderResult",
    "DecoderCompileSpec",
    "CodecChunk",
    "OfflineAudioDecoderOutput",
    "OfflineAudioDecoderRole",
    "DecodeResponse",
    "StreamKey",
    "StreamStateStore",
    "StreamingAudioDecoderEngine",
    "create_audio_decoder_hook",
    "register_audio_decoder_hook",
    "registered_audio_decoder_hooks",
    "save_audio",
]
