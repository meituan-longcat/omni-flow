"""Incremental generated-video session, mux and packaging contracts."""

import asyncio
import json
from threading import RLock
from time import time_ns
from types import SimpleNamespace

import pytest
import torch

from omni_flow.compute_flow.decoder.streaming_video.decoder_sessions import DecoderSessionMixin
from omni_flow.compute_flow.decoder.streaming_video.video import VideoSegmentEncoder
from omni_flow.compute_flow.decoder.streaming_video.video_mux import StreamingVideoMuxRole


def test_encoder_rejects_non_rgb_contract():
    with pytest.raises(ValueError, match="uint8"):
        VideoSegmentEncoder(24).encode_rgb(torch.zeros(1, 3, 32, 32))


def test_decoder_session_expiration_never_closes_a_leased_session():
    manager = DecoderSessionMixin()
    manager.sessions = {"leased": SimpleNamespace(closed=False),
                        "idle": SimpleNamespace(closed=False)}
    for session in manager.sessions.values():
        session.close = lambda state=session: setattr(state, "closed", True)
    manager.leased = {"leased"}
    manager.session_lock = RLock()
    idle, leased = manager.sessions["idle"], manager.sessions["leased"]
    manager._discard(lambda *_: True)
    assert idle.closed and not leased.closed
    assert list(manager.sessions) == ["leased"]


def test_mux_publishes_video_event_before_cross_role_ack():
    class Memory:
        async def get_real_tensor_async(self, values, **kwargs):
            return values

    mux = object.__new__(StreamingVideoMuxRole)
    mux.memory_manager = Memory()
    mux._initialize()
    meta = SimpleNamespace(session_id="s", gc_id="g")
    event = {"type": "progress", "generation_id": "video", "fps": 24,
             "sequence_no": 1, "started_ns": time_ns(), "ack_chunk": 0}

    async def run():
        results = []
        async for result in mux.mux(meta, {
            "video_frames": torch.empty(0, 0, 0, 3, dtype=torch.uint8),
            "frame_metadata": json.dumps(event),
        }):
            results.append(result)
        return results

    results = asyncio.run(run())
    assert list(results[0]) == ["video_event"]
    assert list(results[1]) == ["decoder_ack"]
    assert json.loads(results[1]["decoder_ack"]) == {
        "generation_id": "video", "chunk_index": 0,
    }
