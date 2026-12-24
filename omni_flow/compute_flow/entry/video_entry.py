"""Shared video-generation Entry base classes for offline and streaming video graphs."""

from __future__ import annotations

from .entry import EntryImpl
from .terminal import GraphHttpTerminalPolicy
from omni_flow.compute_flow.defaults import (
    DEFAULT_MAX_VIDEO_SESSIONS_UPPER_BOUND,
    DEFAULT_SERVER_REGISTER_QUERY_INTERVAL_S,
)


class VideoEntry(EntryImpl):
    """Common graph-NDJSON Entry base for video generation pipelines."""

    WEBUI_API = "openai_chat"
    OPENAI_CHAT_EXTENSION_FIELDS = (*EntryImpl.OPENAI_CHAT_EXTENSION_FIELDS, "response")
    SERVER_REGISTER_QUERY_INTERVAL = DEFAULT_SERVER_REGISTER_QUERY_INTERVAL_S
    OUTPUT_PROTOCOLS = {"generate_video": {"kind": "media", "tools": False}}
    GRAPH_HTTP_TERMINAL_POLICIES = {
        "generate_video": GraphHttpTerminalPolicy(
            retain_keys=("response",),
            required_keys=("response",),
        )
    }


class StreamingVideoEntry(VideoEntry):
    """Shared Entry base for interactive streaming video + camera-update pipelines."""

    MAX_VIDEO_SESSIONS_UPPER_BOUND = DEFAULT_MAX_VIDEO_SESSIONS_UPPER_BOUND
    STREAM_VIDEO_GRAPH_NAME = "generate_stream_video"
    CAMERA_UPDATE_GRAPH_NAME = "update_video_camera"

    OUTPUT_PROTOCOLS = {
        "generate_stream_video": {"kind": "media", "tools": False},
        "update_video_camera": {"kind": "media", "tools": False},
    }
    GRAPH_HTTP_TERMINAL_POLICIES = {
        "generate_stream_video": GraphHttpTerminalPolicy(
            retain_keys=("video_event",),
            required_keys=("video_event",),
        ),
        "update_video_camera": GraphHttpTerminalPolicy(
            retain_keys=("camera_ack",),
            required_keys=("camera_ack",),
        ),
    }

    def __init__(self, graph_path, config, **kwargs):
        upper = int(self.MAX_VIDEO_SESSIONS_UPPER_BOUND)
        self._video_limit = int((config or {}).get("max_video_sessions", upper))
        if not 1 <= self._video_limit <= upper:
            raise ValueError(
                f"max_video_sessions must be in [1,{upper}] to reserve control capacity"
            )
        self.GRAPH_HTTP_REQUEST_LIMITS = {
            self.STREAM_VIDEO_GRAPH_NAME: self._video_limit
        }
        super().__init__(graph_path, config, **kwargs)


__all__ = (
    "StreamingVideoEntry",
    "VideoEntry",
)
