"""Native graph NDJSON entry with bounded video admission."""

from omni_flow.compute_flow.entry import GraphHttpTerminalPolicy, StreamingVideoEntry
from .contracts import CONTROL_GRAPH_NAME, GRAPH_NAME


class Entry(StreamingVideoEntry):
    STREAM_VIDEO_GRAPH_NAME = GRAPH_NAME
    CAMERA_UPDATE_GRAPH_NAME = CONTROL_GRAPH_NAME
    OUTPUT_PROTOCOLS = {
        GRAPH_NAME: {"kind": "media", "tools": False},
        CONTROL_GRAPH_NAME: {"kind": "media", "tools": False},
    }
    GRAPH_HTTP_TERMINAL_POLICIES = {
        GRAPH_NAME: GraphHttpTerminalPolicy(retain_keys=("video_event",), required_keys=("video_event",)),
        CONTROL_GRAPH_NAME: GraphHttpTerminalPolicy(retain_keys=("camera_ack",), required_keys=("camera_ack",)),
    }
