"""Cosmos3 graph-NDJSON entry shared by video and action graphs."""

import os

from omni_flow.compute_flow.entry import EntryImpl, GraphHttpTerminalPolicy


class Entry(EntryImpl):
    """Serve request-scoped generation, action, and Reasoner graph calls."""

    WEBUI_API = "graph_ndjson"
    SERVER_REGISTER_QUERY_INTERVAL = 0.1
    GRAPH_HTTP_TERMINAL_POLICIES = {
        "generate_video": GraphHttpTerminalPolicy(
            retain_keys=("video_response",), required_keys=("video_response",)
        ),
        "forward_dynamics": GraphHttpTerminalPolicy(
            retain_keys=("video_response",), required_keys=("video_response",)
        ),
        "predict_action": GraphHttpTerminalPolicy(
            retain_keys=("action_response",), required_keys=("action_response",)
        ),
    }

    def __init__(self, graph_path, config, **kwargs):
        super().__init__(
            graph_path=graph_path,
            config=config,
            outer_http_host=os.environ.get("OMNI_FLOW_ENTRY_HOST", "127.0.0.1"),
            outer_http_port=int(os.environ.get("OMNI_FLOW_ENTRY_PORT", "8181")),
            **kwargs,
        )


__all__ = ["Entry"]
