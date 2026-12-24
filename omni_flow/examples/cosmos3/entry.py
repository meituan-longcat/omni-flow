"""Cosmos3 graph-NDJSON entry shared by video and action graphs."""

from omni_flow.compute_flow.entry import EntryImpl, GraphHttpTerminalPolicy


class Entry(EntryImpl):
    """Serve request-scoped generation, action, and Reasoner graph calls."""
    OUTPUT_PROTOCOLS = {'reason': {'kind': 'tokens', 'tools': False},
     'predict_action': {'kind': 'media', 'tools': False},
     'forward_dynamics': {'kind': 'media', 'tools': False},
     'generate_video': {'kind': 'media', 'tools': False}}


    WEBUI_API = "openai_chat"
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


__all__ = ["Entry"]
