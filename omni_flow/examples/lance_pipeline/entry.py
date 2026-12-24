"""Lance HTTP/WebUI entry using the framework's graph-NDJSON adapter."""

from omni_flow.compute_flow.entry import EntryImpl, GraphHttpTerminalPolicy


class Entry(EntryImpl):
    OUTPUT_PROTOCOLS = {'understand': {'kind': 'tokens', 'tools': False},
     'generate_image': {'kind': 'media', 'tools': False},
     'generate_video': {'kind': 'media', 'tools': False}}

    WEBUI_API = "openai_chat"
    SERVER_REGISTER_QUERY_INTERVAL = 0.1
    GRAPH_HTTP_TERMINAL_POLICIES = {
        graph_name: GraphHttpTerminalPolicy(
            retain_keys=("response_json", "latents_summary"),
            required_keys=("response_json",),
        )
        for graph_name in ("generate_image", "generate_video")
    }


__all__ = ["Entry"]
