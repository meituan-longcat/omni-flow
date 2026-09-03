"""Qwen3-VL HTTP entry using the reusable Entry compute node."""

import os

from omni_flow.compute_flow.entry import EntryImpl


class Entry(EntryImpl):
    """Qwen3-VL graph NDJSON entry."""

    WEBUI_API = "graph_ndjson"
    SERVER_REGISTER_QUERY_INTERVAL = 0.1

    def __init__(self, graph_path, config, **kwargs):
        super().__init__(
            graph_path=graph_path,
            config=config,
            outer_http_host=os.environ.get(
                "OMNI_FLOW_VL_HTTP_HOST", "127.0.0.1"
            ),
            outer_http_port=int(
                os.environ.get("OMNI_FLOW_VL_HTTP_PORT", "8181")
            ),
            **kwargs,
        )


__all__ = ["Entry"]
