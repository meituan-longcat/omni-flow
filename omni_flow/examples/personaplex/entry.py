"""Native PersonaPlex protocol over the shared Compute Flow Entry executor."""
from typing import Any

from omni_flow.compute_flow.entry import EntryImpl
from omni_flow.compute_flow.entry.native_route import RustHttpRoute


class PersonaPlexEntry(EntryImpl):
    OUTPUT_PROTOCOLS = {'duplex_step': {'kind': 'media', 'tools': False}}

    WEBUI_API = "openai_realtime"
    # Every graph consumer, including HTTP and WebSocket, shares this native
    # per-session guard through initialization, graph execution and real drain.
    SERIALIZE_GRAPH_CALLS = True
    DEFAULT_CANCEL_PRE_CALL = False
    _handle_realtime = RustHttpRoute("personaplex.realtime.v1", graphs=("duplex_step",))

    def mount_webui_http(self, http_server: Any, *, mount_models: bool = True) -> None:
        super().mount_webui_http(http_server, mount_models=mount_models)
        http_server.register_route("GET", "/v1/realtime", self._handle_realtime)


__all__ = ["PersonaPlexEntry"]
