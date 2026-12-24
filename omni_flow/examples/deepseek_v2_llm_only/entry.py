import uuid
from typing import Any, Dict


from omni_flow.compute_flow.entry import EntryImpl
from omni_flow.control_flow import native
from omni_flow.compute_flow.entry.native_route import RustHttpRoute
from omni_flow.utils import logging

logger = logging.getLogger(__name__)


_OPENAI_MODELS: Dict[str, Dict[str, Any]] = {
    "deepseek-v2-llm-only-chat": {
        "family": "deepseek-v2",
        "family_label": "DeepSeek V2",
        "task": "dialog",
        "task_label": "Dialog",
        "mode": "llm_only",
        "mode_label": "LLM Only",
        "output_modalities": ["text"],
        "input_modalities": ["text"],
        "sampling_params": {
            "max_new_tokens": 512,
            "temperature": 0.0,
            "top_k": 1,
            "ignore_eos": True,
        },
        "raw_text": True,
    }
}


# Startup declaration only. The HTTP owner invokes this native transform directly.
_REQUEST_CONVERTER = native().RustImplementation("entry.chat_envelope", {
    "graph": "send_request", "timeout": 600, "text_only": True,
    "models": [{"id": name, "request_defaults": {
        "sampling_params": model["sampling_params"], "raw_text": model["raw_text"],
    }} for name, model in _OPENAI_MODELS.items()],
})


class Entry(EntryImpl):
    GRAPH_RESULTS = {"send_request": {"decode_text": True}}
    OUTPUT_PROTOCOLS = {'send_request': {'kind': 'tokens', 'tools': True}}

    def __init__(self, graph_path, config: Dict, **kwargs):
        super().__init__(
            graph_path=graph_path,
            config=config,
            server_register_query_interval=0.1,
            auto_start_outer_http=False,
            **kwargs,
        )
        self._instance_id = uuid.uuid4().hex
        bind_host, bind_port = self.resolve_entry_bind(default_host="127.0.0.1", default_port=8181)
        self.start_outer_http(
            outer_http_host=bind_host, outer_http_port=bind_port, mount_models=False,
            extra_routes=(
                ("GET", "/v1/models", self._handle_openai_models),
                ("POST", "/v1/chat/completions", self.prepared_chat_http(
                    self._prepare_chat_request,
                    chat_options={"emit_ack": False, "media_fields": [], "extension_fields":
                        self.config.get("chat_options", {}).get("extension_fields", [])})),
            ),
        )
        logger.info(
            "[entry-deepseek] http listening on %s:%s "
            "(OpenAI: /v1/models, /v1/chat/completions; health: /health; "
            "override via OMNI_FLOW_ENTRY_HOST/OMNI_FLOW_ENTRY_PORT)",
            bind_host,
            bind_port,
        )

    _handle_openai_models = RustHttpRoute("entry.models", config=lambda entry: {
        "models": _OPENAI_MODELS, "instance_id": entry._instance_id,
    })

    # Strong native binding preserves actual subclass/instance overrides at startup.
    _prepare_chat_request = _REQUEST_CONVERTER
