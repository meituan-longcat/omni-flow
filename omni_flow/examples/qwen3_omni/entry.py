"""OpenAI-compatible text + audio entry for Qwen3-Omni."""

from __future__ import annotations

from typing import Any, Dict
from omni_flow.compute_flow.entry import EntryImpl
from omni_flow.compute_flow.entry.native_route import RustHttpRoute


class Qwen3OmniEntry(EntryImpl):
    OUTPUT_PROTOCOLS = {'chat': {'kind': 'tokens',
              'tools': True,
              'tool_protocol': {'kind': 'tagged_json',
                                'start': '<tool_call>\n',
                                'end': '\n</tool_call>'}}}

    MODEL_IDS = (
        "Qwen/Qwen3-Omni-30B-A3B-Instruct",
        "qwen3-omni",
    )
    WEBUI_API = "openai_chat"
    SERVER_REGISTER_QUERY_INTERVAL = 0.1
    DEFAULT_SAMPLE_RATE = 24000
    # These are successful control-plane terminals.  They must roll playback
    # and KV history back through response.cancelled, but must never be exposed
    # as inference failures to the native duplex client.
    REALTIME_CANCEL_REASONS = frozenset(
        {
            "realtime_cancel",
            "realtime_barge_in",
            "realtime_reset",
            "realtime_socket_closed",
            "user_cancel",
            "user_interrupt",
        }
    )

    def __init__(self, graph_path, config: Dict, **kwargs) -> None:
        super().__init__(
            graph_path=graph_path,
            config=config,
            auto_start_outer_http=False,
            **kwargs,
        )
        self.start_outer_http(
            outer_http_host="0.0.0.0", outer_http_port=8181,
            extra_routes=(
                ("POST", "/v1/chat/completions", self.prepared_chat_http(
                    self.bind_rust_implementation("qwen3_omni.chat_envelope", {"default_model": self.MODEL_IDS[0]}),
                    chat_options={"emit_ack": False, "audio_field": "audio",
                                  "media_fields": [], "extension_fields": [],
                                  "pcm_output": {"input": "audio_parts", "output": "audio",
                                                 "sample_rate_field": "sample_rate",
                                                 "default_sample_rate": self.DEFAULT_SAMPLE_RATE}})),
                ("GET", "/v1/realtime", self._realtime),
            ),
        )

    def _realtime_config(self, model_id: str | None) -> dict[str, Any]:
        models = list(getattr(self, "webui_config", {}).get("models") or [])
        selected = next(
            (row for row in models if str(row.get("id")) == str(model_id)),
            models[0] if models else None,
        )
        public_config = dict((selected or {}).get("realtime") or {})
        if not public_config.get("enabled"):
            raise ValueError("Qwen3-Omni realtime is not enabled")
        runtime_config = self.config.get("realtime") or {}
        if not isinstance(runtime_config, dict):
            raise TypeError("entry.realtime must be a mapping")

        # webui/model.yaml owns only the browser-visible wire/capture contract.
        # Entry policy is merged from config.yaml and never published through
        # /webui/config. Nested VAD/video policy augments their public shape.
        realtime = dict(public_config)
        for key, value in runtime_config.items():
            if key in {"vad", "video"}:
                if not isinstance(value, dict):
                    raise TypeError(f"entry.realtime.{key} must be a mapping")
                realtime[key] = {**dict(realtime.get(key) or {}), **value}
            else:
                realtime[key] = value

        transport = public_config.get("transport") or {}
        if isinstance(transport, str):
            transport = {"mode": transport}
        mode = str(transport.get("mode") or "").lower()
        if mode != "websocket_turns":
            raise ValueError(f"Qwen3-Omni entry cannot serve realtime mode {mode!r}")
        realtime["transport"] = dict(transport)
        return realtime

    def _native_realtime_assets(self):
        from omni_flow.deploy.realtime_media.config import speech_assets
        if not hasattr(self, '_speech_assets'):
            self._speech_assets = speech_assets(self, self._realtime_config(self.MODEL_IDS[0]), model=self.MODEL_IDS[0])
        return self._speech_assets

    _realtime = RustHttpRoute(
        'qwen3_omni.realtime.v1', graphs=('chat',),
        config=lambda entry: entry._native_realtime_assets()[0],
        services=lambda entry: entry._native_realtime_assets()[1],
    )


__all__ = ['Qwen3OmniEntry']
