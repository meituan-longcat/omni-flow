from __future__ import annotations

import asyncio
import io
import json
import threading
import wave
from types import SimpleNamespace

import numpy as np
import pytest

from omni_flow.compute_flow.entry import EntryImpl
from omni_flow.control_flow.sdk.role import GraphCallResult


class _MemoryManager:
    @staticmethod
    async def get_real_tensor_async(value):
        return value


def test_audio_pcm_and_wav_helpers_are_model_independent() -> None:
    pcm = EntryImpl.audio_pcm16_bytes(
        [np.array([-1.0, 0.0], dtype=np.float32), np.array([1.0])]
    )
    assert np.frombuffer(pcm, dtype="<i2").tolist() == [-32767, 0, 32767]

    wav = EntryImpl.audio_wav_bytes(pcm, 24000)
    with wave.open(io.BytesIO(wav), "rb") as reader:
        assert reader.getframerate() == 24000
        assert reader.getnchannels() == 1
        assert reader.getsampwidth() == 2
        assert reader.readframes(3) == pcm


def test_graph_audio_response_joins_sequential_graph_calls_into_one_wav():
    entry = EntryImpl.__new__(EntryImpl)
    calls = []
    entry.graph_call_with_cancel = lambda *args, **kwargs: calls.append(args)
    entry.cancel_session = lambda *args, **kwargs: calls.append(args)
    with pytest.raises(TypeError, match="requires an explicit native HTTP implementation"):
        asyncio.run(entry.graph_audio_response(SimpleNamespace(), graph_name="speech", session_id="s", graph_calls=[({}, {})], default_sample_rate=24000, stream=False))
    assert calls == []


def test_graph_http_interrupt_is_a_session_control_call_not_a_graph():
    entry = EntryImpl.__new__(EntryImpl)
    calls = []
    entry.graph_call_with_cancel = lambda *args, **kwargs: calls.append(args)
    entry.cancel_session = lambda *args, **kwargs: calls.append(args)
    with pytest.raises(TypeError, match="requires an explicit native HTTP implementation"):
        asyncio.run(entry._handle_http_request(SimpleNamespace()))
    assert calls == []


def test_graph_http_interrupt_can_expand_one_client_session():
    entry = EntryImpl.__new__(EntryImpl)
    calls = []
    entry.graph_call_with_cancel = lambda *args, **kwargs: calls.append(args)
    entry.cancel_session = lambda *args, **kwargs: calls.append(args)
    with pytest.raises(TypeError, match="requires an explicit native HTTP implementation"):
        asyncio.run(entry.graph_http_control_response("interrupt_or_abort", "s"))
    assert calls == []


def test_graph_http_cancel_reasons_are_explicit_and_do_not_hide_graph_errors() -> None:
    assert EntryImpl.GRAPH_HTTP_CANCEL_REASONS == {"user_interrupt", "user_cancel"}
    assert "on_result returned false" not in EntryImpl.GRAPH_HTTP_CANCEL_REASONS
    assert "graph call failed" not in EntryImpl.GRAPH_HTTP_CANCEL_REASONS


def test_delayed_outer_http_start_reuses_common_routes_and_allows_adapters(monkeypatch) -> None:
    class Server:
        def __init__(self):
            self.routes = []
            self.started = False

        def require_native_inference_routes(self):
            pass

        def register_route(self, method, path, handler):
            self.routes.append((method, path, handler))

        def start(self):
            self.started = True

    entry = EntryImpl.__new__(EntryImpl)
    entry._startup_gc_enabled = True
    entry._startup_gc_configured = False
    freeze_calls = []
    def freeze(enabled):
        assert not entry.outer_http_server.started
        freeze_calls.append(enabled)
        return (10, 20)
    monkeypatch.setattr("omni_flow.utils.startup.freeze_startup_heap", freeze)
    entry.outer_http_server = Server()
    entry.resolve_entry_bind = lambda **_: ("127.0.0.1", 8181)
    entry._handle_http_request = object()
    from omni_flow.control_flow import native
    openai_handler = native().RustImplementation("entry.models", {"models": {}, "instance_id": "fixture"})
    mounted = []
    entry.mount_webui_http = lambda server, *, mount_models: mounted.append(
        ("webui", server, mount_models)
    )
    entry.mount_observability_http = lambda server: mounted.append(("observability", server))

    entry.start_outer_http(
        mount_models=False,
        extra_routes=(("POST", "/v1/chat/completions", openai_handler),),
    )

    assert entry.outer_http_server.started
    assert freeze_calls == [True]
    assert entry._startup_gc_configured
    assert entry.outer_http_server.routes == [
        ("POST", "/v1/chat/completions", openai_handler),
    ]
    assert mounted == [
        ("webui", entry.outer_http_server, False),
        ("observability", entry.outer_http_server),
    ]


def test_native_http_selection_preserves_inherited_and_instance_overrides():
    from omni_flow.utils.native_runtime.hook_adapters import is_default_hook
    from omni_flow.compute_flow.entry.entry import _NATIVE_HTTP_DEFAULT_HOOKS
    entry = EntryImpl.__new__(EntryImpl)
    assert all(is_default_hook(getattr(entry, name), callback)
               for name, callback in _NATIVE_HTTP_DEFAULT_HOOKS.items())
    entry.config = {}
    fallback = object()
    class Customized(EntryImpl):
        async def _handle_http_request(self, *args, **kwargs):
            pass
    custom = Customized.__new__(Customized)
    custom.config = {}
    with pytest.raises(TypeError, match="cannot bypass custom _handle_http_request"):
        custom._native_graph_http_route('openai_chat', fallback)
    entry.graph_call_with_cancel = lambda *args, **kwargs: None
    with pytest.raises(TypeError, match="cannot bypass custom graph_call_with_cancel"):
        entry._native_graph_http_route('openai_chat', fallback)


def test_native_http_preserves_declared_result_extensions_and_explicit_override(monkeypatch):
    import omni_flow.control_flow as control

    class StructuredResultEntry(EntryImpl):
        OPENAI_CHAT_EXTENSION_FIELDS = (*EntryImpl.OPENAI_CHAT_EXTENSION_FIELDS, "result_metadata")

    entry = StructuredResultEntry.__new__(StructuredResultEntry)
    entry.config = {}
    entry.name = "entry"
    entry._name_to_gid = {}
    entry.webui_config = {}
    entry.memory_manager = SimpleNamespace()
    captured = []
    monkeypatch.setattr(control, "native", lambda: SimpleNamespace(
        NativeGraphHttpRoute=lambda plans, config, *args, **kwargs: captured.append(config)))
    entry._native_graph_http_route("openai_chat", object())
    assert captured[-1]["chat_options"]["extension_fields"] == [
        *EntryImpl.OPENAI_CHAT_EXTENSION_FIELDS, "result_metadata"]
    entry._native_graph_http_route("openai_chat", object(), chat_options={"extension_fields": []})
    assert captured[-1]["chat_options"]["extension_fields"] == []


def test_prepared_chat_descriptor_binding_does_not_reenter_selection(monkeypatch):
    import omni_flow.control_flow as control
    from omni_flow.compute_flow.entry.native_route import PreparedChatHttpRoute

    native_transform = control.native().RustImplementation
    prepare = native_transform("entry.chat_envelope", {"graph": "call", "models": [{"id": "fixture"}], "timeout": 600})

    class PreparedEntry(EntryImpl):
        _handle_openai_chat = PreparedChatHttpRoute(prepare)

    class InheritedEntry(PreparedEntry):
        pass

    entry = InheritedEntry.__new__(InheritedEntry)
    entry.config = {}
    entry.name = "entry"
    entry._name_to_gid = {}
    entry.webui_config = {}
    entry.memory_manager = SimpleNamespace()
    route = object()
    calls = []
    monkeypatch.setattr(control, "native", lambda: SimpleNamespace(
        NativeGraphHttpRoute=lambda *args, **kwargs: calls.append(args) or route,
        RustImplementation=native_transform))
    assert entry._handle_openai_chat is route
    assert entry._handle_openai_chat is route
    assert len(calls) == 1
    override = lambda request: None
    entry._handle_openai_chat = override
    assert entry._handle_openai_chat is override
    fallback = object()
    with pytest.raises(TypeError, match="cannot bypass custom _handle_openai_chat"):
        entry._native_graph_http_route("prepared_chat", fallback, prepare=prepare)
