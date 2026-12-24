"""Entry runtime cannot derive Python, even through the native class constructor.

All native calls in this file are test invocations. Entry production uses the
same native route and no per-request Python test/SDK adapter.
"""
import asyncio

import pytest

from omni_flow.compute_flow.entry import EntryImpl
from omni_flow.control_flow import native
from omni_flow.compute_flow.entry.http_adapter import HttpServer


def config(**changes):
    options = dict(role="fixture", protocol="graph", models=[], input_fields=[],
                text_output="output_text", policies={}, cancel_reasons=[],
                interrupt_name="interrupt", native_only=True,
                native_materialize=True, media_file_types={})
    options.update(changes)
    return options


@pytest.mark.parametrize("field", ["prepare", "materialize", "media", "fallback"])
def test_actual_constructor_rejects_python_binding_before_invocation(field):
    calls = []

    async def forbidden(*args, **kwargs):
        calls.append(field)
        raise AssertionError("must reject before input or resource side effects")

    options = config()
    if field == "prepare":
        options["protocol"] = "prepared_chat"
    with pytest.raises(Exception, match="native-only HTTP"):
        native().NativeGraphHttpRoute({}, options, **{field: forbidden})
    assert calls == []


def test_native_only_route_has_no_fallback_and_no_python_middleware_downgrade():
    async def run():
        route = native().NativeGraphHttpRoute({}, config())
        assert route.native_only
        with pytest.raises(TypeError, match="cannot downgrade"):
            _ = route.fallback
        calls = []

        async def middleware(request, handler):
            calls.append(request)
            return await handler(request)

        server = HttpServer("127.0.0.1", 0, loop=asyncio.get_running_loop())
        server.middlewares.append(middleware)
        server.register_route("POST", "/arbitrary-inference-path", route)
        with pytest.raises(TypeError, match="native-only HTTP route.*Python middleware"):
            server.start()
        assert server._server is None
        assert calls == []
    asyncio.run(run())


@pytest.mark.parametrize("handler", [lambda request: None, object()])
def test_extra_inference_route_rejects_actual_python_handler_on_any_path(handler):
    with pytest.raises(TypeError, match="Entry inference route POST /custom.*typed native HTTP"):
        EntryImpl._require_native_inference_handler("POST", "/custom", handler)


def test_entry_rejects_nonstrict_route_and_wrong_native_kind():
    options = config()
    options["native_only"] = False
    route = native().NativeGraphHttpRoute({}, options)
    with pytest.raises(TypeError, match="typed native HTTP"):
        EntryImpl._require_native_inference_handler("POST", "/custom", route)
    transform = native().RustImplementation("entry.chat_envelope", {"graph": "call", "models": [{"id": "fixture"}], "timeout": 600})
    with pytest.raises(TypeError, match="typed native HTTP"):
        EntryImpl._require_native_inference_handler("POST", "/custom", transform)


def test_entry_accepts_actual_strict_or_native_http_declaration():
    EntryImpl._require_native_inference_handler("POST", "/custom", native().NativeGraphHttpRoute({}, config()))
    catalog = native().RustImplementation("entry.models", {"models": {}, "instance_id": "fixture"})
    EntryImpl._require_native_inference_handler("GET", "/custom", catalog)


def test_entry_default_binding_passes_no_python_runtime_handles(monkeypatch):
    import omni_flow.control_flow as control
    from types import SimpleNamespace

    entry = object.__new__(EntryImpl)
    entry.config = {}
    entry.name = "entry"
    entry._name_to_gid = {}
    entry.webui_config = {}
    entry.memory_manager = SimpleNamespace()
    calls = []
    monkeypatch.setattr(control, "native", lambda: SimpleNamespace(
        NativeGraphHttpRoute=lambda *args, **kwargs: calls.append((args, kwargs))))
    entry._native_graph_http_route("openai_chat", None)
    args, kwargs = calls.pop()
    assert args[1]["native_only"] is True
    assert args[1]["default_media_policy"]["types"][".png"] == "image/png"
    assert args[2:6] == (None, None, None, None)
    assert kwargs["native_output"] is None


@pytest.mark.parametrize("hook", ["split_request_text", "_has_voice_conditioning"])
def test_speech_binding_rejects_real_python_overrides(hook):
    from omni_flow.compute_flow.entry import TtsEntry
    from omni_flow.compute_flow.entry.entry import _native_speech_config
    class Custom(TtsEntry):
        pass
    setattr(Custom, hook, lambda *args: pytest.fail("startup must not invoke override"))
    with pytest.raises(TypeError, match=f"cannot bypass Python override {hook}"):
        _native_speech_config(object.__new__(Custom))


def test_speech_binding_preserves_declared_rate_and_conditioning_contract():
    from omni_flow.compute_flow.entry.entry import _native_speech_config
    from omni_flow.examples.fish_speech_s2_pro.entry import FishSpeechS2ProEntry
    from omni_flow.examples.qwen3_tts.entry import Qwen3TTSEntry
    assert _native_speech_config(object.__new__(FishSpeechS2ProEntry)) == dict(
        graph="speech", sample_rate=44100, allow_unconditioned_text_split=False, cancel_pre_call=True)
    assert _native_speech_config(object.__new__(Qwen3TTSEntry)) == dict(
        graph="speech", sample_rate=24000, allow_unconditioned_text_split=True, cancel_pre_call=True)


def test_removed_python_result_callback_loop_cannot_issue_mm_io():
    entry = object.__new__(EntryImpl)
    entry._call_memory_manager = lambda *args: pytest.fail("Python MM query")
    with pytest.raises(TypeError, match="Python MM/result loops were removed"):
        entry.wrap_on_result_split(lambda result: None)


def test_inference_registration_mode_rejects_indirect_python_routes_without_path_guessing():
    async def run():
        server = HttpServer('127.0.0.1', 0, loop=asyncio.get_running_loop())
        server.require_native_inference_routes()  # builtin health is explicit administrative
        calls = []
        async def forbidden(request):
            calls.append(request)
        for path in ('/custom', '/not-a-standard-api', '/v1/chat/completions'):
            with pytest.raises(TypeError, match='typed native HTTP'):
                server.register_route('POST', path, forbidden)
        assert server._server is None and calls == []
    asyncio.run(run())


def test_inference_mode_checks_preexisting_routes_and_actual_startup_snapshot():
    async def run():
        async def forbidden(request):
            pytest.fail('Python inference must not execute')
        server = HttpServer('127.0.0.1', 0, loop=asyncio.get_running_loop())
        server.register_route('POST', '/old', forbidden)
        with pytest.raises(TypeError, match='typed native HTTP'):
            server.require_native_inference_routes()
        assert not server._native_inference_routes
        clean = HttpServer('127.0.0.1', 0, loop=asyncio.get_running_loop())
        clean.require_native_inference_routes()
        # A stored administrative path does not bless a different callable.
        clean._routes[('GET', '/health')] = forbidden
        with pytest.raises(TypeError, match='typed native HTTP'):
            clean.start()
        assert clean._server is None
    asyncio.run(run())


def test_existing_administrative_routes_remain_distinct_from_custom_inference():
    class Custom(EntryImpl):
        def mount_webui_http(self, server, *, mount_models=True):
            super().mount_webui_http(server, mount_models=mount_models)
            server.register_route('GET', '/custom-inference', lambda request: None)
    async def run():
        server = HttpServer('127.0.0.1', 0, loop=asyncio.get_running_loop())
        server.require_native_inference_routes()
        with pytest.raises(TypeError, match='/custom-inference.*typed native HTTP'):
            object.__new__(Custom).mount_webui_http(server)
        assert ('GET', '/webui/config') in server._administrative_routes
        assert ('GET', '/v1/models') in server._administrative_routes
        assert ('GET', '/custom-inference') not in server._routes
    asyncio.run(run())


def test_shared_non_entry_server_does_not_globally_forbid_business_python():
    async def run():
        server = HttpServer('127.0.0.1', 0, loop=asyncio.get_running_loop())
        async def business(request):
            return request
        server.register_route('POST', '/business', business)
        assert server._routes[('POST', '/business')] is business
        assert not server._native_inference_routes
    asyncio.run(run())
