import functools

import pytest
from ray.util.tracing.tracing_helper import _inject_tracing_into_class

from omni_flow.compute_flow.entry.entry import EntryImpl
from omni_flow.compute_flow.entry.native_route import RustHttpRoute


class _NativeBinding(tuple):
    def require_native_framework(self):
        return None


def test_native_route_accepts_ray_instrumented_defaults():
    class Entry(EntryImpl):
        route = RustHttpRoute("test.native", graphs=("step",))

        def bind_rust_implementation(self, implementation, config, *, graph_names):
            return _NativeBinding((implementation, config, graph_names))

    actor = _inject_tracing_into_class(Entry)
    entry = object.__new__(actor)
    assert entry.route == ("test.native", None, ("step",))
    assert entry.route is entry.route


@pytest.mark.parametrize("instance_override", [False, True])
def test_native_route_rejects_real_wrapped_override(instance_override):
    @functools.wraps(EntryImpl.start_graph_call)
    async def custom(*args, **kwargs):
        raise AssertionError("business policy must not be bypassed")

    class Entry(EntryImpl):
        route = RustHttpRoute("test.native", graphs=("step",))

    if not instance_override:
        Entry.start_graph_call = custom
    actor = _inject_tracing_into_class(Entry)
    entry = object.__new__(actor)
    if instance_override:
        entry.start_graph_call = custom
    with pytest.raises(TypeError, match="cannot preserve Python override start_graph_call"):
        entry.route


def test_catalog_route_resolves_startup_config_once_without_owning_graph_calls():
    resolved = []
    class Entry(EntryImpl):
        route = RustHttpRoute("entry.models", config=lambda entry: resolved.append(entry.instance) or {"instance_id": entry.instance})
        async def start_graph_call(self, *args, **kwargs):
            raise AssertionError("catalog does not call graphs")
        def bind_rust_implementation(self, implementation, config, *, graph_names):
            return _NativeBinding((implementation, config, graph_names))
    entry = object.__new__(Entry)
    entry.instance = "catalog-instance"
    assert entry.route == ("entry.models", {"instance_id": "catalog-instance"}, ())
    assert entry.route is entry.route
    assert resolved == ["catalog-instance"]
    replacement = object()
    entry.route = replacement
    assert entry.route is replacement


# These are actual transitive calls from defaults that native orchestration
# replaces. No callback is executed during this startup binding test.
_TRANSITIVE_GRAPH_HOOKS = (
    "_prepare_entry_graph_inputs", "_playback_registry", "_start_origin_ticket", "_gen_gc_id",
)
_TRANSITIVE_HTTP_HOOKS = (*_TRANSITIVE_GRAPH_HOOKS, "cancel_graph_call", "chat_output_options",
                          "_call_memory_manager", "_call_forward", "audio_pcm16_bytes")


def _with_override(hook, placement):
    original = getattr(EntryImpl, hook)

    @functools.wraps(original)
    async def business(*args, **kwargs):
        raise AssertionError("a business override must not be skipped or called during binding")

    class Parent(EntryImpl):
        pass

    if placement == "inherited":
        setattr(Parent, hook, business)

    class Entry(Parent):
        pass

    if placement == "class":
        setattr(Entry, hook, business)
    actor = _inject_tracing_into_class(Entry)
    entry = object.__new__(actor)
    if placement == "instance":
        setattr(entry, hook, business)
    entry.config = {}
    return entry


@pytest.mark.parametrize("hook", _TRANSITIVE_HTTP_HOOKS)
@pytest.mark.parametrize("placement", ["inherited", "class", "instance"])
def test_native_http_checks_replaced_default_dependencies(hook, placement):
    entry = _with_override(hook, placement)
    with pytest.raises(TypeError, match=f"Entry inference .*cannot bypass custom {hook}"):
        entry._native_graph_http_route("openai_chat", None)
    entry.GRAPH_HTTP_REQUEST_LIMITS = {"call": 1}
    with pytest.raises(TypeError, match=f"Entry inference .*cannot bypass custom {hook}"):
        entry._native_graph_http_route("openai_chat", None)


@pytest.mark.parametrize("hook", (*_TRANSITIVE_GRAPH_HOOKS, "cancel_graph_call"))
@pytest.mark.parametrize("placement", ["inherited", "class", "instance"])
def test_explicit_native_graph_route_checks_transitive_defaults(hook, placement):
    entry = _with_override(hook, placement)
    # Binding a declared native graph route must reject the same business
    # dependency as the strict shared HTTP route, before any request side effects.
    route = RustHttpRoute("test.native", graphs=("call",))
    route.__set_name__(type(entry), "explicit")
    with pytest.raises(TypeError, match=f"cannot preserve Python override {hook}"):
        route.__get__(entry)


def test_explicit_prepared_http_keeps_transitive_override_and_actual_route(monkeypatch):
    from omni_flow.compute_flow.entry.native_route import PreparedChatHttpRoute

    async def prepare(payload):
        return payload

    class Parent(EntryImpl):
        _handle_openai_chat = PreparedChatHttpRoute(prepare)

        async def cancel_graph_call(self, *args, **kwargs):
            raise AssertionError("custom cancellation policy must remain reachable")

    class Entry(Parent):
        pass

    entry = object.__new__(Entry)
    entry.config = {}
    with pytest.raises(TypeError, match="Entry inference .*cannot bypass custom cancel_graph_call"):
        _ = entry._handle_openai_chat
    replacement = object()
    entry._handle_openai_chat = replacement
    assert entry._handle_openai_chat is replacement


def test_failed_native_contract_is_not_cached_or_invoked():
    class Unverified:
        def require_native_framework(self):
            raise TypeError("unverified implementation dependency")
    class Entry(EntryImpl):
        route = RustHttpRoute("explicit.unverified")
        def bind_rust_implementation(self, *args, **kwargs):
            return Unverified()
    entry = object.__new__(Entry)
    with pytest.raises(TypeError, match="unverified implementation dependency"):
        _ = entry.route
    assert "route" not in entry.__dict__.get("_native_entry_routes", {})
def test_entry_tool_parse_failure_mode_switch_and_precedence():
    from omni_flow.compute_flow.entry.output_codec import graph_chat_options, graph_result_options

    class DefaultEntry(EntryImpl):
        OUTPUT_PROTOCOLS = {"send_request": {"kind": "tokens", "tools": True}}

    class FallbackEntry(EntryImpl):
        TOOL_PARSE_FAILURE_MODE = "fallback_text"
        OUTPUT_PROTOCOLS = {"send_request": {"kind": "tokens", "tools": True}}

    entry = object.__new__(DefaultEntry)
    entry.config = {}
    assert entry.tool_parse_failure_mode() == "error"
    assert graph_chat_options(entry)["send_request"]["tool_parse_failure_mode"] == "error"
    assert graph_result_options(entry, "send_request")["tool_parse_failure_mode"] == "error"

    entry.config = {"tool_parse_failure_mode": "fallback_text"}
    assert entry.tool_parse_failure_mode() == "fallback_text"
    assert graph_chat_options(entry)["send_request"]["tool_parse_failure_mode"] == "fallback_text"
    assert graph_result_options(entry, "send_request")["tool_parse_failure_mode"] == "fallback_text"

    fb = object.__new__(FallbackEntry)
    fb.config = {}
    assert fb.tool_parse_failure_mode() == "fallback_text"
    assert graph_chat_options(fb)["send_request"]["tool_parse_failure_mode"] == "fallback_text"

    fb.config = {"tool_parse_failure_mode": "invalid"}
    with pytest.raises(ValueError, match="tool_parse_failure_mode"):
        fb.tool_parse_failure_mode()
