"""Explicit startup binding for statically linked native Entry HTTP policies."""
from __future__ import annotations


class RustHttpRoute:
    """A non-data descriptor: real subclass/instance HTTP overrides still win.

    Graph-calling routes declare their graph dependencies. Catalog-only routes
    have no graph owner and may use a callable startup configuration.
    The native graph owner cannot execute an unrelated Python graph-call override.
    Reject that combination explicitly rather than silently bypassing it.
    """

    def __init__(self, implementation: str, *, graphs=(), config=None, hooks=(), services=None):
        self.implementation = implementation
        self.graphs = tuple(graphs)
        self.hooks = tuple(hooks)
        self.config = config
        self.services = services
        self.name = ""

    def __set_name__(self, owner, name):
        self.name = name

    def __get__(self, instance, owner=None):
        if instance is None:
            return self
        from .entry import EntryImpl, _native_replaced_hook_names
        from omni_flow.control_flow.sdk.role import RoleImpl
        from omni_flow.utils.native_runtime.hook_adapters import is_default_hook

        roots = ((("start_graph_call", "graph_call_with_cancel", "cancel_graph_call")
                  if self.graphs else ()) + self.hooks)
        for name in _native_replaced_hook_names(roots):
            callback = getattr(instance, name)
            allowed = {getattr(base, name) for base in (EntryImpl, RoleImpl) if hasattr(base, name)}
            if not any(is_default_hook(callback, default) for default in allowed):
                raise TypeError(
                    f"native route {self.name} cannot preserve Python override {name}; "
                    "override the HTTP route explicitly or migrate its policy to Rust"
                )
        cache = instance.__dict__.setdefault("_native_entry_routes", {})
        if self.name not in cache:
            binding = instance.bind_rust_implementation(
                self.implementation, self.config(instance) if callable(self.config) else self.config, graph_names=self.graphs,
                **(self.services(instance) if callable(self.services) else (self.services or {}))
            )
            binding.require_native_framework()
            cache[self.name] = binding
        return cache[self.name]


class RustForward(RustHttpRoute):
    """Startup binding for a native streaming Entry forward.

    Instance and subclass overrides retain ordinary descriptor semantics.
    """


class PreparedChatHttpRoute:
    """Use the native HTTP/graph owner with one explicit input converter.

    The converter must bind an actual Rust transform. Python declarations run
    at startup only; an overridden handler is validated again when registered
    as an Entry inference route, rather than being silently bypassed.
    """

    def __init__(self, prepare, *, chat_options=None):
        self.prepare = prepare
        self.chat_options = chat_options
        self.name = ""

    def __set_name__(self, owner, name):
        self.name = name

    def __get__(self, instance, owner=None):
        if instance is None:
            return self
        cache = instance.__dict__.setdefault("_native_entry_routes", {})
        if self.name not in cache:
            cache[self.name] = instance.prepared_chat_http(
                self.prepare, chat_options=self.chat_options
            )
        return cache[self.name]


class HttpRouteAlias:
    """Resolve another actual route while preserving class/instance overrides."""
    def __init__(self, target):
        self.target = target

    def __get__(self, instance, owner=None):
        if instance is None:
            return self
        return getattr(instance, self.target)


def make_chat_envelope_converter(
    model_id: str,
    *,
    aliases=(),
    sampling_defaults=None,
    graph: str = "send_request",
    timeout: int = 600,
):
    """Build the shared native ``entry.chat_envelope`` converter for OpenAI Chat Entries."""
    from omni_flow.control_flow import native

    model_spec = {
        "id": str(model_id),
        "aliases": sorted({str(alias) for alias in aliases} | {str(model_id)}),
    }
    if sampling_defaults:
        model_spec["request_defaults"] = {"sampling_params": dict(sampling_defaults)}
    return native().RustImplementation(
        "entry.chat_envelope",
        {
            "graph": str(graph),
            "timeout": int(timeout),
            "models": [model_spec],
        },
    )
