"""Startup declaration of the bounded history verification route.

The original production chat route and converter are inherited unchanged. Both
routes use the existing Rust graph-call owner; no request Python handler runs.
"""
from omni_flow.examples.deepseek_v2_llm_only.entry import Entry as ProductionEntry
from omni_flow.control_flow import native


def history_route(entry):
    """Bind only the explicit read plan; all runtime work stays native."""
    return native().NativeGraphHttpRoute(
        {"read_history_digest": entry._native_origin_plan("read_history_digest")},
        dict(role=entry.name, protocol="graph", models=[], input_fields=[],
             text_output="", policies={"read_history_digest": {
                 "retain_keys": ["history_digest"], "required_keys": ["history_digest"]}},
             cancel_reasons=sorted(entry.GRAPH_HTTP_CANCEL_REASONS),
             interrupt_name="", cancel_pre_call=True,
             native_materialize=True, native_only=True, media_file_types={}),
        None, None, None,
        native_output=entry.memory_manager.native_output_service())

class Entry(ProductionEntry):
    GRAPH_RESULTS = {**ProductionEntry.GRAPH_RESULTS,
                     "read_history_digest": {"decode_text": False}}
    OUTPUT_PROTOCOLS = {**ProductionEntry.OUTPUT_PROTOCOLS,
                        "read_history_digest": {"kind": "text", "tools": False}}

    def start_outer_http(self, *, extra_routes=(), **kwargs):
        # A separate binding exposes exactly this plan. The request body cannot
        # select send_request or any other plan through the verification route.
        route = history_route(self)
        return super().start_outer_http(
            extra_routes=(*extra_routes, ("POST", "/verify/history", route)), **kwargs)
