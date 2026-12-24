from pathlib import Path

from omni_flow.control_flow.sdk.graph import GraphParser, assemble_graph_parsers
from omni_flow.control_flow.sdk.graph import compile_graph
from omni_flow.deploy.launch.config import parse_resource_config
from omni_flow.examples.solar_h3_pipeline.entry import Entry
from omni_flow.compute_flow.entry import StreamingVideoEntry, VideoEntry

ROOT = Path(__file__).resolve().parents[1]


def test_data_and_control_graphs_have_independent_entry_inputs():
    for filename, call in [("graph.py", "generate_stream_video"), ("graph_camera.py", "update_video_camera")]:
        parser = GraphParser(str(ROOT / filename), cur_role=None)
        assert compile_graph(parser.structured_graph) is not None
        assert tuple(parser.structured_graph.graph_call_nodes) == (f"entry.graph_call.{call}",)
        assert call in Entry.GRAPH_HTTP_TERMINAL_POLICIES
    source = (ROOT / "graph_camera.py").read_text()
    assert "keep_sequential_order=False" in source
    combined = assemble_graph_parsers([str(ROOT / "graph.py"), str(ROOT / "graph_camera.py")])
    assert len(combined) == 2
    for graph in combined.values():
        assert compile_graph(graph.structured_graph) is not None


def test_encoder_diffusion_decoder_and_mux_have_separate_owners():
    parsed = parse_resource_config(str(ROOT / "resource.yaml"))
    layout = parsed["resources"]["resource_groups"][0]["_layout"]
    assert set(layout["role_slices"]) == {"request_parser", "encoder", "diffusion", "decoder", "muxer", "entry"}
    assert layout["role_slices"]["diffusion"] != layout["role_slices"]["decoder"]
    assert layout["role_slices"]["encoder"] == layout["role_slices"]["decoder"]
    assert layout["acc_total"] == 2


def test_video_capacity_is_declared_at_native_startup(monkeypatch):
    captured = []
    monkeypatch.setattr(VideoEntry, "__init__", lambda self, *args, **kwargs: captured.append(self.GRAPH_HTTP_REQUEST_LIMITS))
    Entry("unused", {"max_video_sessions": 2})
    assert captured == [{"generate_stream_video": 2}]
    assert Entry._handle_http_request is StreamingVideoEntry._handle_http_request
    # Socket concurrency and shared-route leases are exercised by
    # control_flow/tests/test_entry_http_admission.py.


def test_custom_http_hooks_cannot_silently_remove_native_capacity():
    import pytest
    entry = object.__new__(Entry)
    entry.config = {}
    entry.GRAPH_HTTP_REQUEST_LIMITS = {"generate_stream_video": 1}
    entry.graph_call_with_cancel = lambda *args, **kwargs: None
    with pytest.raises(TypeError, match="cannot bypass custom graph_call_with_cancel"):
        entry._native_graph_http_route("graph", lambda *_args: None)
