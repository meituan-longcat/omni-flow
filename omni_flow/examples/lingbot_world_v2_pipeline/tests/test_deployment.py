from pathlib import Path

from omni_flow.control_flow.sdk.graph import compile_graph
from omni_flow.control_flow.sdk.graph import GraphParser, assemble_graph_parsers
from omni_flow.deploy.launch.config import parse_resource_config
from omni_flow.examples.lingbot_world_v2_pipeline.contracts import CONTROL_GRAPH_NAME, GRAPH_NAME
from omni_flow.examples.lingbot_world_v2_pipeline.entry import Entry

ROOT = Path(__file__).resolve().parents[1]


def test_graphs_compile_and_expose_terminal_policies():
    for filename, call in (("graph.py", GRAPH_NAME), ("graph_camera.py", CONTROL_GRAPH_NAME)):
        parser = GraphParser(str(ROOT / filename), cur_role=None)
        assert compile_graph(parser.structured_graph) is not None
        assert tuple(parser.structured_graph.graph_call_nodes) == (f"entry.graph_call.{call}",)
        assert call in Entry.GRAPH_HTTP_TERMINAL_POLICIES
    combined = assemble_graph_parsers([str(ROOT / "graph.py"), str(ROOT / "graph_camera.py")])
    assert len(combined) == 2


def test_two_gpu_owner_layout():
    parsed = parse_resource_config(str(ROOT / "resource.yaml"))
    layout = parsed["resources"]["resource_groups"][0]["_layout"]
    assert layout["acc_total"] == 2
    assert layout["role_slices"]["encoder"] == layout["role_slices"]["decoder"]
    assert layout["role_slices"]["diffusion"] != layout["role_slices"]["decoder"]

