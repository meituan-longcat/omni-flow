"""Every live example graph uses generate for sequence assembly and inference."""

import ast
import contextlib
import io
from pathlib import Path

import pytest

from omni_flow.control_flow.sdk.graph import compile_graph, validate_static_plan
from omni_flow.control_flow.sdk.graph import GraphParser

ROOT = Path(__file__).resolve().parents[2] / "examples"
# Avoid benchmark captures/vendor snapshots; they are not runnable examples.
GRAPHS = sorted(
    path
    for path in ROOT.rglob("graph*.py")
    if not set(path.relative_to(ROOT).parts) & {"runs", "baselines", "remote-source"}
)
FUSED = [
    path
    for path in GRAPHS
    if '"assemble_input"' in path.read_text() or "'assemble_input'" in path.read_text()
]


@pytest.mark.parametrize("path", GRAPHS, ids=lambda p: str(p.relative_to(ROOT)))
def test_no_public_input_assembly_nodes(path):
    tree = ast.parse(path.read_text())
    forbidden = {
        "join_input",
        "merge_input",
        "prepare_input",
        "_assemble_generate_input",
    }
    assert not [
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in forbidden
    ]


@pytest.mark.parametrize("path", FUSED, ids=lambda p: str(p.relative_to(ROOT)))
def test_fused_graph_retains_valid_fan_in_and_output_dependencies(path):
    with contextlib.redirect_stdout(io.StringIO()):
        plan = compile_graph(GraphParser(str(path), cur_role=None).structured_graph)
    assert validate_static_plan(plan) == []
    assert any(node.endswith(".generate") for node in plan.interface_nodes)
    assert not any(
        node.endswith((".join_input", ".merge_input")) for node in plan.interface_nodes
    )
