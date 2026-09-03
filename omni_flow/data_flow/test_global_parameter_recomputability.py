"""Graph-level recompute capability contracts for production examples."""

from __future__ import annotations

import ast
from pathlib import Path

from omni_flow.control_flow.graph.graph_define import GlobalParameters


_ROOT = Path(__file__).resolve().parents[1]
_EXAMPLES = _ROOT / "examples"
_NON_RECOMPUTABLE_KV_DEFINITIONS = {
    "bagel_pipeline/graph_generate.py",
    "cosmos3/graph_action_standalone.py",
    "cosmos3/graph_video.py",
    "lance_pipeline/graph_image.py",
    "smolvla/graph.py",
}


def test_global_parameters_default_to_non_recomputable() -> None:
    assert GlobalParameters().recomputable is False


def test_every_example_kv_definition_declares_recompute_capability() -> None:
    discovered = []
    for path in _EXAMPLES.glob("**/graph*.py"):
        if any(part in {"tests", "ci", "runs"} for part in path.parts):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target, call = node.targets[0], node.value
            elif isinstance(node, ast.AnnAssign):
                target, call = node.target, node.value
            else:
                continue
            if (
                not isinstance(target, ast.Name)
                or not isinstance(call, ast.Call)
                or not isinstance(call.func, ast.Name)
                or call.func.id != "GlobalParameters"
            ):
                continue
            equivalent = next(
                (item.value for item in call.keywords
                 if item.arg == "equivalent"),
                None,
            )
            is_kv_capability = (
                isinstance(equivalent, ast.Constant)
                and equivalent.value == "kv_cache"
            )
            if "kv_cache" not in target.id and not is_kv_capability:
                continue
            keyword = next(
                (item for item in call.keywords
                 if item.arg == "recomputable"),
                None,
            )
            assert keyword is not None, (
                f"{path.relative_to(_EXAMPLES)}:{node.lineno} must declare "
                "recomputable explicitly for KV"
            )
            assert isinstance(keyword.value, ast.Constant)
            assert isinstance(keyword.value.value, bool)
            relative_path = str(path.relative_to(_EXAMPLES))
            expected = relative_path not in _NON_RECOMPUTABLE_KV_DEFINITIONS
            assert keyword.value.value is expected, (
                f"{relative_path}:{node.lineno} declares "
                f"recomputable={keyword.value.value}, expected {expected}"
            )
            discovered.append((relative_path, target.id, keyword.value.value))

    assert discovered
    assert {
        path for path, _name, recomputable in discovered if not recomputable
    } == _NON_RECOMPUTABLE_KV_DEFINITIONS
