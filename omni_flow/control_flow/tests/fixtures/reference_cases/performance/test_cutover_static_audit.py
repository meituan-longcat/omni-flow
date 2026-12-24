from __future__ import annotations

import ast
import importlib
import importlib.util
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[4]
PACKAGE = ROOT / "omni_flow" / "control_flow"
STAGING_NAME = "control_flow" + "_v2"
STAGING_PACKAGE = ROOT / "omni_flow" / STAGING_NAME
STAGING_MODULE = f"omni_flow.{STAGING_NAME}"


def _production_files():
    return sorted(path for path in PACKAGE.rglob("*.py") if "tests" not in path.parts)


@pytest.mark.performance_fast
def test_production_has_no_staging_import_or_old_runtime_internal_dependency():
    assert PACKAGE.is_dir()
    assert not STAGING_PACKAGE.exists()
    staging_imports = []
    old_runtime_imports = []
    removed_runtime_modules = {
        "omni_flow.control_flow.runtime.gc_scheduler",
        "omni_flow.control_flow.runtime.graph_call_api",
        "omni_flow.control_flow.runtime.message",
        "omni_flow.control_flow.dependence",
    }
    forbidden = {
        "seq_id", "first_seq", "producer_yield_idx", "SLOT_EOS", "EOS",
        "CtrlKind", "diamond_roots", "FrameMessage",
    }
    references = []
    for path in _production_files():
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                modules = ([alias.name for alias in node.names]
                           if isinstance(node, ast.Import) else [node.module or ""])
                for module in modules:
                    if module == STAGING_MODULE or module.startswith(
                        f"{STAGING_MODULE}."
                    ):
                        staging_imports.append(
                            (path.relative_to(ROOT), node.lineno, module)
                        )
                    if any(
                        module == removed or module.startswith(f"{removed}.")
                        for removed in removed_runtime_modules
                    ):
                        old_runtime_imports.append(
                            (path.relative_to(ROOT), node.lineno, module)
                        )
            if isinstance(node, ast.Name) and node.id in forbidden:
                references.append((path.relative_to(ROOT), node.lineno, node.id))
            if isinstance(node, ast.Attribute) and node.attr in forbidden:
                references.append((path.relative_to(ROOT), node.lineno, node.attr))
    assert staging_imports == []
    assert old_runtime_imports == []
    assert references == []


@pytest.mark.performance_fast
def test_no_runtime_progress_polling_or_first_frame_probe_was_reintroduced():
    sleep_calls = []
    anext_calls = []
    for path in _production_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if isinstance(node.func, ast.Name) and node.func.id == "anext":
                anext_calls.append((path.relative_to(PACKAGE), node.lineno))
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                if node.func.value.id in {"asyncio", "time"} and node.func.attr == "sleep":
                    sleep_calls.append((str(path.relative_to(PACKAGE)), node.lineno))

    # Sleeps are bounded to fault injection, backoff, cooperative batch drain,
    # and the process-start readiness barrier; none drives GC idle/order/lease state.
    allowed_files = {
        "transport/in_memory.py",
        "cancel/outbox.py",
        "support/batching.py",
        "roles/role.py",
    }
    assert {path for path, _line in sleep_calls} <= allowed_files
    assert not any(path.startswith(("runtime/", "execution/")) for path, _ in sleep_calls)
    assert anext_calls == []


@pytest.mark.performance_fast
def test_expected_abstract_or_marker_bodies_are_the_only_unimplemented_surfaces():
    not_implemented = []
    todos = []
    for path in _production_files():
        source = path.read_text(encoding="utf-8")
        if "TODO" in source or "FIXME" in source:
            todos.append(str(path.relative_to(PACKAGE)))
        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            if (isinstance(node, ast.Raise)
                    and isinstance(node.exc, ast.Call)
                    and isinstance(node.exc.func, ast.Name)
                    and node.exc.func.id == "NotImplementedError"):
                not_implemented.append((str(path.relative_to(PACKAGE)), node.lineno))
    assert todos == []
    assert {path for path, _line in not_implemented} == {
        "discovery/load_balance_strategy.py",
    }


@pytest.mark.performance_fast
def test_current_repo_public_control_flow_imports_resolve_to_cutover_package():
    from omni_flow.ci.static import repository_regular_files
    missing = []
    audited = []
    # Share CI's worktree inventory: do not recursively parse retained run
    # snapshots or locally installed Torch/Triton trees during this audit.
    for relative in sorted(repository_regular_files(ROOT)):
        path = ROOT / relative
        if path.suffix != ".py":
            continue
        if PACKAGE in path.parents:
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except (SyntaxError, UnicodeDecodeError):
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or not node.module:
                continue
            if not node.module.startswith("omni_flow.control_flow"):
                continue
            audited.append((str(path.relative_to(ROOT)), node.lineno, node.module))
            if importlib.util.find_spec(node.module) is None:
                missing.append((node.module, "<module>"))
                continue
            module = importlib.import_module(node.module)
            for alias in node.names:
                if alias.name == "*" or hasattr(module, alias.name):
                    continue
                try:
                    alias_spec = (
                        importlib.util.find_spec(f"{node.module}.{alias.name}")
                        if hasattr(module, "__path__")
                        else None
                    )
                except ModuleNotFoundError:
                    alias_spec = None
                if alias_spec is None:
                    missing.append((node.module, alias.name))
    assert audited, "audit did not find any external control_flow imports"
    assert missing == []


@pytest.mark.performance_fast
def test_legacy_route_constants_are_reexported_from_cutover_runtime_transport():
    from omni_flow.control_flow.runtime.transport import (
        ROUTE_CANCEL_GRAPH_CALL,
        ROUTE_GRAPH_CALL_CALLBACK,
        ROUTE_OMNI_FLOW,
        ROUTE_STATUS,
        ROUTE_TIMELINE_CTRL,
        ROUTE_TIMELINE_DUMP,
    )
    from omni_flow.control_flow.transport import (
        ROUTE_CANCEL_GRAPH_CALL as CURRENT_CANCEL_GRAPH_CALL,
        ROUTE_GRAPH_CALL_CALLBACK as CURRENT_CALLBACK,
        ROUTE_OMNI_FLOW as CURRENT_OMNI_FLOW,
        ROUTE_STATUS as CURRENT_STATUS,
        ROUTE_TIMELINE_CTRL as CURRENT_TIMELINE_CTRL,
        ROUTE_TIMELINE_DUMP as CURRENT_TIMELINE_DUMP,
    )

    assert (
        ROUTE_CANCEL_GRAPH_CALL,
        ROUTE_GRAPH_CALL_CALLBACK,
        ROUTE_OMNI_FLOW,
        ROUTE_STATUS,
        ROUTE_TIMELINE_CTRL,
        ROUTE_TIMELINE_DUMP,
    ) == (
        CURRENT_CANCEL_GRAPH_CALL,
        CURRENT_CALLBACK,
        CURRENT_OMNI_FLOW,
        CURRENT_STATUS,
        CURRENT_TIMELINE_CTRL,
        CURRENT_TIMELINE_DUMP,
    )
