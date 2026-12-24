"""Startup conflicts reject the actual binding before native installation."""
import ast
from pathlib import Path
from types import SimpleNamespace

import pytest


def install_function():
    # Exercise the actual startup helper without importing model/CUDA modules.
    source = Path(__file__).parents[1] / "sglang" / "external_forward_cache.py"
    tree = ast.parse(source.read_text())
    node = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                and node.name == "_install_native_release_endpoints")
    namespace = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), namespace)
    return namespace[node.name]


@pytest.mark.parametrize("name", ["external_forward_release", "external_workspace_release"])
@pytest.mark.parametrize("binding_kind", ["inherited", "instance", "descriptor"])
def test_actual_release_override_is_not_replaced_or_evaluated(name, binding_kind):
    calls = []

    def existing(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("startup must not execute an existing callback")

    if binding_kind == "instance":
        scheduler = SimpleNamespace(**{name: existing})
    else:
        value = property(existing) if binding_kind == "descriptor" else existing
        parent = type("DeclaredScheduler", (), {name: value})
        scheduler = type("InheritedScheduler", (parent,), {})()
    import inspect
    original = inspect.getattr_static(scheduler, name)
    other = ({"external_forward_release", "external_workspace_release"} - {name}).pop()
    with pytest.raises(TypeError, match=name + ": existing release binding conflicts"):
        install_function()(scheduler, object(), 0)
    assert inspect.getattr_static(scheduler, name) is original
    assert inspect.getattr_static(scheduler, other, None) is None
    assert calls == []
