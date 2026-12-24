"""Exercise the actual SGLang startup dispatch without loading GPU kernels."""
import ast
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize("request_cache", [0, 1, 2])
@pytest.mark.parametrize("native_kv", [False, True])
@pytest.mark.parametrize("speculative", [None, "EAGLE"])
def test_only_native_kv_requires_pool_sealing(request_cache, native_kv, speculative, monkeypatch):
    source = Path(__file__).resolve().parents[6] / "sglang/python/sglang/srt/model_executor/model_runner.py"
    tree = ast.parse(source.read_text())
    startup = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "alloc_memory_pool"
    )
    # Run the production condition and call, not a duplicate dispatch helper.
    dispatch = next(
        node for node in startup.body
        if isinstance(node, ast.If)
        and any(isinstance(child, ast.Name) and child.id == "finalize_external_bundle"
                for child in ast.walk(node))
    )
    finalize = Mock()
    monkeypatch.setitem(sys.modules, "sglang.srt.integration.external_pool",
                        SimpleNamespace(finalize_external_bundle=finalize))
    runner = SimpleNamespace(server_args=SimpleNamespace(
        enable_request_cache=request_cache, enable_omni_kv_cache=native_kv,
        speculative_algorithm=speculative))
    exec(compile(ast.Module(body=[dispatch], type_ignores=[]), str(source), "exec"),
         {"self": runner})
    # Speculative target and draft pools are finalized together after both exist.
    assert finalize.call_count == int(native_kv and speculative is None)
    if finalize.called:
        finalize.assert_called_once_with(runner)
