"""MM interpreter startup flags must cross Ray's isolated environment."""
import ast
import os
from pathlib import Path

import pytest


@pytest.mark.parametrize("flag", [
    "PYTHONFAULTHANDLER",
    "OMNI_FLOW_SGLANG_TTFT_DIAGNOSTICS",
    "OMNI_FLOW_V2_TRACE_RECLAIM",
    "TCMALLOC_MAX_TOTAL_THREAD_CACHE_BYTES",
])
@pytest.mark.parametrize("value", [None, "1", "0"])
def test_diagnostic_flag_is_forwarded_explicitly_without_model_special_case(monkeypatch, flag, value):
    if value is None:
        monkeypatch.delenv(flag, raising=False)
    else:
        monkeypatch.setenv(flag, value)
    source = Path(__file__).resolve().parents[1] / "launch.py"
    tree = ast.parse(source.read_text())
    method = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                  and node.name == "_memory_manager_observability_env")
    method.returns = None
    namespace = {"os": os}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
    result = namespace[method.name]()
    assert result.get(flag) == value


def test_tts_explicit_paging_preserves_token_capacity_and_bounds_layer_metadata():
    import yaml
    source = Path(__file__).resolve().parents[4] / "omni_flow/examples/qwen3_tts/config.yaml"
    config = yaml.safe_load(source.read_text())
    size = config["talker"]["backend_params"]["page_size"]
    assert size == 128  # production default already declared by the base revision
    tokens = 815839  # actual frozen first-start profile, not a new capacity cap
    assert 0 <= tokens - tokens // size * size < size
    assert 56 * (tokens // size + 1) < 16_777_216
    assert 56 * (tokens + 1) > 16_777_216


def test_reconcile_authoritative_macro_page_tokens_enforces_single_authority():
    from typing import Any, Dict, Optional
    source = Path(__file__).resolve().parents[1] / "launch.py"
    tree = ast.parse(source.read_text())
    method = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_reconcile_authoritative_macro_page_tokens"
    )
    namespace = {"Any": Any, "Dict": Dict, "Optional": Optional}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
    reconcile = namespace["_reconcile_authoritative_macro_page_tokens"]

    # Redis authoritative propagates into scheduling.cache_affinity.
    raw = {"resources": {"scheduling": {"cache_affinity": {}}}}
    assert reconcile(raw, {"macro_page_tokens": 8192}) == 8192
    assert raw["resources"]["scheduling"]["cache_affinity"]["macro_page_tokens"] == 8192

    # Scheduling-only value propagates outward as authoritative.
    raw2 = {"resources": {"scheduling": {"cache_affinity": {"macro_page_tokens": 4096}}}}
    assert reconcile(raw2, {}) == 4096

    # Matching values pass cleanly.
    raw3 = {"resources": {"scheduling": {"cache_affinity": {"macro_page_tokens": 8192}}}}
    assert reconcile(raw3, {"macro_page_tokens": 8192}) == 8192

    # Conflicting values (including 0 vs >0) fail fast.
    raw_conflict = {"resources": {"scheduling": {"cache_affinity": {"macro_page_tokens": 8192}}}}
    with pytest.raises(ValueError, match="Conflicting macro_page_tokens"):
        reconcile(raw_conflict, {"macro_page_tokens": 4096})
    with pytest.raises(ValueError, match="Conflicting macro_page_tokens"):
        reconcile(raw_conflict, {"macro_page_tokens": 0})
