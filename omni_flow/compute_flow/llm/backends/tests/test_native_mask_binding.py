"""Actual mask registration must preserve the native numerical entry binding."""
import importlib.util
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from sglang.srt.integration.request_runtime import (
    numerical_implementation, request_forward_lifecycle,
)
from sglang.srt.plugins.hook_registry import HookRegistry, HookType, _wrap_fn


def _plugin():
    root = Path(__file__).resolve().parents[5]
    source = root / "benchmark/framework/production/plugin/omni_production_mask/plugin.py"
    spec = importlib.util.spec_from_file_location("_mask_binding_test_plugin", source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(spec.name, None)
    return module


def test_actual_mask_registration_preserves_lifecycle_entry(monkeypatch):
    plugin = _plugin()
    monkeypatch.setattr(HookRegistry, "_hooks", defaultdict(list))
    monkeypatch.setattr(HookRegistry, "_patched", set())
    plugin.register()
    prefix = "sglang.srt.model_executor.model_runner.ModelRunner."
    assert prefix + "forward" not in HookRegistry._hooks
    assert prefix + "_forward_raw" in HookRegistry._hooks
    assert prefix + "load_model" in HookRegistry._hooks
    events = []

    class Runner:
        @request_forward_lifecycle
        def forward(self, batch):
            events.append("numerical")
            return 17

    runner = Runner()
    numerical = numerical_implementation(runner)
    runner.request_cache = SimpleNamespace(_native_numerical_driver=SimpleNamespace(
        forward=lambda batch, args, kwargs: (
            events.append("native-continuation"), numerical(batch, *args, **kwargs))[1]))
    batch = SimpleNamespace(forward_mode=SimpleNamespace(is_idle=lambda: False))
    assert runner.forward(batch) == 17
    assert events == ["native-continuation", "numerical"]


def test_unregistered_outer_hook_remains_rejected():
    class Runner:
        @request_forward_lifecycle
        def forward(self, batch):
            return batch

    Runner.forward = _wrap_fn(
        Runner.forward, lambda original, *args, **kwargs: original(*args, **kwargs),
        HookType.AROUND)
    with pytest.raises(TypeError, match="explicit numerical implementation binding"):
        numerical_implementation(Runner())


@pytest.mark.parametrize("failure", [False, True])
def test_raw_observation_keeps_original_result_or_exception(failure):
    plugin = _plugin()
    events = []
    error = RuntimeError("numerical failure")
    batch = SimpleNamespace(reqs=[object()], forward_mode=SimpleNamespace(
        is_decode=lambda: True, is_extend=lambda: False))
    runner = SimpleNamespace(_omni_mask_trace_sampling=True)

    def raw(actual, value, *, ordinal):
        assert actual is runner and value is batch and ordinal == 19
        events.append("raw")
        if failure:
            raise error
        return 23

    if failure:
        with pytest.raises(RuntimeError) as caught:
            plugin.observe_raw_forward(raw, runner, batch, ordinal=19)
        assert caught.value is error
    else:
        assert plugin.observe_raw_forward(raw, runner, batch, ordinal=19) == 23
    assert events == ["raw"]
