"""Startup selection and engine drain ownership regressions."""
from types import SimpleNamespace

import pytest

import importlib.util

from omni_flow.compute_flow.llm.engine import select_llm_engine
from omni_flow.compute_flow.llm.backends.sglang.engine import SglangEngineAdapter
from omni_flow.compute_flow.llm.backends.base import LlmEngineAdapter, LlmEngineStartup

_HAS_TOKENSPEED = importlib.util.find_spec("omni_flow.compute_flow.llm.backends.tokenspeed") is not None


def test_selection_is_explicit_and_invalid_values_do_not_fallback():
    assert select_llm_engine({}) == 'sglang'
    assert select_llm_engine({'OMNI_FLOW_LLM_ENGINE': ' SGLang '}) == 'sglang'
    if _HAS_TOKENSPEED:
        assert select_llm_engine({'OMNI_FLOW_LLM_ENGINE': 'tokenspeed'}) == 'tokenspeed'
        assert select_llm_engine({'OMNI_FLOW_LLM_ENGINE': ' TokenSpeed '}) == 'tokenspeed'
    else:
        with pytest.raises(ValueError):
            select_llm_engine({'OMNI_FLOW_LLM_ENGINE': 'tokenspeed'})
    for name in ('', 'auto', 'typo'):
        with pytest.raises(ValueError):
            select_llm_engine({'OMNI_FLOW_LLM_ENGINE': name})


@pytest.mark.skipif(not _HAS_TOKENSPEED, reason="optional tokenspeed backend not installed")
def test_tokenspeed_startup_routes_through_llm_adapter(monkeypatch):
    from omni_flow.compute_flow.llm.engine import create_engine_startup
    from omni_flow.compute_flow.llm.backends.tokenspeed import engine as ts_engine
    bootstrap, engine_class, parser = object(), object(), object()
    monkeypatch.setattr(ts_engine, 'load_runtime', lambda: (bootstrap, engine_class, parser))
    startup = create_engine_startup('tokenspeed')
    assert isinstance(startup, LlmEngineStartup)
    assert startup.name == 'tokenspeed'
    assert (startup.bootstrap, startup.engine_cls, startup.parse_cache_name_dtype_dim) == (
        bootstrap, engine_class, parser)
    result = object()
    admission = object()
    def create(*, server_args, generate_admission, generate_capacity):
        assert generate_admission is admission
        assert generate_capacity == 32
        return result
    monkeypatch.setattr(ts_engine.TokenSpeedEngineAdapter, 'create', create)
    assert startup.create_engine(object(), generate_admission=admission, generate_capacity=32) is result
    adapter = ts_engine.TokenSpeedEngineAdapter(SimpleNamespace(), server_args=SimpleNamespace(tp_size=2, dp_size=1))
    assert isinstance(adapter, LlmEngineAdapter)


# Request drain no longer uses TokenizerManager ReqState. Its live ZMQ tests
# are in llm/native/src/lib.rs: cancellation_sends_abort_and_joins_terminal,
# malformed_output_aborts_and_drains, and shutdown_stops_admission_and_waits_for_scheduler_terminal.
# These tests retain the startup/selection boundary only.


def test_sglang_startup_routes_through_llm_adapter(monkeypatch):
    from omni_flow.compute_flow.llm.engine import create_engine_startup
    from omni_flow.compute_flow.llm.backends.sglang import engine as sglang_engine
    from omni_flow.compute_flow.llm.backends.sglang import initialization
    bootstrap, engine_class, parser = object(), object(), object()
    monkeypatch.setattr(sglang_engine, 'load_runtime',
                        lambda: (bootstrap, engine_class, parser))
    monkeypatch.setenv('OMNI_FLOW_LLM_ENGINE', 'tokenspeed')
    startup = create_engine_startup('sglang')
    assert (startup.bootstrap, startup.engine_cls, startup.parse_cache_name_dtype_dim) == (
        bootstrap, engine_class, parser)
    events = []
    args, result = object(), object()
    monkeypatch.setattr(initialization, 'refresh_single_node_dist_init_addr',
                        lambda value: events.append(('address', value)))
    admission = object()
    def create(*, server_args, generate_admission, generate_capacity):
        assert generate_admission is admission
        assert generate_capacity == 64
        events.append(('engine', server_args))
        return result
    monkeypatch.setattr(SglangEngineAdapter, 'create', create)
    assert startup.create_engine(args, generate_admission=admission, generate_capacity=64) is result
    assert events == [('address', args), ('engine', args)]
