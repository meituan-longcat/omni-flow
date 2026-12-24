"""Exercise the actual SGLang profiling method without CUDA/model imports."""
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[4]


def profile(monkeypatch, free, static_fraction=0.8, *, shared=False, finalized=None, cap=None, barrier_error=False, existing=None):
    calls = []
    def wait_for_memory(**kwargs):
        calls.append('barrier')
        if barrier_error:
            raise TimeoutError('memory participants not ready')
    cache = SimpleNamespace(
        kv_pool_barrier=wait_for_memory,
        negotiate_device_kv_capacity=lambda **kwargs: None,
        finalized_global_params_page_count=lambda **kwargs: existing,
        negotiate_global_params_page_count=lambda **kwargs: (
            calls.append(kwargs) or (finalized or kwargs['proposed_page_count'])
        ),
    )
    module = ModuleType('sglang.srt.mem_cache.request_cache')
    module.RequestCache = SimpleNamespace(
        get_instance=lambda: cache,
        kv_pool_barrier=cache.kv_pool_barrier,
        negotiate_device_kv_capacity=cache.negotiate_device_kv_capacity,
    )
    monkeypatch.setitem(sys.modules, module.__name__, module)
    from sglang.srt.integration import kv_capacity
    from sglang.srt.mem_cache import kv_cache_configurator as implementation
    from sglang.srt.model_executor import pool_configurator
    def available(*args, **kwargs):
        assert not barrier_error, 'must not profile before barrier completion'
        calls.append('profile')
        return free
    schedule = SimpleNamespace(mem_fraction_static=static_fraction, max_total_tokens=cap,
                               prefill_max_requests=None, max_mamba_cache_size=None)
    parallel = SimpleNamespace(tp_rank=0, tp_size=1, launch_world_size=1,
                               world_group=SimpleNamespace(cpu_group=None))
    monkeypatch.setattr(implementation, 'get_available_gpu_memory', available)
    monkeypatch.setattr(implementation, 'get_schedule', lambda: schedule)
    monkeypatch.setattr(implementation, 'get_parallel', lambda: parallel)
    monkeypatch.setattr(implementation, 'get_exec', lambda: SimpleNamespace(
        graph=SimpleNamespace(cuda_graph_config=SimpleNamespace(
            prefill=SimpleNamespace(full_prefill_max_req=None)))))
    monkeypatch.setattr(implementation, 'get_disagg', lambda: SimpleNamespace(disaggregation_mode='null'))
    monkeypatch.setattr(implementation, 'get_mm', lambda: SimpleNamespace(mm_feature_transport=None))
    monkeypatch.setattr(implementation, 'get_memory', lambda: SimpleNamespace(enable_unified_memory=False))
    monkeypatch.setattr(implementation, 'mm_runtime_reservation_gb', lambda **kwargs: 0)
    monkeypatch.setattr(kv_capacity, 'get_schedule', lambda: schedule)
    monkeypatch.setattr(kv_capacity, 'get_parallel', lambda: parallel)
    configurer = SimpleNamespace(
        external_bytes_per_token=lambda: 1 << 20,
        calculate_pool_sizes_from_max_tokens=lambda n, p: SimpleNamespace(max_total_num_tokens=n),
        finalize_with_max_running_requests=lambda config: config)
    monkeypatch.setattr(pool_configurator, 'create_memory_pool_configurator', lambda owner: configurer)
    runner = SimpleNamespace(
        server_args=SimpleNamespace(enable_omni_kv_cache=shared, kv_pool_token_share=1.),
        device='cuda', gpu_id=0, mambaish_config=None,
        _dflash_draft_kv_ring_bytes=lambda: 0,
        model_config=SimpleNamespace(is_multimodal=False), page_size=64,
        resolve_max_num_reqs=lambda n: 32,
        _apply_token_constraints=lambda n: min(n, cap) if cap is not None else n)
    runner._profile_available_bytes = lambda pre: implementation.KVCacheConfigurator._profile_available_bytes(runner, pre)
    runner.config_from_budget = lambda budget: SimpleNamespace(
        max_total_num_tokens=runner._apply_token_constraints(budget // (1 << 20)))
    result = implementation.KVCacheConfigurator._resolve_memory_pool_config(runner, 100).max_total_num_tokens
    return result, calls


def test_static_fraction_reserves_preload_memory(monkeypatch):
    tokens, _ = profile(monkeypatch, 40, 0.8)
    assert tokens == 20 * 1024
    later, _ = profile(monkeypatch, 24, 0.8)
    assert later == 4 * 1024


def test_static_fraction_changes_kv_budget(monkeypatch):
    lower, _ = profile(monkeypatch, 40, 0.7)
    higher, _ = profile(monkeypatch, 40, 0.9)
    assert abs(lower - 10 * 1024) <= 1
    assert abs(higher - 30 * 1024) <= 1


def test_shared_pool_barrier_and_minimum_page_negotiation(monkeypatch):
    tokens, calls = profile(monkeypatch, 40, shared=True, finalized=128)
    assert calls[:2] == ['barrier', 'profile']
    assert calls[2]['proposed_page_count'] == 320
    assert tokens == 8192
    tokens, calls = profile(monkeypatch, 40, shared=True, cap=4096)
    assert calls[2]['proposed_page_count'] == 64
    assert tokens == 4096


def test_restarted_shared_pool_reuses_sealed_capacity_without_reprofiling(monkeypatch):
    tokens, calls = profile(monkeypatch, 0, shared=True, existing=128)
    assert tokens == 8192
    assert calls == ['barrier']


def test_restarted_shared_pool_rejects_changed_configured_limit(monkeypatch):
    with pytest.raises(RuntimeError, match='configured token limit'):
        profile(monkeypatch, 0, shared=True, existing=128, cap=4096)


def test_example_sglang_configs_use_automatic_kv_capacity():
    import subprocess
    if (ROOT / '.git').exists():
        paths = [
            ROOT / path
            for path in subprocess.check_output(['git', 'ls-files', 'omni_flow/examples'], cwd=ROOT, text=True).splitlines()
        ]
    else:
        paths = sorted((ROOT / 'omni_flow/examples').rglob('*'))
    count = 0
    def walk(value):
        nonlocal count
        if isinstance(value, dict):
            if 'mem_fraction_static' in value:
                assert 0 < value['mem_fraction_static'] < 1
                count += 1
            for child in value.values():
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)
    for path in paths:
        if path.is_file() and path.suffix in ('.yaml', '.yml'):
            walk(yaml.safe_load(path.read_text()))
    assert count >= 30


def test_private_pool_waits_without_shared_page_negotiation(monkeypatch):
    tokens, calls = profile(monkeypatch, 40, shared=False)
    assert calls == ['barrier', 'profile']
    assert tokens == 20 * 1024


@pytest.mark.parametrize('shared', [False, True])
def test_unfinished_barrier_prevents_memory_profile(monkeypatch, shared):
    with pytest.raises(TimeoutError, match='not ready'):
        profile(monkeypatch, 40, shared=shared, barrier_error=True)


@pytest.mark.parametrize('relative,engines,towers', [
    ('whisper_asr/graph.py', ('decoder',), ('audio_encoder',)),
    ('llama_asr/graph.py', ('llm',), ('audio_encoder',)),
    ('llama_moe_asr/graph.py', ('llm',), ('audio_encoder',)),
    ('qwen3_vl/graph.py', ('llm',), ('vision_encoder',)),
    ('qwen3_tts/graph.py', ('talker',), ('audio_decoder',)),
    ('fish_speech_s2_pro/graph.py', ('talker',), ('audio_decoder',)),
    ('longcat_lion/chunk/graph_nonstream.py', ('llm',), ('audio_encoder', 'vision_encoder')),
    ('longcat_lion/chunk/graph_chunk_triton.py', ('llm',), ('audio_encoder', 'vision_encoder')),
    ('qwen3_omni/graph.py', ('thinker', 'talker'), ('audio_encoder', 'vision_encoder', 'audio_decoder')),
    ('minicpmo_4_5/graph.py', ('thinker', 'talker'), ('audio_encoder', 'vision_encoder', 'audio_decoder')),
    ('qwen3_asr/graph.py', ('llm', 'audio_encoder'), ()),
])
def test_example_memory_startup_dependencies(relative, engines, towers):
    graph_path = ROOT / 'omni_flow/examples' / relative
    if not graph_path.is_file():
        pytest.skip(f"optional example graph not present: {relative}")
    from omni_flow.control_flow.sdk.graph import extract_role_flags
    flags = extract_role_flags(str(graph_path))
    assert len({flags[name]['launch_order'] for name in engines}) == 1
    for engine in engines:
        assert flags[engine]['needs_kv_pool_barrier']
        for tower in towers:
            assert flags[tower]['launch_order'] < flags[engine]['launch_order']
