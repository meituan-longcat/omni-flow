"""Startup/resource adapters use engine structs and the native RPC loop."""
from types import SimpleNamespace as NS

import pytest

from sglang.srt.integration.request_runtime import (
    initialize_runner_cache, initialize_scheduler_bridge, poll_request_bridge,
    request_bridge_pending,
)
from sglang.srt.server_args import ServerArgs


@pytest.mark.parametrize("accepted_written", [False, True])
def test_accepted_output_receipt_skips_duplicate_write_but_keeps_physical_fence(accepted_written):
    from sglang.srt.integration.request_runtime import consume_request_result
    events = []
    cache = NS(finish_failed_requests=lambda *args: events.append('failed_rows'),
        write_to_request_cache_overlap=lambda *args: events.append('write'))
    scheduler = NS(tp_worker=NS(model_runner=NS(request_cache=cache)),
        enable_overlap=True, is_generation=True)
    batch = NS(forward_mode=NS(is_decode=lambda: True))
    result = NS(copy_done=NS(synchronize=lambda: events.append('fence')),
        output_tensor_dict={}, next_token_ids=[], request_cache_accepted_outputs_written=accepted_written)
    consume_request_result(scheduler, batch, result)
    assert events == ['fence']


def _runner(enabled=True):
    return NS(server_args=ServerArgs(model_path='unused', enable_request_cache=enabled),
              is_draft_worker=False, gpu_id=0, device='cpu',
              model_config=object(), model=object())


def test_disabled_does_not_load_selected_adapter(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, 'sglang.srt.mem_cache.request_cache', None)
    runner = _runner(False)
    initialize_runner_cache(runner)
    scheduler = NS(tp_worker=NS(model_runner=runner))
    initialize_scheduler_bridge(scheduler)
    poll_request_bridge(scheduler)
    assert not request_bridge_pending(scheduler)


def test_missing_explicit_adapter_rejected(monkeypatch):
    from sglang.srt.mem_cache import request_cache
    monkeypatch.setattr(request_cache, 'RequestCache', None)
    with pytest.raises(RuntimeError, match='configured RequestCache'):
        initialize_runner_cache(_runner())


def test_startup_binds_same_cache_and_native_owner(monkeypatch):
    from sglang.srt.mem_cache import request_cache
    from omni_flow.compute_flow.llm.backends.sglang.request_bridge import SchedulerBridge
    events = []
    class Cache:
        params_manager = NS(_validate_native_close=lambda: None)
        run_device = 'cpu'
        attn_tp_rank = 0
        @classmethod
        def get_instance(cls, *args, **kwargs):
            events.append(('instance', args, kwargs))
            return cache
        def init_buffer(self, config, model, runner):
            events.append(('buffer', config, model, runner))
        @classmethod
        def register_scheduler_endpoints(cls, scheduler):
            events.append(('endpoints', scheduler))
        def create_scheduler_bridge(self, scheduler):
            events.append(('bridge', scheduler))
            return SchedulerBridge(scheduler)
        def bind_numerical_driver(self, runner, bridge):
            pass
    cache = Cache()
    monkeypatch.setattr(request_cache, 'RequestCache', Cache)
    runner = _runner()
    initialize_runner_cache(runner)
    from omni_flow.compute_flow.llm.backends.tests.native_request_batch_fixture import _EngineObserver
    observer = _EngineObserver()
    scheduler = NS(
        server_args=runner.server_args,
        tp_worker=NS(model_runner=runner),
        tp_group=NS(world_size=1),
        ipc_channels=observer.ipc_channels,
    )
    from sglang.srt import runtime_context
    from omni_flow.compute_flow.llm.backends.sglang import native_collective, async_rpc as rpc_mod, worker_shutdown as ws_mod
    monkeypatch.setattr(runtime_context, "get_mm", lambda: NS(mm_feature_transport="none"))
    monkeypatch.setattr(native_collective, "bind_original_cpu_group", lambda _g: ([0], 0, None))
    monkeypatch.setattr(rpc_mod, "bind_embedding_endpoint", lambda *_a, **_kw: (lambda _req: None))
    monkeypatch.setattr(ws_mod, "bind_worker_shutdown", lambda _b: (lambda: None, lambda: None))
    with runtime_context.get_parallel().override(tp_rank=0):
        initialize_scheduler_bridge(scheduler)
    try:
        assert runner.request_cache is cache
        assert [event[0] for event in events] == ['instance', 'buffer', 'endpoints', 'instance', 'bridge']
        assert events[0][2] == dict(gpu_id=0, run_device='cpu', create=False)
        assert not request_bridge_pending(scheduler)
        poll_request_bridge(scheduler)
    finally:
        scheduler.request_bridge.close()
        observer.close_test_sockets()
    runner.is_draft_worker = True
    with pytest.raises(ValueError, match='auxiliary runner contract'):
        initialize_runner_cache(runner)
    auxiliary = object()
    cache.create_auxiliary_view = lambda selected: auxiliary if selected is runner else None
    prior = len([event for event in events if event[0] == 'buffer'])
    initialize_runner_cache(runner)
    assert runner.request_cache is auxiliary
    assert len([event for event in events if event[0] == 'buffer']) == prior


def test_request_forward_lifecycle_delegates_to_native_numerical_driver():
    from sglang.srt.integration.request_runtime import request_forward_lifecycle
    events = []
    driver = NS(forward=lambda batch, args, kwargs: (events.append(('driver', args, kwargs)), 42)[1])
    runner = NS(request_cache=NS(_native_numerical_driver=driver))
    @request_forward_lifecycle
    def forward(runner, batch, *, token=0):
        events.append(('direct', token))
        return token
    assert forward(runner, NS(forward_mode=NS(is_idle=lambda: False)), token=42) == 42
    assert forward(runner, NS(forward_mode=NS(is_idle=lambda: True)), token=7) == 7
    assert forward(NS(request_cache=None), NS(forward_mode=NS(is_idle=lambda: False)), token=9) == 9
    assert events == [('driver', (), {'token': 42}), ('direct', 7), ('direct', 9)]


def test_bridge_version_factory_and_mutated_topology_are_checked():
    from sglang.srt.integration.request_bridge import create_request_bridge
    runner = _runner()
    scheduler = NS(server_args=runner.server_args)
    with pytest.raises(RuntimeError, match='create_scheduler_bridge'):
        create_request_bridge(scheduler, NS(get_instance=lambda: object()))
    cache = NS(create_scheduler_bridge=lambda scheduler: NS(version=999))
    with pytest.raises(RuntimeError, match='version'):
        create_request_bridge(scheduler, NS(get_instance=lambda: cache))
    runner.server_args.pp_size = 2
    with pytest.raises(ValueError, match='explicit async_rpc_adapter'):
        create_request_bridge(scheduler, None)


