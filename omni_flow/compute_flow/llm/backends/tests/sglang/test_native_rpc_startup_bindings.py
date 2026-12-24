"""Startup protocol projection only; these tests do not certify MM completion."""
from types import SimpleNamespace

from sglang.srt.integration.rpc import install_native_rpc_endpoints


def test_declared_native_slots_do_not_hide_inherited_or_instance_overrides():
    declared = []
    completions = SimpleNamespace(declare_native_endpoint=lambda *value: declared.append(value))
    original = object()
    class Scheduler:
        release_session_writer = original
    scheduler = Scheduler()
    instance = object()
    scheduler.prepare_native_shutdown = instance
    replacement = object()
    install_native_rpc_endpoints(scheduler, completions, (
        ("release_session_writer", "session.release_writer", replacement),
        ("prepare_native_shutdown", "worker.prepare_shutdown", replacement),
        ("close_native_resources", "worker.close_resources", replacement),
    ))
    assert scheduler.release_session_writer is original
    assert scheduler.prepare_native_shutdown is instance
    assert scheduler.close_native_resources is replacement
    assert declared == [("release_session_writer", "session.release_writer"),
                        ("prepare_native_shutdown", "worker.prepare_shutdown"),
                        ("close_native_resources", "worker.close_resources")]
    # Actual native startup agreement must reject the preserved opaque slots;
    # this local fixture verifies only that installation did not erase them.


def test_embedding_startup_uses_actual_parallel_rank_without_generation_cache_field(monkeypatch):
    from omni_flow.compute_flow.llm.backends.sglang import adapter, async_rpc
    from sglang.srt.distributed import parallel_state
    client, endpoint = object(), object()
    cache = SimpleNamespace(run_device="cpu", params_manager=SimpleNamespace(_native_client=client))
    assert not hasattr(cache, "attn_tp_rank")
    scheduler = SimpleNamespace(tp_worker=SimpleNamespace(model_runner=SimpleNamespace(request_cache=cache)))
    identities, captured = [], []
    def participants(actual):
        identities.append(actual)
        return [{"participant": 7}]
    monkeypatch.setattr(adapter, "participant_info", participants)
    monkeypatch.setattr(parallel_state, "get_attn_tensor_model_parallel_rank", lambda: 0)
    def bind(actual_client, **kwargs):
        captured.append((actual_client, kwargs))
        return endpoint
    assert async_rpc.bind_embedding_endpoint(scheduler, SimpleNamespace(bind_request_endpoint=bind)) is endpoint
    assert identities == [scheduler]
    assert captured == [(client, dict(participant=7, writer=True, ordinal=None))]
