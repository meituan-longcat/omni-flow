"""Contracts for the explicit, backend-local GC control route."""

import asyncio
import gc
import threading

import pytest
from types import SimpleNamespace

from omni_flow.compute_flow.llm.llm_backend import SglangBackend
from omni_flow.control_flow.sdk.timeline_collector import _process_identity


class Request:
    async def json(self):
        return {'scope': 'backend',
                'expected_process_id': _process_identity()['process_id']}


def _backend(active=0):
    backend = object.__new__(SglangBackend)
    backend._active_lock = threading.RLock()
    backend._active_graph_calls = {}
    backend._active_handles = {}
    backend.running_limiter = SimpleNamespace(active_request_count=active)
    return backend


def test_freeze_gc_refuses_live_request_without_freezing(monkeypatch):
    backend = _backend(active=1)
    calls = []
    monkeypatch.setattr(gc, 'freeze', lambda: calls.append('freeze'))
    result = asyncio.run(backend.freeze_gc(Request()))
    assert result['success'] is False
    assert result['error'] == 'requests_active'
    assert calls == []


def test_freeze_gc_is_backend_local_and_idempotent(monkeypatch):
    backend = _backend()
    calls = []
    monkeypatch.setattr(gc, 'freeze', lambda: calls.append('freeze'))
    first = asyncio.run(backend.freeze_gc(Request()))
    second = asyncio.run(backend.freeze_gc(Request()))
    assert first['success'] is True and first['scope'] == 'backend'
    assert first['frozen_after'] >= first['frozen_before']
    assert second['status'] == 'already_frozen'
    assert calls == ['freeze']


def test_freeze_gc_requires_explicit_backend_scope():
    backend = _backend()
    result = asyncio.run(backend.freeze_gc(None))
    assert result['success'] is False
    assert result['error'] == 'invalid_scope'


def test_freeze_gc_rejects_stale_actor_identity_before_freezing(monkeypatch):
    backend = _backend()
    calls = []
    monkeypatch.setattr(gc, 'freeze', lambda: calls.append('freeze'))

    class StaleRequest:
        async def json(self):
            return {'scope': 'backend', 'expected_process_id': 'stale-actor'}

    result = asyncio.run(backend.freeze_gc(StaleRequest()))
    assert result['success'] is False
    assert result['error'] == 'actor_identity_mismatch'
    assert calls == []


def test_freeze_gc_holds_role_admission_lock_until_complete(monkeypatch):
    backend = _backend()
    entered = threading.Event()
    release = threading.Event()

    def slow_freeze():
        entered.set()
        assert release.wait(timeout=2)

    monkeypatch.setattr(gc, 'freeze', slow_freeze)
    worker = threading.Thread(target=lambda: asyncio.run(backend.freeze_gc(Request())))
    worker.start()
    try:
        assert entered.wait(timeout=2)
        assert backend._active_lock.acquire(blocking=False) is False
    finally:
        release.set()
        worker.join(timeout=2)
    assert not worker.is_alive()


def test_freeze_gc_route_runs_on_worker_loop():
    backend = _backend()
    routes = {}

    class Server:
        def register_route(self, path, handler, run_in_worker=False):
            routes[path] = (handler, run_in_worker)

    backend._add_http_route_path(Server())
    assert routes['/freeze_gc'] == (backend.freeze_gc, True)


def test_backend_stop_does_not_thaw_process_global_permanent_generation(monkeypatch):
    backend = _backend()
    backend.engine = None
    backend._gc_frozen_by_control = True
    calls = []
    monkeypatch.setattr(gc, 'unfreeze', lambda: calls.append('unfreeze'))
    asyncio.run(backend._stop_backend_before_infrastructure())
    assert calls == []
    assert backend._gc_frozen_by_control is True


def test_startup_gc_preserves_automatic_gc_and_existing_freeze(monkeypatch):
    backend = _backend()
    calls = []
    monkeypatch.setattr(gc, 'freeze', lambda: calls.append('freeze'))
    monkeypatch.setattr(gc, 'disable', lambda: calls.append('disable'))
    monkeypatch.setattr(gc, 'unfreeze', lambda: calls.append('unfreeze'))
    backend._configure_startup_gc(False)
    assert calls == []
    backend._configure_startup_gc(True)
    assert calls == ['freeze']
    assert backend._gc_frozen_by_control is True


@pytest.mark.parametrize("value", ["false", "true", 0, 1, None])
def test_startup_gc_rejects_ambiguous_configuration(value):
    with pytest.raises(ValueError, match="freeze_gc_on_start must be a boolean"):
        SglangBackend("arbitrary-role-name", "", {"freeze_gc_on_start": value})
