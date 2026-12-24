"""PP request relay precedes local resource attachment; bindings stay explicit."""
import pickle
import threading
from types import SimpleNamespace

import pytest
from sglang.srt.integration.request_runtime import bind_request_feedback_relay


def scheduler_fixture(monkeypatch, requests):
    from sglang.srt.managers import scheduler as module
    monkeypatch.setattr(module, 'get_parallel', lambda: SimpleNamespace(
        pp_rank=0, attn_tp_rank=0, attn_cp_rank=0))
    events = []
    scheduler = SimpleNamespace(
        _deferred_input_requests=[],
        uocr_runtime=None,
        pause_state=SimpleNamespace(
            holds_inputs=lambda: False,
            take_inputs=lambda reqs, stop_at_pause=False: reqs,
        ),
        _poll_timeout_aborts=lambda: [],
        request_receiver=SimpleNamespace(recv_requests=lambda **kwargs: requests),
        metrics_reporter=SimpleNamespace(record_scheduler_active=lambda started_ns: None),
    )
    def prepare(values):
        events.append('prepare')
        for value in values:
            value.local_native_handle = threading.Lock()
    scheduler.process_input_requests = prepare
    return module.Scheduler.ingest_requests, scheduler, events


def test_pipeline_wire_precedes_local_handle_attachment(monkeypatch):
    request = SimpleNamespace(rid='request', input_ids=[1, 2])
    ingest, scheduler, events = scheduler_fixture(monkeypatch, [request])
    wire = []
    def relay(values):
        events.append('relay')
        wire.append(pickle.dumps(values))
    assert ingest(scheduler, relay=relay) == [request]
    assert events == ['relay', 'prepare']
    received, = pickle.loads(wire[0])
    assert received.input_ids == request.input_ids
    assert not hasattr(received, 'local_native_handle')
    assert hasattr(request, 'local_native_handle')


def test_failed_relay_does_not_start_local_resource_preparation(monkeypatch):
    ingest, scheduler, events = scheduler_fixture(monkeypatch, [SimpleNamespace(rid='request')])
    def relay(values):
        raise OSError('pipeline transport failed')
    with pytest.raises(OSError, match='transport failed'):
        ingest(scheduler, relay=relay)
    assert events == []


def test_empty_pipeline_iteration_is_still_relayed(monkeypatch):
    ingest, scheduler, events = scheduler_fixture(monkeypatch, [])
    assert ingest(scheduler, relay=lambda values: events.append(('relay', values))) == []
    assert events == [('relay', []), 'prepare']


def test_non_pipeline_ingest_retains_local_dispatch(monkeypatch):
    ingest, scheduler, events = scheduler_fixture(monkeypatch, [])
    assert ingest(scheduler) == []
    assert events == ['prepare']


# Generation relay binding is optional for direct-forward resource adapters.


@pytest.mark.parametrize('cache', [None, SimpleNamespace()])
def test_resource_only_adapter_has_no_generation_relay(cache):
    bind_request_feedback_relay(cache, object())


def test_generation_adapter_receives_original_future_map_once():
    seen = []
    cache = SimpleNamespace(init_request_cache_overlap=seen.append)
    future_map = object()
    bind_request_feedback_relay(cache, future_map)
    assert seen == [future_map]
    assert seen[0] is future_map


def test_generation_binding_failure_is_not_silently_ignored():
    def fail(_):
        raise ValueError('invalid feedback schema')
    with pytest.raises(ValueError, match='invalid feedback schema'):
        bind_request_feedback_relay(SimpleNamespace(init_request_cache_overlap=fail), object())
