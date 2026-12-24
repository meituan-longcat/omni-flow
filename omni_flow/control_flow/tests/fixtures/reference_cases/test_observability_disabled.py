"""Disabled-path and off/on/off checks: no diagnostic work on ordinary calls."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import sys
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import torch
from omni_flow.control_flow_rust import compute_observability as obs, timeline as tl
from omni_flow.control_flow_rust.profiler import ProcessProfiler


class ForbiddenLock:
    def __enter__(self): raise AssertionError('disabled observation lock')
    def __exit__(self, *args): pass


def test_disabled_recorder_and_compute_do_not_read_context_clock_or_allocate(monkeypatch):
    monkeypatch.setattr(tl.config, '_ENABLED', False)
    rec = tl.TimelineRecorder('off')
    def forbidden(*args, **kwargs): raise AssertionError('disabled observation work')
    key = tl.SpanKey('g', 'r', 'n', 'a', session_id='s')
    monkeypatch.setattr(rec, '_lock', ForbiddenLock())
    # The clock lives in Rust; no Python clock callback exists to patch.
    assert not hasattr(tl, 'clock')
    monkeypatch.setattr(tl, 'get_current_span', forbidden)
    monkeypatch.setattr(tl, 'get_recorder', forbidden)
    monkeypatch.setattr(obs.uuid, 'uuid4', forbidden)
    rec.open_span(key); rec.record(key, 'point'); rec.record_value(key, 'n', 1); rec.close_span(key)
    fn = lambda: 42
    assert obs.capture() == () and obs.bind(fn, 'off') is fn
    assert rec.aggregator._thread is None


def test_last_timeline_stop_releases_background_worker(monkeypatch):
    monkeypatch.setattr(tl.config, '_ENABLED', False)
    rec = tl.TimelineRecorder('off-on-off')
    rec.begin_profile_session('one')
    thread = rec.aggregator._thread
    assert thread.is_alive()
    rec.begin_profile_session('two')
    rec.end_profile_session('one')
    assert thread.is_alive() and rec.enabled()
    rec.end_profile_session('two')
    assert not thread.is_alive() and not rec.enabled()
    assert not rec._started and not rec._active


def test_native_profiler_leaves_existing_worker_uninstrumented(tmp_path):
    controller = ProcessProfiler()
    with ThreadPoolExecutor(1) as pool:
        state = lambda: (sys.getprofile(), torch.autograd._profiler_enabled())
        before = pool.submit(state).result()
        assert controller.control({'action':'start', 'session':'toggle', 'duration_s':10,
            'activities':['CPU'], 'output_dir':str(tmp_path)}, 'worker')['success']
        pool.submit(lambda: torch.ones(2) + 1).result()
        assert controller.control({'action':'stop', 'session':'toggle'}, 'worker')['success']
        assert pool.submit(state).result() == before == (None, False)
    controller.close()
