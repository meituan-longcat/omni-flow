"""Engine termination must not kill sibling MM services or other engines."""
import multiprocessing
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sglang.srt.entrypoints.engine import Engine
from sglang.srt.utils.process_lifecycle import cleanup_processes_on_error


def engine(processes, transport):
    value = Engine.__new__(Engine)
    value._attached = False
    value._owned_processes = processes
    value._native_rpc_transport = transport
    value._rpc_context = None
    value.send_to_rpc = None
    value._scheduler_init_result = SimpleNamespace(stop_grpc_server=Mock())
    value.tokenizer_manager = SimpleNamespace(_subprocess_watchdog=SimpleNamespace(stop=Mock()))
    value._weight_cache_daemon_procs = []
    return value


def test_shutdown_drains_and_reaps_only_owned_children():
    context = multiprocessing.get_context('spawn')
    processes = [context.Process(target=time.sleep, args=(60,)) for _ in range(3)]
    for proc in processes:
        proc.start()
    first, second, daemon = processes
    observed = []
    def drain():
        assert all(proc.is_alive() for proc in processes)
        observed.append('drained')
    owner = engine([first], SimpleNamespace(close=drain))
    sibling = engine([second], None)
    try:
        owner.shutdown()
        assert observed == ['drained']
        assert owner._scheduler_init_result.scheduler_processes == []
        assert not first.is_alive()
        assert second.is_alive() and daemon.is_alive()
        owner.shutdown()
        assert second.is_alive() and daemon.is_alive()
        sibling.shutdown()
        assert not second.is_alive() and daemon.is_alive()
    finally:
        for proc in processes:
            if proc.is_alive():
                proc.kill()
            proc.join(timeout=10)
            assert not proc.is_alive()


def test_failed_native_drain_retains_process_ownership_for_retry():
    proc = Mock()
    transport = SimpleNamespace(close=Mock(side_effect=RuntimeError('physical drain incomplete')))
    owner = engine([proc], transport)
    with pytest.raises(RuntimeError, match='physical drain incomplete'):
        owner.shutdown()
    assert owner._native_rpc_transport is transport
    assert owner._owned_processes == [proc]
    proc.is_alive.assert_not_called()
    proc.join.assert_not_called()
    owner.tokenizer_manager._subprocess_watchdog.stop.assert_not_called()


@pytest.mark.parametrize('kind', ['scheduler', 'detokenizer'])
def test_partial_launch_reaps_started_children_only(monkeypatch, kind):
    context = multiprocessing.get_context('spawn')
    sibling = context.Process(target=time.sleep, args=(60,))
    sibling.start()
    children = []
    def fail(*args, **kwargs):
        owned = kwargs['scheduler_procs' if kind == 'scheduler' else 'processes']
        proc = context.Process(target=time.sleep, args=(60,))
        owned.append(proc)
        children.append(proc)
        proc.start()
        # The next worker fails before producing a launch result.
        raise RuntimeError('partial startup failed')
    # Inject failure into the shared launch guard while retaining Engine's real
    # physical teardown. The guard is independent of scheduler/model setup.
    launch = cleanup_processes_on_error('scheduler_procs' if kind == 'scheduler' else 'processes')(fail)
    try:
        with pytest.raises(RuntimeError, match='partial startup failed'):
            launch(Engine, None, None, None)
        assert len(children) == 1 and not children[0].is_alive()
        assert sibling.is_alive()
    finally:
        for proc in [*children, sibling]:
            if proc.is_alive():
                proc.kill()
            proc.join(timeout=10)


def test_tokenizer_startup_failure_reaps_returned_workers(monkeypatch):
    context = multiprocessing.get_context('spawn')
    sibling = context.Process(target=time.sleep, args=(60,))
    sibling.start()
    children = []
    def fail(*args, **kwargs):
        proc = context.Process(target=time.sleep, args=(60,))
        kwargs['owned_processes'].append(proc)
        children.append(proc)
        proc.start()
        raise RuntimeError('tokenizer init failed')
    launch = cleanup_processes_on_error('owned_processes')(fail)
    try:
        with pytest.raises(RuntimeError, match='tokenizer init failed'):
            launch(Engine, None, None, None, None)
        assert not children[0].is_alive() and sibling.is_alive()
    finally:
        for proc in [*children, sibling]:
            if proc.is_alive():
                proc.kill()
            proc.join(timeout=10)


def test_worker_resource_ack_precedes_transport_close_and_kill():
    events = []
    owner = engine([], SimpleNamespace(close=lambda: events.append('transport')))
    owner._native_worker_shutdown_required = True
    owner.collective_rpc = lambda method: events.append(method)
    owner._terminate_owned_processes = lambda processes: events.append('kill')
    owner.shutdown()
    assert events == ['prepare_native_shutdown', 'close_native_resources', 'transport', 'kill']


def test_failed_worker_resource_close_preserves_transport_and_children():
    transport = SimpleNamespace(close=Mock())
    owner = engine([Mock()], transport)
    owner._native_worker_shutdown_required = True
    def rpc(method):
        if method == 'close_native_resources':
            raise RuntimeError('live native views')
    owner.collective_rpc = rpc
    with pytest.raises(RuntimeError, match='live native views'):
        owner.shutdown()
    transport.close.assert_not_called()
    assert owner._native_worker_shutdown_required
    owner._owned_processes[0].is_alive.assert_not_called()


def test_all_owned_peers_stop_before_any_peer_is_destroyed(monkeypatch):
    import psutil
    from sglang.srt.entrypoints import engine as engine_module
    from sglang.srt.integration import engine_lifecycle
    context = multiprocessing.get_context('spawn')
    peers = [context.Process(target=time.sleep, args=(60,)) for _ in range(2)]
    sibling = context.Process(target=time.sleep, args=(60,))
    for proc in [*peers, sibling]:
        proc.start()
    original = engine_module.kill_process_tree
    observed = []
    def destroy(pid, **kwargs):
        for peer in peers:
            if peer.is_alive():
                assert psutil.Process(peer.pid).status() == psutil.STATUS_STOPPED
        assert psutil.Process(sibling.pid).status() != psutil.STATUS_STOPPED
        observed.append(pid)
        return original(pid, **kwargs)
    monkeypatch.setattr(engine_module, 'kill_process_tree', destroy)
    monkeypatch.setattr(engine_lifecycle, 'kill_process_tree', destroy)
    try:
        Engine._terminate_owned_processes(peers)
        assert observed == [peer.pid for peer in peers]
        assert all(not peer.is_alive() for peer in peers)
        assert sibling.is_alive()
    finally:
        for proc in [*peers, sibling]:
            if proc.is_alive():
                proc.kill()
            proc.join(timeout=10)


def test_detokenizer_start_failure_retains_caller_ledger_until_owner_reaps_it(monkeypatch):
    from sglang.srt.entrypoints import engine as module
    context = multiprocessing.get_context('spawn')
    child = context.Process(target=time.sleep, args=(60,))
    original_start = child.start
    def partial_start(self):
        original_start()
        raise RuntimeError('failure after OS spawn')
    monkeypatch.setattr(type(child), 'start', partial_start)
    monkeypatch.setattr(module.mp, 'Process', lambda **kwargs: child)
    monkeypatch.setattr(module, 'get_serving', lambda: SimpleNamespace(detokenizer_worker_num=1))
    ledger = []
    try:
        with pytest.raises(RuntimeError, match='failure after OS spawn'):
            Engine._launch_detokenizer_subprocesses(None, None, None, processes=ledger)
        assert ledger == [child]
        # A supplied ledger belongs to the caller: it must first drain other
        # native resources before terminating these already-started children.
        assert child.pid is not None and child.is_alive()
        Engine._terminate_owned_processes(ledger)
        assert not child.is_alive()
    finally:
        if child.is_alive():
            child.kill()
        if child.pid is not None:
            child.join(timeout=10)
