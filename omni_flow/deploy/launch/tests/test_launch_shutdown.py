"""Launch must retain MM/placement ownership until physical Role exit."""
import importlib
from types import SimpleNamespace

import pytest


launch = importlib.import_module('omni_flow.deploy.launch.launch')


def setup_cleanup(monkeypatch, *, failed_fence=None, failed_mm_close=False):
    events = []
    role = SimpleNamespace(_actor_id=SimpleNamespace(hex=lambda: 'role'))
    replacement = SimpleNamespace(_actor_id=SimpleNamespace(hex=lambda: 'replacement'))
    mm = SimpleNamespace(_actor_id=SimpleNamespace(hex=lambda: 'mm'))

    def close_mm():
        events.append('close_mm')
        if failed_mm_close:
            raise TimeoutError('close RPC uncertain')
        return object()

    mm.shutdown = close_mm

    def stop_monitor(**kwargs):
        assert kwargs == dict(timeout=35.0)
        events.append('stop_monitor')
        return True

    monitor = SimpleNamespace(stop=stop_monitor, _role_actors=[replacement],
        _attempt_actors=[replacement], _mm_actors=[mm], _attempt_mm_actors=[mm])
    result = dict(roles={'compute': dict(actors=[role])}, starting_roles=[role], monitors=[monitor],
        mm_actors=[mm], placement_groups=['placement'])

    def fence(actors):
        ids = [actor._actor_id.hex() for actor in actors]
        events.append(('physical_exit', ids))
        if failed_fence in ids:
            raise TimeoutError(f'{failed_fence} physical exit uncertain')

    monkeypatch.setattr(launch, 'terminate_actors', fence)
    return result, events


def test_shutdown_drains_all_current_and_replacement_roles_before_mm(monkeypatch):
    result, events = setup_cleanup(monkeypatch)
    launch.shutdown_launch_result(result)
    assert events == ['stop_monitor', ('physical_exit', ['role', 'replacement']),
        ('physical_exit', ['mm'])]
    assert result['placement_groups'] == []


@pytest.mark.parametrize('member', ['role', 'replacement', 'mm'])
def test_unknown_physical_exit_retains_dependent_resources(monkeypatch, member):
    result, events = setup_cleanup(monkeypatch, failed_fence=member)
    with pytest.raises(TimeoutError, match='physical exit uncertain'):
        launch.shutdown_launch_result(result)
    assert result['placement_groups'] == ['placement']
    assert 'close_mm' not in events


def test_mm_python_signal_wait_is_not_called_before_native_capture(monkeypatch):
    result, events = setup_cleanup(monkeypatch, failed_mm_close=True)
    launch.shutdown_launch_result(result)
    assert events == ['stop_monitor', ('physical_exit', ['role', 'replacement']),
        ('physical_exit', ['mm'])]
    assert result['placement_groups'] == []


@pytest.mark.parametrize('raises', [False, True])
def test_unstopped_monitor_retains_all_resources_and_stops_other_monitors(monkeypatch, raises):
    result, events = setup_cleanup(monkeypatch)

    def unfinished(**kwargs):
        events.append('unfinished_monitor')
        if raises:
            raise TimeoutError('restart still active')
        return False

    result['monitors'].insert(0, SimpleNamespace(stop=unfinished))
    with pytest.raises(RuntimeError, match='monitor shutdown was not confirmed'):
        launch.shutdown_launch_result(result)
    assert events == ['unfinished_monitor', 'stop_monitor']


def test_cli_serve_handles_sigint_when_inherited_as_sig_ign(monkeypatch):
    import os
    import signal
    from contextlib import nullcontext
    from click.testing import CliRunner

    cli_mod = importlib.import_module('omni_flow.deploy.launch.cli')
    log_relay_mod = importlib.import_module('omni_flow.deploy.launch.log_relay')
    events = []

    def fake_launch(*args, **kwargs):
        events.append('launch')
        return {'marker': 'ok'}

    def fake_shutdown(result):
        events.append(('shutdown', result))

    def trigger_sigint(_seconds):
        os.kill(os.getpid(), signal.SIGINT)

    monkeypatch.setattr(launch, 'launch', fake_launch)
    monkeypatch.setattr(launch, 'shutdown_launch_result', fake_shutdown)
    monkeypatch.setattr(log_relay_mod, 'AsyncLogRelay', lambda: nullcontext())
    monkeypatch.setattr(cli_mod.time, 'sleep', trigger_sigint)

    previous_sigint = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        runner = CliRunner()
        res = runner.invoke(
            cli_mod.cli,
            [
                'serve',
                '--graph-config', 'g.py',
                '--resource-config', 'r.yaml',
                '--no-daemon',
            ],
        )
        assert res.exit_code == 0, res.output
        assert events == ['launch', ('shutdown', {'marker': 'ok'})]
        assert signal.getsignal(signal.SIGINT) == signal.SIG_IGN
    finally:
        signal.signal(signal.SIGINT, previous_sigint)


def test_shutdown_releases_cluster_scheduler_gang_allocations_with_live_leader(monkeypatch):
    result, events = setup_cleanup(monkeypatch)
    released = []

    class _FakeScheduler:
        def current_leader(self):
            return {'leader_id': 'worker39', 'epoch': 9}

        def release_gang_allocation(self, leader_id, epoch, alloc_id):
            released.append((leader_id, epoch, alloc_id))

    result['cluster_scheduler'] = _FakeScheduler()
    result['cluster_leader_id'] = 'worker17'
    result['cluster_leader_epoch'] = 1
    result['gang_allocations'] = ['pg_prefill_0', 'pg_decode_0']
    result['conversion_executors'] = [SimpleNamespace(stop=lambda timeout=None: events.append(('stop_executor', timeout)))]

    launch.shutdown_launch_result(result)
    assert ('stop_executor', 15.0) in events
    assert released == [
        ('worker39', 9, 'pg_prefill_0'),
        ('worker39', 9, 'pg_decode_0'),
    ]
    assert result['gang_allocations'] == []
