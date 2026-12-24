"""Unexpanded optional counts must never reach native thread runtimes as empty strings."""
import pytest
from omni_flow.deploy.launch.worker import _inject_auto_cpu_affinity_env

THREADS = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')

@pytest.fixture(autouse=True)
def clear_driver_openmp(monkeypatch):
    for name in (*THREADS, 'OMP_WAIT_POLICY'):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize('plan', [None, {}, {'affinity': ''}, {'affinity': '0-3', 'physical_cores': 2, 'set_omp_num_threads': False}])
def test_optional_empty_counts_are_omitted_without_automatic_thread_count(plan):
    env = dict(zip(THREADS, ['', ' ', None, '']))
    env['BUSINESS_EMPTY_VALUE'] = ''
    _inject_auto_cpu_affinity_env(env, plan, component='test')
    assert all(name not in env for name in THREADS)
    assert env['BUSINESS_EMPTY_VALUE'] == ''


def test_auto_counts_and_explicit_counts_keep_precedence():
    env = {'OMP_NUM_THREADS': '', 'MKL_NUM_THREADS': '7', 'OPENBLAS_NUM_THREADS': '1'}
    _inject_auto_cpu_affinity_env(env, {'affinity': '0-3', 'physical_cores': 2}, component='test')
    assert [env.get(name) for name in THREADS] == ['2', '7', '1', None]


def test_explicit_counts_without_auto_affinity_are_unchanged():
    env = dict.fromkeys(THREADS, '3')
    _inject_auto_cpu_affinity_env(env, None, component='test')
    assert env == {**dict.fromkeys(THREADS, '3'), 'OMP_WAIT_POLICY': 'PASSIVE'}

@pytest.mark.parametrize('plan', [None, {'affinity': '0-3', 'physical_cores': 2}])
def test_driver_openmp_overrides_role_and_auto_plan(monkeypatch, plan):
    monkeypatch.setenv('OMP_NUM_THREADS', '6')
    monkeypatch.setenv('OMP_WAIT_POLICY', 'ACTIVE')
    env = {'OMP_NUM_THREADS': '8', 'OMP_WAIT_POLICY': 'PASSIVE'}
    _inject_auto_cpu_affinity_env(env, plan, component='test')
    assert env['OMP_NUM_THREADS'] == '6'
    assert env['OMP_WAIT_POLICY'] == 'ACTIVE'
    assert all(name not in env for name in THREADS[1:])


@pytest.mark.parametrize('configured,expected', [('', 'PASSIVE'), ('ACTIVE', 'ACTIVE')])
def test_blank_driver_wait_policy_allows_role_or_default(monkeypatch, configured, expected):
    monkeypatch.setenv('OMP_WAIT_POLICY', ' ')
    env = {'OMP_WAIT_POLICY': configured}
    _inject_auto_cpu_affinity_env(env, None, component='test')
    assert env['OMP_WAIT_POLICY'] == expected


def test_ray_bootstrap_does_not_replay_ssh_shell_profiles(monkeypatch):
    import os
    from omni_flow.deploy.launch.ray_env_guard import ray_env_guard
    from omni_flow.deploy.launch.worker import _safe_driver_env

    monkeypatch.setenv('OMNI_FLOW_RAY_ENV_GUARD', '1')
    for key in ('SSH_CLIENT', 'SSH2_CLIENT'):
        monkeypatch.setenv(key, 'test-client')
    with ray_env_guard():
        assert 'SSH_CLIENT' not in os.environ and 'SSH2_CLIENT' not in os.environ
    assert os.environ['SSH_CLIENT'] == os.environ['SSH2_CLIENT'] == 'test-client'
    inherited = _safe_driver_env()
    assert 'SSH_CLIENT' not in inherited and 'SSH2_CLIENT' not in inherited

@pytest.mark.parametrize('physical_cores', [1, 6, 12])
def test_openmp_uses_allocated_physical_cores(physical_cores):
    env = {}
    mask = f'0-{2 * physical_cores - 1}'
    _inject_auto_cpu_affinity_env(
        env, {'affinity': mask, 'physical_cores': physical_cores}, component='test',
    )
    assert env['OMP_NUM_THREADS'] == str(physical_cores)

@pytest.mark.parametrize('name', THREADS[1:])
def test_explicit_library_count_overrides_only_its_own_value(monkeypatch, name):
    monkeypatch.setenv(name, '3')
    env = {name: '7'}
    _inject_auto_cpu_affinity_env(
        env, {'affinity': '0-11', 'physical_cores': 6}, component='test',
    )
    assert {key: env[key] for key in THREADS if key in env} == {
        'OMP_NUM_THREADS': '6',
        name: '3',
    }
