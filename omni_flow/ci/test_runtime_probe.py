import os
from pathlib import Path
import subprocess
import time

import pytest

from omni_flow.ci.runtime_probe import isolated_json_probe, ProbeBootstrapError


def _probe_module(tmp_path, monkeypatch, body):
    (tmp_path/'probe_fixture.py').write_text(body)
    monkeypatch.setenv('PYTHONPATH', str(tmp_path) + os.pathsep + os.environ.get('PYTHONPATH', ''))
    return 'probe_fixture:observe'


def test_probe_query_deadline_excludes_slow_sdk_import(tmp_path, monkeypatch):
    binding = _probe_module(tmp_path, monkeypatch, '''import time
time.sleep(.4)
def observe(value):
    return {'value': value}
''')
    start = time.monotonic()
    assert isolated_json_probe(binding, {'value': 'literal $(false)'},
                               timeout_s=.3, startup_timeout_s=5) == {'value': 'literal $(false)'}
    assert time.monotonic() - start > .4


def test_query_timeout_reaps_the_diagnostic_process(tmp_path, monkeypatch):
    binding = _probe_module(tmp_path, monkeypatch, '''import os,time
from pathlib import Path
def observe(pid_path):
    Path(pid_path).write_text(str(os.getpid()))
    time.sleep(10)
''')
    pid_path = tmp_path/'pid'
    with pytest.raises(subprocess.TimeoutExpired):
        isolated_json_probe(binding, dict(pid_path=str(pid_path)), timeout_s=.2)
    assert not Path('/proc', pid_path.read_text()).exists()


def test_bootstrap_failure_does_not_produce_an_observation(tmp_path, monkeypatch):
    binding = _probe_module(tmp_path, monkeypatch, "raise RuntimeError('SDK import failed')\n")
    with pytest.raises(ProbeBootstrapError, match='SDK import failed'):
        isolated_json_probe(binding, {}, timeout_s=.2)


def test_worker_can_import_package_despite_sibling_concurrent_module():
    # Importing the real package loads concurrent.futures through evaluators.
    # A direct file worker without -P instead imports ci/concurrent.py.
    result = isolated_json_probe('omni_flow.ci.pd.readiness:inspect_owned_actor_states',
        dict(rows=[], groups=['owned']), timeout_s=5)
    assert result == dict(actors=[], fatal=[], ready=False)


def test_bootstrap_timeout_is_independently_bounded(tmp_path, monkeypatch):
    binding = _probe_module(tmp_path, monkeypatch, 'import time\ntime.sleep(10)\n')
    with pytest.raises(subprocess.TimeoutExpired) as caught:
        isolated_json_probe(binding, {}, timeout_s=1, startup_timeout_s=.2)
    assert caught.value.timeout == .2
