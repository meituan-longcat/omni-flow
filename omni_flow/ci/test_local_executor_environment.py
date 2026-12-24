"""CI local commands preserve declared environment even beneath an SSH driver."""
import json
from pathlib import Path

import pytest

from omni_flow.ci.executor import LocalExecutor, NodeBinding, _inherited_ssh_runtime_environment


@pytest.mark.parametrize('background', [False, True])
@pytest.mark.parametrize('shell_level', ['0', '1', '2'])
def test_local_shell_does_not_read_startup_files(tmp_path, background, shell_level):
    startup = tmp_path / 'unexpected-startup.sh'
    marker = tmp_path / 'startup-was-read'
    startup.write_text('export PYTHONPATH=unexpected-startup\n: > "' + str(marker) + '"\n')
    executor = LocalExecutor()
    expected = '/isolated/candidate:/isolated/native'
    env = {
        'SHLVL': shell_level,
        'SSH_CLIENT': '127.0.0.1 12345 22',
        'SSH_CONNECTION': '127.0.0.1 12345 127.0.0.1 22',
        'BASH_ENV': str(startup),
        'PYTHONPATH': expected,
        'OMNI_CI_RUN_ID': 'environment-contract',
        'OMNI_CI_ARTIFACT_DIR': str(tmp_path),
    }
    result = executor.run('printf "%s" "$PYTHONPATH"',
        node=NodeBinding('service', transport='local'), env=env,
        cwd=tmp_path, background=background)
    assert result.succeeded
    if background:
        owner = json.loads(result.stdout)
        child = executor._background_processes[owner['pid']]
        assert child.wait(timeout=10) == 0
        output = Path(owner['log_path']).read_text()
    else:
        output = result.stdout
    assert output == expected
    assert not marker.exists()
    # The caller's explicit declaration remains immutable.
    assert env['BASH_ENV'] == str(startup)


def test_ssh_inherited_runtime_environment_forwards_python_and_native_overlay(monkeypatch):
    monkeypatch.setenv('OMNI_FLOW_PYTHON_BIN', '/venv/bin/python')
    monkeypatch.setenv('OMNI_FLOW_V2_DAEMON', '/overlay/bin/omni-data-flow-v2')
    monkeypatch.setenv('OMNI_FLOW_V2_NATIVE_PYTHONPATH', '/overlay/site')
    monkeypatch.setenv('CXX', '/venv/bin/x86_64-conda-linux-gnu-c++')
    monkeypatch.setenv('CUDAHOSTCXX', '/venv/bin/x86_64-conda-linux-gnu-c++')
    monkeypatch.setenv('UNRELATED_LOCAL_VAR', 'do-not-leak')
    inherited = _inherited_ssh_runtime_environment()
    assert inherited['OMNI_FLOW_PYTHON_BIN'] == '/venv/bin/python'
    assert inherited['OMNI_FLOW_V2_DAEMON'] == '/overlay/bin/omni-data-flow-v2'
    assert inherited['OMNI_FLOW_V2_NATIVE_PYTHONPATH'] == '/overlay/site'
    assert inherited['CXX'] == '/venv/bin/x86_64-conda-linux-gnu-c++'
    assert inherited['CUDAHOSTCXX'] == '/venv/bin/x86_64-conda-linux-gnu-c++'
    assert 'UNRELATED_LOCAL_VAR' not in inherited
