"""A background shell's exit is not its service's physical exit."""
import json
import os
from pathlib import Path
import shlex
import signal
import sys
import time
import uuid

import pytest

from omni_flow.ci.executor import LocalExecutor, NodeBinding


def delayed_service(tmp_path):
    executor = LocalExecutor()
    node = NodeBinding('service', '127.0.0.1', str(tmp_path), transport='local')
    ready, finished = tmp_path / 'ready', tmp_path / 'finished'
    code = f'''import os,signal,sys,time
from pathlib import Path
def close(*_):
    time.sleep(.7)
    Path({str(finished)!r}).write_text('physical cleanup complete')
    sys.exit(0)
signal.signal(signal.SIGTERM, close)
Path({str(ready)!r}).write_text(str(os.getpid()))
while True: time.sleep(1)
'''
    command = f'{shlex.quote(sys.executable)} -c {shlex.quote(code)} & wait'
    result = executor.run(command, node=node, background=True,
        env={'OMNI_CI_RUN_ID': 'group-drain-' + uuid.uuid4().hex,
             'OMNI_CI_ARTIFACT_DIR': str(tmp_path)})
    ownership = json.loads(result.stdout)
    deadline = time.monotonic() + 10
    while not ready.exists():
        assert time.monotonic() < deadline, Path(ownership['log_path']).read_text()
        time.sleep(.01)
    assert int(ready.read_text()) != ownership['pid']
    return executor, node, ownership, finished


def reap(executor, ownership):
    try:
        os.killpg(ownership['pgid'], signal.SIGKILL)
    except ProcessLookupError:
        pass
    process = executor._background_processes.pop(ownership['pid'], None)
    if process is not None:
        process.wait(timeout=5)


def test_background_waits_for_delayed_child_after_shell_exits(tmp_path):
    executor, node, ownership, finished = delayed_service(tmp_path)
    try:
        result = executor.terminate_background(node=node, ownership=ownership)
        assert result.succeeded, result.stderr
        assert finished.exists(), 'shell exit was mistaken for service physical completion'
    finally:
        reap(executor, ownership)


def test_background_waits_for_original_group_when_leader_already_exited(tmp_path):
    executor, node, ownership, finished = delayed_service(tmp_path)
    try:
        os.kill(ownership['pid'], signal.SIGTERM)
        executor._background_processes[ownership['pid']].wait(timeout=5)
        result = executor.terminate_background(node=node, ownership=ownership)
        assert result.succeeded, result.stderr
        assert finished.exists(), 'live original child was abandoned with its dead shell'
    finally:
        reap(executor, ownership)


def test_background_rejects_foreign_run_without_signalling_child(tmp_path):
    executor, node, ownership, finished = delayed_service(tmp_path)
    try:
        wrong = dict(ownership, run_id='foreign-run')
        result = executor.terminate_background(node=node, ownership=wrong)
        assert not result.succeeded
        assert not finished.exists()
        assert executor._background_processes[ownership['pid']].poll() is None
    finally:
        reap(executor, ownership)


def test_background_rejects_another_owner_of_same_run(tmp_path):
    executor, node, ownership, finished = delayed_service(tmp_path)
    try:
        wrong = dict(ownership, owner_token='0' * 32)
        result = executor.terminate_background(node=node, ownership=wrong)
        assert not result.succeeded
        assert executor._background_processes[ownership['pid']].poll() is None
        assert not finished.exists()
    finally:
        reap(executor, ownership)


def test_background_interrupt_protocol_is_explicit_and_waits_for_cleanup(tmp_path):
    executor = LocalExecutor()
    node = NodeBinding('service', '127.0.0.1', str(tmp_path), transport='local')
    ready, finished = tmp_path / 'ready', tmp_path / 'finished'
    code = f'''import os,signal,sys,time
from pathlib import Path
def close(*_):
    time.sleep(.6)
    Path({str(finished)!r}).write_text('closed')
    sys.exit(0)
signal.signal(signal.SIGINT, close)
signal.signal(signal.SIGTERM, signal.SIG_IGN)
Path({str(ready)!r}).touch()
while True: time.sleep(1)
'''
    result = executor.run(f'{shlex.quote(sys.executable)} -c {shlex.quote(code)} & wait',
        node=node, background=True, env={'OMNI_CI_RUN_ID':'interrupt-'+uuid.uuid4().hex,
                                       'OMNI_CI_ARTIFACT_DIR':str(tmp_path)})
    ownership = json.loads(result.stdout)
    try:
        deadline = time.monotonic()+10
        while not ready.exists():
            assert time.monotonic()<deadline
            time.sleep(.01)
        stopped = executor.terminate_background(node=node, ownership=ownership, signal_name='INT')
        assert stopped.succeeded, stopped.stderr
        assert finished.exists()
        assert json.loads(stopped.stdout)['escalated'] is False
        assert json.loads(stopped.stdout)['signal'] == 'INT'
    finally:
        reap(executor, ownership)


def test_lifecycle_retains_unconfirmed_background_ownership_for_retry(tmp_path):
    from omni_flow.ci.artifacts import ArtifactStore
    from omni_flow.ci.context import RunContext
    from omni_flow.ci.lifecycle import DeploymentLifecycle
    from omni_flow.ci.manifest import Manifest
    from omni_flow.ci.planner import build_execution_plan
    executor, node, ownership, finished = delayed_service(tmp_path)
    manifest = Manifest.model_validate({'name':'drain-owner','deployments':{'local':{'nodes':[
        {'id':'service','start':'unused','background':True}]}},'suites':[
        {'id':'suite','trigger':'pr','deployment':'local','level':'smoke','runs':[{'id':'r','command':'true'}]}]})
    plan = build_execution_plan(manifest,'smoke').suites[0]
    lifecycle = DeploymentLifecycle(plan,executor,{'service':node},
        ArtifactStore(RunContext('retained',tmp_path/'artifacts','drain-owner','default','smoke')))
    original = executor.terminate_background
    lifecycle.state.started_nodes = ['service']
    lifecycle.state.background_processes = {'service':ownership}
    executor.terminate_background = lambda **kw: original(**dict(kw,ownership=dict(ownership,owner_token='0'*32)))
    try:
        with pytest.raises(RuntimeError, match='failed to terminate'):
            lifecycle.stop()
        assert lifecycle.state.started_nodes == ['service']
        assert lifecycle.state.background_processes == {'service':ownership}
        persisted = json.loads((lifecycle.store.run_root/'deployments/suite/deployment.json').read_text())
        assert persisted['background_processes']['service'] == ownership
        executor.terminate_background = original
        lifecycle.stop()
        assert finished.exists()
        assert lifecycle.state.started_nodes == [] and not lifecycle.state.background_processes
    finally:
        reap(executor,ownership)


def test_ssh_background_records_actual_session_when_setsid_forks(tmp_path):
    import subprocess
    from omni_flow.ci.executor import _remote_script
    node = NodeBinding('service', 'localhost', str(tmp_path), transport='ssh')
    ready = tmp_path / 'remote-ready'
    code = f"import os,time;from pathlib import Path;Path({str(ready)!r}).write_text(str(os.getpid()));time.sleep(30)"
    script = _remote_script(f'{shlex.quote(sys.executable)} -c {shlex.quote(code)}',
        {'OMNI_CI_RUN_ID':'session-'+uuid.uuid4().hex,'OMNI_CI_ARTIFACT_DIR':str(tmp_path)},
        str(tmp_path),True,node)
    # Job control makes the setsid utility a process-group leader, forcing it
    # to fork. Its parent's $! is therefore not the new session's identity.
    result = subprocess.run(['/bin/bash','--noprofile','--norc','-c','set -m; '+script],
                            capture_output=True,text=True,timeout=10,start_new_session=True)
    ownership = json.loads(result.stdout)
    try:
        deadline = time.monotonic()+10
        while not ready.exists():
            assert time.monotonic()<deadline,result.stderr
            time.sleep(.01)
        child = int(ready.read_text())
        assert ownership['pid'] == child, 'setsid parent was mistaken for the actual session owner'
        assert os.getsid(child) == os.getpgid(child) == child
    finally:
        if ready.exists():
            try:os.killpg(int(ready.read_text()),signal.SIGKILL)
            except ProcessLookupError:pass


def test_background_reports_kill_escalation_for_noncooperative_owned_child(tmp_path):
    executor = LocalExecutor()
    node = NodeBinding('service', '127.0.0.1', str(tmp_path), transport='local')
    ready = tmp_path / 'ready'
    code = f"import signal,time;from pathlib import Path;signal.signal(signal.SIGTERM,signal.SIG_IGN);Path({str(ready)!r}).touch();time.sleep(60)"
    result = executor.run(f'{shlex.quote(sys.executable)} -c {shlex.quote(code)} & wait',
        node=node, background=True, env={'OMNI_CI_RUN_ID':'escalation-'+uuid.uuid4().hex,
                                       'OMNI_CI_ARTIFACT_DIR':str(tmp_path)})
    ownership = json.loads(result.stdout)
    try:
        deadline = time.monotonic() + 10
        while not ready.exists():
            assert time.monotonic() < deadline
            time.sleep(.01)
        stopped = executor.terminate_background(node=node, ownership=ownership, grace_s=.2)
        assert stopped.succeeded, stopped.stderr
        assert json.loads(stopped.stdout)['escalated'] is True
        assert ownership['pid'] not in executor._background_processes
    finally:
        reap(executor, ownership)
