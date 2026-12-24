"""Execute the actual wrapper while replacing deployment side effects."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


@pytest.mark.parametrize(('override', 'args', 'expected'), [
    (None, [], None),
    ('environment config.yaml', [], 'environment config.yaml'),
    ('environment.yaml', ['-c', 'short config.yaml'], 'short config.yaml'),
    ('environment.yaml', ['--config-path', 'first.yaml', '-c', 'second.yaml',
                           '--config-path', 'final config.yaml'], 'final config.yaml'),
    (None, ['--config-path', 'first.yaml', '-c', 'last.yaml'], 'last.yaml'),
    (None, ['--redis-password', '-c', '--foreground', '--redis-bootstrap'], None),
    (None, ['--redis-password', '--config-path', '-c', 'actual.yaml'], 'actual.yaml'),
])
def test_qwen_preflight_and_launch_use_the_same_last_config_option(tmp_path, override, args, expected):
    root, script, env, log = setup_script(tmp_path)
    if override is not None:
        env['QWEN3_OMNI_CONFIG_PATH'] = override
    result = subprocess.run(['bash', str(script), *args], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    preflight, launch = [json.loads(line) for line in log.read_text().splitlines()]
    selected = expected or str(script.with_name('config.yaml'))
    assert preflight == ['preflight', '-m', 'omni_flow.deploy.realtime_media.startup',
                         '--config-path', selected, '--role', 'entry']
    assert launch[0] == 'launch'
    assert launch[launch.index('--config-path') + 1] == selected
    # Preserve every original argument, quoting and order for the real parser.
    if args:
        assert launch[-len(args):] == args


@pytest.mark.parametrize('args', [[], ['-c', 'selected.yaml']])
def test_failed_native_preflight_never_reaches_model_launch(tmp_path, args):
    root, script, env, log = setup_script(tmp_path)
    env['PREFLIGHT_EXIT'] = '2'
    result = subprocess.run(['bash', str(script), *args], env=env, capture_output=True, text=True)
    assert result.returncode == 2
    assert [json.loads(line)[0] for line in log.read_text().splitlines()] == ['preflight']


def test_missing_config_argument_fails_before_preflight_or_launch(tmp_path):
    root, script, env, log = setup_script(tmp_path)
    result = subprocess.run(['bash', str(script), '-c'], env=env, capture_output=True, text=True)
    assert result.returncode == 2
    assert 'requires a configuration path' in result.stderr
    assert not log.exists()


def setup_script(tmp_path):
    source = Path(__file__).resolve().parents[3] / 'omni_flow/examples/qwen3_omni/start.sh'
    root = tmp_path / 'isolated repository'
    script = root / 'omni_flow/examples/qwen3_omni/start.sh'
    script.parent.mkdir(parents=True)
    shutil.copyfile(source, script)
    deploy = root / 'omni_flow/deploy'
    (deploy / 'launch').mkdir(parents=True)
    log = tmp_path / 'arguments.jsonl'
    fake_python = root / 'fake-python'
    fake_python.write_text(f'#!{sys.executable}\n' + '''
import json,os,sys
with open(os.environ['ARGUMENT_LOG'],'a') as stream:
    stream.write(json.dumps(['preflight',*sys.argv[1:]])+'\\n')
sys.exit(int(os.environ.get('PREFLIGHT_EXIT','0')))
''')
    fake_python.chmod(0o755)
    (deploy / 'create_env.sh').write_text('_omni_flow_engine=sglang\nexport PYTHON="$FAKE_PYTHON"\n')
    (deploy / 'launch/start.sh').write_text('''#!/usr/bin/env bash
"$REAL_PYTHON" - "$@" <<'PY'
import json,os,sys
with open(os.environ['ARGUMENT_LOG'],'a') as stream:
    stream.write(json.dumps(['launch',*sys.argv[1:]])+'\\n')
PY
''')
    env = os.environ.copy()
    env.pop('QWEN3_OMNI_CONFIG_PATH', None)
    env.pop('PREFLIGHT_EXIT', None)
    env.update(FAKE_PYTHON=str(fake_python), REAL_PYTHON=sys.executable,
               ARGUMENT_LOG=str(log), LOG_FILE=str(tmp_path / 'launch.log'),
               OMNI_FLOW_MODEL_HIDDEN_SIZE='2048', OMNI_FLOW_DEEPSTACK_SIZE='6144')
    return root, script, env, log
