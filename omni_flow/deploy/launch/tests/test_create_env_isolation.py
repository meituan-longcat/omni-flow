"""Explicit Python isolation survives the real shared startup shell."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


def test_create_env_preserves_the_default_activated_environment(tmp_path):
    root = Path(__file__).resolve().parents[4]
    selected = tmp_path / 'active'
    subprocess.run([sys.executable, '-m', 'venv', '--without-pip', str(selected)],
                   check=True, timeout=30)
    env = dict(os.environ, PATH=str(selected / 'bin') + os.pathsep + os.environ['PATH'],
               PYTHONNOUSERSITE='1', PYTHONHOME='/invalid/inherited/prefix',
               PYTHONEXECUTABLE=sys.executable, __PYVENV_LAUNCHER__=sys.executable)
    env.pop('OMNI_FLOW_PYTHON_BIN', None)
    env.pop('OMNI_FLOW_V2_NATIVE_PYTHONPATH', None)
    command = '''source omni_flow/deploy/create_env.sh >/dev/null
"$PYTHON" -c 'import sys; print(sys.prefix)'
'''
    result = subprocess.run(['bash', '-e', '-c', command], cwd=root, env=env,
                            capture_output=True, text=True, check=True, timeout=30)
    assert result.stdout.strip() == str(selected)


@pytest.mark.parametrize('flag, expected', [(None, False), ('1', True), ('0', False)])
def test_create_env_respects_interpreter_user_site_policy(flag, expected):
    root = Path(__file__).resolve().parents[4]
    env = dict(os.environ, OMNI_FLOW_PYTHON_BIN=sys.executable,
               OMNI_FLOW_LLM_ENGINE='sglang', PYTHONPATH='')
    env.pop('OMNI_FLOW_V2_NATIVE_PYTHONPATH', None)
    env.pop('PYTHONNOUSERSITE', None)
    if flag is not None:
        env['PYTHONNOUSERSITE'] = flag
    command = '''source omni_flow/deploy/create_env.sh >/dev/null
"$PYTHON" -S -c 'import json,os,site,sys; print(json.dumps({"isolated":bool(sys.flags.no_user_site),"path":os.environ["PYTHONPATH"].split(":"),"user":site.getusersitepackages()}))'
'''
    process = subprocess.run(['bash', '-e', '-c', command], cwd=root, env=env,
                             capture_output=True, text=True, check=True)
    observed = json.loads(process.stdout.strip().splitlines()[-1])
    assert observed['isolated'] is expected
    assert (observed['user'] not in observed['path']) is expected


def test_llm_runtime_paths_isolates_engine_specific_launchers(tmp_path):
    root = Path(__file__).resolve().parents[4]
    native_dir = tmp_path / 'native'
    native_dir.mkdir()
    probe_cmd = (
        '_PROJ_ROOT="$PWD"; '
        'source omni_flow/deploy/llm_runtime_paths.sh && '
        'python3 -c \'import json, os; print(json.dumps({'
        '"llm_python": os.environ.get("OMNI_FLOW_LLM_PYTHON", ""), '
        '"llm_pythonpath": os.environ.get("OMNI_FLOW_LLM_PYTHONPATH", ""), '
        '"ts_src": os.environ.get("TOKENSPEED_SOURCE_DIR", "")'
        '}))\''
    )

    base_env = dict(
        os.environ,
        OMNI_FLOW_LLM_PYTHON='/opt/sglang/bin/omni-llm-python',
        OMNI_FLOW_SGLANG_LAUNCHER='/opt/sglang/bin/omni-llm-python',
        OMNI_FLOW_V2_NATIVE_PYTHONPATH=str(native_dir),
    )
    base_env.pop('OMNI_FLOW_LLM_PYTHONPATH', None)
    base_env.pop('OMNI_FLOW_SGLANG_PYTHONPATH', None)
    base_env.pop('OMNI_FLOW_TOKENSPEED_LAUNCHER', None)
    base_env.pop('OMNI_FLOW_TOKENSPEED_PYTHON', None)
    base_env.pop('OMNI_FLOW_TOKENSPEED_PYTHONPATH', None)
    base_env.pop('TOKENSPEED_SOURCE_DIR', None)

    sglang_env = dict(
        base_env,
        OMNI_FLOW_LLM_ENGINE='sglang',
        OMNI_FLOW_LLM_PYTHON='/opt/other/bin/launcher',
        OMNI_FLOW_LLM_PYTHONPATH='/stale/other/python',
    )
    sglang_proc = subprocess.run(
        ['bash', '-e', '-c', probe_cmd],
        cwd=root,
        env=sglang_env,
        capture_output=True,
        text=True,
        check=True,
    )
    sglang_observed = json.loads(sglang_proc.stdout.strip())
    assert sglang_observed['llm_python'] == '/opt/sglang/bin/omni-llm-python'
    assert sglang_observed['llm_pythonpath'] == ''

    if (root / 'omni_flow/compute_flow/llm/backends/tokenspeed').is_dir():
        ts_switch_env = dict(
            base_env,
            OMNI_FLOW_LLM_ENGINE='tokenspeed',
            OMNI_FLOW_TOKENSPEED_LAUNCHER='/opt/ts/bin/omni-tokenspeed-python',
            OMNI_FLOW_TOKENSPEED_PYTHON='/opt/ts/bin/python',
        )
        ts_proc = subprocess.run(
            ['bash', '-e', '-c', probe_cmd],
            cwd=root,
            env=ts_switch_env,
            capture_output=True,
            text=True,
            check=True,
        )
        ts_observed = json.loads(ts_proc.stdout.strip())
        assert ts_observed['llm_python'] == '/opt/ts/bin/omni-tokenspeed-python'
        assert str(native_dir) in ts_observed['llm_pythonpath'].split(':')
        assert str(root / 'sglang/python') not in ts_observed['llm_pythonpath'].split(':')
        assert ts_observed['ts_src'] == str(root / 'tokenspeed')

        ts_docker_env = dict(
            base_env,
            OMNI_FLOW_LLM_ENGINE='tokenspeed',
            OMNI_FLOW_LLM_PYTHON='/usr/local/bin/omni-tokenspeed-python',
            OMNI_FLOW_TOKENSPEED_PYTHON='/opt/ts/bin/python',
            OMNI_FLOW_LLM_PYTHONPATH='/custom/ts/python',
        )
        docker_proc = subprocess.run(
            ['bash', '-e', '-c', probe_cmd],
            cwd=root,
            env=ts_docker_env,
            capture_output=True,
            text=True,
            check=True,
        )
        docker_observed = json.loads(docker_proc.stdout.strip())
        assert docker_observed['llm_python'] == '/usr/local/bin/omni-tokenspeed-python'
        assert docker_observed['llm_pythonpath'] == '/custom/ts/python'
