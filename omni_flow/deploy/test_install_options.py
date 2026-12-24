"""Exercise installer dispatch with fake packages; never download dependencies."""

import os
from pathlib import Path
import shutil
import subprocess


ROOT = Path(__file__).resolve().parents[2]


def make_project(tmp_path):
    root = tmp_path / 'project with spaces'
    docker = root / 'docker'
    docker.mkdir(parents=True)
    shutil.copyfile(ROOT / 'docker/install.sh', docker / 'install.sh')
    for source in (ROOT / 'docker').glob('*build*.sh'):
        shutil.copyfile(source, docker / source.name)
    commands = tmp_path / 'commands'
    commands.mkdir()
    cargo = commands / 'cargo'
    cargo.write_text('#!/bin/bash\n'
                     'if [[ "$1" == build ]]; then\n'
                     'mkdir -p "$CARGO_TARGET_DIR/daemon-release"\n'
                     'for binary in omni-data-flow-v2 omni-data-flow-v2-client omni-data-flow-v2-transfer-probe; do\n'
                     'printf "#!/bin/sh\\n" > "$CARGO_TARGET_DIR/daemon-release/$binary"\n'
                     'done\n'
                     'fi\n')
    cargo.chmod(0o755)
    (docker / 'install_redis.sh').write_text('exit 0\n')
    (docker / 'native_env.sh').write_text('# mocked native runtime\n')
    (docker / 'install_mooncake.sh').write_text('exit 0\n')
    (docker / 'install_client_binaries.sh').write_text('exit 0\n')
    python = tmp_path / 'selected-python'
    python.write_text('#!/bin/bash\nprintf "python:%s\\n" "$*" >> "$TRACE"\n')
    python.chmod(0o755)
    trace = tmp_path / 'trace'
    env = dict(os.environ, PYTHON=str(python), TRACE=str(trace),
               _PROJ_ROOT=str(root), HOME=str(tmp_path / 'home'),
               PATH=f"{commands}:{os.environ['PATH']}",
               OMNI_FLOW_RUST_CACHE_DIR=str(tmp_path / 'rust-cache'),
               OMNI_FLOW_NATIVE_BIN_DIR=str(tmp_path / 'native-bin'),
               OMNI_FLOW_INSTALL_TRITON='0')
    env.pop('OMNI_FLOW_INSTALL_ALL_EXAMPLES', None)
    for name in ('zeta', 'alpha'):
        directory = root / 'omni_flow/examples' / name
        directory.mkdir(parents=True)
        (directory / 'install.sh').write_text(
            'set -eu\n'
            'test "$PYTHON" = "$OMNI_CI_PYTHON"\n'
            'test "$PYTHON" = "$OMNI_FLOW_PYTHON_BIN"\n'
            'printf "example:%s\\n" "${PWD##*/}" >> "$TRACE"\n'
        )
    return root, trace, env


def run(root, env, *args):
    return subprocess.run(['bash', str(root / 'docker/install.sh'), *args],
                          cwd=root.parent, env=env, text=True, capture_output=True)


def test_list_has_no_install_side_effects(tmp_path):
    root, trace, env = make_project(tmp_path)
    result = run(root, env, '--list-examples')
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        'omni_flow/examples/alpha/install.sh',
        'omni_flow/examples/zeta/install.sh',
    ]
    assert not trace.exists()


def test_all_examples_runs_in_own_directory_and_checks_environment(tmp_path):
    root, trace, env = make_project(tmp_path)
    result = run(root, env)
    assert result.returncode == 0, result.stderr
    lines = trace.read_text().splitlines()
    for binary in ('omni-data-flow-v2', 'omni-data-flow-v2-client',
                   'omni-data-flow-v2-transfer-probe'):
        installed = Path(env['OMNI_FLOW_NATIVE_BIN_DIR']) / binary
        assert installed.read_text() == '#!/bin/sh\n'
        assert os.access(installed, os.X_OK)
    assert [line for line in lines if line.startswith('example:')] == [
        'example:alpha', 'example:zeta',
    ]
    assert lines.index(f'python:{root}/docker/check_dependencies.py') > lines.index('example:zeta')


def test_examples_can_be_disabled_by_flag_or_environment(tmp_path):
    root, trace, env = make_project(tmp_path)
    assert run(root, env, '--no-examples').returncode == 0
    lines = trace.read_text()
    assert 'example:' not in lines
    assert f'--manifest-path {root}/omni_flow/control_flow/Cargo.toml' in lines
    assert 'omni_flow/control_flow/native/Cargo.toml' not in lines
    assert f'--manifest-path {root}/omni_flow/compute_flow/entry/preprocess/native/Cargo.toml' in lines
    assert 'import omni_flow_preprocess_rust' in lines
    env['OMNI_FLOW_INSTALL_ALL_EXAMPLES'] = '0'
    assert run(root, env).returncode == 0
    assert 'example:' not in trace.read_text()
    env['OMNI_FLOW_INSTALL_ALL_EXAMPLES'] = '1'
    assert run(root, env, '--no-examples').returncode == 0
    assert 'example:' not in trace.read_text()


def test_failed_example_stops_with_its_name_and_status(tmp_path):
    root, trace, env = make_project(tmp_path)
    (root / 'omni_flow/examples/alpha/install.sh').write_text(
        'set -e\nfalse\necho unreachable >> "$TRACE"\n'
    )
    result = run(root, env)
    assert result.returncode == 1
    assert 'Example alpha failed (exit 1)' in result.stderr
    assert 'example:zeta' not in trace.read_text()
    assert 'unreachable' not in trace.read_text()


def test_invalid_argument_fails_before_install(tmp_path):
    root, trace, env = make_project(tmp_path)
    result = run(root, env, '--unknown')
    assert result.returncode == 2
    assert not trace.exists()
