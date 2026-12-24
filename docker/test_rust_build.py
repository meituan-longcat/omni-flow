"""Build-policy integration tests; no compiler or Python environment mutation."""
import json
import os
from pathlib import Path
import subprocess

import pytest

DOCKER = Path(__file__).resolve().parent


@pytest.mark.parametrize("mode", ["release", "fast"])
@pytest.mark.parametrize("frontend", ["cargo", "maturin"])
def test_build_policy(tmp_path, mode, frontend):
    capture = tmp_path / "capture.json"
    fake = tmp_path / "cargo"
    fake.write_text("#!/usr/bin/env python3\nimport json, os, sys\n"
                    "open(os.environ['CAPTURE'], 'w').write(json.dumps({"
                    "'argv': sys.argv[1:], 'target': os.environ['CARGO_TARGET_DIR'],"
                    "'jobs': os.environ['CARGO_BUILD_JOBS']}))\n")
    fake.chmod(0o755)
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}",
               PYTHON=str(fake), CAPTURE=str(capture), CARGO_BUILD_JOBS="3",
               CARGO_TARGET_DIR="cache with spaces", OMNI_FLOW_RUST_BUILD_MODE=mode)
    subprocess.run(["bash", str(DOCKER / "rust_build.sh"), frontend,
                    "--locked", "--offline", "--manifest-path", "path with spaces/Cargo.toml"],
                   cwd=tmp_path, env=env, check=True)
    actual = json.loads(capture.read_text())
    assert actual["target"] == str(tmp_path / "cache with spaces")
    assert actual["jobs"] == "3"
    assert actual["argv"][-1] == "path with spaces/Cargo.toml"
    assert "--timings" in actual["argv"]
    assert "--locked" in actual["argv"]
    assert "--offline" in actual["argv"]
    if frontend == "maturin":
        assert actual["argv"][actual["argv"].index("--compatibility") + 1] == "linux"
        assert actual["argv"][actual["argv"].index("--auditwheel") + 1] == "skip"
    if mode == "fast":
        assert "--profile" in actual["argv"]
        assert "fast" in actual["argv"]
        assert "--release" not in actual["argv"]
    else:
        assert "--release" in actual["argv"]
        assert "--config" not in actual["argv"]


def test_persistent_cache_and_failure(tmp_path):
    env = {k: v for k, v in os.environ.items()
           if k not in ("CARGO_TARGET_DIR", "CARGO_BUILD_JOBS", "OMNI_FLOW_RUST_BUILD_MODE")}
    env["OMNI_FLOW_RUST_CACHE_DIR"] = str(tmp_path / "persistent")
    command = ["bash", "-c", 'source "$1"; printf "%s" "$CARGO_TARGET_DIR"',
               "bash", str(DOCKER / "rust_build_env.sh")]
    first = subprocess.check_output(command, env=env, text=True)
    marker = Path(first) / "cached-artifact"
    marker.touch()
    assert subprocess.check_output(command, env=env, text=True) == first
    assert marker.exists()
    fake = tmp_path / "cargo"
    fake.write_text("#!/bin/bash\nexit 19\n")
    fake.chmod(0o755)
    env["PATH"] = f"{tmp_path}:{env['PATH']}"
    assert subprocess.run(["bash", str(DOCKER / "rust_build.sh"), "cargo"], env=env).returncode == 19
    env["OMNI_FLOW_RUST_BUILD_MODE"] = "invalid"
    assert subprocess.run(["bash", str(DOCKER / "rust_build.sh"), "cargo"], env=env).returncode == 2


def test_common_budget_preserves_backend_overrides(tmp_path):
    env = dict(os.environ, OMNI_FLOW_BUILD_JOBS="7", CARGO_BUILD_JOBS="3",
               MAX_JOBS="2", CMAKE_BUILD_PARALLEL_LEVEL="5")
    cmd = ["bash", "-c", 'set -e; source "$1"; printf "%s %s %s %s" "$OMNI_FLOW_BUILD_JOBS" "$CARGO_BUILD_JOBS" "$MAX_JOBS" "$CMAKE_BUILD_PARALLEL_LEVEL"',
           "bash", str(DOCKER / "build_env.sh")]
    assert subprocess.check_output(cmd, env=env, text=True) == "7 3 2 5"
    for name in ("CARGO_BUILD_JOBS", "MAX_JOBS", "CMAKE_BUILD_PARALLEL_LEVEL"):
        env.pop(name)
    assert subprocess.check_output(cmd, env=env, text=True) == "7 7 7 7"
    env["OMNI_FLOW_BUILD_JOBS"] = "0"
    assert subprocess.run(cmd, env=env, capture_output=True).returncode != 0


@pytest.mark.parametrize("group,count", [("control", 1), ("data", 1), ("sdk", 1), ("client", 2), ("compute", 2), ("examples", 13), ("all", 18)])
def test_domain_build_routes_and_stops_on_failure(tmp_path, group, count):
    fake = tmp_path / "cargo"
    fake.write_text("#!/usr/bin/env python3\nimport json, os, sys\n"
                    "with open(os.environ['CAPTURE'], 'a') as f: f.write(json.dumps(sys.argv[1:])+'\\n')\n"
                    "sys.exit(int(os.environ.get('FAIL_BUILD', '0')))\n")
    fake.chmod(0o755)
    capture = tmp_path / "commands"
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}", PYTHON=str(fake),
               CAPTURE=str(capture), CARGO_TARGET_DIR=str(tmp_path / "target"),
               OMNI_FLOW_RUST_BUILD_MODE="fast", OMNI_FLOW_BUILD_JOBS="2")
    cmd = ["bash", str(DOCKER / "build_native.sh"), group, "--offline"]
    subprocess.run(cmd, env=env, check=True)
    calls = [json.loads(line) for line in capture.read_text().splitlines()]
    assert len(calls) == count
    assert all("--locked" in call and "--offline" in call for call in calls)
    assert all("--timings" in call for call in calls)
    manifests = [call[call.index("--manifest-path") + 1] for call in calls]
    if group == "control":
        assert manifests == [str(DOCKER.parent / "omni_flow/control_flow/Cargo.toml")]
    if group in ("all", "examples"):
        assert str(DOCKER.parent / "omni_flow/examples/native_bundle/Cargo.toml") in manifests
        assert str(DOCKER.parent / "omni_flow/control_flow/Cargo.toml") not in manifests
    if group == "sdk":
        assert manifests == [str(DOCKER.parent / "omni_flow/utils/native_sdk/Cargo.toml")]
    if group in ("all", "data"):
        daemon_calls = [call for call in calls if str(DOCKER.parent / "omni_flow/data_flow/Cargo.toml") in call]
        assert len(daemon_calls) == 1
        assert "daemon-fast" in daemon_calls[0]
    if group in ("all", "client"):
        client_calls = [call for call in calls if "omni-benchmark-client" in call]
        assert len(client_calls) == 1 and "omni-framework-benchmark" in client_calls[0]
        assert "fast" in client_calls[0] and "daemon-fast" not in client_calls[0]
        assert str(DOCKER.parent / "omni_flow/utils/client/bindings/Cargo.toml") in manifests
        if group == "client":
            assert str(DOCKER.parent / "omni_flow/utils/native_sdk/Cargo.toml") not in manifests
    capture.unlink()
    env["FAIL_BUILD"] = "19"
    assert subprocess.run(cmd, env=env).returncode == 19
    assert len(capture.read_text().splitlines()) == 1


def test_workspace_inventory_and_profile_contracts():
    import tomllib
    root = DOCKER.parent
    manifest = tomllib.loads((root / "Cargo.toml").read_text())
    members = manifest["workspace"]["members"]
    assert len(members) == len(set(members))
    # Include new/moved first-party crates before staging; exclude vendored trees.
    tracked = subprocess.check_output(["git", "ls-files", "--cached", "--others", "--exclude-standard",
        "--", "omni_flow/**/Cargo.toml", "utils/**/Cargo.toml", "tools/**/Cargo.toml", "benchmark/**/Cargo.toml"], cwd=root, text=True).splitlines()
    actual = {str(Path(path).parent) for path in tracked
              if (root / path).exists() and path != "Cargo.toml"}
    assert actual == set(members)
    for path in members:
        member = tomllib.loads((root / path / "Cargo.toml").read_text())
        assert "workspace" not in member
        assert "profile" not in member
        assert not (root / path / "Cargo.lock").exists()
    assert manifest["profile"]["daemon-release"]["panic"] == "abort"
    assert "panic" not in manifest["profile"]["release"]
    for path in manifest["workspace"]["default-members"]:
        member = tomllib.loads((root / path / "Cargo.toml").read_text())
        pyo3 = member.get("dependencies", {}).get("pyo3", {})
        assert pyo3.get("optional", False) or "extension-module" not in pyo3.get("features", [])


@pytest.mark.parametrize('mode,profile', [('release','release'),('fast','fast'),('dev','debug'),('debug','debug')])
def test_client_install_uses_selected_python_scripts_and_matching_profile(tmp_path, mode, profile):
    fake=tmp_path/'cargo'
    fake.write_text("#!/usr/bin/env python3\nimport json,os,sys\nfrom pathlib import Path\n"
        "args=sys.argv[1:]\n"
        "profile='release' if '--release' in args else args[args.index('--profile')+1] if '--profile' in args else 'debug'\n"
        "target=Path(os.environ['CARGO_TARGET_DIR'])/profile;target.mkdir(parents=True,exist_ok=True)\n"
        "for name in ('omni-benchmark-client','omni-framework-benchmark'):\n"
        " (target/name).write_text('#!/bin/sh\\nexit 0\\n')\n"
        "Path(os.environ['CAPTURE']).write_text(json.dumps({'argv':args,'target':str(target)}))\n")
    fake.chmod(0o755)
    python=tmp_path/'selected-python'
    python.write_text("#!/usr/bin/env python3\nimport os,sys\n"
        "assert sys.argv[1:]==['-c','import sysconfig; print(sysconfig.get_path(\"scripts\"))']\n"
        "print(os.environ['TEST_SCRIPTS'])\n")
    python.chmod(0o755)
    scripts=tmp_path/'selected environment'/'bin'
    capture=tmp_path/'capture.json'
    env=dict(os.environ,PATH=f'{tmp_path}:{os.environ["PATH"]}',PYTHON=str(python),
        CAPTURE=str(capture),TEST_SCRIPTS=str(scripts),CARGO_TARGET_DIR=str(tmp_path/'unused target'),
        OMNI_FLOW_CLIENT_TARGET_DIR=str(tmp_path/'client target'),OMNI_FLOW_RUST_BUILD_MODE=mode)
    subprocess.run(['bash',str(DOCKER/'install_client_binaries.sh'),'--offline'],env=env,check=True)
    value=json.loads(capture.read_text())
    assert Path(value['target'])==tmp_path/'client target'/profile
    assert all(flag in value['argv'] for flag in ('--locked','--offline','--bins','omni-benchmark-client','omni-framework-benchmark'))
    for name in ('omni-benchmark-client','omni-framework-benchmark'):
        installed=scripts/name
        assert installed.is_file() and os.access(installed,os.X_OK)
        assert installed.read_bytes()==(Path(value['target'])/name).read_bytes()


def test_client_install_requires_the_independent_native_live_abi(monkeypatch):
    import sys
    from types import SimpleNamespace
    source=(DOCKER/'install.sh').read_text()
    check=source.split("<<'PY_NATIVE_CLIENT'\n",1)[1].split('\nPY_NATIVE_CLIENT',1)[0]
    class Client:
        def call_async(self): pass
    valid=SimpleNamespace(NativeCompletionPort=object,NativeHttpPool=object,NativeHttpExchange=Client,NativeWebSocket=Client)
    monkeypatch.setitem(sys.modules,'omni_flow_client_native',valid)
    exec(check,{})
    monkeypatch.setitem(sys.modules,'omni_flow_client_native',SimpleNamespace())
    with pytest.raises(SystemExit,match='NativeCompletionPort'): exec(check,{})
    monkeypatch.setitem(sys.modules,'omni_flow_client_native',SimpleNamespace(
        NativeCompletionPort=object,NativeHttpPool=object,NativeHttpExchange=object,NativeWebSocket=object))
    with pytest.raises(SystemExit,match='native client ABI'): exec(check,{})


def test_python_package_excludes_rust_client_namespace(monkeypatch):
    import setuptools
    captured={}
    monkeypatch.setattr(setuptools,'setup',lambda **kwargs:captured.update(kwargs))
    monkeypatch.chdir(DOCKER.parent)
    exec(compile((DOCKER.parent/'setup.py').read_text(),'setup.py','exec'),{'__name__':'packaging_contract'})
    assert 'omni_flow.utils.client' in captured['packages']
    assert not any(name==prefix or name.startswith(prefix+'.')
                   for name in captured['packages']
                   for prefix in ('omni_flow.utils.client.native','omni_flow.utils.client.bindings'))


def test_rust_build_env_selects_fast_linker_and_respects_overrides(tmp_path):
    lld = tmp_path / 'ld.lld'
    lld.write_text('#!/bin/sh\nexit 0\n')
    lld.chmod(0o755)
    base_env = {k: v for k, v in os.environ.items()
                if k not in ('RUSTFLAGS', 'RUSTC_WRAPPER', 'OMNI_FLOW_RUST_DISABLE_FAST_LINKER', 'CC')}
    base_env['PATH'] = f'{tmp_path}:/usr/bin:/bin'
    cmd = ['bash', '-c', 'source "$1"; printf "%s" "${RUSTFLAGS:-}"', 'bash', str(DOCKER / 'rust_build_env.sh')]
    assert '-C link-arg=-fuse-ld=lld' in subprocess.check_output(cmd, env=base_env, text=True)
    mold = tmp_path / 'mold'
    mold.write_text('#!/bin/sh\nexit 0\n')
    mold.chmod(0o755)
    assert '-C link-arg=-fuse-ld=mold' in subprocess.check_output(cmd, env=base_env, text=True)
    disabled = dict(base_env, OMNI_FLOW_RUST_DISABLE_FAST_LINKER='1')
    assert '-fuse-ld=' not in subprocess.check_output(cmd, env=disabled, text=True)
