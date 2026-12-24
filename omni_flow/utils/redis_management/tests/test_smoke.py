"""Verify Redis process startup without installing packages or loading models."""

import os
from pathlib import Path
import shutil

import pytest


from omni_flow.utils.redis_management.smoke import verify_redis


@pytest.mark.parametrize('rootless', [False, True])
def test_redis_smoke_uses_selected_runtime_without_changing_parent_env(tmp_path, monkeypatch, rootless):
    binary = shutil.which('redis-server')
    if binary is None:
        pytest.skip('redis-server is not installed')
    root = tmp_path / 'redis runtime'
    monkeypatch.setenv('OMNI_FLOW_REDIS_HOME', str(root))
    monkeypatch.setenv('LD_LIBRARY_PATH', '/existing/lib')
    monkeypatch.setenv('LUA_CPATH', '/existing/lua/?.so;;')
    if rootless:
        launcher = root / 'usr/bin/redis-server'
        launcher.parent.mkdir(parents=True)
        launcher.write_text(
            '#!/bin/bash\nset -eu\n'
            'test "$LD_LIBRARY_PATH" = "$OMNI_FLOW_REDIS_HOME/usr/lib/x86_64-linux-gnu:'
            '$OMNI_FLOW_REDIS_HOME/usr/lib/aarch64-linux-gnu:/existing/lib"\n'
            'test "$LUA_CPATH" = "$OMNI_FLOW_REDIS_HOME/usr/lib/x86_64-linux-gnu/lua/5.1/?.so;'
            '$OMNI_FLOW_REDIS_HOME/usr/lib/aarch64-linux-gnu/lua/5.1/?.so;;"\n'
            'exec "$OMNI_TEST_REDIS_BINARY" "$@"\n'
        )
        launcher.chmod(0o755)
        monkeypatch.setenv('OMNI_TEST_REDIS_BINARY', binary)
    before = dict(os.environ)
    verify_redis()
    assert dict(os.environ) == before


def test_redis_smoke_reports_failed_child(tmp_path, monkeypatch):
    launcher = tmp_path / 'usr/bin/redis-server'
    launcher.parent.mkdir(parents=True)
    launcher.write_text('#!/bin/sh\nexit 23\n')
    launcher.chmod(0o755)
    monkeypatch.setenv('OMNI_FLOW_REDIS_HOME', str(tmp_path))
    with pytest.raises(RuntimeError, match='Redis smoke process exited: 23'):
        verify_redis()
