from concurrent.futures import ThreadPoolExecutor
import time

from omni_flow.deploy.launch.shell_role import ShellRoleActor, _is_ready_status_response


def test_status_response_uses_role_impl_status_contract():
    assert _is_ready_status_response({"status": "ready", "role": "triton"})
    assert not _is_ready_status_response({"status": "starting", "role": "triton"})
    assert not _is_ready_status_response({"status": "failed", "role": "triton"})


def test_status_response_keeps_boolean_ready_compatibility():
    assert _is_ready_status_response({"ready": True})
    assert not _is_ready_status_response({"ready": False})
    assert not _is_ready_status_response(None)


def test_shell_role_actor_survives_spawning_thread_exit(tmp_path):
    script = tmp_path / "sleep_role.sh"
    script.write_text("#!/bin/bash\nsleep 30\n", encoding="utf-8")

    with ThreadPoolExecutor(max_workers=1) as pool:
        actor = pool.submit(
            ShellRoleActor,
            role_name="test_shell",
            script_path=str(script),
            env_vars={
                "OMNI_FLOW_LOG_DIR": str(tmp_path),
                "OMNI_FLOW_SHELL_READY_GRACE_SEC": "60",
            },
            cwd=str(tmp_path),
            name="test_shell_actor",
        ).result()

    try:
        time.sleep(0.3)
        assert actor._proc is not None
        assert actor._proc.poll() is None
        assert actor._exit_code is None
        assert actor.is_alive()
    finally:
        actor.stop()


def test_shell_role_actor_strips_ssh_client_markers(tmp_path, monkeypatch):
    marker_file = tmp_path / "ssh_env.txt"
    script = tmp_path / "dump_ssh.sh"
    script.write_text(
        f'#!/bin/bash\nprintf "%s|%s" "${{SSH_CLIENT:-}}" "${{SSH2_CLIENT:-}}" > "{marker_file}"\nsleep 30\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("SSH_CLIENT", "127.0.0.1 12345 22")
    monkeypatch.setenv("SSH2_CLIENT", "127.0.0.1 12345 22")
    actor = ShellRoleActor(
        role_name="test_ssh_strip",
        script_path=str(script),
        env_vars={
            "OMNI_FLOW_LOG_DIR": str(tmp_path),
            "OMNI_FLOW_SHELL_READY_GRACE_SEC": "60",
        },
        cwd=str(tmp_path),
        name="test_ssh_strip_actor",
    )
    try:
        for _ in range(50):
            if marker_file.exists():
                break
            time.sleep(0.05)
        assert marker_file.read_text(encoding="utf-8") == "|"
    finally:
        actor.stop()
