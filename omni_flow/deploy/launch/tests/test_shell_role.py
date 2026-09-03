from omni_flow.deploy.launch.shell_role import _is_ready_status_response


def test_status_response_uses_role_impl_status_contract():
    assert _is_ready_status_response({"status": "ready", "role": "triton"})
    assert not _is_ready_status_response({"status": "starting", "role": "triton"})
    assert not _is_ready_status_response({"status": "failed", "role": "triton"})


def test_status_response_keeps_boolean_ready_compatibility():
    assert _is_ready_status_response({"ready": True})
    assert not _is_ready_status_response({"ready": False})
    assert not _is_ready_status_response(None)
