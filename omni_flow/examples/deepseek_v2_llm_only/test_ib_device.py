from unittest.mock import Mock

import pytest

from omni_flow.examples.deepseek_v2_llm_only import ib_device


def test_only_active_openable_verbs_devices_are_selected(tmp_path, monkeypatch):
    # A sysfs-only host NIC must never enter the candidate set.
    for name, state in (("host_only", "4: ACTIVE"), ("down", "1: DOWN"),
                        ("denied", "4: ACTIVE"), ("usable", "4: ACTIVE")):
        port = tmp_path / name / "ports/1"
        port.mkdir(parents=True)
        (port / "state").write_text(state)
    verbs = Mock()

    def get_devices(count):
        count._obj.value = 3
        return [1, 2, 3]

    verbs.ibv_get_device_list.side_effect = get_devices
    verbs.ibv_get_device_name.side_effect = lambda device: {
        1: b"down", 2: b"denied", 3: b"usable"
    }[device]
    verbs.ibv_open_device.side_effect = lambda device: 42 if device == 3 else None
    monkeypatch.setattr(ib_device.ctypes.util, "find_library", lambda _: "verbs")
    monkeypatch.setattr(ib_device.ctypes, "CDLL", lambda *a, **k: verbs)
    monkeypatch.setattr(ib_device, "INFINIBAND_SYSFS", tmp_path)
    assert ib_device.available_ib_devices() == ["usable"]
    verbs.ibv_open_device.assert_any_call(2)
    verbs.ibv_close_device.assert_called_once_with(42)
    verbs.ibv_free_device_list.assert_called_once()


def test_environment_override_and_auto_selection(monkeypatch):
    scan = Mock(return_value=["mlx5_4", "mlx5_5"])
    monkeypatch.setattr(ib_device, "available_ib_devices", scan)
    monkeypatch.delenv("OMNI_FLOW_IB_DEVICE", raising=False)
    assert ib_device.resolve_ib_device() == "mlx5_4"
    monkeypatch.setenv("OMNI_FLOW_IB_DEVICE", "mlx5_5")
    scan.reset_mock()
    assert ib_device.resolve_ib_device() == "mlx5_5"
    assert ib_device.resolve_ib_device("explicit") == "explicit"
    scan.assert_not_called()
    monkeypatch.setenv("OMNI_FLOW_IB_DEVICE", "auto")
    assert ib_device.resolve_ib_device() == "mlx5_4"


def test_no_accessible_rdma_device_fails_clearly(monkeypatch):
    monkeypatch.delenv("OMNI_FLOW_IB_DEVICE", raising=False)
    monkeypatch.setattr(ib_device, "available_ib_devices", lambda: [])
    with pytest.raises(RuntimeError, match="No accessible ACTIVE RDMA"):
        ib_device.resolve_ib_device()


def test_gid_index_matches_rocev2_ipv4_address(tmp_path, monkeypatch):
    port = tmp_path / "mlx5_6/ports/1"
    for index, gid, gid_type in (
        (3, "::ffff:10.238.133.154", "RoCE v1"),
        (7, "::ffff:10.238.133.154", "RoCE v2"),
        (11, "::ffff:10.238.133.132", "RoCE v2"),
    ):
        (port / "gids").mkdir(parents=True, exist_ok=True)
        (port / "gid_attrs/types").mkdir(parents=True, exist_ok=True)
        (port / "gids" / str(index)).write_text(gid)
        (port / "gid_attrs/types" / str(index)).write_text(gid_type)
    monkeypatch.setattr(ib_device, "INFINIBAND_SYSFS", tmp_path)

    assert ib_device.resolve_gid_index("mlx5_6", "10.238.133.154") == 7
    assert ib_device.resolve_gid_index("mlx5_6", "10.238.133.132") == 11


def test_gid_index_fails_without_matching_rocev2_address(tmp_path, monkeypatch):
    monkeypatch.setattr(ib_device, "INFINIBAND_SYSFS", tmp_path)
    with pytest.raises(RuntimeError, match="No RoCE v2 GID"):
        ib_device.resolve_gid_index("mlx5_6", "10.238.133.154")


def test_auto_device_selection_follows_data_address(monkeypatch):
    monkeypatch.delenv("OMNI_FLOW_IB_DEVICE", raising=False)
    monkeypatch.setattr(
        ib_device, "available_ib_devices", lambda: ["mlx5_6", "mlx5_7"]
    )
    monkeypatch.setattr(
        ib_device,
        "resolve_gid_index",
        lambda device, hostname: (
            7 if (device, hostname) == ("mlx5_7", "10.238.133.132")
            else (_ for _ in ()).throw(RuntimeError("no match"))
        ),
    )

    assert ib_device.resolve_ib_device(hostname="10.238.133.132") == "mlx5_7"
