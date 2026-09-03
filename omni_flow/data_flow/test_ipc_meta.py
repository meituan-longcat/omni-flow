from unittest import mock

import pytest

from omni_flow.data_flow.ipc_meta import IpcMeta


def test_from_tensor_for_consumers_creates_independent_metadata():
    tensor = mock.Mock(device="cuda:0")
    with mock.patch.object(IpcMeta, "from_tensor") as from_tensor:
        from_tensor.side_effect = lambda _tensor, name: name
        metadata = IpcMeta.from_tensor_for_consumers(tensor, "input", 2)

    assert metadata == ["input_consumer0", "input_consumer1"]
    assert from_tensor.call_count == 2


def test_from_tensor_for_consumers_rejects_empty_target_set():
    with pytest.raises(ValueError, match="consumer_count must be positive"):
        IpcMeta.from_tensor_for_consumers(object(), "input", 0)


def test_from_tensor_for_consumers_reuses_cpu_metadata():
    tensor = mock.Mock(device="cpu")
    with mock.patch.object(IpcMeta, "from_tensor", return_value="meta") as from_tensor:
        metadata = IpcMeta.from_tensor_for_consumers(tensor, "input", 2)

    assert metadata == ["meta", "meta"]
    from_tensor.assert_called_once_with(tensor, "input")
