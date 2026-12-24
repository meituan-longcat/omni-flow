"""Imported CUDA grants must record completion in the copy execution context."""
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch

from omni_flow.data_flow.client.forward import external


@pytest.mark.parametrize("direction", ["input", "output"])
@pytest.mark.parametrize("copy_fails", [False, True])
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_copy_records_before_worker_returns(monkeypatch, direction, copy_fails, device):
    events = []
    owner = threading.get_ident()
    value = torch.tensor([3.0, 5.0])

    def tensor(*args):
        events.append(("copy", threading.get_ident()))
        if copy_fails:
            raise ValueError("copy failed after possible submission")
        return value.clone()

    def record(stream):
        assert stream == 2  # CUDA's thread-relative default-stream handle.
        events.append(("record", threading.get_ident()))

    monkeypatch.setattr(external, "grant_tensor", tensor)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: SimpleNamespace(cuda_stream=2))
    grant = SimpleNamespace(record_completion=record)

    def copy():
        if direction == "input":
            result = external.NativeForwardPacket._copy_inputs(grant, [{}], [value], device)
        else:
            result = external.NativeForwardPacket._copy_result(
                grant, {"device": device, "specs": [{}]}, "cpu")
        events.append(("returned", threading.get_ident()))
        return result

    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(copy).result()
    assert events[0][1] != owner
    assert len({thread for _, thread in events}) == 1
    assert [name for name, _ in events] == (
        ["copy", "returned"] if device == "cpu" else ["copy", "record", "returned"])
    assert isinstance(result[-1], ValueError) if copy_fails else result[-1] is None


@pytest.mark.parametrize("direction", ["input", "output"])
def test_event_record_failure_never_reports_completion(monkeypatch, direction):
    monkeypatch.setattr(external, "grant_tensor", lambda *args: torch.ones(2))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: SimpleNamespace(cuda_stream=2))

    def fail(_):
        raise RuntimeError("CUDA event record failed")

    grant = SimpleNamespace(record_completion=fail)
    with pytest.raises(RuntimeError, match="CUDA event record failed"):
        if direction == "input":
            external.NativeForwardPacket._copy_inputs(grant, [{}], [torch.ones(2)], "cuda:0")
        else:
            external.NativeForwardPacket._copy_result(
                grant, {"device": "cuda:0", "specs": [{}]}, "cpu")
