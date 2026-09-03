import torch

from omni_flow.data_flow import ipc_meta
from omni_flow.data_flow.global_params_memory_pool.paged_memory import PagedMemory


def test_cleanup_removes_cpu_backing_file(tmp_path, monkeypatch):
    monkeypatch.setattr(ipc_meta, "_SHM_PREFIX", str(tmp_path))
    file_name = ipc_meta._get_share_file_name("cpu", "kv_test")
    buffer = torch.from_file(
        file_name, shared=True, size=8, dtype=torch.float32
    )

    memory = object.__new__(PagedMemory)
    memory.device = "cpu"
    memory.use_shared_memory = True
    memory.buffer_name = "kv_test"
    memory.buffer = buffer
    memory.sub_name_tensor_map = {("kv",): buffer}

    memory.cleanup()

    assert not tmp_path.joinpath("kv_test.bin").exists()
