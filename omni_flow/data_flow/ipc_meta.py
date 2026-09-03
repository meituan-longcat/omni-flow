import torch
from typing import List, Optional, Tuple
import uuid
import numpy as np
import os
import pickle
import base64
from torch.multiprocessing.reductions import rebuild_tensor, reduce_tensor

from omni_flow.utils import logging
logger = logging.getLogger(__name__)

# /dev/shm 下的共享内存文件前缀
_SHM_PREFIX = os.environ.get("OMNI_FLOW_SHM_PREFIX", "/dev/shm/omni_flow")
_SSD_PREFIX = os.environ.get("OMNI_FLOW_SSD_PREFIX")


def configure_ssd_prefix(prefix: Optional[str]) -> None:
    """Configure the process-local SSD mmap root before L3 allocation."""

    global _SSD_PREFIX
    if prefix is None:
        return
    normalized = os.path.abspath(os.path.expanduser(str(prefix)))
    if not normalized:
        raise ValueError("SSD prefix must not be empty")
    _SSD_PREFIX = normalized


def _get_share_file_name(device, name):
    # device = device.replace("torch.", "")
    if device == "cpu":
        return f"{_SHM_PREFIX}/{name}.bin"
    elif device == "ssd":
        if _SSD_PREFIX is None:
            raise RuntimeError(
                "global-parameter L3 requires global_params_ssd_path or "
                "OMNI_FLOW_SSD_PREFIX"
            )
        return f"{_SSD_PREFIX}/{name}.bin"
    else:
        return None

def alloc_share_tensor(name, shape, dtype, device):
    """
    Allocate buffer tensor.

    For CPU: 使用 torch.from_file 在 /dev/shm 创建有名共享内存文件，
             跨进程可以直接用文件名重建，无需 fd 传递，不受 authkey 限制。
    For GPU: Creates CUDA tensor (reduce_tensor will handle CUDA IPC).
    For SSD: Creates memory-mapped file tensor.
    """
    file_name = _get_share_file_name(device, name)
    if device in ("ssd", "cpu"):
        # 确保目录存在（torch.from_file 不会自动创建目录）
        os.makedirs(os.path.dirname(file_name), exist_ok=True)
        tensor_size = int(np.prod(shape))
        buffer = torch.from_file(
            file_name, shared=True, size=tensor_size, dtype=dtype
        ).reshape(shape)
    else:
        buffer = torch.zeros(shape, dtype=dtype, device=device)
    return buffer


class IpcMeta:
    def __init__(
        self,
        buffer_name: str,
        dtype: str,
        shape: Tuple[int, ...],
        device: str,
        reduce_info: Optional[Tuple] = None,
        server_data_ptr: Optional[int] = None,
    ):
        self.buffer_name = buffer_name 
        self.dtype = dtype
        self.shape = shape
        self.device = device
        self.reduce_info = reduce_info
        # 服务端进程中该 buffer 的真实虚拟地址。
        # CPU buffer 经 mmap 共享后客户端得到的地址与服务端不同，
        # RDMA 传输的 source_ptr 必须使用服务端地址（TransferEngine.register 注册的是服务端地址）。
        self.server_data_ptr: Optional[int] = server_data_ptr

    @staticmethod
    def from_tensor(tensor: torch.Tensor, buffer_name: str) -> "IpcMeta":
        dtype = str(tensor.dtype)
        shape = tuple(tensor.shape)
        device = str(tensor.device)
        if device != "cpu" and device != "ssd":
            rebuild_fn, args = reduce_tensor(tensor)
            reduce_info = (rebuild_fn, args)
        else:
            reduce_info = None

        return IpcMeta(
            buffer_name=buffer_name,
            dtype=dtype,
            shape=shape,
            device=device,
            reduce_info=reduce_info,
            server_data_ptr=tensor.data_ptr(),  # 记录当前进程的真实地址
        )

    @staticmethod
    def from_tensor_for_consumers(
        tensor: torch.Tensor,
        buffer_name: str,
        consumer_count: int,
    ) -> List["IpcMeta"]:
        """Create one independently reference-counted IPC export per consumer."""
        if consumer_count < 1:
            raise ValueError("consumer_count must be positive")
        if str(tensor.device) in ("cpu", "ssd"):
            meta = IpcMeta.from_tensor(tensor, buffer_name)
            return [meta] * consumer_count
        return [
            IpcMeta.from_tensor(tensor, f"{buffer_name}_consumer{index}")
            for index in range(consumer_count)
        ]

    def to_tensor(self, device_remap: Optional[dict] = None) -> torch.Tensor:
        """Rebuild tensor 视图。

        Args:
            device_remap: 可选 ``{mm_ordinal: client_ordinal}`` 映射，用于在 cuda IPC
                rebuild 前把 reduce 元组里的 storage_device 字段从生产者视角的 ordinal
                改成接收方视角的 ordinal。
                场景：当 MM 进程 (CUDA_VISIBLE_DEVICES=0,1) 创建的 buffer handle 编码了
                ``storage_device=1``，而接收方 actor (CUDA_VISIBLE_DEVICES=1) 进程内
                ordinal=1 不存在但 ordinal=0 指向同一张物理卡，需要 ``{1: 0}`` 改写
                后再调 rebuild_cuda_tensor，避免 ``cudaSetDevice(1)`` 报 invalid device
                ordinal。改写不影响 cuda IPC handle bytes 本身。
                None 时按 reduce 元组原样 rebuild。
        """
        if self.reduce_info is not None:
            rebuild_fn, args = self.reduce_info
            if device_remap is not None:
                # rebuild_cuda_tensor 的 args 顺序：
                #   (tensor_cls, tensor_size, tensor_stride, tensor_offset,
                #    storage_cls, dtype, storage_device, storage_handle, ...)
                # 即 args[6] 是 storage_device（生产者 ordinal）。
                args = list(args)
                if len(args) > 6 and isinstance(args[6], int) and args[6] in device_remap:
                    args[6] = device_remap[args[6]]
                args = tuple(args)
            tensor = rebuild_fn(*args)
        else:
            tensor_size = int(np.prod(self.shape))
            filename = _get_share_file_name(self.device, self.buffer_name)
            dtype = getattr(torch, self.dtype.replace("torch.", ""))
            tensor = torch.from_file(filename, shared=True, size=tensor_size, dtype=dtype).reshape(self.shape)
        return tensor

    def to_dict(self) -> dict:
        reduce_info_b64 = None
        if self.reduce_info is not None:
            fn, args = self.reduce_info
            reduce_info_b64 = base64.b64encode(pickle.dumps((fn, args))).decode('ascii')
        return {
            "buffer_name": self.buffer_name,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "device": self.device,
            "reduce_info_b64": reduce_info_b64,
            "server_data_ptr": self.server_data_ptr,
        }

    @staticmethod
    def from_dict(data: dict) -> "IpcMeta":
        reduce_info = None
        if "reduce_info_b64" in data and data["reduce_info_b64"] is not None:
            reduce_info = pickle.loads(base64.b64decode(data["reduce_info_b64"].encode('ascii')))
        elif "reduce_info" in data:
            reduce_info = data["reduce_info"]
        return IpcMeta(
            buffer_name=data.get("buffer_name"),
            dtype=data["dtype"],
            shape=tuple(data["shape"]),
            device=data["device"],
            reduce_info=reduce_info,
            server_data_ptr=data.get("server_data_ptr"),
        )
