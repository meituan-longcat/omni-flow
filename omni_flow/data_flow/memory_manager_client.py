"""
MemoryManagerClient —— Omni-Flow 内存管理客户端
================================================

概述
----
``MemoryManagerClient`` 是 ``MemoryManager``（服务端进程）的客户端封装，
运行在各 Role 进程内，通过 ZMQ IPC（同机高速通道）向 MemoryManager 发送同步 RPC 请求。

所有方法均为同步调用（``_send_request_direct_sync``），不依赖 asyncio，
可在任意线程（IO 线程、Worker 线程、线程池）中安全调用。

────────────────────────────────────────────────────────────────────────────────
功能模块 1：临时缓冲区（Tmp Buffer）接口
────────────────────────────────────────────────────────────────────────────────
使用流程：

  1. **初始化（``get_all_buffer_tensor``）**
     Client 构造时自动调用，通过 IPC 获取所有设备的 ``IpcMeta``，在本进程用
     共享内存（CPU: ``/dev/shm`` mmap 文件；GPU: CUDA IPC）重建 buffer tensor 视图，
     存入 ``self.local_mem_pool_dict``。之后 Client 与 Server 共享物理内存，
     无需额外拷贝即可读写 buffer 内容。

  2. **分配临时空间（``create_output``）**
     请求 Server 在指定设备的共享 pool 中分配一块内存，返回 tensor 视图。
     Server 返回 ``AllocationInfo``（pool 名 + 字节偏移），Client 用
     ``get_tensor_from_buffer`` 在本地 buffer 上构造对应的 tensor 视图，可直接写入。

  3. **打包输出（``wrap_output_for_return``）**
     将 forward 输出（Tensor / JSON-like 控制值 / None）包装为
     ``Dict[str, List[AllocationInfo]]``：
     - 共享池内 Tensor → 记录 pool 名 + 字节偏移（支持零拷贝下游传输）；
     - 共享池外 Tensor → ``value`` 内联（并打印 warning，建议改用 ``create_output``）；
     - 标量/结构化控制值 → ``value`` 内联；None → dtype="None" 占位。

  4. **转换为跨机器元数据（``alloc_info_list_to_tensor_meta``）**
     将 ``AllocationInfo`` 列表转为 ``TensorMeta`` 列表，供发往下游机器使用：
     - 共享池内 Tensor → 用 ``ipc_meta.server_data_ptr + offset`` 计算 Server 端真实地址，
       填入 ``TensorMeta.source_ptr``（下游 ``copy_output_to_input`` 零拷贝路径依赖此地址）；
     - 内联值 → 直接填入 ``TensorMeta.value``。

  5. **接收并分配输入（``copy_output_to_input``）**
     接收上游发来的 ``TensorMeta`` 列表，在本地 MemoryManager 分配 buffer 并传输数据：
     - 内联值（标量/列表）→ 本地直接构造 ``AllocationInfo``，不发请求给 Server；
     - Tensor → 发送给 Server，Server 走零拷贝/本机拷贝/RDMA 三路策略。
     返回 ``Dict[str, List[AllocationInfo]]``，用 ``get_real_tensor`` 还原 tensor。

  6. **还原 Tensor（``get_real_tensor``）**
     将 ``copy_output_to_input`` 返回的 ``AllocationInfo`` 还原为实际可操作的 tensor/标量：
     - ``alloc_info.value is not None`` → 直接返回 value；
     - 否则 → 从 ``local_mem_pool_dict`` 的 buffer + offset 构造 tensor 视图。

  7. **释放资源（``release_tmp_cache``）**
     通知 Server 释放指定 ``(req_id, session_id)`` 的所有临时分配，
     Server 对每块内存减引用计数，引用归零后才真正释放。

────────────────────────────────────────────────────────────────────────────────
功能模块 2：全局参数（Global Parameters / KV Cache）接口
────────────────────────────────────────────────────────────────────────────────
使用流程：

  **初始化阶段（一次性）**

  - ``alloc_global_params``：创建本机 PagedMemory（分页 KV Cache 存储），
    返回 IPC tensor（通过 ``ipc_meta.to_tensor()`` 重建的共享 tensor）。
  - ``global_params_final_handle``：完成多级缓存（CPU L2 / SSD L3）分配，
    并将 LayoutMeta 同步到 Redis 全局布局表。

  **Prefill 阶段（每个请求）**

  - ``session_global_params_lifecycle(action="acquire")``：一次锁定 session 并注册全部参数订阅。
  - ``match_session_prefix``：用历史 page_ids 匹配前缀（返回已命中 page 数量），
    命中的 page 在 Server 侧被锁定，不会被淘汰。
    - ``alloc_global_params_by_page_ids``：根据 paged_hash_ids 匹配或分配 slots
    （返回已匹配 page_ids 和新分配 slots）。
  - ``append_to_global_parameters``：将 tmp buffer 中的 KV Cache 数据拷贝追加
    到 paged memory，并更新 session → page 映射。

  **Decode 阶段（每个 step）**

  - ``alloc_global_params_page_for_decode``：为新增 token 分配空 slots（按 need_len/alloc_len 差值）。
  - ``publish_global_params``：将 slots 与 page_ids 公开（发布），触发订阅者 preload。
  - ``get_global_params``：通过 session_id 或直接 page_ids 获取 KV Cache tensor 视图。
    **注意**：session_id 是第 3 个参数，务必用关键字传参 ``get_global_params(name, session_id=sid)``。

  **资源清理**

  - ``free_global_params``：释放整个 global params 的 PagedMemory buffer。
- ``session_global_params_lifecycle(action="release")``：一次取消全部订阅并释放 running 锁。


────────────────────────────────────────────────────────────────────────────────
初始化说明
────────────────────────────────────────────────────────────────────────────────
Client 通过以下途径发现 MM 的 IPC socket 路径：

1. 直接传参 ``mm_ipc_path``；
2. 环境变量 ``__OMNI_FLOW_MM_IPC_PATH__``；
3. 兜底：旧版固定路径 ``/tmp/omni_flow_memory_manager.ipc``（向后兼容，打印 warning）。

Role 身份由环境变量确定：

- ``__OMNI_FLOW_ROLE__``：Role 名称（必须）；
- ``__OMNI_FLOW_INSTANCE_ID__`` / ``__OMNI_FLOW_REPLICA__``：实例 ID（通常为 ``ip:port``）。
"""
from collections import Counter
from dataclasses import dataclass, replace
import math
import time
from typing import Dict, List, Mapping, Optional, Any, Sequence, Tuple, Union
import torch
import os
import json
import threading
import uuid
import msgpack
import zmq
from omni_flow.utils.zmq_server import ZmqServer
from omni_flow.control_flow.discovery.register import ServiceRegistry
from omni_flow.control_flow.protocol import RequestKey
from omni_flow.data_flow.tensor_meta import (
    ACCELERATOR_REPLICAS_DEVICE,
    TensorMeta,
    TensorReplicaSet,
)
from omni_flow.data_flow.ipc_meta import IpcMeta
from omni_flow.data_flow.tmp_buffer_memory_pool.memory_pool import (
    AllocationInfo,
    ChunkedTensorBuffer,
    get_tensor_from_buffer,
    get_device_key,
    locate_ptr_in_buffer,
    server_data_ptr_from_buffer,
    transfer_chunk_lengths_for_server_range,
)
from omni_flow.data_flow.global_params_memory_pool.paged_memory import PAGE_MEMORY_DEFAULT_KEY
from omni_flow.data_flow.global_params_memory_pool.history_snapshot import (
    HistoryPlanError,
    HistorySessionPlan,
    HistorySnapshot,
    HistorySnapshotChangedError,
)
from omni_flow.data_flow.global_params_memory_pool.page_allocation import (
    PageAllocationIntent,
    PageSlotAssignment,
)
from omni_flow.utils import logging
from omni_flow.control_flow import function_tracing as _function_tracing
from omni_flow.control_flow.timeline import record_value as _timeline_record_value
MEMORY_MANAGER_PORT = 19922  # 保留兼容旧部署，新部署使用动态端口
# MemoryManager role_name（与服务端注册名保持一致）
MEMORY_MANAGER_ROLE_NAME = "memory_manager"
MEMORY_MANAGER_IPC_PATH = f"/tmp/omni_flow_{MEMORY_MANAGER_ROLE_NAME}.ipc"  # 旧版固定路径，仅供兼容
# 由 omni_flow.deploy.launch.worker._init_workers 注入：当前 actor 拥有的 device key 列表
# （MM 进程视角下的物理 ordinal，逗号分隔，例如 "device:0,device:1"）。
# 同 layer 多 role 共占 PG 时各自只看自己持有的卡上的共享 buffer，避免 IPC ordinal 越界。
ENV_NODE_OWNED_DEVICE_KEYS = "OMNI_FLOW_NODE_OWNED_DEVICE_KEYS"
# 小 tensor 内联阈值（字节）：位于共享内存池、但字节数小于此阈值的 tensor，在
# alloc_info_list_to_tensor_meta 时直接读出 tolist 转内联值传递（is_tensor=False），
# 让对端随 zmq 帧重建，跳过一趟 RDMA/RPC。仅对 CPU 池 tensor 生效（可本机直接读）。
# 默认 4KB；OMNI_FLOW_INLINE_COPY_MAX_BYTES=0 可关闭该降级。
INLINE_COPY_MAX_BYTES = int(os.environ.get("OMNI_FLOW_INLINE_COPY_MAX_BYTES", "4096"))
logger = logging.getLogger(__name__)
_dataflow_logger = logging.getLogger("omni_flow.dataflow.memory_manager_client")

# ``wait_kv_pages_ready`` is a server-side blocking RPC.  Its ZMQ deadline
# must outlive the requested server wait, but the transport-only allowance
# must not grow with a user-controlled timeout.  One second covers response
# serialization/scheduling jitter while keeping the extra wait strictly
# bounded.
_KV_PAGES_READY_TRANSPORT_GRACE_S = 1.0
# A page allocation is a mutating transaction.  Once its server-side budget
# expires, the MemoryManager may still need to fence an in-flight copy and
# finish rollback before replying.  Keep the legacy one-minute separation
# between that operation deadline and the ZMQ transport deadline, but make the
# public strict timeout name the operation budget rather than forcing callers
# to know about this transport detail.
_PAGE_ALLOCATION_TRANSPORT_GRACE_S = 60.0
# Strict global-parameter reads give the server a shorter data-plane deadline
# than the ZMQ transport deadline.  This keeps a timeout response authoritative:
# the server has already stopped waiting/rolled back before the client can
# observe a transport timeout and issue request cleanup.
_GLOBAL_PARAMS_READ_TRANSPORT_GRACE_S = 1.0
_GLOBAL_PARAMS_READ_DEFAULT_TIMEOUT_S = 35.0
_MM_RPC_DEFAULT_TIMEOUT_S = 5.0
_MM_CONTROL_RPC_TIMEOUT_S = 1.0
_MM_METADATA_RPC_DEFAULT_TIMEOUT_S = 35.0
_MM_DATA_TRANSFER_RPC_TIMEOUT_S = 35.0
_MM_GLOBAL_PARAM_MUTATION_RPC_DEFAULT_TIMEOUT_S = 65.0


def _metadata_rpc_timeout_s() -> float:
    """Return the startup metadata RPC deadline.

    Large model actors initialize concurrently and the MemoryManager may spend
    more than the legacy five seconds exporting CUDA IPC metadata.  This path
    is startup-only, so use the same bounded 35-second default as strict global
    parameter reads while retaining an operator override for unusually large
    topologies.
    """

    raw = os.environ.get(
        "OMNI_FLOW_MM_METADATA_RPC_TIMEOUT_S",
        str(_MM_METADATA_RPC_DEFAULT_TIMEOUT_S),
    )
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "OMNI_FLOW_MM_METADATA_RPC_TIMEOUT_S must be a finite number >= 5"
        ) from exc
    if not math.isfinite(value) or value < 5.0:
        raise ValueError(
            "OMNI_FLOW_MM_METADATA_RPC_TIMEOUT_S must be a finite number >= 5"
        )
    return value


def _global_param_mutation_rpc_timeout_s() -> float:
    """Return the deadline for acknowledged global-parameter mutations.

    ``publish_global_params`` and ``append_to_global_parameters`` can block
    while the MemoryManager offloads evictable pages.  Their client transport
    deadline therefore has to outlive the configured 60-second server-side
    offload budget; the generic five-second RPC timeout is not authoritative
    for these correctness-critical mutations.
    """

    raw = os.environ.get(
        "OMNI_FLOW_MM_GLOBAL_PARAM_MUTATION_TIMEOUT_S",
        str(_MM_GLOBAL_PARAM_MUTATION_RPC_DEFAULT_TIMEOUT_S),
    )
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "OMNI_FLOW_MM_GLOBAL_PARAM_MUTATION_TIMEOUT_S must be a finite "
            "number >= 5"
        ) from exc
    if not math.isfinite(value) or value < 5.0:
        raise ValueError(
            "OMNI_FLOW_MM_GLOBAL_PARAM_MUTATION_TIMEOUT_S must be a finite "
            "number >= 5"
        )
    return value


@dataclass(frozen=True)
class PageAllocationResult:
    """One strict page-allocation result, detached from the RPC wire shape."""

    matched: Tuple[int, ...]
    new: Tuple[int, ...]


@dataclass(frozen=True)
class PagesReadyResult:
    """Typed readiness result for one requested page sequence.

    ``missing`` contains requested pages omitted from both legacy wire buckets.
    It keeps an incomplete response observable without extending the server
    response schema.  A server-side pull failure is still reported by the
    existing ``timeout`` bucket and therefore appears in ``timed_out``.
    """

    ready: Tuple[int, ...]
    timed_out: Tuple[int, ...]
    missing: Tuple[int, ...]

    @property
    def blocked(self) -> Tuple[int, ...]:
        return tuple(dict.fromkeys(self.timed_out + self.missing))

    @property
    def all_ready(self) -> bool:
        return not self.blocked


def create_output_tensors(
    memory_manager: Any,
    outputs: Sequence[Mapping[str, Any]],
) -> List[Any]:
    """Allocate ordinary output tensors through the best available API.

    Production clients use ``create_outputs`` to collapse multiple allocation
    RPCs into one.  The fallback keeps lightweight tests and rolling-upgrade
    clients compatible without duplicating feature detection in every role.
    Cache-backed and replicated outputs intentionally remain on
    ``create_output`` because their return contracts are richer.
    """

    specs = [dict(spec) for spec in outputs]
    if not specs:
        return []
    create_many = getattr(memory_manager, "create_outputs", None)
    if callable(create_many):
        tensors = list(create_many(specs))
    else:
        tensors = [
            memory_manager.create_output(
                spec["param_name"],
                **{
                    key: value
                    for key, value in spec.items()
                    if key != "param_name"
                },
            )
            for spec in specs
        ]
    if len(tensors) != len(specs) or any(tensor is None for tensor in tensors):
        raise RuntimeError("output allocation returned an incomplete tensor list")
    return tensors


def synchronize_output_tensors_for_publication(outputs: Sequence[Any]) -> None:
    """Fence accelerator writes before exposing shared output allocations.

    CUDA IPC shares allocation storage but does not carry producer stream
    dependencies to another process.  Producers must therefore complete every
    accelerator write before returning MemoryManager metadata.  Keeping the
    fence here gives ordinary, batched, and replicated output paths the same
    publication contract while CPU-only outputs remain free of synchronization
    overhead.
    """

    devices = []
    seen = set()
    for output in outputs:
        replicas = (
            output.replicas
            if isinstance(output, TensorReplicaSet)
            else (output,)
        )
        for replica in replicas:
            if not isinstance(replica, torch.Tensor):
                raise TypeError(
                    "published outputs must be tensors or TensorReplicaSet values"
                )
            device = replica.device
            if device.type == "cpu" or device in seen:
                continue
            seen.add(device)
            devices.append(device)
    for device in devices:
        torch.get_device_module(device).synchronize(device)


class MemoryManagerRPCError(RuntimeError):
    """Base class for strict MemoryManager RPC failures."""

    def __init__(self, method: str, message: str) -> None:
        super().__init__(message)
        self.method = method


class MemoryManagerTransportError(MemoryManagerRPCError):
    """The MemoryManager request or response could not cross the transport."""


class MemoryManagerRemoteError(MemoryManagerRPCError):
    """The MemoryManager returned an explicit unsuccessful response."""

    def __init__(self, method: str, response: Any) -> None:
        super().__init__(
            method,
            f"MemoryManager rejected {method}: {response!r}",
        )
        self.response = response


class MemoryManagerProtocolError(MemoryManagerRPCError):
    """A successful MemoryManager response did not match the client contract."""


def _strict_int_tuple(value: Any, method: str, field: str) -> Tuple[int, ...]:
    """Validate one msgpack array without silently coercing protocol errors."""
    try:
        if not isinstance(value, (list, tuple)):
            raise TypeError(f"{field} must be an array")
        if any(not isinstance(item, int) or isinstance(item, bool) for item in value):
            raise TypeError(f"{field} must contain only integer page/slot ids")
        return tuple(value)
    except (TypeError, ValueError) as exc:
        raise MemoryManagerProtocolError(
            method,
            f"MemoryManager returned an invalid {field} field for "
            f"{method}: {value!r}",
        ) from exc


def _input_int_tuple(value: Any, argument: str) -> Tuple[int, ...]:
    """Normalize a public id sequence before any mutating RPC is attempted."""
    try:
        result = tuple(value)
    except TypeError as exc:
        raise ValueError(f"{argument} must be an integer sequence") from exc
    if any(not isinstance(item, int) or isinstance(item, bool) for item in result):
        raise ValueError(f"{argument} must contain only integer ids")
    return result


def get_mm_name(group_name: str) -> str:
    """根据资源组名生成 memory manager 在 Redis 中的注册名称。"""
    return f"{MEMORY_MANAGER_ROLE_NAME}_{group_name}"

class MemoryManagerClient:
    # One Role actor may create additional clients inside an embedded engine.
    # The graph capability binding is process-scoped, so every such client
    # must inherit the same canonical-capability -> resource-name mapping.
    _process_global_parameter_equivalents: Dict[str, str] = {}
    _process_global_parameter_recomputability: Dict[str, bool] = {}
    _GLOBAL_PARAMETER_EQUIVALENTS_ENV = (
        "__OMNI_FLOW_GLOBAL_PARAMETER_EQUIVALENTS__"
    )
    _GLOBAL_PARAMETER_RECOMPUTABILITY_ENV = (
        "__OMNI_FLOW_GLOBAL_PARAMETER_RECOMPUTABILITY__"
    )
    def __init__(self,
        http_server: ZmqServer = None,
        mm_ipc_path: Optional[str] = None,
        mm_port: Optional[int] = None,
    ) -> None:
        """初始化 MemoryManagerClient。

        Args:
            http_server:  复用外部已启动的 ZmqServer（通常来自 Role）；
                          为 None 时自动创建轻量实例。
            mm_ipc_path:  MM 的 ZMQ IPC socket 路径（同机高性能通道）。
                          若不传则从环境变量 ``__OMNI_FLOW_MM_IPC_PATH__`` 读取。
                          两者均不存在时使用旧版固定路径（向后兼容）。
            mm_port:      MM 的 TCP 监听端口。
                          若不传则从环境变量 ``__OMNI_FLOW_MM_PORT__`` 读取。
        """
        _mm_name = os.environ.get("__OMNI_FLOW_MM_NAME__")
        self.role_name = os.environ["__OMNI_FLOW_ROLE__"]
        # instance_id = ip:port，多机唯一标识；兼容旧环境变量
        self.instance_id = os.environ.get(
            "__OMNI_FLOW_INSTANCE_ID__",
            os.environ.get("__OMNI_FLOW_REPLICA__", "unknown")
        )
        self.name = self.role_name + "_mm_client"

        # Initialization RPCs use the direct thread-local DEALER below and do
        # not need a client-side ZmqServer. Defer creating an owned server
        # until every fallible RPC/config step has succeeded, so a constructor
        # exception cannot strand a native server thread.
        self._owns_http_server = http_server is None
        self.http_server = http_server
        self._closed = False

        self.ip = ZmqServer.get_local_ip()

        # IPC path 优先级：直接传参 > 环境变量 > 旧版固定路径（向后兼容）
        if mm_ipc_path is None:
            mm_ipc_path = os.environ.get("__OMNI_FLOW_MM_IPC_PATH__")
        if mm_ipc_path is None:
            mm_ipc_path = MEMORY_MANAGER_IPC_PATH
            logger.warning(
                f"[MMClient] __OMNI_FLOW_MM_IPC_PATH__ not set, "
                f"falling back to legacy fixed IPC path: {mm_ipc_path}"
            )
        self._mm_ipc_path = mm_ipc_path
        logger.info(f"[MMClient] Using MM IPC path: {self._mm_ipc_path}")

        # MM TCP port：直接传参 > 环境变量（仅用于日志/调试，实际通信走 IPC）
        if mm_port is None:
            _port_str = os.environ.get("__OMNI_FLOW_MM_PORT__")
            mm_port = int(_port_str) if _port_str else None
        self._mm_port = mm_port
        if self._mm_port:
            logger.info(f"[MMClient] MM TCP port: {self._mm_port}")

        # ``local_mem_pool_dict`` 在初始化完成后只读，热路径直接并发读取；
        # 避免用实例级锁串行化 create/get/wrap/append 等本地 tensor 映射操作。
        # Thread-local 缓存的 DEALER socket：避免每次 RPC 新建 / 关闭 socket
        # 触发 libzmq pipe.cpp:118 _sink assertion（短生命期 socket 高频 attach
        # 在 pyzmq 27.x / libzmq 4.3.5 上有竞态）。每个调用线程一条长连接，
        # 配合 REQ_ID 区分并发请求 / 丢弃过期响应，避免串线。
        self._tls = threading.local()
        # 解析 OMNI_FLOW_NODE_OWNED_DEVICE_KEYS：worker.py 注入的 MM 视角物理 ordinal 列表，
        # 顺序与本进程的 CUDA_VISIBLE_DEVICES 一致。
        # 例：CUDA_VISIBLE_DEVICES="4,5" → OMNI_FLOW_NODE_OWNED_DEVICE_KEYS="device:4,device:5"
        #     client 进程内 cuda:0 ↔ MM device:4 (物理 GPU 4)、cuda:1 ↔ MM device:5
        # _to_mm_device   : 业务接口 device 入参 client→MM 翻译
        # _mm_to_client_ordinal_remap : cuda IPC rebuild 时把 MM 视角的 storage_device
        #                               ordinal 改写成 client 进程视角的 ordinal，避免
        #                               cudaSetDevice 用 MM ordinal 触发越界
        owned_env = os.environ.get(ENV_NODE_OWNED_DEVICE_KEYS, "").strip()
        if owned_env:
            owned_keys = [k for k in (s.strip() for s in owned_env.split(",")) if k]
        else:
            owned_keys = []
        self._owned_device_keys: List[str] = list(owned_keys)
        # Explicit physical locations owned by this actor.  Writers publish
        # these locations as valid; readers request residency only here.  A
        # CPU-only actor uses the shared CPU location.
        self._writer_device_keys: List[str] = (
            list(self._owned_device_keys) if self._owned_device_keys else ["cpu"]
        )
        self._target_device_keys: List[str] = list(self._writer_device_keys)
        self._mm_to_client_ordinal_remap: Dict[int, int] = {}
        for client_ord, mm_key in enumerate(self._owned_device_keys):
            if mm_key.startswith("device:"):
                try:
                    mm_ord = int(mm_key.split(":", 1)[1])
                    self._mm_to_client_ordinal_remap[mm_ord] = client_ord
                except ValueError:
                    pass
        # 默认按 owned 过滤（同 layer 多 role 共占 PG 时各自只看自己持有卡的 buffer）。
        # env 未设置 → 拉全部（"所有 client 看全部卡"老模式）。CPU pool 总是包含进来。
        # 与 MM 实际注册的 keys 取交集：当 hbm_capacity_gb 为 0 / 缺省时，MM 不会
        # 给该 device 注册 pool，client 直接请求会触发 server 端 assert。
        if self._owned_device_keys:
            cpu_key = get_device_key("cpu")
            # 只向 MM 请求本 actor 持有的设备 + cpu，避免在当前进程里对不可见的
            # GPU（CUDA_VISIBLE_DEVICES 之外）做 CUDA IPC rebuild 导致
            # "invalid device ordinal" 错误（layer>=1 同 bundle 共卡场景）。
            request_keys = list(self._owned_device_keys) + [cpu_key]
            available = self.get_all_buffer_tensor(devices=request_keys)
            fetch_keys = [k for k in self._owned_device_keys if k in available]
            if cpu_key in available:
                fetch_keys.append(cpu_key)
            self.local_mem_pool_dict = (
                {k: available[k] for k in fetch_keys} if fetch_keys else {}
            )
        else:
            self.local_mem_pool_dict = self.get_all_buffer_tensor()
        self.transfer_session_id = self.get_transfer_session_id()
        self.global_params_lock = threading.Lock()
        # param name -> buffer name -> (tensor, IPC metadata).  Keeping the
        # physical location in the canonical buffer registry avoids a second
        # residency table that could drift from allocated/freed buffers.
        self.global_params_info: Dict[
            str, Dict[str, Tuple[torch.Tensor, IpcMeta]]
        ] = {}
        inherited_equivalents = dict(type(self)._process_global_parameter_equivalents)
        raw_equivalents = os.environ.get(
            type(self)._GLOBAL_PARAMETER_EQUIVALENTS_ENV, ""
        )
        if raw_equivalents:
            try:
                inherited_equivalents.update(json.loads(raw_equivalents))
            except (TypeError, ValueError, json.JSONDecodeError) as exc:
                raise ValueError(
                    "invalid internal global-parameter equivalent mapping"
                ) from exc
        self._global_parameter_equivalents = inherited_equivalents
        inherited_recomputability = dict(
            type(self)._process_global_parameter_recomputability
        )
        raw_recomputability = os.environ.get(
            type(self)._GLOBAL_PARAMETER_RECOMPUTABILITY_ENV, ""
        )
        if raw_recomputability:
            try:
                decoded = json.loads(raw_recomputability)
                if not isinstance(decoded, dict) or any(
                    not isinstance(value, bool)
                    for value in decoded.values()
                ):
                    raise ValueError
                inherited_recomputability.update({
                    str(name): value for name, value in decoded.items()
                })
            except (TypeError, ValueError, json.JSONDecodeError) as exc:
                raise ValueError(
                    "invalid internal global-parameter recomputability mapping"
                ) from exc
        self._global_parameter_recomputability = inherited_recomputability

        if self._owns_http_server:
            self.http_server = ZmqServer(
                host="127.0.0.1",
                port=0,
                role_name=self.name,
            )
            try:
                self.http_server.start()
            except BaseException:
                # start() may have partially created its native resources.
                try:
                    self.http_server.stop()
                except BaseException:
                    pass
                self._drop_tls_dealer()
                self._closed = True
                raise

    def close(self) -> None:
        """Close the lightweight transport created by this client.

        Role-owned/shared ZmqServer instances are not owned by the client and
        remain the caller's responsibility.
        """

        if self._closed:
            return
        self._closed = True
        self._drop_tls_dealer()
        if self._owns_http_server and self.http_server is not None:
            self.http_server.stop()

    def __del__(self) -> None:
        # Constructor failures and short-lived standalone clients may have no
        # explicit owner capable of calling close(). Keep teardown best-effort
        # because interpreter shutdown can already have cleared dependencies.
        try:
            self.close()
        except BaseException:
            pass

    def set_global_parameter_equivalents(
        self, equivalents: Dict[str, str]
    ) -> None:
        """Bind canonical compute capabilities to graph resource identities."""
        normalized = {
            str(equivalent): str(resource_name)
            for equivalent, resource_name in (equivalents or {}).items()
        }
        type(self)._process_global_parameter_equivalents = dict(normalized)
        # Embedded SGLang schedulers are spawned child processes, so class
        # state is not sufficient. Export framework-owned graph metadata in a
        # private env var before Engine construction; users never configure it.
        os.environ[type(self)._GLOBAL_PARAMETER_EQUIVALENTS_ENV] = json.dumps(
            normalized, sort_keys=True
        )
        self._global_parameter_equivalents = normalized

    def set_global_parameter_recomputability(
        self, recomputability: Dict[str, bool],
    ) -> None:
        """Bind graph resource names to their cache-miss capability."""

        if any(
            not isinstance(value, bool)
            for value in (recomputability or {}).values()
        ):
            raise ValueError("global-parameter recomputability must be boolean")
        normalized = {
            str(resource_name): value
            for resource_name, value in (recomputability or {}).items()
        }
        type(self)._process_global_parameter_recomputability = dict(normalized)
        os.environ[
            type(self)._GLOBAL_PARAMETER_RECOMPUTABILITY_ENV
        ] = json.dumps(normalized, sort_keys=True)
        self._global_parameter_recomputability = normalized

    def _resolve_global_param_name(self, name: Any) -> Any:
        if not isinstance(name, str):
            return name
        equivalents = getattr(
            self,
            "_global_parameter_equivalents",
            type(self)._process_global_parameter_equivalents,
        )
        return equivalents.get(name, name)

    def _global_param_recomputable(self, name: str) -> bool:
        resolved_name = self._resolve_global_param_name(name)
        recomputability = getattr(
            self,
            "_global_parameter_recomputability",
            type(self)._process_global_parameter_recomputability,
        )
        return bool(recomputability.get(str(resolved_name), False))

    def _to_mm_device(self, device: Any) -> Any:
        """把 client 视角 device 换算成 MM 视角 device（支持 CUDA/NPU）。

        - cpu / ssd / None / 已是 MM 视角 "device:N" → 原样返回；
        - 整数 i / "cuda:i" / "npu:i" / torch.device(cuda|npu, i)
          → 用 _owned_device_keys[i] 映射到物理 ordinal，返回
            ``f"{prefix}:{phys}"``（prefix 为 cuda 或 npu）。
        - 没有 owned 表（老模式）→ 原样返回，client 与 MM 同视角。
        """
        if not self._owned_device_keys:
            return device
        if device is None:
            return device

        # int / 纯数字字符串不携带设备类型，优先从当前进程可见的
        # accelerator 推断，避免 NPU actor 生成不一致的 ``cuda:N`` cache key。
        prefix = "npu" if hasattr(torch, "npu") and torch.npu.is_available() else "cuda"
        if isinstance(device, torch.device):
            if device.type not in ("cuda", "npu"):
                return device  # cpu / meta / 其他保持
            prefix = device.type
            client_ord = device.index if device.index is not None else 0
        elif isinstance(device, int):
            client_ord = device
        elif isinstance(device, str):
            d = device.strip().lower()
            if d in ("cpu", "ssd") or d.startswith("device:"):
                return device
            if d.startswith("cuda") or d.startswith("npu"):
                prefix = "npu" if d.startswith("npu") else "cuda"
                # "cuda"/"npu" 或 "cuda:N"/"npu:N"
                if ":" in d:
                    try:
                        client_ord = int(d.split(":", 1)[1])
                    except ValueError:
                        return device
                else:
                    client_ord = 0
            else:
                # 纯数字字符串
                try:
                    client_ord = int(d)
                except ValueError:
                    return device
        else:
            return device

        if client_ord < 0 or client_ord >= len(self._owned_device_keys):
            raise ValueError(
                f"_to_mm_device: client ordinal {client_ord} 越界，owned={self._owned_device_keys}"
            )

        mm_key = self._owned_device_keys[client_ord]
        if mm_key.startswith("device:"):
            phys = mm_key.split(":", 1)[1]
        else:
            phys = mm_key
        return f"{prefix}:{phys}"

    def has_local_tmp_pool(self, device: Any) -> bool:
        """Return whether this actor can allocate tmp output on ``device``."""
        try:
            device_key = get_device_key(self._to_mm_device(device))
        except (TypeError, ValueError):
            return False
        return device_key in self.local_mem_pool_dict

    def _build_request_data(self, method_name: str, **kwargs) -> dict:
        """构造发送给 MemoryManager 的请求体，并透传当前函数追踪上下文。"""
        # MM APIs historically use all three spellings. Keep the mapping in
        # this one boundary so preprocess, LLM/Diffusion generation, session
        # lifecycle and cleanup cannot accidentally address different pools.
        for key in ("name", "param_name"):
            if key in kwargs:
                kwargs[key] = self._resolve_global_param_name(kwargs[key])
        if "param_names" in kwargs:
            kwargs["param_names"] = [
                self._resolve_global_param_name(name)
                for name in kwargs["param_names"]
            ]
        request_data = {
            "method": method_name,
            "role_name": self.role_name,
            "instance_id": self.instance_id,  # 值为 ip:port
            "params": kwargs,
        }
        function_trace = _function_tracing.current_metadata()
        if function_trace:
            function_trace["request_flow_id"] = uuid.uuid4().hex
            function_trace["response_flow_id"] = uuid.uuid4().hex
            request_data["function_trace"] = function_trace
        return request_data

    def _parse_result(
        self,
        result: Any,
        method_name: str,
        t0: float,
        *,
        raise_on_error: bool = False,
    ) -> Any:
        """Parse one MemoryManager envelope.

        Legacy callers keep receiving ``None`` for an unsuccessful remote
        response.  Strict callers get a typed exception with the original
        response attached, without changing the envelope sent over ZMQ.
        """
        elapsed = (time.monotonic() - t0) * 1000
        if raise_on_error and not isinstance(result, dict):
            raise MemoryManagerProtocolError(
                method_name,
                f"MemoryManager returned a non-mapping response for "
                f"{method_name}: {result!r}",
            )
        if result and result.get("success"):
            queue_ms = result.get("__queue_ms__")
            diagnostics = result.get("__mm_rpc_diagnostics__")
            if diagnostics:
                metric_prefix = f"mm_rpc_{method_name}"
                _timeline_record_value(f"{metric_prefix}_total_ms", elapsed)
                _timeline_record_value(f"{metric_prefix}_zmq_ingress_ms", queue_ms or 0.0)
                for diagnostic_name, diagnostic_value in diagnostics.items():
                    if isinstance(diagnostic_value, (int, float)):
                        _timeline_record_value(
                            f"{metric_prefix}_{diagnostic_name}", diagnostic_value
                        )
                accounted_ms = sum(
                    diagnostics.get(name) or 0.0
                    for name in (
                        "transport_ingress_wait_ms",
                        "event_loop_to_executor_wait_ms",
                        "memory_manager_method_execution_ms",
                    )
                )
                response_return_wait_ms = max(0.0, elapsed - accounted_ms - (queue_ms or 0.0))
                _timeline_record_value(
                    f"{metric_prefix}_response_return_wait_ms", response_return_wait_ms
                )
                slow_threshold_ms = float(os.environ.get("OMNI_FLOW_MM_RPC_SLOW_MS", "20"))
                if (
                    os.environ.get("OMNI_FLOW_MM_RPC_SLOW_LOG", "0") == "1"
                    and elapsed >= slow_threshold_ms
                ):
                    standard_phase_names = {
                        "client_send_to_server_ingress_ms",
                        "transport_ingress_wait_ms",
                        "event_loop_to_executor_wait_ms",
                        "memory_manager_method_execution_ms",
                    }
                    internal_phases = {
                        name: value
                        for name, value in diagnostics.items()
                        if name not in standard_phase_names
                    }
                    logger.info(
                        "[MM RPC latency] method=%s total=%.2fms zmq_ingress=%.2fms "
                        "transport_to_handler=%.2fms executor_queue=%.2fms "
                        "method_execution=%.2fms client_return=%.2fms phases=%s",
                        method_name, elapsed, queue_ms or 0.0,
                        diagnostics.get("transport_ingress_wait_ms") or 0.0,
                        diagnostics.get("event_loop_to_executor_wait_ms") or 0.0,
                        diagnostics.get("memory_manager_method_execution_ms") or 0.0,
                        response_return_wait_ms,
                        internal_phases,
                    )
            _dataflow_logger.debug(
                f"[MemoryManagerClient] request ok  "
                f"role={self.role_name} instance={self.instance_id} "
                f"method={method_name} elapsed={elapsed:.1f}ms "
                f"queue={queue_ms}ms ipc={self._mm_ipc_path}"
            )
            return result.get("result")
        else:
            log = (
                logger.info
                if result.get("error_code") == "request_allocation_cancelled"
                else logger.error
            )
            log(
                f"[MemoryManagerClient] remote result  "
                f"role={self.role_name} instance={self.instance_id} "
                f"method={method_name} elapsed={elapsed:.1f}ms  result={result}"
            )
            if raise_on_error:
                if "success" not in result:
                    raise MemoryManagerProtocolError(
                        method_name,
                        f"MemoryManager response for {method_name} omitted "
                        f"the success flag: {result!r}",
                    )
                raise MemoryManagerRemoteError(method_name, result)
            return None

    def _get_tls_dealer(self) -> "zmq.Socket":
        """返回当前线程独占的 DEALER socket（懒初始化，长连接复用）。

        每次 RPC 不再新建/销毁 socket，避免 libzmq 在高频 attach 路径上触发
        ``Assertion failed: !_sink (src/pipe.cpp:118)``。socket 仅在出错时
        由调用方丢弃（``_drop_tls_dealer``），下次调用会自动重建。
        """
        if self._closed:
            raise RuntimeError("MemoryManagerClient is closed")
        sock = getattr(self._tls, "dealer", None)
        if sock is not None:
            return sock
        ctx = zmq.Context.instance()
        sock = ctx.socket(zmq.DEALER)
        # IDENTITY 包含线程 id + uuid，便于 server 侧日志区分；
        # DEALER 自身不依赖固定 identity 做路由，server 只回原 routing id。
        sock.setsockopt_string(zmq.IDENTITY, f"mmc-{threading.get_ident()}-{uuid.uuid4().hex}")
        # LINGER=0：drop 时立即关闭，不阻塞退出。
        sock.setsockopt(zmq.LINGER, 0)
        sock.connect(f"ipc://{self._mm_ipc_path}")
        self._tls.dealer = sock
        self._tls.poller = zmq.Poller()
        self._tls.poller.register(sock, zmq.POLLIN)
        return sock

    def _drop_tls_dealer(self) -> None:
        """关闭并清空当前线程的 DEALER socket。"""
        tls = getattr(self, "_tls", None)
        if tls is None:
            return
        sock = getattr(tls, "dealer", None)
        if sock is not None:
            try:
                sock.close(linger=0)
            except Exception:
                pass
        tls.dealer = None
        tls.poller = None

    def _send_request_direct_sync(
        self,
        method_name: str,
        http_timeout: float = _MM_RPC_DEFAULT_TIMEOUT_S,
        *,
        _raise_on_error: bool = False,
        **kwargs,
    ) -> Any:
        """走纯同步 ZMQ IPC 通道发送请求，不依赖任何 asyncio loop。

        使用 thread-local 长连接 DEALER socket 复用，避免每次 RPC 新建 socket
        在 libzmq 内部触发 pipe attach 竞态。线程安全（每线程独占 socket）。
        """
        t0 = time.monotonic()
        request_data = self._build_request_data(method_name, **kwargs)
        function_trace = request_data.get("function_trace") or {}
        request_flow_id = str(function_trace.get("request_flow_id", ""))
        response_flow_id = str(function_trace.get("response_flow_id", ""))
        _function_tracing.record_flow(
            "start",
            request_flow_id,
            f"MM RPC {method_name}",
            {"direction": "request", "method": method_name},
        )
        frame = {
            "__path__": "/request",
            "data": request_data,
            "__ts__": time.time(),
            "__timeout_ms__": float(http_timeout) * 1000.0,
        }
        logger.debug(
            f"[MemoryManagerClient:direct_sync] method={method_name} "
            f"ipc={self._mm_ipc_path}"
        )
        try:
            payload = msgpack.packb(frame, use_bin_type=True)
            timeout_ms = int(http_timeout * 1000)
            sock = self._get_tls_dealer()
            poller = self._tls.poller
            sock.send_multipart([b"", payload])
            socks = dict(poller.poll(timeout=timeout_ms))
            if sock not in socks:
                # 超时：DEALER 上可能还有未读响应正在路上，下次复用同一 socket
                # 会读到上一次的旧响应导致串线。直接 drop 后重建，最稳妥。
                self._drop_tls_dealer()
                raise TimeoutError(
                    f"[direct_sync] IPC request timed out after {http_timeout}s "
                    f"method={method_name}"
                )
            frames = sock.recv_multipart()
            result = msgpack.unpackb(frames[-1], raw=False)
            _function_tracing.record_flow(
                "end",
                response_flow_id,
                f"MM RPC {method_name}",
                {"direction": "response", "method": method_name},
            )
        except TimeoutError as exc:
            elapsed = (time.monotonic() - t0) * 1000
            logger.error(
                f"[MemoryManagerClient:direct_sync] request failed "
                f"method={method_name} elapsed={elapsed:.1f}ms error=timeout"
            )
            if _raise_on_error:
                raise MemoryManagerTransportError(
                    method_name,
                    f"MemoryManager transport timed out for {method_name} "
                    f"after {http_timeout}s",
                ) from exc
            return None
        except Exception as exc:
            elapsed = (time.monotonic() - t0) * 1000
            logger.error(
                f"[MemoryManagerClient:direct_sync] request failed "
                f"method={method_name} elapsed={elapsed:.1f}ms error={exc}"
            )
            # 任意 zmq / msgpack 异常都丢弃 socket，下一次调用重建。
            self._drop_tls_dealer()
            if _raise_on_error:
                raise MemoryManagerTransportError(
                    method_name,
                    f"MemoryManager transport failed for {method_name}: {exc}",
                ) from exc
            return None
        return self._parse_result(
            result,
            method_name,
            t0,
            raise_on_error=_raise_on_error,
        )

    def _send_request(
        self,
        method_name: str,
        http_timeout: float = _MM_RPC_DEFAULT_TIMEOUT_S,
        **kwargs,
    ) -> Any:
        """向 MemoryManager 发送同步请求，始终走纯同步 IPC 通道。

        不依赖任何 asyncio loop，可在任意线程（含 IO loop 线程、worker loop
        线程、线程池 worker）安全调用，无需关心调用上下文。

        Args:
            method_name:  要调用的方法名
            http_timeout: 超时时间（秒）
            **kwargs:     传递给方法的参数

        Returns:
            服务端返回的 result 值；出错时返回 None
        """
        return self._send_request_direct_sync(method_name, http_timeout, **kwargs)

    def _send_request_strict(
        self,
        method_name: str,
        http_timeout: float = _MM_RPC_DEFAULT_TIMEOUT_S,
        **kwargs,
    ) -> Any:
        """Send one RPC while preserving transport and remote failures."""
        return self._send_request_direct_sync(
            method_name,
            http_timeout,
            _raise_on_error=True,
            **kwargs,
        )

    def get_transfer_session_id(self) -> str:
        result = self._send_request(
            "transfer_session_id",
        )
        logger.info(f"get_transfer_session_id result: {result}")
        if result is None:
            raise Exception("get_transfer_session_id result is None")
        return result

    def get_all_buffer_tensor(self, devices=None):
        """Get all buffer pointers.

        将 IpcMeta 对象通过 setattr 直接挂载到 tensor 上（__ipc_meta__）。
        wrap_output_for_return 通过 buffer_v.__ipc_meta__.server_data_ptr 即可直接
        得到服务端基址，无需额外的地址映射表。
        """
        result = self._send_request(
            "get_all_buffer_tensor",
            http_timeout=_metadata_rpc_timeout_s(),
            devices=devices,
        )
        if result is None:
            raise Exception("get_all_buffer_tensor result is None")
        ret_tensor = {}
        remap = getattr(self, "_mm_to_client_ordinal_remap", None) or None
        for k, v in result.items():
            meta_dicts = v.get("chunks") if "chunks" in v else [v]
            tensors = []
            for meta_dict in meta_dicts:
                ipc = IpcMeta.from_dict(meta_dict)
                tensor = ipc.to_tensor(device_remap=remap)
                setattr(tensor, "__ipc_meta__", ipc)
                setattr(
                    tensor,
                    "__transfer_registration_regions__",
                    tuple(
                        (int(ptr), int(size))
                        for ptr, size in meta_dict.get(
                            "transfer_registration_regions", ()
                        )
                    ),
                )
                tensors.append(tensor)
            ret_tensor[k] = (
                tensors[0]
                if len(tensors) == 1
                else ChunkedTensorBuffer(
                    tensors,
                    v.get("chunk_stride", v["chunk_size"]),
                    v["total_size_bytes"],
                )
            )
            logger.debug(f"[buffer] {k}: {len(tensors)} physical chunk(s)")
        return ret_tensor

    def create_output(self, param_name, req_id, shape, dtype, device, session_id=None,
                      cache_key=None, query_only=False):
        """Create output buffer.

        cache_key（可选）：启用底层内存池的 LRU 缓存。
          * 命中：复用已缓存（仍在 LRU 中）的内存块，返回的 tensor 已包含上次写入的
            数据，调用方可跳过重复计算/写入。返回的 alloc_info 带 ``cache_hit=True``
            及发布时存入的 ``aux``。
          * 未命中：正常分配一个普通块。该 cache_key 块**不会**自动入缓存——需调用方
            写好数据后显式调用 ``publish_output`` 发布（两步流程）。

        query_only（可选，仅配合 cache_key）：只查 LRU 不分配。命中返回缓存块；
          未命中**不分配**，返回 ``(None, None)``。用于"先探命中、未命中再 forward 后
          发布"的两步流程——未命中时调用方尚不知输出 shape，故 shape/dtype 可传 None。

        返回值
        ------
        * ``cache_key is None``（默认）：返回 tensor（向后兼容）。
        * ``cache_key is not None``：返回 ``(tensor, alloc_info)`` 二元组——
          alloc_info 携带 ``cache_hit`` 与 ``aux``。``query_only`` 未命中时为
          ``(None, None)``。

        非 query_only 时 tensor 上挂载 ``__cache_hit__`` 属性供后续读取。
        """
        replica_devices = None
        if device == ACCELERATOR_REPLICAS_DEVICE:
            replica_devices = [
                key for key in self._writer_device_keys if key != "cpu"
            ]
            if not replica_devices:
                raise RuntimeError(
                    f"{ACCELERATOR_REPLICAS_DEVICE} requires an "
                    "accelerator-owned client"
                )
        elif isinstance(device, (list, tuple)):
            replica_devices = list(device)
            if not replica_devices:
                raise ValueError("output replica device list must not be empty")

        if replica_devices is not None:
            if cache_key is not None or query_only:
                raise ValueError(
                    "replicated output construction does not support cache lookup"
                )
            replica_group = ":".join(
                (
                    str(getattr(self, "role_name", "unknown-role")),
                    str(getattr(self, "instance_id", "unknown-instance")),
                    str(session_id or ""),
                    str(req_id),
                    str(param_name),
                    uuid.uuid4().hex,
                )
            )
            unique_devices = []
            seen = set()
            for replica_device in replica_devices:
                physical = str(self._to_mm_device(replica_device))
                if physical in seen:
                    continue
                seen.add(physical)
                unique_devices.append(replica_device)
            if os.getenv(
                "OMNI_FLOW_TENSOR_TRANSPORT_PROFILE", ""
            ).strip().lower() in {"1", "true", "yes", "on"}:
                logger.info(
                    "[tensor_transport] create_replicas name=%s group=%s "
                    "devices=%s",
                    param_name,
                    replica_group,
                    [str(self._to_mm_device(item)) for item in unique_devices],
                )
            replicas = tuple(
                self.create_output(
                    param_name,
                    req_id,
                    shape,
                    dtype,
                    replica_device,
                    session_id=session_id,
                )
                for replica_device in unique_devices
            )
            return TensorReplicaSet(
                replicas,
                group_id=replica_group,
            )

        result = self._send_request(
            "create_output",
            param_name=param_name,
            req_id=req_id,
            shape=shape,
            dtype=str(dtype),
            device=self._to_mm_device(device),
            session_id=session_id,
            cache_key=cache_key,
            query_only=query_only,
        )
        if result is None:
            return (None, None) if cache_key is not None else None
        alloc_info = AllocationInfo.from_json(result)
        assert alloc_info.tensor_name in self.local_mem_pool_dict, f"{alloc_info.tensor_name} not in {self.local_mem_pool_dict.keys()}"
        buffer_tensor = self.local_mem_pool_dict[alloc_info.tensor_name]
        tensor = get_tensor_from_buffer(buffer_tensor, alloc_info)
        # 命中标记：透传底层 pool 的 cache_hit，挂到 tensor 上供调用方读取。
        cache_hit = bool(getattr(alloc_info, "cache_hit", False))
        setattr(tensor, "__cache_hit__", cache_hit)
        # 传了 cache_key 即表示调用方关心命中结果，返回 (tensor, alloc_info)。
        if cache_key is not None:
            return tensor, alloc_info
        return tensor

    def create_outputs(self, outputs):
        """Allocate ordinary output tensors with one transport round trip.

        ``outputs`` is an ordered sequence of ``create_output`` keyword
        mappings.  Cache lookup and replica construction deliberately remain
        single-output operations with their existing richer return contracts.
        """
        if not isinstance(outputs, (list, tuple)) or not outputs:
            raise ValueError("create_outputs requires a non-empty output list")
        normalized = []
        required = {"param_name", "req_id", "shape", "dtype", "device"}
        optional = {"session_id"}
        for index, raw in enumerate(outputs):
            if not isinstance(raw, dict):
                raise TypeError(
                    f"create_outputs item {index} must be a mapping"
                )
            missing = required - set(raw)
            unknown = set(raw) - required - optional
            if missing or unknown:
                raise ValueError(
                    f"invalid create_outputs item {index}: "
                    f"missing={sorted(missing)} unknown={sorted(unknown)}"
                )
            device = raw["device"]
            if device == ACCELERATOR_REPLICAS_DEVICE or isinstance(
                device, (list, tuple)
            ):
                raise ValueError(
                    "create_outputs does not accept replicated output devices"
                )
            normalized.append({
                "param_name": self._resolve_global_param_name(raw["param_name"]),
                "req_id": raw["req_id"],
                "shape": raw["shape"],
                "dtype": str(raw["dtype"]),
                "device": self._to_mm_device(device),
                "session_id": raw.get("session_id"),
            })
        result = self._send_request("create_outputs", outputs=normalized)
        if result is None or len(result) != len(normalized):
            raise RuntimeError(
                "MemoryManager create_outputs returned an incomplete result"
            )
        tensors = []
        for raw_info in result:
            alloc_info = AllocationInfo.from_json(raw_info)
            if alloc_info.tensor_name not in self.local_mem_pool_dict:
                raise KeyError(
                    f"{alloc_info.tensor_name} not in local memory pools"
                )
            tensor = get_tensor_from_buffer(
                self.local_mem_pool_dict[alloc_info.tensor_name], alloc_info
            )
            setattr(tensor, "__cache_hit__", False)
            tensors.append(tensor)
        return tensors

    def publish_output(self, param_name, req_id, device, cache_key, session_id=None, aux=None):
        """把先前 create_output（普通块）写好数据的输出发布进 LRU 缓存。

        两步发布流程的第二步：先 ``create_output``（不带 cache_key）分配普通块并写入
        forward 结果，再调用本方法把它登记为 ``cache_key`` 的缓存项，供后续同 key 命中
        复用。服务端通过 rid_record 定位该次分配（按 param_name/req_id/device）。

        Returns: 服务端 ``publish_output`` 的返回值（True 成功 / False 未找到分配）。
        """
        return self._send_request(
            "publish_output",
            param_name=param_name,
            req_id=req_id,
            device=self._to_mm_device(device),
            session_id=session_id,
            cache_key=cache_key,
            aux=aux,
        )


    def wrap_output_for_return(self, param_dict: Dict[str, Any]) -> Dict[str, List[AllocationInfo]]:
        """将 Tensor 和 JSON-like 控制值包装为 AllocationInfo 列表。

        对于位于共享内存池中的 Tensor，记录其在 buffer 内的 offset/size；
        对于非 Tensor 值（标量、列表、None），将 value 直接嵌入 AllocationInfo.value。
        返回 Dict[str, List[AllocationInfo]]，与 copy_output_to_input 的返回类型保持一致。

        调用方（role.py）需通过 alloc_info_list_to_tensor_meta 将结果转换为
        Dict[str, List[TensorMeta]] 后再发给下游。
        """
        ret_dict: Dict[str, List[AllocationInfo]] = {}
        for k, v in param_dict.items():
            if isinstance(v, TensorReplicaSet):
                replica_infos: List[AllocationInfo] = []
                expected = None
                for replica_index, replica in enumerate(v.replicas):
                    if not isinstance(replica, torch.Tensor):
                        raise TypeError(
                            f"TensorReplicaSet {k!r} member {replica_index} "
                            "must be a torch.Tensor"
                        )
                    signature = (tuple(replica.shape), replica.dtype)
                    if expected is None:
                        expected = signature
                    elif signature != expected:
                        raise ValueError(
                            f"TensorReplicaSet {k!r} members must share shape/dtype"
                        )
                    wrapped = self.wrap_output_for_return({k: replica})[k]
                    if len(wrapped) != 1:
                        raise RuntimeError("one tensor must produce one allocation")
                    replica_infos.append(replace(
                        wrapped[0],
                        replica_group=v.group_id,
                        replica_index=replica_index,
                    ))
                ret_dict[k] = replica_infos
            elif isinstance(v, torch.Tensor):
                alloc_info = None
                for buffer_k, buffer_v in self.local_mem_pool_dict.items():
                    offset = locate_ptr_in_buffer(buffer_v, v.data_ptr(), v.nbytes)
                    if offset is not None:
                        alloc_info = AllocationInfo(
                            tensor_name=buffer_k,
                            offset=offset,
                            size=v.nbytes,
                            dtype=v.dtype,
                            shape=tuple(v.shape),
                        )
                        break
                if alloc_info is not None:
                    ret_dict[k] = [alloc_info]
                    continue
                # Tensor 不在共享内存池中，将值内联到 AllocationInfo.value
                # 诊断：说明为何无法零拷贝——tensor 的地址范围不在任何已映射的 pool 内
                v_start = v.data_ptr()
                v_end = v_start + v.nbytes
                pool_ranges = {
                    bk: (bv.ranges() if isinstance(bv, ChunkedTensorBuffer)
                         else [(bv.data_ptr(), bv.data_ptr() + bv.nbytes)])
                    for bk, bv in self.local_mem_pool_dict.items()
                }
                logger.warning(
                    f"wrap_output_for_return: key={k!r} tensor NOT in any shared pool "
                    f"(no zero-copy possible). "
                    f"tensor=[{v_start:#x}, {v_end:#x}) nbytes={v.nbytes} "
                    f"dtype={v.dtype} shape={tuple(v.shape)} "
                    f"pool_ranges={pool_ranges}. "
                    f"Falling back to inline value (tolist). "
                    f"Fix: use memory_manager_client.create_output() to allocate the tensor "
                    f"inside the shared pool before writing data."
                )
                ret_dict[k] = [
                    AllocationInfo(
                        tensor_name="",
                        offset=0,
                        size=v.nbytes,
                        dtype=v.dtype,
                        shape=tuple(v.shape),
                        value=v.tolist(),
                    )
                ]
            elif isinstance(v, Mapping):
                ret_dict[k] = [
                    AllocationInfo(
                        tensor_name="",
                        offset=0,
                        size=None,
                        dtype="json",
                        shape=(),
                        value=dict(v),
                    )
                ]
            elif isinstance(v, (bool, int, float, str)):
                if isinstance(v, bool):
                    dtype = torch.bool
                elif isinstance(v, int):
                    dtype = torch.int64
                elif isinstance(v, float):
                    dtype = torch.float32
                else:
                    dtype = "str"
                ret_dict[k] = [
                    AllocationInfo(
                        tensor_name="",
                        offset=0,
                        size=None,
                        dtype=str(dtype),
                        shape=(),
                        value=v,
                    )
                ]
            elif isinstance(v, (list, tuple)):
                v = list(v)
                if all(isinstance(x, bool) for x in v):
                    dtype = torch.bool
                elif all(isinstance(x, int) and not isinstance(x, bool) for x in v):
                    dtype = torch.int64
                elif all(isinstance(x, float) for x in v):
                    dtype = torch.float32
                elif all(isinstance(x, str) for x in v):
                    dtype = "str"
                else:
                    dtype = "json"
                ret_dict[k] = [
                    AllocationInfo(
                        tensor_name="",
                        offset=0,
                        size=None,
                        dtype=str(dtype),
                        shape=(len(v),),
                        value=v,
                    )
                ]
            elif v is None:
                ret_dict[k] = [
                    AllocationInfo(
                        tensor_name="",
                        offset=0,
                        size=None,
                        dtype="None",
                        shape=(0,),
                        value=None,
                    )
                ]
            else:
                assert False, f"Unsupported type {type(v)} for {k}"
        return ret_dict

    def alloc_info_list_to_tensor_meta(self, param_dict: Dict[str, List[AllocationInfo]]) -> Dict[str, List[TensorMeta]]:
        """将 wrap_output_for_return 返回的 Dict[str, List[AllocationInfo]] 转换为
        Dict[str, List[TensorMeta]]，供 _parse_and_send_one_request 使用。

        - AllocationInfo.tensor_name 非空 → 位于共享内存池，计算服务端 RDMA 地址。
        - AllocationInfo.tensor_name 为空（value 不为 None）→ 内联值，直接构造 TensorMeta.value。
        - AllocationInfo.dtype == "None" → 空/None 值，构造对应的占位 TensorMeta。
        """
        ret_dict: Dict[str, List[TensorMeta]] = {}
        for k, alloc_info_list in param_dict.items():
            ret_dict[k] = []
            for alloc_info in alloc_info_list:
                if alloc_info.dtype == "None":
                    # None 占位值
                    ret_dict[k].append(
                        TensorMeta(
                            shape=(0,),
                            dtype="None",
                            device="cpu",
                            value="None",
                            source_ip=self.ip,
                            is_tensor=False,
                        )
                    )
                elif alloc_info.tensor_name:
                    # 位于共享内存池 → 转为 RDMA TensorMeta（可能走零拷贝 add_ref 路径）
                    buffer_v = self.local_mem_pool_dict[alloc_info.tensor_name]

                    # ── 小 tensor 降级为内联值传输（方向B）────────────────────
                    # CPU 池且字节数小于阈值：本机零拷贝读出 → tolist 内联，随 zmq 帧
                    # 送对端，跳过一趟 RDMA。**关键**：保留 is_tensor=True——它表示"本质
                    # 是 tensor，只是用 value 内联传输"，接收侧 copy_output_to_input 会据此
                    # **申请 MM 临时 tensor 重建**（写回 value），使下游 get_real_tensor
                    # 仍拿到 torch.Tensor（与大 tensor 走 RDMA 的类型对称，不会 tensor→list）。
                    # GPU 池不走此路（读需 D2H、下游多需 GPU 常驻）；size 未知也跳过。
                    if (INLINE_COPY_MAX_BYTES > 0
                            and alloc_info.size is not None
                            and alloc_info.size < INLINE_COPY_MAX_BYTES
                            and get_device_key(str(buffer_v.device)) == get_device_key("cpu")):
                        try:
                            _t = get_tensor_from_buffer(buffer_v, alloc_info)
                            _inline_val = _t.tolist()
                            ret_dict[k].append(
                                TensorMeta(
                                    shape=alloc_info.shape,
                                    dtype=str(alloc_info.dtype),
                                    device="cpu",
                                    value=_inline_val,
                                    source_ip=self.ip,
                                    is_tensor=True,   # 本质是 tensor，接收侧据此重建
                                    replica_group=alloc_info.replica_group,
                                    replica_index=alloc_info.replica_index,
                                )
                            )
                            continue
                        except Exception as _e:
                            logger.warning(
                                f"alloc_info_list_to_tensor_meta: inline small tensor "
                                f"failed for key={k!r} (size={alloc_info.size}): {_e}; "
                                f"fallback to RDMA path"
                            )

                    source_ptr = server_data_ptr_from_buffer(buffer_v, alloc_info.offset)
                    source_transfer_chunk_lengths = (
                        transfer_chunk_lengths_for_server_range(
                            buffer_v, source_ptr, alloc_info.size
                        )
                    )
                    logger.debug(
                        f"alloc_info_list_to_tensor_meta: key={k!r} pool-based TensorMeta "
                        f"tensor_name={alloc_info.tensor_name!r} offset={alloc_info.offset} "
                        f"source_ptr={source_ptr:#x} size={alloc_info.size} "
                        f"shape={alloc_info.shape} dtype={alloc_info.dtype}. "
                        f"Downstream copy_output_to_input will attempt zero-copy add_ref."
                    )
                    # buffer_v.device 是 client 进程视角（CUDA_VISIBLE_DEVICES 下的 ordinal）；
                    # 下游接收方可能与本 client 持有不同的卡集合，统一改用 MM 视角的物理 ordinal
                    # 字符串，让接收方按自己的 owned 表再映射一次回各自的 client 视角。
                    ret_dict[k].append(
                        TensorMeta(
                            shape=alloc_info.shape,
                            dtype=alloc_info.dtype,
                            device=str(self._to_mm_device(buffer_v.device)),
                            source_ptr=source_ptr,
                            source_ip=self.ip,
                            is_tensor=True,
                            transfer_session_id=self.transfer_session_id,
                            source_transfer_chunk_lengths=(
                                source_transfer_chunk_lengths
                            ),
                            replica_group=alloc_info.replica_group,
                            replica_index=alloc_info.replica_index,
                        )
                    )
                else:
                    # 内联 Python 值和非池 Tensor 都携带 value，但二者必须保持类型
                    # 语义：wrap_output_for_return 为 Tensor 保留了 nbytes(size)，而
                    # Python 标量/list 的 size 为 None。前者标记 is_tensor=True，接收
                    # 侧会在本地池中重建 Tensor；后者仍直接返回 Python 值，避免
                    # output_tokens 等普通 list 产生无意义的内存申请。
                    is_inline_tensor = alloc_info.size is not None
                    ret_dict[k].append(
                        TensorMeta(
                            shape=alloc_info.shape,
                            dtype=str(alloc_info.dtype),
                            device="cpu",
                            value=alloc_info.value,
                            source_ip=self.ip,
                            is_tensor=is_inline_tensor,
                            replica_group=alloc_info.replica_group,
                            replica_index=alloc_info.replica_index,
                        )
                    )
        if os.getenv(
            "OMNI_FLOW_TENSOR_TRANSPORT_PROFILE", ""
        ).strip().lower() in {"1", "true", "yes", "on"}:
            for name, metas in ret_dict.items():
                groups = {
                    str(item.replica_group)
                    for item in metas
                    if item.replica_group
                }
                for group in sorted(groups):
                    resources = [
                        {
                            "device": get_device_key(item.device),
                            "source_ptr": (
                                None
                                if item.source_ptr is None
                                else f"{int(item.source_ptr):#x}"
                            ),
                            "replica_index": item.replica_index,
                        }
                        for item in metas
                        if item.replica_group == group
                    ]
                    logger.info(
                        "[tensor_transport] publish_replicas name=%s group=%s "
                        "resources=%s",
                        name,
                        group,
                        resources,
                    )
        return ret_dict

    def _resolve_input_residency(self, residency: Any) -> Any:
        """Resolve a graph residency contract to one MM-visible pool key."""
        if residency == "cpu":
            return "cpu"
        if residency != "accelerator":
            raise ValueError(f"unsupported input residency {residency!r}")
        if not self._target_device_keys or self._target_device_keys == ["cpu"]:
            raise RuntimeError(
                "input residency 'accelerator' requires an accelerator owned by "
                "the consumer"
            )
        # Role-local device 0 is the primary ingress device. _target_device_keys
        # already contains the MM/physical key selected by the launcher.
        return self._target_device_keys[0]

    def _rebuild_inline_tensor(
        self, param_name, req_id, session_id, item: TensorMeta, *, device="cpu"
    ) -> AllocationInfo:
        """方向B：把内联传输的真 tensor（is_tensor=True + value）在**本地**重建为
        池内 tensor，返回其 AllocationInfo（tensor_name 非空）。

        与 server 端 copy_output_to_input 的内联分支对称（memory_pool.py:1398-1406）：
        申请 MM 临时 tensor → 按 value 写入 → 得到池内块。下游 get_real_tensor 据此
        返回 torch.Tensor（不再是 list），与大 tensor 走 RDMA 的类型一致。全程本地，
        不发 copy RPC。
        """
        dtype_str = str(item.dtype)
        torch_dtype = getattr(torch, dtype_str.replace("torch.", ""))
        shape = tuple(item.shape) if item.shape else (len(item.value),) if isinstance(item.value, list) else ()
        # 申请消费契约指定的池内 tensor。
        tensor = self.create_output(
            param_name=param_name, req_id=req_id,
            shape=shape, dtype=torch_dtype, device=device, session_id=session_id,
        )
        # 写回 value（list/标量 → tensor）
        val = item.value
        src = torch.tensor(val, dtype=torch_dtype, device=tensor.device)
        tensor.view(-1)[:] = src.view(-1)
        if tensor.device.type != "cpu":
            torch.get_device_module(tensor.device).synchronize(tensor.device)
        # 用 wrap_output_for_return 把池内 tensor 转成 AllocationInfo（tensor_name 非空，
        # get_real_tensor 会据此返回 torch.Tensor 视图）。
        alloc = self.wrap_output_for_return({param_name: tensor})[param_name][0]
        return alloc

    def copy_output_to_input(
        self,
        req_id,
        session_id,
        parameters: Dict[str, List[TensorMeta]],
        target_residencies: Optional[Dict[str, str]] = None,
    ) -> Dict[str, List[AllocationInfo]]:
        """Copy output parameters to input for the next iteration"""
        target_residencies = dict(target_residencies or {})
        target_devices = {
            key: self._resolve_input_residency(target_residencies.get(key, "cpu"))
            for key in parameters
        }
        # Call through the implementation class so lightweight clients that
        # bind only the public conversion methods keep working unchanged.
        parameters = MemoryManagerClient._select_tensor_meta_replicas(
            self, parameters, target_devices
        )
        ret_dict = {}
        # 按服务端期望格式：Dict[str, List[TensorMeta_dict]]，仅发送需要远端分配的项
        # 本地可直接构造的（有 value 且非 tensor）先填入 ret_dict，记录其 idx 占位
        local_filled: Dict[str, List[int]] = {}   # key -> 已本地处理的 idx 列表
        parameters_to_send: Dict[str, List[dict]] = {}  # 发送给服务端的格式
        # 同时记录发送的 item 对应原始 idx，用于回填
        send_idx_map: Dict[str, List[int]] = {}   # key -> 发送顺序对应的原始 idx

        for k, v in parameters.items():
            ret_dict[k] = [None] * len(v)
            local_filled[k] = []
            parameters_to_send[k] = []
            send_idx_map[k] = []
            for idx, item in enumerate(v):
                if item.value is not None and not item.is_tensor:
                    # 本质非 tensor（标量 / list，如 output_tokens）：数据在 value 里，
                    # 本地直接构造 AllocationInfo（get_real_tensor 会返回原 Python 值），
                    # 不需要远端分配、不申请 MM。
                    alloc_info = AllocationInfo(tensor_name="", offset=0, size=None, dtype=item.dtype, shape=item.shape, value=item.value)
                    if alloc_info.dtype == "None" and alloc_info.value == "None":
                        alloc_info.value = None
                    ret_dict[k][idx] = alloc_info
                    local_filled[k].append(idx)
                elif item.value is not None and item.is_tensor:
                    # 本质是 tensor、但用 value 内联传输（方向B：发送侧短 tensor 降级）。
                    # 接收侧**申请 MM 临时 tensor 重建**：写回 value → 得到池内 tensor 的
                    # AllocationInfo，使下游 get_real_tensor 拿到 torch.Tensor（与大 tensor
                    # 走 RDMA 的类型对称，避免 tensor→list）。重建在本地完成，仍不发 RPC。
                    try:
                        rebuilt = self._rebuild_inline_tensor(
                            k, req_id, session_id, item, device=target_devices[k])
                        ret_dict[k][idx] = rebuilt
                        local_filled[k].append(idx)
                    except Exception as _e:
                        logger.warning(
                            f"[copy_output_to_input] rebuild inline tensor failed "
                            f"key={k!r} shape={item.shape} dtype={item.dtype}: {_e}; "
                            f"fallback to remote RDMA path"
                        )
                        parameters_to_send[k].append(item.to_dict())
                        send_idx_map[k].append(idx)
                else:
                    parameters_to_send[k].append(item.to_dict())
                    send_idx_map[k].append(idx)

        # 过滤掉没有需要远端分配项的 key
        parameters_to_send = {k: v for k, v in parameters_to_send.items() if v}
        send_idx_map = {k: v for k, v in send_idx_map.items() if v}

        def release_partial_allocations() -> None:
            release = getattr(self, "release_tmp_cache", None)
            if not callable(release):
                return
            try:
                release(req_id=req_id, session_id=session_id)
            except Exception:
                logger.exception(
                    "failed to release partial copy_output_to_input allocations "
                    "req_id=%s session_id=%s",
                    req_id,
                    session_id,
                )

        if parameters_to_send:
            _t_rpc0 = time.monotonic()
            # 统计需要远端 RDMA copy 的 item 数量与 shape（深挖 copy 耗时来源）
            _n_send = sum(len(v) for v in parameters_to_send.values())
            result = self._send_request(
                "copy_output_to_input",
                http_timeout=_MM_DATA_TRANSFER_RPC_TIMEOUT_S,
                req_id=req_id,
                session_id=session_id,
                parameters=parameters_to_send,
                target_devices={key: target_devices[key] for key in parameters_to_send},
            )
            _dt_rpc = (time.monotonic() - _t_rpc0) * 1000.0
            if _dt_rpc >= 1.0:
                _send_shapes = {
                    k: [it.get("shape") for it in v]
                    for k, v in parameters_to_send.items()
                }
                logger.info(
                    f"[copy_output_to_input.rpc.perf] req_id={req_id} "
                    f"remote_keys={len(parameters_to_send)} remote_items={_n_send} "
                    f"rpc={_dt_rpc:.2f}ms shapes={_send_shapes}"
                )
            if result is None:
                # 服务端可能已经完成部分分配；主动释放该 rid，且绝不返回含 None 的半成品。
                release_partial_allocations()
                raise RuntimeError(
                    f"copy_output_to_input failed for req_id={req_id}, session_id={session_id}"
                )
            # 服务端返回 Dict[str, List[AllocationInfo_dict]]。要求精确响应，避免
            # 部分分配被当成成功并把 None 占位传播到模型层。
            if not isinstance(result, Mapping) or set(result) != set(send_idx_map):
                release_partial_allocations()
                raise RuntimeError(
                    "copy_output_to_input returned an incomplete key set"
                )
            try:
                for k, orig_idxs in send_idx_map.items():
                    alloc_list = result[k]
                    if (
                        not isinstance(alloc_list, (list, tuple))
                        or len(alloc_list) != len(orig_idxs)
                    ):
                        raise ValueError(
                            f"key {k!r} returned {len(alloc_list)} allocations; "
                            f"expected {len(orig_idxs)}"
                        )
                    for orig_idx, alloc_info_json in zip(
                        orig_idxs, alloc_list, strict=True
                    ):
                        ret_dict[k][orig_idx] = AllocationInfo.from_json(
                            alloc_info_json
                        )
            except Exception as exc:
                release_partial_allocations()
                raise RuntimeError(
                    "copy_output_to_input returned incomplete allocation metadata"
                ) from exc

        return ret_dict

    def _select_tensor_meta_replicas(
        self,
        parameters: Dict[str, List[TensorMeta]],
        target_devices: Dict[str, str],
    ) -> Dict[str, List[TensorMeta]]:
        """Choose one equivalent source per replica group.

        Preference is exact physical pool, then another device on the same
        MemoryManager host, then a remote source.  Ordinary multi-tensor lists
        have no ``replica_group`` and remain unchanged.
        """

        selected: Dict[str, List[TensorMeta]] = {}
        for name, values in parameters.items():
            groups: Dict[str, List[TensorMeta]] = {}
            order: List[Tuple[str, Any]] = []
            for value in values:
                group = str(value.replica_group or "")
                if not group:
                    order.append(("value", value))
                    continue
                if group not in groups:
                    groups[group] = []
                    order.append(("group", group))
                groups[group].append(value)

            target = get_device_key(target_devices[name])
            result: List[TensorMeta] = []
            for kind, value in order:
                if kind == "value":
                    result.append(value)
                    continue
                candidates = groups[value]

                def score(candidate: TensorMeta) -> Tuple[int, int]:
                    source = get_device_key(candidate.device)
                    same_host = candidate.source_ip == self.ip
                    locality = (
                        0 if same_host and source == target
                        else 1 if same_host
                        else 2
                    )
                    index = candidate.replica_index
                    return locality, int(index) if index is not None else 1 << 30

                chosen = min(candidates, key=score)
                result.append(chosen)
                if os.getenv(
                    "OMNI_FLOW_TENSOR_TRANSPORT_PROFILE", ""
                ).strip().lower() in {"1", "true", "yes", "on"}:
                    logger.info(
                        "[tensor_transport] select_replica name=%s group=%s "
                        "target=%s source=%s source_ip=%s replica_index=%s "
                        "candidates=%d",
                        name,
                        value,
                        target,
                        get_device_key(chosen.device),
                        chosen.source_ip,
                        chosen.replica_index,
                        len(candidates),
                    )
            selected[name] = result
        return selected

    def get_real_tensor(self, param_dict, flatten: bool = False):
        """解码 AllocationInfo 为真实 tensor / 标量。

        入参形态：
          - ``Dict[str, List[AllocationInfo]]`` —— 历史形态，按 key 解码；每个 key
            的内层 list 在 len==1 时退化为单值。
          - ``List[Dict[str, List[AllocationInfo]]]`` —— activate_by wrapper
            的"汇聚桶"形态，外层 list 的每一项对应一个 AND-group 的 input_params。
            * 外层 len==1 时直接把唯一一项当作 dict 解码并返回 dict（与历史调用方
              零差异）；
            * 外层 len>1 时返回 ``List[Dict[...]]``，每项独立解码（默认）。

        Args:
            flatten: 仅对 ``List[Dict[...]]`` 入参生效（``len > 1`` 时）。
                ``True`` 时把所有 dict 合并成一个 ``Dict[str, list]``——同 key
                的 list 用 ``extend`` 合并；不同 dict 之间互斥的 key 各自带过来。
                合并后再做与单 dict 等价的 ``len==1 → 单值``退化。``False``
                （默认）保持外层 list 形态。

                典型用例：``DiffusionSglangBackend.generate_image`` 这类下游不
                关心多 group 区分、只想把汇聚来的多路输入按字段拼平的接口。
        """
        # activate_by 路径：外层是 list[dict[...]]
        if isinstance(param_dict, list):
            if len(param_dict) == 1:
                return self.get_real_tensor(param_dict[0], flatten=flatten)
            if flatten:
                merged: Dict[str, List[AllocationInfo]] = {}
                for item in param_dict:
                    if not isinstance(item, dict):
                        continue
                    for k, v in item.items():
                        if not isinstance(v, list):
                            v = [v]
                        merged.setdefault(k, []).extend(v)
                return self.get_real_tensor(merged, flatten=False)
            return [self.get_real_tensor(item, flatten=False) for item in param_dict]

        ret_tensor_dict = {}
        for k, alloc_info_list in param_dict.items():
            # In-process delivery skips TensorMeta conversion.  Apply the same
            # replica semantics directly to AllocationInfo values, preferring
            # this actor's primary accelerator pool.
            replica_groups = {
                str(item.replica_group)
                for item in alloc_info_list
                if getattr(item, "replica_group", None)
            }
            if replica_groups:
                target = (
                    self._target_device_keys[0]
                    if self._target_device_keys
                    else "cpu"
                )
                picked: List[AllocationInfo] = []
                emitted = set()
                for item in alloc_info_list:
                    group = getattr(item, "replica_group", None)
                    if not group:
                        picked.append(item)
                    elif group not in emitted:
                        candidates = [
                            candidate for candidate in alloc_info_list
                            if getattr(candidate, "replica_group", None) == group
                        ]
                        picked.append(min(
                            candidates,
                            key=lambda candidate: (
                                0 if candidate.tensor_name == target else 1,
                                candidate.replica_index
                                if candidate.replica_index is not None else 1 << 30,
                            ),
                        ))
                        emitted.add(group)
                alloc_info_list = picked
            ret_tensor_dict[k] = []
            for alloc_info in alloc_info_list:
                # None 占位：``wrap_output_for_return`` 对 Python ``None`` 包成
                # AllocationInfo(dtype="None", value=None)，下游 forward 应
                # 直接看到 Python ``None``。不能落到 tensor_name 检查分支
                # （tensor_name="" 不在内存池里、会 assert 失败）。
                if str(alloc_info.dtype) == "None":
                    ret_tensor_dict[k].append(None)
                    continue
                if alloc_info.value is not None:
                    ret_tensor_dict[k].append(alloc_info.value)
                else:
                    assert alloc_info.tensor_name in self.local_mem_pool_dict, f"{alloc_info.tensor_name} not in {self.local_mem_pool_dict.keys()}"
                    buffer_tensor = self.local_mem_pool_dict[alloc_info.tensor_name]
                    tensor = get_tensor_from_buffer(buffer_tensor, alloc_info)
                    ret_tensor_dict[k].append(tensor)
            if len(ret_tensor_dict[k]) == 1:
                ret_tensor_dict[k] = ret_tensor_dict[k][0]
        return ret_tensor_dict
        

    def cancel_request_allocation(
        self,
        name: str,
        req_id: str,
        session_id: str,
    ) -> Mapping[str, Any]:
        """Cooperatively cancel one active global-page allocation.

        This is a strict control RPC: transport, protocol and remote failures
        remain visible to the caller.  ``signalled=False`` is still a valid
        acknowledgement when the allocation has already completed or exited.
        """
        result = self._send_request_strict(
            "cancel_request_allocation",
            http_timeout=_MM_CONTROL_RPC_TIMEOUT_S,
            name=name,
            req_id=req_id,
            session_id=session_id,
        )
        if (
            not isinstance(result, Mapping)
            or not isinstance(result.get("signalled"), bool)
        ):
            raise MemoryManagerProtocolError(
                "cancel_request_allocation",
                "MemoryManager returned an invalid "
                f"cancel_request_allocation result: {result!r}",
            )
        return result

    def release_tmp_cache(self, req_id, session_id):
        """Release request resources or raise when MM did not acknowledge it."""
        acknowledged = self._send_request(
            "release_tmp_cache",
            req_id=req_id,
            session_id=session_id,
        )
        if acknowledged is not True:
            raise RuntimeError(
                "MemoryManager did not acknowledge release_tmp_cache "
                f"for req_id={req_id}, session_id={session_id}"
            )
        return True

    def reassign_tmp_cache_refs(
        self,
        batch_rid: str,
        member_requests: Sequence[RequestKey],
    ) -> None:
        """将合批临时块的引用转交给各成员请求。"""
        requests = list(member_requests)
        if any(not isinstance(request, RequestKey) for request in requests):
            raise TypeError("member_requests must contain only RequestKey values")
        requests = list(dict.fromkeys(requests))
        self._send_request(
            "reassign_tmp_cache_refs",
            batch_rid=batch_rid,
            member_requests=[{
                "session_id": request.session_id,
                "gc_id": request.gc_id,
            } for request in requests],
        )

    def match_session_prefix(
        self,
        param_name: str,
        session_id: str,
        query_page_ids: List[int],
        truncate_mismatch: bool = False,
        truncate_len: Optional[int] = None,
        check_candidate_groups: bool = True,
    ) -> Dict[str, Any]:
        return self._send_request(
            "match_session_prefix",
            param_name=param_name,
            session_id=session_id,
            query_page_ids=query_page_ids,
            truncate_mismatch=truncate_mismatch,
            truncate_len=truncate_len,
            check_candidate_groups=check_candidate_groups,
        )

    def match_session_prefix_strict(
        self,
        param_name: str,
        session_id: str,
        query_page_ids: Optional[List[int]],
        truncate_mismatch: bool = False,
        truncate_len: Optional[int] = None,
        check_candidate_groups: bool = True,
    ) -> Mapping[str, Any]:
        """Run history prefix control without swallowing RPC failures.

        The legacy facade remains unchanged.  Strict preprocess adapters use
        this sibling so transport/remote failures cannot be mistaken for an
        absent session and so destructive mismatch truncation stays an
        explicit opt-in.
        """

        result = self._send_request_strict(
            "match_session_prefix",
            param_name=param_name,
            session_id=session_id,
            query_page_ids=query_page_ids,
            truncate_mismatch=truncate_mismatch,
            truncate_len=truncate_len,
            check_candidate_groups=check_candidate_groups,
        )
        if not isinstance(result, Mapping):
            raise MemoryManagerProtocolError(
                "match_session_prefix",
                "MemoryManager returned an invalid match_session_prefix "
                f"result: {result!r}",
            )
        return result

    def match_global_page_prefix(
        self,
        param_name: str,
        query_page_ids: List[int],
    ) -> Dict[str, Any]:
        """按内容 page_id 查询全局最长连续可用前缀。"""
        return self._send_request(
            "match_global_page_prefix",
            param_name=param_name,
            query_page_ids=query_page_ids,
        )

    def session_global_params_lifecycle(
        self,
        action: str,
        session_id: str,
        owner_id: str,
        param_names: List[str],
        subscribers: List[Dict[str, Any]],
        ttl_ms: Optional[int] = None,
    ) -> bool:
        """一次 RPC 统一处理 session running 锁与全部 global-param 订阅。"""
        return self._send_request(
            "session_global_params_lifecycle",
            action=action,
            session_id=session_id,
            owner_id=owner_id,
            param_names=list(dict.fromkeys(param_names or [])),
            subscribers=subscribers or [],
            ttl_ms=ttl_ms,
        )

    def purge_session_pages(
        self,
        param_name: str,
        session_id: str,
    ) -> bool:
        """BUG-31 FIX: 清空 Redis 里指定 param_name+session_id 的 pages 列表与 meta。
        stale-check 触发 purge round_info 时同步调用此接口，避免 session_info 残留。"""
        return self._send_request(
            "purge_session_pages",
            param_name=param_name,
            session_id=session_id,
        )

    def purge_session_pages_multi(
        self,
        param_names: List[str],
        session_id: str,
    ) -> Dict[str, bool]:
        """Purge several parameter chains with one RPC when supported.

        Older MemoryManager processes only expose ``purge_session_pages``.
        A rolling upgrade therefore falls back to one request per unique
        parameter when the batch method is unavailable (reported as ``None``
        by :meth:`_send_request`).
        """
        names = list(dict.fromkeys(param_names or []))
        if not names:
            return {}
        result = self._send_request(
            "purge_session_pages_multi",
            param_names=names,
            session_id=session_id,
        )
        if result is not None:
            return result
        return {
            name: bool(self.purge_session_pages(name, session_id))
            for name in names
        }

    @staticmethod
    def _resolve_subscriber_endpoint(
        remote_ip: Optional[str],
        remote_port: Optional[int],
        ip: Optional[str],
        port: Optional[int],
    ) -> Tuple[str, int]:
        """Accept both current ``remote_*`` and legacy ``ip``/``port`` names."""
        if remote_ip is not None and ip is not None and remote_ip != ip:
            raise ValueError("remote_ip and ip identify different endpoints")
        if remote_port is not None and port is not None \
                and int(remote_port) != int(port):
            raise ValueError("remote_port and port identify different endpoints")
        endpoint_ip = remote_ip if remote_ip is not None else ip
        endpoint_port = remote_port if remote_port is not None else port
        if endpoint_ip is None or endpoint_port is None:
            raise TypeError("subscriber endpoint requires an IP address and port")
        return str(endpoint_ip), int(endpoint_port)

    def add_session_subscribers(
        self,
        param_names: List[str],
        session_id: str,
        remote_ip: Optional[str] = None,
        remote_port: Optional[int] = None,
        ipc_path: Optional[str] = None,
        role: Optional[str] = None,
        *,
        ip: Optional[str] = None,
        port: Optional[int] = None,
    ) -> Dict[str, bool]:
        """Register one endpoint for several parameters in one metadata RPC.

        The singular fallback preserves compatibility with MemoryManager
        versions predating the batch endpoint.  Those versions acknowledge a
        successful singular mutation with ``None``, so completion of each RPC
        (rather than its return value) is the compatibility acknowledgement.
        """
        names = list(dict.fromkeys(param_names or []))
        if not names:
            return {}
        endpoint_ip, endpoint_port = self._resolve_subscriber_endpoint(
            remote_ip, remote_port, ip, port,
        )
        result = self._send_request(
            "add_session_subscribers",
            param_names=names,
            session_id=session_id,
            ip=endpoint_ip,
            port=endpoint_port,
            ipc_path=ipc_path,
            role=role,
        )
        if result is not None:
            return result
        for name in names:
            self._send_request(
                "add_session_subscriber",
                param_name=name,
                session_id=session_id,
                ip=endpoint_ip,
                port=endpoint_port,
                ipc_path=ipc_path,
                role=role,
            )
        return {name: True for name in names}

    def remove_session_subscribers(
        self,
        param_names: List[str],
        session_id: str,
        remote_ip: Optional[str] = None,
        remote_port: Optional[int] = None,
        ipc_path: Optional[str] = None,
        role: Optional[str] = None,
        *,
        ip: Optional[str] = None,
        port: Optional[int] = None,
    ) -> Dict[str, bool]:
        """Remove one endpoint from several parameter subscriptions."""
        names = list(dict.fromkeys(param_names or []))
        if not names:
            return {}
        endpoint_ip, endpoint_port = self._resolve_subscriber_endpoint(
            remote_ip, remote_port, ip, port,
        )
        result = self._send_request(
            "remove_session_subscribers",
            param_names=names,
            session_id=session_id,
            ip=endpoint_ip,
            port=endpoint_port,
            ipc_path=ipc_path,
            role=role,
        )
        if result is not None:
            return result
        for name in names:
            self._send_request(
                "remove_session_subscriber",
                param_name=name,
                session_id=session_id,
                ip=endpoint_ip,
                port=endpoint_port,
                ipc_path=ipc_path,
                role=role,
            )
        return {name: True for name in names}

    def get_session_subscribers(
        self,
        param_name: str,
        session_id: str,
    ) -> List[Tuple[str, int]]:
        return self._send_request(
            "get_session_subscribers",
            param_name=param_name,
            session_id=session_id,
        )

    def wait_kv_pages_ready(
        self,
        name: str,
        session_id: str,
        page_ids: List[int],
        timeout: float = 10.0,
    ) -> dict:
        """请求侧 join：等 ``page_ids`` 的全部本地 layout 组合 preload 完成。

        逐层增量 preload 下，decode 角色在真正用 KV 前调用本方法：MM 侧会对每个 page
        主动拉起未预取的组合并阻塞到全部组合就绪（或超时）。返回
        ``{"ready": [...], "timeout": [...]}``。语义见
        :meth:`GlobalParamsPoolMixin.wait_kv_pages_ready`。
        """
        requested_timeout = float(timeout)
        if not math.isfinite(requested_timeout):
            raise ValueError("wait_kv_pages_ready timeout must be finite")
        server_timeout = max(0.0, requested_timeout)
        # _send_request defaults to 5s, which used to cut off the default 10s
        # server wait before it could return its typed timeout result.  Keep a
        # fixed (therefore bounded) transport grace beyond the server budget.
        http_timeout = server_timeout + _KV_PAGES_READY_TRANSPORT_GRACE_S
        return self._send_request(
            "wait_kv_pages_ready",
            name=name,
            session_id=session_id,
            page_ids=page_ids,
            timeout=server_timeout,
            http_timeout=http_timeout,
        )

    def wait_pages_ready_strict(
        self,
        name: str,
        session_id: str,
        page_ids: List[int],
        timeout: float = 10.0,
    ) -> PagesReadyResult:
        """Wait for pages and return a validated result or a typed RPC error.

        This uses the existing ``wait_kv_pages_ready`` wire method.  In
        particular, ``missing`` is computed locally; no response field or
        server capability is added.
        """
        requested_timeout = float(timeout)
        if not math.isfinite(requested_timeout):
            raise ValueError("wait_pages_ready_strict timeout must be finite")
        requested = _input_int_tuple(page_ids, "page_ids")
        server_timeout = max(0.0, requested_timeout)
        response = self._send_request_strict(
            "wait_kv_pages_ready",
            name=name,
            session_id=session_id,
            page_ids=list(requested),
            timeout=server_timeout,
            http_timeout=(
                server_timeout + _KV_PAGES_READY_TRANSPORT_GRACE_S
            ),
        )
        try:
            if not isinstance(response, dict):
                raise TypeError("readiness result must be a mapping")
            ready_value = response["ready"]
            timed_out_value = response["timeout"]
        except (KeyError, TypeError) as exc:
            raise MemoryManagerProtocolError(
                "wait_kv_pages_ready",
                "MemoryManager returned an invalid wait_kv_pages_ready "
                f"result: {response!r}",
            ) from exc

        ready = _strict_int_tuple(
            ready_value, "wait_kv_pages_ready", "ready"
        )
        timed_out = _strict_int_tuple(
            timed_out_value, "wait_kv_pages_ready", "timeout"
        )

        # Count rather than set membership keeps duplicate page ids well
        # defined and detects responses containing pages the caller did not
        # request.  Such an extra page is unsafe to consume and is a protocol
        # error; an omitted page is returned through ``missing``.
        remaining = Counter(requested)
        try:
            for page_id in ready + timed_out:
                if remaining[page_id] <= 0:
                    raise ValueError(
                        f"unrequested or duplicate page id {page_id}"
                    )
                remaining[page_id] -= 1
        except (KeyError, ValueError) as exc:
            raise MemoryManagerProtocolError(
                "wait_kv_pages_ready",
                "MemoryManager readiness result contains an unrequested or "
                f"multiply classified page: {response!r}",
            ) from exc

        missing_list = []
        for page_id in requested:
            if remaining[page_id] > 0:
                missing_list.append(page_id)
                remaining[page_id] -= 1
        return PagesReadyResult(
            ready=ready,
            timed_out=timed_out,
            missing=tuple(missing_list),
        )

    def sync_global_params_page_count(
        self,
        name: str,
        page_size: int,
        device,
        proposed_page_count: int,
        expected_member_count: int = 1,
        member_id: Optional[str] = None,
        wait_timeout: float = 600.0,
        http_timeout: float = 660.0,
    ) -> Dict[str, Any]:
        """跨 role 协商同一 MM/name 的 page_count，**必须**在
        ``alloc_global_params`` 之前调用。SlotsManager 按 name 唯一索引；
        device 只用于区分逻辑 slot 的物理分片/副本参与者。两阶段
        语义：所有 ``expected_member_count`` 个成员到齐后，每个 caller
        都收到 ``min(proposed_i)`` 作为 final page_count。

        典型用法（sglang ``profile_max_num_token`` 阶段）::

            res = mm_client.sync_global_params_page_count(
                name="kv_cache",
                page_size=self.page_size,
                device=f"cuda:{self.gpu_id}",
                proposed_page_count=local_profiled_page_count,
                expected_member_count=N,             # 该 MM/name 的参与者数
                member_id=f"{role_name}:{instance_id}:cuda:{gpu_id}",
            )
            final_page_count = res["page_count"]

        语义见 :meth:`MemoryManager.sync_global_params_page_count`。本接口只
        创建 SlotsManager + LevelStorage 作为 page_count slot，不分配显存。

        Args:
            expected_member_count: 该 MM/name 上预期登记的成员总数。本
                caller 会阻塞到 MM 端 pending_members 达到该数（或 ``wait_timeout``
                超时）。缺省 1 即不阻塞。
            member_id: 成员唯一标识；省略时 MM 端用 ``role:instance:device`` 兜底。
            wait_timeout: MM 端等待其他成员的超时（秒）。
            http_timeout: RPC 整体超时，需 ≥ wait_timeout。

        Returns:
            dict ``{"page_count", "page_size", "was_first", "shrunk",
            "already_allocated", "member_count", "expected_member_count",
            "finalized"}``. Transport and remote failures raise an exception.
        """
        result = self._send_request_strict(
            "sync_global_params_page_count",
            name=name,
            page_size=page_size,
            device=self._to_mm_device(device),
            proposed_page_count=proposed_page_count,
            expected_member_count=expected_member_count,
            member_id=member_id,
            wait_timeout=wait_timeout,
            recomputable=self._global_param_recomputable(name),
            http_timeout=http_timeout,
        )
        if not isinstance(result, dict):
            raise MemoryManagerProtocolError(
                "sync_global_params_page_count",
                "MemoryManager returned a non-object page-count response",
            )
        try:
            member_count = int(result["member_count"])
            finalized_expected = int(result["expected_member_count"])
        except (KeyError, TypeError, ValueError) as exc:
            raise MemoryManagerProtocolError(
                "sync_global_params_page_count",
                "MemoryManager returned incomplete page-count quorum metadata",
            ) from exc
        if (
            result.get("finalized") is not True
            or member_count < finalized_expected
            or finalized_expected < int(expected_member_count)
        ):
            raise MemoryManagerProtocolError(
                "sync_global_params_page_count",
                "MemoryManager page-count negotiation did not reach quorum: "
                f"members={member_count}/{finalized_expected}",
            )
        return result

    def alloc_global_params(self,
        name: str,
        sub_names_list: List[List[str]],
        page_count: int,
        page_size: int,
        mid_shape: Tuple[int, ...],
        slice_names_list: List[List[str]],
        post_shape: Tuple[int, ...],
        dtype: torch.dtype, 
        device,
        first_n_token_for_dummy_output=0,
        sliding_window_size=-1,
        reuse: bool = True) -> Tuple[torch.Tensor, int]:
        """Allocate static global parameters.

        Returns:
            (tensor, actual_page_count): The allocated/reused tensor and its actual page_count.
            When reuse=True the returned actual_page_count may differ from the requested page_count.
        """
        logger.info(f"Allocating global parameters: {name}, {sub_names_list}, {page_count}, {page_size}, {mid_shape}, {slice_names_list}, {post_shape}, {dtype}, {device}, {first_n_token_for_dummy_output}, {sliding_window_size}, reuse={reuse}")
        mm_device = self._to_mm_device(device)
        result = self._send_request(
            "alloc_global_params",
            name=name,
            sub_names_list=sub_names_list,
            page_count=page_count,
            page_size=page_size,
            mid_shape=mid_shape,
            slice_names_list=slice_names_list,
            post_shape=post_shape,
            dtype=str(dtype),
            device=mm_device,
            first_n_token_for_dummy_output=first_n_token_for_dummy_output,
            sliding_window_size=sliding_window_size,
            reuse=reuse,
            recomputable=self._global_param_recomputable(name),
            http_timeout=60,
        )
        if result is None:
            raise RuntimeError(f"alloc_global_params failed: MemoryManager returned None (method may not be registered or request timed out)")
        # result is now {"ipc_meta": {...}, "actual_page_count": N}
        actual_page_count = result.get("actual_page_count", page_count)
        ipc_meta = IpcMeta.from_dict(result["ipc_meta"])
        tensor = ipc_meta.to_tensor(device_remap=self._mm_to_client_ordinal_remap or None)
        setattr(tensor, "__ipc_meta__", ipc_meta)
        with self.global_params_lock:
            self.global_params_info.setdefault(name, {})[ipc_meta.buffer_name] = (
                tensor, ipc_meta)
        return tensor, actual_page_count

    def _global_param_location_keys(self, name: str) -> List[str]:
        """Resolve readable/writable locations from canonical buffer metadata.

        A different ``MemoryManagerClient`` may have allocated the buffers.  On
        a local cache miss, fetch IPC metadata from MM and cache it in the same
        ``global_params_info`` registry with a lazy ``tensor=None`` entry.
        """
        with self.global_params_lock:
            entries = list(self.global_params_info.get(name, {}).values())

        if not entries:
            ipc_meta_list = self._send_request(
                "get_global_params_buffer_info", name=name)
            fetched = [IpcMeta.from_dict(item) for item in (ipc_meta_list or [])]
            with self.global_params_lock:
                by_buffer = self.global_params_info.setdefault(name, {})
                for ipc_meta in fetched:
                    by_buffer.setdefault(ipc_meta.buffer_name, (None, ipc_meta))
                entries = list(by_buffer.values())

        available = {get_device_key(ipc_meta.device)
                     for _, ipc_meta in entries}
        # A GPU actor may always access shared CPU memory, but must not rebuild
        # or request buffers on GPUs outside its owned MM ordinals.
        owned = set(getattr(self, "_owned_device_keys", []) or [])
        allowed = (owned | {"cpu"}) if owned else available
        locations = available & allowed
        if not locations:
            raise RuntimeError(
                f"global parameter {name!r} has no accessible physical location; "
                f"available={sorted(available)} owned={sorted(owned)}"
            )
        return sorted(locations)

    def _global_param_location_keys_strict(
        self,
        name: str,
        *,
        http_timeout: float = 5.0,
    ) -> List[str]:
        """Strict sibling of :meth:`_global_param_location_keys`.

        Lazy buffer discovery is part of a global-parameter read.  A failed
        metadata RPC must therefore remain distinguishable from a genuinely
        empty parameter instead of being folded into ``[]`` by the legacy
        transport helper.
        """

        method = "get_global_params_buffer_info"
        with self.global_params_lock:
            entries = list(self.global_params_info.get(name, {}).values())

        if not entries:
            raw_meta = self._send_request_strict(
                method,
                http_timeout=http_timeout,
                name=name,
            )
            if not isinstance(raw_meta, (list, tuple)):
                raise MemoryManagerProtocolError(
                    method,
                    "MemoryManager returned invalid global-parameter buffer "
                    f"metadata for {name!r}: {raw_meta!r}",
                )
            fetched = []
            try:
                for item in raw_meta:
                    if not isinstance(item, Mapping):
                        raise TypeError("buffer metadata entry must be a mapping")
                    fetched.append(IpcMeta.from_dict(item))
            except (KeyError, TypeError, ValueError) as exc:
                raise MemoryManagerProtocolError(
                    method,
                    "MemoryManager returned malformed global-parameter buffer "
                    f"metadata for {name!r}",
                ) from exc
            with self.global_params_lock:
                by_buffer = self.global_params_info.setdefault(name, {})
                for ipc_meta in fetched:
                    by_buffer.setdefault(ipc_meta.buffer_name, (None, ipc_meta))
                entries = list(by_buffer.values())

        available = {
            get_device_key(ipc_meta.device) for _, ipc_meta in entries
        }
        owned = set(getattr(self, "_owned_device_keys", []) or [])
        allowed = (owned | {"cpu"}) if owned else available
        locations = available & allowed
        if not locations:
            raise MemoryManagerProtocolError(
                method,
                f"global parameter {name!r} has no accessible physical "
                f"location; available={sorted(available)} "
                f"owned={sorted(owned)}",
            )
        return sorted(locations)

    def _flatten_tensor_structure(self, obj: Any) -> List[torch.Tensor]:
        """
        Recursively flatten tensor structure to list of tensors
        
        Supports:
        - Single tensor: torch.Tensor
        - List of tensors: List[torch.Tensor]
        - Tuple of tensors: Tuple[torch.Tensor, ...]
        - Dict with tensor values: Dict[str, torch.Tensor]
        - Nested structures: List[Dict[str, Tuple[torch.Tensor, ...]]], etc.
        
        Args:
            obj: The object to flatten (can be tensor, list, tuple, dict, or nested combinations)
        
        Returns:
            List of all tensors found in the structure
        """
        result = []
        
        if isinstance(obj, torch.Tensor):
            # Single tensor
            result.append(obj)
        elif isinstance(obj, dict):
            # Dictionary: recursively process all values
            for value in obj.values():
                result.extend(self._flatten_tensor_structure(value))
        elif isinstance(obj, (list, tuple)):
            # List or tuple: recursively process all elements
            for item in obj:
                result.extend(self._flatten_tensor_structure(item))
        else:
            # Unsupported type, log warning
            logger.warning(f"Unsupported type in tensor structure: {type(obj).__name__}")
        
        return result

    def free_global_params(self, name, tensor_list):
        """
        Finish allocation of static global parameters
        
        Supports adaptive tensor_list structures:
        - Single tensor: torch.Tensor
        - List of tensors: List[torch.Tensor]
        - Tuple of tensors: Tuple[torch.Tensor, ...]
        - Dict with tensor values: Dict[str, torch.Tensor]
        - Nested structures: any combination of the above
        
        Args:
            name: Name of the global parameter
            tensor_list: Single tensor or nested structure (list/tuple/dict) of tensors
        """
        # Flatten the tensor structure to a flat list
        flattened_tensors = self._flatten_tensor_structure(tensor_list)
        
        buffer_names = []
        for tensor in flattened_tensors:
            if hasattr(tensor, "__ipc_meta__"):
                ipc_meta: IpcMeta = getattr(tensor, "__ipc_meta__")
                buffer_names.append(ipc_meta.buffer_name)
                with self.global_params_lock:
                    by_buffer = self.global_params_info.get(name)
                    if by_buffer is not None:
                        by_buffer.pop(ipc_meta.buffer_name, None)
                        if not by_buffer:
                            self.global_params_info.pop(name, None)
            else:
                logger.error(f"free_global_params without __ipc_meta__")
        
        self._send_request("free_global_params",
            name=name,
            buffer_names=buffer_names,
            http_timeout=120.0,
        )

    def get_page_count(
        self,
        name: str,
        timeout: float = 60.0,
        http_timeout: Optional[float] = None,
    ):
        """Read a page count while tolerating startup-time IPC congestion.

        ``http_timeout`` performs one RPC with the requested timeout so callers
        can own the retry policy.  The legacy ``timeout`` argument keeps the
        bounded retry behavior used by existing callers.
        """

        if http_timeout is not None:
            return self._send_request(
                "get_page_count", name=name, http_timeout=http_timeout
            )

        deadline = time.monotonic() + float(timeout)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"get_page_count({name!r}) did not receive a response "
                    f"within {timeout}s"
                )
            # A cold global-layout finalization can occupy the MM worker for
            # slightly over five seconds. This query is read-only, so retrying
            # a dropped response is safe; mutating RPCs are never retried here.
            result = self._send_request(
                "get_page_count",
                name=name,
                http_timeout=min(5.0, remaining),
            )
            if result is not None:
                return result
            time.sleep(min(0.1, max(0.0, deadline - time.monotonic())))

    def global_params_final_handle(self):
        # Finalizing and transfer-registering a large KV layout is a startup
        # barrier, not a latency-sensitive request-path RPC.
        return self._send_request(
            "global_params_final_handle", http_timeout=120.0,
        )

    def alloc_global_params_by_page_ids(
            self,
            name: str,
            paged_hash_ids: List[int],
            alloc_num: int,
            last_page_need_copy: bool,
            req_id: str,
            session_id: Optional[str] = None,
            blocking: bool = False,
            http_timeout: Optional[float] = None,
        ) -> Tuple[List[int], List[int]]:
        """根据 paged_hash_ids 匹配或分配 L1 slots。

        req_id 必填，用于精确跟踪 compute 引用。
        Server 会将 (role, instance, session, req_id, name) 式组入缓存，
        release_tmp_cache 时统一按 req_id 释放。

        Args:
            blocking:     True 表示在 server deadline 内等待资源（适用于多个
                          session 竞争 slot 的场景）；False 表示 server 只尝试一次。
                          两种模式都要求 server 在 transport deadline 之前完成
                          commit 或 rollback。
            http_timeout: 显式指定超时（秒）；blocking=True 时该参数优先，
                          默认分别为 600s / 35s。server deadline 会比 blocking
                          transport deadline 提前 60s。
                          **调用方无论超时或异常，都必须在 finally 中调用
                          release_tmp_cache(req_id, session_id) 释放资源，
                          以防 MM 侧已分配 slot 而 client 未收到响应。**
        """
        if http_timeout is None:
            # blocking 模式下用 10 分钟 ——ZMQ 需要有限 timeout（poller.poll 依赖它），
            # 10 分钟内若仍未响应说明 MM 侧严重异常，届时 client 侧释放资源也来得及
            #
            # 非 blocking 默认 35s：server 端 _global_params_search_and_copy 的
            # peer batch_copy 上限是 30s（memory_pool.py 中的 http_timeout=30.0，
            # 用于跨机 mooncake QP 冷启动 + 数十页 RDMA WRITE）。client 端必须
            # 严格大于 server 端，否则会出现：client 5s 超时返回 None → 解包失败
            # → graph_call 报错；而 server 仍在跑 batch_copy，30s 后才完成
            # （日志里能看到一对 "client 5025ms timeout" 和 "server 30105ms ok"），
            # 期间分配的 slot 状态在 client/server 间不一致。
            # 35s 留 5s buffer 给 ZMQ round-trip / GIL 抖动。真正死节点在 ZMQ
            # socket connect 阶段（refused/RST）就会立刻失败，不会真的等满 35s。
            http_timeout = 600.0 if blocking else 35.0
        # The synchronous server-side allocator must finish its rollback before
        # the transport deadline expires.  Otherwise a client timeout can race
        # a late allocation whose ownership record does not exist yet when the
        # client's cleanup RPC runs.  Non-blocking means fail-fast at the slot
        # allocator; blocking calls reserve one minute for remote copy,
        # transaction rollback, and the response round trip.
        server_timeout = (
            max(0.1, float(http_timeout) - 60.0)
            if blocking else 0.0
        )
        try:
            result = self._send_request(
                "alloc_global_params_by_page_ids",
                http_timeout=http_timeout,
                name=name,
                paged_hash_ids=paged_hash_ids,
                alloc_num=alloc_num,
                last_page_need_copy=last_page_need_copy,
                req_id=req_id,
                session_id=session_id,
                target_device_keys=self._global_param_location_keys(name),
                blocking=blocking,
                timeout=server_timeout,
            )
        except Exception as _e:
            # BUG-31 FIX: 异常路径（含 ZMQ 超时）主动 release_tmp_cache，
            # 防止 MM 侧已完成 alloc 但 client 侧收到超时后未释放 compute_ref
            # → slot 永远被 req_id 持有 → 容量泄漏。
            # 服务端按 req_id 记账，session_id 可为 None，故兜底只依赖 req_id。
            logger.error(
                f"[MemoryManagerClient] alloc_global_params_by_page_ids "
                f"name={name} req_id={req_id} failed: {_e}; triggering release_tmp_cache"
            )
            try:
                if req_id is not None:
                    self.release_tmp_cache(req_id=req_id, session_id=session_id)
            except Exception as _re:
                logger.error(
                    f"[MemoryManagerClient] release_tmp_cache after alloc failure "
                    f"also failed: {_re}"
                )
            return None
        # BUG-31 FIX: 即使 _send_request 内部返回 None（它对异常做了 swallow，
        # 见 _send_request_direct_sync except 分支），也要 release_tmp_cache 兜底。
        # 服务端按 req_id 记账，session_id 可为 None，故兜底只依赖 req_id。
        if result is None and req_id is not None:
            logger.warning(
                f"[MemoryManagerClient] alloc_global_params_by_page_ids returned None "
                f"name={name} req_id={req_id} session_id={session_id}; "
                f"triggering release_tmp_cache"
            )
            try:
                self.release_tmp_cache(req_id=req_id, session_id=session_id)
            except Exception as _re:
                logger.error(
                    f"[MemoryManagerClient] release_tmp_cache after None result "
                    f"also failed: {_re}"
                )
        return result

    def allocate_pages_strict(
        self,
        name: str,
        page_ids: List[int],
        alloc_num: int,
        *,
        req_id: str,
        session_id: Optional[str] = None,
        copy_last_page: bool = False,
        blocking: bool = False,
        timeout: Optional[float] = None,
    ) -> PageAllocationResult:
        """Match/allocate pages using a small, fail-closed client contract.

        The method reuses ``alloc_global_params_by_page_ids`` on the wire.
        Unlike that legacy API, it never folds an RPC or response error into
        ``None``.  Any failure triggers one best-effort request cleanup, whose
        error is logged without replacing the primary exception.

        For a blocking request, an explicit ``timeout`` is the server-side
        operation budget.  The transport deadline adds a fixed grace period
        so the server can fence and roll back before the client gives up.
        ``timeout=None`` preserves the legacy 540s operation / 600s transport
        defaults.  A non-blocking request still sends a zero server wait and
        interprets an explicit ``timeout`` only as its transport deadline.
        """
        if timeout is None and blocking:
            server_timeout = 540.0
            transport_timeout = 600.0
        elif timeout is None:
            server_timeout = 0.0
            transport_timeout = 35.0
        else:
            if isinstance(timeout, bool):
                raise ValueError(
                    "allocate_pages_strict timeout must be a number, not bool"
                )
            try:
                requested_timeout = float(timeout)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "allocate_pages_strict timeout must be numeric"
                ) from exc
            if (
                not math.isfinite(requested_timeout)
                or requested_timeout < 0.0
                or (not blocking and requested_timeout == 0.0)
            ):
                raise ValueError(
                    "allocate_pages_strict timeout must be finite and "
                    + ("non-negative" if blocking else "positive")
                )
            if blocking:
                server_timeout = requested_timeout
                transport_timeout = (
                    requested_timeout
                    + _PAGE_ALLOCATION_TRANSPORT_GRACE_S
                )
            else:
                server_timeout = 0.0
                transport_timeout = requested_timeout
        requested_pages = _input_int_tuple(page_ids, "page_ids")
        if not isinstance(alloc_num, int) or isinstance(alloc_num, bool) \
                or alloc_num < 0:
            raise ValueError("alloc_num must be a non-negative integer")
        if not isinstance(req_id, str) or not req_id:
            raise ValueError("req_id must be a non-empty string")
        try:
            response = self._send_request_strict(
                "alloc_global_params_by_page_ids",
                http_timeout=transport_timeout,
                name=name,
                paged_hash_ids=list(requested_pages),
                alloc_num=alloc_num,
                last_page_need_copy=copy_last_page,
                req_id=req_id,
                session_id=session_id,
                target_device_keys=self._global_param_location_keys(name),
                blocking=blocking,
                timeout=server_timeout,
            )
            try:
                if not isinstance(response, (list, tuple)) \
                        or len(response) != 2:
                    raise TypeError(
                        "allocation result must be a two-item array"
                    )
                matched = _strict_int_tuple(
                    response[0],
                    "alloc_global_params_by_page_ids",
                    "matched",
                )
                new = _strict_int_tuple(
                    response[1],
                    "alloc_global_params_by_page_ids",
                    "new",
                )
            except MemoryManagerProtocolError:
                raise
            except (TypeError, ValueError) as exc:
                raise MemoryManagerProtocolError(
                    "alloc_global_params_by_page_ids",
                    "MemoryManager returned an invalid "
                    "alloc_global_params_by_page_ids result: "
                    f"{response!r}",
                ) from exc
            return PageAllocationResult(matched=matched, new=new)
        except Exception:
            if req_id is not None:
                try:
                    self.release_tmp_cache(
                        req_id=req_id,
                        session_id=session_id,
                    )
                except Exception as cleanup_error:
                    logger.error(
                        "[MemoryManagerClient] release_tmp_cache after strict "
                        "allocation failure also failed: %s",
                        cleanup_error,
                    )
            raise

    def allocate_page_intent(
        self,
        name: str,
        intent: PageAllocationIntent,
        *,
        req_id: str,
        session_id: Optional[str] = None,
        blocking: bool = False,
        timeout: Optional[float] = None,
    ) -> PageSlotAssignment:
        """Allocate and bind one compute-agnostic page intent.

        This is the small public adapter used by LLM and diffusion backends.
        RPC failures are handled by :meth:`allocate_pages_strict`; a semantic
        bind failure happens after the RPC has acquired references, so this
        method also releases that exact request before propagating the typed
        planner error.
        """

        if not isinstance(intent, PageAllocationIntent):
            raise TypeError("allocate_page_intent requires PageAllocationIntent")
        result = self.allocate_pages_strict(
            name,
            list(intent.query_page_ids),
            intent.private_pages,
            req_id=req_id,
            session_id=session_id,
            copy_last_page=intent.copy_last_page,
            blocking=blocking,
            timeout=timeout,
        )
        try:
            return intent.bind(result.matched, result.new)
        except Exception:
            try:
                self.release_tmp_cache(
                    req_id=req_id,
                    session_id=session_id,
                )
            except Exception as cleanup_error:
                logger.error(
                    "[MemoryManagerClient] release_tmp_cache after page "
                    "intent bind failure also failed: %s",
                    cleanup_error,
                )
            raise

    def alloc_global_params_page_for_decode(
        self, name, req_ids, need_lens, alloc_lens, session_id=None
    ) -> List[List[int]]:
        """Allocate pages for decode and account them to *session_id*."""
        result = self._send_request(
            "alloc_global_params_page_for_decode",
            name=name,
            req_ids=req_ids,
            need_lens=need_lens,
            alloc_lens=alloc_lens,
            session_id=session_id,
        )
        return result if result is not None else []

    def publish_global_params(
            self, name, session_id, req_id, page_ids, slots, prefix_len, end_len,
            retain_session_mapping: bool = True):
        """发布完整页；可关闭 session→page_id 映射，仅保留全局 provider。"""
        acknowledged = self._send_request(
            "publish_global_params",
            http_timeout=_global_param_mutation_rpc_timeout_s(),
            name=name,
            session_id=session_id,
            page_ids=page_ids,
            slots=slots,
            req_id=req_id,
            prefix_len=prefix_len,
            end_len=end_len,
            retain_session_mapping=retain_session_mapping,
            # Publish only locations backed by this parameter's registered
            # buffers; actor GPU ownership is not a data-residency fact.
            writer_device_keys=self._global_param_location_keys(name),
        )
        if acknowledged is not True:
            raise RuntimeError(
                "MemoryManager did not acknowledge publish_global_params "
                f"for name={name}, req_id={req_id}, session_id={session_id}"
            )
        return True

    def get_history_page_plan(
        self,
        session_id,
        start_len=0,
        end_len=-1,
        param_name="history_info",
    ):
        """一次 Redis RTT 获取 history physical-page 读取计划。"""
        result = self._send_request(
            "get_history_page_plan",
            param_name=param_name,
            session_id=session_id,
            start_len=start_len,
            end_len=end_len,
        )
        return result or {
            "exists": False, "page_size": 0, "total_len": 0,
            "storage_page_ids": [], "extra_metadata": {},
        }

    def get_history_plan_strict(
        self,
        session_id: str,
        start_len: int = 0,
        end_len: int = -1,
        param_name: str = "history_info",
        *,
        timeout: Optional[float] = None,
    ) -> HistorySessionPlan:
        """Return one validated history read plan or a typed failure.

        History lookup must not turn an IPC failure into a nonexistent/new
        session: doing so lets a caller append from offset zero over a live
        conversation.  The legacy ``get_history_page_plan`` remains available
        for compatibility; new compute adapters use this strict sibling.
        """

        request_kwargs = {
            "param_name": param_name,
            "session_id": session_id,
            "start_len": start_len,
            "end_len": end_len,
        }
        if timeout is not None:
            transport_timeout = float(timeout)
            if not math.isfinite(transport_timeout) or transport_timeout <= 0:
                raise ValueError(
                    "get_history_plan_strict timeout must be finite and positive"
                )
            request_kwargs["http_timeout"] = transport_timeout
        raw_plan = self._send_request_strict(
            "get_history_page_plan",
            **request_kwargs,
        )
        return HistorySessionPlan.from_wire(
            session_id,
            raw_plan,
            param_name=param_name,
        )

    @staticmethod
    def _strict_global_read_remaining(deadline: float, method: str) -> float:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise MemoryManagerTransportError(
                method,
                f"MemoryManager strict read deadline expired during {method}",
            )
        return remaining

    def _strict_global_buffer(
        self,
        name: str,
        tensor_name: str,
        *,
        deadline: float,
    ) -> torch.Tensor:
        """Materialize one referenced IPC buffer without legacy fallbacks."""

        method = "get_global_params_buffer_info"
        with self.global_params_lock:
            entry = self.global_params_info.get(name, {}).get(tensor_name)

        if entry is None:
            raw_meta = self._send_request_strict(
                method,
                http_timeout=self._strict_global_read_remaining(
                    deadline, method
                ),
                name=name,
            )
            if not isinstance(raw_meta, (list, tuple)):
                raise MemoryManagerProtocolError(
                    method,
                    "MemoryManager returned invalid global-parameter buffer "
                    f"metadata for {name!r}: {raw_meta!r}",
                )
            parsed = []
            try:
                for item in raw_meta:
                    if not isinstance(item, Mapping):
                        raise TypeError("buffer metadata entry must be a mapping")
                    parsed.append(IpcMeta.from_dict(item))
            except (KeyError, TypeError, ValueError) as exc:
                raise MemoryManagerProtocolError(
                    method,
                    "MemoryManager returned malformed global-parameter buffer "
                    f"metadata for {name!r}",
                ) from exc
            with self.global_params_lock:
                by_buffer = self.global_params_info.setdefault(name, {})
                for ipc_meta in parsed:
                    by_buffer.setdefault(ipc_meta.buffer_name, (None, ipc_meta))
                entry = by_buffer.get(tensor_name)

        if entry is None:
            raise MemoryManagerProtocolError(
                method,
                f"MemoryManager omitted referenced buffer {tensor_name!r} "
                f"for global parameter {name!r}",
            )
        tensor, ipc_meta = entry
        if tensor is None:
            try:
                materialized = ipc_meta.to_tensor(
                    device_remap=self._mm_to_client_ordinal_remap or None
                )
            except Exception as exc:
                raise MemoryManagerProtocolError(
                    method,
                    f"could not materialize referenced buffer {tensor_name!r} "
                    f"for global parameter {name!r}",
                ) from exc
            with self.global_params_lock:
                current = self.global_params_info.get(name, {}).get(tensor_name)
                if current is not None and current[0] is not None:
                    tensor = current[0]
                else:
                    self.global_params_info.setdefault(name, {})[tensor_name] = (
                        materialized,
                        ipc_meta,
                    )
                    tensor = materialized
        if not isinstance(tensor, torch.Tensor):
            raise MemoryManagerProtocolError(
                method,
                f"referenced buffer {tensor_name!r} for {name!r} is not a tensor",
            )
        return tensor

    def _materialize_global_params_strict(
        self,
        name: str,
        result: Any,
        *,
        tensor_buffer: Optional[Mapping[str, torch.Tensor]],
        tolist: bool,
        deadline: float,
    ) -> Any:
        """Decode one successful read response with exact-buffer semantics."""

        method = "get_global_params"
        if not isinstance(result, (list, tuple)):
            raise MemoryManagerProtocolError(
                method,
                f"MemoryManager returned an invalid get_global_params result: "
                f"{result!r}",
            )

        expected_fields = (
            tuple(tensor_buffer) if tensor_buffer is not None else None
        )
        if not result:
            if tensor_buffer is None:
                return [] if tolist else {}
            nonempty = [
                field for field, destination in tensor_buffer.items()
                if int(destination.shape[0]) != 0
            ]
            if nonempty:
                raise MemoryManagerProtocolError(
                    method,
                    "MemoryManager returned no fields for non-empty strict "
                    f"destinations: {nonempty}",
                )
            return dict(tensor_buffer)

        decoded: Dict[Any, List[torch.Tensor]] = {}
        for raw_entry in result:
            if not isinstance(raw_entry, (list, tuple)) or len(raw_entry) != 2:
                raise MemoryManagerProtocolError(
                    method,
                    "MemoryManager returned a malformed global-parameter "
                    f"field entry: {raw_entry!r}",
                )
            field, raw_allocations = raw_entry
            try:
                hash(field)
            except TypeError as exc:
                raise MemoryManagerProtocolError(
                    method,
                    f"MemoryManager returned an unhashable field name: {field!r}",
                ) from exc
            if field in decoded:
                raise MemoryManagerProtocolError(
                    method,
                    f"MemoryManager returned duplicate field {field!r}",
                )
            if not isinstance(raw_allocations, (list, tuple)):
                raise MemoryManagerProtocolError(
                    method,
                    f"MemoryManager returned invalid allocations for "
                    f"field {field!r}: {raw_allocations!r}",
                )
            parts: List[torch.Tensor] = []
            for raw_allocation in raw_allocations:
                if not isinstance(raw_allocation, Mapping):
                    raise MemoryManagerProtocolError(
                        method,
                        f"MemoryManager returned a malformed allocation for "
                        f"field {field!r}: {raw_allocation!r}",
                    )
                try:
                    allocation = AllocationInfo.from_json(raw_allocation)
                except Exception as exc:
                    raise MemoryManagerProtocolError(
                        method,
                        f"MemoryManager returned an undecodable allocation "
                        f"for field {field!r}",
                    ) from exc
                if not allocation.tensor_name:
                    raise MemoryManagerProtocolError(
                        method,
                        f"MemoryManager allocation for field {field!r} has no "
                        "backing buffer",
                    )
                buffer = self._strict_global_buffer(
                    name,
                    allocation.tensor_name,
                    deadline=deadline,
                )
                try:
                    part = get_tensor_from_buffer(
                        buffer.view(torch.uint8).view(-1), allocation
                    )
                except Exception as exc:
                    raise MemoryManagerProtocolError(
                        method,
                        f"MemoryManager allocation for field {field!r} cannot "
                        "be reconstructed",
                    ) from exc
                if part.ndim == 0:
                    raise MemoryManagerProtocolError(
                        method,
                        f"MemoryManager allocation for field {field!r} has no "
                        "row axis",
                    )
                parts.append(part)
            decoded[field] = parts

        if tensor_buffer is not None:
            actual_fields = tuple(decoded)
            if set(actual_fields) != set(expected_fields):
                raise MemoryManagerProtocolError(
                    method,
                    "strict global-parameter read field mismatch: "
                    f"actual={list(actual_fields)!r} "
                    f"expected={list(expected_fields)!r}",
                )

            copy_plan = []
            for field in expected_fields:
                destination = tensor_buffer[field]
                parts = decoded[field]
                actual_rows = sum(int(part.shape[0]) for part in parts)
                expected_rows = int(destination.shape[0])
                if actual_rows != expected_rows:
                    raise MemoryManagerProtocolError(
                        method,
                        f"strict global-parameter row mismatch for field "
                        f"{field!r}: actual={actual_rows} "
                        f"expected={expected_rows}",
                    )
                offset = 0
                field_plan = []
                for part in parts:
                    rows = int(part.shape[0])
                    target = destination[offset:offset + rows]
                    if part.numel() != target.numel():
                        raise MemoryManagerProtocolError(
                            method,
                            f"strict global-parameter shape mismatch for field "
                            f"{field!r}: source={tuple(part.shape)!r} "
                            f"target={tuple(target.shape)!r}",
                        )
                    field_plan.append((target, part))
                    offset += rows
                copy_plan.append(field_plan)

            try:
                for field_plan in copy_plan:
                    for target, part in field_plan:
                        target.copy_(part.view(target.shape))
            except Exception as exc:
                raise MemoryManagerProtocolError(
                    method,
                    "strict global-parameter copy into a destination buffer failed",
                ) from exc
            # Unlike the legacy facade, a preallocated strict read always
            # returns the exact field mapping, including the single-field case.
            return dict(tensor_buffer)

        ret: Dict[Any, Any] = {}
        for field, parts in decoded.items():
            if tolist:
                values = []
                for part in parts:
                    values.extend(part.flatten().tolist())
                ret[field] = values
            else:
                ret[field] = parts
        if len(ret) == 1:
            return next(iter(ret.values()))
        return ret

    def get_global_params_strict(
        self,
        name: str,
        req_id: str,
        sub_names_list: Optional[List[List[str]]] = None,
        session_id: Optional[str] = None,
        page_ids: Optional[List[int]] = None,
        last_page_need_copy: bool = True,
        start_len: Optional[int] = None,
        end_len: Optional[int] = None,
        tensor_buffer: Optional[Mapping[str, torch.Tensor]] = None,
        tolist: bool = False,
        *,
        blocking: bool = True,
        timeout: Optional[float] = None,
    ) -> Any:
        """Fail-closed global-parameter read beside the legacy facade.

        Transport, explicit remote failures, and malformed successful replies
        retain separate exception types.  With ``tensor_buffer`` the response
        must cover exactly the requested fields and every destination row.
        """

        if session_id is None and page_ids is None:
            raise ValueError("either session_id or page_ids must be provided")
        if not isinstance(req_id, str) or not req_id:
            raise ValueError("req_id must be a non-empty string")
        if not isinstance(blocking, bool):
            raise TypeError("blocking must be a bool")
        if page_ids is not None:
            page_ids = list(_input_int_tuple(page_ids, "page_ids"))
        for argument, value in (("start_len", start_len), ("end_len", end_len)):
            if value is not None and (
                not isinstance(value, int) or isinstance(value, bool) or value < 0
            ):
                raise ValueError(f"{argument} must be a non-negative integer")
        if start_len is not None and end_len is not None and end_len <= start_len:
            raise ValueError("end_len must be greater than start_len")
        if tensor_buffer is not None:
            if not isinstance(tensor_buffer, Mapping) or not tensor_buffer:
                raise ValueError("tensor_buffer must be a non-empty mapping")
            if tolist:
                raise ValueError("tensor_buffer and tolist cannot be used together")
            for field, destination in tensor_buffer.items():
                if not isinstance(field, str) or not field:
                    raise TypeError(
                        "tensor_buffer field names must be non-empty strings"
                    )
                if not isinstance(destination, torch.Tensor):
                    raise TypeError(
                        f"tensor_buffer destination {field!r} must be a tensor"
                    )
                if destination.ndim == 0:
                    raise ValueError(
                        f"tensor_buffer destination {field!r} needs a row axis"
                    )

        transport_timeout = (
            _GLOBAL_PARAMS_READ_DEFAULT_TIMEOUT_S
            if timeout is None else float(timeout)
        )
        if not math.isfinite(transport_timeout) or transport_timeout <= 0:
            raise ValueError(
                "get_global_params_strict timeout must be finite and positive"
            )
        deadline = time.monotonic() + transport_timeout
        data_rpc_started = False
        try:
            locations = self._global_param_location_keys_strict(
                name,
                http_timeout=self._strict_global_read_remaining(
                    deadline, "get_global_params_buffer_info"
                ),
            )
            remaining = self._strict_global_read_remaining(
                deadline, "get_global_params"
            )
            server_timeout = (
                max(0.0, remaining - _GLOBAL_PARAMS_READ_TRANSPORT_GRACE_S)
                if blocking else 0.0
            )
            data_rpc_started = True
            result = self._send_request_strict(
                "get_global_params",
                http_timeout=remaining,
                name=name,
                sub_names_list=sub_names_list,
                session_id=session_id,
                req_id=req_id,
                page_ids=page_ids,
                last_page_need_copy=last_page_need_copy,
                start_len=start_len,
                end_len=end_len,
                target_device_keys=locations,
                blocking=blocking,
                timeout=server_timeout,
            )
            return self._materialize_global_params_strict(
                name,
                result,
                tensor_buffer=tensor_buffer,
                tolist=tolist,
                deadline=deadline,
            )
        except Exception:
            # Once the data RPC begins, MM may have acquired compute refs even
            # when its response is lost or malformed.  Cleanup is best effort
            # and must never replace the primary strict failure.
            if data_rpc_started:
                try:
                    self.release_tmp_cache(
                        req_id=req_id,
                        session_id=session_id,
                    )
                except Exception as cleanup_error:
                    logger.error(
                        "[MemoryManagerClient] release_tmp_cache after strict "
                        "global-parameter read failure also failed: %s",
                        cleanup_error,
                    )
            raise

    def read_history_snapshot(
        self,
        plan: HistorySessionPlan,
        fields: Sequence[str],
        *,
        req_id: str,
        tolist: bool = False,
        tensor_buffer: Optional[Mapping[str, torch.Tensor]] = None,
        timeout: Optional[float] = None,
    ) -> HistorySnapshot:
        """Read and optimistically validate one typed history range.

        Model-specific field selection stays in the compute backend.  This
        adapter owns the subtle conversion from session-global logical offsets
        to offsets relative to ``plan.storage_page_ids`` and validates that
        every returned field covers the exact requested row range.  The
        metadata store has no revision token, so a second strict plan lookup
        after the data copy detects append, truncate, or physical-page swaps.
        """

        if not isinstance(plan, HistorySessionPlan):
            raise TypeError("read_history_snapshot requires HistorySessionPlan")
        names = tuple(fields)
        if not names:
            raise ValueError("history read requires at least one field")
        if any(not isinstance(field, str) or not field for field in names):
            raise TypeError("history fields must be non-empty strings")
        if len(set(names)) != len(names):
            raise ValueError("history fields must be unique")
        if not isinstance(req_id, str) or not req_id:
            raise ValueError("req_id must be a non-empty string")
        if tensor_buffer is not None:
            if not isinstance(tensor_buffer, Mapping) or not tensor_buffer:
                raise ValueError("tensor_buffer must be a non-empty mapping")
            if tolist:
                raise ValueError("tensor_buffer and tolist cannot be used together")
            if set(tensor_buffer) != set(names):
                raise ValueError(
                    "history tensor_buffer fields must exactly match fields"
                )
        transport_timeout = (
            _GLOBAL_PARAMS_READ_DEFAULT_TIMEOUT_S
            if timeout is None else float(timeout)
        )
        if not math.isfinite(transport_timeout) or transport_timeout <= 0:
            raise ValueError(
                "read_history_snapshot timeout must be finite and positive"
            )
        deadline = time.monotonic() + transport_timeout
        acquired_read_refs = False
        if plan.row_count == 0:
            if tensor_buffer is not None:
                raw_values: Any = dict(tensor_buffer)
            else:
                raw_values = (
                    {field: [] for field in names} if len(names) != 1 else []
                )
        else:
            raw_values = self.get_global_params_strict(
                plan.param_name,
                req_id=req_id,
                sub_names_list=[list(names)],
                session_id=plan.session_id,
                page_ids=list(plan.storage_page_ids),
                last_page_need_copy=False,
                start_len=plan.start_in_page,
                end_len=plan.storage_end_len,
                tensor_buffer=tensor_buffer,
                tolist=tolist,
                timeout=self._strict_global_read_remaining(
                    deadline, "get_global_params"
                ),
            )
            acquired_read_refs = True

        try:
            snapshot = plan.snapshot(names, raw_values)
            try:
                current = self.get_history_plan_strict(
                    plan.session_id,
                    start_len=plan.resolved_start_len,
                    end_len=plan.resolved_end_len,
                    param_name=plan.param_name,
                    timeout=self._strict_global_read_remaining(
                        deadline, "get_history_page_plan"
                    ),
                )
            except HistoryPlanError as exc:
                raise HistorySnapshotChangedError(
                    "history session disappeared or became invalid during "
                    f"snapshot read: session={plan.session_id!r} "
                    f"param={plan.param_name!r}"
                ) from exc
            plan.require_unchanged(current)
            return snapshot
        except Exception:
            if acquired_read_refs:
                try:
                    self.release_tmp_cache(
                        req_id=req_id,
                        session_id=plan.session_id,
                    )
                except Exception as cleanup_error:
                    logger.error(
                        "[MemoryManagerClient] release_tmp_cache after history "
                        "snapshot validation failure also failed: %s",
                        cleanup_error,
                    )
            raise

    def get_global_params(self, 
            name,
            req_id: str,
            sub_names_list: List[List[str]] = None, 
            session_id: str = None,
            page_ids: List[int] = None,
            last_page_need_copy: bool = True,
            start_len: int = None, end_len: int = None, 
            tensor_buffer: Dict[str, torch.Tensor] = None,
            tolist = False) -> None:
        """Get global parameters.

        Args:
            name:               全局参数名。
            req_id:             本次请求的唯一 ID（必填），用于 slot compute_ref_ids 计数，
                                调用方在使用完毕后须通过 free_page_ids 或 release_tmp_cache 释放。
            sub_names_list:     需要返回的 sub_name 列表（None = 全量）。
            session_id:         会话 ID，与 page_ids 二选一，server 端用于查询 page_ids。
            page_ids:           直接传入 page_ids（与 session_id 二选一）。
            last_page_need_copy: 末页是否需要 copy（默认 True）。
            start_len / end_len: 首/末 token 偏移（可选）。
            tensor_buffer:      可选的预分配 tensor 缓存。
            tolist:             True 时返回 list，否则返回 dict。

        注意：req_id 是第2个参数（必填），务必显式传入，例如：
            get_global_params("name", req_id=rid, session_id=sid, ...)
        """
        assert session_id is not None or page_ids is not None, (
            "Either session_id or page_ids must be provided. "
            "Note: session_id is the 3rd parameter; use keyword arg: get_global_params(name, session_id=sid)"
        )
        result = self._send_request(
            "get_global_params",
            name=name,
            sub_names_list=sub_names_list,
            session_id=session_id,   # 必须传入！server 端用 session_id 查 page_ids
            req_id=req_id,
            page_ids=page_ids,
            last_page_need_copy=last_page_need_copy,
            start_len=start_len,
            end_len=end_len,
            target_device_keys=self._global_param_location_keys(name),
        )
        # result 为空列表时（session 尚无历史 page），按返回类型约定返回空容器：
        # tolist=True → []，否则 → {}
        logger.debug(
            f"get_global_params client: name={name} session_id={session_id} "
            f"result_len={len(result) if result is not None else 'None'} "
            f"result_keys={[k for k, _ in result] if result else result}"
        )
        if not result:
            return [] if tolist else {}

        single_buffer = None
        if tensor_buffer is not None and len(tensor_buffer) == 1:
            single_buffer = next(iter(tensor_buffer.values()))
        single_result = len(result) == 1
        ret_tensor = {}
        for k, alloc_info_list in result:
            # logger.info(
            #     f"get_global_params client: processing key={k!r} alloc_info_list_len={len(alloc_info_list)}"
            # )
            ret_tensor[k] = []
            if tensor_buffer is not None:
                if k in tensor_buffer:
                    to_tensor = tensor_buffer[k]
                elif single_result and single_buffer is not None:
                    # Legacy full-page reads may return
                    # PAGE_MEMORY_DEFAULT_KEY even when the caller supplied a
                    # descriptive name for its sole destination. Conversely,
                    # named sub-layout reads return that name. Only alias a
                    # sole result to a sole destination; doing this for a
                    # multi-field result would silently copy unrelated layouts
                    # into the same tensor.
                    to_tensor = single_buffer
                else:
                    raise KeyError(
                        f"get_global_params tensor_buffer has no destination "
                        f"for returned field {k!r}; "
                        f"available={list(tensor_buffer)}"
                    )
            else:
                to_tensor = None
            if tolist:
                ret_list = []
            else:
                ret_list = None
            pre_len = 0
            for alloc_info_json in alloc_info_list:
                alloc_info: AllocationInfo = AllocationInfo.from_json(alloc_info_json)
                # 若 global_params_info 里还没有这个 buffer（例如当前进程未调用过
                # alloc_global_params），则向 server 端获取 IpcMeta 并动态填充，
                # 避免 KeyError（request_cache 等调用方只有独立的 MemoryManagerClient 实例）。
                with self.global_params_lock:
                    existing_entry = self.global_params_info.get(name, {}).get(
                        alloc_info.tensor_name)
                    buffer_missing = (existing_entry is None
                                      or existing_entry[0] is None)
                if buffer_missing:
                    logger.info(
                        f"get_global_params: fetching missing buffer "
                        f"{alloc_info.tensor_name!r}"
                    )
                    # 网络 RPC 不能持有 global_params_lock，否则一次超时会阻塞
                    # 所有本地 get/free；并发重复请求由下面的二次检查消解。
                    ipc_meta_list = self._send_request(
                        "get_global_params_buffer_info",
                        name=name,
                    )
                    remap = self._mm_to_client_ordinal_remap or None
                    for _ipc_meta_dict in ipc_meta_list or []:
                        _ipc_meta = IpcMeta.from_dict(_ipc_meta_dict)
                        # The server response can describe buffers on every MM
                        # device.  Materialize only the buffer referenced by
                        # this AllocationInfo; other devices may be invisible
                        # in the current actor process.
                        if _ipc_meta.buffer_name != alloc_info.tensor_name:
                            continue
                        with self.global_params_lock:
                            cached = self.global_params_info.get(name, {}).get(
                                _ipc_meta.buffer_name)
                            if cached is not None and cached[0] is not None:
                                continue
                        _buf_tensor = _ipc_meta.to_tensor(device_remap=remap)
                        with self.global_params_lock:
                            self.global_params_info.setdefault(name, {})[
                                _ipc_meta.buffer_name
                            ] = (_buf_tensor, _ipc_meta)
                with self.global_params_lock:
                    entry = self.global_params_info.get(name, {}).get(
                        alloc_info.tensor_name)
                if entry is None:
                    logger.error(
                        f"get_global_params: buffer {alloc_info.tensor_name!r} "
                        f"not found in global_params_info even after fetching from server; skipping"
                    )
                    continue
                global_buffer = entry[0]
                # get_tensor_from_buffer 假设 buffer 是 uint8（字节偏移索引），
                # 但 paged memory buffer 是原始 dtype（如 int32）。
                # 必须先将 buffer view 成 uint8，否则 alloc_info.offset（字节偏移）
                # 会被当作元素偏移，导致读取位置错误（如读到全 0 的区域）。
                # view(uint8) 将原始 dtype buffer 解释为字节，再 view(-1) 展平成 1D。
                # 这样 alloc_info.offset（字节偏移）可以直接用于索引，get_tensor_from_buffer 
                # 内部的 buffer.view(-1)[offset:] 才能正确切出对应位置的数据。
                global_buffer_u8_flat = global_buffer.view(torch.uint8).view(-1)
                tensor = get_tensor_from_buffer(global_buffer_u8_flat, alloc_info)
                if to_tensor is not None:
                    to_tensor_part = to_tensor[pre_len:pre_len + tensor.shape[0]]
                    to_tensor_part.copy_(tensor.view(to_tensor_part.shape))
                elif ret_list is not None:
                    # 用 flatten() 确保返回 flat list，避免 post_shape=(1,) 等情况
                    # 导致 tolist() 返回嵌套列表，进而混入 draft_fill_ids 时报 not a sequence
                    ret_list.extend(tensor.flatten().tolist())
                else:
                    ret_tensor[k].append(tensor)
                pre_len += tensor.shape[0]
            if ret_list is not None:
                ret_tensor[k] = ret_list
        if len(ret_tensor) == 1:
            ret_tensor = list(ret_tensor.values())[0]
        return ret_tensor
    
    def append_to_global_parameters(self, param_name, session_id, req_id, update_tensor_dict, start_idx=None, session_metadata=None):
        """Append to global parameters"""
        if isinstance(update_tensor_dict, torch.Tensor):
            update_tensor_dict = {PAGE_MEMORY_DEFAULT_KEY: update_tensor_dict}
        
        update_tensor_allocation_info_dict = {}
        for k, v in update_tensor_dict.items():
            assert isinstance(v, torch.Tensor), f"Expected torch.Tensor for {k}, got {type(v).__name__}"

            alloc_info = None
            for buffer_k, buffer_v in self.local_mem_pool_dict.items():
                offset = locate_ptr_in_buffer(buffer_v, v.data_ptr(), v.nbytes)
                if offset is not None:
                    alloc_info = AllocationInfo(
                        tensor_name=buffer_k,
                        offset=offset,
                        size=v.nbytes,
                        dtype=v.dtype,
                        shape=v.shape,
                    ).to_dict()
                    break
            if alloc_info is None:
                # Tensor 不在共享内存池中，将值内联到 AllocationInfo.value
                alloc_info = AllocationInfo(
                    tensor_name="",
                    offset=0,
                    size=v.nbytes,
                    dtype=v.dtype,
                    shape=tuple(v.shape),
                    value=v.tolist(),
                ).to_dict()
            update_tensor_allocation_info_dict[k] = alloc_info
        result = self._send_request(
            "append_to_global_parameters",
            http_timeout=_global_param_mutation_rpc_timeout_s(),
            param_name=param_name,
            session_id=session_id,
            req_id=req_id,
            tensor_allocation_info_dict=update_tensor_allocation_info_dict,
            start_idx=start_idx,
            session_metadata=session_metadata,
            # The destination parameter buffers determine residency.  A GPU
            # actor can legitimately append into a CPU-only parameter.
            writer_device_keys=self._global_param_location_keys(param_name),
        )
        if result is not True:
            raise RuntimeError(
                "MemoryManager did not acknowledge append_to_global_parameters "
                f"for param_name={param_name}, req_id={req_id}, "
                f"session_id={session_id}"
            )
        return True
   
    def release_global_cache(self, session_id):
        """Release global cache"""
        self._send_request("release_global_cache", session_id=session_id)

    # ------------------------------------------------------------------
    # 权重共享（Shared Weights）接口
    # ------------------------------------------------------------------

    # alloc_shared_weight 的 server 端是非阻塞的：拿到 (cache hit, state) 直接返回，
    # follower 在 client 端本地轮询。这两个常量控制 follower 轮询节奏。
    # 实测 owner alloc 单条权重最高 1.2s（含 cuda 物理 alloc + IPC handle 抽取），
    # 多个 follower 并发用 100ms 高频 polling 会形成 RPC 风暴，把 MM 的 IPC executor
    # 线程池打满，导致同进程的 alloc_shared_weight 排在队尾被自己等死（30s 超时）。
    # 用 1s 间隔 + 较大的单 RPC 超时（120s）抵御 owner 慢操作 + 队列积压。
    SHARED_WEIGHT_POLL_INTERVAL_S = 1.0   # 每次轮询间隔
    SHARED_WEIGHT_POLL_TIMEOUT_S = 1800.0  # 总等待上限（owner load 多大都不该超）

    def alloc_shared_weight(self,
            name: str,
            shape,
            dtype: torch.dtype,
            device: str,
            http_timeout: float = 120.0,
            poll_interval: Optional[float] = None,
            poll_timeout: Optional[float] = None) -> Tuple[torch.Tensor, bool]:
        """在 MemoryManager 上分配（或复用）一块跨进程共享的权重 tensor。

        抢占式语义：
          - 第一个调到该 (name, device) 的进程拿到 ``should_load=True``，
            负责写入并在写完后调用 ``mark_shared_weight_loaded``。
          - 后到的进程拿到 ``should_load=False``：若 server 返回 ``state="ready"``
            可直接使用；若返回 ``state="loading"`` 表示 owner 还没写完，
            **本方法会在 client 端本地轮询** server 直至 state=ready，再返回 tensor。
            轮询不挂 server 端线程，避免多副本并发启动时占满服务线程池。

        Args:
            name:   权重名称，全局唯一标识。
            shape:  tensor 形状（tuple 或 list）。
            dtype:  tensor 数据类型（torch.dtype）。
            device: 存储设备：``"cpu"``、``"ssd"`` 或 CUDA 设备字符串（如 ``"cuda:0"``）。
            http_timeout:   单次 RPC 超时（秒）；MM 在权重风暴期单条 alloc cuda
                            buffer 最高 ~1.2s，加上自身 polling RPC 排队，需要
                            120s 余量避免无谓的失败。alloc 本身仍是非阻塞设计。
            poll_interval:  轮询间隔（秒），默认 1s。
            poll_timeout:   轮询总等待上限（秒），默认 1800s（够大模型 load）。

        Returns:
            (tensor, should_load)
        """
        if poll_interval is None:
            poll_interval = self.SHARED_WEIGHT_POLL_INTERVAL_S
        if poll_timeout is None:
            poll_timeout = self.SHARED_WEIGHT_POLL_TIMEOUT_S

        deadline = time.monotonic() + poll_timeout
        attempt = 0
        mm_device = self._to_mm_device(device)
        while True:
            attempt += 1
            result = self._send_request(
                "alloc_shared_weight",
                name=name,
                shape=list(shape),
                dtype=str(dtype),
                device=mm_device,
                http_timeout=http_timeout,
            )
            if result is None:
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"alloc_shared_weight timed out after RPC failures: "
                        f"name={name!r} device={device!r}"
                    )
                time.sleep(poll_interval)
                continue
            should_load = bool(result.get("should_load", True))
            state = result.get("state", "ready")  # 兼容旧 server 不返回 state 时按 ready 处理
            ipc_meta_dict = {
                key: value
                for key, value in result.items()
                if key not in {"should_load", "state"}
            }
            # follower 拿到 loading：本地短睡后重发同一 alloc。
            if not should_load and state == "loading":
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"alloc_shared_weight timed out waiting for owner: "
                        f"name={name!r} device={device!r} "
                        f"polled {attempt} times, total>{poll_timeout}s"
                    )
                if attempt == 1 or attempt % 50 == 0:
                    logger.debug(
                        f"[MMClient] alloc_shared_weight: name={name!r} device={device!r} "
                        f"state=loading, polling... (attempt={attempt})"
                    )
                time.sleep(poll_interval)
                continue
            # 走到这里：拿到 owner（state=loading + should_load=True）或
            # ready follower（state=ready + should_load=False）。
            ipc_meta_obj = IpcMeta.from_dict(ipc_meta_dict)
            tensor = ipc_meta_obj.to_tensor(device_remap=self._mm_to_client_ordinal_remap or None)
            setattr(tensor, "__ipc_meta__", ipc_meta_obj)
            _sptr = ipc_meta_obj.server_data_ptr
            _sptr_str = f"{_sptr:#x}" if _sptr is not None else "None"
            logger.debug(
                f"[MMClient] alloc_shared_weight: name={name!r} device={device!r} "
                f"shape={tuple(shape)} dtype={dtype} "
                f"buffer_name={ipc_meta_obj.buffer_name} "
                f"client_ptr={tensor.data_ptr():#x} "
                f"server_ptr={_sptr_str} should_load={should_load} state={state} "
                f"polled={attempt}"
            )
            return tensor, should_load

    def mark_shared_weight_loaded(self,
            name: str,
            device: str) -> None:
        """通知 MemoryManager：本进程作为 owner 已写入完该共享权重的数据。
        正在轮询的 follower 在下一次 alloc 调用时会看到 state=ready 并退出轮询。

        本接口必须由 owner 进程在 weight_loader 写入 ``param.data`` 之后立即调用。
        """
        self._send_request(
            "mark_shared_weight_loaded",
            name=name,
            device=self._to_mm_device(device),
            http_timeout=30.0,
        )
        logger.debug(
            f"[MMClient] mark_shared_weight_loaded: name={name!r} device={device!r}"
        )

    def acquire_device_load_lock(self,
            device: str,
            owner_id: str,
            poll_interval: float = 0.5,
            poll_timeout: float = 1800.0) -> None:
        """阻塞获取 per-device 权重加载互斥锁——同卡串行加载，防跨类峰值叠加。

        非阻塞 try-acquire + client 端轮询：MM 端一次只把锁给一个 owner_id，其余
        在此轮询直到持锁者 release。owner_id 应为进程级唯一标识。

        与 owner/follower 抢占（``alloc_shared_weight``）正交：本锁串行化"谁在
        构造"，抢占语义决定"某权重 name 谁是 owner"。

        幂等：同一 owner_id 重复调用直接返回（MM 端视为已持锁）。
        """
        mm_device = self._to_mm_device(device)
        deadline = time.monotonic() + poll_timeout
        attempt = 0
        while True:
            attempt += 1
            res = self._send_request(
                "acquire_device_load_lock",
                device=mm_device,
                owner_id=owner_id,
                http_timeout=30.0,
            )
            if res is not None and res.get("acquired"):
                logger.info(
                    f"[MMClient] acquire_device_load_lock: device={device!r} "
                    f"owner={owner_id!r} ACQUIRED (attempt={attempt})"
                )
                return
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"acquire_device_load_lock timed out: device={device!r} "
                    f"owner={owner_id!r} holder={res.get('holder') if res else None} "
                    f"polled {attempt} times, total>{poll_timeout}s"
                )
            if attempt == 1 or attempt % 20 == 0:
                logger.info(
                    f"[MMClient] acquire_device_load_lock: device={device!r} "
                    f"waiting, holder={res.get('holder') if res else None} "
                    f"(attempt={attempt})"
                )
            time.sleep(poll_interval)

    def release_device_load_lock(self, device: str, owner_id: str) -> None:
        """释放 per-device 权重加载锁，放行下一个等待实例。"""
        self._send_request(
            "release_device_load_lock",
            device=self._to_mm_device(device),
            owner_id=owner_id,
            http_timeout=30.0,
        )
        logger.info(
            f"[MMClient] release_device_load_lock: device={device!r} owner={owner_id!r}"
        )

    def get_shared_weight(self,
            name: str,
            device: str) -> Optional[torch.Tensor]:
        """获取已由其他进程（或本进程）分配的共享权重 tensor。

        适合未调用过 alloc_shared_weight 但需要读取共享权重的进程（如 Decode 端读 Prefill 端
        已分配的权重）。若对应权重尚未分配，返回 None。

        Args:
            name:   权重名称。
            device: 存储设备。

        Returns:
            共享 tensor 视图（挂载 ``__ipc_meta__``），或 None（未找到时）。
        """
        result = self._send_request(
            "get_shared_weight_meta",
            name=name,
            device=self._to_mm_device(device),
        )
        if result is None:
            # 未找到是合法返回（None）：docstring 已声明"若未分配则返回 None"，
            # 调用方据此走 fallback。故降为 debug，避免 follower 探测未发布权重时刷屏。
            logger.debug(
                f"[MMClient] get_shared_weight: not found name={name!r} device={device!r}"
            )
            return None
        ipc_meta_obj = IpcMeta.from_dict(result)
        tensor = ipc_meta_obj.to_tensor(device_remap=self._mm_to_client_ordinal_remap or None)
        setattr(tensor, "__ipc_meta__", ipc_meta_obj)
        logger.debug(
            f"[MMClient] get_shared_weight: name={name!r} device={device!r} "
            f"buffer_name={ipc_meta_obj.buffer_name} "
            f"client_ptr={tensor.data_ptr():#x}"
        )
        return tensor
