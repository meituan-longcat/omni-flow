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
     将 forward 输出（Tensor / 标量 / list / None）包装为 ``Dict[str, List[AllocationInfo]]``：
     - 共享池内 Tensor → 记录 pool 名 + 字节偏移（支持零拷贝下游传输）；
     - 共享池外 Tensor → ``value`` 内联（并打印 warning，建议改用 ``create_output``）；
     - 标量/list → ``value`` 内联；None → dtype="None" 占位。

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

  - ``acquire_session_running``：锁定 session，防止并发 Prefill 写入同一 session。
  - ``match_session_prefix``：用历史 page_ids 匹配前缀（返回已命中 page 数量），
    命中的 page 在 Server 侧被锁定，不会被淘汰。
  - ``add_session_subscriber``：注册订阅，当上游 publish 时接收 preload 通知。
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
  - ``remove_session_subscriber``：取消 session 订阅。
  - ``release_session_running``：释放 session running 锁。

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
import time
from typing import Dict, List, Optional, Any, Tuple, Union
import torch
import os
import threading
import uuid
import msgpack
import zmq
from omni_flow.utils.zmq_server import ZmqServer
from omni_flow.control_flow.discovery.register import ServiceRegistry
from omni_flow.data_flow.tensor_meta import TensorMeta
from omni_flow.data_flow.ipc_meta import IpcMeta
from omni_flow.data_flow.tmp_buffer_memory_pool.memory_pool import AllocationInfo, get_tensor_from_buffer, get_device_key
from omni_flow.data_flow.global_params_memory_pool.paged_memory import PAGE_MEMORY_DEFAULT_KEY
from omni_flow.utils import logging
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


def get_mm_name(group_name: str) -> str:
    """根据资源组名生成 memory manager 在 Redis 中的注册名称。"""
    return f"{MEMORY_MANAGER_ROLE_NAME}_{group_name}"

class MemoryManagerClient:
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

        # 复用外部传入的 ZmqServer，或创建一个轻量实例（仅用于客户端发送）
        if http_server is None:
            self.http_server = ZmqServer(
                host="127.0.0.1",
                port=0,
                role_name=self.name,
            )
            self.http_server.start()
        else:
            self.http_server = http_server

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

        self.lock = threading.Lock()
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
        # BUG-PD-CROSS-DEV: 本 actor 的"写者 device key"——PD 单机部署下每个
        # SglangBackend actor 都只持有 1 张物理卡（accelerator: 1），KV 一定写到
        # 它持有的那张卡上。publish_global_params 自动带上这个 hint，MM 端就能
        # 在 slot_writer_device 里记录正确 owner，后续 COW/PREFIX-SYNC 跨 device
        # 镜像才能选对主源。owned 为空（老的"所有卡都看见"模式）时为 None，
        # MM 端会退到 owner=0 兜底，行为与旧版一致。
        #
        # 注：TP 单进程多卡串卡问题已在 MM 端 slots_manager 通过
        # ``_paged_memory_is_pd_mirror()``（按各卡 head_ids 区分 PD 镜像 vs TP
        # 分片）根治——TP 分片不做跨卡镜像，故此处 hint 的取值不再影响 TP 正确性，
        # 保持原逻辑即可（PD 单卡 actor 仍正确标 owner）。
        self._writer_device_key: Optional[str] = (
            self._owned_device_keys[0] if self._owned_device_keys else None
        )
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
        self.global_params_info = {}

    def _to_mm_device(self, device: Any) -> Any:
        """把 client 视角的 device 描述符换算成 MM 视角的 device。

        - cpu / ssd / None / 已是 MM 视角的 "device:N" 格式 → 原样返回；
        - 整数 i / "cuda:i" / 已绑定的 torch.device("cuda", i) → 用 _owned_device_keys[i]
          解析出 MM 视角的物理 ordinal，重写为 "cuda:<phys>" 字符串（保留 cuda 前缀，
          MM 端 get_device_key 会把它统一归一化成 "device:<phys>"）。
        - 没设置 owned 表（老模式）→ 原样返回，client 与 MM 同视角。
        """
        if not self._owned_device_keys:
            return device
        if device is None:
            return device
        # torch.device 对象 → 字符串
        if isinstance(device, torch.device):
            if device.type != "cuda":
                return device  # cpu / meta / 其他保持
            client_ord = device.index if device.index is not None else 0
        elif isinstance(device, int):
            client_ord = device
        elif isinstance(device, str):
            d = device.strip().lower()
            if d in ("cpu", "ssd") or d.startswith("device:"):
                return device
            if d.startswith("cuda"):
                # "cuda" / "cuda:N"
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
        # owned_keys[i] 形如 "device:<phys>"；统一用 "cuda:<phys>" 表达，
        # MM 端 get_device_key 会归一化成 "device:<phys>"。
        mm_key = self._owned_device_keys[client_ord]
        # 提取物理 ordinal
        if mm_key.startswith("device:"):
            phys = mm_key.split(":", 1)[1]
        else:
            phys = mm_key
        return f"cuda:{phys}"

    def _build_request_data(self, method_name: str, **kwargs) -> dict:
        """构造发送给 MemoryManager 的请求体。"""
        return {
            "method": method_name,
            "role_name": self.role_name,
            "instance_id": self.instance_id,  # 值为 ip:port
            "params": kwargs,
        }

    def _parse_result(self, result: Any, method_name: str, t0: float) -> Any:
        """统一解析 MemoryManager 的响应，返回 result 字段或 None。"""
        elapsed = (time.monotonic() - t0) * 1000
        if result and result.get("success"):
            queue_ms = result.get("__queue_ms__")
            _dataflow_logger.debug(
                f"[MemoryManagerClient] request ok  "
                f"role={self.role_name} instance={self.instance_id} "
                f"method={method_name} elapsed={elapsed:.1f}ms "
                f"queue={queue_ms}ms ipc={self._mm_ipc_path}"
            )
            return result.get("result")
        else:
            logger.error(
                f"[MemoryManagerClient] remote error  "
                f"role={self.role_name} instance={self.instance_id} "
                f"method={method_name} elapsed={elapsed:.1f}ms  result={result}"
            )
            return None

    def _get_tls_dealer(self) -> "zmq.Socket":
        """返回当前线程独占的 DEALER socket（懒初始化，长连接复用）。

        每次 RPC 不再新建/销毁 socket，避免 libzmq 在高频 attach 路径上触发
        ``Assertion failed: !_sink (src/pipe.cpp:118)``。socket 仅在出错时
        由调用方丢弃（``_drop_tls_dealer``），下次调用会自动重建。
        """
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
        sock = getattr(self._tls, "dealer", None)
        if sock is not None:
            try:
                sock.close(linger=0)
            except Exception:
                pass
        self._tls.dealer = None
        self._tls.poller = None

    def _send_request_direct_sync(self, method_name: str, http_timeout: float = 5.0, **kwargs) -> Any:
        """走纯同步 ZMQ IPC 通道发送请求，不依赖任何 asyncio loop。

        使用 thread-local 长连接 DEALER socket 复用，避免每次 RPC 新建 socket
        在 libzmq 内部触发 pipe attach 竞态。线程安全（每线程独占 socket）。
        """
        t0 = time.monotonic()
        request_data = self._build_request_data(method_name, **kwargs)
        frame = {"__path__": "/request", "data": request_data, "__ts__": time.time()}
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
        except TimeoutError:
            elapsed = (time.monotonic() - t0) * 1000
            logger.error(
                f"[MemoryManagerClient:direct_sync] request failed "
                f"method={method_name} elapsed={elapsed:.1f}ms error=timeout"
            )
            return None
        except Exception as e:
            elapsed = (time.monotonic() - t0) * 1000
            logger.error(
                f"[MemoryManagerClient:direct_sync] request failed "
                f"method={method_name} elapsed={elapsed:.1f}ms error={e}"
            )
            # 任意 zmq / msgpack 异常都丢弃 socket，下一次调用重建。
            self._drop_tls_dealer()
            return None
        return self._parse_result(result, method_name, t0)

    def _send_request(self, method_name: str, http_timeout: float = 5.0, **kwargs) -> Any:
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
            devices=devices,
        )
        if result is None:
            raise Exception("get_all_buffer_tensor result is None")
        ret_tensor = {}
        remap = getattr(self, "_mm_to_client_ordinal_remap", None) or None
        for k, v in result.items():
            ipc = IpcMeta.from_dict(v)
            tensor = ipc.to_tensor(device_remap=remap)
            # 将 IpcMeta 挂载到 tensor，供后续直接访问 server_data_ptr 等元信息
            setattr(tensor, "__ipc_meta__", ipc)
            ret_tensor[k] = tensor
            logger.debug(
                f"[buffer] {k}: client={hex(tensor.data_ptr())} "
                f"server={hex(ipc.server_data_ptr) if ipc.server_data_ptr else None} "
                f"size={tensor.nbytes}"
            )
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
        # query_only 未命中：服务端返回 None，不分配。直接回传空命中二元组。
        if result is None:
            return None, None
        alloc_info = AllocationInfo.from_json(result)
        with self.lock:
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
        """将 forward 输出的原始值（Tensor / 标量 / list / None）包装为 AllocationInfo 列表。

        对于位于共享内存池中的 Tensor，记录其在 buffer 内的 offset/size；
        对于非 Tensor 值（标量、列表、None），将 value 直接嵌入 AllocationInfo.value。
        返回 Dict[str, List[AllocationInfo]]，与 copy_output_to_input 的返回类型保持一致。

        调用方（role.py）需通过 alloc_info_list_to_tensor_meta 将结果转换为
        Dict[str, List[TensorMeta]] 后再发给下游。
        """
        ret_dict: Dict[str, List[AllocationInfo]] = {}
        for k, v in param_dict.items():
            if isinstance(v, torch.Tensor):
                alloc_info = None
                with self.lock:
                    for buffer_k, buffer_v in self.local_mem_pool_dict.items():
                        if (v.data_ptr() >= buffer_v.data_ptr()) and (
                            v.data_ptr() + v.nbytes <= buffer_v.data_ptr() + buffer_v.nbytes
                        ):
                            alloc_info = AllocationInfo(
                                tensor_name=buffer_k,
                                offset=v.data_ptr() - buffer_v.data_ptr(),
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
                    bk: f"[{bv.data_ptr():#x}, {bv.data_ptr() + bv.nbytes:#x})"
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
            elif isinstance(v, int) or isinstance(v, float) or isinstance(v, str) or isinstance(v, bool):
                if isinstance(v, int):
                    dtype = torch.int64
                elif isinstance(v, float):
                    dtype = torch.float32
                elif isinstance(v, str):
                    dtype = "str"
                else:
                    dtype = torch.bool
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
            elif isinstance(v, list):
                if all(isinstance(x, int) for x in v):
                    dtype = torch.int64
                elif all(isinstance(x, float) for x in v):
                    dtype = torch.float32
                elif all(isinstance(x, str) for x in v):
                    dtype = "str"
                elif all(isinstance(x, bool) for x in v):
                    dtype = torch.bool
                else:
                    assert False, f"Unsupported type {type(v)} for {k}"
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
                    with self.lock:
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
                                )
                            )
                            continue
                        except Exception as _e:
                            logger.warning(
                                f"alloc_info_list_to_tensor_meta: inline small tensor "
                                f"failed for key={k!r} (size={alloc_info.size}): {_e}; "
                                f"fallback to RDMA path"
                            )

                    ipc_meta_obj = getattr(buffer_v, "__ipc_meta__", None)
                    assert ipc_meta_obj is not None and ipc_meta_obj.server_data_ptr is not None, (
                        f"AllocationInfo.tensor_name={alloc_info.tensor_name!r} 对应的 buffer "
                        f"缺少 __ipc_meta__ 或 server_data_ptr"
                    )
                    source_ptr = ipc_meta_obj.server_data_ptr + alloc_info.offset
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
                        )
                    )
                else:
                    # 内联值（非 Tensor 或不在共享内存池的 Tensor）：数据已在
                    # alloc_info.value 里，随 zmq 帧直接送到对端由 get_real_tensor
                    # 重建即可，无需远端分配。故 is_tensor 恒为 False——避免接收侧
                    # copy_output_to_input 误判为"需远端 RDMA 分配"而白发一趟 RPC。
                    # （历史 bug：list 类内联值被标 is_tensor=True，导致每个 decode
                    #  token 的 output_tokens 都冤枉走一趟 MM server RPC。）
                    ret_dict[k].append(
                        TensorMeta(
                            shape=alloc_info.shape,
                            dtype=str(alloc_info.dtype),
                            device="cpu",
                            value=alloc_info.value,
                            source_ip=self.ip,
                            is_tensor=False,
                        )
                    )
        return ret_dict

    def _rebuild_inline_tensor(self, param_name, req_id, session_id, item: TensorMeta) -> AllocationInfo:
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
        # 申请池内 tensor（device 固定 cpu——短 tensor 内联只对 CPU 池触发）
        tensor = self.create_output(
            param_name=param_name, req_id=req_id,
            shape=shape, dtype=torch_dtype, device="cpu", session_id=session_id,
        )
        # 写回 value（list/标量 → tensor）
        val = item.value
        src = torch.tensor(val, dtype=torch_dtype)
        tensor.view(-1)[:] = src.view(-1)
        # 用 wrap_output_for_return 把池内 tensor 转成 AllocationInfo（tensor_name 非空，
        # get_real_tensor 会据此返回 torch.Tensor 视图）。
        alloc = self.wrap_output_for_return({param_name: tensor})[param_name][0]
        return alloc

    def copy_output_to_input(self, req_id, session_id, parameters: Dict[str, List[TensorMeta]]) -> Dict[str, List[AllocationInfo]]:
        """Copy output parameters to input for the next iteration"""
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
                            k, req_id, session_id, item)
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

        if parameters_to_send:
            _t_rpc0 = time.monotonic()
            # 统计需要远端 RDMA copy 的 item 数量与 shape（深挖 copy 耗时来源）
            _n_send = sum(len(v) for v in parameters_to_send.values())
            result = self._send_request(
                "copy_output_to_input",
                req_id=req_id,
                session_id=session_id,
                parameters=parameters_to_send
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
                logger.error(f"[copy_output_to_input] Got None result for req_id={req_id}, session_id={session_id}")
                return ret_dict
            # 服务端返回 Dict[str, List[AllocationInfo_dict]]，按原始 key 和发送顺序回填
            for k, alloc_list in result.items():
                orig_idxs = send_idx_map.get(k, [])
                for order, alloc_info_json in enumerate(alloc_list):
                    if order < len(orig_idxs):
                        orig_idx = orig_idxs[order]
                        ret_dict[k][orig_idx] = AllocationInfo.from_json(alloc_info_json)

        return ret_dict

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
                    with self.lock:
                        assert alloc_info.tensor_name in self.local_mem_pool_dict, f"{alloc_info.tensor_name} not in {self.local_mem_pool_dict.keys()}"
                        buffer_tensor = self.local_mem_pool_dict[alloc_info.tensor_name]
                    tensor = get_tensor_from_buffer(buffer_tensor, alloc_info)
                    # setattr(tensor, "__alloc_info__", alloc_info)
                    ret_tensor_dict[k].append(tensor)
            if len(ret_tensor_dict[k]) == 1:
                ret_tensor_dict[k] = ret_tensor_dict[k][0]
        return ret_tensor_dict
        

    def release_tmp_cache(self, req_id, session_id):
        """Release temporary cache for the request"""
        self._send_request(
            "release_tmp_cache",
            req_id=req_id,
            session_id=session_id
        )

    def reassign_tmp_cache_refs(self, batch_rid, member_rids, session_id):
        """把 ``batch_rid`` 持有的 tmp buffer 引用「先加后减」原子转移到 ``member_rids``。

        用于 DynamicBatching 合批接口：引擎以临时 ``batch_rid`` 分配聚合输出块，forward
        零拷贝切片分发给 N 个成员请求后，须把聚合块的所有权从 batch_rid 转移到各成员
        gc_rid（而非在 forward 内直接 release_tmp_cache(batch_rid)，否则下游
        copy_output_to_input 前块已被回收 → use-after-free）。

        服务端在单次 IPC 内原子完成：去重 member_rids → 母块对每个唯一 rid add_ref +
        记 rid_record → release batch_rid。引用计数全程 ≥1，无归零窗口。详见
        ``MemoryManager.reassign_tmp_cache_refs``。
        """
        # 客户端再去重一层（双保险）：避免重复 rid 在服务端引入额外引用。
        unique_rids = list(dict.fromkeys(member_rids or []))
        self._send_request(
            "reassign_tmp_cache_refs",
            batch_rid=batch_rid,
            member_rids=unique_rids,
            session_id=session_id,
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

    def acquire_session_running(
        self,
        param_name: str,
        session_id: str,
        owner_id: str,
        ttl_ms: Optional[int] = None,
    ):
        return self._send_request(
            "acquire_session_running",
            param_name=param_name,
            session_id=session_id,
            owner_id=owner_id,
            ttl_ms=ttl_ms,
        )

    def release_session_running(
        self,
        param_name: str,
        session_id: str,
        owner_id: str,
    ) -> bool:
        return self._send_request(
            "release_session_running",
            param_name=param_name,
            session_id=session_id,
            owner_id=owner_id,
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

    def add_session_subscriber(
        self,
        param_name: str,
        session_id: str,
        ip: str,
        port: int,
        ipc_path: Optional[str] = None,
        role: Optional[str] = None,
    ) -> None:
        """向 MemoryManager 注册 session 订阅。

        Args:
            param_name:  全局参数名。
            session_id:  会话 ID。
            ip:          订阅方 **MemoryManager** 的 IP 地址（不是 role 端口）。
            port:        订阅方 **MemoryManager** 的 ZMQ server 端口。
            ipc_path:    订阅方 MemoryManager 的 IPC socket 路径；
                         同机 publish 时 publisher 会优先走 IPC 通道。
            role:        订阅方角色名。同机多角色共用一个 MM (ip,port) 时，
                         publisher 按 (ip,port,role) 区分「自己」，同 (ip,port)
                         不同 role 仍会收到 preload 通知。
        """
        self._send_request(
            "add_session_subscriber",
            param_name=param_name,
            session_id=session_id,
            ip=ip,
            port=port,
            ipc_path=ipc_path,
            role=role,
        )

    def remove_session_subscriber(
        self,
        param_name: str,
        session_id: str,
        ip: str,
        port: int,
        ipc_path: Optional[str] = None,
        role: Optional[str] = None,
    ) -> None:
        """取消 session 订阅。

        参数语义与 :meth:`add_session_subscriber` 一致；``(ip, port, ipc_path, role)``
        必须与注册时完全相同，否则 Redis SREM 不会命中。
        """
        self._send_request(
            "remove_session_subscriber",
            param_name=param_name,
            session_id=session_id,
            ip=ip,
            port=port,
            ipc_path=ipc_path,
            role=role,
        )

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
        return self._send_request(
            "wait_kv_pages_ready",
            name=name,
            session_id=session_id,
            page_ids=page_ids,
            timeout=timeout,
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
    ) -> Optional[Dict[str, Any]]:
        """跨 role 协商 (name, device) 的 page_count，**必须**在 alloc_global_params
        之前调用。两阶段语义：所有 ``expected_member_count`` 个成员到齐后，每个
        caller 都收到 ``min(proposed_i)`` 作为 final page_count。

        典型用法（sglang ``profile_max_num_token`` 阶段）::

            res = mm_client.sync_global_params_page_count(
                name="kv_cache",
                page_size=self.page_size,
                device=f"cuda:{self.gpu_id}",
                proposed_page_count=local_profiled_page_count,
                expected_member_count=N,             # 该 device 上的预期成员数
                member_id=f"{role_name}:{instance_id}:cuda:{gpu_id}",
            )
            if res is not None:
                final_page_count = res["page_count"]

        语义见 :meth:`MemoryManager.sync_global_params_page_count`。本接口只
        创建 SlotsManager + LevelStorage 作为 page_count slot，不分配显存。

        Args:
            expected_member_count: 该 (name,device) 上预期登记的成员总数。本
                caller 会阻塞到 MM 端 pending_members 达到该数（或 ``wait_timeout``
                超时）。缺省 1 即不阻塞。
            member_id: 成员唯一标识；省略时 MM 端用 ``role:instance:device`` 兜底。
            wait_timeout: MM 端等待其他成员的超时（秒）。
            http_timeout: RPC 整体超时，需 ≥ wait_timeout。

        Returns:
            dict ``{"page_count", "page_size", "was_first", "shrunk",
            "already_allocated", "member_count", "expected_member_count",
            "finalized"}`` 或 None（RPC 失败时）。
        """
        return self._send_request(
            "sync_global_params_page_count",
            name=name,
            page_size=page_size,
            device=self._to_mm_device(device),
            proposed_page_count=proposed_page_count,
            expected_member_count=expected_member_count,
            member_id=member_id,
            wait_timeout=wait_timeout,
            http_timeout=http_timeout,
        )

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
            device=self._to_mm_device(device),
            first_n_token_for_dummy_output=first_n_token_for_dummy_output,
            sliding_window_size=sliding_window_size,
            reuse=reuse,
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
            self.global_params_info[ipc_meta.buffer_name] = (tensor, ipc_meta)
        return tensor, actual_page_count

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
                    del self.global_params_info[ipc_meta.buffer_name]
            else:
                logger.error(f"free_global_params without __ipc_meta__")
        
        self._send_request("free_global_params",
            name=name,
            buffer_names=buffer_names,
            http_timeout=120.0,
        )

    def get_page_count(self, name):
        return self._send_request("get_page_count", name=name)

    def global_params_final_handle(self):
        self._send_request("global_params_final_handle")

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
            blocking:     True 表示阻塞等待，不轮询超时（适用于资源紧张场景——
                          多个 session 竞争 slot 时，让调用方一直等，而不是 5s 超时
                          把半生不熟的状态留给上层）。内部会选用一个非常大的
                          timeout（默认 1 小时），并在异常路径统一 release_tmp_cache。
            http_timeout: 显式指定超时（秒）；blocking=True 时该参数优先，
                          否则默认 5s。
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

    def alloc_global_params_page_for_decode(self, name, req_ids, need_lens, alloc_lens) -> List[List[int]]:
        """Allocate pages for decode"""
        result = self._send_request(
            "alloc_global_params_page_for_decode",
            name=name,
            req_ids=req_ids,
            need_lens=need_lens,
            alloc_lens=alloc_lens,
        )
        return result if result is not None else []

    def publish_global_params(self, name, session_id, req_id, page_ids, slots, prefix_len, end_len):
        """Publish finished request"""
        self._send_request(
            "publish_global_params",
            name=name,
            session_id=session_id,
            page_ids=page_ids,
            slots=slots,
            req_id=req_id,
            prefix_len=prefix_len,
            end_len=end_len,
            # BUG-PD-CROSS-DEV: 把本 actor 持有的 device key 透传给 MM；
            # 多 device 共享 LevelStorage 时 MM 端用它定位 paged_memory_list 下标。
            writer_device_key=self._writer_device_key,
        )

    def publish_global_params_partial(self, name, session_id, req_id, page_ids, slots,
            sub_names_list, prefix_len, end_len, slice_names_list=None):
        """分片/分层发布：只发布 ``sub_names_list``（+ 可选 ``slice_names_list``）所指的
        那部分（如某几层 × 某 head 分片 KV）。

        ``sub_names_list`` 覆盖完整 layout 的 sub 轴子集（kv_cache 的完整 layout 为
        ``sub_names_list=[sub_names, layer_ids]`` × ``slice_names_list=[head_ids]``）；
        ``slice_names_list`` 覆盖 head 轴子集。MM 端把本次「层×head」联合组合累加到
        partial-provider，凑齐完整 layout（含 head 轴）才晋升；并按联合组合键逐层增量
        通知订阅端 preload。与 :meth:`publish_global_params` 共用其余参数语义。
        """
        self._send_request(
            "publish_global_params_partial",
            name=name,
            session_id=session_id,
            page_ids=page_ids,
            slots=slots,
            req_id=req_id,
            sub_names_list=sub_names_list,
            prefix_len=prefix_len,
            end_len=end_len,
            writer_device_key=self._writer_device_key,
            slice_names_list=slice_names_list,
        )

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
        )
        if tensor_buffer is not None:
            if len(tensor_buffer) == 1:
                tensor_buffer = {
                    PAGE_MEMORY_DEFAULT_KEY: list(tensor_buffer.values())[0]
                }
        # result 为空列表时（session 尚无历史 page），按返回类型约定返回空容器：
        # tolist=True → []，否则 → {}
        logger.info(
            f"get_global_params client: name={name} session_id={session_id} "
            f"result_len={len(result) if result is not None else 'None'} "
            f"result_keys={[k for k, _ in result] if result else result}"
        )
        if not result:
            return [] if tolist else {}

        ret_tensor = {}
        for k, alloc_info_list in result:
            logger.info(
                f"get_global_params client: processing key={k!r} alloc_info_list_len={len(alloc_info_list)}"
            )
            ret_tensor[k] = []
            if tensor_buffer is not None:
                to_tensor = tensor_buffer[k]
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
                    missing = alloc_info.tensor_name not in self.global_params_info
                if missing:
                    logger.info(f"get_global_params: missing {alloc_info.tensor_name!r} in global_params_info: {missing}")
                    ipc_meta_list = self._send_request(
                        "get_global_params_buffer_info",
                        name=name,
                    )
                    if ipc_meta_list:
                        remap = self._mm_to_client_ordinal_remap or None
                        for _ipc_meta_dict in ipc_meta_list:
                            _ipc_meta = IpcMeta.from_dict(_ipc_meta_dict)
                            _buf_tensor = _ipc_meta.to_tensor(device_remap=remap)
                            with self.global_params_lock:
                                self.global_params_info[_ipc_meta.buffer_name] = (_buf_tensor, _ipc_meta)
                with self.global_params_lock:
                    if alloc_info.tensor_name not in self.global_params_info:
                        logger.error(
                            f"get_global_params: buffer {alloc_info.tensor_name!r} "
                            f"not found in global_params_info even after fetching from server; skipping"
                        )
                        continue
                    global_buffer = self.global_params_info[alloc_info.tensor_name][0]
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
    
    def append_to_global_parameters(self, param_name, session_id, req_id, update_tensor_dict, start_idx=None):
        """Append to global parameters"""
        if isinstance(update_tensor_dict, torch.Tensor):
            update_tensor_dict = {PAGE_MEMORY_DEFAULT_KEY: update_tensor_dict}
        
        update_tensor_allocation_info_dict = {}
        for k, v in update_tensor_dict.items():
            assert isinstance(v, torch.Tensor), f"Expected torch.Tensor for {k}, got {type(v).__name__}"

            alloc_info = None
            with self.lock:
                for buffer_k, buffer_v in self.local_mem_pool_dict.items():
                    if v.data_ptr() >= buffer_v.data_ptr() and v.data_ptr() + v.nbytes <= buffer_v.data_ptr() + buffer_v.nbytes:
                        alloc_info = AllocationInfo(
                            tensor_name=buffer_k,
                            offset=v.data_ptr() - buffer_v.data_ptr(),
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
            param_name=param_name,
            session_id=session_id,
            req_id=req_id,
            tensor_allocation_info_dict=update_tensor_allocation_info_dict,
            start_idx=start_idx,
            # BUG-PD-CROSS-DEV: 同 publish_global_params——告知 MM 这次写入
            # 落在哪张物理卡，MM 内部 publish 才能把 owner 标到正确 device。
            writer_device_key=self._writer_device_key,
        )
        return result
   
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
                raise RuntimeError(
                    f"alloc_shared_weight failed: MemoryManager returned None "
                    f"(name={name!r} device={device!r})"
                )
            should_load = bool(result.pop("should_load", True))
            state = result.pop("state", "ready")  # 兼容旧 server 不返回 state 时按 ready 处理
            # follower 拿到 loading：本地短睡后重发同一 alloc。
            if not should_load and state == "loading":
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"alloc_shared_weight timed out waiting for owner: "
                        f"name={name!r} device={device!r} "
                        f"polled {attempt} times, total>{poll_timeout}s"
                    )
                if attempt == 1 or attempt % 50 == 0:
                    logger.info(
                        f"[MMClient] alloc_shared_weight: name={name!r} device={device!r} "
                        f"state=loading, polling... (attempt={attempt})"
                    )
                time.sleep(poll_interval)
                continue
            # 走到这里：拿到 owner（state=loading + should_load=True）或
            # ready follower（state=ready + should_load=False）。
            ipc_meta_obj = IpcMeta.from_dict(result)
            tensor = ipc_meta_obj.to_tensor(device_remap=self._mm_to_client_ordinal_remap or None)
            setattr(tensor, "__ipc_meta__", ipc_meta_obj)
            _sptr = ipc_meta_obj.server_data_ptr
            _sptr_str = f"{_sptr:#x}" if _sptr is not None else "None"
            logger.info(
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
        logger.info(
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
        logger.info(
            f"[MMClient] get_shared_weight: name={name!r} device={device!r} "
            f"buffer_name={ipc_meta_obj.buffer_name} "
            f"client_ptr={tensor.data_ptr():#x}"
        )
        return tensor

    # [update_start, update_end] update include update_end
    # def update_global_parameters(self, param_name, key, tensors, page_key_list=None, update_start=None, update_end=None):
    #     """Update global parameters"""
    #     self._send_request(
    #         "update_global_parameters",
    #         param_name=param_name,
    #         key=key,
    #         page_key_list=page_key_list,
    #         update_start=update_start,
    #         update_end=update_end
    #     )
    
    # def set_preload_global_params(self,
    #         name,
    #         preload_by_session_id=[],
    #         preload_by_page_ids=[],
    #     ):
    #     self._send_request("set_preload_global_params",
    #         name=name, preload_by_session_id=preload_by_session_id, preload_by_page_ids=preload_by_page_ids)
