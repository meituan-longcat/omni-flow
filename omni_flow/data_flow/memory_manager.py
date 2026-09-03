"""
MemoryManager —— 内存管理服务的「集成器 (integrator)」。

历史上本类同时承载两块互不相干的能力，现已按职责拆分为两个 mixin：
- ``TmpBufferPoolMixin``     (tmp_buffer_memory_pool/memory_pool.py)：临时 buffer；
- ``GlobalParamsPoolMixin``  (global_params_memory_pool/memory_pool.py)：全局参数/KV Cache。

本文件只保留「集成 + 跨切面」职责：
- ``__init__`` 统一构造两套池及 transfer_engine / slots_manager / preload 线程等成员；
- 生命周期 (``stop`` / ``__del__``) 与 ZMQ RPC 派发 (``_handle_request``)；
- transfer engine 共享工具 (tensor 分块、注册/反注册、session 透传)；
- 共享权重 (shared weight) 申请与元信息；
- ``release_tmp_cache``：同时释放 tmp buffer 与 global params slots（跨两块）；
- CLI 入口 (``_parse_args`` / ``main``)。

具体的 tmp / global-params 方法实现请见上述两个 mixin 模块。
"""

from collections import defaultdict
from dataclasses import dataclass, field
import torch
import uuid
import os
import time
import asyncio
import math
import argparse
import signal
import sys
import json
import queue
from concurrent.futures import (
    CancelledError,
    Future as _CFuture,
    ThreadPoolExecutor,
)
from typing import Dict, List, Optional, Any, Tuple, Union
from abc import ABC, abstractmethod
import threading
from contextlib import contextmanager
from functools import partial
from omni_flow.data_flow.ipc_meta import (
    IpcMeta,
    alloc_share_tensor,
    configure_ssd_prefix,
)
from omni_flow.data_flow.tensor_meta import TensorMeta
from omni_flow.utils.zmq_server import ZmqServer
from omni_flow.control_flow.discovery.register import ServiceRegistry
from omni_flow.control_flow import function_tracing as _function_tracing
from omni_flow.control_flow import timeline as _timeline_module
from omni_flow.control_flow.timeline import collector as _timeline_collector
from omni_flow.control_flow.timeline.event import SpanKey as _TimelineSpanKey
from omni_flow.control_flow.runtime.transport import ROUTE_TIMELINE_CTRL, ROUTE_TIMELINE_DUMP
from omni_flow.data_flow.memory_manager_client import (
    MEMORY_MANAGER_IPC_PATH,
    MEMORY_MANAGER_PORT,
    MEMORY_MANAGER_ROLE_NAME,
    get_device_key,
)
from omni_flow.data_flow.tmp_buffer_memory_pool.memory_pool import AllocationInfo, TmpBufferMemoryPool, get_tensor_from_buffer
from omni_flow.data_flow.global_params_memory_pool.paged_memory import PagedMemory, PAGE_MEMORY_DEFAULT_KEY, get_cartesian_product
from omni_flow.data_flow.global_params_memory_pool.slots_manager import (
    LevelStorage,
    OffloadTimeoutError,
    SlotsManager,
    _INTERNAL_REQ_ID,
)
from omni_flow.data_flow.global_params_memory_pool.meta_manager import GlobalParamsMetaManager
from omni_flow.data_flow.transfer_engine import TransferEngine
from omni_flow.control_flow.support.session_lock import SessionJobLock, SessionLockManager
from omni_flow.data_flow.global_params_memory_pool.layout_meta import LayoutMeta
from omni_flow.data_flow.global_params_memory_pool.remote_staging_buffer import (
    RemoteStagingBufferPool,
)
from omni_flow.data_flow.global_params_memory_pool.remote_copy_admission import (
    RemoteCopyAdmissionRegistry,
)
from omni_flow.utils.dataclass_dict_convet import dataclass_to_dict
from omni_flow.utils.utils import hash_to_int
from omni_flow.utils.cpu_affinity import apply_cpu_affinity_from_env
from omni_flow.utils import logging
from omni_flow.data_flow.tmp_buffer_memory_pool.memory_pool import TmpBufferPoolMixin
from omni_flow.data_flow.global_params_memory_pool.memory_pool import (
    GlobalParamsPoolMixin,
    GlobalParamsAllocRecord,
    _normalize_names_list,
    _normalize_shape,
    _encode_data_ptr_key,
    _decode_data_ptr_key,
)


logger = logging.getLogger(__name__)
_dataflow_logger = logging.getLogger("omni_flow.dataflow.memory_manager")


def _visible_remote_staging_devices(accelerator_prefix: str) -> List[torch.device]:
    """Return CUDA devices eligible for fixed remote-reshard staging."""

    if accelerator_prefix != "cuda" or not torch.cuda.is_available():
        return []
    return [
        torch.device(f"cuda:{device_index}")
        for device_index in range(torch.cuda.device_count())
    ]


def _msgpack_default(obj):
    """msgpack 自定义序列化：处理 torch.dtype / torch.device / torch.Size 等不可直接打包的类型。"""
    if isinstance(obj, (torch.dtype, torch.device)):
        return str(obj)
    if isinstance(obj, (torch.Size, tuple)):
        return list(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not msgpack serializable")


class MemoryManager(TmpBufferPoolMixin, GlobalParamsPoolMixin, SessionLockManager):
    _release_registry_init_lock = threading.Lock()

    def __init__(self,
        mm_name: Optional[str] = None,
        redis_host: str = "127.0.0.1",
        redis_port: int = 6379,
        redis_db: int = 0,
        hbm_capacity_gb: Optional[List[float]] = None,
        cpu_capacity_gb: float = 0,
        global_params_cpu_radio: float = 0,
        global_params_ssd_radio: float = 0,
        global_params_ssd_path: Optional[str] = None,
        redis_password: Optional[str] = None,
        disaggregation_ib_device: str = "",
        disaggregation_gid_index: Optional[int] = None,
        transfer_engine_chunk_size_limit_gb: float = 4,
        accelerator_kind: str = "GPU",
        global_params_namespace: Optional[str] = None,
        global_params_model_path: Optional[str] = None,
        remote_staging_buffer_mb: Optional[float] = None,
        remote_staging_chunk_mb: Optional[float] = None,
        remote_staging_timeout_s: float = 0.0,
        remote_copy_timeout_s: float = 30.0,
        offload_timeout_s: Optional[float] = None,
        upload_timeout_s: Optional[float] = None,
        offload_metadata_strict: Optional[bool] = None,
        offload_metadata_reconcile_timeout_s: Optional[float] = None,
        transfer_batch_window_ms: Optional[float] = None,
        offload_batch_window_ms: Optional[float] = None,
        upload_batch_window_ms: Optional[float] = None,
        remote_copy_batch_window_ms: Optional[float] = None,
        watermark_offload_enabled: Optional[bool] = None,
        watermark_trigger_free_ratio: Optional[float] = None,
        watermark_target_free_ratio: Optional[float] = None,
        watermark_interval_s: Optional[float] = None,
        watermark_max_slots_per_task: Optional[int] = None,
        **kwargs,
    ):
        super().__init__()
        self._mm_rpc_diagnostics_tls = threading.local()
        self._tmp_release_registry_lock = threading.Lock()
        self._tmp_release_locks = {}
        self.global_params_cpu_radio = global_params_cpu_radio
        self.global_params_ssd_radio = global_params_ssd_radio
        self.global_params_ssd_path = global_params_ssd_path
        if global_params_ssd_path is not None:
            configure_ssd_prefix(global_params_ssd_path)
        if isinstance(transfer_engine_chunk_size_limit_gb, bool):
            raise ValueError(
                "transfer_engine_chunk_size_limit_gb must be a finite "
                "positive number"
            )
        try:
            transfer_chunk_gb = float(transfer_engine_chunk_size_limit_gb)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "transfer_engine_chunk_size_limit_gb must be a finite "
                "positive number"
            ) from exc
        if not math.isfinite(transfer_chunk_gb) or transfer_chunk_gb <= 0:
            raise ValueError(
                "transfer_engine_chunk_size_limit_gb must be a finite "
                "positive number"
            )
        self.transfer_engine_chunk_size_limit = int(
            transfer_chunk_gb * (1024 ** 3)
        )
        if self.transfer_engine_chunk_size_limit <= 0:
            raise ValueError(
                "transfer_engine_chunk_size_limit_gb is smaller than one byte"
            )
        self.remote_staging_timeout_s = max(
            0.0, float(remote_staging_timeout_s))
        self.remote_copy_timeout_s = max(0.0, float(remote_copy_timeout_s))
        self.offload_timeout_s = offload_timeout_s
        self.upload_timeout_s = upload_timeout_s
        self.offload_metadata_strict = offload_metadata_strict
        self.offload_metadata_reconcile_timeout_s = (
            offload_metadata_reconcile_timeout_s
        )
        self.transfer_batch_window_ms = transfer_batch_window_ms
        self.offload_batch_window_ms = offload_batch_window_ms
        self.upload_batch_window_ms = upload_batch_window_ms
        self.remote_copy_batch_window_ms = remote_copy_batch_window_ms
        self.watermark_offload_enabled = watermark_offload_enabled
        self.watermark_trigger_free_ratio = watermark_trigger_free_ratio
        self.watermark_target_free_ratio = watermark_target_free_ratio
        self.watermark_interval_s = watermark_interval_s
        self.watermark_max_slots_per_task = watermark_max_slots_per_task

        self.ip = ZmqServer.get_local_ip()
        # Mooncake resolves MC_GID_INDEX when the TransferEngine instance is
        # created.  Every MemoryManager runs in its own subprocess, therefore
        # setting it here keeps the value local to the resource group and
        # supports asymmetric host GID tables (for example P=7, D=11).
        if disaggregation_gid_index is not None:
            os.environ["MC_GID_INDEX"] = str(int(disaggregation_gid_index))
        self.transfer_engine = TransferEngine(
            hostname=self.ip,
            ib_device=disaggregation_ib_device,
        )

        _shm_prefix = (mm_name if mm_name else MEMORY_MANAGER_ROLE_NAME)

        hbm_capacities = hbm_capacity_gb if hbm_capacity_gb is not None else []
        cpu_capacity = cpu_capacity_gb

        # 根据加速卡类型选择 torch device 前缀：GPU→cuda, NPU→npu, TPU→tpu
        _acc_prefix_map = {"GPU": "cuda", "NPU": "npu", "TPU": "tpu"}
        _acc_prefix = _acc_prefix_map.get(accelerator_kind, "cuda")

        self.local_mem_pool_dict: Dict[str, TmpBufferMemoryPool] = {}
        for gpu_id, capacity in enumerate(hbm_capacities):
            if capacity > 0:
                device_key = get_device_key(gpu_id)
                self.local_mem_pool_dict[device_key] = TmpBufferMemoryPool(
                    device_key,
                    int(capacity * (1024 ** 3)),
                    torch.device(f"{_acc_prefix}:{gpu_id}"),
                    shm_name=f"{_shm_prefix}_{device_key}",
                )
        if cpu_capacity and cpu_capacity > 0:
            device_key = get_device_key("cpu")
            self.local_mem_pool_dict[device_key] = TmpBufferMemoryPool(
                device_key,
                int(cpu_capacity * (1024 ** 3)),
                "cpu",
                shm_name=f"{_shm_prefix}_{device_key}",
            )
        
        # Export CUDA IPC handles before registering the same storages with
        # Mooncake.  Some CUDA/RDMA stacks reject the first _share_cuda_ call
        # after external memory registration, even though registration itself
        # returned successfully.
        self.local_mem_pool_meta_dict = {}
        for k, pool in self.local_mem_pool_dict.items():
            metas = []
            for tensor, buffer_name in zip(
                pool.get_2d_buffer(), pool.buffer_names
            ):
                meta = IpcMeta.from_tensor(tensor, buffer_name).to_dict()
                meta["transfer_registration_regions"] = [
                    [ptr, size]
                    for ptr, size in self._split_contiguous_region(
                        tensor.data_ptr(), tensor.nbytes
                    )
                ]
                metas.append(meta)
            self.local_mem_pool_meta_dict[k] = (
                metas[0]
                if len(metas) == 1
                else {
                    "chunks": metas,
                    "chunk_size": pool._chunk_size,
                    "chunk_stride": pool._chunk_stride,
                    "total_size_bytes": pool.total_size_bytes,
                }
            )

        self.remote_staging_pool = None
        configured_staging_mb = (
            os.environ.get("OMNI_FLOW_REMOTE_STAGING_BUFFER_MB", "64")
            if remote_staging_buffer_mb is None else remote_staging_buffer_mb
        )
        configured_staging_chunk_mb = (
            os.environ.get("OMNI_FLOW_REMOTE_STAGING_CHUNK_MB", "4")
            if remote_staging_chunk_mb is None else remote_staging_chunk_mb
        )
        staging_total_bytes = max(
            0, int(float(configured_staging_mb) * 1024 * 1024))
        staging_chunk_bytes = max(
            1, int(float(configured_staging_chunk_mb) * 1024 * 1024))
        # Remote TP resharding writes into final L1 model-owned PagedMemory,
        # not the optional tmp HBM pool.  Real deployments commonly configure
        # ``hbm_capacity_gb: [0]`` (Qwen3-VL) or omit it entirely while still
        # registering CUDA L1 pages.  Derive fixed staging arenas from the
        # process-visible CUDA devices, otherwise the feature is silently
        # disabled exactly where it is needed.
        staging_devices = _visible_remote_staging_devices(_acc_prefix)

        try:
            if staging_total_bytes > 0 and staging_devices:
                self.remote_staging_pool = RemoteStagingBufferPool(
                    total_bytes=staging_total_bytes,
                    chunk_bytes=min(staging_chunk_bytes, staging_total_bytes),
                    devices=staging_devices,
                )
            for pool in self.local_mem_pool_dict.values():
                for tensor in pool.get_2d_buffer():
                    for ptr, size in self._split_contiguous_region(
                        tensor.data_ptr(), tensor.nbytes
                    ):
                        self.transfer_engine.register(ptr, size)
            if self.remote_staging_pool is not None:
                for tensor in self.remote_staging_pool.buffers:
                    self.transfer_engine.register(tensor.data_ptr(), tensor.nbytes)
        except Exception:
            # 构造尚未完成，__del__ 不一定能看到全部属性；在这里立即回滚
            # 已注册区域并释放已经创建的共享内存池。
            self.transfer_engine.close()
            if self.remote_staging_pool is not None:
                self.remote_staging_pool.close()
                self.remote_staging_pool = None
            for pool in self.local_mem_pool_dict.values():
                try:
                    pool.cleanup()
                except Exception as cleanup_error:
                    logger.warning(
                        f"[init] tmp buffer cleanup after register failure: {cleanup_error}"
                    )
            raise

        self.local_mem_pool_rid_record = {}
        self.local_mem_pool_rid_record_lock = threading.Lock()

        # global_params_rid_record：追踪每个请求通过以下接口申请到的 global params slots
        #   - alloc_global_params_by_page_ids（Prefill 主路径）
        #   - alloc_global_params_page_for_decode（Decode 阶段，每 req_id 单独分配）
        # 每个 slot 的 compute_ref_ids 已加入对应 req_id。
        # key  = (role_name, instance_id, session_id, req_id)
        # value = List[(name, matched_slots, new_slots)]
        # release_tmp_cache 时统一按 req_id 调用 free_slots 精确释放，
        # 避免 ZMQ 超时或异常时 compute_ref_ids 永久持有 slot。
        self.global_params_rid_record: Dict[tuple, List] = {}
        self.global_params_rid_record_lock = threading.Lock()

        self.local_paged_mem_pool_dict: Dict[str, SlotsManager] = {}
        self.local_paged_mem_pool_lock = threading.Lock()
        self._remote_copy_admissions = RemoteCopyAdmissionRegistry()

        # ── 权重共享（Shared Weights）────────────────────────────────────
        # key = f"{name}__{device}"（双下划线分隔，与 name 本身的下划线区分）
        # value = IpcMeta 对象（含 buffer_name / dtype / shape / device / reduce_info /
        #         server_data_ptr），客户端通过 to_tensor() 即可零拷贝重建 tensor 视图。
        self.shared_weights_dict: Dict[str, IpcMeta] = {}
        # key 同 shared_weights_dict，value = 分配出的真实 tensor（强引用）。
        # 必须持有：CUDA IPC 导出的 storage 存活依赖引用计数，若这里不持有、
        # 只留 IpcMeta（纯元数据），tensor 作为局部变量在 alloc 返回后被 GC →
        # 所有 consumer 释放后 CUDA storage 被回收 → 地址还给 allocator → 后续
        # alloc 复用同地址导出脏 IPC 句柄，consumer 重建时 set_() 触发
        # "resize storage that is not resizable" 崩溃。共享权重语义即进程存活期
        # 常驻，故此 dict 与 shared_weights_dict 同生命周期、永不清理。
        self.shared_weights_tensors: Dict[str, torch.Tensor] = {}
        self.shared_weights_lock = threading.Lock()
        # name → "loading" | "ready"。抢占式加载：第一个调用 alloc_shared_weight
        # 的进程拿到 should_load=True 并把 state 设为 "loading"；首进程写完数据后
        # 调 mark_shared_weight_loaded 把 state 翻成 "ready"。
        # 后到的进程通过 alloc 拿到 (cache hit, state) 二元组，**在 client 端**
        # 本地轮询直到 state==ready；server 端不再 condition.wait 阻塞，
        # 避免多副本启动时大量阻塞 RPC 占满线程池导致死锁。
        self.shared_weights_state: Dict[str, str] = {}
        # device → owner_token（当前持锁者）。共享权重加载时保证同卡任一时刻
        # 只有一个实例（不论模型类）真显存构造 + 发布，避免跨模型类并发构造
        # 导致同卡显存峰值叠加。非阻塞 try-acquire：client 端轮询直到拿到锁
        # （无 TTL：持锁者必须 release，其它角色循环死等）。
        # 见 acquire_device_load_lock / release_device_load_lock。
        self.device_load_lock_holder: Dict[str, str] = {}
        self.device_load_lock_guard = threading.Lock()
        
        # role_name 支持自定义（每个资源组使用不同名称，避免同机多组冲突）
        self.role_name = mm_name if mm_name else MEMORY_MANAGER_ROLE_NAME
        self._timeline = _timeline_module.setup(self.role_name)
        _function_tracing.setup(self.role_name)
        # port=0 → 动态绑定空闲端口，ipc_path=None → 自动生成唯一 IPC 路径
        # 两种机制均避免同机多资源组端口/IPC 冲突。
        # host=0.0.0.0：必须绑定全部接口，否则 P/D 分离场景下另一节点的 MM
        # 既无法通过 TCP 接收 _notify_subscribers_preload，也无法接收
        # _global_params_search_and_copy 的 batch_copy 跨机请求（之前都被
        # 1s ZMQ timeout 卡死，进而 fallback 到 full prefill 触发 worker 崩溃）。
        # self.ip = ZmqServer.get_local_ip() 仍是对外宣告的真实地址，
        # 其它节点仍按 self.ip:self.port 访问，0.0.0.0 只影响监听范围。
        self.http_server = ZmqServer(
            host="0.0.0.0",
            port=0,           # 动态端口
            role_name=self.role_name,
            ipc_path=None,    # 自动生成唯一 IPC 路径
            msgpack_default_fn=_msgpack_default,
        )
        # 注册统一路由（TCP 和 IPC 共用同一 handler）
        self.http_server.register_route('/request', self._handle_request)
        self.http_server.register_route(ROUTE_TIMELINE_DUMP, self._handle_timeline_dump)
        self.http_server.register_route(ROUTE_TIMELINE_CTRL, self._handle_timeline_ctrl)
        try:
            self.http_server.start()
        except RuntimeError as e:
            logger.error(f"MemoryManager failed to start ZMQ server: {e}")
            sys.exit(1)

        self.port = self.http_server.get_actual_port()
        # 显眼的启动 banner —— 之前定位 batch_copy `available=[]` 问题时
        # 经常需要从日志里反查 prefill MM 实际监听的 TCP port，但 INFO 级别
        # 经常被早期初始化日志淹没。改用 WARNING 级 + 醒目分隔符，确保 grep 能命中。
        logger.warning(
            "==================================================\n"
            f"[MM-STARTUP] role_name={self.role_name} pid={os.getpid()}\n"
            f"[MM-STARTUP] TCP={self.ip}:{self.port}\n"
            f"[MM-STARTUP] IPC=ipc://{self.http_server.ipc_path}\n"
            "=================================================="
        )

        # 启动服务注册到发现中心；额外写入 ipc_path 供同机客户端发现并走 IPC 通道
        # instance_id = ip:port，多机独立启动无冲突
        self.server_register = ServiceRegistry(
            role_name=self.role_name,
            dp_size=1,
            ip=self.ip,
            port=self.port,
            redis_host=redis_host,
            redis_port=redis_port,
            redis_db=redis_db,
            redis_password=redis_password,
            heartbeat_interval=0.02,
            query_interval=0.1,
            ipc_path=self.http_server.ipc_path,
            # memory_manager 是唯一需要 all-index 的 role：
            # GlobalParamsMetaManager 通过 dead = all - alive 清理残留副本。
            register_all_index=True,
        )
        self.server_register.start()
        
        # BUG-33 FIX: 绑定 role_name 到 server_register 的三个查询/移除方法，
        # 否则它们会用方法默认参数 "memory_manager"，而 MM 实际注册的 role_name
        # 是 self.role_name（如 "memory_manager_deepseek_v2_llm_only_0"）。
        # 不绑定时 `_node_watch_tick` 永远拿到空 alive/all 列表，"dead = all - alive"
        # 恒为空，启动时的死节点清理形同虚设，导致 Redis 里上次进程的 cprov
        # 残留指向已退出的旧端口，触发跨进程 rpc_call 5s ZMQ 超时。
        _role_name = self.role_name

        def _query_alive():
            return self.server_register.get_memory_manager_addresses(role_name=_role_name)

        def _query_all():
            return self.server_register.get_all_memory_manager_addresses(role_name=_role_name)

        def _remove_all(ip, port):
            return self.server_register.remove_all_memory_manager_address(
                ip, port, role_name=_role_name
            )

        self.global_params_meta_manager = GlobalParamsMetaManager(
            redis_host=redis_host,
            redis_port=redis_port,
            redis_db=redis_db,
            redis_password=redis_password,
            query_func=_query_alive,
            all_nodes_query_func=_query_all,
            remove_all_node_func=_remove_all,
            namespace=global_params_namespace,
            model_path=global_params_model_path,
        )
        # 清理本机动态传输端口遗留的 cprov。命名 MM 可以同机并存，故不能
        # 无条件按 IP 清空；先读取所有存活 MM 的端口白名单，再仅移除不在白名单
        # 内的同 IP provider。当前 MM 已完成 ServiceRegistry.register，故其端口
        # 一定在 keep_ports 内。这样既清掉上次进程的死端口，也不影响其它 group。
        try:
            active_mm_addresses = self.server_register.get_all_active_memory_manager_addresses()
            local_active_ports = {
                port for active_ip, port in active_mm_addresses if active_ip == self.ip
            }
            local_active_ports.add(self.port)
            if mm_name is None:
                removed = self.global_params_meta_manager.cleanup_provider_by_ip(self.ip)
            else:
                removed = self.global_params_meta_manager.cleanup_provider_by_ip_except_ports(
                    self.ip, local_active_ports,
                )
            logger.info(
                f"[MM-STARTUP] provider cleanup ip={self.ip} "
                f"keep_ports={sorted(local_active_ports)} removed={removed}"
            )
        except Exception as e:
            logger.warning(
                f"[MM-STARTUP] provider cleanup(ip={self.ip}) failed; "
                f"dead providers will be cleaned by node watch: {e}"
            )
        self.global_params_meta_manager.start()
        self._start_session_job_cleaner()

        # ── Preload 队列与工作线程 ────────────────────────────────────────
        # 队列中每个元素为 dict，字段与 preload_global_params 参数对应。
        # 有界队列提供真实背压，避免网络抖动时通知无限堆积直至 OOM。
        self._preload_queue: queue.Queue = queue.Queue(
            maxsize=max(1, int(kwargs.get("preload_queue_maxsize", 1024)))
        )
        # One mailbox lives from queue admission through the last drain for a
        # (parameter, session). Repeated chunk notifications therefore merge
        # even while an earlier snapshot is already executing, instead of
        # consuming one queue entry per published KV page.
        self._preload_pending_lock = threading.Lock()
        self._preload_pending_tasks: Dict[Tuple[Any, ...], dict] = {}
        # Bound the contents of one cross-session mailbox as well as the public
        # queue length. Producers wait for the current snapshot to drain before
        # starting the next wave instead of growing one set without limit.
        self._preload_mailbox_max_pages = max(
            1, int(kwargs.get("preload_mailbox_max_pages", 4096)))
        self._preload_stop_event = threading.Event()
        # 派发线程与线程池在 _get_global_params_semaphore 创建之后再启动，
        # 见下方 "Preload 派发线程池" 段落。

        # ── get_global_params 并发限制 ────────────────────────────────────
        # 职责说明（两层防护，分工不同）：
        #
        # 1. per-page-id deduplication（SlotsManager._upload_in_flight）：
        #    防止相同 page_id 被并发 upload 两次。参考 kvbm presence marker 机制，
        #    第一个请求持有 Event，后续并发请求等待 Event 后直接复用 L1 结果。
        #    该机制已在 SlotsManager.match_or_alloc 内实现，与本信号量正交。
        #
        # 2. 本信号量（带宽/线程池保护）：
        #    限制同时进行 upload 的请求总数，防止大量不同 page_id 的 preload 并发
        #    打满 PCIe/NVLink 带宽或 ZMQ 线程池。
        #    由于 deduplication 已解决重复问题，此处只需控制带宽上界，
        #    可适当提高默认并发数（从 4 → 8）以充分利用带宽。
        _max_concurrency: int = int(kwargs.get("preload_max_concurrency", 8))
        self._get_global_params_semaphore = threading.Semaphore(_max_concurrency)
        # PRELOAD must not occupy every admission permit while its physical
        # work is merely queued behind the upload lane.  Keep at least one
        # permit available for DEMAND so it can enter UploadPresence, join the
        # same page flight and donate priority.  This is an admission reserve,
        # not a second data-movement queue.
        _reserved_demand_slots = max(
            0, int(kwargs.get("preload_reserved_demand_slots", 1)))
        _preload_admission_limit = max(
            1, _max_concurrency - _reserved_demand_slots)
        self._preload_global_params_semaphore = threading.Semaphore(
            _preload_admission_limit)
        logger.info(
            "MemoryManager preload_max_concurrency=%s "
            "preload_admission_limit=%s reserved_demand_slots=%s",
            _max_concurrency,
            _preload_admission_limit,
            _reserved_demand_slots,
        )

        # ── Preload 派发线程池（对照 kvbm：dispatcher 只派发，IO 重叠）─────
        # 旧实现单线程 worker 串行处理每个 preload：即使 get_global_params 内部
        # 信号量允许 N 并发，单线程也只能逐个跑，backlog 堆到 64 才告警。改为
        # worker 线程只从队列取任务并 submit 到线程池，真正的 upload IO 在池中
        # 重叠；并发上界仍由 _get_global_params_semaphore 控制（池大小取相同值，
        # 让信号量而非派发器成为限流点）。
        self._preload_executor = ThreadPoolExecutor(
            max_workers=_max_concurrency,
            thread_name_prefix=f"{self.role_name}-preload",
        )
        # ThreadPoolExecutor uses an unbounded internal queue.  Bound submitted
        # plus running preload jobs so the public _preload_queue remains the
        # real backpressure boundary instead of being drained into a hidden
        # unbounded backlog.
        self._preload_dispatch_capacity = threading.BoundedSemaphore(
            _max_concurrency)
        # One executor job may drain several session mailboxes and hand their
        # explicit pages to the existing provider-aware remote-copy planner.
        # The bound prevents the executor from hiding an unbounded backlog.
        self._preload_dispatch_batch_max = max(
            1, int(kwargs.get("preload_dispatch_batch_max", 32)))
        self._preload_thread = threading.Thread(
            target=self._preload_worker_loop,
            name=f"{self.role_name}-preload-dispatch",
            daemon=True,
        )
        self._preload_thread.start()

        # ── Notifier 线程池 ──────────────────────────────────────────────
        # publish_global_params / append_to_global_parameters 每次调用都要通知
        # 订阅者进行预加载。旧实现 `threading.Thread(...).start()` 每次创建一
        # 个新线程，在高 QPS 下线程创建/销毁开销累积且无背压。改用常驻线程池：
        # 队列积压时 submit 可立即返回，但并发 notify 数受 max_workers 控制。
        _notifier_workers: int = int(kwargs.get("notifier_max_workers", 8))
        self._notifier_executor = ThreadPoolExecutor(
            max_workers=_notifier_workers,
            thread_name_prefix=f"{self.role_name}-notifier",
        )
        # ThreadPoolExecutor 自身队列无界；semaphore 同时约束执行中和排队任务。
        self._notifier_capacity = threading.BoundedSemaphore(
            max(1, int(kwargs.get("notifier_max_pending", _notifier_workers * 4)))
        )
        logger.info(f"MemoryManager notifier_max_workers={_notifier_workers}")

        # ── Preload-notify 合批器（对照 kvbm events/batcher.rs）─────────────
        # 在 _notifier_executor 之上再加一层时间窗口合批：窗口内对同一
        # (name, session_id) 的多次 preload 通知合成一条（区间取并集）。
        self._notify_batch_window_s: float = float(
            kwargs.get("notify_batch_window_ms", 10)) / 1000.0
        self._notify_batch_max: int = int(kwargs.get("notify_batch_max", 1024))
        self._notify_pending: Dict[Tuple[str, str], List[list]] = {}
        self._notify_pending_lock = threading.Lock()
        self._notify_flush_event = threading.Event()
        self._notify_stop = False
        self._notify_flush_thread = threading.Thread(
            target=self._preload_notify_flush_loop,
            name=f"{self.role_name}-notify-batcher",
            daemon=True,
        )
        self._notify_flush_thread.start()

    @contextmanager
    def _request_resource_lifecycle(self, key):
        """Serialize allocation registration and release for one request.

        A transport timeout can race a still-running allocation handler.  If
        release observes the request before the allocation record is inserted,
        the release is an acknowledged no-op and the later allocation leaks its
        compute references.  The same keyed guard therefore covers both the
        complete ``lookup -> allocate -> record`` transaction and release.

        Locks are retained only while they have current/waiting users; unrelated
        request keys remain fully concurrent.
        """

        if not hasattr(self, "_tmp_release_registry_lock"):
            with type(self)._release_registry_init_lock:
                if not hasattr(self, "_tmp_release_registry_lock"):
                    self._tmp_release_registry_lock = threading.Lock()
                    self._tmp_release_locks = {}

        with self._tmp_release_registry_lock:
            entry = self._tmp_release_locks.get(key)
            if entry is None:
                lifecycle_lock, users, cancel_event = (
                    threading.Lock(), 0, threading.Event()
                )
            else:
                lifecycle_lock, users, cancel_event = entry
            self._tmp_release_locks[key] = (
                lifecycle_lock, users + 1, cancel_event
            )
        try:
            with lifecycle_lock:
                yield cancel_event
        finally:
            with self._tmp_release_registry_lock:
                current_lock, users, current_cancel_event = (
                    self._tmp_release_locks[key]
                )
                if users == 1:
                    self._tmp_release_locks.pop(key, None)
                else:
                    self._tmp_release_locks[key] = (
                        current_lock, users - 1, current_cancel_event
                    )

    def cancel_request_allocation(
        self,
        role_name,
        instance_id,
        name,
        req_id,
        session_id,
    ):
        """Cooperatively stop an active same-request slot allocation.

        This method never frees a slot and deliberately does not acquire the
        keyed lifecycle lock: the allocator owns that lock while it may be
        blocked waiting for capacity.  Cancellation only sets the event shared
        with that active transaction and wakes its condition wait.  The normal
        acquisition journal rolls back first; ``release_tmp_cache`` then runs
        behind the lifecycle lock and performs the authoritative release.
        """

        key = (role_name, instance_id, session_id, req_id)
        with self._tmp_release_registry_lock:
            entry = self._tmp_release_locks.get(key)
            if entry is None:
                return {
                    "signalled": False,
                    "reason": "allocation_not_active",
                }
            _lifecycle_lock, _users, cancel_event = entry
            cancel_event.set()

        def wake_capacity_waiters() -> None:
            slots_manager = self._get_slots_manager(
                name, "cancel_request_allocation"
            )
            if slots_manager is not None:
                slots_manager.notify_capacity_waiters()

        # The durable cancellation bit is already visible.  Waking a
        # Condition is only a latency optimisation and may need a contended
        # storage lock, so never acquire that lock on the MM event-loop thread.
        notifier = getattr(self, "_notifier_executor", None)
        if notifier is None:
            # Compatibility for lightweight fixtures/partially initialized MM.
            wake_capacity_waiters()
        else:
            try:
                notifier.submit(wake_capacity_waiters)
            except RuntimeError:
                # Shutdown can race this advisory wake.  Allocators also poll
                # the same cancellation event at bounded intervals.
                logger.debug(
                    "allocation cancel wake skipped during notifier shutdown"
                )
        logger.info(
            "[allocation_cancel] role=%s instance=%s session=%s req=%s "
            "name=%s signalled=true",
            role_name,
            instance_id,
            session_id,
            req_id,
            name,
        )
        return {"signalled": True}

    def stop(self):
        if getattr(self, "_stopped", False):
            return
        self._stopped = True
        # __init__ 可能在 preload 线程建立前失败；此时仍必须关闭已经创建的
        # TransferEngine，不能因部分初始化而遗留 native 线程或 RDMA 注册。
        if not getattr(self, "_preload_stop_event", None):
            for slots_manager in list(
                    getattr(self, "local_paged_mem_pool_dict", {}).values()):
                try:
                    slots_manager.stop()
                except Exception:
                    pass
            transfer_engine = getattr(self, "transfer_engine", None)
            if transfer_engine is not None:
                transfer_engine.close()
            staging_pool = getattr(self, "remote_staging_pool", None)
            if staging_pool is not None:
                staging_pool.close()
                self.remote_staging_pool = None
            return
        self._stop_session_job_cleaner()
        # 停止 preload 工作线程
        self._preload_stop_event.set()
        self._preload_queue.put(None)  # 哨兵，唤醒阻塞在 get() 的工作线程
        self._preload_thread.join(timeout=5)
        # 关闭 preload 派发线程池：不等待在途任务（lease/__exit__ 会兜底释放引用）。
        try:
            self._preload_executor.shutdown(wait=True, cancel_futures=True)
        except Exception as _e:
            logger.warning(f"[stop] preload_executor shutdown failed: {_e}")
        # 停止 preload-notify 合批线程：置位 stop 并唤醒，让它做最后一次 flush。
        self._notify_stop = True
        self._notify_flush_event.set()
        try:
            self._notify_flush_thread.join(timeout=5)
        except Exception as _e:
            logger.warning(f"[stop] notify_flush_thread join failed: {_e}")
        # 关闭 notifier 线程池：不等待未完成的通知（fire-and-forget 语义）。
        try:
            self._notifier_executor.shutdown(wait=True, cancel_futures=True)
        except Exception as _e:
            logger.warning(f"[stop] notifier_executor shutdown failed: {_e}")
        self.global_params_meta_manager.stop()
        self.server_register.stop()
        self.http_server.stop()
        # Stop every transfer scheduler before deregistering any PagedMemory or
        # fixed remote-staging address.  Running DMA/CUDA work owns those
        # addresses until its worker has fenced and returned.
        with self.local_paged_mem_pool_lock:
            slots_managers = list(self.local_paged_mem_pool_dict.values())
            self.local_paged_mem_pool_dict.clear()
        stopped_slots_managers = []
        for slots_manager in slots_managers:
            try:
                slots_manager.stop()
                stopped_slots_managers.append(slots_manager)
            except Exception as e:
                logger.warning(f"[stop] SlotsManager shutdown failed: {e}")
        seen_paged_memories = set()
        for slots_manager in stopped_slots_managers:
            for storage in slots_manager.storages:
                for memory in storage.paged_memory_list:
                    if id(memory) in seen_paged_memories:
                        continue
                    seen_paged_memories.add(id(memory))
                    self.unregister_tensor_from_transfer_engine(
                        memory.sub_name_tensor_map.values()
                    )
                    memory.cleanup()
        # 先解除 RDMA 注册，再释放共享内存，避免传输引擎持有失效地址。
        for pool in list(getattr(self, "local_mem_pool_dict", {}).values()):
            try:
                for tensor in pool.get_2d_buffer():
                    # deregister 现在会抛；逐块吞掉，保证 pool.cleanup() 一定执行、shm 不泄漏。
                    for ptr, _size in self._split_contiguous_region(
                        tensor.data_ptr(), tensor.nbytes
                    ):
                        try:
                            self.transfer_engine.deregister(ptr)
                        except Exception as de:
                            logger.warning(
                                "[stop] deregister tmp buffer chunk "
                                f"{ptr:#x} failed: {de}"
                            )
                pool.cleanup()
            except Exception as e:
                logger.warning(f"[stop] tmp buffer cleanup failed: {e}")
        staging_pool = getattr(self, "remote_staging_pool", None)
        if staging_pool is not None:
            for tensor in staging_pool.buffers:
                try:
                    self.transfer_engine.deregister(tensor.data_ptr())
                except Exception as e:
                    logger.warning(
                        f"[stop] deregister remote staging buffer failed: {e}"
                    )
            staging_pool.close()
            self.remote_staging_pool = None
        transfer_engine = getattr(self, "transfer_engine", None)
        if transfer_engine is not None:
            transfer_engine.close()
        shm_prefix = os.environ.get("OMNI_FLOW_SHM_PREFIX")
        if shm_prefix and os.path.isdir(shm_prefix):
            try:
                os.rmdir(shm_prefix)
            except OSError:
                pass

    def __del__(self):
        # __init__ 抛错时 self 可能没走完构造,stop() 引用的属性还不存在;
        # 直接 raise 会污染真正的 traceback(把 RuntimeError 盖成 AttributeError),
        # 还可能触发 C 端的二次释放(observed: "corrupted size vs. prev_size")。
        # 这里做防御:任何缺属性/异常都吞掉,让原始构造错误暴露给上层。
        try:
            self.stop()
        except Exception:
            pass

    def _record_mm_rpc_phase_value(self, name: str, elapsed_ms: float) -> None:
        """Accumulate an internal MM phase on the current executor thread."""
        phases = getattr(self._mm_rpc_diagnostics_tls, "phases", None)
        if phases is not None:
            phases[name] = phases.get(name, 0.0) + max(0.0, float(elapsed_ms))


    @staticmethod
    async def _timeline_request_body(zmq_req):
        try:
            return (await zmq_req.json()) or {}
        except Exception:
            return {}

    async def _handle_timeline_dump(self, zmq_req):
        body = await self._timeline_request_body(zmq_req)
        return _timeline_collector.handle_dump(
            self._timeline, self.role_name, f"{self.ip}:{self.port}", body or {}
        )

    async def _handle_timeline_ctrl(self, zmq_req):
        body = await self._timeline_request_body(zmq_req)
        return _timeline_collector.handle_ctrl(
            self._timeline, self.role_name, f"{self.ip}:{self.port}", body or {}
        )

    def _record_mm_rpc_timeline(self, method_name: str, diagnostics: dict, total_ms: float) -> None:
        if not self._timeline.enabled():
            return
        key = _TimelineSpanKey(
            uuid.uuid4().hex, self.role_name, f"mm_rpc/{method_name}", uuid.uuid4().hex, ""
        )
        self._timeline.open_span(key)
        self._timeline.record(key, "_start")
        self._timeline.record_value(key, "total_ms", total_ms)
        for name, value in diagnostics.items():
            if isinstance(value, (int, float)):
                self._timeline.record_value(key, name, value)
        self._timeline.record(key, "_end")
        self._timeline.close_span(key)

    async def _handle_request(self, zmq_req):
        """统一处理来自 TCP 和 IPC 的请求。

        data 格式由客户端（MemoryManagerClient）约定：
            {"method": str, "role_name": str, "instance_id": str, "params": dict}

        【重要】method 调用通过 run_in_executor 在线程池中执行，而非直接在 event loop 中同步调用。
        原因：copy_output_to_input 内部调用 transfer_engine.batch_transfer_sync_read，
        该函数通过 concurrent.futures.wait 同步等待 RDMA copy 完成（约 5ms），
        若直接在 event loop 里调用会完全阻塞 event loop，导致同期其他 IPC 请求
        在 _ipc_dispatch 的 future.result() 上积压，引发连锁超时。
        用 run_in_executor 将阻塞操作移入线程池，event loop 可继续调度其他协程。
        """
        t0 = time.monotonic()
        diagnostics_enabled = (
            os.environ.get("OMNI_FLOW_MM_RPC_DIAGNOSTICS", "0") == "1"
            or self._timeline.enabled()
        )
        transport_ingress_wait_ms = None
        client_send_to_server_ingress_ms = None
        executor_submit_monotonic = None
        executor_start_monotonic = None
        method_end_monotonic = None
        method_internal_phases = {}
        request_data = {}
        role_name = "?"
        instance_id = "?"
        method_name = "?"
        trace_context_token = None
        try:
            request_data = await zmq_req.json()
            method_name = request_data.get("method")
            if diagnostics_enabled:
                client_send_to_server_ingress_ms = request_data.get(
                    "__client_send_to_server_ingress_ms__"
                )
                transport_ingress_monotonic = request_data.get(
                    "__transport_ingress_monotonic__"
                )
                if transport_ingress_monotonic is not None:
                    transport_ingress_wait_ms = max(
                        0.0, (t0 - float(transport_ingress_monotonic)) * 1000
                    )
            role_name = request_data.get("role_name", "?")
            instance_id = request_data.get("instance_id", "?")
            params = request_data.get("params", {})
            function_trace = request_data.get("function_trace") or {}
            function_trace_id = str(function_trace.get("trace_id", ""))
            if function_trace_id:
                trace_gc_id = str(function_trace.get("gc_id", ""))
                trace_session_id = str(function_trace.get("session_id", ""))
                _function_tracing.start(
                    function_trace_id,
                    gc_id=trace_gc_id,
                    session_id=trace_session_id,
                )
                trace_context_token = _function_tracing.bind_context(
                    function_trace_id,
                    gc_id=trace_gc_id,
                    session_id=trace_session_id,
                )
                _function_tracing.record_flow(
                    "end",
                    str(function_trace.get("request_flow_id", "")),
                    f"MM RPC {method_name}",
                    {"direction": "request", "method": method_name},
                )

            if not method_name or not hasattr(self, method_name):
                if trace_context_token is not None:
                    _function_tracing.reset_context(trace_context_token)
                elapsed = (time.monotonic() - t0) * 1000
                logger.error(
                    f"[MemoryManager] handle error  "
                    f"role={role_name} instance={instance_id} "
                    f"method={method_name} elapsed={elapsed:.1f}ms  "
                    f"error=Method '{method_name}' not found"
                )
                return {
                    "success": False,
                    "error": f"Method '{method_name}' not found",
                }

            method = getattr(self, method_name)
            # 本方法由 async 调用链触发，当前必有 running loop；使用
            # get_running_loop 替换 get_event_loop（后者在 Python 3.10+
            # 无 running loop 时会 DeprecationWarning，未来版本直接报错）。
            loop = asyncio.get_running_loop()
            inline_control = method_name == "cancel_request_allocation"
            executor_dispatch_flow_id = (
                uuid.uuid4().hex
                if function_trace_id and not inline_control else ""
            )
            executor_completion_flow_id = (
                uuid.uuid4().hex
                if function_trace_id and not inline_control else ""
            )
            if function_trace_id and not inline_control:
                _function_tracing.record_flow(
                    "start",
                    executor_dispatch_flow_id,
                    f"MM executor dispatch {method_name}",
                    {"direction": "event_loop_to_worker", "method": method_name},
                )
            # 在默认线程池中执行同步方法，避免阻塞 event loop：
            # copy_output_to_input 等方法含 RDMA copy（concurrent.futures.wait），
            # 必须在线程池中运行，event loop 才能继续响应其他 IPC 请求。
            executor_submit_monotonic = (
                time.monotonic() if diagnostics_enabled else None
            )

            def _invoke_method(in_event_loop: bool = False):
                nonlocal executor_start_monotonic, method_end_monotonic, method_internal_phases
                if diagnostics_enabled:
                    executor_start_monotonic = time.monotonic()
                    self._mm_rpc_diagnostics_tls.phases = {}
                # 默认 executor 的线程可能早于 profiler 启动而创建，需显式安装；
                # run_in_executor 不传播 ContextVar，因此在线程内重新绑定目标请求。
                worker_context_token = None
                if function_trace_id and not in_event_loop:
                    _function_tracing.attach_current_thread()
                    worker_context_token = _function_tracing.bind_context(
                        function_trace_id,
                        gc_id=trace_gc_id,
                        session_id=trace_session_id,
                    )
                    _function_tracing.record_flow(
                        "end",
                        executor_dispatch_flow_id,
                        f"MM executor dispatch {method_name}",
                        {"direction": "event_loop_to_worker", "method": method_name},
                    )
                try:
                    result = method(role_name, instance_id, **params)
                except CancelledError as exc:
                    if method_name != "alloc_global_params_by_page_ids":
                        raise
                    result = {
                        "success": False,
                        "error": str(exc),
                        "error_code": "request_allocation_cancelled",
                    }
                finally:
                    if diagnostics_enabled:
                        method_end_monotonic = time.monotonic()
                        method_internal_phases = dict(
                            getattr(self._mm_rpc_diagnostics_tls, "phases", {})
                        )
                        self._mm_rpc_diagnostics_tls.phases = None
                    if function_trace_id and not in_event_loop:
                        _function_tracing.record_flow(
                            "start",
                            executor_completion_flow_id,
                            f"MM executor completion {method_name}",
                            {"direction": "worker_to_event_loop", "method": method_name},
                        )
                    if worker_context_token is not None:
                        _function_tracing.reset_context(worker_context_token)
                return result

            if inline_control:
                # This control RPC exists specifically to wake an allocation
                # which may be occupying a default-executor worker.  Dispatching
                # it through that same executor can deadlock at saturation, so
                # keep its lock/event/notify fast path on the event-loop thread.
                result = _invoke_method(True)
            else:
                result = await loop.run_in_executor(None, _invoke_method)
            if function_trace_id and not inline_control:
                _function_tracing.record_flow(
                    "end",
                    executor_completion_flow_id,
                    f"MM executor completion {method_name}",
                    {"direction": "worker_to_event_loop", "method": method_name},
                )
            if function_trace_id:
                _function_tracing.record_flow(
                    "start",
                    str(function_trace.get("response_flow_id", "")),
                    f"MM RPC {method_name}",
                    {"direction": "response", "method": method_name},
                )
                # 每个 RPC 完成后更新文件，合并时无需先停止 Memory Manager。
                _function_tracing.snapshot()
            if trace_context_token is not None:
                _function_tracing.reset_context(trace_context_token)
            elapsed = (time.monotonic() - t0) * 1000
            if (
                isinstance(result, dict)
                and result.get("error_code") == "request_allocation_cancelled"
            ):
                logger.info(
                    "[MemoryManager] allocation cancelled  "
                    "role=%s instance=%s method=%s elapsed=%.1fms error=%s",
                    role_name, instance_id, method_name, elapsed,
                    result.get("error", ""),
                )
                return result
            _dataflow_logger.debug(
                f"[MemoryManager] handle ok  "
                f"role={role_name} instance={instance_id} "
                f"method={method_name} elapsed={elapsed:.1f}ms"
            )
            response = {
                "success": True,
                "result": dataclass_to_dict(result),
            }
            if diagnostics_enabled:
                response["__mm_rpc_diagnostics__"] = {
                    "client_send_to_server_ingress_ms": client_send_to_server_ingress_ms,
                    "transport_ingress_wait_ms": transport_ingress_wait_ms,
                    "event_loop_to_executor_wait_ms": (
                        max(0.0, (executor_start_monotonic - executor_submit_monotonic) * 1000)
                        if executor_start_monotonic is not None and executor_submit_monotonic is not None else None
                    ),
                    "memory_manager_method_execution_ms": (
                        max(0.0, (method_end_monotonic - executor_start_monotonic) * 1000)
                        if method_end_monotonic is not None and executor_start_monotonic is not None else None
                    ),
                }
                response["__mm_rpc_diagnostics__"].update(method_internal_phases)
                self._record_mm_rpc_timeline(
                    method_name, response["__mm_rpc_diagnostics__"], elapsed
                )
            return response

        except Exception as e:
            if trace_context_token is not None:
                _function_tracing.reset_context(trace_context_token)
            elapsed = (time.monotonic() - t0) * 1000
            message = (
                f"[MemoryManager] handle error  "
                f"role={role_name} instance={instance_id} "
                f"method={method_name} elapsed={elapsed:.1f}ms  "
                f"error={e}"
            )
            if (
                isinstance(e, OffloadTimeoutError)
                and e.expected_backpressure
            ):
                # A non-recomputable parameter deliberately retains its local
                # provider when no alternate can be confirmed within the
                # short SLA. Allocation still fails, but this is expected
                # backpressure rather than a Redis/data-plane inconsistency.
                logger.warning(message)
            else:
                logger.error(message, exc_info=True)
            return {
                "success": False,
                "error": f"Internal server error: {str(e)}",
            }

    def _split_tensor_to_chunk(self, tensor) -> List[Tuple[int, int]]:
        """Split a tensor into chunks along dim-0 (page_count) so that each
        chunk does not exceed the global-parameter registration limit.

        Args:
            tensor: A ``torch.Tensor`` whose first dimension is ``page_count``.

        Returns:
            List of ``(data_ptr, nbytes)`` tuples, one per chunk.
        """
        if tensor.ndim < 1 or tensor.shape[0] <= 0:
            raise ValueError(
                "transfer registration requires a non-empty page dimension"
            )
        if not tensor.is_contiguous():
            raise ValueError(
                "transfer registration requires a contiguous page tensor"
            )

        limit_bytes = int(self.transfer_engine_chunk_size_limit)
        if limit_bytes <= 0:
            raise ValueError(
                f"transfer registration chunk limit must be positive, got {limit_bytes}"
            )
        logger.debug(f"[_split_tensor_to_chunk] shape={tensor.shape} dtype={tensor.dtype} device={tensor.device} "
                     f"data_ptr={tensor.data_ptr():#x} nbytes={tensor.nbytes} contiguous={tensor.is_contiguous()}")
        total_pages = int(tensor.shape[0])
        # bytes per page (all dimensions after dim-0)
        bytes_per_page = int(tensor[0].nbytes)
        if bytes_per_page <= 0:
            raise ValueError(
                f"transfer registration page size must be positive, got {bytes_per_page}"
            )
        if bytes_per_page > limit_bytes:
            raise ValueError(
                "one page exceeds the transfer registration chunk limit: "
                f"page_bytes={bytes_per_page}, limit_bytes={limit_bytes}"
            )
        # how many pages can fit in one chunk
        pages_per_chunk = limit_bytes // bytes_per_page

        result: List[Tuple[int, int]] = []
        start = 0
        while start < total_pages:
            end = min(start + pages_per_chunk, total_pages)
            chunk = tensor[start:end]
            # Slicing only on dim-0 preserves page boundaries and contiguity.
            # Keeping ``chunk`` as a view also keeps registration addresses in
            # the original shared tensor; never materialize a temporary copy.
            if not chunk.is_contiguous():
                raise RuntimeError("dim-0 page chunk unexpectedly became non-contiguous")
            result.append((chunk.data_ptr(), chunk.nbytes))
            start = end
        if len(result) > 1:
            logger.info(
                "[global-params-register] split page tensor into %d chunks: "
                "pages=%d, bytes_per_page=%d, limit_bytes=%d, total_bytes=%d",
                len(result),
                total_pages,
                bytes_per_page,
                limit_bytes,
                tensor.nbytes,
            )
        return result

    def _split_contiguous_region(
        self, ptr: int, nbytes: int
    ) -> List[Tuple[int, int]]:
        """Split one contiguous region into bounded transfer registrations.

        ``transfer_engine_chunk_size_limit`` is a transport constraint, not a
        tmp-pool allocation constraint. The pool therefore stays contiguous
        while only the addresses registered with the transfer engine are
        divided into chunks no larger than the configured limit.
        """
        ptr = int(ptr)
        nbytes = int(nbytes)
        limit_bytes = int(self.transfer_engine_chunk_size_limit)
        if ptr <= 0:
            raise ValueError(f"transfer registration ptr must be positive, got {ptr}")
        if nbytes <= 0:
            raise ValueError(
                f"transfer registration size must be positive, got {nbytes}"
            )
        if limit_bytes <= 0:
            raise ValueError(
                "transfer registration chunk limit must be positive, "
                f"got {limit_bytes}"
            )
        return [
            (ptr + offset, min(limit_bytes, nbytes - offset))
            for offset in range(0, nbytes, limit_bytes)
        ]

    def _iter_tensor_chunks(self, tensors):
        """Yield (ptr, size) for every chunk across all tensors."""
        for tensor in tensors:
            yield from self._split_tensor_to_chunk(tensor)

    def register_tensor_to_transfer_engine(self, tensors):
        chunks = list(self._iter_tensor_chunks(tensors))
        logger.debug(f"[register_tensor_to_transfer_engine] registering {len(chunks)} chunk(s): "
                    + ", ".join(f"[{ptr:#x}, {ptr+size:#x}) {size//1024//1024}MB" for ptr, size in chunks))
        registered = []
        try:
            for ptr, size in chunks:
                if self.transfer_engine.register(ptr, size):
                    registered.append(ptr)
        except Exception as e:
            logger.error(
                f"[register_tensor_to_transfer_engine] FAILED; rolling back "
                f"{len(registered)} chunk(s): {e}"
            )
            for ptr in reversed(registered):
                # 回滚必须尽力做完；deregister 现在会抛，单个失败不能掩盖原始 register 异常。
                try:
                    self.transfer_engine.deregister(ptr)
                except Exception as de:
                    logger.warning(f"[register_tensor_to_transfer_engine] rollback deregister {ptr:#x} failed: {de}")
            raise

    def unregister_tensor_from_transfer_engine(self, tensors):
        # deregister 现在会抛；逐块吞掉，避免单块失败中断循环、泄漏其余注册。
        for ptr, size in self._iter_tensor_chunks(tensors):
            try:
                self.transfer_engine.deregister(ptr)
            except Exception as e:
                logger.warning(f"[unregister_tensor_from_transfer_engine] deregister {ptr:#x} failed: {e}")

    def transfer_session_id(self, 
            role_name, instance_id) -> str:
        return self.transfer_engine.get_session_id()

    def release_tmp_cache(self,  
            role_name, instance_id, 
            req_id, session_id):
        """释放指定请求的所有临时资源，包括：
        1. tmp buffer 分配（local_mem_pool_rid_record）；
        2. alloc_global_params_by_page_ids / alloc_global_params_page_for_decode 申请到的
           global params slots 引用（global_params_rid_record），对每个 slot 按
           req_id discard compute_ref_ids。

        任何异常路径（包括 ZMQ 超时）上游均应调用本方法。
        """
        key = (role_name, instance_id, session_id, req_id)
        started = time.monotonic()

        # Allocation registration uses the same guard, so a timeout-triggered
        # release cannot observe an empty record and return before the still-
        # running allocator inserts its ownership record.
        try:
            with self._request_resource_lifecycle(key):
                result, tmp_count, gp_count, gp_slot_count = (
                    self._release_tmp_cache_records(
                        role_name, instance_id, req_id, session_id
                    )
                )
        except BaseException:
            logger.exception(
                "[release_tmp_cache.failed] role=%s instance=%s session=%s "
                "req=%s elapsed_ms=%.1f",
                role_name,
                instance_id,
                session_id,
                req_id,
                (time.monotonic() - started) * 1000.0,
            )
            raise
        logger.info(
            "[release_tmp_cache.done] role=%s instance=%s session=%s req=%s "
            "tmp_records=%s gp_records=%s unique_gp_slots=%s elapsed_ms=%.1f",
            role_name,
            instance_id,
            session_id,
            req_id,
            tmp_count,
            gp_count,
            gp_slot_count,
            (time.monotonic() - started) * 1000.0,
        )
        return result

    def _release_tmp_cache_records(
            self, role_name, instance_id, req_id, session_id):
        logger.debug(f"Releasing tmp cache for req_id={req_id}, session_id={session_id}")
        key = (role_name, instance_id, session_id, req_id)

        # 先从记录表原子摘除，耗时的 pool/slot 释放放到锁外，避免阻塞其他请求。
        with self.local_mem_pool_rid_record_lock:
            tmp_records = self.local_mem_pool_rid_record.pop(key, [])
        gp_key = key
        with self.global_params_rid_record_lock:
            gp_records = self.global_params_rid_record.pop(key, [])
            # Backward compatibility for decode alloc clients that predate the
            # session_id argument.  Only fall back when the precise key misses.
            if not gp_records and session_id is not None:
                legacy_key = (role_name, instance_id, None, req_id)
                gp_records = self.global_params_rid_record.pop(legacy_key, [])
                if gp_records:
                    gp_key = legacy_key

        gp_slot_count = len({
            slot for record in gp_records for slot in record.all_slots
        })
        logger.debug(
            "[release_tmp_cache.records] role=%s instance=%s session=%s "
            "req=%s tmp_records=%s gp_records=%s unique_gp_slots=%s",
            role_name,
            instance_id,
            session_id,
            req_id,
            len(tmp_records),
            len(gp_records),
            gp_slot_count,
        )

        failed_tmp_records = []
        failed_gp_records = []
        errors = []
        tmp_records_by_device = defaultdict(list)
        for record in tmp_records:
            _param_name, device, alloc_info, _session_id = record
            tmp_records_by_device[device].append((record, alloc_info))
        for device, device_records in tmp_records_by_device.items():
            pool = self.local_mem_pool_dict[device]
            try:
                free_many = getattr(pool, "free_many", None)
                if callable(free_many):
                    free_many([
                        alloc_info for _record, alloc_info in device_records
                    ])
                else:
                    # Compatibility for injected/legacy pools. Production
                    # TmpBufferMemoryPool supplies free_many and takes one lock.
                    for _record, alloc_info in device_records:
                        pool.free(alloc_info)
            except Exception as exc:
                failed_tmp_records.extend(
                    record for record, _alloc_info in device_records
                )
                errors.append(exc)

        records_by_name = defaultdict(list)
        for record in gp_records:
            records_by_name[record.name].append(record)
        for name, records in records_by_name.items():
            slots = [slot for record in records for slot in record.all_slots]
            if not slots:
                continue
            try:
                sm = self._get_slots_manager(name, "release_tmp_cache/global_params")
                if sm is None:
                    raise RuntimeError(
                        f"slots manager {name!r} is unavailable during tmp cleanup"
                    )
                unique_slots = list(dict.fromkeys(slots))
                sm.free_slots(unique_slots, req_id)
            except Exception as exc:
                failed_gp_records.extend(records)
                errors.append(exc)
            else:
                _dataflow_logger.debug(
                    f"[release_tmp_cache] batch-freed global_params slots via "
                    f"req_id={req_id}: name={name} slots={len(unique_slots)}"
                )

        # Pop-before-free prevents concurrent retries from double-releasing.
        # Put only failed work back, merging with allocations registered while
        # the slow pool calls ran, so a later client retry can finish cleanup.
        if failed_tmp_records:
            with self.local_mem_pool_rid_record_lock:
                self.local_mem_pool_rid_record.setdefault(key, []).extend(
                    failed_tmp_records
                )
        if failed_gp_records:
            with self.global_params_rid_record_lock:
                self.global_params_rid_record.setdefault(gp_key, []).extend(
                    failed_gp_records
                )
        if errors:
            raise RuntimeError("; ".join(
                str(item) or type(item).__name__ for item in errors
            ))
        # A concrete ACK lets clients distinguish a successful idempotent
        # no-op from transport/server failures, which otherwise both appeared
        # as ``None`` through the generic RPC result API.
        return True, len(tmp_records), len(gp_records), gp_slot_count

    def reassign_tmp_cache_refs(
        self, role_name, instance_id, batch_rid, member_requests,
    ):
        """将空 session 下的合批临时块原子转交给成员请求。"""
        member_requests = list(member_requests)
        if any(not isinstance(member, dict) for member in member_requests):
            raise TypeError("member_requests entries must be mappings")
        member_keys = [
            (
                str(member.get("session_id") or ""),
                str(member.get("gc_id") or ""),
            )
            for member in member_requests
        ]
        if any(not session_id or not gc_id for session_id, gc_id in member_keys):
            raise ValueError("member request keys must be non-empty")
        member_keys = list(dict.fromkeys(member_keys))
        key_batch = (role_name, instance_id, "", batch_rid)

        # 先增加成员引用，再释放 batch 引用，避免出现引用归零窗口。
        with self.local_mem_pool_rid_record_lock:
            records = list(self.local_mem_pool_rid_record.get(key_batch, []))
            if not records:
                # A dynamic batch may legitimately return only inline scalar or
                # list values and therefore own no temporary shared allocation.
                # Reassignment is deliberately an idempotent no-op in that
                # case; logging it as a warning turns every frame of a realtime
                # inline codec stream into synchronous hot-path log I/O.
                logger.debug(
                    f"[reassign_tmp_cache_refs] no rid_record for batch_rid={batch_rid} "
                    f"(role={role_name} instance={instance_id} batch_session=<empty>); "
                    f"nothing to reassign"
                )
            for (param_name, device, alloc_info, _session_id) in records:
                for member_session_id, member_gc_id in member_keys:
                    ok = self.local_mem_pool_dict[device].add_ref(alloc_info)
                    if not ok:
                        logger.warning(
                            f"[reassign_tmp_cache_refs] add_ref FAILED for "
                            f"batch_rid={batch_rid} member_rid={member_gc_id} "
                            f"member_session={member_session_id} param={param_name} "
                            f"offset={alloc_info.offset} — skip recording this ref"
                        )
                        continue
                    key_m = (
                        role_name, instance_id, member_session_id, member_gc_id,
                    )
                    self.local_mem_pool_rid_record.setdefault(key_m, []).append(
                        (param_name, device, alloc_info, member_session_id)
                    )

        self.release_tmp_cache(role_name, instance_id, batch_rid, "")

    def alloc_shared_weight(self,
            role_name: str, instance_id: str,
            name: str,
            shape: Tuple[int, ...],
            dtype,
            device: str) -> dict:
        """分配或复用一块跨进程共享的权重 tensor，返回 IpcMeta dict。

        与 alloc_global_params 相比，逻辑更简单：
        - 不需要分页（PagedMemory / SlotsManager）；
        - 不需要 session / page_id 路由；
        - 直接调用 ``alloc_share_tensor``（CPU/SSD 走 /dev/shm 文件，GPU 走 CUDA tensor），
          然后用 ``IpcMeta.from_tensor`` 包装并返回，客户端用 ``to_tensor()`` 零拷贝重建视图。

        相同 (name, device) 的第二次调用直接命中缓存返回已有的 IpcMeta，
        保证多进程/多 Role 共用同一块物理内存。

        Args:
            name:   权重名称，全局唯一标识（跨进程共用同一名字即共用内存）。
            shape:  tensor 形状。
            dtype:  tensor 数据类型（torch.dtype 或字符串形式如 ``"torch.float16"``）。
            device: 存储设备，``"cpu"``、``"ssd"`` 或 CUDA 设备字符串（如 ``"cuda:0"``）。

        Returns:
            IpcMeta.to_dict()，客户端可通过 ``IpcMeta.from_dict(result).to_tensor()`` 重建。
        """
        # 规范化 dtype
        if isinstance(dtype, str):
            dtype = getattr(torch, dtype.replace("torch.", ""))

        # 规范化 shape
        if not isinstance(shape, tuple):
            shape = tuple(shape)

        map_key = f"{name}__{device}"
        with self.shared_weights_lock:
            if map_key in self.shared_weights_dict:
                # 已分配过物理内存。**非阻塞**：把当前 state 透传给 client，
                # 由 client 决定是否本地轮询。这样 server 线程池不会被几百个
                # 后进程的 alloc 请求占满（多副本启动场景下曾导致死锁风险）。
                state = self.shared_weights_state.get(map_key, "ready")
                existing = self.shared_weights_dict[map_key]
                _dataflow_logger.debug(
                    f"alloc_shared_weight: cache hit name={name} device={device} "
                    f"buffer_name={existing.buffer_name} ptr={existing.server_data_ptr:#x} "
                    f"state={state} should_load=False"
                )
                result = existing.to_dict()
                result["should_load"] = False
                # state ∈ {"loading", "ready"}：loading 时 client 应继续轮询；
                # ready 时 client 直接拿 tensor 用。
                result["state"] = state
                return result

            # 首调进程：分配新的共享 tensor 并标记为 loading（其它进程会等）
            buffer_name = f"shared_weight_{name}_{device}"

            # 关键：客户端传 device='cuda:N' 必须落到对应 GPU 上。
            # alloc_share_tensor 内部走 torch.zeros(shape, device=device)，
            # PyTorch 会按 device 字符串路由；但 reduce_tensor (CUDA IPC handle 抽取)
            # 依赖当前 cuda current_device，所以这里显式 set device 上下文。
            if isinstance(device, str) and device.startswith("cuda"):
                _idx = 0
                if ":" in device:
                    try:
                        _idx = int(device.split(":", 1)[1])
                    except ValueError:
                        _idx = 0
                with torch.cuda.device(_idx):
                    tensor = alloc_share_tensor(buffer_name, shape, dtype, device)
                    ipc_meta_obj = IpcMeta.from_tensor(tensor, buffer_name)
            else:
                tensor = alloc_share_tensor(buffer_name, shape, dtype, device)
                ipc_meta_obj = IpcMeta.from_tensor(tensor, buffer_name)

            self.shared_weights_dict[map_key] = ipc_meta_obj
            # 关键：持有 tensor 强引用，钉住 CUDA IPC storage 生命周期，
            # 杜绝地址被 allocator 回收复用（见 __init__ 处 shared_weights_tensors 注释）。
            self.shared_weights_tensors[map_key] = tensor
            self.shared_weights_state[map_key] = "loading"
            logger.debug(
                f"alloc_shared_weight: allocated name={name} device={device} "
                f"shape={shape} dtype={dtype} buffer_name={buffer_name} "
                f"ptr={ipc_meta_obj.server_data_ptr:#x} should_load=True (owner)"
            )
            result = ipc_meta_obj.to_dict()
            result["should_load"] = True
            # owner 路径返回时 state 必然是 "loading"（owner 还要去写入数据）；
            # 与 follower 路径统一字段，方便 client 用同一份解析逻辑。
            result["state"] = "loading"
            return result

    def mark_shared_weight_loaded(self,
            role_name: str, instance_id: str,
            name: str,
            device: str) -> dict:
        """首进程加载完该权重后调用，把 name 状态由 loading 翻成 ready。

        client 端的 follower 在 alloc 看到 state=loading 后会本地轮询，
        当某次 alloc 返回 state=ready 时退出轮询。这里仅更新状态字典，
        不再做 condition-variable notify_all（已无 server 端 wait）。
        """
        map_key = f"{name}__{device}"
        with self.shared_weights_lock:
            prev_state = self.shared_weights_state.get(map_key)
            if prev_state != "loading":
                logger.warning(
                    f"mark_shared_weight_loaded: unexpected prev_state={prev_state} "
                    f"for name={name} device={device}"
                )
            self.shared_weights_state[map_key] = "ready"
        logger.debug(
            f"mark_shared_weight_loaded: name={name} device={device} -> ready"
        )
        return {"ok": True}

    def acquire_device_load_lock(self,
            role_name: str, instance_id: str,
            device: str,
            owner_id: str) -> dict:
        """尝试获取 per-device 权重加载互斥锁（非阻塞 try-acquire）。

        共享权重加载时同卡任一时刻只允许一个实例真显存构造 + 发布权重，避免跨
        模型类并发构造导致同卡显存峰值叠加。client 端轮询本方法直到 acquired=True
        （无 TTL，其它角色循环死等直到持锁者 release）。

        幂等：同一 owner_id 重复调用视为已持锁，返回 acquired=True。

        Args:
            device:   目标卡（规整后的 ``cuda:N``）。
            owner_id: 调用方本次 acquire 的唯一标识（pid+uuid）。

        Returns:
            {"acquired": bool, "holder": <当前持锁者 owner_id 或 None>}
        """
        with self.device_load_lock_guard:
            holder = self.device_load_lock_holder.get(device)
            if holder is None:
                self.device_load_lock_holder[device] = owner_id
                logger.info(
                    f"acquire_device_load_lock: device={device} "
                    f"owner={owner_id} -> ACQUIRED"
                )
                return {"acquired": True, "holder": owner_id}
            if holder == owner_id:
                return {"acquired": True, "holder": owner_id}
            return {"acquired": False, "holder": holder}

    def release_device_load_lock(self,
            role_name: str, instance_id: str,
            device: str,
            owner_id: str) -> dict:
        """释放 per-device 权重加载锁（仅持锁者可释放，放行下一个等待实例）。"""
        with self.device_load_lock_guard:
            holder = self.device_load_lock_holder.get(device)
            if holder == owner_id:
                del self.device_load_lock_holder[device]
                logger.info(
                    f"release_device_load_lock: device={device} "
                    f"owner={owner_id} -> RELEASED"
                )
                return {"released": True}
            logger.warning(
                f"release_device_load_lock: device={device} owner={owner_id} "
                f"not holder (holder={holder}); ignored"
            )
            return {"released": False, "holder": holder}

    def get_shared_weight_meta(self,
            role_name: str, instance_id: str,
            name: str,
            device: str) -> Optional[dict]:
        """查询已分配的共享权重 IpcMeta（供未调用 alloc_shared_weight 的进程动态获取）。

        Args:
            name:   权重名称。
            device: 存储设备。

        Returns:
            IpcMeta.to_dict()；若未找到则返回 None。
        """
        map_key = f"{name}__{device}"
        with self.shared_weights_lock:
            ipc_meta_obj = self.shared_weights_dict.get(map_key)
        if ipc_meta_obj is None:
            # 未找到是合法返回（None）：调用方（如 follower_bind_weights）用它探测某权重
            # owner 有没有发布过，查不到就走本地 fallback。故降为 debug，避免刷屏假 error。
            logger.debug(f"get_shared_weight_meta: not found name={name} device={device}")
            return None
        return ipc_meta_obj.to_dict()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Omni-Flow Memory Manager",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # ---------- 核心参数（单独传递，方便脚本和 launch.py 明确引用） ----------
    parser.add_argument(
        "--mm-name",
        type=str,
        default=None,
        help=(
            "Memory manager service name registered to Redis. "
            "Each resource group should use a unique name (e.g. memory_manager_llm_group) "
            "to avoid conflicts when multiple groups run on the same machine. "
            "Defaults to 'memory_manager' when not specified."
        ),
    )
    parser.add_argument(
        "--redis-host",
        type=str,
        default="127.0.0.1",
        help="Redis server host",
    )
    parser.add_argument(
        "--redis-port",
        type=int,
        default=6379,
        help="Redis server port",
    )
    parser.add_argument(
        "--redis-db",
        type=int,
        default=0,
        help="Redis database index",
    )
    # ---------- 其余所有配置：统一走 JSON ----------
    parser.add_argument(
        "--config-json",
        type=str,
        default="{}",
        help=(
            "JSON string carrying all non-core configuration fields, passed directly "
            "as **kwargs to MemoryManager.__init__(). "
            "Example keys: hbm_capacity_gb, cpu_capacity_gb, global_params_cpu_radio, "
            "global_params_ssd_radio, global_params_ssd_path, ib_device, redis_password, "
            "transfer_engine_chunk_size_limit_gb. "
            "If 'log_level' is present in the JSON it overrides --log-level."
        ),
    )
    # ---------- 日志级别：独立参数，可被 --config-json 中的 log_level 字段覆盖 ----------
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Logging level (can be overridden by log_level field inside --config-json)",
    )
    # ---------- 启动信息回写文件（可选）----------
    parser.add_argument(
        "--info-file",
        type=str,
        default=None,
        help=(
            "Path to a JSON file where the MM writes its actual port and ipc_path "
            "immediately after the ZMQ server is ready. "
            "The launcher reads this file instead of querying Redis to discover MM endpoints."
        ),
    )
    return parser.parse_args()


def main():
    args = _parse_args()

    # NPU 平台兼容:MM 内部用 torch.device("cuda:N") / torch.cuda.device() 等
    # 写死 CUDA 的 API(包括下游 alloc_share_tensor → torch.zeros(device='cuda:0')
    # 会触发 "Torch not compiled with CUDA enabled")。torch_npu.contrib.transfer_to_npu
    # 会把这些 API 全局重定向到 npu,只影响本进程,不污染 driver/worker。
    # 仅在 import torch_npu 成功时启用 — GPU 平台 import 失败,自动跳过。
    try:
        import torch_npu  # noqa: F401
        from torch_npu.contrib import transfer_to_npu  # noqa: F401
    except ImportError:
        pass

    # 解析 --config-json，JSON 中的字段将直接以 **kwargs 形式传入 MemoryManager
    try:
        cfg: Dict[str, Any] = json.loads(args.config_json)
    except json.JSONDecodeError as e:
        raise ValueError(f"--config-json 解析失败: {e}  原始值: {args.config_json!r}") from e

    # Redis 密码由 launcher 通过环境变量传递，避免出现在进程命令行中。
    redis_password = os.environ.pop("OMNI_FLOW_MM_REDIS_PASSWORD", None)
    if redis_password is not None:
        cfg["redis_password"] = redis_password

    # log_level：命令行参数作为基准，JSON 中若有同名字段则覆盖
    log_level: str = cfg.pop("log_level", args.log_level)
    logging.setup_logging(level=log_level)
    # 在创建 MM 的 ZMQ、transfer、preload 等线程池以及触页共享内存前绑核。
    apply_cpu_affinity_from_env(component=f"memory_manager:{args.mm_name}")

    manager = MemoryManager(
        mm_name=args.mm_name,
        redis_host=args.redis_host,
        redis_port=args.redis_port,
        redis_db=args.redis_db,
        **cfg,
    )

    # ZMQ server 已就绪，将 port/ipc_path 原子写入 info 文件（若指定），
    # 供 launcher 直接读取，无需经过 Redis。
    # 写入使用「先写临时文件再 rename」的原子操作，避免 launcher 读到半写文件。
    if args.info_file:
        import tempfile
        _info = json.dumps({"port": manager.port, "ipc_path": manager.http_server.ipc_path})
        _info_dir = os.path.dirname(os.path.abspath(args.info_file))
        os.makedirs(_info_dir, exist_ok=True)
        _fd, _tmp = tempfile.mkstemp(dir=_info_dir, suffix=".tmp")
        try:
            with os.fdopen(_fd, "w") as _f:
                _f.write(_info)
            os.replace(_tmp, args.info_file)
            logger.info(
                f"MM info written to '{args.info_file}': "
                f"port={manager.port}, ipc_path={manager.http_server.ipc_path}"
            )
        except Exception as _e:
            logger.warning(f"Failed to write MM info file '{args.info_file}': {_e}")
            try:
                os.unlink(_tmp)
            except OSError:
                pass

    def _shutdown(signum, frame):
        logger.info(f"Received signal {signum}, shutting down MemoryManager…")
        manager.stop()
        # Use os._exit() instead of sys.exit() to bypass Python's atexit
        # handlers and finalizers, which can block indefinitely when worker
        # threads are still running.  manager.stop() already performs
        # best-effort cleanup; the OS will reclaim remaining resources.
        os._exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    logger.info(
        f"MemoryManager started "
        f"(redis={args.redis_host}:{args.redis_port}, "
        f"config={cfg})"
    )

    # Block the main thread so the process stays alive until a signal arrives.
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info("KeyboardInterrupt received, shutting down…")
        manager.stop()
        os._exit(0)


if __name__ == "__main__":
    main()
