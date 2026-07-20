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
from concurrent.futures import ThreadPoolExecutor, Future as _CFuture
from typing import Dict, List, Optional, Any, Tuple, Union
from abc import ABC, abstractmethod
import threading
from functools import partial
from omni_flow.data_flow.ipc_meta import IpcMeta, alloc_share_tensor
from omni_flow.data_flow.tensor_meta import TensorMeta
from omni_flow.utils.zmq_server import ZmqServer
from omni_flow.control_flow.discovery.register import ServiceRegistry
from omni_flow.data_flow.memory_manager_client import MEMORY_MANAGER_PORT, MEMORY_MANAGER_ROLE_NAME, MEMORY_MANAGER_IPC_PATH, get_device_key
from omni_flow.data_flow.tmp_buffer_memory_pool.memory_pool import AllocationInfo, TmpBufferMemoryPool, get_tensor_from_buffer
from omni_flow.data_flow.global_params_memory_pool.paged_memory import PagedMemory, PAGE_MEMORY_DEFAULT_KEY, get_cartesian_product
from omni_flow.data_flow.global_params_memory_pool.slots_manager import SlotsManager, LevelStorage, _INTERNAL_REQ_ID
from omni_flow.data_flow.global_params_memory_pool.meta_manager import GlobalParamsMetaManager
from omni_flow.data_flow.transfer_engine import TransferEngine
from omni_flow.control_flow.roles.session_lock import SessionJobLock, SessionLockManager
from omni_flow.data_flow.global_params_memory_pool.layout_meta import LayoutMeta
from omni_flow.utils.dataclass_dict_convet import dataclass_to_dict
from omni_flow.utils.utils import hash_to_int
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


def _msgpack_default(obj):
    """msgpack 自定义序列化：处理 torch.dtype / torch.device / torch.Size 等不可直接打包的类型。"""
    if isinstance(obj, (torch.dtype, torch.device)):
        return str(obj)
    if isinstance(obj, (torch.Size, tuple)):
        return list(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not msgpack serializable")


class MemoryManager(TmpBufferPoolMixin, GlobalParamsPoolMixin, SessionLockManager):
    def __init__(self,
        mm_name: Optional[str] = None,
        redis_host: str = "127.0.0.1",
        redis_port: int = 6379,
        redis_db: int = 0,
        hbm_capacity_gb: Optional[List[float]] = None,
        cpu_capacity_gb: float = 0,
        global_params_cpu_radio: float = 0,
        global_params_ssd_radio: float = 0,
        redis_password: Optional[str] = None,
        disaggregation_ib_device: str = "",
        transfer_engine_chunk_size_limit_gb: int = 8,
        **kwargs,
    ):
        super().__init__()
        self.global_params_cpu_radio = global_params_cpu_radio
        self.global_params_ssd_radio = global_params_ssd_radio
        self.transfer_engine_chunk_size_limit = transfer_engine_chunk_size_limit_gb * (1024 ** 3)
        self.ip = ZmqServer.get_local_ip()
        self.transfer_engine = TransferEngine(
            hostname=self.ip,
            ib_device=disaggregation_ib_device,
        )

        _shm_prefix = (mm_name if mm_name else MEMORY_MANAGER_ROLE_NAME)

        hbm_capacities = hbm_capacity_gb if hbm_capacity_gb is not None else []
        cpu_capacity = cpu_capacity_gb

        self.local_mem_pool_dict: Dict[str, TmpBufferMemoryPool] = {}
        for gpu_id, capacity in enumerate(hbm_capacities):
            if capacity > 0:
                device_key = get_device_key(gpu_id)
                self.local_mem_pool_dict[device_key] = TmpBufferMemoryPool(
                    device_key,
                    int(capacity * (1024 ** 3)),
                    torch.device(f"cuda:{gpu_id}"),
                    max_chunk_size_bytes=self.transfer_engine_chunk_size_limit,
                    shm_name=f"{_shm_prefix}_{device_key}",
                )
        if cpu_capacity and cpu_capacity > 0:
            device_key = get_device_key("cpu")
            self.local_mem_pool_dict[device_key] = TmpBufferMemoryPool(
                device_key,
                int(cpu_capacity * (1024 ** 3)),
                "cpu",
                max_chunk_size_bytes=self.transfer_engine_chunk_size_limit,
                shm_name=f"{_shm_prefix}_{device_key}",
            )
        
        for k, v in self.local_mem_pool_dict.items():
            buffer_tensor = v.get_2d_buffer()
            for tensor in buffer_tensor:
                self.transfer_engine.register(tensor.data_ptr(), tensor.nbytes)

        self.local_mem_pool_meta_dict = {}
        for k, v in self.local_mem_pool_dict.items():
            self.local_mem_pool_meta_dict[k] = IpcMeta.from_tensor(v.buffer, v.buffer_name).to_dict()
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
        # 兼容性别名：旧代码用过 shared_weights_cv，移除阻塞逻辑后保留同名引用
        # 指向同一把锁，避免外部引用断裂。
        self.shared_weights_cv = self.shared_weights_lock

        # device → owner_token（当前持锁者）。共享权重加载时保证同卡任一时刻
        # 只有一个实例（不论模型类）真显存构造 + 发布，避免跨模型类并发构造
        # 导致同卡显存峰值叠加。非阻塞 try-acquire：client 端轮询直到拿到锁
        # （无 TTL：持锁者必须 release，其它角色循环死等）。
        # 见 acquire_device_load_lock / release_device_load_lock。
        self.device_load_lock_holder: Dict[str, str] = {}
        self.device_load_lock_guard = threading.Lock()
        
        # role_name 支持自定义（每个资源组使用不同名称，避免同机多组冲突）
        self.role_name = mm_name if mm_name else MEMORY_MANAGER_ROLE_NAME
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
        )
        # 启动自愈：一机一 MM 一 IP，且传输端口每次 port=0 动态绑定，故本机 IP 在
        # cprov 里的任何残留都属于上一个已退出进程的旧端口（节点监测的
        # dead=all-alive 覆盖不到 cprov 的传输端口）。无条件清掉，避免新进程的
        # 请求命中残留死端口后等满 30s ZMQ 超时才降级。不做网络探测，依据「本机
        # 新进程必然换端口」这一确定性事实，不会误删本进程的合法副本。
        try:
            self.global_params_meta_manager.cleanup_provider_by_ip(self.ip)
        except Exception as e:
            logger.warning(
                f"[MM-STARTUP] cleanup_provider_by_ip(ip={self.ip}) 失败，"
                f"将依赖节点监测兜底: {e}"
            )
        self.global_params_meta_manager.start()
        self._start_session_job_cleaner()

        # ── Preload 队列与工作线程 ────────────────────────────────────────
        # 队列中每个元素为 dict，字段与 preload_global_params 参数对应。
        # maxsize=0 表示不限大小，防止生产者阻塞。
        self._preload_queue: queue.Queue = queue.Queue(maxsize=0)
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
        logger.info(f"MemoryManager preload_max_concurrency={_max_concurrency}")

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
        logger.info(f"MemoryManager notifier_max_workers={_notifier_workers}")

        # ── Preload-notify 合批器（对照 kvbm events/batcher.rs）─────────────
        # 在 _notifier_executor 之上再加一层时间窗口合批：窗口内对同一
        # (name, session_id) 的多次 preload 通知合成一条（区间取并集）。
        self._notify_batch_window_s: float = float(
            kwargs.get("notify_batch_window_ms", 10)) / 1000.0
        self._notify_batch_max: int = int(kwargs.get("notify_batch_max", 1024))
        self._notify_pending: Dict[Tuple[str, str], List[Optional[int]]] = {}
        self._notify_pending_lock = threading.Lock()
        self._notify_flush_event = threading.Event()
        self._notify_stop = False
        self._notify_flush_thread = threading.Thread(
            target=self._preload_notify_flush_loop,
            name=f"{self.role_name}-notify-batcher",
            daemon=True,
        )
        self._notify_flush_thread.start()

    def stop(self):
        # __init__ 可能在创建 _preload_stop_event 之前就抛异常（例如
        # IpcMeta.from_tensor 触发 CUDA IPC handle 失败时）。此时 __del__ → stop()
        # 会撞 AttributeError 把原始异常掩盖掉。用一个最早期的标志位做早 return。
        if not getattr(self, "_preload_stop_event", None):
            return
        self._stop_session_job_cleaner()
        # 停止 preload 工作线程
        self._preload_stop_event.set()
        self._preload_queue.put(None)  # 哨兵，唤醒阻塞在 get() 的工作线程
        self._preload_thread.join(timeout=5)
        # 关闭 preload 派发线程池：不等待在途任务（lease/__exit__ 会兜底释放引用）。
        try:
            self._preload_executor.shutdown(wait=False)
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
            self._notifier_executor.shutdown(wait=False)
        except Exception as _e:
            logger.warning(f"[stop] notifier_executor shutdown failed: {_e}")
        self.global_params_meta_manager.stop()
        self.server_register.stop()
        self.http_server.stop()
        # 清理 tmp buffer 共享内存文件（/dev/shm/*.bin），防止泄漏耗尽容器内存
        for pool in list(getattr(self, "local_mem_pool_dict", {}).values()):
            try:
                pool.cleanup()
            except Exception:
                pass

    def __del__(self):
        self.stop()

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
        request_data = {}
        role_name = "?"
        instance_id = "?"
        method_name = "?"
        try:
            request_data = await zmq_req.json()
            method_name = request_data.get("method")
            role_name = request_data.get("role_name", "?")
            instance_id = request_data.get("instance_id", "?")
            params = request_data.get("params", {})

            if not method_name or not hasattr(self, method_name):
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
            # 在默认线程池中执行同步方法，避免阻塞 event loop：
            # copy_output_to_input 等方法含 RDMA copy（concurrent.futures.wait），
            # 必须在线程池中运行，event loop 才能继续响应其他 IPC 请求。
            result = await loop.run_in_executor(
                None, lambda: method(role_name, instance_id, **params)
            )
            elapsed = (time.monotonic() - t0) * 1000
            _dataflow_logger.debug(
                f"[MemoryManager] handle ok  "
                f"role={role_name} instance={instance_id} "
                f"method={method_name} elapsed={elapsed:.1f}ms"
            )
            return {
                "success": True,
                "result": dataclass_to_dict(result),
            }

        except Exception as e:
            elapsed = (time.monotonic() - t0) * 1000
            logger.error(
                f"[MemoryManager] handle error  "
                f"role={role_name} instance={instance_id} "
                f"method={method_name} elapsed={elapsed:.1f}ms  "
                f"error={e}",
                exc_info=True,
            )
            return {
                "success": False,
                "error": f"Internal server error: {str(e)}",
            }

    def _split_tensor_to_chunk(self, tensor) -> List[Tuple[int, int]]:
        """Split a tensor into chunks along dim-0 (page_count) so that each
        chunk does not exceed ``transfer_engine_chunk_size_limit_gb``.

        Args:
            tensor: A ``torch.Tensor`` whose first dimension is ``page_count``.

        Returns:
            List of ``(data_ptr, nbytes)`` tuples, one per chunk.
        """
        limit_bytes = self.transfer_engine_chunk_size_limit
        logger.debug(f"[_split_tensor_to_chunk] shape={tensor.shape} dtype={tensor.dtype} device={tensor.device} "
                     f"data_ptr={tensor.data_ptr():#x} nbytes={tensor.nbytes} contiguous={tensor.is_contiguous()}")
        total_pages = tensor.shape[0]
        # bytes per page (all dimensions after dim-0)
        bytes_per_page = tensor[0].nbytes
        # how many pages can fit in one chunk
        pages_per_chunk = max(1, limit_bytes // bytes_per_page) if bytes_per_page > 0 else total_pages

        result: List[Tuple[int, int]] = []
        start = 0
        while start < total_pages:
            end = min(start + pages_per_chunk, total_pages)
            chunk = tensor[start:end]
            # make sure we have a contiguous view so data_ptr() + nbytes is valid
            if not chunk.is_contiguous():
                assert False, f"chunk is not contiguous"
                chunk = chunk.contiguous()
            result.append((chunk.data_ptr(), chunk.nbytes))
            start = end
        return result

    def _iter_tensor_chunks(self, tensors):
        """Yield (ptr, size) for every chunk across all tensors."""
        for tensor in tensors:
            yield from self._split_tensor_to_chunk(tensor)

    def register_tensor_to_transfer_engine(self, tensors):
        chunks = list(self._iter_tensor_chunks(tensors))
        logger.info(f"[register_tensor_to_transfer_engine] registering {len(chunks)} chunk(s): "
                    + ", ".join(f"[{ptr:#x}, {ptr+size:#x}) {size//1024//1024}MB" for ptr, size in chunks))
        for ptr, size in chunks:
            try:
                self.transfer_engine.register(ptr, size)
            except Exception as e:
                logger.error(f"[register_tensor_to_transfer_engine] FAILED ptr={ptr:#x} size={size} error={e}")
                raise

    def unregister_tensor_from_transfer_engine(self, tensors):
        for ptr, size in self._iter_tensor_chunks(tensors):
            self.transfer_engine.deregister(ptr)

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
        logger.debug(f"Releasing tmp cache for req_id={req_id}, session_id={session_id}")
        key = (role_name, instance_id, session_id, req_id)

        # ── 1. 释放 tmp buffer ─────────────────────────────────────────────────────
        with self.local_mem_pool_rid_record_lock:
            if key in self.local_mem_pool_rid_record:
                for (param_name, device, alloc_info, _session_id) in self.local_mem_pool_rid_record[key]:
                    self.local_mem_pool_dict[device].free(alloc_info)
                del self.local_mem_pool_rid_record[key]

        # ── 2. 释放 global params slots 的 compute_ref_ids ──────────────────────────
        with self.global_params_rid_record_lock:
            gp_records = self.global_params_rid_record.pop(key, [])
        for record in gp_records:
            sm = self._get_slots_manager(record.name, "release_tmp_cache/global_params")
            if sm is None:
                continue
            all_slots = record.all_slots
            if all_slots:
                sm.free_slots(all_slots, req_id)
                _dataflow_logger.debug(
                    f"[release_tmp_cache] freed global_params slots via req_id={req_id}: "
                    f"name={record.name} matched={list(record.matched_slots)} "
                    f"new={list(record.new_slots)}"
                )

    def reassign_tmp_cache_refs(self,
            role_name, instance_id,
            batch_rid, member_rids, session_id):
        """将 ``batch_rid`` 持有的 tmp buffer 引用「先加后减」转移到 ``member_rids``。

        用于 DynamicBatching 合批接口（如 ``embedding_lookup``）：引擎以临时
        ``batch_rid`` 在 tmp pool 里分配一块聚合输出（embs / input_ids / offset），
        forward 把它**零拷贝切片**分发给 N 个成员请求（各自 gc_rid）。这些切片与聚合
        块是别名关系，聚合块的物理内存须存活到所有成员请求的下游 ``copy_output_to_input``
        完成。若 forward 内直接 ``release_tmp_cache(batch_rid)``，聚合块唯一引用归零被
        回收，下游随后读到脏数据（use-after-free）。

        本方法把聚合块的所有权从 ``batch_rid`` 原子转移到各成员 gc_rid：

          1. **去重** member_rids —— 每个唯一 rid 对母块恰好 +1，且 rid_record 恰好
             append 一条，与框架「每个 gc_rid 收尾一次 release_tmp_cache」严格 1:1 配平，
             避免重复 rid 导致引用计数残留、内存永不释放。
          2. **先加**：遍历 ``rid_record[batch_rid]`` 登记的母块 alloc_info（offset 天然
             正确，无需 slice 反查），对每个唯一 member_rid ``add_ref`` 并各记一条
             rid_record。
          3. **后减**：``release_tmp_cache(batch_rid)`` 释放 batch_rid 自己那份。

        引用计数全程路径为 ``1 →(+N)→ 1+N →(-1)→ N``，**无归零窗口**，因此 batch
        forward 返回后聚合块仍以 N 份引用（挂在 N 个 gc_rid 上）存活，稳稳撑到下游
        copy。各 gc_rid 在自己 GC 收尾时各 -1，最后一个归零才真正回收。
        """
        # ① 去重：保持顺序，每个唯一 rid 只处理一次
        unique_rids = list(dict.fromkeys(member_rids or []))
        key_batch = (role_name, instance_id, session_id, batch_rid)

        # ② 先加：母块对每个唯一 member_rid +1，并各记一条 rid_record。
        #    锁顺序与 release_tmp_cache 一致（rid_record_lock 在外，pool._lock 在 add_ref
        #    内部获取），避免与释放路径死锁。
        with self.local_mem_pool_rid_record_lock:
            records = list(self.local_mem_pool_rid_record.get(key_batch, []))
            if not records:
                logger.warning(
                    f"[reassign_tmp_cache_refs] no rid_record for batch_rid={batch_rid} "
                    f"(role={role_name} instance={instance_id} session={session_id}); "
                    f"nothing to reassign — batch buffer may already be freed"
                )
            for (param_name, device, alloc_info, _session_id) in records:
                for mrid in unique_rids:
                    ok = self.local_mem_pool_dict[device].add_ref(alloc_info)
                    if not ok:
                        logger.warning(
                            f"[reassign_tmp_cache_refs] add_ref FAILED for "
                            f"batch_rid={batch_rid} member_rid={mrid} param={param_name} "
                            f"offset={alloc_info.offset} — skip recording this ref"
                        )
                        continue
                    key_m = (role_name, instance_id, session_id, mrid)
                    self.local_mem_pool_rid_record.setdefault(key_m, []).append(
                        (param_name, device, alloc_info, session_id)
                    )

        # ③ 后减：释放 batch_rid 自己持有的那份（复用现成逐 alloc free 路径）。
        self.release_tmp_cache(role_name, instance_id, batch_rid, session_id)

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
        with self.shared_weights_cv:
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
            # MM 进程必须有所有目标 GPU 的可见性 (CUDA_VISIBLE_DEVICES) 才能
            # 在不同卡上分配；否则会落回默认卡，造成单卡累积 OOM。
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
            logger.info(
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
        logger.info(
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

    # 解析 --config-json，JSON 中的字段将直接以 **kwargs 形式传入 MemoryManager
    try:
        cfg: Dict[str, Any] = json.loads(args.config_json)
    except json.JSONDecodeError as e:
        raise ValueError(f"--config-json 解析失败: {e}  原始值: {args.config_json!r}") from e

    # log_level：命令行参数作为基准，JSON 中若有同名字段则覆盖
    log_level: str = cfg.pop("log_level", args.log_level)
    logging.setup_logging(level=log_level)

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
