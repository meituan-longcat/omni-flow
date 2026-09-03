import asyncio
import json
import math
import os
import socket
import threading
import time
import uuid
import concurrent.futures
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

import zmq
import zmq.asyncio
import msgpack

try:
    import omni_flow_zmq_rust
except ImportError:
    omni_flow_zmq_rust = None

from omni_flow.utils import logging

logger = logging.getLogger(__name__)


def _attach_mm_rpc_ingress(
    role_name: str, path: str, data: dict,
    recv_monotonic: float, queue_ms: Optional[float],
) -> None:
    """Attach MM-only transport timings without duplicating dispatch code."""
    if path == "/request" and role_name.startswith("memory_manager"):
        data["__transport_ingress_monotonic__"] = recv_monotonic
        data["__client_send_to_server_ingress_ms__"] = queue_ms


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------

def _msgpack_default(obj):
    """msgpack 默认序列化辅助：处理 torch.dtype / torch.device / torch.Size 等。"""
    try:
        import torch
        if isinstance(obj, (torch.dtype, torch.device)):
            return str(obj)
        if isinstance(obj, (torch.Size, tuple)):
            return list(obj)
    except ImportError:
        pass
    if isinstance(obj, tuple):
        return list(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not msgpack serializable")


# IPC 路由仅在目标为 loopback 时启用。
#
# 历史实现曾用「本机所有 IP 的集合」做判断（含真实外网 IP），但这会误判：
# 跨机调用时，目标 host 是远端的真实 IP，而该真实 IP 的字符串可能恰好与本机
# 某个网卡 IP 相同（NAT / 多网卡环境），或调用方把 self.ip 直接透传。
# 一旦误判为"本机"并走 IPC，目标 ipc_path 是远端主机的文件路径，本地不存在，
# 会在 poller.poll 卡满 timeout 后超时。
#
# 修复：只把标准 loopback 字面量视为本机。需要走 IPC 的调用方，必须显式把
# host 翻译为 "127.0.0.1"（或 "localhost" / "::1"）并同时提供 ipc_path。


def _get_local_ip() -> str:
    """获取本机主 IP 地址（独立 UDP trick，不依赖全局缓存）。"""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        try:
            return socket.gethostbyname(socket.gethostname())
        except Exception:
            return "127.0.0.1"

_LOOPBACK_HOSTS: frozenset = frozenset({"127.0.0.1", "localhost", "::1", "0.0.0.0", _get_local_ip()})

def _is_local_host(host: str) -> bool:
    """判断 host 是否是 loopback。

    仅识别标准 loopback 字面量（127.0.0.1 / localhost / ::1 / 0.0.0.0）；
    真实 IP 即使与本机某个网卡相同也不会被视为本机。这是为了避免跨机调用
    时 IPC 路由被错误触发。详见文件顶部 _LOOPBACK_HOSTS 注释。
    """
    if not host:
        return False
    return host in _LOOPBACK_HOSTS


# ---------------------------------------------------------------------------
# ZmqServer — 统一 TCP + IPC 双模式服务器
# ---------------------------------------------------------------------------
# 架构概览：
#   ┌──────────────────────────────────────────────────────────┐
#   │  ZmqServer（每个实例同时启动 TCP 和 IPC 两个 socket）       │
#   │                                                          │
#   │  TCP 端（asyncio ROUTER）                                 │
#   │    · 监听 tcp://host:port                                 │
#   │    · async handler（JSON 序列化）                         │
#   │    · 用于跨机通信 / ServiceRegistry 心跳                  │
#   │                                                          │
#   │  IPC 端（同步 ROUTER + ThreadPoolExecutor）【始终启用】    │
#   │    · 监听 ipc:///tmp/omni_flow_{role_name}_{uid}.ipc  │
#   │    · 将请求投递到 TCP 事件循环执行相同的 async handler      │
#   │    · 用于同机角色间/进程间高并发内部通信                    │
#   └──────────────────────────────────────────────────────────┘
#
# send_request() 自动路由：
#   · 调用时显式传入 ipc_path 且目标 host 是本机 → 走 IPC 通道（msgpack）
#   · 否则 → 走 TCP 通道（JSON）
#
# 典型用法（同机多 Role 互访）：
#   role_meta = server_register.get_role_meta(role)
#   await self.http_server.send_request(host=ip, port=port, path=...,
#                                       json_data=..., ipc_path=role_meta.ipc_path)
# ---------------------------------------------------------------------------


class ZmqServer:
    """ZMQ 双模式服务器（TCP + IPC），接口对标 HttpServer。

    传输层抽象，同时支持 TCP 和 IPC 两条通道。
    TCP 和 IPC 使用完全一致的帧格式：
        {"__path__": path, "data": payload, "__ts__": send_timestamp,
         "__timeout_ms__": client_timeout_ms}

    - __path__：路由路径，必填
    - data：业务 payload，由上层调用方和 handler 自行约定，传输层不感知业务格式
    - __ts__：发送端 Unix 时间戳（time.time()），服务端收到后计算并附加 __queue_ms__ 到响应
    - __timeout_ms__：客户端该请求的传输超时预算；IPC 入队以它为准，
      不再把所有调用都假设成旧的 5 秒超时。

    TCP 模式：
        - zmq.asyncio ROUTER，序列化：JSON
        - handler 通过 register_route(path, async_handler) 注册

    IPC 模式（默认启用，自动生成 /tmp/omni_flow_{role_name}_{uid}.ipc）：
        - 同步 zmq ROUTER + ThreadPoolExecutor，序列化：msgpack
        - 将请求投递到 TCP 事件循环执行相同的 async handler，适合同机高并发内部通信

    send_request() 智能路由：
        - 目标是本机 AND 提供了 ipc_path 参数 → 走 IPC 通道
        - 否则 → 走 TCP 通道
    """

    def __init__(
        self,
        host: str,
        port: int,
        role_name: str = "unknown",
        ipc_path: Optional[str] = None,
        ipc_max_workers: int = None,
        msgpack_default_fn: Callable = None,
    ):
        """
        Args:
            host:               TCP 监听地址
            port:               TCP 监听端口（0 = 系统自动分配）
            role_name:          角色名称（日志用）
            ipc_path:           IPC socket 文件路径；None 时自动生成（含随机数，全局唯一）
            ipc_max_workers:    IPC 服务端线程池大小。
                                None（默认）表示无界线程池，线程数随负载自动伸缩，
                                无需手动调整；显式传入正整数时作为上限（适合资源受限场景）。
                                说明：_ipc_dispatch 每个线程只阻塞在 copy_output_to_input
                                等极短操作（<10ms），并发槽位会被快速释放，通常无需限制。
            msgpack_default_fn: msgpack 序列化的 default 函数（处理自定义类型）
        """
        self.host = host
        self.port = port
        self.actual_port: Optional[int] = None
        self.role_name = role_name
        if ipc_path is None:
            # 含随机数确保同机多实例不冲突
            _uid = uuid.uuid4().hex[:8]
            ipc_path = f"/tmp/omni_flow_{role_name}_{_uid}_{os.getuid()}.ipc"
        self.ipc_path = ipc_path

        # ------- TCP 侧（asyncio IO Loop）-------
        self._routes: Dict[str, Callable] = {}
        # 标记哪些 route 必须在 worker loop 上执行（业务长任务）。
        # dispatch 层据此自动 run_coroutine_threadsafe 到 worker_loop，
        # handler 内部无需再手动 submit_coroutine。
        self._routes_worker: Dict[str, bool] = {}
        self._ctx: Optional[zmq.asyncio.Context] = None
        self._router: Optional[zmq.asyncio.Socket] = None
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self._tcp_thread: Optional[threading.Thread] = None
        self._started = threading.Event()
        self._start_error: Optional[Exception] = None
        self._running = False
        # _tcp_dealers 已废弃（保留字段兼容外部引用）。
        # _send_tcp_request 改为每请求创建临时 DEALER，避免多协程并发 send/recv 乱序。
        self._tcp_dealers: Dict[str, zmq.asyncio.Socket] = {}

        # ------- Worker Loop（业务协程专用，独立线程）-------
        # 与 IO Loop 完全隔离：业务 forward / generate 等协程运行在这里，
        # IO Loop 永远只做纯网络收发，不受业务阻塞影响。
        self.worker_loop: Optional[asyncio.AbstractEventLoop] = None
        self._worker_thread: Optional[threading.Thread] = None
        self._worker_started = threading.Event()
        self._worker_start_error: Optional[Exception] = None

        # ------- IPC 侧（同步 + 线程池）-------
        # _ipc_max_workers=None 表示无界（由 Python 自动管理线程数）。
        # 背压保护阈值：队列积压超过此值时主动拒绝新请求；
        # 无界模式下取固定值 256，有界模式下取 max_workers * 4。
        self._ipc_max_workers = ipc_max_workers
        self._ipc_overload_threshold: int = (
            256 if ipc_max_workers is None else ipc_max_workers * 4
        )
        self._msgpack_default_fn = msgpack_default_fn or _msgpack_default
        # Rust IPC is enabled by default. Set either flag to "0" to force the
        # corresponding pyzmq implementation. Deployments without the optional
        # extension retain the existing automatic pyzmq fallback.
        self._use_rust_ipc_client = (
            os.environ.get("__OMNI_FLOW_USE_RUST_ZMQ_IPC_CLIENT__", "1") == "1"
            and omni_flow_zmq_rust is not None
        )
        # Phase 2 keeps Python route lookup and async handler scheduling, but
        # moves IPC ROUTER poll/recv/send ownership into the Rust extension.
        self._use_rust_ipc_server = (
            os.environ.get("__OMNI_FLOW_USE_RUST_ZMQ_IPC_SERVER__", "1") == "1"
            and omni_flow_zmq_rust is not None
            and hasattr(omni_flow_zmq_rust, "RustIpcRouter")
        )
        self._rust_ipc_router = None
        # Rust owns the bounded raw-bytes ingress mailbox. A Python dispatcher
        # pulls batches from it, so the ROUTER owner never enters Python/GIL.
        self._rust_ipc_max_ingress_batch = max(
            1, int(os.environ.get("__OMNI_FLOW_RUST_IPC_INGRESS_BATCH__", "8"))
        )
        self._rust_ipc_ingress_capacity = max(
            1,
            int(
                os.environ.get(
                    "__OMNI_FLOW_RUST_IPC_INGRESS_CAPACITY__",
                    str(self._ipc_overload_threshold),
                )
            ),
        )
        self._rust_ingress_dispatch_stop = threading.Event()
        self._rust_ingress_dispatcher: Optional[threading.Thread] = None
        # P1: avoid the IPC executor worker that only blocks in
        # future.result(). The ingress dispatcher schedules the handler on its
        # final asyncio loop; task completion submits the Rust reply.
        self._rust_ipc_direct_loop_dispatch = (
            os.environ.get("__OMNI_FLOW_RUST_IPC_DIRECT_LOOP_DISPATCH__", "1") == "1"
        )
        self._rust_direct_tasks_lock = threading.Lock()
        self._rust_direct_tasks = 0
        self._rust_direct_tasks_drained = threading.Event()
        self._rust_direct_tasks_drained.set()
        if self._use_rust_ipc_client:
            logger.info("[%s] Rust IPC client enabled", self.role_name)
        if self._use_rust_ipc_server:
            logger.info(
                "[%s] Rust IPC ROUTER server enabled (direct_loop_dispatch=%s)",
                self.role_name, self._rust_ipc_direct_loop_dispatch,
            )
        if os.environ.get("__OMNI_FLOW_USE_RUST_ZMQ_IPC_CLIENT__", "1") == "1" \
                and omni_flow_zmq_rust is None:
            logger.warning(
                "[%s] Rust IPC client requested but omni_flow_zmq_rust is unavailable; "
                "falling back to pyzmq",
                self.role_name,
            )
        if os.environ.get("__OMNI_FLOW_USE_RUST_ZMQ_IPC_SERVER__", "1") == "1" \
                and not self._use_rust_ipc_server:
            logger.warning(
                "[%s] Rust IPC ROUTER requested but extension is unavailable or too old; "
                "falling back to pyzmq",
                self.role_name,
            )
        self._ipc_context: Optional[zmq.Context] = None
        self._ipc_socket: Optional[zmq.Socket] = None
        # [DEPRECATED] _ipc_send_lock 只串行化 send-vs-send，不能保护与 recv 线程
        # 的并发；libzmq ROUTER 非线程安全（read 与 write 之间也不行），高并发下
        # 会触发 src/fq.cpp 内部 zmq_assert(!_more) 直接 abort。
        # 现在改为：ROUTER 由 IPC 单线程独占；worker 通过 inproc PUSH 把 reply
        # 投回 IPC 线程，由 IPC 线程在 ROUTER 上 send，严格 socket-per-thread。
        # 本字段保留仅用于潜在的 fallback / 旧引用兼容，新代码路径不再使用。
        self._ipc_send_lock = threading.Lock()
        self._ipc_executor: Optional[ThreadPoolExecutor] = None
        self._ipc_stop_event = threading.Event()
        self._ipc_thread: Optional[threading.Thread] = None
        self._ipc_started = threading.Event()
        self._ipc_start_error: Optional[Exception] = None
        # ── inproc reply bridge（修复 libzmq fq.cpp:80 并发 abort）──────────
        # PULL 由 IPC 线程持有并 bind；每个 worker 线程通过 thread-local PUSH
        # connect 同一个 inproc endpoint，把响应投回 IPC 线程统一 ROUTER send。
        # inproc 走 Context 内 lock-free 队列，~100ns 延迟，不会成为瓶颈。
        self._reply_inproc_endpoint: Optional[str] = None
        self._reply_puller: Optional[zmq.Socket] = None
        self._reply_pusher_tls = threading.local()
        # 记录所有已创建的 PUSH socket，stop() 时统一关闭，避免泄漏
        self._reply_pushers: List[zmq.Socket] = []
        self._reply_pushers_lock = threading.Lock()
        # IPC 客户端专用线程池：隔离 _send_ipc_sync 调用，避免超时请求
        # 占用 asyncio 全局默认线程池的槽位，导致其他 run_in_executor 任务饿死。
        # 客户端池同样采用无界模式（ipc_max_workers=None 时），保持与服务端一致的弹性策略。
        _client_workers = None if ipc_max_workers is None else max(ipc_max_workers, 16)
        self._ipc_client_executor: ThreadPoolExecutor = ThreadPoolExecutor(
            max_workers=_client_workers,
            thread_name_prefix=f"ipc-client-{role_name}",
        )
        # 客户端 IPC DEALER 连接池（C 优化：省掉每帧 connect/close）。
        # 按 (线程, ipc_path) 缓存持久 DEALER：_ipc_client_executor 的每个 worker
        # 线程内 send→recv 严格串行（run_in_executor 单任务），不存在同 socket 并发；
        # 跨线程各自独立 socket（thread-local），天然隔离，无需锁保护 send/recv。
        # tls.socks 是 {ipc_path: DEALER}；_client_dealers 登记所有已建 socket，
        # stop() 时统一关闭，避免泄漏。
        self._client_dealer_tls = threading.local()
        self._client_dealers: List[zmq.Socket] = []
        self._client_dealers_lock = threading.Lock()
        # 旧客户端未携带请求局部 ``__timeout_ms__`` 时的兼容阈值。
        # 新客户端按真实 transport timeout 推导 deadline：角色调用通常
        # 允许 600s，MemoryManager 元数据/数据搬运使用更短的有界预算。
        self._ipc_queue_timeout_ms: float = 4500.0
        # IPC handler 执行上限（秒）：防止 handler 死锁永久占用 worker 线程。
        # 源头节点 handler 在同步反压模型下要驱动整张图跑完（图像生成 ~60s+），
        # 默认 60s 比一次生成还短会误掐断。与 ZmqTransport.send_timeout 同源，
        # 用 __OMNI_FLOW_SEND_TIMEOUT__ 配置（默认 600s）。
        self._ipc_handler_timeout: float = float(
            os.environ.get("__OMNI_FLOW_SEND_TIMEOUT__", "600")
        )

        # 注册默认 health 路由
        self.register_route('/health', self._handle_health)

    # ------------------------------------------------------------------
    # 路由 / Handler 注册
    # ------------------------------------------------------------------

    def register_route(self, path: str, handler: Callable, run_in_worker: bool = False):
        """注册路由 handler（TCP 和 IPC 共用）。

        Args:
            path:           路由路径（如 '/request'）
            handler:        async def handler(request: ZmqRequest) -> dict
            run_in_worker:  True 时 dispatch 层自动用 run_coroutine_threadsafe
                            把 handler 投到 worker_loop 执行，IO loop 只等 future。
                            适合业务侧长/阻塞任务（> 数毫秒），避免阻塞网络收发。
                            False（默认）时 handler 直接在 IO loop 上跑，适合
                            极轻量的 ACK 型 handler（如 health、callback 转发）。

        内部约定：
        - TCP 通道：IO loop 接收请求 → dispatch 按 run_in_worker 路由
        - IPC 通道：IPC 线程池 → asyncio.run_coroutine_threadsafe 到 IO loop
          → dispatch 按 run_in_worker 路由（若需 worker，再跳一次）
        """
        self._routes[path] = handler
        self._routes_worker[path] = bool(run_in_worker)
        logger.debug(
            f"[{self.role_name}] Registered route: {path} "
            f"(run_in_worker={run_in_worker})"
        )

    async def _invoke_handler(self, handler: Callable, request: "ZmqRequest", path: str):
        """按路由标记在正确的 loop 上执行 handler。

        run_in_worker=True：通过 run_coroutine_threadsafe 投到 worker_loop，
            当前 loop（IO loop）用 asyncio.wrap_future 等待完成，不占用 IO loop 的
            协程调度器（loop 可继续处理其他 task）。
        run_in_worker=False：直接 await，保持原行为（handler 在调用方 loop 上跑）。
        """
        if self._routes_worker.get(path) and self.worker_loop is not None \
                and self.worker_loop.is_running():
            # IPC 可直接把 _invoke_handler 投到 worker loop；此时已经位于目标 loop，
            # 必须直接 await，避免同 loop run_coroutine_threadsafe 后自等造成死锁。
            try:
                current_loop = asyncio.get_running_loop()
            except RuntimeError:
                current_loop = None
            if current_loop is self.worker_loop:
                return await handler(request)
            # run_coroutine_threadsafe 返回 concurrent.futures.Future；
            # asyncio.wrap_future 把它适配为 awaitable，IO loop 不阻塞。
            cf = asyncio.run_coroutine_threadsafe(handler(request), self.worker_loop)
            return await asyncio.wrap_future(cf)
        return await handler(request)

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------

    def submit_coroutine(self, coro) -> "concurrent.futures.Future":
        """将协程提交到 Worker Loop（业务专用 loop）执行。

        从任意线程调用均安全（包括 IO loop 线程自身）。
        返回 concurrent.futures.Future，可用 .result(timeout) 在外部线程阻塞等待。
        在 Worker Loop 协程内部应直接 await，而非调用本方法。

        Returns:
            concurrent.futures.Future
        """
        loop = self.worker_loop
        if loop is None or not loop.is_running():
            raise RuntimeError(f"[{self.role_name}] ZmqServer worker loop is not running")
        return asyncio.run_coroutine_threadsafe(coro, loop)

    def _run_worker_loop(self):
        """后台线程：业务专用 asyncio loop，与 IO Loop 完全隔离。"""
        try:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self.worker_loop = loop
        except Exception as e:
            logger.error(f"[{self.role_name}] Worker loop start failed: {e}", exc_info=True)
            self._worker_start_error = e
            self._worker_started.set()
            return
        # Publish readiness from the loop's first runnable callback.  Merely
        # constructing the loop is too early: callers may immediately submit
        # coroutines and ``is_running()`` must already be true when start()
        # returns.
        def publish_ready():
            logger.info(f"[{self.role_name}] Worker loop started")
            self._worker_started.set()

        loop.call_soon(publish_ready)
        try:
            loop.run_forever()
        finally:
            loop.close()
            logger.info(f"[{self.role_name}] Worker loop stopped")

    def start(self):
        """启动 ZMQ 服务器（非阻塞）。

        同时启动 TCP 服务（IO Loop）、IPC 服务和 Worker Loop。
        start() 返回前三者均已就绪。
        """
        # 启动 TCP 侧（IO Loop）
        self._running = True
        self._tcp_thread = threading.Thread(
            target=self._run_tcp_server,
            daemon=True,
            name=f"ZmqServer-TCP-{self.role_name}",
        )
        self._tcp_thread.start()
        if not self._started.wait(timeout=10.0):
            raise RuntimeError(f"[{self.role_name}] ZMQ TCP server startup timeout")
        if self._start_error is not None:
            raise RuntimeError(
                f"[{self.role_name}] ZMQ TCP server failed to start: {self._start_error}"
            ) from self._start_error

        # 启动 IPC 侧
        self._ipc_thread = threading.Thread(
            target=self._run_ipc_server,
            daemon=True,
            name=f"ZmqServer-IPC-{self.role_name}",
        )
        self._ipc_thread.start()
        if not self._ipc_started.wait(timeout=10.0):
            raise RuntimeError(f"[{self.role_name}] ZMQ IPC server startup timeout")
        if self._ipc_start_error is not None:
            raise RuntimeError(
                f"[{self.role_name}] ZMQ IPC server failed to start: {self._ipc_start_error}"
            ) from self._ipc_start_error

        # 启动 Worker Loop（业务协程专用）
        self._worker_thread = threading.Thread(
            target=self._run_worker_loop,
            daemon=True,
            name=f"ZmqServer-Worker-{self.role_name}",
        )
        self._worker_thread.start()
        if not self._worker_started.wait(timeout=10.0):
            raise RuntimeError(f"[{self.role_name}] ZMQ Worker loop startup timeout")
        if self._worker_start_error is not None:
            raise RuntimeError(
                f"[{self.role_name}] ZMQ Worker loop failed to start: {self._worker_start_error}"
            ) from self._worker_start_error

        # The Rust IPC ROUTER may accept before the worker loop is ready, but
        # its bounded mailbox absorbs that brief interval. Start the Python
        # pull dispatcher only after both target loops are available.
        if self._use_rust_ipc_server:
            self._rust_ingress_dispatch_stop.clear()
            self._rust_ingress_dispatcher = threading.Thread(
                target=self._run_rust_ingress_dispatcher,
                daemon=True,
                name=f"ZmqServer-RustIngress-{self.role_name}",
            )
            self._rust_ingress_dispatcher.start()

    def stop(self):
        """停止所有 ZMQ 服务。

        关键停止顺序（修复 hang 问题）：
        1. 先停 IPC 接收循环（_ipc_stop_event.set()）——阻止新请求入队。
        2. 等待 IPC executor 中所有 in-flight _ipc_dispatch 完成（shutdown wait=True）。
           _ipc_dispatch 内部调用 future.result(timeout=_ipc_handler_timeout)，此时
           TCP asyncio loop 仍在运行，协程能正常执行完毕，future 可以正常 resolve，
           不会 hang。
        3. 全部任务排空后，再 call_soon_threadsafe(loop.stop)，安全停止 TCP loop。
        4. 最后关闭 socket / context。

        原有顺序（先 loop.stop，再 executor.shutdown）会导致：
        _ipc_dispatch 已提交到 loop 的协程因 loop 已停而永远不 resolve，
        future.result(timeout=_ipc_handler_timeout) 卡满超时 → hang。
        """
        self._running = False
        # ── 步骤 1：停止 IPC 接收循环，不再接收新请求 ──────────────────────
        self._ipc_stop_event.set()
        self._rust_ingress_dispatch_stop.set()
        if self._rust_ingress_dispatcher is not None and self._rust_ingress_dispatcher.is_alive():
            self._rust_ingress_dispatcher.join(timeout=2.0)
        self._rust_ingress_dispatcher = None
        # ── 步骤 2：等待已入队的 IPC 任务全部完成（此时 TCP loop 仍运行）──
        # P1 direct-to-loop tasks have no executor waiter. Keep both asyncio
        # loops alive until every admitted task has completed its Rust reply.
        if self._rust_ipc_direct_loop_dispatch:
            if not self._rust_direct_tasks_drained.wait(timeout=self._ipc_handler_timeout):
                logger.warning(
                    "[%s] Rust direct IPC tasks did not drain within %ss",
                    self.role_name, self._ipc_handler_timeout,
                )
        # cancel_futures=True 取消尚未开始的任务；已在运行的 _ipc_dispatch
        # 会在 future.result(timeout=_ipc_handler_timeout) 内自然完成（loop 还活着，协程可运行）。
        self._ipc_client_executor.shutdown(wait=True, cancel_futures=True)
        if self._ipc_executor is not None:
            self._ipc_executor.shutdown(wait=True, cancel_futures=True)
        # Rust owner stays alive until Python dispatchers have produced their
        # final replies; stop it only after the executor is drained.
        if self._rust_ipc_router is not None:
            try:
                reply_count, avg_egress_us, max_egress_us = self._rust_ipc_router.egress_stats()
                logger.info(
                    "[%s] Rust IPC egress stats replies=%d avg_queue_to_send_us=%.1f "
                    "max_queue_to_send_us=%.1f",
                    self.role_name, reply_count, avg_egress_us, max_egress_us,
                )
                self._rust_ipc_router.stop()
            except Exception as e:
                logger.warning("[%s] Rust IPC ROUTER stop failed: %s", self.role_name, e)
            self._rust_ipc_router = None
        # ── 步骤 3：IPC 任务全部结束后，安全停止 TCP asyncio loop ───────────
        if self.loop is not None and not self.loop.is_closed():
            try:
                self.loop.call_soon_threadsafe(self.loop.stop)
            except RuntimeError:
                # loop 已经关闭，忽略
                pass
        if self.worker_loop is not None and not self.worker_loop.is_closed():
            try:
                self.worker_loop.call_soon_threadsafe(self.worker_loop.stop)
            except RuntimeError:
                pass
        # 等待线程退出，再关闭 socket/context（否则 zmq 会 hang）
        current_thread = threading.current_thread()
        if (self._tcp_thread is not None and self._tcp_thread.is_alive()
                and self._tcp_thread is not current_thread):
            self._tcp_thread.join(timeout=5.0)
        if (self._worker_thread is not None and self._worker_thread.is_alive()
                and self._worker_thread is not current_thread):
            self._worker_thread.join(timeout=5.0)
        if (self._ipc_thread is not None and self._ipc_thread.is_alive()
                and self._ipc_thread is not current_thread):
            self._ipc_thread.join(timeout=5.0)
        # ── 步骤 4：所有 worker 已结束，安全关闭 socket/context ─────────────
        # TCP 侧
        if self._router is not None:
            try:
                self._router.close(linger=0)
            except Exception:
                pass
        if self._ctx is not None:
            try:
                # destroy(linger=0) 强制关闭 context 下所有尚存 socket，
                # 避免异步协程遗留 socket 时 ctx.term() 无限阻塞（多 MM 同进程测试）。
                self._ctx.destroy(linger=0)
            except Exception:
                pass
        # IPC 侧
        # 关闭顺序：先关 PUSH（worker 已 shutdown 不再使用），再关 PULL，再关 ROUTER。
        with self._reply_pushers_lock:
            for s in self._reply_pushers:
                try:
                    s.close(linger=0)
                except Exception:
                    pass
            self._reply_pushers.clear()
        # 客户端 IPC DEALER 池（C 优化）：_ipc_client_executor 已 shutdown(wait=True)，
        # worker 线程已退出，其 thread-local socket 可安全统一关闭。
        with self._client_dealers_lock:
            for s in self._client_dealers:
                try:
                    s.close(linger=0)
                except Exception:
                    pass
            self._client_dealers.clear()
        if self._reply_puller is not None:
            try:
                self._reply_puller.close(linger=0)
            except Exception:
                pass
        if self._ipc_socket is not None:
            try:
                self._ipc_socket.close(linger=0)
            except Exception:
                pass
        if self._ipc_context is not None:
            try:
                self._ipc_context.destroy(linger=0)
            except Exception:
                pass
        # IPC socket 文件清理（bind 时会自动重建，残留不影响但更干净）
        try:
            if self.ipc_path and os.path.exists(self.ipc_path):
                os.remove(self.ipc_path)
        except OSError:
            pass
        logger.info(f"[{self.role_name}] ZMQ Server stopped")

    # ------------------------------------------------------------------
    # TCP 服务器（asyncio）
    # ------------------------------------------------------------------

    def _run_tcp_server(self):
        """后台线程：asyncio 事件循环 + ROUTER socket。"""
        try:
            self.loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self.loop)
            # MM handler 通过 ``loop.run_in_executor(None, ...)`` 把同步 method
            # 扔到 default executor。Python 3.x 的 default executor 默认线程数
            # 仅 ``min(32, cpu+4) = 32``，权重风暴期单条 alloc cuda buffer ~1.2s，
            # 32 线程很容易被打满，导致后到的 alloc/polling 排队 30s+ 触发超时。
            # 显式调大到 256，给同时上百个 RPC 留并发空间。
            try:
                self.loop.set_default_executor(
                    ThreadPoolExecutor(
                        max_workers=256,
                        thread_name_prefix=f"zmq-handler-{self.role_name}",
                    )
                )
            except Exception as _e:
                logger.warning(
                    f"[{self.role_name}] failed to set default executor: {_e}; "
                    f"fallback to asyncio default (max_workers=min(32, cpu+4))"
                )
            self._ctx = zmq.asyncio.Context()
            self._router = self._ctx.socket(zmq.ROUTER)

            if self.port == 0:
                self.actual_port = self._router.bind_to_random_port(f"tcp://{self.host}")
            else:
                self._router.bind(f"tcp://{self.host}:{self.port}")
                self.actual_port = self.port

            logger.info(
                f"[{self.role_name}] ZMQ TCP Server started on "
                f"{self.host}:{self.actual_port}"
            )
            self._started.set()
            # run_forever：loop.stop() 会正常退出，无需 run_until_complete
            # _tcp_serve_loop 通过 ensure_future 作为独立 Task 运行，
            # loop.stop() 后 Task 被自动取消，不会抛 RuntimeError
            self.loop.run_until_complete(self._tcp_serve_loop())
        except RuntimeError as e:
            if "Event loop stopped before Future completed" in str(e):
                # stop() 调用 loop.stop() 后 run_until_complete 抛此异常，属于正常停机路径
                logger.debug(f"[{self.role_name}] ZMQ TCP server loop stopped (normal shutdown)")
            else:
                logger.error(f"[{self.role_name}] ZMQ TCP server error: {e}", exc_info=True)
                self._start_error = e
                self._started.set()
        except Exception as e:
            logger.error(f"[{self.role_name}] ZMQ TCP server error: {e}", exc_info=True)
            self._start_error = e
            self._started.set()

    async def _tcp_serve_loop(self):
        """TCP ROUTER 接收循环。"""
        while self._running:
            try:
                frames = await self._router.recv_multipart()
                if len(frames) < 2:
                    continue
                identity = frames[0]
                payload_bytes = frames[-1]
                asyncio.ensure_future(
                    self._tcp_dispatch(identity, payload_bytes),
                )
            except asyncio.CancelledError:
                # loop.stop() 触发 recv_multipart 取消，正常退出
                break
            except zmq.ZMQError as e:
                if self._running:
                    logger.error(f"[{self.role_name}] TCP ZMQ recv error: {e}")
            except Exception as e:
                if self._running:
                    logger.error(f"[{self.role_name}] TCP serve loop error: {e}", exc_info=True)

    async def _tcp_dispatch(self, identity: bytes, payload_bytes: bytes):
        """解析 JSON payload，路由到对应 async handler，发送 JSON 回复。"""
        recv_ts = time.time()
        recv_monotonic = time.monotonic()
        try:
            payload = json.loads(payload_bytes.decode("utf-8"))
        except Exception as e:
            await self._tcp_send_reply(identity, {"success": False, "error": f"Invalid JSON: {e}"})
            return

        path = payload.get("__path__", "/")
        data = payload.get("data", {})
        queue_ms = self._calc_queue_ms(payload.get("__ts__"), recv_ts)
        _attach_mm_rpc_ingress(
            self.role_name, path, data, recv_monotonic, queue_ms
        )

        handler = self._routes.get(path)
        if handler is None:
            await self._tcp_send_reply(identity, {"success": False, "error": f"Route not found: {path}"})
            return

        try:
            result = await self._invoke_handler(handler, ZmqRequest(path=path, data=data), path)
            if result is None:
                result = {"success": True}
            if queue_ms is not None:
                result["__queue_ms__"] = queue_ms
            await self._tcp_send_reply(identity, result)
        except Exception as e:
            logger.error(f"[{self.role_name}] TCP handler error path={path}: {e}", exc_info=True)
            await self._tcp_send_reply(identity, {"success": False, "error": str(e)})

    async def _tcp_send_reply(self, identity: bytes, data: dict):
        try:
            await self._router.send_multipart([identity, b"", json.dumps(data).encode("utf-8")])
        except Exception as e:
            logger.error(f"[{self.role_name}] TCP send reply error: {e}")

    # ------------------------------------------------------------------
    # IPC 服务器（同步 + ThreadPoolExecutor）
    # ------------------------------------------------------------------

    def _run_ipc_server(self):
        """后台线程：Python ROUTER fallback，或启动 Rust ROUTER owner。"""
        if self._use_rust_ipc_server:
            self._run_rust_ipc_server()
            return
        try:
            if os.path.exists(self.ipc_path):
                os.remove(self.ipc_path)

            self._ipc_context = zmq.Context()
            self._ipc_socket = self._ipc_context.socket(zmq.ROUTER)
            self._ipc_socket.bind(f"ipc://{self.ipc_path}")

            # inproc reply bridge：必须先 bind PULL 再让 worker connect PUSH。
            # 同一 Context 内 inproc，不走内核，~100ns 延迟。
            self._reply_inproc_endpoint = (
                f"inproc://ipc-reply-{self.role_name}-{id(self):x}"
            )
            self._reply_puller = self._ipc_context.socket(zmq.PULL)
            self._reply_puller.bind(self._reply_inproc_endpoint)

            self._ipc_executor = ThreadPoolExecutor(
                max_workers=self._ipc_max_workers,  # None = 无界，随负载自动伸缩
                thread_name_prefix=f"ipc-zmq-{self.role_name}",
            )

            logger.info(f"[{self.role_name}] ZMQ IPC Server started at ipc://{self.ipc_path}")
            self._ipc_started.set()
            self._ipc_serve_loop()
        except Exception as e:
            logger.error(f"[{self.role_name}] ZMQ IPC server error: {e}", exc_info=True)
            self._ipc_start_error = e
            self._ipc_started.set()

    def _run_rust_ipc_server(self):
        """启动 Phase 2 Rust ROUTER，并保留 Python executor/handler 语义。"""
        try:
            if os.path.exists(self.ipc_path):
                os.remove(self.ipc_path)
            if not self._rust_ipc_direct_loop_dispatch:
                self._ipc_executor = ThreadPoolExecutor(
                    max_workers=self._ipc_max_workers,
                    thread_name_prefix=f"ipc-rust-dispatch-{self.role_name}",
                )
            self._rust_ipc_router = omni_flow_zmq_rust.RustIpcRouter()
            self._rust_ipc_router.start(
                self.ipc_path,
                self._ipc_overload_threshold,
                self._rust_ipc_ingress_capacity,
                self._rust_ipc_max_ingress_batch,
            )
            logger.info("[%s] Rust IPC ROUTER started at ipc://%s", self.role_name, self.ipc_path)
            self._ipc_started.set()
            # The Rust owner thread performs poll/recv/send. This thread only
            # remains available for lifecycle symmetry with the Python fallback.
            self._ipc_stop_event.wait()
        except Exception as e:
            logger.error("[%s] Rust IPC ROUTER startup error: %s", self.role_name, e, exc_info=True)
            self._ipc_start_error = e
            self._ipc_started.set()

    def _run_rust_ingress_dispatcher(self):
        """Pull raw IPC ingress batches without making the ROUTER owner acquire GIL."""
        while True:
            router = self._rust_ipc_router
            if router is None:
                return
            try:
                # The extension releases GIL while the mailbox is empty, then
                # returns the first request plus immediately available peers.
                requests = router.recv_ingress_batch(
                    self._rust_ipc_max_ingress_batch, 100,
                )
            except Exception as e:
                if not self._rust_ingress_dispatch_stop.is_set():
                    logger.warning("[%s] Rust IPC ingress receive failed: %s", self.role_name, e)
                return
            if requests:
                self._on_rust_ipc_requests(requests)
                continue
            if self._rust_ingress_dispatch_stop.is_set():
                return

    def _on_rust_ipc_requests(self, requests: List[Tuple[bytes, bytes]]):
        """Python ingress dispatcher batch: decode/enqueue only, never await handlers.

        The Rust ROUTER only writes raw bytes to its bounded ingress mailbox;
        this dedicated dispatcher performs all Python/GIL work after pulling a
        bounded batch, without adding an idle aggregation delay.
        """
        for identity, payload in requests:
            try:
                request_data = msgpack.unpackb(payload, raw=False)
                if not isinstance(request_data, dict):
                    raise TypeError("IPC request must decode to a map")
            except Exception as e:
                self._send_rust_ipc_reply(
                    identity,
                    msgpack.packb(
                        {"success": False, "error": f"Invalid MessagePack: {e}"},
                        use_bin_type=True,
                    ),
                )
                continue
            if self._rust_ipc_direct_loop_dispatch:
                self._rust_ipc_direct_dispatch(identity, request_data)
                continue
            try:
                pending = self._ipc_executor._work_queue.qsize() if self._ipc_executor else 0
            except AttributeError:
                pending = 0
            if pending >= self._ipc_overload_threshold:
                self._send_rust_ipc_reply(
                    identity,
                    msgpack.packb(
                        {"success": False, "error": "server overloaded, please retry"},
                        use_bin_type=True,
                    ),
                )
                continue
            try:
                self._ipc_executor.submit(self._rust_ipc_dispatch, identity, request_data)
            except RuntimeError as e:
                if not self._ipc_stop_event.is_set():
                    logger.warning("[%s] Rust IPC executor submit failed: %s", self.role_name, e)

    def _rust_direct_task_started(self) -> bool:
        """Reserve one direct-to-loop task under the same admission limit as IPC workers."""
        with self._rust_direct_tasks_lock:
            if self._ipc_stop_event.is_set() or self._rust_direct_tasks >= self._ipc_overload_threshold:
                return False
            self._rust_direct_tasks += 1
            self._rust_direct_tasks_drained.clear()
            return True

    def _rust_direct_task_finished(self) -> None:
        with self._rust_direct_tasks_lock:
            self._rust_direct_tasks -= 1
            if self._rust_direct_tasks <= 0:
                self._rust_direct_tasks = 0
                self._rust_direct_tasks_drained.set()

    def _rust_ipc_direct_dispatch(self, identity: bytes, request_data: dict):
        """Schedule a Rust IPC handler directly on its final asyncio loop.

        This deliberately does not submit a blocking executor waiter. Admission
        is reserved before `call_soon_threadsafe`; completion or scheduling
        failure releases it exactly once and sends the reply through Rust.
        """
        recv_ts = time.time()
        recv_monotonic = time.monotonic()
        path = request_data.get("__path__")
        if path is None:
            self._send_rust_ipc_reply(
                identity,
                msgpack.packb({"success": False, "error": "missing __path__ field"}, use_bin_type=True),
            )
            return
        queue_ms = self._calc_queue_ms(request_data.get("__ts__"), recv_ts)
        queue_timeout_ms = self._request_queue_timeout_ms(request_data)
        if queue_ms is not None and queue_ms > queue_timeout_ms:
            logger.warning(
                "[%s] Rust direct IPC request dropped (queue_ms=%.0fms > threshold=%.0fms) path=%s",
                self.role_name, queue_ms, queue_timeout_ms, path,
            )
            return
        route_handler = self._routes.get(path)
        if route_handler is None:
            self._send_rust_ipc_reply(
                identity,
                msgpack.packb(
                    {"success": False, "error": f"route not found: {path}"}, use_bin_type=True,
                ),
            )
            return
        if not self._rust_direct_task_started():
            self._send_rust_ipc_reply(
                identity,
                msgpack.packb(
                    {"success": False, "error": "server overloaded, please retry"}, use_bin_type=True,
                ),
            )
            return
        target_loop = self.loop
        if self._routes_worker.get(path) and self.worker_loop is not None and self.worker_loop.is_running():
            target_loop = self.worker_loop
        if target_loop is None or target_loop.is_closed() or not target_loop.is_running():
            self._rust_direct_task_finished()
            self._send_rust_ipc_reply(
                identity,
                msgpack.packb({"success": False, "error": "target event loop is not running"}, use_bin_type=True),
            )
            return
        try:
            _attach_mm_rpc_ingress(
                self.role_name, path, request_data.setdefault("data", {}),
                recv_monotonic, queue_ms,
            )
            target_loop.call_soon_threadsafe(
                self._start_rust_direct_task, identity, request_data, path, route_handler, queue_ms,
            )
        except RuntimeError as e:
            self._rust_direct_task_finished()
            if not self._ipc_stop_event.is_set():
                logger.warning("[%s] Rust direct IPC schedule failed path=%s: %s", self.role_name, path, e)
            self._send_rust_ipc_reply(
                identity,
                msgpack.packb({"success": False, "error": str(e)}, use_bin_type=True),
            )

    def _start_rust_direct_task(
        self, identity: bytes, request_data: dict, path: str, route_handler: Callable,
        queue_ms: Optional[float],
    ):
        """Run only on the selected target loop; completion owns reply encoding."""
        if self._ipc_stop_event.is_set():
            self._rust_direct_task_finished()
            return
        asyncio.create_task(
            self._run_rust_direct_task(identity, request_data, path, route_handler, queue_ms),
        )

    async def _run_rust_direct_task(
        self, identity: bytes, request_data: dict, path: str, route_handler: Callable,
        queue_ms: Optional[float],
    ):
        response = None
        handler_task = asyncio.create_task(
            self._invoke_handler(
                route_handler,
                ZmqRequest(path=path, data=request_data.get("data", {})),
                path,
            )
        )
        try:
            result = await asyncio.wait_for(
                handler_task,
                timeout=self._ipc_handler_timeout,
            )
            if result is None:
                result = {"success": True}
            if queue_ms is not None:
                result["__queue_ms__"] = queue_ms
            response = msgpack.packb(result, use_bin_type=True, default=self._msgpack_default_fn)
        except asyncio.TimeoutError as e:
            if handler_task.done() and not handler_task.cancelled():
                # asyncio.wait_for propagates TimeoutError raised *by* the
                # handler as well as the one it creates for its own deadline.
                # Dropping both cases here loses the RPC reply and leaves the
                # sender blocked until its full transport timeout.
                detail = str(e) or type(e).__name__
                logger.error(
                    "[%s] Rust direct IPC handler raised TimeoutError "
                    "path=%s: %s",
                    self.role_name, path, detail, exc_info=True,
                )
                response = msgpack.packb(
                    {"success": False, "error": detail}, use_bin_type=True
                )
            else:
                logger.error(
                    "[%s] Rust direct IPC handler timed out (>%ss) path=%s",
                    self.role_name, self._ipc_handler_timeout, path,
                )
                return
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.error("[%s] Rust direct IPC handler error path=%s: %s", self.role_name, path, e, exc_info=True)
            response = msgpack.packb({"success": False, "error": str(e)}, use_bin_type=True)
        finally:
            self._rust_direct_task_finished()
        if response is not None:
            self._send_rust_ipc_reply(identity, response)

    def _send_rust_ipc_reply(self, identity: bytes, response: bytes):
        if self._rust_ipc_router is None:
            return
        try:
            self._rust_ipc_router.send_reply(identity, response)
        except Exception as e:
            if not self._ipc_stop_event.is_set():
                logger.warning("[%s] Rust IPC reply submit failed: %s", self.role_name, e)

    def _rust_ipc_dispatch(self, identity: bytes, request_data: dict):
        """Phase 2 equivalent of `_ipc_dispatch`, returning via Rust reply channel."""
        recv_ts = time.time()
        recv_monotonic = time.monotonic()
        path = request_data.get("__path__")
        if path is None:
            self._send_rust_ipc_reply(
                identity,
                msgpack.packb({"success": False, "error": "missing __path__ field"}, use_bin_type=True),
            )
            return
        queue_ms = self._calc_queue_ms(request_data.get("__ts__"), recv_ts)
        queue_timeout_ms = self._request_queue_timeout_ms(request_data)
        if queue_ms is not None and queue_ms > queue_timeout_ms:
            logger.warning(
                "[%s] Rust IPC request dropped (queue_ms=%.0fms > threshold=%.0fms) path=%s",
                self.role_name, queue_ms, queue_timeout_ms, path,
            )
            return
        route_handler = self._routes.get(path)
        if route_handler is None:
            response = msgpack.packb(
                {"success": False, "error": f"route not found: {path}"}, use_bin_type=True,
            )
        else:
            try:
                target_loop = self.loop
                if self._routes_worker.get(path) and self.worker_loop is not None \
                        and self.worker_loop.is_running():
                    target_loop = self.worker_loop
                _attach_mm_rpc_ingress(
                    self.role_name, path, request_data.setdefault("data", {}),
                    recv_monotonic, queue_ms,
                )
                future = asyncio.run_coroutine_threadsafe(
                    self._invoke_handler(
                        route_handler,
                        ZmqRequest(path=path, data=request_data.get("data", {})),
                        path,
                    ),
                    target_loop,
                )
                result = future.result(timeout=self._ipc_handler_timeout)
                if result is None:
                    result = {"success": True}
                if queue_ms is not None:
                    result["__queue_ms__"] = queue_ms
                response = msgpack.packb(result, use_bin_type=True, default=self._msgpack_default_fn)
            except concurrent.futures.TimeoutError as e:
                if future.done() and not future.cancelled():
                    detail = str(e) or type(e).__name__
                    logger.error(
                        "[%s] Rust IPC handler raised TimeoutError path=%s: %s",
                        self.role_name, path, detail, exc_info=True,
                    )
                    response = msgpack.packb(
                        {"success": False, "error": detail}, use_bin_type=True
                    )
                else:
                    logger.error(
                        "[%s] Rust IPC handler timed out (>%ss) path=%s",
                        self.role_name, self._ipc_handler_timeout, path,
                    )
                    return
            except Exception as e:
                logger.error("[%s] Rust IPC handler error path=%s: %s", self.role_name, path, e, exc_info=True)
                response = msgpack.packb({"success": False, "error": str(e)}, use_bin_type=True)
        self._send_rust_ipc_reply(identity, response)

    def _ipc_serve_loop(self):
        """IPC ROUTER 接收循环：快速 recv + 投递线程池；同时排空 worker 通过
        inproc PUSH 回传的响应，由本线程在 ROUTER 上 send（严格 socket-per-thread）。
        """
        poller = zmq.Poller()
        poller.register(self._ipc_socket, zmq.POLLIN)
        poller.register(self._reply_puller, zmq.POLLIN)
        while not self._ipc_stop_event.is_set():
            try:
                socks = dict(poller.poll(timeout=200))
            except zmq.ZMQError:
                break

            # 先排空 worker 回传，降低尾延迟、避免 worker push HWM 堆积
            if self._reply_puller in socks:
                try:
                    while True:
                        parts = self._reply_puller.recv_multipart(flags=zmq.NOBLOCK)
                        if len(parts) < 2:
                            continue
                        identity, resp = parts[0], parts[1]
                        try:
                            self._ipc_socket.send_multipart([identity, b"", resp])
                        except zmq.ZMQError as e:
                            logger.error(f"[{self.role_name}] IPC ROUTER send error: {e}")
                except zmq.Again:
                    pass
                except zmq.ZMQError:
                    break

            if self._ipc_socket not in socks:
                continue
            try:
                frames = self._ipc_socket.recv_multipart()
            except zmq.ZMQError:
                break
            try:
                identity = frames[0]
                request_data = msgpack.unpackb(frames[-1], raw=False)
            except Exception as e:
                logger.error(f"[{self.role_name}] IPC recv/decode error: {e}", exc_info=True)
                continue
            # 背压（backpressure）保护：线程池待处理队列过长时拒绝新请求，
            # 并主动回复错误帧，让客户端立即感知（而非等待 poller 超时）。
            # qsize() 是 SimpleQueue 的近似值，存在轻微 TOCTOU race，
            # 可接受（最坏多进几个请求，不影响正确性）。
            # 无界模式下使用 _ipc_overload_threshold（固定值 256）作为队列积压上限；
            # 有界模式下使用 max_workers * 4，含义不变。
            # _work_queue 是 CPython ThreadPoolExecutor 的实现细节；若未来版本
            # 移除或改名，退化为不做背压（相当于无界），不影响正确性。
            try:
                pending = self._ipc_executor._work_queue.qsize()
            except AttributeError:
                pending = 0
            if pending >= self._ipc_overload_threshold:
                logger.warning(
                    f"[{self.role_name}] IPC thread pool overloaded: "
                    f"pending={pending}, threshold={self._ipc_overload_threshold}, rejecting request"
                )
                # overload 错误回复在 IPC 线程内直接 ROUTER send（同线程，合法）
                err_resp = msgpack.packb(
                    {"success": False, "error": "server overloaded, please retry"},
                    use_bin_type=True,
                )
                try:
                    self._ipc_socket.send_multipart([identity, b"", err_resp])
                except zmq.ZMQError:
                    pass
                continue
            try:
                self._ipc_executor.submit(self._ipc_dispatch, identity, request_data)
            except RuntimeError as e:
                # 线程池已 shutdown（stop 路径），忽略；_ipc_stop_event 会让循环退出
                if self._ipc_stop_event.is_set():
                    break
                logger.warning(f"[{self.role_name}] IPC executor submit failed: {e}")

        # stop_event set 后继续 drain：stop() 的顺序是先 set event 再
        # shutdown executor(wait=True)，期间 worker 仍会把最后的 reply 通过 inproc
        # PUSH 投回；本线程独占 ROUTER，必须把这些 reply 也转发出去，否则客户端
        # 在停机窗口会丢响应。drain 在 puller 静默 ~500ms 后退出，硬上限 10s。
        drain_deadline = time.time() + 10.0
        last_active = time.time()
        while time.time() < drain_deadline and time.time() - last_active < 0.5:
            try:
                socks = dict(poller.poll(timeout=100))
            except zmq.ZMQError:
                break
            if self._reply_puller not in socks:
                continue
            try:
                while True:
                    parts = self._reply_puller.recv_multipart(flags=zmq.NOBLOCK)
                    if len(parts) < 2:
                        continue
                    identity, resp = parts[0], parts[1]
                    try:
                        self._ipc_socket.send_multipart([identity, b"", resp])
                    except zmq.ZMQError:
                        pass
                    last_active = time.time()
            except zmq.Again:
                pass
            except zmq.ZMQError:
                break

    def _get_reply_pusher(self) -> zmq.Socket:
        """获取调用线程私有的 inproc PUSH socket（线程安全前提：socket-per-thread）。

        worker 线程跑在固定 ThreadPoolExecutor 上，thread-local 让 PUSH socket 与
        线程一一对应，创建一次复用整条线程生命周期。stop() 时统一关闭。
        """
        s = getattr(self._reply_pusher_tls, "sock", None)
        if s is None:
            s = self._ipc_context.socket(zmq.PUSH)
            s.setsockopt(zmq.LINGER, 0)
            s.connect(self._reply_inproc_endpoint)
            self._reply_pusher_tls.sock = s
            with self._reply_pushers_lock:
                self._reply_pushers.append(s)
        return s

    def _ipc_dispatch(self, identity: bytes, request_data: dict):
        """线程池中执行业务逻辑，完成后通过 inproc PUSH 把响应投回 IPC 线程，
        由 IPC 线程在 ROUTER 上 send（严格 socket-per-thread）。

        帧格式（与 TCP 完全一致）：
            {"__path__": "/some/path", "data": {...}, "__ts__": <send_timestamp>}

        数据格式、字段含义全部由 handler 负责解析，ZmqServer 不做任何业务判断。
        """
        recv_ts = time.time()
        recv_monotonic = time.monotonic()
        path = request_data.get("__path__")
        if path is None:
            resp = msgpack.packb({"success": False, "error": "missing __path__ field"}, use_bin_type=True)
            self._get_reply_pusher().send_multipart([identity, resp])
            return

        queue_ms = self._calc_queue_ms(request_data.get("__ts__"), recv_ts)

        # 如果请求在队列中等待时间已超过客户端可能的超时，直接丢弃并告警，
        # 避免执行一个客户端已放弃的请求、浪费 handler 资源。
        # 阈值由客户端该请求的真实 timeout 推导；旧 envelope
        # 没有 __timeout_ms__ 时才使用兼容阈值。
        queue_timeout_ms = self._request_queue_timeout_ms(request_data)
        if queue_ms is not None and queue_ms > queue_timeout_ms:
            logger.warning(
                f"[{self.role_name}] IPC request dropped (queue_ms={queue_ms:.0f}ms > "
                f"threshold={queue_timeout_ms}ms) path={path}, "
                f"client likely timed out already"
            )
            # 不发任何响应——客户端的 poller 也已经超时，连接即将关闭
            return

        route_handler = self._routes.get(path)
        if route_handler is None:
            resp = msgpack.packb({"success": False, "error": f"route not found: {path}"}, use_bin_type=True)
        else:
            try:
                # worker 路由从 IPC executor 直接投业务 loop，避免
                # IPC executor → IO loop → worker loop 的二次跨线程跳转；普通轻量
                # 路由仍投 IO loop。_invoke_handler 能识别已位于 worker loop 并直 await。
                _exec_t0 = time.time()
                target_loop = self.loop
                if self._routes_worker.get(path) and self.worker_loop is not None \
                        and self.worker_loop.is_running():
                    target_loop = self.worker_loop
                _attach_mm_rpc_ingress(
                    self.role_name, path, request_data.setdefault("data", {}),
                    recv_monotonic, queue_ms,
                )
                future = asyncio.run_coroutine_threadsafe(
                    self._invoke_handler(
                        route_handler,
                        ZmqRequest(path=path, data=request_data.get("data", {})),
                        path,
                    ),
                    target_loop,
                )
                # 限制等待 handler 结果的最长时间，防止 handler 死锁导致
                # IPC worker 线程永久阻塞。见 _ipc_handler_timeout（默认 600s，
                # 可经 __OMNI_FLOW_SEND_TIMEOUT__ 调整）。
                handler_timeout = self._ipc_handler_timeout
                result = future.result(timeout=handler_timeout)
                if result is None:
                    result = {"success": True}
                if queue_ms is not None:
                    result["__queue_ms__"] = queue_ms
                resp = msgpack.packb(result, use_bin_type=True, default=self._msgpack_default_fn)

                # ── zmq 阻塞深挖诊断 ──────────────────────────────────────
                # exec_ms：handler 端到端执行耗时（含 RDMA copy / 业务逻辑）。
                # pending：IPC 线程池积压任务数（近似）。任一超阈值即打日志，用于
                # 定位"是 handler 慢（RDMA/业务）还是线程池积压（zmq 侧阻塞）"。
                _exec_ms = (time.time() - _exec_t0) * 1000.0
                try:
                    _pending = self._ipc_executor._work_queue.qsize() if self._ipc_executor else -1
                except Exception:
                    _pending = -1
                if _exec_ms >= 50.0 or (queue_ms is not None and queue_ms >= 20.0) or _pending >= 8:
                    logger.info(
                        f"[{self.role_name}] IPC dispatch perf path={path} "
                        f"queue_ms={queue_ms if queue_ms is not None else -1:.1f} "
                        f"exec_ms={_exec_ms:.1f} pool_pending={_pending}"
                    )
            except concurrent.futures.TimeoutError:
                logger.error(
                    f"[{self.role_name}] IPC handler timed out (>{handler_timeout}s) path={path}, "
                    f"aborting this dispatch to free worker thread"
                )
                # handler 超时不发响应——客户端侧也已超时
                return
            except Exception as e:
                logger.error(f"[{self.role_name}] IPC handler error path={path}: {e}", exc_info=True)
                resp = msgpack.packb({"success": False, "error": str(e)}, use_bin_type=True)

        self._get_reply_pusher().send_multipart([identity, resp])

    # ------------------------------------------------------------------
    # 工具方法
    # ------------------------------------------------------------------

    @staticmethod
    def cross_loop_call(target_loop: Optional[asyncio.AbstractEventLoop], fn: Callable, *args) -> bool:
        """跨 loop 安全地调用一个非 async 回调（例如 queue.put_nowait / event.set）。

        asyncio.Queue / asyncio.Event 都绑定在创建时的 loop 上，从其它线程
        或其它 loop 直接调用其方法是 UB。该 helper 将调用封包成
        ``target_loop.call_soon_threadsafe(fn, *args)``，并对 loop 不可用
        的情况做降级处理。

        **降级路径会打 warning**：过去是静默返回 False，导致 finish/error 消息
        丢失时无任何日志痕迹(graph_call 静默 hang 到 30s 内部超时 或 测试侧 20s
        wait_for 超时)。现在打 warning，便于事后定位"消息丢哪去了"。

        Returns:
            True  — 已成功投递（不代表回调已执行）
            False — target_loop 为 None / 已关闭 / 已停止，调用被丢弃
        """
        fn_name = getattr(fn, "__qualname__", None) or getattr(fn, "__name__", repr(fn))
        if target_loop is None:
            logger.warning(
                f"cross_loop_call dropped: target_loop is None, fn={fn_name}; "
                f"receiver will miss this callback"
            )
            return False
        if target_loop.is_closed():
            logger.warning(
                f"cross_loop_call dropped: target_loop is closed, fn={fn_name}; "
                f"receiver's loop ended before callback fired"
            )
            return False
        try:
            target_loop.call_soon_threadsafe(fn, *args)
            return True
        except RuntimeError as e:
            # loop 正在停止或已停止
            logger.warning(
                f"cross_loop_call dropped: call_soon_threadsafe raised RuntimeError "
                f"(loop stopping?), fn={fn_name}, err={e}"
            )
            return False

    @staticmethod
    def _calc_queue_ms(send_ts: Optional[float], recv_ts: float) -> Optional[float]:
        """计算请求在传输/队列中的耗时（毫秒），send_ts 为 None 时返回 None。"""
        if send_ts is None:
            return None
        return round((recv_ts - send_ts) * 1000, 2)

    def _request_queue_timeout_ms(self, request_data: dict) -> float:
        """Return the last useful server-admission instant for one request.

        A fixed 4.5-second cutoff is only valid for the legacy five-second
        client.  Role delivery and expensive MemoryManager operations have
        deliberately larger budgets.  Keep a small processing/reply margin,
        and retain the legacy value for old or malformed envelopes.
        """

        raw_timeout = request_data.get("__timeout_ms__")
        try:
            timeout_ms = float(raw_timeout)
        except (TypeError, ValueError):
            return self._ipc_queue_timeout_ms
        if not math.isfinite(timeout_ms) or timeout_ms <= 0:
            return self._ipc_queue_timeout_ms
        margin_ms = min(500.0, max(1.0, timeout_ms * 0.1))
        return max(0.0, timeout_ms - margin_ms)

    @classmethod
    def get_local_ip(cls) -> str:
        """获取本地 IP 地址。"""
        return _get_local_ip()

    def get_actual_port(self) -> int:
        """获取 TCP 实际分配的端口号。"""
        if not self._started.is_set():
            self._started.wait(timeout=10.0)
        return self.actual_port if self.actual_port is not None else self.port

    # ------------------------------------------------------------------
    # 客户端：发送请求（智能路由 TCP / IPC）
    # ------------------------------------------------------------------

    # NOTE: _tcp_dealers 缓存已废弃——_send_tcp_request 改为每次创建临时 DEALER
    # 保留此字典仅为向后兼容（如外部代码引用 _tcp_dealers），不再被内部使用。

    @staticmethod
    def _handle_request_error(
        exc: Exception,
        log_prefix: str,
        return_error: bool,
        is_timeout: bool,
    ) -> dict:
        """统一处理请求错误：记录日志，按 return_error 决定返回还是重抛。"""
        msg = str(exc)
        if is_timeout:
            logger.error(f"{log_prefix} {msg}")
        else:
            logger.error(f"{log_prefix} request failed: {msg}", exc_info=True)
        if return_error:
            return {"result": None, "error": msg}
        raise exc

    async def send_request(
        self,
        host: str = None,
        port: int = None,
        path: str = None,
        json_data: dict = None,
        log_prefix: str = "",
        http_timeout: float = 5.0,
        return_error: bool = False,
        # IPC 智能路由参数：当目标是本机且有 ipc_path 时自动走 IPC
        ipc_path: Optional[str] = None,
    ) -> dict:
        """向远端 ZMQ Server 发送请求（异步，智能路由 TCP / IPC）。

        路由策略：
          1. 提供了 ipc_path 且目标 host 是本机 → 走 IPC 通道（msgpack，低延迟）
          2. 否则 → 走 TCP 通道（JSON）

        Args:
            host:         目标主机
            port:         目标端口
            path:         路由路径（如 '/request'）
            json_data:    请求数据（业务 payload，传输层不感知其内部格式）
            log_prefix:   日志前缀
            http_timeout: 超时时间（秒）
            return_error: True 时发生错误返回 {'result': None, 'error': msg}，否则抛出异常
            ipc_path:     目标服务的 IPC socket 路径（从服务发现获取）

        Returns:
            成功时返回响应 dict；return_error=True 且出错时返回 {'result': None, 'error': ...}
        """
        json_data = json_data or {}
        use_ipc = (ipc_path is not None) and _is_local_host(host)

        if use_ipc:
            return await self._send_ipc_request(
                ipc_path=ipc_path,
                path=path,
                json_data=json_data,
                http_timeout=http_timeout,
                log_prefix=log_prefix,
                return_error=return_error,
            )
        else:
            return await self._send_tcp_request(
                zmq_url=f"tcp://{host}:{port}",
                path=path,
                json_data=json_data,
                http_timeout=http_timeout,
                log_prefix=log_prefix,
                return_error=return_error,
            )

    def _build_frame(
        self, path: str, json_data: dict, http_timeout: float
    ) -> dict:
        """Build one envelope including the caller's actual timeout budget."""
        return {
            "__path__": path,
            "data": json_data,
            "__ts__": time.time(),
            "__timeout_ms__": float(http_timeout) * 1000.0,
        }

    async def _send_tcp_request(
        self,
        zmq_url: str,
        path: str,
        json_data: dict,
        http_timeout: float,
        log_prefix: str,
        return_error: bool,
    ) -> dict:
        """通过 TCP 通道发送请求（JSON 序列化）。

        每次请求使用独立的临时 DEALER socket，避免多协程共享同一 DEALER
        导致 send/recv 乱序（协程 A send 后 yield，协程 B send，
        协程 A recv 拿到 B 的响应）。
        TCP socket 创建/销毁约 100-300μs，对请求延迟影响可忽略不计。
        """
        payload = json.dumps(
            self._build_frame(path, json_data, http_timeout)
        ).encode("utf-8")
        # 使用临时 DEALER，避免并发协程共享 socket 时 recv 乱序
        tmp_dealer = self._ctx.socket(zmq.DEALER)
        tmp_dealer.setsockopt_string(zmq.IDENTITY, uuid.uuid4().hex)
        tmp_dealer.connect(zmq_url)
        try:
            await tmp_dealer.send_multipart([b"", payload])
            # 单层超时：zmq.asyncio.Poller.poll 已内建 timeout，外面再包 wait_for
            # 只是引入冗余、让总超时变为 2*timeout。直接用 poll 的返回值判空。
            poller = zmq.asyncio.Poller()
            poller.register(tmp_dealer, zmq.POLLIN)
            events = await poller.poll(timeout=int(http_timeout * 1000))
            if not events:
                raise asyncio.TimeoutError(
                    f"TCP ZMQ timeout after {http_timeout}s to {zmq_url}{path}"
                )
            frames = await tmp_dealer.recv_multipart()
            result = json.loads(frames[-1].decode("utf-8"))
            return {"result": result, "error": None} if return_error else result
        except (asyncio.TimeoutError, TimeoutError) as e:
            return self._handle_request_error(e, log_prefix, return_error, is_timeout=True)
        except Exception as e:
            return self._handle_request_error(e, log_prefix, return_error, is_timeout=False)
        finally:
            tmp_dealer.close(linger=0)

    async def _send_ipc_request(
        self,
        ipc_path: str,
        path: str,
        json_data: dict,
        http_timeout: float,
        log_prefix: str,
        return_error: bool,
    ) -> dict:
        """通过 IPC 通道发送请求（msgpack 序列化，在 asyncio 中用 executor 跑同步逻辑）。

        【并发安全性】
        _ipc_client_executor 是专用线程池（非全局默认池）。
        wait_for 取消后，线程仍在 poller.poll(http_timeout ms) 中阻塞，
        但 poller 超时与 asyncio 超时对齐，线程最多多占 ~1 个超时周期后自动退出。
        满载时新任务在 executor 内部队列等待——服务端会主动回复 overload 错误，
        _send_ipc_sync 会在 poller.poll 结束后（收到该错误或超时）快速返回。
        """
        frame = self._build_frame(path, json_data, http_timeout)
        # 协程内 get_running_loop() 比 get_event_loop() 语义更明确，
        # 3.10+ 不再自动创建新 loop，也避免 DeprecationWarning。
        loop = asyncio.get_running_loop()
        try:
            result = await asyncio.wait_for(
                loop.run_in_executor(
                    self._ipc_client_executor,
                    self._send_ipc_sync, ipc_path, frame, http_timeout,
                ),
                timeout=http_timeout + 1.0,
            )
            return {"result": result, "error": None} if return_error else result
        except (asyncio.TimeoutError, TimeoutError) as e:
            # _send_ipc_sync 内部 poller 超时抛的是内建 TimeoutError，
            # 这里和 asyncio.TimeoutError 一视同仁按超时日志处理。
            return self._handle_request_error(e, log_prefix, return_error, is_timeout=True)
        except Exception as e:
            return self._handle_request_error(e, log_prefix, return_error, is_timeout=False)

    def _get_client_dealer(self, ipc_path: str) -> zmq.Socket:
        """获取调用线程私有的、连到 ipc_path 的持久 DEALER（socket-per-thread 复用）。

        _ipc_client_executor 的每个 worker 线程内 send→recv 严格串行，同一 socket
        上不存在并发请求，故可安全复用（省掉每帧 connect/close）。首次为该
        (线程, ipc_path) 建连并登记，后续复用；stop() 时统一关闭。
        """
        socks = getattr(self._client_dealer_tls, "socks", None)
        if socks is None:
            socks = {}
            self._client_dealer_tls.socks = socks
        s = socks.get(ipc_path)
        if s is None:
            ctx = zmq.Context.instance()
            s = ctx.socket(zmq.DEALER)
            s.setsockopt_string(zmq.IDENTITY, uuid.uuid4().hex)
            s.setsockopt(zmq.LINGER, 0)
            s.connect(f"ipc://{ipc_path}")
            socks[ipc_path] = s
            with self._client_dealers_lock:
                self._client_dealers.append(s)
        return s

    def _discard_client_dealer(self, ipc_path: str, sock: zmq.Socket) -> None:
        """废弃坏 DEALER（超时/异常后必须调）：从 tls 与登记表剔除并关闭。

        关键正确性：DEALER 复用下，若某次请求超时/出错但不丢弃 socket，其迟到的
        响应会残留在 socket 接收队列里，被**下一个**请求的 recv 读到 → 响应错配。
        故任何异常路径都废弃该 socket，下次请求重建干净连接。
        """
        socks = getattr(self._client_dealer_tls, "socks", None)
        if socks is not None and socks.get(ipc_path) is sock:
            socks.pop(ipc_path, None)
        with self._client_dealers_lock:
            try:
                self._client_dealers.remove(sock)
            except ValueError:
                pass
        try:
            sock.close(linger=0)
        except Exception:
            pass

    def _send_ipc_sync(self, ipc_path: str, frame: dict, http_timeout: float) -> dict:
        """同步方式通过 IPC 发送请求（在线程池中执行）。

        复用线程私有的持久 DEALER（C 优化：省掉每帧 connect/close）。同线程内
        send→recv 串行，无同 socket 并发。超时/异常时废弃该 socket 重建，避免
        迟到响应污染下一请求。

        注意：poller.poll 的超时必须与 http_timeout 对齐，不可设过大下限。
        若 asyncio.wait_for 已经超时取消，本线程仍在 run_in_executor 中阻塞，
        线程槽会被占用直到 poller 超时释放。超时过大（如 30s）会导致 executor
        线程池被耗尽，后续请求全部积压。
        """
        payload = msgpack.packb(frame, use_bin_type=True, default=self._msgpack_default_fn)
        # 与调用方 http_timeout 严格对齐，不设额外下限，
        # 保证线程槽在 asyncio 层超时后尽快释放
        timeout_ms = int(http_timeout * 1000)

        if self._use_rust_ipc_client:
            # 扩展内部按调用线程 + ipc_path 缓存 DEALER；任何超时、收发或协议
            # 异常都会丢弃该 socket，防止迟到响应污染下一次 RPC。
            response = omni_flow_zmq_rust.ipc_rpc(ipc_path, payload, timeout_ms)
            try:
                return msgpack.unpackb(response, raw=False)
            except Exception:
                # Rust 已在 socket/poll 错误时丢弃连接；MessagePack 解码失败
                # 发生在 Python 侧，仍需显式丢弃，防止错误 peer 的残余帧污染后续 RPC。
                omni_flow_zmq_rust.discard_thread_local_dealer(ipc_path)
                raise

        dealer = self._get_client_dealer(ipc_path)
        try:
            dealer.send_multipart([b"", payload])
            poller = zmq.Poller()
            poller.register(dealer, zmq.POLLIN)
            socks = dict(poller.poll(timeout=timeout_ms))
            if dealer not in socks:
                # 超时：socket 里可能残留在途请求的迟到响应，必须废弃重建
                self._discard_client_dealer(ipc_path, dealer)
                raise TimeoutError(f"IPC ZMQ request timed out after {http_timeout}s")
            frames = dealer.recv_multipart()
            return msgpack.unpackb(frames[-1], raw=False)
        except TimeoutError:
            raise
        except Exception:
            # 其余异常（send/recv/解码失败）同样废弃坏连接，下次重建
            self._discard_client_dealer(ipc_path, dealer)
            raise


    # ------------------------------------------------------------------
    # 内置 Handler
    # ------------------------------------------------------------------

    async def _handle_health(self, request: "ZmqRequest") -> dict:
        return {
            "status": "healthy",
            "timestamp": datetime.now().isoformat(),
            "role": self.role_name,
        }


# ---------------------------------------------------------------------------
# ZmqRequest — 对标 aiohttp.web.Request 的轻量封装
# ---------------------------------------------------------------------------

class ZmqRequest:
    """ZMQ 请求封装，对标 aiohttp.web.Request 提供 .json() 方法。"""

    def __init__(self, path: str, data: dict):
        self.path = path
        self._data = data

    async def json(self) -> dict:
        return self._data
