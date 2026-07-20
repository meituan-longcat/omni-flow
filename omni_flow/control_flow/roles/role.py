"""v2 RoleImpl —— 业务调用面对齐旧 ``omni_flow.control_flow.roles.role.RoleImpl``。

Step A 范围（单进程）：
- 业务 entry ``class Entry(RoleImpl)`` 子类化照旧
- ``__init__(name, graph_path, config, server_register_query_interval=0.1, **kw)``
- ``start()``：单进程版 no-op（不起 HTTP 不接服务发现）
- ``graph_call_with_cancel(name, session_id, input_params, on_result, ...)``
- ``memory_manager.get_real_tensor(x)`` stub（直返）
- ``all_to_list(obj)`` 静态方法
- ``GraphCallResult`` 字段对齐旧版（success / wait_outputs_or / finish_flags_or 等）

不在 Step A 范围（留 Step B/C）：
- HTTP server / ZMQ / 服务发现
- 跨进程 ``_omni_flow_`` / ``_graph_call_callback_`` 路由
- 真 ``MemoryManagerClient`` / sglang 通信
- 多机分布式 / Ray / Redis

业务侧 entry 怎么把下游 role 的 forward 注入？
- 旧版：每个 role 一个 RoleImpl 子类，框架反射子类的方法名当 forward
- v2 单进程：业务 entry 构造时传 ``_stub_forward_fns`` kwarg 注入下游 stub
  （Step C 接 sglang 后这个 kwarg 不再传——下游通过跨进程协议来）
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import io
import logging
import os
import threading
import time
import uuid
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import torch

from omni_flow.control_flow.graph.graph_parser import (
    GraphParser,
    assemble_graph_parsers,
    build_name_to_gid,
    derive_graph_id,
)
from omni_flow.control_flow.graph.static_plan import (
    MultiGraphPlan, NodeKey, StaticPlan, StaticPlanError, build_static_plan,
    validate_static_plan,
)
from omni_flow.control_flow.runtime.activity import ActivityTracker
from omni_flow.control_flow import timeline as _timeline
from omni_flow.control_flow.timeline import collector as _tl_collector
from omni_flow.control_flow.runtime.controller import (
    ForwardFn,
    GraphCallContext,
)
from omni_flow.control_flow.runtime.gc_scheduler import GCScheduler
from omni_flow.control_flow.runtime.graph_call_api import (
    graph_call as _v2_graph_call,
)
from omni_flow.control_flow.runtime.transport import (
    GraphCallResult as _V2GraphCallResult,
    InMemoryTransport,
    ROUTE_GRAPH_CALL_CALLBACK,
    ROUTE_OMNI_FLOW,
    ROUTE_TIMELINE_CTRL,
    ROUTE_TIMELINE_DUMP,
    Transport,
    ZmqTransport,
    wire_to_frame,
)
from omni_flow.control_flow.roles.session_lock import SessionLockManager
from omni_flow.control_flow.roles.batching_strategy.dynamic_batching import (
    DynamicBatchingManager,
)
from omni_flow.data_flow.tmp_buffer_memory_pool.memory_pool import AllocationInfo
from omni_flow.data_flow.tensor_meta import TensorMeta

logger = logging.getLogger(__name__)


# ============================================================================
# RequestMeta —— 兼容旧版 control_flow.roles.role.RequestMeta
# SglangBackend 等业务 Role 的 forward 签名使用此类作类型注解
# ============================================================================

@dataclass
class RequestMeta:
    """旧版 RequestMeta 兼容类，供业务 Role forward 签名使用。"""
    session_id: str = ""
    dp_room: int = 0
    meta: Dict[str, Any] = field(default_factory=dict)
    user_meta: Dict[str, Any] = field(default_factory=dict)
    rid: Optional[str] = None
    # 图定义期为该 interface 静态绑定的 config（graph_define._interface(config=...)）。
    # 由 controller 按节点所属图的 StaticPlan 注入；多图引用同一 forward 时各取本图值。
    config_from_graph: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "dp_room": self.dp_room,
            "meta": self.meta,
            "user_meta": self.user_meta,
            "rid": self.rid,
            "config_from_graph": self.config_from_graph,
        }


# ============================================================================
# RequstCountLimitLock —— 兼容旧版 per-session 并发上限锁
# SglangBackend 通过设置 self.session_request_count_limit 启用此机制
# ============================================================================

class RequstCountLimitLock:
    """per-session 请求并发上限锁，与旧版接口完全一致。"""

    def __init__(self, backend: "RoleImpl", session_id: str) -> None:
        self.backend = backend
        self.session_id = session_id
        if self.session_id not in self.backend.request_count_map:
            self.backend.request_count_map[self.session_id] = 0
        self.backend.request_count_map[self.session_id] += 1

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        with self.backend.session_request_count_limit_lock:
            if self.session_id in self.backend.request_count_map:
                self.backend.request_count_map[self.session_id] -= 1
                if self.backend.request_count_map[self.session_id] <= 0:
                    del self.backend.request_count_map[self.session_id]
        return False


# ============================================================================
# GraphCallResult —— 字段对齐旧 RoleImpl 的 GraphCallResult
# （旧业务 entry 直接读 ret.wait_outputs_or / ret.finish_flags_or）
# ============================================================================

@dataclass
class GraphCallResult:
    """旧业务侧约定的形状：每条 result 同时持有 wait_outputs_or / finish_flags_or
    两个 dict（其中一个为空），不是 kind 二选一。
    """
    success: bool
    session_id: str
    rid: str
    wait_outputs_or: Dict[str, Any] = field(default_factory=dict)
    finish_flags_or: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    resource_free_fn: Optional[Callable] = None

    def to_dict(self) -> Dict[str, Any]:
        # 旧版有 dataclass_to_dict —— v2 简化：手工构造可序列化 dict
        return {
            "success": self.success,
            "session_id": self.session_id,
            "rid": self.rid,
            "wait_outputs_or": self.wait_outputs_or,
            "finish_flags_or": self.finish_flags_or,
            "error": self.error,
        }

    def __del__(self):
        if self.resource_free_fn is not None:
            try:
                self.resource_free_fn(self)
            except Exception:
                pass


# ============================================================================
# StubMemoryManager —— Step A 占位
# 真版本（跨进程跟 sglang 走 ZMQ）由 Step C 接入
# ============================================================================

class _StubMemoryManager:
    """Step A 单进程版：所有 tensor / dict 直接原样返回。"""

    def get_real_tensor(self, x: Any) -> Any:
        return x

    def release_tmp_cache(self, rid: str, session_id: str) -> None:
        pass

    def reassign_tmp_cache_refs(self, batch_rid: str, member_rids, session_id: str) -> None:
        pass

    def alloc_info_list_to_tensor_meta(self, *args, **kwargs):
        return None

    def global_params_final_handle(self) -> None:
        pass


# ============================================================================
# 旧式 forward 输入包装 —— 把 input_params 包成 Dict[str, List[AllocationInfo]]
# ============================================================================

def _wrap_input_params_for_legacy_forward(mm: Any, raw_params: Dict[str, Any]) -> Dict[str, Any]:
    """把 ``(meta, input_params)`` 旧式 forward 的输入包成 ``Dict[str, List[AllocationInfo]]``。

    形状复用 ``memory_manager.wrap_output_for_return``（与老版本同一套 dtype 规则，
    不再手写）。唯一的差异补偿：老版本跨进程时接收端 ``copy_output_to_input`` 会把
    内联的数字 ``List[int/float]`` 写进共享内存还原成 ``torch.Tensor``，下游
    ``get_real_tensor`` 拿到的是 Tensor；v2 同进程直传没有这次 round-trip，所以这里
    把内联数字 list 物化成 Tensor，保证下游（如 ``prefix_matching``）看到 Tensor 而非
    裸 list。已是 AllocationInfo 的值同样要做这步物化（与老版本 _fix_alloc_info 一致）。
    """
    def _materialize_inline_numeric(ai: AllocationInfo) -> AllocationInfo:
        # value 是内联数字 list 且 shape 非空 → 物化为 Tensor（补 round-trip 语义）
        if (
            isinstance(ai.value, (list, tuple)) and ai.shape
            and str(ai.dtype) not in ("str", "None")
        ):
            torch_dtype = getattr(torch, str(ai.dtype).split(".")[-1], None)
            if torch_dtype is not None:
                try:
                    return replace(ai, value=torch.tensor(ai.value, dtype=torch_dtype))
                except Exception:
                    pass
        return ai

    def _as_alloc_list(v: Any) -> Optional[List[AllocationInfo]]:
        """已是 AllocationInfo / List[AllocationInfo] 则归一为 list；否则返回 None。"""
        if isinstance(v, AllocationInfo):
            return [v]
        if isinstance(v, (list, tuple)) and v and isinstance(v[0], AllocationInfo):
            return list(v)
        return None

    out: Dict[str, Any] = {}
    for k, v in raw_params.items():
        # 上游已是 AllocationInfo：做内联数字物化后透传（不重复 wrap），与老版本一致。
        already = _as_alloc_list(v)
        if already is not None:
            out[k] = [_materialize_inline_numeric(ai) for ai in already]
            continue
        # TensorMeta 不应出现在同进程直传路径（跨进程序列化只在 transport 边界做）；
        # 原样透传，交由下游处理。
        if isinstance(v, TensorMeta) or (
            isinstance(v, (list, tuple)) and v and isinstance(v[0], TensorMeta)
        ):
            out[k] = v
            continue
        try:
            alloc_list = mm.wrap_output_for_return({k: v})[k]
            out[k] = [_materialize_inline_numeric(ai) for ai in alloc_list]
        except Exception:
            # MM 不支持（如 _StubMemoryManager）或不可包装类型：原样透传
            out[k] = v
    return out


# ============================================================================
# RoleImpl —— 业务 entry 子类化的基类
# ============================================================================

class RoleImpl(SessionLockManager):
    """控制流 Role 实现，继承 SessionLockManager 以支持 SglangBackend 等业务 Role。

    业务侧使用方式::

        class Entry(RoleImpl):
            def __init__(self, graph_path, config, **kwargs):
                kwargs.pop("name", None)
                super().__init__(name="entry", graph_path=graph_path, config=config, **kwargs)
                self.start()
                # 起业务自己的 HTTP server 路由 /request 等

            async def _handle_http_request(self, web_req):
                ...
                await self.graph_call_with_cancel(
                    name, session_id, input_params,
                    on_result=on_result, ...
                )

    Step A 不实现：HTTP server (`_omni_flow_`/`_graph_call_callback_`)、服务发现、
    真 memory_manager 跨进程。
    """

    def __init__(
        self,
        name: str,
        graph_path: str,
        config: Optional[Dict[str, Any]] = None,
        *,
        # ── 跨进程基础设施参数（与 launch.py 注入对齐）─────────────
        global_config: Optional[Dict[str, Any]] = None,
        resource_config: Optional[Dict[str, Any]] = None,
        redis_host: str = "127.0.0.1",
        redis_port: int = 6379,
        redis_db: int = 0,
        redis_password: Optional[str] = None,
        dp_size: int = 1,
        # only_master_serve / only_master_server：兼容旧版参数名。
        # True（默认）：只有 node_rank=0 的节点才注册到服务发现（dp_size 保持不变），
        #              非 master 节点 dp_size 置 0 不被路由。
        # False：每个节点都以 dp_size/node_world_size 对外注册。
        # None：自动推断：dp_size==1 或 node_world_size==1 时为 True，否则 False。
        only_master_serve: Optional[bool] = None,
        only_master_server: Optional[bool] = None,  # 旧版参数名别名
        server_port: int = 0,
        server_register_query_interval: float = 0.1,
        # 分布式节点参数（worker.py 动态注入）
        master_addr: Optional[str] = None,
        master_port: Optional[int] = None,
        node_rank: int = 0,
        node_world_size: int = 1,
        node_num_accelerators: int = 0,
        # ── 测试 / 单进程旁路 ─────────────────────────────────────
        _stub_forward_fns: Optional[Dict[NodeKey, ForwardFn]] = None,
        _test_mode: bool = False,
        **kwargs,
    ):
        # 先初始化 SessionLockManager（须在 super().__init__ 之前，避免 MRO 问题）
        SessionLockManager.__init__(self)

        self.name = name
        self.graph_path = graph_path
        self.config = config or {}
        self.global_config: Dict[str, Any] = global_config or {}
        self.resource_config: Dict[str, Any] = resource_config or {}

        # ── 旧版 RoleImpl 兼容属性（供 SglangBackend 等业务 Role 使用）────────
        # session_request_count_limit：-1 表示不限制；业务子类可覆写正整数开启限制
        self.session_request_count_limit: int = -1
        self.request_count_map: Dict[str, int] = {}
        self.session_request_count_limit_lock = threading.RLock()
        # ── DynamicBatching：{interface_name: DynamicBatchingManager}（懒建）──
        # 声明 DynamicBatching 的 interface，forward 经此 manager 攒批后整批调一次业务方法。
        # 参数从 config 的 dynamic_batching[interface_name] 读，缺省 max_batch_size=32 / max_wait_ms=20。
        self._batching_managers: Dict[str, DynamicBatchingManager] = {}
        self._batching_managers_lock = threading.Lock()
        self._redis_host = redis_host
        self._redis_port = redis_port
        self._redis_db = redis_db
        self._redis_password = redis_password
        self._server_port = server_port

        # ── dp_size 计算（与旧版 only_master_server 语义完全对齐）──────────
        # only_master_serve / only_master_server 二选一（前者优先），None 则自动推断
        _oms = only_master_serve if only_master_serve is not None else only_master_server
        if _oms is None:
            _oms = (dp_size == 1 or node_world_size == 1)
        if _oms:
            # master-only 模式：只有 rank=0 的节点注册到服务发现
            if node_rank == 0:
                self.dp_size = dp_size
            else:
                self.dp_size = 0   # 非 master 节点不参与路由
        else:
            # 非 master-only 模式：每节点贡献 dp_size/node_world_size 份额
            self.dp_size = dp_size // node_world_size
        self.server_register_query_interval = server_register_query_interval
        self.master_addr = master_addr
        self.master_port = master_port
        self.node_rank = node_rank
        self.node_world_size = node_world_size
        self.node_num_accelerators = node_num_accelerators

        # MMClient 在 __init__ 读 env vars 定身份；任何模式下都先打。
        if not _test_mode:
            os.environ["__OMNI_FLOW_ROLE__"] = name
            os.environ.setdefault("__OMNI_FLOW_REDIS_HOST__", redis_host)
            os.environ.setdefault("__OMNI_FLOW_REDIS_PORT__", str(redis_port))
            os.environ.setdefault("__OMNI_FLOW_REDIS_DB__", str(redis_db))

        # 解析图（吞 GraphParser 的标准输出）
        #   入参形态：单图 graph_path="<path>"；多图 graph_path=["<p1>", "<p2>", ...]
        #   gid 派生自每张图首个 graph_call name（assemble_graph_parsers 内做跨图
        #   一致性校验）。产出：
        #     self.graph_parsers: {gid: GraphParser}   —— 权威 parser 表
        #     self.mgp:           MultiGraphPlan        —— {gid: StaticPlan} + name_to_gid
        #     self._name_to_gid:  graph_call name → gid 反查
        #   self.plan / self._gp / self.source_node 为单图退化便捷值：
        #     单图直接指向唯一 gid；多图下"遍历全节点"的辅助方法改走 self.mgp。
        if not _test_mode:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.graph_parsers: Dict[str, GraphParser] = assemble_graph_parsers(
                    graph_path, cur_role=None, role_label=name,
                )
                plans: Dict[str, StaticPlan] = {
                    gid: build_static_plan(p.structured_graph)
                    for gid, p in self.graph_parsers.items()
                }
            # 图解析期 fail-fast 校验：把"运行期才暴露"的静态配置错误（如动态
            # activate_by_count count 字段未出现在 inputs_or → 阈值永不解析、
            # 节点静默卡死）提前到加载期抛出，附带 gid + 全部错误信息。
            _plan_errors: List[str] = []
            for _gid, _plan in plans.items():
                for _e in validate_static_plan(_plan):
                    _plan_errors.append(f"[{_gid}] {_e}")
            if _plan_errors:
                raise StaticPlanError(
                    "static plan validation failed:\n  - "
                    + "\n  - ".join(_plan_errors)
                )
            self._name_to_gid: Dict[str, str] = build_name_to_gid(self.graph_parsers)
            self.mgp: Optional[MultiGraphPlan] = MultiGraphPlan(
                plans=plans, name_to_gid=self._name_to_gid,
            )
            # 单图退化便捷值（多图时仅作"任意一张图"的占位，遍历型方法不依赖它）
            _first_gid = next(iter(self.graph_parsers))
            self._gp: Optional[GraphParser] = self.graph_parsers[_first_gid]
            self.plan: Optional[StaticPlan] = plans[_first_gid]
        else:
            self.graph_parsers = {}
            self._name_to_gid = {}
            self.mgp = None
            self._gp = None
            self.plan = None  # 必须由 setUp 注入

        # ── 跨进程基础设施 ─────────────────────────────────────────────
        # 与旧版 control_flow 保持一致：ZmqServer + MemoryManagerClient 在
        # __init__ 阶段就完成，让子类（如 SglangBackend）的 __init__ 中
        # 调用 self.memory_manager.get_page_count() 等方法时已有真实对象。
        # ServiceRegistry / wait_lower_order 等需要在其他 role 就绪后才能
        # 执行的步骤，仍保留在 start() 里。
        self.server_register: Any = None     # ServiceRegistry（start 后）
        self.ip: Optional[str] = None
        self.port: Optional[int] = None
        self.instance_id: Optional[str] = None
        self._started: bool = False
        # 进程级共享 transport（start 后由 ZmqTransport 替代 InMemoryTransport）
        self._shared_transport: Optional[Transport] = None

        if _test_mode:
            # 测试模式：使用轻量占位对象，跳过真实网络/存储初始化
            self.http_server: Any = None
            self.memory_manager: Any = _StubMemoryManager()
        else:
            from omni_flow.utils.zmq_server import ZmqServer
            from omni_flow.data_flow.memory_manager_client import MemoryManagerClient

            self.http_server = ZmqServer(
                host="0.0.0.0",
                port=self._server_port,
                role_name=self.name,
            )
            self.http_server.register_route(
                ROUTE_OMNI_FLOW, self._handle_omni_flow_request,
            )
            self.http_server.register_route(
                ROUTE_GRAPH_CALL_CALLBACK, self._handle_graph_call_callback,
            )
            # timeline（§7.5）：只读快照 + 会话化 profile 控制，全走已有 zmq 通道，
            # 不给每个角色开对外 http。放基类 __init__（非 _add_http_route_path），
            # 保证业务子类 override 不调 super 时框架 route 仍注册。
            self.http_server.register_route(
                ROUTE_TIMELINE_DUMP, self._handle_timeline_dump,
            )
            self.http_server.register_route(
                ROUTE_TIMELINE_CTRL, self._handle_timeline_ctrl,
            )
            self._add_http_route_path(self.http_server)
            self.http_server.start()

            self.ip = ZmqServer.get_local_ip()
            self.port = self.http_server.get_actual_port()
            self.instance_id = f"{self.ip}:{self.port}"
            os.environ["__OMNI_FLOW_INSTANCE_ID__"] = self.instance_id

            # 无论是否有 GPU 都尝试创建 MemoryManagerClient。
            # CPU-only role（如 entry）没有本地 GPU buffer，但仍需要通过
            # copy_output_to_input RPC 从对端 MM server 拉取跨进程 tensor 数据。
            # MemoryManagerClient.__init__ 内 get_all_buffer_tensor/get_transfer_session_id
            # 失败时现已 fallback（local_mem_pool_dict={}，transfer_session_id=""），
            # 不再抛出，因此 CPU-only entry 也能成功创建并使用 copy_output_to_input。
            try:
                self.memory_manager: Any = MemoryManagerClient(
                    http_server=self.http_server,
                )
            except Exception as e:
                logger.warning(
                    "[RoleImpl %s] MemoryManagerClient init failed (%s); fallback to stub",
                    self.name, e,
                )
                self.memory_manager: Any = _StubMemoryManager()

        # ── runtime（lazy 创建——asyncio 对象绑当前 loop）─────────────
        self._activity_tracker: Optional[ActivityTracker] = None
        self._gc_scheduler: Optional[GCScheduler] = None

        # ── 接收端：按 gc_rid 索引的 GraphCallContext（懒创建）────────
        # entry 通过 graph_call_with_cancel 主动创建 ctx；非 entry role 第一次
        # 收到帧时在 _handle_omni_flow_request 中懒创建。
        self._gc_contexts: Dict[str, GraphCallContext] = {}
        self._gc_contexts_lock = threading.Lock()
        # worker 端 GC idle 清理：记录某 gc_rid 首次被观察到 idle 的时刻；连续 idle
        # 超过 _gc_context_idle_ttl_sec 才回收（避免请求帧间隙的瞬时 idle 误清）。
        # 正确性已由 transport 的 (gc_rid, node) 路由保证（旧 ctx 不再拦截新请求），
        # 本清理只为防 _gc_contexts / handler 表无限增长（内存卫生）。
        self._gc_context_idle_since: Dict[str, float] = {}
        self._gc_context_idle_ttl_sec: float = 30.0
        # worker GC runtime 所在 loop（懒建 ctx 时捕获）；清理线程用它跨 loop 调度
        # activity_tracker.cleanup_gc。
        self._gc_runtime_loop: Optional[asyncio.AbstractEventLoop] = None

        # ── timeline / profiling（框架级打点，§5）─────────────────────
        # 一行装配：解析开关（env > 角色 config > 顶层 global_config，默认关）→ 建
        # recorder → 注册 → 按需启动后台聚合。self._timeline 就是 recorder 本体：
        # 业务用 .mark("...") / .value(...) / .timed("...")；框架切面用 .record(key,...)
        # / .snapshot() 等显式接口。单一对象，无门面包裹。
        self._timeline = _timeline.setup(self.name, self.config, self.global_config)

        # ── 下游 forward 注入（单进程 / 子类反射）─────────────────────
        self._forward_fns: Dict[NodeKey, ForwardFn] = {}
        self._collect_self_methods_as_forward()
        self._has_stub_forwards: bool = bool(_stub_forward_fns)
        if _stub_forward_fns:
            self._forward_fns.update(_stub_forward_fns)
        # graph_call 入口默认 forward：把 input_params 字段全 yield 一次
        self._inject_default_source_forward()

        # 找 source_node（每张图的 graph_call 入口节点）
        #   self.source_nodes: {gid: source_node}  —— entry 起 graph_call 时按 gid 选
        #   self.source_node:  单图退化便捷值（多图时为任意一张图的 source 占位）
        self.source_nodes: Dict[str, NodeKey] = {}
        if self.mgp is not None:
            for _gid, _plan in self.mgp.plans.items():
                _src = next(iter(_plan.graph_call_nodes), None)
                if _src is not None:
                    self.source_nodes[_gid] = _src
        if self.plan is not None:
            self.source_node: Optional[NodeKey] = next(
                iter(self.plan.graph_call_nodes), None,
            )
        else:
            self.source_node = None

        logger.info(
            "[RoleImpl %s] init graph_path=%s nodes=%s source=%s "
            "redis=%s:%s node_rank=%s/%s",
            name, graph_path,
            len(self.plan.nodes) if self.plan else 0,
            self.source_node,
            redis_host, redis_port, node_rank, node_world_size,
        )

    def _bound_global_param_names(self) -> Set[str]:
        """本 Role（``self.name``）在所有已加载图里声明的 global_parameter 名字集合。

        供业务子类（如 SglangBackend / DiffusionSglangBackend）在 __init__ 期按
        全局参数是否声明来开关内部逻辑：图里某 Role 的 interface 调用
        ``global_parameters=[history_info, kv_cache]`` 决定该 Role 是否走
        history_info 注入 / MM 侧 KV slot 分配。遍历
        ``self.graph_parsers[*].structured_graph.all_nodes``，取 ``node.role ==
        self.name`` 的 InterfaceNode 上 ``node.global_parameters`` 的 ``.name``
        并集。测试模式 / 无 parser 时返回空集。
        """
        names: Set[str] = set()
        parsers = getattr(self, "graph_parsers", None)
        if not parsers:
            return names
        for parser in parsers.values():
            structured = getattr(parser, "structured_graph", None)
            if structured is None:
                continue
            for node in getattr(structured, "all_nodes", []):
                if getattr(node, "role", None) != self.name:
                    continue
                for gp in getattr(node, "global_parameters", []) or []:
                    gp_name = getattr(gp, "name", None)
                    if gp_name:
                        names.add(gp_name)
        return names

    # ────────── 子类反射：把 self.parse_request 等方法注册为 forward ─────

    def _collect_self_methods_as_forward(self) -> None:
        """把子类定义的与图节点 interface 同名的方法注册为 forward。

        例：图里 ``llm.parse_request`` → 节点 NodeKey ``llm.interface.parse_request``。
        如果业务子类有 ``async def parse_request(self, **kw)`` 方法（且 self.name
        匹配 role 名），框架把它当作该节点的 forward。

        兼容旧版 forward 签名 ``(self, meta: RequestMeta, input_params: dict)``：
        controller 用 ``**kwargs`` 调用 forward，但旧式方法期望两个位置参数。
        对这类方法自动包装，从 ``_omni_session_id`` / ``_omni_user_meta`` 保留 key
        构造 ``RequestMeta``，把剩余 kwargs 作为 ``input_params`` 传入。
        """
        if self.mgp is None:
            return
        for node_key in self.mgp.all_nodes:
            # NodeKey 形如 "role.interface.method" 或 "role.graph_call.method"
            parts = node_key.split(".")
            if len(parts) != 3:
                continue
            role, kind, method = parts
            if role != self.name:
                continue
            if kind not in ("interface", "graph_call"):
                continue
            fn = getattr(self, method, None)
            if fn is None:
                continue
            # DynamicBatching 节点：业务方法是「批签名」forward(batch)->{rid:result}，
            # 不能按旧式 (meta, input_params) 包装。改注入攒批包装器——单请求进
            # DynamicBatchingManager 攒批、整批一次调业务方法、按 rid 取回结果。
            if kind == "interface" and self.mgp.is_dynamic_batching_node(node_key):
                self._forward_fns[node_key] = self._make_batched_forward(method, fn)
                continue
            # 检测旧式签名 (meta, input_params)，若符合则包装为 **kwargs 调用约定
            wrapped = self._maybe_wrap_legacy_forward(fn, self)
            self._forward_fns[node_key] = wrapped

    @staticmethod
    def _maybe_wrap_legacy_forward(fn: Any, role_self: Any) -> Any:
        """检测 forward 函数是否为旧式 ``(meta, input_params)`` 签名，若是则包装。

        旧版约定：``async def method(self, meta: RequestMeta, input_params: dict)``
        绑定方法后签名为两个位置参数 ``(meta, input_params)``，无 **kwargs。

        v2 controller 用 ``forward_fn(**call_params)`` 调用，call_params 包含：
        - 业务字段（如 ``input_request``）
        - 保留 key：``_omni_session_id``、``_omni_user_meta``、``_omni_gc_rid``

        包装器职责：
        1. 取出 ``_omni_*`` 保留 key，构造 ``RequestMeta``
        2. 用 ``memory_manager.wrap_output_for_return`` 将原始 Python 值包装成
           ``Dict[str, List[AllocationInfo]]``，与老框架数据格式保持一致，
           旧版业务代码无需任何修改
        3. 帧原样透传——同进程节点走 local_h 路径不经过 JSON 序列化，
           下游旧版 forward 自己调 ``get_real_tensor`` 解包，与老框架行为一致
        """
        try:
            sig = inspect.signature(fn)
        except (ValueError, TypeError):
            return fn

        params = list(sig.parameters.values())
        positional = [
            p for p in params
            if p.kind in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.POSITIONAL_ONLY,
            )
        ]
        has_var_keyword = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params
        )

        # 旧式签名判定：恰好两个位置参数（meta, input_params），且没有 **kwargs
        if len(positional) != 2 or has_var_keyword:
            return fn

        _fn = fn
        _role = role_self

        async def _legacy_wrapper(**kwargs):
            session_id = kwargs.pop("_omni_session_id", "")
            user_meta = kwargs.pop("_omni_user_meta", {})
            gc_rid = kwargs.pop("_omni_gc_rid", None)
            config_from_graph = kwargs.pop("_omni_config", {})
            # 过滤掉其他 _omni_* 保留 key，剩余为业务字段
            raw_params = {k: v for k, v in kwargs.items() if not k.startswith("_omni_")}
            meta = RequestMeta(
                session_id=session_id,
                user_meta=user_meta if isinstance(user_meta, dict) else {},
                rid=gc_rid,
                config_from_graph=config_from_graph if isinstance(config_from_graph, dict) else {},
            )
            mm = _role.memory_manager

            input_params = _wrap_input_params_for_legacy_forward(mm, raw_params)

            result = _fn(meta, input_params)

            # 统一包装为异步生成器，帧原样透传（不解包 AllocationInfo）。
            # parse_request / prefix_matching 等旧版 forward yield 的是
            # AllocationInfo 格式的帧，下游旧版 forward 自己调 get_real_tensor
            # 解包，框架层不干预——与老框架行为完全一致。
            # 同进程节点之间走 local_h 路径，不经过 JSON 序列化，AllocationInfo
            # 可以直接以 Python 对象传递，无需提前解包。
            if inspect.isasyncgen(result):
                async for frame in result:
                    yield frame
            elif inspect.iscoroutine(result):
                out = await result
                if out is not None:
                    yield out
            elif inspect.isgenerator(result):
                for frame in result:
                    yield frame
            elif hasattr(result, "__aiter__"):
                async for frame in result:
                    yield frame
            else:
                if result is not None:
                    yield result

        return _legacy_wrapper

    # ────────── DynamicBatching：攒批 forward 注入（对齐 v1）──────────────

    def _make_batched_forward(self, interface_name: str, raw_method: Any) -> Any:
        """给 DynamicBatching interface 造攒批包装器。

        v2 controller 用 ``forward_fn(**call_params)`` 调 forward 并消费其
        async generator（NodeController._run_forward）。本包装器与 _legacy_wrapper
        同样接 ``**call_params``、同样构造 RequestMeta + 包 input_params，但不直接
        调业务方法，而是把单请求投进 DynamicBatchingManager 攒批，await 回填的
        Future 拿到本条结果，yield 单帧（对齐 v1 _call_interface_forward_batched）。

        ``raw_method`` 是业务「批签名」方法 ``getattr(self, interface_name)``，签名::

            async def get_embedding(self, batch: Dict[rid, (meta, input_params)])
                -> Dict[rid, result_dict]

        DynamicBatchingManager 以 ``forward_fn({rid:(meta,input_params)})`` 调它，
        按 rid 回填各请求 Future（见 dynamic_batching.py 契约）。
        """
        _role = self
        _iface = interface_name
        _raw = raw_method

        async def _batched_wrapper(**kwargs):
            session_id = kwargs.pop("_omni_session_id", "")
            user_meta = kwargs.pop("_omni_user_meta", {})
            gc_rid = kwargs.pop("_omni_gc_rid", None)
            config_from_graph = kwargs.pop("_omni_config", {})
            raw_params = {k: v for k, v in kwargs.items() if not k.startswith("_omni_")}
            meta = RequestMeta(
                session_id=session_id,
                user_meta=user_meta if isinstance(user_meta, dict) else {},
                rid=gc_rid,
                config_from_graph=config_from_graph if isinstance(config_from_graph, dict) else {},
            )
            mm = _role.memory_manager
            # 与单请求路径同一套包装，保证下游看到的 input_params 形状一致
            # （Dict[str, List[AllocationInfo]]）。
            input_params = _wrap_input_params_for_legacy_forward(mm, raw_params)

            manager = _role._get_batching_manager(_iface, _raw)
            caller_loop = asyncio.get_event_loop()
            # 传给 enqueue 的 rid 是业务/资源生命周期 ID（gc_rid），**不是批内唯一键**：
            # 同一 GC 的同一节点可由多个 OR-group / 循环 / 多次 activation 触发,批内会
            # 重复。批内唯一关联由 DynamicBatchingManager 逐条生成的 dispatch_id 承担
            # （见 _BatchEntry）。这里保留 gc_rid 供业务日志、缓存与 MM 资源归属使用；
            # gc_rid 缺失（driver 未透传）时才退化为 uuid,仅用于占位追踪。
            rid = gc_rid or uuid.uuid4().hex
            future = manager.enqueue(
                rid=rid,
                session_id=session_id,
                meta=meta,
                input_params=input_params,
                caller_loop=caller_loop,
            )
            result = await future
            # result 是本条请求拆包后的 dict，直接 yield（单帧），交由 controller
            # 的 multi-yield / name_map / passthrough 流水线正常处理。
            if result is not None:
                yield result

        return _batched_wrapper

    def _get_batching_manager(
        self, interface_name: str, forward_fn: Any,
    ) -> DynamicBatchingManager:
        """懒创建并缓存 DynamicBatchingManager（双检锁），对齐 v1 _get_batching_manager。

        运行期参数读取优先级：
          1. ``config["dynamic_batching"][interface_name]``（max_batch_size / max_wait_ms）
          2. 框架默认值（max_batch_size=32, max_wait_ms=20.0）

        manager 与 worker loop 绑定（``http_server.worker_loop``），使批处理循环复用
        现有线程而无需额外线程；worker loop 不可用时 manager 内部回退后台线程。
        """
        mgr = self._batching_managers.get(interface_name)
        if mgr is not None:
            return mgr
        with self._batching_managers_lock:
            mgr = self._batching_managers.get(interface_name)
            if mgr is not None:
                return mgr

            iface_cfg: Dict[str, Any] = {}
            if isinstance(self.config, dict):
                db_cfg = self.config.get("dynamic_batching", {}) or {}
                iface_cfg = db_cfg.get(interface_name, {}) or {}
            max_batch_size = int(iface_cfg.get("max_batch_size", 32))
            max_wait_ms = float(iface_cfg.get("max_wait_ms", 20.0))

            worker_loop = getattr(self.http_server, "worker_loop", None)

            wrapped_forward = self._wrap_batched_forward_with_resource_mgmt(
                interface_name, forward_fn,
            )
            mgr = DynamicBatchingManager(
                interface_name=f"{self.name}.{interface_name}",
                forward_fn=wrapped_forward,
                max_batch_size=max_batch_size,
                max_wait_ms=max_wait_ms,
                loop=worker_loop,
            )
            self._batching_managers[interface_name] = mgr
            logger.info(
                "[RoleImpl %s] created DynamicBatchingManager interface=%s "
                "max_batch_size=%s max_wait_ms=%sms",
                self.name, interface_name, max_batch_size, max_wait_ms,
            )
            return mgr

    def _wrap_batched_forward_with_resource_mgmt(
        self, interface_name: str, forward_fn: Any,
    ) -> Any:
        """给业务批方法包一层框架级资源管理：构建 batch_rid、调业务方法、整批
        结束后把聚合块引用从 batch_rid 转移到各成员 gc_rid。

        DynamicBatchingManager 以 ``forward_fn({rid:(meta,input_params)})`` 调本
        包装器。包装器：

        1. **构建 batch_rid**（框架统一生成，业务不再自己拼）。命名包含本批首个
           rid + size，便于日志追踪。
        2. 调业务方法，**透传** batch_rid（业务方法用它向引擎申请聚合输出块，使
           引擎在 MemoryManager 的 ``rid_record[batch_rid]`` 下登记该块）。
        3. 透传业务方法 yield 的所有结果帧（async gen / 协程 / 同步返回统一处理）。
        4. **整批结束后**调用 ``reassign_tmp_cache_refs``：把聚合块所有权从临时
           batch_rid 原子转移到各成员 gc_rid（先加后减、引用计数全程 ≥1，无归零
           窗口）。这样业务方法零拷贝切片分发给各请求的输出块，能存活到下游
           ``copy_output_to_input`` 完成，避免 use-after-free。

        member_rids 取本批的 rid 列表（即各请求 gc_rid）；服务端会去重，保证与
        框架「每个 gc_rid 收尾一次 release_tmp_cache」严格 1:1 配平。
        """
        _role = self
        _iface = interface_name
        _fn = forward_fn

        async def _wrapped(batch_map: Dict[str, Any]):
            dispatch_ids = list(batch_map.keys())
            if not dispatch_ids:
                return
            # batch_map 的 key 是 DynamicBatchingManager 生成的 dispatch_id；资源
            # 所有者仍是 RequestMeta.rid（原始 gc_rid）。同一 GC 多 activation
            # 会有多个 dispatch_id，但 MM 引用只需向该 gc_rid 转移一次。
            member_rids = list(dict.fromkeys(
                meta.rid
                for meta, _params in batch_map.values()
                if getattr(meta, "rid", None)
            ))
            # 批输出的聚合块必须转交给至少一个 GC owner；否则 finally 中的 reassign
            # 会只释放 batch_rid，令已返回的零拷贝切片立即悬空。生产路径 gc_rid 必有值，
            # 因此缺失时整批 fail-fast，而不是带着潜在 UAF 继续执行。
            if not member_rids:
                raise RuntimeError(
                    f"[RoleImpl {_role.name}] batched forward {_iface} has "
                    f"{len(dispatch_ids)} entries but no gc_rid owner"
                )
            # 框架统一构建 batch_rid（业务不再自己拼），与各成员 gc_rid 解耦。
            batch_rid = f"batch::{_iface}::{dispatch_ids[0]}::{len(dispatch_ids)}"
            try:
                result = _fn(batch_map, batch_rid)
                # 统一为异步生成器透传所有帧（对齐业务批方法的 async gen 契约）。
                if inspect.isasyncgen(result):
                    async for frame in result:
                        yield frame
                elif inspect.iscoroutine(result):
                    out = await result
                    if out is not None:
                        yield out
                elif inspect.isgenerator(result):
                    for frame in result:
                        yield frame
                elif hasattr(result, "__aiter__"):
                    async for frame in result:
                        yield frame
                else:
                    if result is not None:
                        yield result
            finally:
                # 整批结束（无论正常 / 异常）：把聚合块引用从 batch_rid 转移到各
                # 成员 gc_rid，再释放 batch_rid。即使无聚合块（业务未申请）也安全
                # ——服务端找不到 rid_record 时 warn 并 no-op。
                mm = _role.memory_manager
                if hasattr(mm, "reassign_tmp_cache_refs"):
                    try:
                        mm.reassign_tmp_cache_refs(batch_rid, member_rids, "")
                    except Exception:
                        logger.warning(
                            "[RoleImpl %s] reassign_tmp_cache_refs(batch_rid=%s) failed",
                            _role.name, batch_rid, exc_info=True,
                        )

        return _wrapped

    def _inject_default_source_forward(self) -> None:
        """给 graph_call 入口节点（source）补一个默认 forward：把 input_params
        字段全 yield 一次。

        业务侧的 ``Entry`` 子类继承 RoleImpl，但它**不会**实现一个名叫
        ``send_request`` 的 forward 方法（那是 graph_call DSL 出口）—— 旧框架
        默认就把 input_params 的 Placeholder 字段直接当 source 输出 yield。

        本方法保持与旧版同语义：业务侧没显式注入 source forward 时，框架自动
        注入"yield input_params"作为 source 的 forward。
        """
        if self.mgp is None:
            return
        for gc_node_key in self.mgp.all_graph_call_nodes:
            if gc_node_key in self._forward_fns:
                continue  # 业务侧自己注入了，尊重
            self._forward_fns[gc_node_key] = self._make_default_source_forward()

    @staticmethod
    def _make_default_source_forward():
        """默认 source forward 工厂：yield 一次，把 input_params 全字段透出。

        过滤掉框架保留 key（``_omni_*``），不透传给下游业务节点。
        """
        async def _src(**input_params):
            yield {k: v for k, v in input_params.items() if not k.startswith("_omni_")}
        return _src

    # ────────── 启动 ──────────────────────────────────────────────────

    def start(self) -> None:
        """启动跨进程基础设施后半段。

        ZmqServer + MemoryManagerClient 已在 __init__ 里完成（与旧版一致，
        让子类 __init__ 期间就能访问 self.memory_manager）。
        start() 负责 __init__ 完成后的基础设施初始化：
        1) ServiceRegistry 启动心跳（含 IPC path / MM port / MM IPC path）
        2) 用 ZmqTransport 替换默认 InMemoryTransport，挂在 self._shared_transport
        3) 注册所有非本进程节点的远端地址

        注：launch_order 的启动顺序保证由 launch.py 的分批机制负责，
        到本方法被调用时低 order 的角色已全部完成 __init__，无需在此等待。
        """
        if self._started:
            logger.info("[RoleImpl %s] start: already started, skip", self.name)
            return

        if self.http_server is None:
            # 测试模式：跳过所有真实基础设施初始化
            self._started = True
            return

        from omni_flow.control_flow.discovery.register import ServiceRegistry

        # 1) ServiceRegistry 启动心跳
        mm_port = getattr(self.memory_manager, "_mm_port", None)
        mm_ipc_path = getattr(self.memory_manager, "_mm_ipc_path", None)
        self.server_register = ServiceRegistry(
            role_name=self.name,
            ip=self.ip,
            port=self.port,
            dp_size=self.dp_size,
            node_world_size=self.node_world_size,
            node_rank=self.node_rank,
            redis_host=self._redis_host,
            redis_port=self._redis_port,
            redis_db=self._redis_db,
            redis_password=self._redis_password,
            heartbeat_interval=0.02,
            query_interval=self.server_register_query_interval,
            ipc_path=self.http_server.ipc_path,
            memory_manager_port=mm_port,
            memory_manager_ipc_path=mm_ipc_path,
        )
        self.server_register.start()

        # 2) 进程级共享 ZmqTransport（替代 InMemoryTransport）
        #    memory_manager 注入 transport：跨进程出站时由 transport 内部做
        #    AllocationInfo → TensorMeta 序列化（对齐老版本 alloc_info_list_to_tensor_meta）。
        #    send_timeout：源头节点（如 parse_request）这一跳的 ZMQ reply 在同步反压
        #    模型下要等整张图跑完才返回（图像生成 50 步扩散 ~60s+），默认 60s 比一次
        #    生成还短会误超时。放大到 600s，并允许 __OMNI_FLOW_SEND_TIMEOUT__ 覆盖。
        send_timeout = float(os.environ.get("__OMNI_FLOW_SEND_TIMEOUT__", "600"))
        self._shared_transport = ZmqTransport(
            zmq_server=self.http_server,
            send_timeout=send_timeout,
            memory_manager=self.memory_manager,
        )

        # 3) 注册所有非本进程节点的远端地址（单次全量解析）
        self._resolve_and_register_remote_addrs(session_id="")

        # 4) 启动 session_job 清理线程（清理超时未访问的 session 锁 + data 对象）
        self._start_session_job_cleaner()

        # 5) 通知 MemoryManager 完成全局参数最终初始化（与旧版 start() 行为一致）
        self.memory_manager.global_params_final_handle()

        self._started = True
        logger.info(
            "[RoleImpl %s] started at %s ipc=%s mm_port=%s mm_ipc=%s",
            self.name, self.instance_id, self.http_server.ipc_path,
            mm_port, mm_ipc_path,
        )

    # ────────── 框架路由 handler ──────────────────────────────────────

    async def _handle_omni_flow_request(self, zmq_req) -> Dict[str, Any]:
        """跨进程控制流帧入口。

        处理三步流水线：
        - Step 1（IO Loop）：wire_to_frame 解析 → copy_output_to_input 把 TensorMeta
          还原为 AllocationInfo（必须在发送方 release_tmp_cache 之前完成）
        - 投递到 transport.local_deliver（worker 路径）

        - 解析 wire dict → FrameMessage（payload 内 TensorMeta 已还原）
        - 按 gc_rid 索引 GraphCallContext；非 entry role 第一次收到帧时懒创建
        - 投递到 transport.local_deliver
        """
        try:
            data = await zmq_req.json()
            msg = wire_to_frame(data)

            # timeline §5.1：入站接收点（_start：建 span + 提取上游 send wall）。
            _tl_key = self._timeline.on_inbound_arrive(
                gc_rid=msg.gc_rid, role=self.name, to_node=msg.to_node,
                activation_id=msg.activation_id, or_group=msg.or_group or "",
                framework_meta=msg.framework_meta,
            )

            logger.debug(
                "[RoleImpl %s] <<< recv downstream request: from=%s to=%s "
                "gc_rid=%s gid=%s session_id=%s activation_id=%s payload_keys=%s",
                self.name, msg.from_node, msg.to_node, msg.gc_rid, msg.graph_id,
                msg.session_id, msg.activation_id,
                list(msg.payload.keys()) if msg.payload else [],
            )

            # Step 1：把 payload 里的 TensorMeta 还原为 AllocationInfo。
            # copy_output_to_input 必须在 IO Loop 里完成。
            if msg.payload and hasattr(self.memory_manager, "copy_output_to_input"):
                try:
                    import asyncio as _asyncio
                    io_loop = _asyncio.get_event_loop()
                    session_id_for_copy = msg.session_id or ""
                    # 校验 payload 格式：每个 key 的 value 必须是 List[TensorMeta]
                    # 若存在非法格式，记录详细 debug 信息并跳过
                    _bad_keys = {
                        k: type(v).__name__
                        for k, v in msg.payload.items()
                        if not isinstance(v, list)
                    }
                    if _bad_keys:
                        logger.warning(
                            "[RoleImpl %s] copy_output_to_input skipped: payload contains "
                            "non-list values (expected List[TensorMeta]): %s",
                            self.name, _bad_keys,
                        )
                    else:
                        msg.payload = await io_loop.run_in_executor(
                            None,
                            lambda: self.memory_manager.copy_output_to_input(
                                msg.gc_rid, session_id_for_copy, msg.payload,
                            ),
                        )
                except Exception as _e:
                    logger.warning(
                        "[RoleImpl %s] copy_output_to_input failed (%s); "
                        "payload passed as-is (may cause downstream errors)",
                        self.name, _e,
                        exc_info=True,
                    )

            # timeline §5.1：数据拷贝结束点。
            if _tl_key is not None:
                self._timeline.record(_tl_key, "_copy_done")

            # 懒注册发送方地址——让本进程后续能回传帧给发送方
            from_role = msg.from_node.split(".", 1)[0]
            if from_role != self.name:
                self._resolve_and_register_remote_addrs(session_id="")

            self._ensure_runtime()
            # 懒创建 GraphCallContext——仅当本进程尚无「该 gc_rid 的」node handler 时才创建。
            # 判断依据：若 (msg.gc_rid, to_node) 已在 _shared_transport 的本地 handler 表中，
            # 说明该 GC 的 ctx 已由调用方（如 entry 进程通过 graph_call_with_cancel）注册，
            # 直接投递即可，不得覆盖；否则才懒创建（worker role 首次收到本 GC 驱动帧时）。
            # 注意必须按 (gc_rid, node) 判而非裸 node：否则别的 gc_rid 残留的同名 node
            # handler 会让本 gc_rid 误判「已 local」、跳过懒建，使本 GC 的帧投给旧 ctx
            # （三图共用 interface node key 时此 bug 必现）。
            to_node = msg.to_node
            if not self._shared_transport.has_local_ctx(msg.gc_rid, to_node):
                ctx = self._gc_contexts.get(msg.gc_rid)
                if ctx is not None and ctx.graph_id != msg.graph_id:
                    raise RuntimeError(
                        f"[RoleImpl {self.name}] graph scope violation for "
                        f"gc_rid={msg.gc_rid!r}: existing graph_id={ctx.graph_id!r}, "
                        f"incoming graph_id={msg.graph_id!r}"
                    )
                if ctx is None:
                    with self._gc_contexts_lock:
                        ctx = self._gc_contexts.get(msg.gc_rid)
                        if ctx is None:
                            # 捕获本 GC runtime 所在 loop（_handle_omni_flow_request 跑在
                            # ZmqServer IO loop 上，activity_tracker 的 asyncio.Lock/Event
                            # 也绑在这个 loop）。清理线程用它 run_coroutine_threadsafe
                            # 调 cleanup_gc，避免跨 loop 直接 await。
                            self._gc_runtime_loop = asyncio.get_event_loop()
                            await self._activity_tracker.bind_gc(msg.gc_rid)
                            _mm_lazy = self.memory_manager
                            _release_fn_lazy = (
                                (lambda rid, sess, mm=_mm_lazy: mm.release_tmp_cache(rid, sess))
                                if hasattr(_mm_lazy, "release_tmp_cache")
                                else None
                            )
                            ctx = GraphCallContext(
                                gc_rid=msg.gc_rid,
                                graph_id=msg.graph_id,
                                static_plan=self.mgp.parser_for(msg.graph_id),
                                activity_tracker=self._activity_tracker,
                                transport=self._shared_transport,
                                forward_fns=self._forward_fns,
                                local_role=self.name,
                                release_tmp_cache_fn=_release_fn_lazy,
                            )
                            self._gc_contexts[msg.gc_rid] = ctx

            await self._shared_transport.local_deliver(msg)
            return {"success": True, "rid": msg.activation_id}
        except Exception as e:
            logger.exception(
                "[RoleImpl %s] _handle_omni_flow_request failed", self.name,
            )
            return {"success": False, "error": str(e)}

    def _cleanup_idle_gc_contexts(self) -> None:
        """worker 端按 gc_rid 懒建的 GraphCallContext 的 idle 回收（修内存泄漏）。

        在 session_job_cleaner 后台线程里周期调用。对已 idle（activity_tracker
        判 by_gc 空）且**连续 idle 超过 TTL** 的 gc_rid：摘 transport 本地 handler、
        pop _gc_contexts、并跨 loop 调 activity_tracker.cleanup_gc。

        注意：
        - 仅清理 worker 懒建（进 _gc_contexts）的 ctx；entry/driver 自建 ctx 走
          graph_call_api 自行 unregister，不进 _gc_contexts，不受影响。
        - 正确性已由 transport 的 (gc_rid, node) 路由保证（旧 ctx 不再拦截新请求），
          本清理纯为内存卫生，故 TTL 可宽松（默认 30s），不在请求热路径。
        - 连续 idle 才清：用 _gc_context_idle_since 记首次 idle 时刻，避免请求帧间隙
          的瞬时 idle 误清正在跑的 GC。
        """
        at = self._activity_tracker
        if at is None:
            return
        with self._gc_contexts_lock:
            gc_rids = list(self._gc_contexts.keys())
        if not gc_rids:
            self._gc_context_idle_since.clear()
            return

        now = time.monotonic()
        to_reclaim: List[str] = []
        live_idle: set = set()
        for gc_rid in gc_rids:
            if at.is_gc_idle(gc_rid):
                first = self._gc_context_idle_since.get(gc_rid)
                if first is None:
                    self._gc_context_idle_since[gc_rid] = now
                    live_idle.add(gc_rid)
                elif now - first >= self._gc_context_idle_ttl_sec:
                    to_reclaim.append(gc_rid)
                else:
                    live_idle.add(gc_rid)
            # 非 idle：从 idle-since 表移除（重新活跃，TTL 重新计）
        # 清理已不在 _gc_contexts 或本轮非 idle 的残留 idle-since 记录
        self._gc_context_idle_since = {
            k: v for k, v in self._gc_context_idle_since.items() if k in live_idle
        }

        for gc_rid in to_reclaim:
            with self._gc_contexts_lock:
                ctx = self._gc_contexts.pop(gc_rid, None)
            if ctx is None:
                continue
            try:
                ctx.unregister_local_handlers()
            except Exception:
                logger.exception(
                    "[RoleImpl %s] unregister_local_handlers failed gc_rid=%s",
                    self.name, gc_rid,
                )
            # activity_tracker.cleanup_gc 是 async 且持 loop-bound asyncio.Lock，
            # 必须在其所属 loop 上跑：用 run_coroutine_threadsafe 从本清理线程投递。
            loop = self._gc_runtime_loop
            if loop is not None and not loop.is_closed():
                try:
                    asyncio.run_coroutine_threadsafe(at.cleanup_gc(gc_rid), loop)
                except Exception:
                    logger.exception(
                        "[RoleImpl %s] schedule cleanup_gc failed gc_rid=%s",
                        self.name, gc_rid,
                    )
            logger.debug(
                "[RoleImpl %s] reclaimed idle GC context gc_rid=%s (remaining=%d)",
                self.name, gc_rid, len(self._gc_contexts),
            )

    async def _handle_graph_call_callback(self, zmq_req) -> Dict[str, Any]:
        """旧 sglang graph_call callback 兼容入口。

        v2 不使用本路径（finish/error 通过 _omni_flow_ 帧的 ctrl_kind 或 sink
        汇聚到 GraphCallResult 队列）；保留一个 noop ACK 防止老 sglang 残留
        请求触发 404 警告。
        """
        return {"success": True}

    # ────────── timeline / profiling（§7）——薄封装，逻辑在 timeline.collector ──

    async def _handle_timeline_dump(self, zmq_req) -> Dict[str, Any]:
        """/_timeline_dump_ 只读快照 zmq handler（body 可带 {session}）。"""
        try:
            body = await zmq_req.json()
        except Exception:
            body = {}
        return _tl_collector.handle_dump(
            self._timeline, self.name, self.instance_id, body or {})

    async def _handle_timeline_ctrl(self, zmq_req) -> Dict[str, Any]:
        """/_timeline_ctrl_ 会话化 profile start/stop zmq handler。"""
        try:
            body = await zmq_req.json()
        except Exception:
            body = {}
        return _tl_collector.handle_ctrl(
            self._timeline, self.name, self.instance_id, body or {})

    # 注：timeline **采集侧 / 对外公开**（collect_timeline / profile_cluster /
    # mount_timeline_http）已搬到 EntryImpl（entry 专属：向全集群 broadcast 拉快照、
    # 对外挂 timeline HTTP）。此处只保留**提供侧** zmq handler（_handle_timeline_dump /
    # _handle_timeline_ctrl）与采集（record / on_inbound_arrive）——每个 worker 都
    # 必须能提供自己的 timeline，collect 才拉得到。

    def _add_http_route_path(self, http_server: Any) -> None:
        """子类覆写以注册额外 HTTP/ZMQ 路由（与旧版 RoleImpl 接口一致）。"""
        pass

    def _acquire_request_cache_limit_lock(self, session_id: str) -> Optional["RequstCountLimitLock"]:
        """per-session 并发请求上限锁（与旧版 RoleImpl 接口完全一致）。

        - session_request_count_limit 设为 -1 （默认）表示不限制，直接返回锁对象。
        - 已有该 session 活跃请求时复用（不占用新槽位）。
        - 总量达到上限时返回 None（调用方需拒绝请求）。
        """
        with self.session_request_count_limit_lock:
            limit = self.session_request_count_limit
            if limit > 0:
                # 已有该 session 活跃请求时复用槽位（不检查总量）
                if session_id not in self.request_count_map and \
                        len(self.request_count_map) >= limit:
                    return None   # 超限拒绝
            return RequstCountLimitLock(self, session_id)

    def is_alive(self) -> bool:
        """Ray Actor 健康检查接口（供 GroupRestartMonitor 调用）。

        进程整体崩溃时 Ray 侧调用会直接报错，框架据此判死。但进程仍在、
        内部关键后台线程已挂掉（ZmqServer 收发线程、session-job 清理线程）时，
        角色已无法对外服务，必须返回 False 让框架触发重启——否则会出现
        "role 挂掉但不重启"。注意只在线程"本应运行"时才校验，stop() 期间的
        正常关闭不应误判。
        """
        # 尚未 start 完成：还没拉起后台线程，不校验（避免启动窗口误判死）。
        if not self._started:
            return True
        # ZmqServer 的收发线程：这是对外服务的唯一通路，挂掉即不可服务。
        # 仅在 _running 为真（未进入 stop 流程）时校验。
        srv = getattr(self, "http_server", None)
        if srv is not None and getattr(srv, "_running", False):
            for attr in ("_tcp_thread", "_ipc_thread", "_worker_thread"):
                t = getattr(srv, attr, None)
                if t is not None and not t.is_alive():
                    logger.error(
                        "[RoleImpl %s] is_alive=False: ZmqServer thread %s dead",
                        self.name, attr,
                    )
                    return False
        # session-job 清理线程：start() 后若 stop_event 未置位却线程已退出，视为异常。
        cleaner_t = getattr(self, "session_job_cleaner_thread", None)
        cleaner_stop = getattr(self, "session_job_cleaner_stop_event", None)
        if (cleaner_t is not None and cleaner_stop is not None
                and not cleaner_stop.is_set() and not cleaner_t.is_alive()):
            logger.error(
                "[RoleImpl %s] is_alive=False: session_job_cleaner thread dead",
                self.name,
            )
            return False
        return True

    def stop(self) -> None:
        """对称停止：先 ServiceRegistry → MM → ZmqServer。"""
        if not self._started:
            return
        try:
            if self.server_register is not None:
                self.server_register.stop()
        except Exception:
            logger.exception("[RoleImpl %s] server_register.stop failed", self.name)
        try:
            mm_stop = getattr(self.memory_manager, "stop", None)
            if mm_stop is not None:
                mm_stop()
        except Exception:
            logger.exception("[RoleImpl %s] memory_manager.stop failed", self.name)
        try:
            if self.http_server is not None:
                self.http_server.stop()
        except Exception:
            logger.exception("[RoleImpl %s] http_server.stop failed", self.name)
        try:
            self._stop_session_job_cleaner()
        except Exception:
            logger.exception("[RoleImpl %s] session_job_cleaner stop failed", self.name)
        # 停止所有 DynamicBatchingManager 的批处理循环
        try:
            for mgr in self._batching_managers.values():
                mgr.stop()
            self._batching_managers.clear()
        except Exception:
            logger.exception("[RoleImpl %s] batching managers stop failed", self.name)
        # GCScheduler 停止（ActivityTracker / GC 任务清理）
        try:
            if self._gc_scheduler is not None:
                gc_stop = getattr(self._gc_scheduler, "stop", None)
                if gc_stop is not None:
                    gc_stop()
        except Exception:
            logger.exception("[RoleImpl %s] gc_scheduler stop failed", self.name)
        self._started = False

    # ────────── launch_order barrier（从老 RoleImpl 直接搬，单图版）──

    def wait_lower_order_roles_ready(
        self,
        timeout: float = 600.0,
        poll_interval: float = 2.0,
    ) -> None:
        """等所有 launch_order 严格小于本 role 的 role 全就绪。

        与老版语义对齐：直接读 Redis，避免依赖本地缓存。
        """
        if self.mgp is None:
            return
        from omni_flow.control_flow.discovery.register import ServiceRegistry

        all_roles: Set[str] = set()
        launch_orders: Dict[str, int] = {}
        for _parser in self.graph_parsers.values():
            sg = _parser.structured_graph
            all_roles |= set(getattr(sg, "roles", []) or [])
            launch_orders.update(getattr(sg, "role_launch_orders", {}) or {})
        my_order = launch_orders.get(self.name, 0)

        wait_roles = [r for r in all_roles if launch_orders.get(r, 0) < my_order]
        if not wait_roles:
            logger.info(
                "[wait_lower_order_roles_ready] Role '%s' (order=%s): "
                "no lower-order roles to wait for.", self.name, my_order,
            )
            return

        # 期望副本数：Σ_groups(min_group_count × role.resource.replicas)
        expected: Dict[str, int] = {}
        groups = (
            (self.resource_config or {}).get('resources', {}).get('resource_groups', [])
        )
        for group in groups:
            min_group_count = int(group.get('min_group_count', 1))
            if min_group_count == 0:
                continue
            for role_cfg in group.get('roles', []) or []:
                rname = role_cfg.get('name', '')
                if rname not in wait_roles:
                    continue
                resource_spec = role_cfg.get('resource') or {}
                replicas = int(
                    resource_spec.get('replicas', role_cfg.get('replicas', 1))
                )
                expected[rname] = expected.get(rname, 0) + replicas * min_group_count
        for rname in wait_roles:
            expected.setdefault(rname, 1)

        # 临时 ServiceRegistry 仅用于读 Redis（不启心跳）
        probe = ServiceRegistry(
            role_name=self.name,
            ip=self.ip or "0.0.0.0",
            port=self.port or 0,
            dp_size=0,                   # 0 不会被路由到，只读
            node_world_size=self.node_world_size,
            node_rank=self.node_rank,
            redis_host=self._redis_host,
            redis_port=self._redis_port,
            redis_db=self._redis_db,
            redis_password=self._redis_password,
            heartbeat_interval=0.02,
            query_interval=-1,
        )

        logger.info(
            "[wait_lower_order_roles_ready] Role '%s' (order=%s) waiting for: %s",
            self.name, my_order,
            ", ".join(f"{k}(order={launch_orders.get(k,0)})×{v}"
                      for k, v in expected.items()),
        )

        start_ts = time.time()
        try:
            while True:
                not_ready: List[str] = []
                for rname, need in expected.items():
                    instances = probe._load_role_from_redis(rname)
                    actual = len(instances)
                    if actual < need:
                        not_ready.append(f"{rname}({actual}/{need})")
                if not not_ready:
                    logger.info(
                        "[wait_lower_order_roles_ready] Role '%s': all lower-order roles ready.",
                        self.name,
                    )
                    return
                elapsed = time.time() - start_ts
                if elapsed >= timeout:
                    raise TimeoutError(
                        "[wait_lower_order_roles_ready] Timeout "
                        f"({timeout}s) waiting for: " + ", ".join(not_ready)
                    )
                logger.info(
                    "[wait_lower_order_roles_ready] Not ready yet (%.0fs elapsed): %s. "
                    "Retry in %ss...",
                    elapsed, ", ".join(not_ready), poll_interval,
                )
                time.sleep(poll_interval)
        finally:
            try:
                probe.stop()
            except Exception:
                pass

    # ────────── runtime 懒初始化 ──────────────────────────────────────

    def _ensure_runtime(self) -> None:
        if self._activity_tracker is None:
            self._activity_tracker = ActivityTracker()
        if self._gc_scheduler is None:
            self._gc_scheduler = GCScheduler()

    # ────────── 业务侧调用面 ──────────────────────────────────────────

    async def graph_call_with_cancel(
        self,
        name: str,
        session_id: str,
        input_params: Dict[str, Any],
        on_result: Callable[[GraphCallResult], "asyncio.Future[bool]"],
        meta: Optional[Dict] = None,
        user_meta: Optional[Dict] = None,
        timeout: Optional[float] = None,
        transport: Any = None,
        on_cancel: Optional[Callable[[], "asyncio.Future[None]"]] = None,
        cancel_pre_call: bool = True,
    ) -> None:
        """业务侧 entry 入口——接口对齐旧版。

        - ``name``: graph_call 名称（如 "send_request"）
        - ``session_id``: 会话 ID（同 session 多 GC 串行）
        - ``input_params``: 业务 entry 传入字段（如 ``{"input_request": {...}}``）
        - ``on_result(GraphCallResult) → bool``: 每帧回调；返回 False 触发 cancel
        - ``meta`` / ``user_meta``: 透传（v2 暂未使用——旧版日志带它们）
        - ``timeout``: 秒；超时自动 cancel
        - ``transport``: 旧版 web_req.transport 用于断链检测；v2 暂忽略
          （断链检测靠 on_result 写 stream_resp 失败后自己触发 cancel）
        - ``on_cancel``: cancel 时调用一次
        - ``cancel_pre_call``: 新 GC 入场前 cancel 同 session 前序 GC 加速其退出
          （仅加速，不破坏 session 级 FIFO 串行）；对齐老版同名开关

        返回 None；result 流通过 on_result 推送。
        """
        self._ensure_runtime()
        meta = meta or {}
        user_meta = user_meta or {}
        gc_rid = self._gen_rid(name, session_id)

        # transport 选择：start() 后用进程级共享 ZmqTransport；否则单进程 fallback
        if self._shared_transport is not None:
            call_transport: Transport = self._shared_transport
            using_shared = True
        else:
            call_transport = InMemoryTransport()
            using_shared = False

        if self.mgp is None:
            raise RuntimeError(f"[RoleImpl {self.name}] no graph loaded")
        call_gid = self.mgp.gid_for_name(name)
        call_plan = self.mgp.parser_for(call_gid)
        call_source = self.source_nodes.get(call_gid)
        if call_source is None:
            raise RuntimeError(
                f"[RoleImpl {self.name}] no source_node for graph_call "
                f"{name!r} (gid={call_gid!r})"
            )

        # 非本进程节点：经 ServiceRegistry 拉地址，注入到 ZmqTransport
        if using_shared:
            self._resolve_and_register_remote_addrs(session_id)

        cancelled = [False]

        async def _do_cancel():
            cancelled[0] = True
            await self._activity_tracker.cancel_gc(gc_rid)
            if on_cancel is not None:
                try:
                    await on_cancel()
                except Exception:
                    logger.exception("on_cancel raised")

        # 超时 watcher
        timeout_task = None
        if timeout is not None and timeout > 0:
            async def _timeout_watcher():
                try:
                    await asyncio.sleep(timeout)
                    if not cancelled[0]:
                        logger.info(
                            "[RoleImpl %s] graph_call timeout %.1fs → cancel rid=%s",
                            self.name, timeout, gc_rid,
                        )
                        await _do_cancel()
                except asyncio.CancelledError:
                    pass
            timeout_task = asyncio.create_task(_timeout_watcher())

        # 对齐 v1：forward 结束后调用 memory_manager.release_tmp_cache 释放临时缓存。
        # 同进程模式（_StubMemoryManager）不注入（None）。
        _mm = self.memory_manager
        _release_fn = (
            (lambda rid, sess: _mm.release_tmp_cache(rid, sess))
            if using_shared and hasattr(_mm, "release_tmp_cache")
            else None
        )

        logger.debug(
            "[RoleImpl %s] >>> send downstream request: name=%s session_id=%s "
            "gc_rid=%s gid=%s source=%s input_keys=%s input_params=%s",
            self.name, name, session_id, gc_rid, call_gid, call_source,
            list(input_params.keys()), input_params,
        )

        try:
            async for v2_result in _v2_graph_call(
                plan=call_plan,
                transport=call_transport,
                activity_tracker=self._activity_tracker,
                gc_scheduler=self._gc_scheduler,
                forward_fns=self._forward_fns,
                source_node=call_source,
                graph_id=call_gid,
                name=name, session_id=session_id,
                input_params=dict(input_params),
                gc_rid=gc_rid,
                local_role=self.name if using_shared and not self._has_stub_forwards else None,
                release_tmp_cache_fn=_release_fn,
                cancel_pre_call=cancel_pre_call,
            ):
                # v2 result 转 旧形状 GraphCallResult
                old_result = self._convert_result(v2_result, session_id, gc_rid)
                try:
                    keep = await on_result(old_result)
                except asyncio.CancelledError:
                    keep = False
                except Exception:
                    logger.exception("[RoleImpl %s] on_result raised", self.name)
                    keep = False
                if keep is False:
                    if not cancelled[0]:
                        logger.info(
                            "[RoleImpl %s] on_result returned False → cancel rid=%s",
                            self.name, gc_rid,
                        )
                        await _do_cancel()
                    # Stop consuming buffered/in-flight frames immediately.  In
                    # particular, a disconnected HTTP client must not cause the
                    # callback to retry writes against the same closed stream.
                    break
        finally:
            if timeout_task is not None and not timeout_task.done():
                timeout_task.cancel()
                try:
                    await timeout_task
                except asyncio.CancelledError:
                    pass
            # 反注册本 session 的 preload 订阅（幂等；仅 using_shared 时才注册过）。
            if using_shared:
                self._unregister_preload_subscribers(session_id)

    # ────────── helper ──────────────────────────────────────────────

    def _resolve_and_register_remote_addrs(self, session_id: str) -> None:
        """枚举 plan 里所有非本进程节点，按 (role, interface) 调
        ``server_register.get_route_path`` 拉地址并注册到 ZmqTransport。

        - 节点 key 形如 ``role.interface.method`` / ``role.graph_call.method``
        - 同一 (role, interface) 下的多个 method 节点共享同一组下游地址
        - LB 策略：v2 暂用 RoundRobinLoadBalance，count=1（每张图调一次）
        """
        if self.mgp is None or self.server_register is None:
            return
        from omni_flow.control_flow.graph.graph_define import RoundRobinLoadBalance, LoadBalance

        # 收集非本进程节点的 (role, interface) → 节点 list
        role_interface_to_nodes: Dict[Tuple[str, str], List[NodeKey]] = {}
        for node_key in self.mgp.all_nodes:
            parts = node_key.split(".")
            if len(parts) != 3:
                continue
            role, _kind, _method = parts
            if role == self.name:
                continue
            interface = parts[1]  # "interface" 或 "graph_call"
            role_interface_to_nodes.setdefault((role, interface), []).append(node_key)

        if not role_interface_to_nodes:
            return

        # 构造 get_route_path 的查询 map
        query_map: Dict[str, Dict[str, Tuple[LoadBalance, int]]] = {}
        for (role, interface), _nodes in role_interface_to_nodes.items():
            query_map.setdefault(role, {})[interface] = (
                RoundRobinLoadBalance(), 1,
            )

        try:
            route_result = self.server_register.get_route_path(session_id, query_map)
        except Exception:
            logger.exception(
                "[RoleImpl %s] get_route_path failed; downstream frames may drop",
                self.name,
            )
            return

        # 把地址挂到 transport
        # 同时收集下游 role 的服务 addr，稍后批量查其 MM addr 用于 preload 订阅。
        downstream_role_addrs: Dict[str, Tuple[str, int]] = {}
        for (role, interface), nodes in role_interface_to_nodes.items():
            addr_list = route_result.get(role, {}).get(interface, [])
            if not addr_list:
                logger.warning(
                    "[RoleImpl %s] no address for %s.%s (session=%s); "
                    "downstream frames will be dropped",
                    self.name, role, interface, session_id,
                )
                continue
            ip, port, _dp_room, ipc_path = addr_list[0]
            for node_key in nodes:
                self._shared_transport.register_remote_address(
                    node_key, ip, port, ipc_path,
                )
            # 每个下游 role 只需一个 (ip, port) 用于查 MM（同 role 多 interface 共用）。
            downstream_role_addrs.setdefault(role, (ip, port))

        # ── preload 订阅：把**每个下游 role**（其 MM 地址 + 角色名）注册为本 session
        #    kv_cache 的订阅者，令 publisher（如 llm_prefill）发布 kv_cache 时能通知到
        #    该下游 role（如同机 llm decode）去 preload。
        #    同机多角色共用一个 MM，publisher 按 (ip,port,role) 区分自己，故 role 名必填。
        #    幂等：Redis SADD 去重；preload 内部再按 (page,layout) 匹配一次，已存在即跳过。
        self._register_preload_subscribers(session_id, downstream_role_addrs)

    # preload 订阅的参数集：当前图里 llm_prefill 发布、llm decode 需预取的共享参数。
    _PRELOAD_SUB_PARAMS = ("kv_cache", "history_info")

    def _register_preload_subscribers(
        self,
        session_id: str,
        downstream_role_addrs: "Dict[str, Tuple[str, int]]",
    ) -> None:
        """为每个下游 role 注册 preload 订阅（其 MM addr + role 名）。

        订阅集合存于共享 Redis（按 session+param），任何节点的 publisher 都能读到。
        注册用的是**下游 role 自己的 MM 地址**（经 ServiceRegistry.batch_get_mm_info
        由下游 role 的服务 (ip,port) 反查），role 名用于 publisher 按 (ip,port,role)
        排除自己。查不到 MM 端口的下游 role 跳过（如纯 CPU/无 MM 的 role）。

        **只对真实 session 订阅**：startup/warmup 期 ``_resolve_and_register_remote_addrs``
        以 ``session_id=""`` 预解析远端地址（仅为挂 transport 用），此时**不订阅**——
        否则会往 Redis 写一堆 ``gpmm:sess:{param}::subs``（空 session）的孤儿订阅，
        既泄漏又污染（无对应 graph_call 生命周期反注册）。订阅只在 graph_call 期间
        （带真实 session_id）建立、结束时配对反注册。
        """
        if not session_id:
            return
        if not downstream_role_addrs or self.server_register is None:
            return
        if getattr(self, "memory_manager", None) is None:
            return
        try:
            addr_list = list(downstream_role_addrs.values())
            mm_info = self.server_register.batch_get_mm_info(addr_list)
        except Exception:
            logger.exception(
                "[RoleImpl %s] batch_get_mm_info failed; skip preload subscribe", self.name
            )
            return

        subscribed = getattr(self, "_preload_subscribed", None)
        if subscribed is None:
            subscribed = self._preload_subscribed = {}
        for role_name, (rip, rport) in downstream_role_addrs.items():
            mm_port, mm_ipc = mm_info.get((rip, rport), (None, None))
            if not mm_port:
                # 下游 role 未绑定 MM（无共享 KV 池）→ 无从 preload，跳过。
                continue
            for param_name in self._PRELOAD_SUB_PARAMS:
                try:
                    self.memory_manager.add_session_subscriber(
                        param_name=param_name,
                        session_id=session_id,
                        ip=rip,
                        port=int(mm_port),
                        ipc_path=mm_ipc,
                        role=role_name,
                    )
                    # 记录已订阅 (param, role, mm_addr) 供 graph_call 结束时反注册。
                    subscribed.setdefault(session_id, set()).add(
                        (param_name, role_name, rip, int(mm_port), mm_ipc)
                    )
                except Exception:
                    logger.exception(
                        "[RoleImpl %s] add_session_subscriber failed role=%s param=%s",
                        self.name, role_name, param_name,
                    )
            logger.info(
                "[RoleImpl %s] preload subscribe %s session=%s "
                "downstream_role=%s mm=%s:%s",
                self.name, list(self._PRELOAD_SUB_PARAMS), session_id,
                role_name, rip, mm_port,
            )

    def _unregister_preload_subscribers(self, session_id: str) -> None:
        """graph_call 结束/异常时反注册本 session 的 preload 订阅（幂等）。"""
        subscribed = getattr(self, "_preload_subscribed", None)
        if not subscribed:
            return
        entries = subscribed.pop(session_id, None)
        if not entries or getattr(self, "memory_manager", None) is None:
            return
        for param_name, role_name, rip, mm_port, mm_ipc in entries:
            try:
                self.memory_manager.remove_session_subscriber(
                    param_name=param_name,
                    session_id=session_id,
                    ip=rip,
                    port=mm_port,
                    ipc_path=mm_ipc,
                    role=role_name,
                )
            except Exception:
                logger.exception(
                    "[RoleImpl %s] remove_session_subscriber failed role=%s param=%s",
                    self.name, role_name, param_name,
                )

    @staticmethod
    def _convert_result(
        v2_result: _V2GraphCallResult,
        session_id: str,
        gc_rid: str,
    ) -> GraphCallResult:
        """把 v2 内部 GraphCallResult（kind=wait/finish/error）转成旧形状
        GraphCallResult（success / wait_outputs_or / finish_flags_or / error）。

        旧约定：wait_outputs_or 路径数据进 ``wait_outputs_or`` 字段；
                finish_flags_or 路径数据进 ``finish_flags_or`` 字段；
                error 进 ``error`` 字符串字段，success=False。
        """
        if v2_result.kind == "wait":
            return GraphCallResult(
                success=True, session_id=session_id, rid=gc_rid,
                wait_outputs_or=dict(v2_result.data),
                finish_flags_or={},
                resource_free_fn=v2_result.resource_free_fn,
            )
        if v2_result.kind == "finish":
            return GraphCallResult(
                success=True, session_id=session_id, rid=gc_rid,
                wait_outputs_or={},
                finish_flags_or=dict(v2_result.data),
                resource_free_fn=v2_result.resource_free_fn,
            )
        # kind == "error"
        err_msg = v2_result.data.get("error_msg") or v2_result.data.get("traceback") or "unknown"
        return GraphCallResult(
            success=False, session_id=session_id, rid=gc_rid,
            wait_outputs_or={}, finish_flags_or={},
            error=str(err_msg),
            resource_free_fn=v2_result.resource_free_fn,
        )

    @staticmethod
    def _gen_rid(name: str, session_id: str) -> str:
        return f"{name}_{session_id}_{uuid.uuid4().hex[:10]}"

    @staticmethod
    def all_to_list(obj: Any) -> Any:
        """递归把 torch.Tensor / TensorMeta 转成 Python list（让 dict 可被 JSON 序列化）。

        TensorMeta 处理规则：
          - is_tensor=False：value 就是原始 Python 值，直接返回（递归处理）
          - is_tensor=True：value=None，真实数据在显存，返回 None（业务侧自行处理 DMA）
        """
        try:
            import torch
        except ImportError:
            torch = None
        # TensorMeta 优先处理（避免被 dict/list 分支误拦）
        if isinstance(obj, TensorMeta):
            if not obj.is_tensor:
                # 标量/字符串等非 tensor 值，递归处理 value（value 本身可能是 list）
                return RoleImpl.all_to_list(obj.value)
            else:
                # 真实 tensor：value=None，返回 None（不可直接序列化）
                return None
        if isinstance(obj, dict):
            return {k: RoleImpl.all_to_list(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [RoleImpl.all_to_list(v) for v in obj]
        if torch is not None and isinstance(obj, torch.Tensor):
            try:
                return obj.tolist()
            except Exception:
                return str(obj)
        return obj
