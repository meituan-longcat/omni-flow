
"""
图解析模块：根据图定义生成执行计划, 并结构化存储便于后续调用
"""

from typing import Dict, List, Set, Tuple, Optional, Any, Union
import omni_flow.control_flow.graph.graph_define as graph_define
from omni_flow.control_flow.graph.graph_define import (
    Role, GlobalParameters, Placeholder, BatchingStrategy,
    LoadBalance, RoundRobinLoadBalance, BroadcastLoadBalance,
    KeyedLoadBalance, SessionLoadBalance,
    RoleRef, GlobalParametersRef,
    InputAttribute,
    Graph as _DslGraph,
)

import sys
import os
import importlib.util
import inspect
import ast
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field, asdict
from collections import defaultdict


def _unwrap_input_attribute(value: Any) -> Tuple[Any, str]:
    if isinstance(value, InputAttribute):
        return value.value, value.device
    return value, "cpu"


# ============================================================================
# 旧拓扑分析（analyze_downstream）用的数据结构。
#
# 运行期已由 static_plan.py 取代；这些 dataclass 仅供 graph_parser 自身的
# analyze_downstream / check_sequence_depency 等旧拓扑方法使用（不进 runtime）。
# 原先定义在已删除的 dependence/dependence_manager.py，搬到此处以解除对该模块的依赖。
# ============================================================================

@dataclass
class DownstreamTarget:
    """一次要发给某个直接下游的目标描述（用完即弃，无身份）。

    由 analyze_downstream 为每个候选下游新造；input_keys 控制发哪些字段，
    diamond_partial_match 控制是否走菱形局部匹配，or_group 用于 per-frame 分桶。
    """
    role: str
    interface: str
    is_graph_call: bool = False
    ip: str = None
    port: int = None
    dp_idx: int = None
    ipc_path: Optional[str] = None
    input_keys: list = field(default_factory=list)
    diamond_partial_match: bool = False
    or_group: str = ""

    def gen_key(self) -> str:
        return f"{self.role}.{self.interface}"


@dataclass
class DependencyTargetInfo:
    """菱形汇聚点/父依赖条目（有身份，靠 gen_key 共享 expend_path_list 引用）。"""
    role: str
    interface: str
    is_graph_call: bool = False
    ip: str = None
    port: int = None
    dp_idx: int = None
    ipc_path: Optional[str] = None
    root_path: str = None
    parent_path: str = None
    expend_path_list: list = field(default_factory=list)
    path_owner: Optional[str] = None
    expected_ctrl_count: int = 0

    def gen_key(self) -> str:
        return f"{self.role}.{self.interface}"


@dataclass
class Dependency:
    """依赖项, 表示一个输入或输出的依赖关系"""
    source: str  # 来源, 如 "entry.graph_call.send_request" 或 "context_manager.interface.preprocess"
    source_output: Optional[str] = None  # 来源输出变量名, 如 "text"
    local_name: Optional[str] = None  # 本地变量名
    device: str = "cpu"  # 该次消费边的目标驻留位置：cpu/accelerator


@dataclass
class DownstreamPlan:
    """analyze_downstream 的返回单元 —— 一个直接下游 target 的完整 reach 信息。

    消除旧 4-tuple 返回里的两级 idx 跳板:
      - 旧: diamond_target_idxs_list[i] + diamond_reach_targets → 要两次查表
      - 新: plan.diamond_reaches 直接是 DependencyTargetInfo 的引用列表

    类型区分:
      - target: DownstreamTarget —— 这一次要投递给谁、发哪些字段（用完即弃）。
      - diamond_reaches / inheritance_reaches: DependencyTargetInfo —— 汇聚点/父依赖
        条目（有身份,靠 gen_key 在节点间共享 expend_path_list 引用）。

    注意 diamond_reaches / inheritance_reaches 里的 DependencyTargetInfo 是**引用共享**
    的(和 analyze_downstream 第二个返回值 diamond_reach_targets 是同一批对象),
    调用方对汇聚点做 root_path 继承替换时依赖这种共享。
    """
    target: DownstreamTarget
    diamond_reaches: List[DependencyTargetInfo] = field(default_factory=list)
    inheritance_reaches: List[DependencyTargetInfo] = field(default_factory=list)


@dataclass
class GlobalParameterInfo:
    """全局参数信息"""
    name: str  # 参数变量名
    params: GlobalParameters  # GlobalParameters 对象


@dataclass
class BatchingStrategyInfo:
    """批处理策略信息"""
    name: str  # 策略名称
    details: Dict[str, Any] = field(default_factory=dict)  # 策略详情


@dataclass
class LoadBalanceInfo:
    """负载均衡信息"""
    name: str  # 策略类型名称
    details: Dict[str, Any] = field(default_factory=dict)  # 策略详情


def _lb_info_needs_seq_ordering(lb: Optional["LoadBalanceInfo"]) -> bool:
    """``LoadBalanceInfo`` 是否表示「需要序列保序」的策略。

    统一判据 = ``details["keep_sequential_order"]``。所有策略都派生自
    ``graph_define.LoadBalance``，解析期 ``details`` 即 ``asdict(策略实例)``，
    恒含该字段。``SessionLoadBalance``（KeyedLoadBalance 保序特例）为 True。
    """
    if lb is None:
        return False
    details = lb.details if isinstance(lb.details, dict) else {}
    return bool(details.get("keep_sequential_order", False))


def _lb_info_to_instance(lb: Optional["LoadBalanceInfo"]) -> "LoadBalance":
    """把解析期 ``LoadBalanceInfo`` 还原成 ``graph_define.LoadBalance`` 实例。

    按 ``lb.name``（= 策略类名）选派生类；Keyed/Session 用 ``details`` 里的
    字段重建，其余无参策略直接实例化。未设置或未知策略默认轮询。
    """
    if lb is None:
        return RoundRobinLoadBalance()
    details = lb.details if isinstance(lb.details, dict) else {}
    name = lb.name
    if name == "BroadcastLoadBalance":
        return BroadcastLoadBalance()
    if name in ("KeyedLoadBalance", "SessionLoadBalance"):
        kwargs = {}
        if "route_key" in details:
            kwargs["route_key"] = details["route_key"]
        if "keep_sequential_order" in details:
            kwargs["keep_sequential_order"] = bool(details["keep_sequential_order"])
        cls = SessionLoadBalance if name == "SessionLoadBalance" else KeyedLoadBalance
        return cls(**kwargs)
    return RoundRobinLoadBalance()


@dataclass
class InterfaceNode:
    """接口节点, 表示一个 Role 的方法调用"""
    role: str  # 角色名, 如 "context_manager"
    interface_name: str  # 接口名, 如 "preprocess"
    inputs_or: List[List[Dependency]] = field(default_factory=list)  # 输入依赖组
    outputs: Dict[int, Tuple[str, List[str]]] = field(default_factory=dict)  # 输出: {index: (变量名, [消费者列表])}
    global_parameters: List[GlobalParameterInfo] = field(default_factory=list)  # 全局参数
    batching_strategy: Optional[BatchingStrategyInfo] = None  # 批处理策略
    load_balance: Optional[LoadBalanceInfo] = None  # 负载均衡配置
    diamond_sources: List[Dict[str, Any]] = field(default_factory=list)  # 导致下游菱形依赖的输出组合
    input_name_map: Dict[str, str] = field(default_factory=dict)   # 调用 forward 前重命名 input_params 的 key
    output_name_map: Dict[str, str] = field(default_factory=dict)  # forward 返回后重命名输出 key
    name_map_pairs: List[str] = field(default_factory=list)        # 条件式配对 rename，见 graph_define._interface
    # activate_by_count: value 是 int、Dependency，或二者列表（列表项求和）。
    # 仅 token-path 桶判据（数量触发）使用，不参与 dep 拓扑。见 graph_define._interface。
    activate_by_count: Dict[str, Any] = field(default_factory=dict)
    passthrough_keys: Dict[str, Dict] = field(default_factory=dict)  # {key(post-input_name_map): {return_none_if_missing: bool}}
    config: Dict[str, Any] = field(default_factory=dict)  # 图定义期静态绑定的 config，运行期经 RequestMeta.config_from_graph 注入

    @property
    def full_name(self) -> str:
        """返回完整的接口名"""
        return f"{self.role}.interface.{self.interface_name}"
   
    @classmethod
    def gen_full_name(cls, role: str, interface_name: str) -> str:
        return f"{role}.interface.{interface_name}"

@dataclass
class GraphCallNode:
    """Graph Call 节点, 表示一个 _graph_call 调用"""
    role: str  # 角色名, 如 "entry"
    call_name: str  # 调用名称, 如 "send_request"
    inputs_or: List[List[Dependency]] = field(default_factory=list)  # 输入依赖组
    wait_outputs_or: List[List[Dependency]] = field(default_factory=list)  # 等待输出组
    finish_flags_or: List[List[Dependency]] = field(default_factory=list)  # 完成标志组
    outputs: Dict[int, Tuple[str, List[str]]] = field(default_factory=dict)  # 输出: {index: (变量名, [消费者列表])}，与 InterfaceNode 对齐
    diamond_sources: List[Dict[str, Any]] = field(default_factory=list)  # 导致下游菱形依赖的输出组合
    input_name_map: Dict[str, str] = field(default_factory=dict)         # 发出请求前重命名 input_params 的 key
    wait_output_name_map: Dict[str, str] = field(default_factory=dict)   # 收到 wait_outputs 回调后重命名 key
    finish_flag_name_map: Dict[str, str] = field(default_factory=dict)   # 收到 finish_flags 回调后重命名 key
    # activate_by_count: 同 InterfaceNode；GraphCallNode 的 inputs_or 汇聚也可走数量判据。
    # {trigger_field: 静态 int 或 Dependency(动态)}，详见 InterfaceNode.activate_by_count。
    activate_by_count: Dict[str, Any] = field(default_factory=dict)

    @property
    def full_name(self) -> str:
        """返回完整的调用名"""
        return f"{self.role}.graph_call.{self.call_name}"


@dataclass
class Graph:
    """
    图结构, 包含所有接口节点和 graph call 节点
    用于后续执行和调用
    """
    roles: List[str]  # 所有角色名列表
    interface_nodes: Dict[str, InterfaceNode] = field(default_factory=dict)  # 按完整名索引的接口节点
    graph_call_nodes: Dict[str, GraphCallNode] = field(default_factory=dict)  # 按完整名索引的 graph call 节点
    all_nodes: List[Union[InterfaceNode, GraphCallNode]] = field(default_factory=list)  # 按执行顺序存储的所有节点
    global_parameters: List[GlobalParameterInfo] = field(default_factory=list)  # 图级别的全局参数
    role_launch_orders: Dict[str, int] = field(default_factory=dict)  # 角色名 -> launch_order 映射，默认所有角色为 0
    role_needs_kv_pool_barrier: Dict[str, bool] = field(default_factory=dict)  # 角色名 -> 是否参与 KV-pool 同步屏障
    ref_role_names: Set[str] = field(default_factory=set)  # 本图以 RoleRef 形式声明的角色名集合（定义在其他图）
    ref_global_parameter_names: Set[str] = field(default_factory=set)  # 本图以 GlobalParametersRef 形式声明的 GP 名集合

@dataclass
class OutputProxy:
    producer_role: Any
    producer_method: str
    output_index: int
    call_id: str
    
    def wait(self, *args, **kwargs):
        return OutputProxy(self.producer_role, f"{self.producer_method}.wait", 0, self.call_id + "_wait")

    def attr(self, *, device: str) -> InputAttribute:
        return InputAttribute(self, device=device)

    def __getattr__(self, name):
        def wrapper(*args, **kwargs):
            # Record this call on the producer role for tracing
            call_id = f"{self.call_id}.{name}"
            call_info = {
                "method": f"{self.producer_method}.{name}",
                "args": args,
                "kwargs": kwargs,
                "output_num": 1,
                "call_id": call_id
            }
            if hasattr(self.producer_role, '_calls'):
                self.producer_role._calls.append(call_info)
            
            return OutputProxy(self.producer_role, f"{self.producer_method}.{name}", 0, call_id)
        return wrapper

@dataclass
class RecorderRole:
    cls: Any = None
    name: str = ""
    launch_order: int = 0  # 与 graph_define.Role.launch_order 对齐，供 _build_graph 读取
    needs_kv_pool_barrier: bool = False  # 与 graph_define.Role.needs_kv_pool_barrier 对齐
    is_ref: bool = False  # True 表示该 role 是 RoleRef，定义来自其他图
    _calls: List[Dict] = field(default_factory=list)

    def __post_init__(self):
        self._calls = []

    def _get_expected_output_num(self):
        """
        通过 AST 解析调用方源码，找到本次调用所在的赋值语句，
        统计左侧解包的变量数（如 a, b, c = role.method(...) 返回 3）。
        相比字节码探测（f_lasti + UNPACK_SEQUENCE），AST 方式与 Python
        版本无关，也不受 torch/JIT 等库影响。
        """
        try:
            frame = inspect.currentframe().f_back.f_back
            if not frame:
                return 1

            filename = frame.f_code.co_filename
            lineno = frame.f_lineno

            if not os.path.exists(filename):
                return 1

            with open(filename, 'r', encoding='utf-8') as f:
                source = f.read()

            tree = ast.parse(source)

            # 找到包含本次调用的赋值语句（Assign 或 AnnAssign）
            # 调用可能跨多行，lineno 是调用结束行（最后一行），所以用 end_lineno 匹配
            for node in ast.walk(tree):
                if not isinstance(node, ast.Assign):
                    continue
                # 找到值部分包含本行的 Assign 节点
                value = node.value
                call_lineno = getattr(value, 'end_lineno', getattr(value, 'lineno', None))
                call_start = getattr(value, 'lineno', None)
                if call_lineno is None or call_start is None:
                    continue
                if not (call_start <= lineno <= call_lineno):
                    continue
                # 左侧是 Tuple 解包：a, b, c = ...
                if len(node.targets) == 1 and isinstance(node.targets[0], ast.Tuple):
                    return len(node.targets[0].elts)
                # 左侧是单变量：a = ...
                return 1

            return 1
        except Exception:
            return 1

    def _get_call_arg_names(self, frame):
        try:
            filename = frame.f_code.co_filename
            lineno = frame.f_lineno
            
            # Read file
            if not os.path.exists(filename):
                return {}
                
            with open(filename, 'r', encoding='utf-8') as f:
                source = f.read()
            
            tree = ast.parse(source)
            
            # Find the call node at lineno
            target_node = None
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    # Check line number. AST line numbers are 1-based.
                    # The call might span multiple lines. node.lineno is the start.
                    # The frame.f_lineno is usually the line where the call ends or starts?
                    # Python's f_lineno points to the line being executed. For a multi-line call, it might be the last line?
                    # Actually, for a call, it's usually the start.
                    
                    # Let's try to match loosely or find the closest call.
                    if hasattr(node, 'lineno') and node.lineno == lineno:
                        target_node = node
                        break
                    # Handle multi-line: if lineno is within the node's range
                    if hasattr(node, 'end_lineno') and node.lineno <= lineno <= node.end_lineno:
                        target_node = node
                        break
            
            if not target_node:
                return {}
            
            # Extract argument names
            arg_names = {}
            
            # Keyword args
            for keyword in target_node.keywords:
                arg_value = keyword.value
                if isinstance(arg_value, ast.Name):
                    arg_names[keyword.arg] = arg_value.id
                elif isinstance(arg_value, ast.List):
                    # Check if it's a list of lists (e.g. inputs_or=[[a], [b]])
                    if arg_value.elts and all(isinstance(e, ast.List) for e in arg_value.elts):
                         groups = []
                         for group in arg_value.elts:
                             group_names = []
                             for elt in group.elts:
                                 if isinstance(elt, ast.Name):
                                     group_names.append(elt.id)
                                 else:
                                     group_names.append(None)
                             groups.append(group_names)
                         arg_names[keyword.arg] = groups
                    else:
                        # Handle list of variables: inputs=[a, b]
                        names = []
                        for elt in arg_value.elts:
                            if isinstance(elt, ast.Name):
                                names.append(elt.id)
                            else:
                                names.append(None)
                        arg_names[keyword.arg] = names
                elif isinstance(arg_value, ast.Dict):
                    # Handle dict args: activate_by_count={"emb": vit_count, "x": 2}
                    # → {"emb": "vit_count", "x": None}（值是变量名 / 常量则 None）。
                    dict_names = {}
                    for k_node, v_node in zip(arg_value.keys, arg_value.values):
                        if isinstance(k_node, ast.Constant):
                            key = k_node.value
                        else:
                            continue
                        if isinstance(v_node, ast.Name):
                            dict_names[key] = v_node.id
                        elif isinstance(v_node, (ast.List, ast.Tuple)):
                            dict_names[key] = [
                                item.id if isinstance(item, ast.Name) else None
                                for item in v_node.elts
                            ]
                        else:
                            dict_names[key] = None
                    arg_names[keyword.arg] = dict_names

            return arg_names
            
        except Exception:
            return {}

    def __getattr__(self, name):
        def wrapper(*args, **kwargs):
            output_num = kwargs.pop('output_num', None)
            if output_num is None:
                output_num = self._get_expected_output_num()
            
            # Capture argument names from source code
            frame = inspect.currentframe().f_back
            arg_names = self._get_call_arg_names(frame)
            
            call_id = f"{id(self)}_{len(self._calls)}"
            call_info = {
                "method": name,
                "args": args,
                "kwargs": kwargs,
                "output_num": output_num,
                "call_id": call_id,
                "arg_names": arg_names
            }
            self._calls.append(call_info)
            
            if output_num == 1:
                return OutputProxy(self, name, 0, call_id)
            else:
                return tuple(OutputProxy(self, name, i, call_id) for i in range(output_num))
        return wrapper
    
    def _send(self, *args, **kwargs):
         return self.__getattr__("_send")(*args, **kwargs)
    
    def _graph_call(self, *args, **kwargs):
         return self.__getattr__("_graph_call")(*args, **kwargs)


@dataclass
class RecorderRoleRef(RecorderRole):
    """patch 期替换 ``graph_define.RoleRef``。行为完全继承自 RecorderRole，
    仅 ``is_ref=True``。多图组装时按 name 解析回定义图的实例。"""
    is_ref: bool = True


def _auto_assemble_graph(module) -> "_DslGraph":
    """从模块作用域自动收集 Role / GlobalParameters，组装成 ``Graph``。

    用于 graph 文件未显式定义 ``graph = Graph(...)`` 的场景：
      * 扫描所有顶层变量；
      * ``RecorderRole`` 实例自动入 roles；
      * ``GlobalParameters`` 实例 name 缺省时按变量名回填，自动入
        global_parameters；
      * 同 (id) 实例去重，保留首次声明顺序。

    单文件脚手架可省去末尾 ``graph = Graph(...)``；多图 join 时由 driver
    端按图分别 parse 后再合并。
    """
    seen_roles: set = set()
    roles: List[Role] = []
    seen_gps: set = set()
    gps: List[GlobalParameters] = []

    for var_name, val in vars(module).items():
        # 跳过下划线开头的私有 / dunder
        if var_name.startswith("_"):
            continue
        if isinstance(val, RecorderRole):
            if id(val) in seen_roles:
                continue
            seen_roles.add(id(val))
            roles.append(val)
            continue
        # 兼容 GlobalParameters 单元素 tuple（trailing comma 写法）
        gp_obj = None
        if isinstance(val, GlobalParameters):
            gp_obj = val
        elif isinstance(val, tuple) and len(val) == 1 and isinstance(val[0], GlobalParameters):
            gp_obj = val[0]
        if gp_obj is None:
            continue
        if id(gp_obj) in seen_gps:
            continue
        seen_gps.add(id(gp_obj))
        if not getattr(gp_obj, 'name', None):
            gp_obj.name = var_name
        gps.append(gp_obj)

    return _DslGraph(roles=roles, global_parameters=gps)


def _backfill_global_parameter_names(module):
    """为模块顶层 ``GlobalParameters`` 实例按变量名回填 ``name``。

    显式 ``graph = Graph(...)`` 场景下也调用，用户可省略 ``name=``。
    """
    for var_name, val in vars(module).items():
        if var_name.startswith("_"):
            continue
        gp_obj = None
        if isinstance(val, GlobalParameters):
            gp_obj = val
        elif isinstance(val, tuple) and len(val) == 1 and isinstance(val[0], GlobalParameters):
            gp_obj = val[0]
        if gp_obj is None:
            continue
        if not getattr(gp_obj, 'name', None):
            gp_obj.name = var_name


_GRAPH_IMPORT_LOCK = threading.RLock()


@contextmanager
def _canonical_dsl_import_alias():
    """Bind graph-file DSL imports to this package's canonical DSL module."""
    canonical_name = ".".join(("omni_flow", "control_flow", "graph", "graph_define"))
    sentinel = object()
    previous = sys.modules.get(canonical_name, sentinel)
    sys.modules[canonical_name] = graph_define
    try:
        yield
    finally:
        if previous is sentinel:
            sys.modules.pop(canonical_name, None)
        else:
            sys.modules[canonical_name] = previous


def _local_module_names(module_dir: str) -> Set[str]:
    """返回 graph 同目录下可能被绝对 import 的顶层模块名。"""
    names: Set[str] = set()
    try:
        entries = os.scandir(module_dir)
    except OSError:
        return names
    with entries:
        for entry in entries:
            if entry.is_file() and entry.name.endswith(".py"):
                names.add(entry.name[:-3])
            elif entry.is_dir() and os.path.isfile(os.path.join(entry.path, "__init__.py")):
                names.add(entry.name)
    return names


def load_graph_module(file_path):
    """隔离加载 graph 模块及其同目录依赖，避免多图之间污染 ``sys.modules``。"""
    file_path = os.path.abspath(file_path)
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    module_dir = os.path.dirname(file_path)
    module_name = os.path.splitext(os.path.basename(file_path))[0]
    local_names = _local_module_names(module_dir)
    local_names.add(module_name)

    # sys.path / sys.modules 都是进程级状态；串行化整个临时替换窗口。
    with _GRAPH_IMPORT_LOCK:
        shadowed = {
            name: module
            for name, module in list(sys.modules.items())
            if any(name == local or name.startswith(f"{local}.") for local in local_names)
        }
        for name in shadowed:
            sys.modules.pop(name, None)

        path_added = module_dir not in sys.path
        if path_added:
            sys.path.insert(0, module_dir)

        try:
            spec = importlib.util.spec_from_file_location(module_name, file_path)
            if spec is None or spec.loader is None:
                raise ImportError(f"Could not load module from {file_path}")

            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
            return module
        finally:
            # graph 模块已经持有其依赖对象；清掉本次临时导入，下一张图才能从
            # 自己的目录解析同名 helper/package。随后恢复调用前的模块环境。
            for name in list(sys.modules):
                if any(name == local or name.startswith(f"{local}.") for local in local_names):
                    sys.modules.pop(name, None)
            sys.modules.update(shadowed)
            if path_added:
                try:
                    sys.path.remove(module_dir)
                except ValueError:
                    pass


def extract_role_flags(graph_path: str) -> Dict[str, Dict[str, Any]]:
    """从 graph 文件中轻量提取每个 role 的 dataclass 字段，供 driver 端使用。

    与 ``GraphParser`` 类似，import graph 模块前先把 ``graph_define.Role`` 替换
    为 ``RecorderRole``，import 完成后立刻恢复。这样：

      * graph 文件里的 DSL 调用（``llm.forward(...)`` 这类对 Role 实例的方法
        调用）不会因为 ``AttributeError`` 中断 import；``RecorderRole.__getattr__``
        会返回一个 ``OutputProxy`` 假装记录调用。
      * 仍然不构造 ``GraphParser``，避免在 driver 端跑全套图解析（生成执行
        计划、_build_graph 等），减少副作用。

    替换是进程级 monkey-patch，``try/finally`` 严格恢复，对后续在 actor 进程
    跑的 ``GraphParser`` 没有污染（actor 进程独立 import）。

    返回结构::

        {
            'role_name': {
                'launch_order':           int,
                'needs_kv_pool_barrier':  bool,
                # 未来其它 role 级标记字段
            },
            ...
        }

    role 在 graph 中可能是匿名实例（无 ``name`` 属性），此时使用变量名
    （由 ``_assign_role_names`` 同样的回填规则）作为 key。本函数采用轻量
    回填：扫描 graph 模块顶层属性，找到 isinstance(Role/RecorderRole) 的对象并取其变量名。
    """
    # Patch graph_define.Role / RoleRef → RecorderRole(Ref)，让 DSL 风格
    # graph.py 能 import；Ref 图也要 patch，否则 ``decoder.encode(...)`` 在
    # 真 RoleRef 上会 AttributeError。
    _original_role_cls = graph_define.Role
    _original_role_ref_cls = graph_define.RoleRef
    graph_define.Role = RecorderRole
    graph_define.RoleRef = RecorderRoleRef
    try:
        with _canonical_dsl_import_alias():
            module = load_graph_module(graph_path)
        if hasattr(module, 'graph'):
            graph = module.graph
        else:
            # 模块未显式定义 graph，自动从模块作用域组装
            graph = _auto_assemble_graph(module)

        # 模块顶层变量 → Role 实例 的反查表（取变量名）。
        # 此时 graph_define.Role 仍指向 RecorderRole，isinstance 命中替换后的类。
        role_names_by_id: Dict[int, str] = {}
        for var_name, var_val in vars(module).items():
            if isinstance(var_val, RecorderRole):
                role_names_by_id.setdefault(id(var_val), var_name)

        # Keep the graph resource identity in addition to the functional
        # ``equivalent`` capability.  KV load barriers synchronize every
        # colocated allocator, while page-count negotiation must only count
        # actors addressing the same physical GlobalParameters resource.
        gp_names_by_id: Dict[int, str] = {}
        for var_name, var_val in vars(module).items():
            if isinstance(var_val, graph_define.GlobalParameters):
                gp_names_by_id.setdefault(id(var_val), var_name)

        flags: Dict[str, Dict[str, Any]] = {}
        for role in getattr(graph, 'roles', []):
            # Ref 不携带定义信息，跳过；定义图会负责回填同名 role 的 flags。
            if getattr(role, 'is_ref', False):
                continue
            rname = getattr(role, 'name', None) or role_names_by_id.get(id(role))
            if not rname:
                continue
            kv_pool_resources: Set[str] = set()
            for call in getattr(role, "_calls", ()):
                for raw_param in (
                    call.get("kwargs", {}).get("global_parameters", ()) or ()
                ):
                    param = (
                        raw_param[0]
                        if isinstance(raw_param, tuple) and len(raw_param) == 1
                        else raw_param
                    )
                    resource_name = (
                        getattr(param, "name", None)
                        or gp_names_by_id.get(id(param))
                    )
                    equivalent = getattr(param, "equivalent", None) or resource_name
                    if equivalent == "kv_cache" and resource_name:
                        kv_pool_resources.add(str(resource_name))
            flags[rname] = {
                'launch_order': int(getattr(role, 'launch_order', 0) or 0),
                'needs_kv_pool_barrier': bool(getattr(role, 'needs_kv_pool_barrier', False)),
                'kv_pool_resources': tuple(sorted(kv_pool_resources)),
            }
        return flags
    finally:
        graph_define.Role = _original_role_cls
        graph_define.RoleRef = _original_role_ref_cls


def extract_role_flags_multi(graph_paths) -> Dict[str, Dict[str, Any]]:
    """多图版 extract_role_flags：依次扫每张图后合并。

    入参 graph_paths 为 ``str | List[str]``。
    合并规则：同名 role 的 launch_order / needs_kv_pool_barrier 必须一致，
    否则抛 ValueError —— 跨图角色定义不一致是配置错误。
    """
    if isinstance(graph_paths, (list, tuple)):
        paths = [p for p in graph_paths if p]
    else:
        paths = [graph_paths]
    if not paths:
        return {}
    if len(paths) == 1:
        return extract_role_flags(paths[0])

    merged: Dict[str, Dict[str, Any]] = {}
    for path in paths:
        flags = extract_role_flags(path)
        for rname, finfo in flags.items():
            if rname in merged:
                if (
                    merged[rname].get('launch_order') != finfo.get('launch_order')
                    or merged[rname].get('needs_kv_pool_barrier') != finfo.get('needs_kv_pool_barrier')
                ):
                    raise ValueError(
                        f"[multi-graph] role '{rname}' flags mismatch across graphs: "
                        f"existing={merged[rname]} new={finfo} (path={path})"
                    )
                merged_resources = set(merged[rname].get('kv_pool_resources', ()))
                merged_resources.update(finfo.get('kv_pool_resources', ()))
                merged[rname]['kv_pool_resources'] = tuple(sorted(merged_resources))
            else:
                merged[rname] = dict(finfo)
    return merged


def derive_graph_id(parser: "GraphParser", path: str) -> str:
    """从已解析的 ``GraphParser`` 派生 gid（多图路由唯一键）。

    取图中首个 graph_call name；缺失时退到 path basename（去 ``.py``）。
    多图入参不需要用户给图命名 —— graph_call name 跨图唯一已经是
    用户的语义需求，所以这里直接复用。
    """
    for node in parser.structured_graph.all_nodes:
        parts = node.full_name.split(".")
        if len(parts) >= 3 and parts[1] == "graph_call":
            return parts[2]
    base = os.path.basename(path or "graph")
    if base.endswith(".py"):
        base = base[:-3]
    return base or "graph"


def build_name_to_gid(graph_parsers: Dict[str, "GraphParser"]) -> Dict[str, str]:
    """从 ``{gid: GraphParser}`` 构建 ``graph_call name → gid`` 反查表。

    前提：``validate_graph_parsers`` 已校验 graph_call name 跨图唯一。"""
    m: Dict[str, str] = {}
    for gid, parser in graph_parsers.items():
        for node in parser.structured_graph.all_nodes:
            parts = node.full_name.split(".")
            if len(parts) >= 3 and parts[1] == "graph_call":
                m[parts[2]] = gid
    return m


def _collect_defined_gp_names(structured_graph) -> Set[str]:
    return {
        gi.name for gi in getattr(structured_graph, "global_parameters", [])
        if not getattr(getattr(gi, 'params', None), 'is_ref', False)
        and getattr(gi, 'name', None)
    }


def validate_graph_parsers(graph_parsers: Dict[str, "GraphParser"]) -> None:
    """跨图启动期一致性校验（启动期不可恢复错误一律 ValueError）：

    1. graph_call name 跨图唯一
    2. role.interface 名跨图允许共用 —— 同 (role, interface) 在多图出现时
       视为指向同一 backend handler（节点路由按 ``<role>.interface.<name>``
       去重）。多图典型用法（一个 LLM Role 在 understand 与 generate 图都
       被 ``parse_request`` 调用）依赖这条；强制唯一会让 multi-graph 几乎
       没法用。
    3. role launch_order / needs_kv_pool_barrier 跨图一致
    4. 同名 ``Role`` 跨图唯一定义：同一 name 只能在一张图里被声明为
       ``Role(...)``，其他图必须使用 ``RoleRef()``
    5. 同名 ``GlobalParameters`` 跨图唯一定义（同上，``GlobalParametersRef``）
    6. 每个 Ref 必须在某张图里有同名定义

    单图也会做 (6) 的自洽校验，防呆。
    """
    if len(graph_parsers) <= 1:
        for gid, parser in graph_parsers.items():
            sg = parser.structured_graph
            defined_roles = set(getattr(sg, "role_launch_orders", {}).keys())
            missing_roles = sorted(
                n for n in getattr(sg, "ref_role_names", set())
                if n not in defined_roles
            )
            defined_gp_names = _collect_defined_gp_names(sg)
            missing_gps = sorted(
                n for n in getattr(sg, "ref_global_parameter_names", set())
                if n not in defined_gp_names
            )
            errs = []
            if missing_roles:
                errs.append(
                    f"RoleRef(s) without definition in graph '{gid}': "
                    f"[{', '.join(missing_roles)}]"
                )
            if missing_gps:
                errs.append(
                    f"GlobalParametersRef(s) without definition in graph "
                    f"'{gid}': [{', '.join(missing_gps)}]"
                )
            if errs:
                raise ValueError("[graph-ref] " + "; ".join(errs))
        return

    # ── (4) Role 唯一定义 + (6) Ref 必须有定义 ──────────────────────
    role_def_owner: Dict[str, str] = {}
    ref_role_uses: Dict[str, List[str]] = {}
    for gid, parser in graph_parsers.items():
        sg = parser.structured_graph
        defined_roles = set(getattr(sg, "role_launch_orders", {}).keys())
        for rname in defined_roles:
            if rname in role_def_owner and role_def_owner[rname] != gid:
                raise ValueError(
                    f"[multi-graph] Role '{rname}' is defined in multiple "
                    f"graphs: '{role_def_owner[rname]}' and '{gid}'. Only "
                    f"one graph may declare a Role; the others must use "
                    f"RoleRef() with the same variable name."
                )
            role_def_owner[rname] = gid
        for rname in getattr(sg, "ref_role_names", set()):
            ref_role_uses.setdefault(rname, []).append(gid)

    missing_role_refs = sorted(
        n for n in ref_role_uses.keys() if n not in role_def_owner
    )
    if missing_role_refs:
        details = "; ".join(
            f"'{n}' (used in {ref_role_uses[n]})" for n in missing_role_refs
        )
        raise ValueError(
            f"[multi-graph] RoleRef(s) without a matching Role definition "
            f"in any graph: {details}"
        )

    # ── (5) GlobalParameters 唯一定义 + (6) Ref 必须有定义 ──────────
    gp_def_owner: Dict[str, str] = {}
    ref_gp_uses: Dict[str, List[str]] = {}
    for gid, parser in graph_parsers.items():
        sg = parser.structured_graph
        for gp_name in _collect_defined_gp_names(sg):
            if gp_name in gp_def_owner and gp_def_owner[gp_name] != gid:
                raise ValueError(
                    f"[multi-graph] GlobalParameters '{gp_name}' is defined "
                    f"in multiple graphs: '{gp_def_owner[gp_name]}' and "
                    f"'{gid}'. Only one graph may declare a GlobalParameters; "
                    f"the others must use GlobalParametersRef()."
                )
            gp_def_owner[gp_name] = gid
        for gp_name in getattr(sg, "ref_global_parameter_names", set()):
            ref_gp_uses.setdefault(gp_name, []).append(gid)

    missing_gp_refs = sorted(
        n for n in ref_gp_uses.keys() if n not in gp_def_owner
    )
    if missing_gp_refs:
        details = "; ".join(
            f"'{n}' (used in {ref_gp_uses[n]})" for n in missing_gp_refs
        )
        raise ValueError(
            f"[multi-graph] GlobalParametersRef(s) without a matching "
            f"GlobalParameters definition in any graph: {details}"
        )

    # ── (1) graph_call name 跨图唯一 ─────────────────────────────────
    gc_owner: Dict[str, str] = {}
    for gid, parser in graph_parsers.items():
        for node in parser.structured_graph.all_nodes:
            parts = node.full_name.split(".")
            if len(parts) < 3:
                continue
            kind, sub_name = parts[1], parts[2]
            if kind == "graph_call":
                if sub_name in gc_owner and gc_owner[sub_name] != gid:
                    raise ValueError(
                        f"[multi-graph] duplicate graph_call name "
                        f"'{sub_name}' in graphs '{gc_owner[sub_name]}' and "
                        f"'{gid}'; graph_call names must be globally unique"
                    )
                gc_owner[sub_name] = gid

    # ── (3) launch_order / needs_kv_pool_barrier 跨图一致 ────────────
    merged_launch: Dict[str, int] = {}
    merged_barrier: Dict[str, bool] = {}
    for gid, parser in graph_parsers.items():
        sg = parser.structured_graph
        for r, order in getattr(sg, "role_launch_orders", {}).items():
            if r in merged_launch and merged_launch[r] != order:
                raise ValueError(
                    f"[multi-graph] role '{r}' launch_order mismatch: "
                    f"{merged_launch[r]} vs {order} (in graph '{gid}')"
                )
            merged_launch[r] = order
        for r, need in getattr(sg, "role_needs_kv_pool_barrier", {}).items():
            if r in merged_barrier and merged_barrier[r] != need:
                raise ValueError(
                    f"[multi-graph] role '{r}' needs_kv_pool_barrier "
                    f"mismatch: {merged_barrier[r]} vs {need} (in graph "
                    f"'{gid}')"
                )
            merged_barrier[r] = need

    # 注：(4)(5) 已强制"同名 GP 仅一张图定义"，所以这里不再重复 name 共享日志。


def assemble_graph_parsers(
    graph_paths,
    cur_role=None,
    role_label: str = "graph",
) -> Dict[str, "GraphParser"]:
    """多图入口：构造 ``{gid: GraphParser}``，做 gid 冲突 + 跨图一致性校验。

    role_label 仅用于报错前缀（让上层 RoleImpl.name 出现在异常文本里）。
    """
    if isinstance(graph_paths, (list, tuple)):
        paths_list: List[str] = [p for p in graph_paths if p]
    else:
        paths_list = [graph_paths] if graph_paths else []
    if not paths_list:
        raise ValueError(f"[{role_label}] graph_path is empty")

    tmp: List[Tuple[str, "GraphParser"]] = [
        (p, GraphParser(p, cur_role)) for p in paths_list
    ]
    parsers: Dict[str, "GraphParser"] = {}
    for path, parser in tmp:
        gid = derive_graph_id(parser, path)
        if gid in parsers:
            raise ValueError(
                f"[{role_label}] graph_id collision '{gid}' from path "
                f"'{path}'; two graphs share the same first graph_call name"
            )
        parsers[gid] = parser
    validate_graph_parsers(parsers)
    return parsers


class GraphParser:
    """
    图解析器：分析图结构并生成执行计划
    同时构建结构化的 Graph 对象便于后续调用
    """
    
    # Constants for source filtering
    PLACEHOLDER_SOURCE_PREFIX = "Placeholder"
    UNKNOWN_SOURCE = "unknown"

    def __init__(self, graph_path, cur_role=None):
        # Patch Role / RoleRef definitions —— RoleRef 也走 RecorderRoleRef，
        # 这样 Ref 图里的 ``decoder.encode(...)`` 也能录入 _calls
        # （多图阶段会按 name 把 Ref 重写到定义图实例上）。
        self._original_role_cls = graph_define.Role
        self._original_role_ref_cls = graph_define.RoleRef
        graph_define.Role = RecorderRole
        graph_define.RoleRef = RecorderRoleRef

        try:
            with _canonical_dsl_import_alias():
                graph_module = load_graph_module(graph_path)

            # Assign names to roles 必须在自动组装 / 名字回填之前，
            # 这样 RecorderRole.name 也能拿到模块变量名
            self._assign_role_names(graph_module)

            # GlobalParameters.name 自动按模块变量名回填（即使用户显式定义 graph 也生效）
            _backfill_global_parameter_names(graph_module)

            # 显式 graph= 优先；否则自动从模块作用域组装：扫描全部 Role / GlobalParameters
            if hasattr(graph_module, 'graph'):
                self.graph = graph_module.graph
            else:
                self.graph = _auto_assemble_graph(graph_module)

            # Build variable name map
            self._build_variable_name_map(graph_module)

            # Validate that every Role / GlobalParameters used in the graph is
            # declared in Graph(roles=..., global_parameters=...)
            self._validate_graph_completeness(graph_module)

            # Build structured Graph object
            self.structured_graph = self._build_graph()
            
            # Parse and print execution trace
            self._parse_and_print_graph()
            
        finally:
            # Restore Role / RoleRef definitions
            graph_define.Role = self._original_role_cls
            graph_define.RoleRef = self._original_role_ref_cls

        self.role = cur_role
    
    def _is_placeholder_source(self, source: str) -> bool:
        """Check if source is a placeholder or unknown"""
        return (self.PLACEHOLDER_SOURCE_PREFIX in source or 
                source == self.UNKNOWN_SOURCE)

    def _extract_source_node(self, source: str, node_map: Dict[str, Any]) -> Optional[str]:
        """
        从 dep.source 字符串中提取真正的节点 full_name。

        dep.source 的格式通常是:
          "role.interface.name.var_name"  -> 节点 full_name = "role.interface.name"
          "role.graph_call.name.var_name" -> 节点 full_name = "role.graph_call.name"

        对于 Placeholder/unknown 来源直接返回 None。
        若提取出的节点不在 node_map 中也返回 None。
        """
        if self._is_placeholder_source(source):
            return None
        # source 格式: "role.{interface|graph_call}.name[.var_name]"
        # 节点 full_name 由前3段组成，第4段（如果存在）是变量名
        parts = source.split('.')
        if len(parts) >= 3:
            node_full = '.'.join(parts[:3])
            if node_full in node_map:
                return node_full
        # 兜底：source 本身就是节点 full_name
        if source in node_map:
            return source
        return None
    
    def _detect_diamond_dependencies(self, graph: Graph):
        """
        检测图中的菱形依赖，将结果写入每个源节点的 diamond_sources 属性。

        菱形定义：从源节点 A 出发，存在至少两条不同的路径（其中至少一条经过中间节点），
        最终都汇聚到同一消费节点的同一 OR group。

        每条 diamond_info 记录：
          - consumer:      菱形终点的 full_name
          - or_group_index: 终点的 OR group 编号（如 wait_0, input_1）
          - paths:         带 key 标注的完整路径列表，格式为：
                           "[out_keys]->role.interface.[in_keys]->..."
                           同一节点序列但 key 不同的路径分别保存，
                           供调试时直观检查菱形路径。
          - nodes_on_path: 该菱形所有路径上出现过的节点名集合（用于
                           analyze_downstream_diamond 的 O(1) 查找，避免重复 BFS）。

        与 analyze_downstream_diamond 的分工：
          _detect_diamond_dependencies（图构建阶段，执行一次）：
            - 识别所有菱形，记录路径节点集合 nodes_on_path。
          analyze_downstream_diamond（运行时，每次发送调用）：
            - 直接查 nodes_on_path 判断直接下游是否属于某菱形分支，无需再次 BFS。

        规则：
        - 各 OR group 独立分析，不跨 group 检测；
        - 直接连接：路径长度 == 2；间接路径：长度 > 2；
        - 需至少一条间接路径（否则只是并行直连，不是菱形）；
        - 路径末尾的倒数第二节点须在该 OR group 的直接上游集合中。
        """
        node_map: Dict[str, Any] = {n.full_name: n for n in graph.all_nodes}

        # ── 建立"边 key 映射"：edge_inputs[(src_node, dst_node)] = [(src_output, local_name), ...]
        # 每条有向边上携带的变量名（来源输出名 -> 目标输入名）
        # 遍历所有节点的 inputs_or / wait_outputs_or / finish_flags_or
        # dep.source 格式: "role.{interface|graph_call}.name.var" 或 "Placeholder(...)"
        # 用 _extract_source_node 将其归一化为节点 full_name，支持 graph_call 作为上游
        edge_inputs: Dict[Tuple[str, str], List[Tuple[str, str]]] = defaultdict(list)
        for node in graph.all_nodes:
            for grp_list in [
                getattr(node, 'inputs_or', []),
                getattr(node, 'wait_outputs_or', []) if isinstance(node, GraphCallNode) else [],
                getattr(node, 'finish_flags_or', []) if isinstance(node, GraphCallNode) else [],
            ]:
                for group in grp_list:
                    for dep in group:
                        src_node_name = self._extract_source_node(dep.source, node_map)
                        if src_node_name is None:
                            continue
                        src_out = dep.source_output or ""
                        loc = dep.local_name or dep.source_output or ""
                        pair = (src_out, loc)
                        edge = (src_node_name, node.full_name)
                        if pair not in edge_inputs[edge]:
                            edge_inputs[edge].append(pair)

        # 预计算"汇聚点"集合：某个 OR group 有 ≥2 个不同来源节点的节点。
        # 用于 bfs_paths 和祖先追溯中的截断，防止嵌套菱形产生组合爆炸。
        convergence_nodes: Set[str] = set()
        for node in graph.all_nodes:
            for grp_list in [
                getattr(node, 'inputs_or', []),
                getattr(node, 'wait_outputs_or', []) if isinstance(node, GraphCallNode) else [],
                getattr(node, 'finish_flags_or', []) if isinstance(node, GraphCallNode) else [],
            ]:
                for group in grp_list:
                    srcs = set()
                    for dep in group:
                        sn = self._extract_source_node(dep.source, node_map)
                        if sn is not None:
                            srcs.add(sn)
                    if len(srcs) >= 2:
                        convergence_nodes.add(node.full_name)
                        break

        # 预构建 BFS 用邻接表，并区分"前向数据流边"和"graph_call 反馈/等待边"。
        #
        # 前向数据流边: 运行时上游产出 → 下游再向下传递的边。
        #   - 来源 A: 任意节点 X 的 inputs_or 中引用 Y → Y→X 的前向边
        #     (适用于普通节点的 inputs_or, 也适用于 graph_call 自身的 inputs_or)。
        #
        # 反馈/等待边: graph_call 的 wait_outputs_or / finish_flags_or 引用上游。
        #   - 来源 B: graph_call 节点 X 的 wait/finish 引用 Y → Y→X 的反馈边。
        #     运行时这条边的语义是"X 等 Y 完成", 而不是"Y 把数据交给 X 继续往下走"。
        #     在 BFS 找菱形路径时, 这条边只能作为"最后一跳直达 sink"使用 ——
        #     若把它当中间边穿越, 会产生 llm.generate → send_request → preprocess → ...
        #     这样的虚假路径, 让前向链路上的节点被误识别为更深下游 sink 的菱形起点。
        #
        # 注意: outputs 字段同时被 inputs_or 和 wait_outputs_or/finish_flags_or 写入,
        # 用 outputs 直接建边无法区分两类边, 所以这里**不**用 outputs, 而是按
        # 各节点的 inputs_or / wait_outputs_or / finish_flags_or 分别建边并打上标签。
        #
        bfs_adjacency: Dict[str, List[Tuple[str, bool]]] = {
            n.full_name: [] for n in graph.all_nodes
        }
        # 用 (src, dst) -> is_feedback 去重: 同一对节点既有前向又有反馈时优先视为前向。
        edge_type: Dict[Tuple[str, str], bool] = {}
        for node in graph.all_nodes:
            # 前向数据流边: inputs_or 反向建边 (任意节点都适用)
            for group in getattr(node, 'inputs_or', []):
                for dep in group:
                    src = self._extract_source_node(dep.source, node_map)
                    if src is None or src not in bfs_adjacency:
                        continue
                    edge_type[(src, node.full_name)] = False  # forward
            # 反馈边: 仅 GraphCallNode 的 wait_outputs_or / finish_flags_or
            if isinstance(node, GraphCallNode):
                for grp_attr in ('wait_outputs_or', 'finish_flags_or'):
                    for group in getattr(node, grp_attr, []):
                        for dep in group:
                            src = self._extract_source_node(dep.source, node_map)
                            if src is None or src not in bfs_adjacency:
                                continue
                            key = (src, node.full_name)
                            # 已被 inputs_or 标为 forward 的不降级为 feedback
                            if key not in edge_type:
                                edge_type[key] = True  # feedback
        for (src, dst), is_feedback in edge_type.items():
            bfs_adjacency[src].append((dst, is_feedback))

        def bfs_paths(src: str, sink: str, allowed_pass: Set[str] = frozenset(), max_depth: int = 12) -> List[tuple]:
            """正向 BFS，返回从 src 到 sink 的所有路径（节点名 tuple，含首尾）。

            截断规则：路径中遇到汇聚点（convergence_nodes）时不再向其下游扩展，
            除非满足以下任一条件：
              1. 该汇聚点就是起点 src；
              2. 该汇聚点就是终点 sink；
              3. 该汇聚点在 allowed_pass 集合中（即它是当前 sink 的直接上游之一）。

            allowed_pass 用于解决"嵌套菱形中间层"的问题：
            当 sink 的直接上游节点自身也是一个汇聚点时（即存在子菱形），
            若不允许穿越该节点，就无法找到经由它的路径，导致外层菱形漏检。

            边类型规则: 邻接表里的反馈边 (graph_call wait/finish 引用上游, is_feedback=True)
            只能作为最后一跳, 直接到达本次 BFS 的 sink — 即 graph_call 自身就是当前 sink 时。
            否则反馈边不可穿越, 防止 "上游节点 → graph_call → graph_call 的下游" 这类
            虚假前向路径让上游节点被误识别为更深下游的菱形起点。
            """
            found: List[tuple] = []
            queue = [(src, (src,))]
            seen: Set[tuple] = set()
            while queue:
                curr, path = queue.pop(0)
                if curr == sink:
                    found.append(path)
                    continue
                if len(path) >= max_depth:
                    continue
                # 若当前节点是汇聚点，且不是起点/终点/允许穿越的节点，则停止向下扩展
                if curr in convergence_nodes and curr != src and curr != sink and curr not in allowed_pass:
                    continue
                for nxt, is_feedback in bfs_adjacency.get(curr, []):
                    # 反馈边只允许"最后一跳直达 sink": nxt 必须等于 sink
                    if is_feedback and nxt != sink:
                        continue
                    if nxt in path:      # 环检测
                        continue
                    state = path + (nxt,)
                    if state in seen:
                        continue
                    seen.add(state)
                    queue.append((nxt, state))
            return found

        def format_path(path: tuple, sink_or_group: str) -> str:
            """
            将节点名 tuple 转换为带 key 标注的路径字符串。

            格式：
              src_node [out_keys] -> mid_node [out_keys] -> ... -> (or_group) sink_node [in_keys]

            规则：
            - 起点/中间节点展示发往下一节点的 output key（source_output）。
            - 终点：
                * 直连路径（len==2）：终点 in_keys 与起点 out_keys 完全对应，省略不打印。
                * 多跳路径（len>2）：展示终点接收自上一节点的本地短名
                  （去掉 "prev_node." 前缀，避免显示冗长的全限定名）。
            """
            if len(path) < 2:
                return " -> ".join(path)
            parts = []
            is_direct = len(path) == 2
            for i, node_name in enumerate(path):
                if i == 0:
                    # 起点：展示发往 path[1] 的输出 key
                    edge = (node_name, path[1])
                    out_keys = sorted(set(pair[0] for pair in edge_inputs.get(edge, []) if pair[0]))
                    key_str = f"[{', '.join(out_keys)}]" if out_keys else ""
                    parts.append(f"{node_name} {key_str}".rstrip())
                elif i == len(path) - 1:
                    # 终点
                    if is_direct:
                        # 直连：in_keys 只是 out_keys 加了 source 前缀，信息冗余，省略
                        parts.append(f"({sink_or_group}){node_name}")
                    else:
                        # 多跳：展示本地短名（去掉 "prev_node." 前缀）
                        prev_name = path[i - 1]
                        prefix = prev_name + "."
                        edge = (prev_name, node_name)
                        raw_keys = sorted(set(pair[1] for pair in edge_inputs.get(edge, []) if pair[1]))
                        short_keys = [k[len(prefix):] if k.startswith(prefix) else k for k in raw_keys]
                        key_str = f"[{', '.join(short_keys)}]" if short_keys else ""
                        parts.append(f"({sink_or_group}){node_name} {key_str}".rstrip())
                else:
                    # 中间节点：展示发往 path[i+1] 的输出 key
                    edge = (node_name, path[i + 1])
                    out_keys = sorted(set(pair[0] for pair in edge_inputs.get(edge, []) if pair[0]))
                    key_str = f"[{', '.join(out_keys)}]" if out_keys else ""
                    parts.append(f"{node_name} {key_str}".rstrip())
            return " -> ".join(parts)

        # 收集所有 (sink_node, group_key, direct_sources_set) 三元组
        # direct_sources_set 中的元素是节点 full_name（通过 _extract_source_node 归一化）
        sink_groups = []
        for node in graph.all_nodes:
            for gi, group in enumerate(getattr(node, 'inputs_or', [])):
                if group:
                    ds = set()
                    for dep in group:
                        sn = self._extract_source_node(dep.source, node_map)
                        if sn is not None:
                            ds.add(sn)
                    sink_groups.append((node, f"input_{gi}", ds))
            if isinstance(node, GraphCallNode):
                for gi, group in enumerate(getattr(node, 'wait_outputs_or', [])):
                    if group:
                        ds = set()
                        for dep in group:
                            sn = self._extract_source_node(dep.source, node_map)
                            if sn is not None:
                                ds.add(sn)
                        sink_groups.append((node, f"wait_{gi}", ds))
                for gi, group in enumerate(getattr(node, 'finish_flags_or', [])):
                    if group:
                        ds = set()
                        for dep in group:
                            sn = self._extract_source_node(dep.source, node_map)
                            if sn is not None:
                                ds.add(sn)
                        sink_groups.append((node, f"finish_{gi}", ds))

        for sink_node, group_key, valid_direct_set in sink_groups:
            sink_name = sink_node.full_name

            if len(valid_direct_set) < 2:
                # 只有一个直接上游时，不可能有多路径汇聚
                continue

            # 向上追溯祖先节点（沿 inputs_or 反向，仅追溯数据流输入边）。
            # 截断规则：若某个节点本身是汇聚点（convergence_nodes），则不再穿越它向上追溯。
            # 这样嵌套菱形中，上一级菱形的起点不会被纳入下一级菱形的候选源。
            #
            # 【注意】只追溯 inputs_or，不追溯 wait_outputs_or / finish_flags_or：
            # - wait_outputs_or / finish_flags_or 表示 graph_call 等待上游完成（"反馈边"），
            #   上游节点（如 llm.generate）只是 graph_call 等待的完成信号，
            #   不是菱形分叉的数据源，不应把它拉入候选源集合。
            # - 若把 llm.generate 纳入候选源，会产生虚假路径：
            #   llm.generate → send_request → merge_input（误报菱形源）
            candidate_sources: Set[str] = set(valid_direct_set)
            for ds in list(valid_direct_set):
                uq: List[str] = [ds]
                uv: Set[str] = {ds}
                while uq:
                    curr = uq.pop(0)
                    # 若当前节点本身是汇聚点，停止穿越（不追溯其祖先）
                    if curr in convergence_nodes and curr != ds:
                        continue
                    cn = node_map.get(curr)
                    if cn is None:
                        continue
                    # 只沿 inputs_or（数据流输入边）反向追溯，
                    # 不追溯 wait_outputs_or / finish_flags_or（等待/完成信号边）
                    for grp in getattr(cn, 'inputs_or', []):
                        for d in grp:
                            sn = self._extract_source_node(d.source, node_map)
                            if sn is not None and sn not in uv:
                                uv.add(sn)
                                uq.append(sn)
                candidate_sources.update(uv)

            # 收集 sink 上游子图中出现的所有汇聚点，允许 BFS 穿越它们。
            # 这样既能检测"sink 直接上游就是子菱形汇聚点"（如 A→...→merge_inner→sink），
            # 也能检测"全包含同源嵌套"里深层的子菱形（如 A→(B,C)→merge_inner→f1→sink）。
            # 与 candidate_sources 的反向 BFS 不同：此处不在汇聚点截断，支持任意嵌套深度。
            extended_allowed_pass: Set[str] = set(valid_direct_set)
            for ds in valid_direct_set:
                uq2: List[str] = [ds]
                uv2: Set[str] = {ds}
                while uq2:
                    curr = uq2.pop(0)
                    cn = node_map.get(curr)
                    if cn is None:
                        continue
                    for grp in getattr(cn, 'inputs_or', []):
                        for d in grp:
                            sn = self._extract_source_node(d.source, node_map)
                            if sn is None or sn in uv2:
                                continue
                            uv2.add(sn)
                            uq2.append(sn)
                            if sn in convergence_nodes:
                                extended_allowed_pass.add(sn)

            for src_name in candidate_sources:
                src_node = node_map.get(src_name)
                if src_node is None or not hasattr(src_node, 'outputs'):
                    continue

                paths = bfs_paths(src_name, sink_name, allowed_pass=extended_allowed_pass)

                # 需至少 2 条路径，且末尾倒数第二节点在直接上游集合中
                valid_paths = [p for p in paths if len(p) >= 2 and p[-2] in valid_direct_set]
                if len(valid_paths) < 2:
                    continue
                # 需至少一条间接路径（否则只是并行直连，不是菱形）
                if not any(len(p) > 2 for p in valid_paths):
                    continue

                if not hasattr(src_node, 'diamond_sources'):
                    src_node.diamond_sources = []

                already = any(
                    d["consumer"] == sink_name and d["or_group_index"] == group_key
                    for d in src_node.diamond_sources
                )
                if not already:
                    # 生成带 key 标注的路径字符串列表（不同 key 组合的路径分别记录）
                    path_strs: List[str] = [format_path(p, group_key) for p in valid_paths]
                    # 收集路径上所有节点（供 analyze_downstream_diamond O(1) 查找）
                    nodes_on_path: Set[str] = set()
                    for p in valid_paths:
                        nodes_on_path.update(p)
                    # indirect_pre_sinks：间接路径上 sink 的直接前驱集合（去重）。
                    # 同 pre-sink 的多条路径合并成 1 份 ctrl，避免 ECC 高估。
                    # 此处先记录全量，下方 post-processing 过滤掉本身也是菱形起点的 pre-sink
                    # （其 ctrl 会被 role.py 的 propagated_other_dep_keys 跳过）。
                    indirect_pre_sinks: Set[str] = set()
                    for p in valid_paths:
                        if len(p) > 2:
                            indirect_pre_sinks.add(p[-2])

                    src_node.diamond_sources.append({
                        "consumer": sink_name,
                        "or_group_index": group_key,
                        "paths": path_strs,
                        "nodes_on_path": nodes_on_path,
                        "indirect_pre_sinks": indirect_pre_sinks,
                        "indirect_branch_count": len(indirect_pre_sinks),
                        "note": f"Diamond: {src_name} -> {sink_name} ({group_key})",
                    })

        # Post-processing：把"自身也是同一 (consumer, or_group) 菱形起点"的 pre-sink
        # 从 indirect_branch_count 里扣掉——这类 pre-sink 的 ctrl 会被 role.py 的
        # propagated_other_dep_keys 跳过，不会真正到达 sink，计入则 ECC 高估。
        diamond_src_index: Set[Tuple[str, str, Any]] = set()
        for nn, node in node_map.items():
            for ds in getattr(node, 'diamond_sources', []) or []:
                diamond_src_index.add((nn, ds["consumer"], ds["or_group_index"]))

        for nn, node in node_map.items():
            for ds in getattr(node, 'diamond_sources', []) or []:
                pre_sinks: Set[str] = ds.get("indirect_pre_sinks", set())
                consumer = ds["consumer"]
                or_group = ds["or_group_index"]
                terminal_pre_sinks = {
                    ps for ps in pre_sinks
                    if (ps, consumer, or_group) not in diamond_src_index
                }
                ds["indirect_branch_count"] = len(terminal_pre_sinks)

    def _assign_role_names(self, module):
        for name, val in vars(module).items():
            if isinstance(val, RecorderRole):
                val.name = name

    def _build_variable_name_map(self, module):
        self.variable_name_map = {}
        self.output_name_map = defaultdict(dict) # call_id -> output_index -> name
        self.name_to_obj_map = {}
        
        for name, val in vars(module).items():
            self.name_to_obj_map[name] = val
            if isinstance(val, OutputProxy):
                self.variable_name_map[id(val)] = name
                self.output_name_map[val.call_id][val.output_index] = name
            elif isinstance(val, Placeholder):
                self.variable_name_map[id(val)] = name
            elif isinstance(val, GlobalParameters):
                self.variable_name_map[id(val)] = name
            elif isinstance(val, tuple) and len(val) == 1 and isinstance(val[0], GlobalParameters):
                 # Handle single-element tuples which might be how GlobalParameters are defined in example.py
                 # history_input_ids = GlobalParameters(...), <- trailing comma makes it a tuple
                 self.variable_name_map[id(val[0])] = name

    def _validate_graph_completeness(self, module):
        """校验 Graph(roles=..., global_parameters=...) 中声明了图里实际用到的全部
        Role 与 GlobalParameters。漏声明会让解析阶段把对应子图静默裁掉，导致请求
        被丢弃或挂死，所以在解析入口直接报错。

        - 用到的 role：任何调用过接口 / _graph_call 的 RecorderRole（_calls 非空），
          通过遍历模块顶层变量发现。
        - 用到的 global_parameters：出现在任意 call 的 kwargs['global_parameters'] 中的
          GlobalParameters 实例。
        """
        def _unwrap(v):
            if isinstance(v, tuple) and len(v) == 1:
                return v[0]
            return v

        declared_role_ids = {id(r) for r in self.graph.roles}
        declared_gp_ids = {id(_unwrap(p)) for p in self.graph.global_parameters}

        # 收集所有"使用了的" role / gp（无论是否在 Graph(...) 中声明）
        used_roles = []  # list[(var_name, obj)]
        seen_role_ids = set()
        for var_name, val in vars(module).items():
            obj = _unwrap(val)
            if isinstance(obj, RecorderRole) and getattr(obj, '_calls', None):
                if id(obj) in seen_role_ids:
                    continue
                seen_role_ids.add(id(obj))
                used_roles.append((var_name, obj))

        used_gps = {}  # id(gp) -> (var_name, obj)
        for _, role in used_roles:
            for call in role._calls:
                for gp in call.get('kwargs', {}).get('global_parameters', []) or []:
                    gp = _unwrap(gp)
                    if not isinstance(gp, GlobalParameters):
                        continue
                    if id(gp) in used_gps:
                        continue
                    var_name = self.variable_name_map.get(id(gp), getattr(gp, 'name', repr(gp)))
                    used_gps[id(gp)] = (var_name, gp)

        missing_role_names = sorted(
            name for name, obj in used_roles if id(obj) not in declared_role_ids
        )
        missing_gp_names = sorted(
            name for name, _ in (
                v for k, v in used_gps.items() if k not in declared_gp_ids
            )
        )

        if missing_role_names or missing_gp_names:
            lines = ["Graph definition is incomplete:"]
            if missing_role_names:
                lines.append(
                    f"  - Role(s) used in the graph but missing from Graph(roles=...): "
                    f"[{', '.join(missing_role_names)}]"
                )
            if missing_gp_names:
                lines.append(
                    f"  - GlobalParameters used in the graph but missing from "
                    f"Graph(global_parameters=...): [{', '.join(missing_gp_names)}]"
                )
            lines.append(
                "  Add the missing entries to the Graph(...) constructor; otherwise the "
                "corresponding subgraph is silently pruned at parse time and requests "
                "will be dropped or hang."
            )
            raise ValueError("\n".join(lines))

    def _format_consumer_info(self, node):
        """格式化消费者信息, 根据节点类型添加适当的前缀"""
        if node.get('type') == 'graph_call' and node.get('graph_call_name'):
            return f"{node['role']}.graph_call.{node['graph_call_name']}"
        elif node.get('type') == 'interface':
            return f"{node['role']}.interface.{node['method']}"
        else:
            return f"{node['role']}.{node['method']}"

    def _resolve_dependency_name(self, item, nodes=None, current_node=None, name_hint=None, is_graph_input=False):
        """解析依赖项的名称, 支持 _graph_call 使用用户定义的 name"""
        if isinstance(item, OutputProxy):
            producer_name = item.producer_role.name if item.producer_role.name else "Unknown"
            var_name = self.variable_name_map.get(id(item), "")
            
            # Use name_hint if variable name is missing (e.g. overwritten variable)
            if not var_name and name_hint:
                var_name = name_hint
                # Update maps to persist the recovered name
                self.variable_name_map[id(item)] = var_name
                self.output_name_map[item.call_id][item.output_index] = var_name
            
            var_info = f".{var_name}" if var_name else ""

            # Check if the producer is a _graph_call and use its user-defined name
            producer_call_id = item.call_id
            if nodes and producer_call_id in nodes:
                producer_node = nodes[producer_call_id]
                if producer_node.get('type') == 'graph_call':
                    if producer_node.get('graph_call_name'):
                        # Use user-defined name for _graph_call
                        producer_method = f"graph_call.{producer_node['graph_call_name']}"
                    else:
                        producer_method = "graph_call"
                elif producer_node.get('type') == 'interface':
                    producer_method = f"interface.{producer_node['method']}"
                else:
                    producer_method = producer_node.get('method', 'unknown')
                producer_name = f"{producer_node['role']}.{producer_method}"
            elif item.producer_method:
                producer_name = f"{producer_name}.{item.producer_method}"

            return f"{producer_name}{var_info}" if not var_name else f"{producer_name}.{var_name}"
        elif isinstance(item, Placeholder):
            var_name = self.variable_name_map.get(id(item), "Placeholder")
            
            # If we have a name hint (from source code), and the current var_name is generic "Placeholder",
            # try to resolve using the hint.
            if var_name == "Placeholder" and name_hint:
                # If current node is graph_call, do not resolve to overwritten object
                if is_graph_input:
                     return f'Placeholder(name="{name_hint}")'

                target_obj = self.name_to_obj_map.get(name_hint)
                if target_obj and isinstance(target_obj, OutputProxy):
                    # Recursively resolve using the target object (OutputProxy)
                    return self._resolve_dependency_name(target_obj, nodes, current_node, name_hint=None, is_graph_input=is_graph_input)
            
            # Check if this Placeholder is used as output by an interface method
            # If yes, it's an intermediate variable produced by that interface
            for call_id, output_map in self.output_name_map.items():
                if var_name in output_map.values():
                    # Found producer
                    if nodes and call_id in nodes:
                        # If current node is graph_call, treat as Placeholder
                        if is_graph_input:
                             return f'Placeholder(name="{var_name}")'
                        
                        # Otherwise resolve to producer
                        producer_node = nodes[call_id]
                        producer_info = self._format_consumer_info(producer_node)
                        return f"{producer_info}.{var_name}"
                    
                    # If producer not in nodes (shouldn't happen if graph is complete), return var_name
                    return var_name
            
            # If current_node is a graph_call, show Placeholder directly
            # graph_call inputs are entry parameters from user
            if is_graph_input:
                return f'Placeholder(name="{var_name}")'
            
            # For other nodes (interface), show which graph_call this Placeholder comes from
            graph_call_inputs = []
            if nodes:
                for call_id, node in nodes.items():
                    # Check if this Placeholder is in the inputs (NOT wait_outputs)
                    all_inputs = []
                    if 'inputs' in node['original_call']['kwargs']:
                        all_inputs.extend(node['original_call']['kwargs']['inputs'])
                    if 'inputs_or' in node['original_call']['kwargs']:
                        for group in node['original_call']['kwargs']['inputs_or']:
                            all_inputs.extend(group)

                    raw_inputs = [
                        _unwrap_input_attribute(value)[0] for value in all_inputs
                    ]
                    
                    # Check if this item is in the inputs by object id or variable name
                    if item in raw_inputs or var_name in [
                        self.variable_name_map.get(id(value), '')
                        for value in raw_inputs
                    ]:
                        graph_call_inputs.append(node)
            
            # If this Placeholder is used as input to graph_call(s), show the graph_call name
            if len(graph_call_inputs) >= 1:
                # Find the first graph_call that uses this Placeholder as input
                for node in graph_call_inputs:
                    if node.get('type') == 'graph_call' and node.get('graph_call_name'):
                        return f"{node['role']}.graph_call.{node['graph_call_name']}.{var_name}"
            
            # If this is a simple input Placeholder (from variable_name_map), just show its name
            if var_name and var_name != "Placeholder":
                return var_name
            
            return var_name
        else:
            return str(item)

    def _build_graph(self) -> Graph:
        """
        构建结构化的 Graph 对象
        包含所有接口节点和 graph call 节点, 便于后续调用
        """
        all_roles = self.graph.roles

        # Build role list
        role_names = []
        for role in self.graph.roles:
            if role.name:
                role_names.append(role.name)

        # Build role_launch_orders map: role_name -> launch_order (default 0)
        # 跳过 RoleRef —— 引用图不携带定义信息，launch_order 全部默认 0
        # 会污染多图合并校验。定义图自己会负责回填同名 role。
        role_launch_orders: Dict[str, int] = {}
        role_needs_kv_pool_barrier: Dict[str, bool] = {}
        for role in self.graph.roles:
            if not role.name:
                continue
            if getattr(role, 'is_ref', False):
                continue
            order = getattr(role, 'launch_order', 0)
            role_launch_orders[role.name] = int(order) if order is not None else 0
            role_needs_kv_pool_barrier[role.name] = bool(
                getattr(role, 'needs_kv_pool_barrier', False)
            )

        # 收集 Ref 名集合，用于多图组装阶段的引用解析与重复定义校验
        ref_role_names: Set[str] = {
            r.name for r in self.graph.roles
            if r.name and getattr(r, 'is_ref', False)
        }
        ref_gp_names: Set[str] = set()
        if hasattr(self.graph, 'global_parameters'):
            for p in self.graph.global_parameters:
                if isinstance(p, tuple) and len(p) == 1:
                    p = p[0]
                # 这里仍按 RecorderRoleRef / GlobalParametersRef 子类判断 is_ref；
                # 兼容子类未来扩展，统一用 getattr。
                if getattr(p, 'is_ref', False) and getattr(p, 'name', None):
                    ref_gp_names.add(p.name)

        # Initialize Graph
        graph = Graph(
            roles=role_names,
            role_launch_orders=role_launch_orders,
            role_needs_kv_pool_barrier=role_needs_kv_pool_barrier,
            interface_nodes={},
            graph_call_nodes={},
            all_nodes=[],
            global_parameters=[],
            ref_role_names=ref_role_names,
            ref_global_parameter_names=ref_gp_names,
        )

        # Populate graph-level global parameters
        if hasattr(self.graph, 'global_parameters'):
             for p in self.graph.global_parameters:
                 if isinstance(p, tuple) and len(p) == 1:
                     p = p[0]
                 p_name = self.variable_name_map.get(id(p), str(p))
                 graph.global_parameters.append(GlobalParameterInfo(name=p_name, params=p))
        
        # 1. Collect all nodes (calls)
        nodes = {}  # call_id -> node_info
        
        for role in all_roles:
            if not hasattr(role, '_calls'):
                continue
            
            role_name = role.name if role.name else f"Role_{id(role)}"
            
            for call in role._calls:
                call_id = call['call_id']
                method_name = call['method']
                call_type = 'graph_call' if method_name == '_graph_call' else 'interface'
                
                # Get the name parameter for _graph_call
                graph_call_name = call['kwargs'].get('name', '')
                
                nodes[call_id] = {
                    'role': role_name,
                    'method': method_name,
                    'type': call_type,
                    'graph_call_name': graph_call_name,
                    'inputs_or': [],
                    'wait_outputs_or': [],
                    'outputs': defaultdict(list),  # output_index -> list of consumers
                    'original_call': call
                }

        # 2. Analyze dependencies
        for call_id, node in nodes.items():
            call = node['original_call']
            kwargs = call['kwargs']
            arg_names = call.get('arg_names', {})

            # Normalize inputs to inputs_or format
            inputs_or = []
            inputs_or_names = []
            
            if 'inputs' in kwargs:
                inputs_or.append(kwargs['inputs'])
                # Get names for 'inputs'
                names = arg_names.get('inputs', [])
                if not isinstance(names, list): names = [None] * len(kwargs['inputs'])
                inputs_or_names.append(names)
                
            if 'inputs_or' in kwargs:
                for i, group in enumerate(kwargs['inputs_or']):
                    inputs_or.append(group)
                    # Get names for 'inputs_or'
                    or_names = arg_names.get('inputs_or', [])
                    if i < len(or_names) and isinstance(or_names[i], list):
                        inputs_or_names.append(or_names[i])
                    else:
                        inputs_or_names.append([None] * len(group))

            # Handle 'wait_outputs' and 'finish_flags' (for _graph_call only)
            wait_outputs_or = []
            wait_outputs_or_names = []
            finish_flags_or = []
            finish_flags_or_names = []
            
            if node['type'] == 'graph_call':
                if 'wait_outputs' in kwargs:
                    wait_outputs_or.append(kwargs['wait_outputs'])
                    names = arg_names.get('wait_outputs', [])
                    if not isinstance(names, list): names = [None] * len(kwargs['wait_outputs'])
                    wait_outputs_or_names.append(names)
                    
                if 'wait_outputs_or' in kwargs:
                    for i, group in enumerate(kwargs['wait_outputs_or']):
                        wait_outputs_or.append(group)
                        or_names = arg_names.get('wait_outputs_or', [])
                        if i < len(or_names) and isinstance(or_names[i], list):
                            wait_outputs_or_names.append(or_names[i])
                        else:
                            wait_outputs_or_names.append([None] * len(group))
                
                # Handle finish_flags
                if 'finish_flags' in kwargs:
                    finish_flags_or.append(kwargs['finish_flags'])
                    names = arg_names.get('finish_flags', [])
                    if not isinstance(names, list): names = [None] * len(kwargs['finish_flags'])
                    finish_flags_or_names.append(names)
                    
                if 'finish_flags_or' in kwargs:
                    for i, group in enumerate(kwargs['finish_flags_or']):
                        finish_flags_or.append(group)
                        or_names = arg_names.get('finish_flags_or', [])
                        if i < len(or_names) and isinstance(or_names[i], list):
                            finish_flags_or_names.append(or_names[i])
                        else:
                            finish_flags_or_names.append([None] * len(group))

            # Resolve input names and link outputs
            resolved_inputs_or = []
            for group_idx, group in enumerate(inputs_or):
                resolved_group = []
                group_names = inputs_or_names[group_idx] if group_idx < len(inputs_or_names) else []
                
                for item_idx, item in enumerate(group):
                    item_name_hint = group_names[item_idx] if item_idx < len(group_names) else None
                    item, device = _unwrap_input_attribute(item)
                    
                    # Try to resolve Placeholder to OutputProxy using name hint
                    # Only resolve if NOT a graph_call input (graph_call inputs should remain Placeholders)
                    if isinstance(item, Placeholder) and item_name_hint:
                         if node['type'] != 'graph_call':
                             target_obj = self.name_to_obj_map.get(item_name_hint)
                             if isinstance(target_obj, OutputProxy):
                                 item = target_obj

                    # Create Dependency object
                    is_graph_input = (node['type'] == 'graph_call')
                    name = self._resolve_dependency_name(item, nodes, current_node=node, name_hint=item_name_hint, is_graph_input=is_graph_input)
                    
                    # Determine source and source_output
                    source = "unknown"
                    source_output = None
                    
                    if isinstance(item, OutputProxy):
                        producer_call_id = item.call_id
                        if producer_call_id in nodes:
                            producer_node = nodes[producer_call_id]
                            source = self._format_consumer_info(producer_node)
                            
                            # Link outputs
                            consumer_info = self._format_consumer_info(node)
                            nodes[producer_call_id]['outputs'][item.output_index].append(consumer_info)
                            
                            # Get variable name if available
                            var_name = self.output_name_map.get(producer_call_id, {}).get(item.output_index, "")
                            source_output = var_name if var_name else f"Output_{item.output_index}"
                    elif isinstance(item, Placeholder):
                         source = name # Use resolved name
                    else:
                         source = str(item)

                    dep = Dependency(
                        source=source,
                        source_output=source_output,
                        local_name=name,
                        device=device,
                    )
                    resolved_group.append(dep)
                resolved_inputs_or.append(resolved_group)
            node['inputs_or'] = resolved_inputs_or

            # Resolve wait_outputs names and link outputs (only for graph_call)
            if node['type'] == 'graph_call':
                resolved_wait_outputs_or = []
                for group_idx, group in enumerate(wait_outputs_or):
                    resolved_group = []
                    group_names = wait_outputs_or_names[group_idx] if group_idx < len(wait_outputs_or_names) else []
                    
                    for item_idx, item in enumerate(group):
                        item_name_hint = group_names[item_idx] if item_idx < len(group_names) else None
                        item, device = _unwrap_input_attribute(item)
                        
                        # Try to resolve Placeholder to OutputProxy using name hint
                        if isinstance(item, Placeholder) and item_name_hint:
                             target_obj = self.name_to_obj_map.get(item_name_hint)
                             if isinstance(target_obj, OutputProxy):
                                 item = target_obj

                        name = self._resolve_dependency_name(item, nodes, current_node=node, name_hint=item_name_hint, is_graph_input=False)
                        
                        source = "unknown"
                        source_output = None
                        
                        if isinstance(item, OutputProxy):
                            producer_call_id = item.call_id
                            if producer_call_id in nodes:
                                producer_node = nodes[producer_call_id]
                                source = self._format_consumer_info(producer_node)
                                
                                consumer_info = self._format_consumer_info(node)
                                nodes[producer_call_id]['outputs'][item.output_index].append(consumer_info)
                                
                                var_name = self.output_name_map.get(producer_call_id, {}).get(item.output_index, "")
                                source_output = var_name if var_name else f"Output_{item.output_index}"
                        elif isinstance(item, Placeholder):
                             source = name
                        else:
                             source = str(item)
                             
                        dep = Dependency(
                            source=source,
                            source_output=source_output,
                            local_name=name,
                            device=device,
                        )
                        resolved_group.append(dep)
                    resolved_wait_outputs_or.append(resolved_group)
                node['wait_outputs_or'] = resolved_wait_outputs_or
                
                # Resolve finish_flags names and link outputs (only for graph_call)
                resolved_finish_flags_or = []
                for group_idx, group in enumerate(finish_flags_or):
                    resolved_group = []
                    group_names = finish_flags_or_names[group_idx] if group_idx < len(finish_flags_or_names) else []
                    
                    for item_idx, item in enumerate(group):
                        item_name_hint = group_names[item_idx] if item_idx < len(group_names) else None
                        item, device = _unwrap_input_attribute(item)
                        
                        # Try to resolve Placeholder to OutputProxy using name hint
                        if isinstance(item, Placeholder) and item_name_hint:
                             target_obj = self.name_to_obj_map.get(item_name_hint)
                             if isinstance(target_obj, OutputProxy):
                                 item = target_obj

                        name = self._resolve_dependency_name(item, nodes, current_node=node, name_hint=item_name_hint, is_graph_input=False)
                        
                        source = "unknown"
                        source_output = None
                        
                        if isinstance(item, OutputProxy):
                            producer_call_id = item.call_id
                            if producer_call_id in nodes:
                                producer_node = nodes[producer_call_id]
                                source = self._format_consumer_info(producer_node)
                                
                                consumer_info = self._format_consumer_info(node)
                                nodes[producer_call_id]['outputs'][item.output_index].append(consumer_info)
                                
                                var_name = self.output_name_map.get(producer_call_id, {}).get(item.output_index, "")
                                source_output = var_name if var_name else f"Output_{item.output_index}"
                        elif isinstance(item, Placeholder):
                             source = name
                        else:
                             source = str(item)
                             
                        dep = Dependency(
                            source=source,
                            source_output=source_output,
                            local_name=name,
                            device=device,
                        )
                        resolved_group.append(dep)
                    resolved_finish_flags_or.append(resolved_group)
                node['finish_flags_or'] = resolved_finish_flags_or

        # 3. Create structured nodes
        for call_id, node in nodes.items():
            # Global Parameters
            global_params = []
            if 'global_parameters' in node['original_call']['kwargs']:
                params = node['original_call']['kwargs']['global_parameters']
                for p in params:
                    if isinstance(p, tuple) and len(p) == 1:
                        p = p[0]
                    p_name = self.variable_name_map.get(id(p), str(p))
                    global_params.append(GlobalParameterInfo(name=p_name, params=p))
            
            # Batching Strategy
            # 仅支持 BatchingStrategy 枚举：BatchingStrategy.DynamicBatching
            # 运行时参数（max_batch_size / max_wait_ms）从 config.yaml 的
            # dynamic_batching 节点读取，不存储在图结构中。
            batching_strategy = None
            call_kwargs = node['original_call']['kwargs']
            bs = call_kwargs.get('batching_strategy')
            if bs is not None:
                if isinstance(bs, BatchingStrategy):
                    batching_strategy = BatchingStrategyInfo(name=bs.name)
                else:
                    # 兜底：str(bs) 方式（向后兼容）
                    batching_strategy = BatchingStrategyInfo(name=str(bs))
            
            # Load Balance
            load_balance = None
            if 'load_balance' in node['original_call']['kwargs']:
                lb = node['original_call']['kwargs']['load_balance']
                lb_details = asdict(lb) if hasattr(lb, '__dataclass_fields__') else vars(lb) if hasattr(lb, '__dict__') else {}
                load_balance = LoadBalanceInfo(name=type(lb).__name__, details=lb_details)

            # Outputs
            outputs = {}
            output_num = node['original_call'].get('output_num', 0)
            for idx in range(output_num):
                consumers = node['outputs'].get(idx, [])
                var_name = self.output_name_map.get(call_id, {}).get(idx, "")
                unique_consumers = list(dict.fromkeys(consumers))
                outputs[idx] = (var_name, unique_consumers)

            # Name maps (key renaming before/after forward or graph_call)
            kwargs = node['original_call']['kwargs']
            iface_input_name_map = kwargs.get('input_name_map', {}) or {}
            iface_output_name_map = kwargs.get('output_name_map', {}) or {}
            iface_name_map_pairs = list(kwargs.get('name_map_pairs', []) or [])
            iface_activate_by_count = dict(kwargs.get('activate_by_count', {}) or {})
            iface_passthrough_keys = dict(kwargs.get('passthrough_keys', {}) or {})
            iface_config = dict(kwargs.get('config', {}) or {})
            gc_wait_output_name_map = kwargs.get('wait_output_name_map', {}) or {}
            gc_finish_flag_name_map = kwargs.get('finish_flag_name_map', {}) or {}

            # Resolve activate_by_count 动态形态：把 OutputProxy/Placeholder 值替换为
            # Dependency(local_name=count字段裸名)，供 CompiledGraph.slot_dynamic_count 用。
            # 静态 int 原样保留。count 字段名取 AST 变量名（用户书写的变量名）。
            # 契约：动态 count 字段必须同时出现在 inputs_or 里（成为桶的 slot），
            # 这样桶才会等它到达；本处只负责把"哪个字段是 count"记成 Dependency。
            if iface_activate_by_count:
                abc_arg_pairs = node['original_call'].get('arg_names', {}).get('activate_by_count', {})
                if not isinstance(abc_arg_pairs, dict):
                    abc_arg_pairs = {}
                def resolve_count(value, name):
                    if isinstance(value, int) and not isinstance(value, bool):
                        return int(value)
                    if isinstance(value, (list, tuple)):
                        names = name if isinstance(name, (list, tuple)) else []
                        resolved = []
                        for index, item in enumerate(value):
                            item_name = names[index] if index < len(names) else None
                            term = resolve_count(item, item_name)
                            if term is not None:
                                resolved.append(term)
                        return resolved
                    if name:
                        return Dependency(
                            source="activate_by_count",
                            source_output=None,
                            local_name=str(name),
                        )
                    return None

                resolved_abc = {}
                for trig_key, val in iface_activate_by_count.items():
                    resolved = resolve_count(val, abc_arg_pairs.get(trig_key))
                    if resolved is not None:
                        resolved_abc[trig_key] = resolved
                iface_activate_by_count = resolved_abc

            if node['type'] == 'interface':
                interface_node = InterfaceNode(
                    role=node['role'],
                    interface_name=node['method'],
                    inputs_or=node['inputs_or'],
                    outputs=outputs,
                    global_parameters=global_params,
                    batching_strategy=batching_strategy,
                    load_balance=load_balance,
                    input_name_map=iface_input_name_map,
                    output_name_map=iface_output_name_map,
                    name_map_pairs=iface_name_map_pairs,
                    activate_by_count=iface_activate_by_count,
                    passthrough_keys=iface_passthrough_keys,
                    config=iface_config,
                )
                # 多 call site 同 (role, interface) 合并——name_map 系列取并集，
                # 冲突 key 以后注册的 call 为准；name_map_pairs 列表去重并集。
                #   call A: 无任何 name_map（per-frame text_emb 路径）
                #   call B: input_name_map={"full_text_ids": "input_ids"},
                #           name_map_pairs=["full_text_ids->input_ids:text_emb->full_text_emb"]
                # → 合并后两 call 都生效；runtime 按本次 input 实际带的 key 决定
                #   触发 pair 中的哪条规则。（activate_by_count 不并集：同 interface
                #   多 call site 各自的数量阈值由各自的 inputs_or 表达，不混。）
                existing = graph.interface_nodes.get(interface_node.full_name)
                if existing is not None:
                    merged_input_name_map = dict(existing.input_name_map or {})
                    merged_input_name_map.update(iface_input_name_map or {})

                    merged_output_name_map = dict(existing.output_name_map or {})
                    merged_output_name_map.update(iface_output_name_map or {})

                    # name_map_pairs：列表去重并集（保留首次出现顺序）。
                    seen_rules: Set[str] = set()
                    merged_pairs: List[str] = []
                    for rule in (existing.name_map_pairs or []) + iface_name_map_pairs:
                        if rule not in seen_rules:
                            seen_rules.add(rule)
                            merged_pairs.append(rule)

                    merged_passthrough = dict(existing.passthrough_keys or {})
                    merged_passthrough.update(iface_passthrough_keys or {})

                    merged_config = dict(existing.config or {})
                    merged_config.update(iface_config or {})

                    interface_node.input_name_map = merged_input_name_map
                    interface_node.output_name_map = merged_output_name_map
                    interface_node.name_map_pairs = merged_pairs
                    interface_node.passthrough_keys = merged_passthrough
                    interface_node.config = merged_config
                graph.interface_nodes[interface_node.full_name] = interface_node
                graph.all_nodes.append(interface_node)
            else:
                graph_call_node = GraphCallNode(
                    role=node['role'],
                    call_name=node['graph_call_name'],
                    inputs_or=node['inputs_or'],
                    wait_outputs_or=node.get('wait_outputs_or', []),
                    finish_flags_or=node.get('finish_flags_or', []),
                    outputs=outputs,  # graph_call 节点也携带 outputs，供 BFS/可达性分析穿越
                    input_name_map=iface_input_name_map,
                    wait_output_name_map=gc_wait_output_name_map,
                    finish_flag_name_map=gc_finish_flag_name_map,
                    activate_by_count=iface_activate_by_count,
                )
                graph.graph_call_nodes[graph_call_node.full_name] = graph_call_node
                graph.all_nodes.append(graph_call_node)
        
        # Validate global parameters
        # self._validate_global_parameters(graph)
        
        # Detect diamond dependencies
        self._detect_diamond_dependencies(graph)
        
        return graph

    def _parse_and_print_graph(self):
        print("\n=== Graph Execution Trace ===")

        # Group nodes by role
        nodes_by_role = defaultdict(list)
        for node in self.structured_graph.all_nodes:
            nodes_by_role[node.role].append(node)

        # Print by role
        for role_name, nodes in nodes_by_role.items():
            print(f"\nRole: {role_name}")
            for node in nodes:
                # Header
                if isinstance(node, GraphCallNode):
                    header = f"  Graph Call: {node.call_name}"
                else:
                    header = f"  Interface: {node.interface_name}"
                print(f"\n{header}")

                # Inputs
                if node.inputs_or:
                    # Format dependencies for display
                    formatted_inputs = []
                    for group in node.inputs_or:
                        formatted_group = [d.local_name for d in group]
                        formatted_inputs.append(formatted_group)
                    print(f"    inputs_or: {formatted_inputs}")

                # Wait Outputs (only for graph_call)
                if isinstance(node, GraphCallNode) and node.wait_outputs_or:
                    formatted_wait = []
                    for group in node.wait_outputs_or:
                        formatted_group = [d.local_name for d in group]
                        formatted_wait.append(formatted_group)
                    print(f"    wait_outputs_or: {formatted_wait}")

                # Global Parameters
                if hasattr(node, 'global_parameters') and node.global_parameters:
                    formatted_params = {}
                    for gp in node.global_parameters:
                        formatted_params[gp.name] = gp.params
                    print(f"    global_parameters: {formatted_params}")

                # Batching Strategy
                if hasattr(node, 'batching_strategy') and node.batching_strategy:
                    print(f"    batching_strategy: {node.batching_strategy.name}")

                # Load Balance
                if hasattr(node, 'load_balance') and node.load_balance:
                    print(f"    load_balance: {node.load_balance.name} {node.load_balance.details}")

                # Outputs
                if hasattr(node, 'outputs') and node.outputs:
                    print("    outputs:")
                    for idx, (var_name, consumers) in node.outputs.items():
                        var_info = f" [{var_name}]" if var_name else ""
                        print(f"      Output {idx}{var_info}: consumed by {consumers}")

                # Diamond Sources
                if hasattr(node, 'diamond_sources') and node.diamond_sources:
                    print("    diamond_sources:")
                    for d in node.diamond_sources:
                        print(f"      - {node.full_name} -> {d['consumer']} ({d['or_group_index']})")

        # Print Summary of Diamond Dependencies
        print("\n=== Diamond Dependencies Summary ===")

        diamond_count = 0
        for node in self.structured_graph.all_nodes:
            if not hasattr(node, 'diamond_sources') or not node.diamond_sources:
                continue
            for d in node.diamond_sources:
                diamond_count += 1
                print(f"\nDiamond Source: {node.full_name}")
                print(f"  -> Consumer:     {d['consumer']}")
                print(f"  -> OR Group:     {d['or_group_index']}")
                paths = d.get('paths', [])
                if paths:
                    print(f"  -> Fork Paths ({len(paths)}):")
                    for p in paths:
                        print(f"       {p}")

        if diamond_count == 0:
            print("No diamond dependencies detected.")
        else:
            print(f"\nTotal: {diamond_count} diamond(s) detected.")


    def _get_or_group_dependencies(self, target_node, or_group: str) -> list:
        """
        获取目标节点指定 OR group 的所有依赖项。

        Returns:
            List of (source_full_name, field_name) 元组，其中：
            - source_full_name: dep.source（完整路径，如 "role.interface.name.var"）
            - field_name: 该依赖在下游接收侧使用的字段名：
                优先取 dep.local_name 的最后一段（去掉 "role.interface.name." 前缀），
                其次取 dep.source_output，最后从 dep.source 路径的最后一段提取。
                这样对来自 GraphCallNode（source 路径末尾即变量名）的依赖也能正确返回字段名。
        """
        if or_group is None:
            return []

        def _field_name(dep: "Dependency") -> str:
            """从 dep 中提取字段名（下游本地使用的 key）。"""
            if dep.source_output:
                return dep.source_output
            # local_name 可能是 "role.interface.name.var" 完整路径，取最后一段
            if dep.local_name:
                return dep.local_name.split('.')[-1]
            # 兜底：source 路径的最后一段（如 "entry.graph_call.send_request.text" → "text"）
            return dep.source.split('.')[-1] if dep.source else "default"

        deps = []

        try:
            if isinstance(or_group, str) and '_' in or_group:
                group_type, group_num = or_group.split('_', 1)
                group_num = int(group_num)

                if group_type == "input" and hasattr(target_node, 'inputs_or'):
                    if group_num < len(target_node.inputs_or):
                        for dep in target_node.inputs_or[group_num]:
                            deps.append((dep.source, _field_name(dep)))

                elif group_type == "wait" and isinstance(target_node, GraphCallNode):
                    if target_node.wait_outputs_or and group_num < len(target_node.wait_outputs_or):
                        for dep in target_node.wait_outputs_or[group_num]:
                            deps.append((dep.source, _field_name(dep)))

                elif group_type == "finish" and isinstance(target_node, GraphCallNode):
                    if target_node.finish_flags_or and group_num < len(target_node.finish_flags_or):
                        for dep in target_node.finish_flags_or[group_num]:
                            deps.append((dep.source, _field_name(dep)))
        except (ValueError, IndexError):
            pass

        return deps

    def analyze_downstream(
        self,
        source_role: str,
        source_interface: str,
        output_keys: List[str],
        parent_dependence_targets: Optional[List[DependencyTargetInfo]] = None,
        root_path: str = "",
        active_graph_call_name: Optional[str] = None,
    ) -> Tuple[List[DownstreamPlan], List[DependencyTargetInfo]]:
        # 返回:
        #   plans: 每个直接下游一个 DownstreamPlan (plan.target 是 DownstreamTarget)
        #   diamond_reach_targets: 本次分析中所有菱形汇聚点的 flat 列表 (DependencyTargetInfo)
        """
        综合分析下游可触发目标，结合菱形依赖进行 key 分配。

        与原先分离调用 analyze_downstream_merge + analyze_downstream_diamond 相比，
        本函数将两步合并，并在触发判断阶段就引入菱形感知逻辑，实现更精确的 key 分配：

        ── 三种情况 ──────────────────────────────────────────────────────────────
        A. 菱形起点（source = 当前节点，sink = consumer_name）：
           当前节点是某个菱形的"分叉起点"，且 consumer_name 是该菱形的汇聚点。
           触发条件：output_keys 包含当前节点能向 consumer_node 该 OR group 提供的字段子集
                     （dep.source == source_name 的那些字段），不要求其他上游的字段也在。
           input_keys：只记录当前节点能提供的字段（局部匹配，diamond_partial_match=True）。

        B. 菱形 pre-sink（当前节点是菱形路径最后一跳，直连到汇聚点）：
           当前节点的某个 consumer 是菱形 sink，且当前节点在该菱形路径上但不是 source。
           触发条件：output_keys 包含本节点向该 consumer OR group 提供的字段（同样局部匹配）。
           input_keys：只记录当前节点能提供的字段（diamond_partial_match=True）。

        C. 普通节点（不参与菱形，或与 sink 的路径无关）：
           触发条件：OR group 所有字段都在 output_keys 中（全匹配）。
           input_keys：该 OR group 全部字段（diamond_partial_match=False）。

        ── 参数 ────────────────────────────────────────────────────────────────
        Args:
            source_role:               当前角色名
            source_interface:          当前接口名
            output_keys:               本次输出的 key 列表
            parent_dependence_targets: 父级依赖目标（用于计算 inheritance_reaches）
            root_path:                 菱形路径追踪的根路径前缀
            active_graph_call_name:    本次请求链路所属的 graph_call name（顶层
                                       ``meta.graph_call.name``）。非 None 时，
                                       fanout 到 ``GraphCallNode`` consumer 时会
                                       过滤掉 ``call_name`` 不匹配的 graph_call，
                                       避免一帧 yield 广播给所有静态注册的
                                       graph_call consumer 导致 entry 端重复推送
                                       SSE / 接收无关字段。``None`` 表示不过滤
                                       （兼容老路径，纯 InterfaceNode 拓扑）。

        Returns:
            (plans, diamond_reach_targets)
            - plans: List[DownstreamPlan] —— 每个直接下游打包成一个 plan,携带:
                target: 下游 DependencyTargetInfo(diamond_partial_match=True 时
                        input_keys 为局部字段);
                diamond_reaches: 该下游路径上的菱形汇聚点引用列表(替代旧 idx 跳板);
                inheritance_reaches: 该下游可达的父依赖引用列表(替代旧 idx 跳板)。
            - diamond_reach_targets: 本次分析中所有菱形汇聚点的 flat 列表(去重)。
              plans.diamond_reaches 里是对这个列表中对象的**引用**;调用方若需原地
              替换(如 root_path 继承),改这个 flat 列表会立刻反映到 plans 上。
        """
        node_map = self._get_node_map()

        source_name = f"{source_role}.interface.{source_interface}"
        if source_name not in node_map:
            source_name = f"{source_role}.graph_call.{source_interface}"
            if source_name not in node_map:
                return [], []

        source_node = node_map[source_name]
        if not hasattr(source_node, 'outputs'):
            return [], []

        available_set: Set[str] = set(output_keys)
        diamond_sources: List[Dict] = getattr(source_node, 'diamond_sources', [])

        # ── 预先索引菱形信息 ────────────────────────────────────────────────────
        # 1. 当前节点作为菱形起点的菱形集合：diamond_as_source_map[(consumer_name, og)] = ds
        # 2. 当前节点是菱形路径上某个中间/pre-sink 节点的菱形集合：
        #    对 source_node.diamond_sources 中的菱形，只记录 source 是当前节点自身的
        diamond_as_source_map: Dict[Tuple[str, str], Dict] = {}
        for ds in diamond_sources:
            key = (ds["consumer"], str(ds["or_group_index"]))
            diamond_as_source_map[key] = ds

        # 遍历全图，找出"当前节点是 pre-sink"的菱形：
        # 即存在某个其他节点 X，X.diamond_sources 里有一个 diamond 的 consumer 是某个 consumer_name，
        # 且当前节点 source_name 出现在该 diamond 的 nodes_on_path 中，
        # 且该 consumer_name 就是 source_node 的某个直接下游。
        # 简化实现：直接在候选（consumer_name, or_group）的 OR group 中检查 dep.source == source_name
        # 并结合 nodes_on_path 判断 source_name 在路径上（非起点非终点）。
        # 对于 pre-sink 判断，关键是：consumer 是 source 的直接下游，且有菱形依赖将 consumer 标记为 sink。
        # 这一信息通过 consumer_node 的角色（它的 dep.source == source_name 说明 source 是它的上游）已经足够。

        # ── 找出源节点直接连接的下游 ────────────────────────────────────────────
        # 用 (consumer_name, or_group) 作为 key，避免重复
        # 值：(source_provided_fields, all_required_fields)
        # source_provided_fields: dep.source == source_name 的字段（当前节点能提供的）
        # all_required_fields:    该 OR group 所有字段（全匹配需要的）
        CandidateVal = Tuple[List[str], List[str]]  # (source_fields, all_fields)
        candidate: Dict[Tuple[str, str], CandidateVal] = {}

        def _add_candidate(consumer_node_inner, or_group_inner: str):
            """将 (consumer_name, or_group) 加入候选，计算 src_fields / all_fields。

            graph_call 隔离：当 ``active_graph_call_name`` 已知时，只有
            ``call_name`` 匹配的 ``GraphCallNode`` 才会被加入候选。其它静态注册
            但本次请求未激活的 graph_call（典型：图里同时定义 understand / auto，
            客户端只调用了 understand）会被跳过，避免发包广播污染。普通
            ``InterfaceNode`` 不受此过滤影响。
            """
            if (
                active_graph_call_name is not None
                and isinstance(consumer_node_inner, GraphCallNode)
                and consumer_node_inner.call_name != active_graph_call_name
            ):
                return
            k_inner = (consumer_node_inner.full_name, or_group_inner)
            if k_inner not in candidate:
                all_deps = self._get_or_group_dependencies(consumer_node_inner, or_group_inner)
                all_fields = [dep[1] for dep in all_deps]
                # 当前源节点能提供的字段：dep[0] 归一化后 == source_name
                src_fields = [
                    dep[1] for dep in all_deps
                    if self._extract_source_node(dep[0], node_map) == source_name
                ]
                candidate[k_inner] = (src_fields, all_fields)

        # 来源A：通过 outputs 字段正向找消费者（InterfaceNode 主路径）
        for _out_idx, (output_name, consumers) in source_node.outputs.items():
            if output_name not in available_set:
                continue
            for consumer_name in consumers:
                consumer_node = node_map.get(consumer_name)
                if consumer_node is None:
                    continue
                or_group = self._determine_consumer_or_group(
                    consumer_node, source_name, output_name
                )
                if or_group is None:
                    continue
                _add_candidate(consumer_node, or_group)

        # 来源B：扫描全图所有节点的 inputs_or，找 dep.source 以 source_name 为前缀的依赖。
        # 专门用于 GraphCallNode 通过 Placeholder 传参的情况：
        #   send_request 的 inputs=[text, round_id, ...]，下游 get_embedding.inputs_or 中
        #   dep.source="entry.graph_call.send_request.text"，即通过 source 字段反向引用。
        # 对于普通 InterfaceNode，来源A 已经覆盖，这里仅补充 outputs 为空的情况。
        if isinstance(source_node, GraphCallNode) or not source_node.outputs:
            for any_node in self.structured_graph.all_nodes:
                if any_node.full_name == source_name:
                    continue
                for grp_type, grp_list in [
                    ("input", getattr(any_node, 'inputs_or', [])),
                    ("wait",   getattr(any_node, 'wait_outputs_or', []) if isinstance(any_node, GraphCallNode) else []),
                    ("finish", getattr(any_node, 'finish_flags_or', []) if isinstance(any_node, GraphCallNode) else []),
                ]:
                    for grp_idx, group in enumerate(grp_list):
                        for dep in group:
                            extracted = self._extract_source_node(dep.source, node_map)
                            if extracted == source_name:
                                or_group = f"{grp_type}_{grp_idx}"
                                _add_candidate(any_node, or_group)
                                break  # 找到一个 dep 就够了，or_group 已确定

        # ── 对每个候选，判断角色（起点 / pre-sink / 普通）并确定触发条件 ──────
        next_roles: List[DownstreamTarget] = []

        for (consumer_name, or_group), (src_fields, all_fields) in candidate.items():
            consumer_node = node_map[consumer_name]
            og_key = (consumer_name, str(or_group))

            # 判断当前节点对这个 consumer 的角色：
            # A. 菱形起点：source_node.diamond_sources 中有该 (consumer, or_group) 的记录
            is_diamond_source = og_key in diamond_as_source_map

            # B. pre-sink（直连菱形汇聚点，但不是本菱形的起点）：
            #    检查 consumer_name 是否是某个菱形的 sink，且 source_name 在该菱形路径上但不是起点。
            #    实现：遍历全图所有节点的 diamond_sources，看是否有 consumer=consumer_name 且
            #    source_name 在 nodes_on_path 中且 source_name != diamond 的起点节点。
            is_pre_sink = False
            if not is_diamond_source:
                for any_node in self.structured_graph.all_nodes:
                    for ds in getattr(any_node, 'diamond_sources', []):
                        if (ds["consumer"] == consumer_name
                                and str(ds["or_group_index"]) == str(or_group)
                                and source_name in ds.get("nodes_on_path", set())
                                and source_name != any_node.full_name):
                            is_pre_sink = True
                            break
                    if is_pre_sink:
                        break

            if is_diamond_source or is_pre_sink:
                # 局部匹配：只检查本节点能提供的字段是否都在 output_keys 中
                if not src_fields or not set(src_fields).issubset(available_set):
                    continue  # 本节点的字段不在输出中，不触发
                input_keys = src_fields
                partial_match = True
            else:
                # 全匹配：OR group 所有字段都必须在 output_keys 中
                if not set(all_fields).issubset(available_set):
                    continue
                input_keys = all_fields
                partial_match = False

            is_graph_call = isinstance(consumer_node, GraphCallNode)
            parts = consumer_name.split('.')
            role = parts[0] if len(parts) > 0 else ""
            iface = parts[2] if len(parts) >= 3 else ""

            target_info = DownstreamTarget(
                role=role,
                interface=iface,
                is_graph_call=is_graph_call,
                input_keys=input_keys,
                diamond_partial_match=partial_match,
                or_group=str(or_group),
            )
            next_roles.append(target_info)

        # ── 菱形终点列表（去重）和 diamond_target_idxs_list ──────────────────
        convergence_map: Dict[Tuple[str, str], int] = {}
        diamond_reach_targets: List[DependencyTargetInfo] = []

        for ds in diamond_sources:
            consumer_full = ds["consumer"]
            og = str(ds["or_group_index"])
            key = (consumer_full, og)
            if key not in convergence_map:
                parts = consumer_full.split('.')
                c_node = node_map.get(consumer_full)
                t = DependencyTargetInfo(
                    role=parts[0] if len(parts) > 0 else "",
                    interface=parts[2] if len(parts) >= 3 else "",
                    is_graph_call=isinstance(c_node, GraphCallNode) if c_node else False,
                    root_path=root_path,
                    parent_path=root_path,
                    # 汇聚点应等齐多少份控制信号（间接路径中 sink 的不同直接前驱数）
                    expected_ctrl_count=int(ds.get("indirect_branch_count", 0) or 0),
                )
                convergence_map[key] = len(diamond_reach_targets)
                diamond_reach_targets.append(t)

        # ── 菱形汇聚点继承(per-frame 分桶版本) ─────────────────────────────
        # 改造前(共享桶):无条件用 parent_dep 替换 diamond_reach,使所有帧共享
        # 同一个 root_path/expend_path_list,实现"跨帧累积"语义。
        #
        # 改造后(per-frame 分桶):**保留** parent_dep 的非帧字段(role/interface/
        # ip/port/path_owner 等图层静态属性 + ECC——ECC 反映**菱形 source 那一层**
        # 算出的多间接路径数,沿链路传下来要保持;本层 dr 的 ECC 只反映本节点
        # 视角下的菱形,不一定包含 source 层的所有 pre-sink),**替换** root_path
        # 用本帧专属的、**新建**空 expend_path_list。
        #   1. dep_meta key 含本帧 frame_idx,自动按帧分桶
        #   2. expend_path_list 跨帧不污染(每帧各自从空开始 append)
        #   3. ECC 取 max(inherited, dr):多 pre-sink 时凑齐份数才触发,
        #      单 pre-sink 时 ECC=1 单条 ctrl 就触发,等价子集判据。
        #      取 max 是为了:同源嵌套外层(如 diamond_nested_same_source)入站
        #      ECC=2 必须保留,本层 dr 计算可能漏掉某条 path 时取大者兜底。
        # 调用方对 flat 列表做原地替换,plans 引用立即可见。
        import dataclasses
        if parent_dependence_targets:
            parent_dep_key_map: Dict[str, DependencyTargetInfo] = {
                p.gen_key(): p for p in parent_dependence_targets
            }
            for dri, dr in enumerate(diamond_reach_targets):
                inherited = parent_dep_key_map.get(dr.gen_key())
                if inherited is not None:
                    diamond_reach_targets[dri] = dataclasses.replace(
                        inherited,
                        root_path=dr.root_path,
                        parent_path=dr.root_path,
                        expend_path_list=[],
                        expected_ctrl_count=max(
                            inherited.expected_ctrl_count,
                            dr.expected_ctrl_count,
                        ),
                    )

        diamond_target_idxs_list: List[List[int]] = []
        for target_info in next_roles:
            prefix = "graph_call" if target_info.is_graph_call else "interface"
            target_full = f"{target_info.role}.{prefix}.{target_info.interface}"
            my_idxs: List[int] = []
            for ds in diamond_sources:
                consumer_full = ds["consumer"]
                og = str(ds["or_group_index"])
                key = (consumer_full, og)
                nodes_on_path: Set[str] = ds.get("nodes_on_path", set())
                if (target_full in nodes_on_path
                        and target_full != source_name
                        and target_full != consumer_full):
                    conv_idx = convergence_map.get(key)
                    if conv_idx is not None and conv_idx not in my_idxs:
                        my_idxs.append(conv_idx)
            diamond_target_idxs_list.append(my_idxs)

        # ── 父依赖可达性（inheritance_reach_idxs_list） ─────────────────────
        if parent_dependence_targets:
            inheritance_reach_idxs_list = self.analyze_target_reachable(
                next=next_roles,
                target=parent_dependence_targets,
            )
        else:
            inheritance_reach_idxs_list = [[] for _ in next_roles]

        # ── 打包成 DownstreamPlan 列表 ─────────────────────────────────────
        # 旧 4-tuple 里 diamond_target_idxs_list / inheritance_reach_idxs_list 是
        # idx 跳板;这里直接解引用成 DependencyTargetInfo 列表,调用方无须二次查表。
        # 注意 diamond_reaches 仍指向 diamond_reach_targets flat 列表里的同一对象,
        # 调用方对 flat 列表做原地替换(如 root_path 继承)会立刻反映到 plans 上。
        parents = parent_dependence_targets or []
        plans: List[DownstreamPlan] = [
            DownstreamPlan(
                target=target,
                diamond_reaches=[diamond_reach_targets[i] for i in dt_idxs],
                inheritance_reaches=[parents[i] for i in inh_idxs],
            )
            for target, dt_idxs, inh_idxs in zip(
                next_roles, diamond_target_idxs_list, inheritance_reach_idxs_list
            )
        ]
        return plans, diamond_reach_targets

    def _get_node_map(self) -> Dict[str, Any]:
        """缓存并返回 full_name -> node 的映射字典。"""
        node_map = getattr(self, '_node_map', None)
        if node_map is None:
            node_map = {node.full_name: node for node in self.structured_graph.all_nodes}
            self._node_map = node_map
        return node_map

    def _get_reachability_cache(self) -> Dict[str, Set[str]]:
        """
        构建并缓存全图可达性表：reachability[src] = {所有从 src 出发可到达的节点名}。

        支持有环图：BFS 时用 visited 集合防止重复访问同一节点，
        环路中已访问过的节点不会再次入队，因此不会死循环。

        时间复杂度：O(V + E)（每个节点/边只访问一次）。
        结果被缓存在 self._reachability_cache，后续调用直接返回。
        """
        cache = getattr(self, '_reachability_cache', None)
        if cache is not None:
            return cache

        node_map = self._get_node_map()

        # 构建邻接表：adjacency[node_name] = [直接下游 node_name, ...]
        # 边的语义：数据/控制从 src 流向 dst（有向图，表示执行顺序）
        #
        # 来源1: outputs 字段（producer → consumer）
        #   适用于所有普通接口节点。producer.outputs 记录消费者列表，正向建边。
        #
        # 来源2: 只从 inputs_or 的 dep.source 反向建边（producer → 当前节点）
        #   【不包含 wait_outputs_or / finish_flags_or】
        #   - wait_outputs_or / finish_flags_or 的 dep.source 是上游节点，
        #     上游→graph_call 的边已由上游的 outputs 字段在来源1中建立，
        #     不需要也不应从 graph_call 侧再次建这条边方向的路径。
        #   - inputs_or 中来自 graph_call 的 dep.source，对于下游接口节点需要建
        #     graph_call → 下游接口 的边（覆盖 placeholder 传参路径）。
        #
        adjacency: Dict[str, List[str]] = {name: [] for name in node_map}
        for name, node in node_map.items():
            # 来源1: outputs 正向边
            if hasattr(node, 'outputs'):
                for _idx, (_out_name, consumers) in node.outputs.items():
                    for c in consumers:
                        if c in adjacency:
                            adjacency[name].append(c)
            # 来源2: 只从 inputs_or 反向建边（不包含 wait_outputs_or / finish_flags_or）
            for group in getattr(node, 'inputs_or', []):
                for dep in group:
                    src = self._extract_source_node(dep.source, node_map)
                    if src is not None and src in adjacency and name not in adjacency[src]:
                        adjacency[src].append(name)

        # 对每个节点做 BFS，收集其所有可达节点（含自身）
        # 有环图中 visited 天然阻止重复访问，不会死循环
        cache: Dict[str, Set[str]] = {}
        for start in node_map:
            reachable: Set[str] = set()
            queue: List[str] = [start]
            while queue:
                curr = queue.pop(0)
                if curr in reachable:
                    continue
                reachable.add(curr)
                for nxt in adjacency.get(curr, []):
                    if nxt not in reachable:
                        queue.append(nxt)
            cache[start] = reachable

        self._reachability_cache = cache
        return cache

    def get_loadbalance_strategy(self, role: str, interface: str) -> "LoadBalance":
        """
        返回指定 role + interface 的负载均衡策略实例（``graph_define.LoadBalance``）。
        若未设置则默认返回 ``RoundRobinLoadBalance()``。
        """
        node_map = self._get_node_map()
        # 先尝试 interface，再尝试 graph_call
        for prefix in ("interface", "graph_call"):
            node = node_map.get(f"{role}.{prefix}.{interface}")
            if node is not None:
                if hasattr(node, 'load_balance') and node.load_balance is not None:
                    return _lb_info_to_instance(node.load_balance)
                break
        return RoundRobinLoadBalance()

    def get_batching_strategy(self, role: str, interface: str) -> "BatchingStrategy":
        """
        返回指定 role + interface 的批处理策略。
        若未设置则默认返回 NoBatching。
        """
        node_map = self._get_node_map()
        for prefix in ("interface", "graph_call"):
            node = node_map.get(f"{role}.{prefix}.{interface}")
            if node is not None:
                if hasattr(node, 'batching_strategy') and node.batching_strategy is not None:
                    bs_name = node.batching_strategy.name
                    try:
                        from omni_flow.control_flow.graph.graph_define import BatchingStrategy
                        # 去掉 "BatchingStrategy." 前缀（如果存在）
                        if bs_name.startswith("BatchingStrategy."):
                            bs_name = bs_name[len("BatchingStrategy."):]
                        return BatchingStrategy[bs_name]
                    except KeyError:
                        pass
                break
        from omni_flow.control_flow.graph.graph_define import BatchingStrategy
        return BatchingStrategy.NoBatching

    def get_interface_name_maps(
        self,
        role: str,
        interface: str,
    ) -> "Tuple[Dict[str, str], Dict[str, str]]":
        """
        返回指定 interface 节点的 (input_name_map, output_name_map)。
        若节点不存在或未设置，则返回空字典。

        Args:
            role:      角色名
            interface: 接口名

        Returns:
            (input_name_map, output_name_map)
        """
        node_map = self._get_node_map()
        node = node_map.get(f"{role}.interface.{interface}")
        if node is None or not isinstance(node, InterfaceNode):
            return {}, {}
        return (
            getattr(node, 'input_name_map', {}) or {},
            getattr(node, 'output_name_map', {}) or {},
        )

    def get_interface_passthrough_keys(
        self,
        role: str,
        interface: str,
    ) -> "Dict[str, Dict]":
        """返回指定 interface 节点的 passthrough_keys。

        返回 dict[str, dict]：key 为参数名（input_name_map 之后的名称），value
        为属性 dict。属性：
          - return_none_if_missing (bool, 默认 False)：True 时，即使 input_params
            中没有该 key，也以 None 注入到输出。

        注入时机：在 forward 输出之后、output_name_map 之前。若 forward 输出已有
        同名 key，调用方需抛出冲突错误，避免静默覆盖。
        """
        node_map = self._get_node_map()
        node = node_map.get(f"{role}.interface.{interface}")
        if node is None or not isinstance(node, InterfaceNode):
            return {}
        return dict(getattr(node, 'passthrough_keys', {}) or {})

    def get_graph_call_name_maps(
        self,
        role: str,
        call_name: str,
    ) -> "Tuple[Dict[str, str], Dict[str, str], Dict[str, str]]":
        """
        返回指定 graph_call 节点的 (input_name_map, wait_output_name_map, finish_flag_name_map)。
        若节点不存在或未设置，则返回空字典。

        Args:
            role:      角色名
            call_name: graph_call 调用名

        Returns:
            (input_name_map, wait_output_name_map, finish_flag_name_map)
        """
        node_map = self._get_node_map()
        node = node_map.get(f"{role}.graph_call.{call_name}")
        if node is None or not isinstance(node, GraphCallNode):
            return {}, {}, {}
        return (
            getattr(node, 'input_name_map', {}) or {},
            getattr(node, 'wait_output_name_map', {}) or {},
            getattr(node, 'finish_flag_name_map', {}) or {},
        )

    def check_sequence_depency(
        self,
        source_role: str,
        source_interface: str,
        root_path: str,
    ) -> List[DependencyTargetInfo]:
        """
        返回当前 graph_call 节点（由 source_role+source_interface 标识）的所有
        SessionLoadBalance 下游接口目标列表。

        当 graph_call 发起时调用，将这些下游接口注册为序列保序目标（在
        DependencyManager 中 register_seq_unit），确保同 session 同接口的多个
        GC 之间按发起顺序串行执行。

        注意：此方法现在不再依赖 timing_mark，而是直接从图结构中查找所有以
        SessionLoadBalance 策略为负载均衡的直接下游接口。

        Args:
            source_role:      graph_call 所属的角色名（发起方）
            source_interface: graph_call 的接口名
            root_path:        用于生成唯一 root_path 的前缀字符串

        Returns:
            List[DependencyTargetInfo]: SessionLoadBalance 下游接口目标列表，
                每个元素的 root_path 已填充。
        """
        node_map = self._get_node_map()

        source_name = f"{source_role}.graph_call.{source_interface}"
        source_node = node_map.get(source_name)
        if source_node is None:
            # 也尝试 interface 节点（兼容旧调用方）
            source_name = f"{source_role}.interface.{source_interface}"
            source_node = node_map.get(source_name)
            if source_node is None:
                return []

        targets: List[DependencyTargetInfo] = []

        # 遍历图中所有节点，找出以 source_node 作为直接上游且使用 SessionLoadBalance 的接口节点
        for node in self.structured_graph.all_nodes:
            if not isinstance(node, InterfaceNode):
                continue
            # 检查该节点的 load_balance 是否为 SessionLoadBalance
            lb = getattr(node, 'load_balance', None)
            if lb is None or not _lb_info_needs_seq_ordering(lb):
                continue
            # 检查 source_node 是否是该节点的直接上游
            is_downstream = False
            for group in getattr(node, 'inputs_or', []):
                for dep in group:
                    extracted = self._extract_source_node(dep.source, node_map)
                    if extracted == source_name:
                        is_downstream = True
                        break
                if is_downstream:
                    break
            if not is_downstream:
                # 也通过 outputs 正向检查
                for _out_idx, (_out_name, consumers) in getattr(source_node, 'outputs', {}).items():
                    if node.full_name in consumers:
                        is_downstream = True
                        break
            if is_downstream:
                parts = node.full_name.split('.')
                role = parts[0] if len(parts) > 0 else ""
                iface = parts[2] if len(parts) >= 3 else ""
                targets.append(DependencyTargetInfo(
                    role=role,
                    interface=iface,
                    is_graph_call=False,
                    root_path=root_path,
                    parent_path=root_path,
                ))
        return targets

    def get_reachable_nodes_for_graph_call(
        self,
        source_role: str,
        source_interface: str,
    ) -> "Tuple[List[str], List[Tuple[str, str, List[str]]]]":
        """
        从 graph_call 节点出发，遍历全链路可达的所有接口节点，收集：

          1. ``global_param_names``：所有可达接口节点上声明的 global_parameters 名称（去重列表）。
          2. ``session_lb_nodes``：所有使用 SessionLoadBalance 的可达接口节点信息列表（去重），
             每项为 ``(role, interface, gp_names)``，其中 ``gp_names`` 是该接口节点自身声明的
             global_parameter 名称列表。

        用途：
          - graph_call 开始时，将 ``global_param_names`` 与下游 MM 地址一次传给
            ``session_global_params_lifecycle(action="acquire")``，由 MM 获取 running 锁
            并注册全部参数订阅。
          - graph_call 结束/异常时调用同一接口的 ``action="release"``，由 MM 一次
            反注册全部订阅并释放 running 锁。

        Args:
            source_role:      graph_call 所属的角色名（发起方），如 ``"entry"``。
            source_interface: graph_call 的接口名，如 ``"send_request"``。

        Returns:
            (global_param_names, session_lb_nodes)
              - global_param_names: List[str]，去重的 global_parameter 名称列表。
              - session_lb_nodes:   List[Tuple[str, str, List[str]]]，去重的
                ``(role, interface, gp_names)`` 元组列表（仅 SessionLoadBalance 接口），
                ``gp_names`` 为该接口节点自身声明的 global_parameter 名称列表。
        """
        node_map = self._get_node_map()
        reachability = self._get_reachability_cache()

        # 找到 graph_call 源节点
        source_name = f"{source_role}.graph_call.{source_interface}"
        if source_name not in node_map:
            source_name = f"{source_role}.interface.{source_interface}"
            if source_name not in node_map:
                return [], []

        # 从源节点出发的所有可达节点（含自身）
        reachable_set = reachability.get(source_name, set())

        global_param_names: List[str] = []
        seen_params: Set[str] = set()
        session_lb_nodes: List[Tuple[str, str, List[str]]] = []
        seen_lb: Set[Tuple[str, str]] = set()

        for node_full_name in reachable_set:
            node = node_map.get(node_full_name)
            if node is None or not isinstance(node, InterfaceNode):
                continue

            # 收集 global_parameters（全链路去重）
            for gp in getattr(node, 'global_parameters', []):
                if gp.name and gp.name not in seen_params:
                    seen_params.add(gp.name)
                    global_param_names.append(gp.name)

            # 收集 SessionLoadBalance 接口的 (role, interface, gp_names)
            lb = getattr(node, 'load_balance', None)
            if lb is not None and _lb_info_needs_seq_ordering(lb):
                parts = node_full_name.split('.')
                role = parts[0] if len(parts) > 0 else ""
                iface = parts[2] if len(parts) >= 3 else ""
                key = (role, iface)
                if key not in seen_lb:
                    seen_lb.add(key)
                    # 该节点自身声明的 global_parameter 名称列表
                    node_gp_names = [
                        gp.name for gp in getattr(node, 'global_parameters', [])
                        if gp.name
                    ]
                    session_lb_nodes.append((role, iface, node_gp_names))

        return global_param_names, session_lb_nodes

    def get_reachable_global_param_groups(
        self,
        source_role: str,
        source_interface: str,
    ) -> "List[Tuple[List[str], List[str]]]":
        """Group reachable parameters by their exact consumer-role set.

        Physical parameter names own storage isolation. Session state only
        has one caller-provided identity. Grouping keeps subscriptions targeted
        (for example, Thinker pages are not preloaded into Talker) without
        deriving role-specific session IDs.
        """

        node_map = self._get_node_map()
        source_name = f"{source_role}.graph_call.{source_interface}"
        if source_name not in node_map:
            source_name = f"{source_role}.interface.{source_interface}"
            if source_name not in node_map:
                return []
        reachable_set = self._get_reachability_cache().get(source_name, set())
        usage: Dict[str, Set[str]] = {}
        for node_full_name in reachable_set:
            node = node_map.get(node_full_name)
            if node is None or not isinstance(node, InterfaceNode):
                continue
            names = {
                gp.name for gp in getattr(node, 'global_parameters', [])
                if gp.name
            }
            if not names:
                continue
            role = node_full_name.split('.', 1)[0]
            for name in names:
                consumers = usage.setdefault(name, set())
                if role:
                    consumers.add(role)

        by_consumers: Dict[Tuple[str, ...], List[str]] = {}
        for name, consumers in usage.items():
            roles = tuple(sorted(consumers))
            by_consumers.setdefault(roles, []).append(name)
        return [
            (sorted(names), list(roles))
            for roles, names in sorted(by_consumers.items(), key=lambda item: item[0])
        ]

    def analyze_target_reachable(
        self,
        next: List[Union[DownstreamTarget, DependencyTargetInfo]],
        target: List[Union[DownstreamTarget, DependencyTargetInfo]],
    ) -> List[List[int]]:
        """
        对 next 列表中的每个元素，返回 target 列表中哪些目标可以通过该下游节点到达。

        用于：
        - 继承父依赖（inheritance_reach_idxs_list）：判断哪些上游依赖（parent_dependence_targets）
          可通过当前的某个下游节点传达到终点；
        - 序列依赖传播（sequence_reach_targets_idxs_list）：判断哪些序列依赖目标
          可通过当前的某个下游节点到达。

        实现策略：
          使用 _get_reachability_cache() 预计算的全图可达性表（每个节点只 BFS 一次），
          运行时查询退化为 O(1) set 成员判断。
          有环图由 BFS visited 集合保证正确性，不会死循环。

        Args:
            next:   analyze_downstream_merge 返回的直接下游列表
            target: 需要判断可达性的目标列表（如父依赖或序列依赖）

        Returns:
            与 next 等长的列表，每个元素是 int 列表（target 中可达的下标）。
        """
        if not target:
            return [[] for _ in next]

        # 使用预计算的全图可达性缓存，支持有环图且 O(1) 查询
        reachability = self._get_reachability_cache()

        # 构建 target 的 full_name 列表
        target_full_names: List[str] = []
        for t in target:
            prefix = "graph_call" if t.is_graph_call else "interface"
            target_full_names.append(f"{t.role}.{prefix}.{t.interface}")

        result: List[List[int]] = []
        for next_info in next:
            prefix = "graph_call" if next_info.is_graph_call else "interface"
            next_full = f"{next_info.role}.{prefix}.{next_info.interface}"

            # reachability[next_full] 已包含从 next_full 出发所有可达节点（含自身）
            reachable_set = reachability.get(next_full, set())
            reachable_idxs: List[int] = [
                t_idx for t_idx, t_full in enumerate(target_full_names)
                if t_full in reachable_set
            ]
            result.append(reachable_idxs)

        return result

    def needs_seq_ordering(self, role: str, interface: str) -> bool:
        """判断某个接口（interface 或 graph_call）是否需要跨 GC 序列保序。

        新的判定逻辑（不再依赖 timing_mark/timing_check）：
          - **接口**：使用 SessionLoadBalance 策略时需要序列保序，因为同一 session 的
            多次请求会路由到同一实例，必须按序处理。
          - **graph_call 的 endpoint（回调接口）**：接收 graph_call wait_outputs 或
            finish_flags 的接口，如果该接口使用 SessionLoadBalance，同样需要序列保序。

        简而言之：凡使用 SessionLoadBalance 的接口，或是 graph_call 节点本身（作为
        graph_call 结果回调的终点），都需要序列保序。

        实现：
          - 对于普通 interface 节点：直接检查 load_balance 是否为 SessionLoadBalance。
          - 对于 graph_call 节点：检查其 wait_outputs_or / finish_flags_or 中的任意
            上游节点（interface）是否使用 SessionLoadBalance（即该 graph_call 依赖
            SessionLoadBalance 接口的输出）。

        Args:
            role:      角色名
            interface: 接口名（interface 或 graph_call 的 name）

        Returns:
            True 表示该接口需要跨 GC 序列保序。
        """
        node_map = self._get_node_map()

        # 优先查找 interface 节点
        node = node_map.get(f"{role}.interface.{interface}")
        if node is not None:
            # 普通 interface：直接检查 SessionLoadBalance
            lb = getattr(node, 'load_balance', None)
            return lb is not None and _lb_info_needs_seq_ordering(lb)

        # 查找 graph_call 节点
        node = node_map.get(f"{role}.graph_call.{interface}")
        if node is not None and isinstance(node, GraphCallNode):
            # graph_call endpoint：检查 wait_outputs_or / finish_flags_or 中的上游
            # 是否有使用 SessionLoadBalance 的接口
            for grp_list in [node.wait_outputs_or, node.finish_flags_or]:
                for group in grp_list:
                    for dep in group:
                        src_name = self._extract_source_node(dep.source, node_map)
                        if src_name is None:
                            continue
                        src_node = node_map.get(src_name)
                        if src_node is None:
                            continue
                        if isinstance(src_node, InterfaceNode):
                            lb = getattr(src_node, 'load_balance', None)
                            if lb is not None and _lb_info_needs_seq_ordering(lb):
                                return True
        return False

    def _determine_consumer_or_group(self, consumer_node, source_name: str, output_name: str) -> Optional[str]:
        """
        确定消费者节点属于哪个 OR group（基于它从 source_name 接收 output_name）
        """
        if hasattr(consumer_node, 'inputs_or'):
            for group_idx, group in enumerate(consumer_node.inputs_or):
                for dep in group:
                    if dep.source == source_name and dep.source_output == output_name:
                        return f"input_{group_idx}"
        
        if hasattr(consumer_node, 'wait_outputs_or'):
            for group_idx, group in enumerate(consumer_node.wait_outputs_or):
                for dep in group:
                    if dep.source == source_name and dep.source_output == output_name:
                        return f"wait_{group_idx}"
        
        if hasattr(consumer_node, 'finish_flags_or'):
            for group_idx, group in enumerate(consumer_node.finish_flags_or):
                for dep in group:
                    if dep.source == source_name and dep.source_output == output_name:
                        return f"finish_{group_idx}"
        
        return None

    def classify_graph_call_keys(
        self,
        role: str,
        call_name: str,
        keys: List[str],
    ) -> Dict[str, Dict[str, Any]]:
        """
        对指定 graph_call 节点的一组输入 key，判断每个 key 属于
        wait_outputs_or 还是 finish_flags_or。

        匹配规则：
          **第一步（组级别匹配）**：先检查 finish_flags_or 的每个 or-group，
          若传入的 keys 集合能完整覆盖（⊇）某个 finish 组的所有字段，
          则将该组内的所有 key 整体归为 finish_or，其余 key 归为 wait_or。
          这样可以正确处理某个 key（如 "step"）同时出现在 wait_outputs 和
          finish_flags_or 的场景：当回调是由 finish 组触发时，该 key 应归为
          finish_or 而非 wait_or。

          **第二步（key 级别匹配，兜底）**：若第一步没有命中任何 finish 组，
          则逐 key 按优先级匹配：wait_outputs_or 优先于 finish_flags_or。
            1. key == dep.local_name
            2. key == dep.source_output

        Args:
            role:      graph_call 所属的 role 名，如 "entry"
            call_name: graph_call 的调用名，如 "send_request"
            keys:      待判断的 key 名列表，如 ["text", "finish"]

        Returns:
            Dict[key, {"kind": "wait_or"|"finish_or"|"unknown", "group_idx": int|None}]

        Example::
            result = parser.classify_graph_call_keys("entry", "send_request", ["text", "done"])
            # {"text": {"kind": "wait_or", "group_idx": 0},
            #  "done": {"kind": "finish_or", "group_idx": 0}}
        """
        full_name = f"{role}.graph_call.{call_name}"
        node_map = self._get_node_map()
        node = node_map.get(full_name)

        result: Dict[str, Dict[str, Any]] = {}

        if node is None or not isinstance(node, GraphCallNode):
            # 节点不存在或不是 GraphCallNode，全部标记为 unknown
            for key in keys:
                result[key] = {"kind": "unknown", "group_idx": None}
            return result

        def _match(dep: "Dependency", key: str) -> bool:
            """key 与 dep 的 local_name 或 source_output 任一匹配即命中"""
            return (dep.local_name is not None and dep.local_name == key) or \
                   (dep.source_output is not None and dep.source_output == key)

        def _group_field_names(group) -> List[str]:
            """提取一个 or-group 中所有字段的名称（local_name 或 source_output）"""
            names = []
            for dep in group:
                if dep.local_name:
                    names.append(dep.local_name.split('.')[-1])
                elif dep.source_output:
                    names.append(dep.source_output.split('.')[-1])
            return names

        keys_set = set(keys)

        # ── 第一步：组级别匹配 finish_flags_or ────────────────────────────────
        # 若传入的 keys 完整覆盖某个 finish 组的全部字段，则整组归为 finish_or。
        # 这解决了某个字段（如 "step"）同时出现在 wait_outputs 和 finish_flags_or 时，
        # 依赖触发来自 finish 组却被误判为 wait_or 的问题。
        matched_finish_group: Optional[int] = None
        for g_idx, group in enumerate(node.finish_flags_or):
            group_fields = set(_group_field_names(group))
            if group_fields and group_fields.issubset(keys_set):
                matched_finish_group = g_idx
                break

        if matched_finish_group is not None:
            # 确定 finish 组覆盖的 key 集合
            finish_fields = set(_group_field_names(node.finish_flags_or[matched_finish_group]))
            for key in keys:
                if key in finish_fields:
                    result[key] = {"kind": "finish_or", "group_idx": matched_finish_group}
                else:
                    # 不在 finish 组内的 key，按 wait_or 处理（或单独分类）
                    found = False
                    for w_idx, wgroup in enumerate(node.wait_outputs_or):
                        if any(_match(dep, key) for dep in wgroup):
                            result[key] = {"kind": "wait_or", "group_idx": w_idx}
                            found = True
                            break
                    if not found:
                        result[key] = {"kind": "unknown", "group_idx": None}
            return result

        # ── 第二步：key 级别匹配（兜底）────────────────────────────────────────
        # 没有命中任何完整 finish 组，逐 key 按优先级分类（wait_or 优先）。
        for key in keys:
            found = False

            # 1. 检查 wait_outputs_or
            for g_idx, group in enumerate(node.wait_outputs_or):
                if any(_match(dep, key) for dep in group):
                    result[key] = {"kind": "wait_or", "group_idx": g_idx}
                    found = True
                    break

            if found:
                continue

            # 2. 检查 finish_flags_or
            for g_idx, group in enumerate(node.finish_flags_or):
                if any(_match(dep, key) for dep in group):
                    result[key] = {"kind": "finish_or", "group_idx": g_idx}
                    found = True
                    break

            if not found:
                result[key] = {"kind": "unknown", "group_idx": None}

        return result
