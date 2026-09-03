from enum import Enum, auto
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass

from numpy import shape


@dataclass
class Placeholder:
    def attr(self, *, device: str) -> "InputAttribute":
        return InputAttribute(self, device=device)


@dataclass(frozen=True)
class InputAttribute:
    """Immutable attributes attached to one graph input occurrence."""

    value: Any
    device: str

    def __post_init__(self) -> None:
        if self.device not in ("cpu", "accelerator"):
            raise ValueError(
                "input device must be 'cpu' or 'accelerator', "
                f"got {self.device!r}"
            )


@dataclass
class GlobalParameters:
    name: Optional[str] = None
    # Optional compute-flow capability implemented by this graph resource.
    # ``name`` remains the MM/session-lifecycle identity; ``equivalent`` lets
    # generic operators discover standard capabilities such as history_info
    # and kv_cache without forcing unrelated model Roles to share one pool.
    equivalent: Optional[str] = None
    # Whether a cache miss may be rebuilt from the request/model state.
    # Default to the safe state; graph definitions must opt in for KV caches
    # that every consumer can reproduce.
    recomputable: bool = False
    # 默认 None：在 graph_parser 加载 graph 模块时按模块全局变量名回填。
    # get_with_key: List[str] = field(default_factory=list)       # 按 key 路径从 request 提取
    # get_with_page_ids: List[str] = field(default_factory=list)  # 按 page_ids 从 request 提取


# class DependenceType(Enum):
#     # SimultaneousDependency = auto()
#     SequentialDependency = auto()
#     # WaitAllDownStream = auto()
#     # CountDependency = auto()

class BatchingStrategy(Enum):
    NoBatching = auto()
    DynamicBatching = auto()
    ContinueBatching = auto()


# ===========================================================================
# 负载均衡策略：派生体系（基类空壳，子类各自声明所需参数）
# ===========================================================================
#
#     LoadBalance                  基类，不带任何参数
#     ├── RoundRobinLoadBalance    纯轮询，无参数
#     ├── BroadcastLoadBalance     广播，无参数
#     └── KeyedLoadBalance         按 key 亲和（route_key + keep_sequential_order）
#         └── SessionLoadBalance   Keyed 特例：key=session_id 且默认保序
#
# 运行期按 isinstance 分派调度器，按 keep_sequential_order 判序列依赖锚点。

class LoadBalance:
    """所有负载均衡策略的基类，本身不带任何参数。"""
    pass


@dataclass(frozen=True)
class RoundRobinLoadBalance(LoadBalance):
    """纯本地轮询：无亲和、无参数。"""
    pass


@dataclass(frozen=True)
class BroadcastLoadBalance(LoadBalance):
    """广播：每次返回所有存活副本，无参数。"""
    pass


@dataclass(frozen=True)
class KeyedLoadBalance(LoadBalance):
    """通用「按 key 亲和」策略。

    - ``route_key``：从 request 提取亲和路由 key 的取值路径（点分），首段
      ``req`` 指代 ``RequestMeta``。默认 ``"req.session_id"``（按 session 亲和）。
      可访问：
        * 顶层字段——``req.session_id`` / ``req.gc_id``
        * 嵌套子树——``req.meta.<field>`` / ``req.user_meta.<field>``
      同一 key 的请求恒路由到同一副本 slot。
    - ``keep_sequential_order``：默认 ``False``（仅亲和不保序）；置 ``True``
      时同 key 请求按到达顺序串行处理（构成 §6 序列依赖锚点 / ``is_slb``）。
    """
    route_key: str = "req.session_id"
    keep_sequential_order: bool = False


@dataclass(frozen=True)
class SessionLoadBalance(KeyedLoadBalance):
    """Session 亲和 + 保序——``KeyedLoadBalance`` 的特例（默认保序）。"""
    keep_sequential_order: bool = True


@dataclass
class Role:
    # cls = None
    launch_order: int = 0
    """启动顺序优先级。

    每个角色启动时会等待所有 launch_order 比自己 **严格更小** 的角色全部就绪后，
    才开始正式对外提供服务。launch_order 相同的角色并行启动，互不等待。

    默认值为 0，即所有角色默认并行启动。

    示例（三阶段启动）::

        llm   = Role(launch_order=0)   # 最先启动，无需等待任何人
        entry = Role(launch_order=1)   # 等 llm 就绪后再对外服务
    """

    needs_kv_pool_barrier: bool = False
    """是否参与 KV-pool 评估前的同 device 同步屏障。

    用于解决"layer co-locate / 共卡部署"下的剩余显存评估不一致问题：
    多个 role 部署在同一张物理 GPU 上时，加载权重的速率不同；先做评估的
    role 看到的 free HBM 偏大，会超分配 KV pool / page。

    将 ``needs_kv_pool_barrier=True`` 的 role 视为同步成员，框架在启动时
    根据 resource layout 推算"同物理 device 上有多少同步成员"，role
    实现者在调 ``mem_get_info()`` / 算 ``kv_pool_size`` 之前手动调用
    ``omni_flow.compute_flow.utils.kv_pool_barrier.wait()`` 即可保证所有成员都已加载完
    权重。

    无标记或同 device 上只有一个标记 role 时不产生 barrier，``wait()``
    立即返回（向后兼容）。

    示例::

        llm       = Role(needs_kv_pool_barrier=True)   # KV cache 主调
        diffusion = Role(needs_kv_pool_barrier=True)   # 与 llm 同卡 co-locate
        decoder   = Role()                              # VAE 不评估剩余显存，无需同步
    """

    def _interface(self,
        name: str,
        inputs: List[Placeholder] = [],
        inputs_or: List[List[Placeholder]] = [[]],
        batching_strategy: BatchingStrategy = BatchingStrategy.NoBatching,
        global_parameters: List[GlobalParameters] = [],
        load_balance: LoadBalance = RoundRobinLoadBalance(),
        input_name_map: Dict[str, str] = {},
        output_name_map: Dict[str, str] = {},
        name_map_pairs: List[str] = [],
        activate_by_count: Dict[str, "Placeholder | int | List[Placeholder | int]"] = {},
        passthrough_keys: Dict[str, Dict] = {},
        config: Dict = {},
    ) -> Tuple[Placeholder]:
        """
        batching_strategy: 接口使用的批处理策略。
        input_name_map:  在调用 forward 前将 input_params 中的 key 重命名。
                         格式：{原始 key: forward 期望的 key}
                         例如：{"text": "input_text"} 会把 input_params["text"] 改为 input_params["input_text"]
        输入设备通过 ``value.attr(device="accelerator")`` 标注在具体
        消费边上。``accelerator`` 表示本次实际选中的 consumer
        replica 的主计算设备（CUDA/NPU/XPU 等）；未标注时保持
        历史 CPU 路径。因此只需对非默认驻留的输入调用 ``attr``。
        output_name_map: 在 forward 返回后将输出 dict 中的 key 重命名，再发往下游。
                         格式：{forward 返回的 key: 下游期望的 key}
                         例如：{"hidden_states": "emb"} 会把输出 key "hidden_states" 改为 "emb"
        name_map_pairs:  条件式 input/output 配对 rename。仅当本次 forward 的 input_params
                         在 rename 之前实际带过 <input_src> 时，才同时应用该规则的 input
                         和 output rename。
                         格式：List[str]，每条规则一行 "<input_src>-><input_dst>:<output_src>-><output_dst>"
                         含义：input_params 中存在 <input_src> 时——
                           1. 把 <input_src> 改名为 <input_dst> 再喂 forward；
                           2. forward 每帧 yield 若有 <output_src>，改名为 <output_dst> 再发下游。
                         用于同一 forward 服务多 call site，按"输入实际带的字段"决定
                         哪条 rule 生效（即哪个 call 触发了本次 forward）。
                         output rename 在无条件 output_name_map 之前应用。
        activate_by_count: Dict[str, Placeholder | int | List[Placeholder | int]]——按数量阈值汇聚触发的闸门
                         （§4.7-count）。在当前桶模型里实现为"数量判据"：声明了阈值的
                         字段对应的 slot，satisfied ⇔ 累积帧数 ≥ 阈值（而非默认的
                         slot_eos + 字段覆盖）。value 三种形态：
                           * 静态 int：直接当阈值。N≥1 攒够 N 帧才触发（per-frame
                             fan-out 凑齐 N 走一轮）；0 表示可选字段，缺席不阻塞。
                           * Placeholder（动态）：指向上游产出的标量 int，运行期解码为
                             阈值（如 ti2i 的 cond image 数量 N）。
                           * List[int | Placeholder]：各项在运行期求和后作为阈值，
                             用于统一字段来自多个 modality stream 的场景。
                         trigger key 使用 inputs_or 中的原始字段名；数量闸门先于
                         input_name_map 执行，rename 后的 forward 参数名不能用于此处。
                         阈值按 trigger 字段独立声明；同一 inputs_or group 内允许
                         不同字段使用不同阈值。未声明 trigger 的 facet 不增加隐式
                         count 校验；facet 内其余字段是 companion，无需重复声明计数。
                         可选 trigger 以显式阈值 0 表示。
                         ABC forward 的规范入参为 list[dict[str, list[Any]]]：外层按
                         原 inputs_or facet 保序，同名字段不会跨 facet 提前合并。
                         典型场景：HunyuanImage-3 t2i/ti2i 用同一 generate_image 节点，
                         cond image 数量、cfg=1/2 的 uncond 字段都用阈值表达可选/动态。
        passthrough_keys: dict[str, dict]，key 为参数名（input_name_map 之后的名称），
                         value 为该 key 的属性 dict。若 input_params 中存在该 key，则把
                         对应值注入到 forward 每帧输出 dict 中（在 output_name_map 之前注入）。
                         属性：
                           - return_none_if_missing (bool, 默认 False)：
                             True 时，input_params 中即使没有该 key，也会以 None 注入到输出。
                             False 时，缺失则不注入（与原 list[str] 行为一致）。
                         空 dict {} 等价于 list[str] 形式：仅在 input 中存在时透传。
                         若 forward 输出已经产生了同名 key，会抛 ValueError，避免静默覆盖。
                         例：{"sampling_params": {}, "request_step": {"return_none_if_missing": True}}
        config:          图定义期为该 interface 静态绑定的配置 dict。运行期框架在调
                         forward 时通过 RequestMeta.config_from_graph 注入（不进 input_params，
                         不算业务字段）。同一 forward 被多张图引用时，各图可声明各自的
                         config——controller 按节点所属图的 CompiledGraph 取值，互不串扰。
                         同 (role, interface) 多 call site 合并时取并集，冲突 key 以后注册为准。
        """
        pass

    def _graph_call(self,
        name: str,
        inputs: List[Placeholder] = [],
        inputs_or: List[List[Placeholder]] = [[]],
        activate_by_count: Dict[str, "Placeholder | int | List[Placeholder | int]"] = {},
        wait_outputs: List[Placeholder] = [],
        wait_outputs_or: List[List[Placeholder]] = [[]],
        finish_flags: List[Placeholder] = [],
        finish_flags_or: List[List[Placeholder]] = [[]],
        input_name_map: Dict[str, str] = {},
        wait_output_name_map: Dict[str, str] = {},
        finish_flag_name_map: Dict[str, str] = {},
    ) -> Tuple[Placeholder]:
        """
        activate_by_count:      与 ``_interface.activate_by_count`` 同义、同型
                                （Dict[str, Placeholder | int | List[Placeholder | int]]）。声明后该 graph_call
                                的 inputs_or 汇聚在 dep 就绪后还要过一道"按数量阈值"
                                判据：声明阈值的 slot 改判 received 帧数 ≥ 阈值。
                                静态 int 编译期落定，动态 Placeholder 运行期解码；
                                阈值 0 = 该字段可选缺席不阻塞。详见 ``_interface``。
        input_name_map:         在发出 graph_call 请求前将 input_params 中的 key 重命名。
                                格式：{原始 key: 发送时使用的 key}
        wait_output_name_map:   在接收到 wait_outputs 回调结果后将其 key 重命名。
                                格式：{回调返回的 key: 本地使用的 key}
        finish_flag_name_map:   在接收到 finish_flags 回调结果后将其 key 重命名。
                                格式：{回调返回的 key: 本地使用的 key}
        """
        pass


@dataclass
class RoleRef(Role):
    """对其他图中已定义 Role 的引用（按变量名跨图解析）。

    多图共享同一组 Role 时，**仅一张图允许写 ``Role(...)`` 定义**，其余
    图按相同变量名写 ``RoleRef()`` 引用：

        # graph_define.py（定义图）
        llm = Role(launch_order=1, needs_kv_pool_barrier=True)

        # graph_other.py（引用图）
        llm = RoleRef()                      # 自动按变量名 "llm" 跨图绑定

    parser 在多图组装阶段按 name 校验：
      * 同名 Role 仅能被一张图作为定义图（``Role`` 而非 ``RoleRef``）；
      * 每个 ``RoleRef`` 必须有同名定义存在；
      * 否则启动期 ``ValueError``。
    """
    is_ref: bool = True


@dataclass
class GlobalParametersRef(GlobalParameters):
    """对其他图中已定义 GlobalParameters 的引用（按变量名跨图解析）。

    使用规则与 ``RoleRef`` 完全一致：

        # graph_define.py
        history_info = GlobalParameters()

        # graph_other.py
        history_info = GlobalParametersRef()
    """
    is_ref: bool = True


@dataclass
class Graph:
    roles: List[Role]
    global_parameters: List[GlobalParameters]
