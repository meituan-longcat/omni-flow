"""StaticPlan：图解析期 → 运行期所需的全部静态产物。

按 REFACTOR_PROMPT.md §3 / §4 / §6 实现。消费 GraphParser 的
``structured_graph``（``omni_flow.control_flow.graph.graph_parser.Graph``）。

输出（按文档 §11 重构产物结构）：

    StaticPlan
    ├── nodes / or_groups
    ├── direct_predecessors(node, group) -> Set[NodeKey]
    ├── slots(node, group)               -> Dict[SlotId, Edge]   §4.2 / §4.9
    ├── critical_slots(node, group)      -> Set[SlotId]          §4.4.4
    ├── ctrl_edges(producer)             -> List[CtrlEdge]       §3.4
    ├── has_bucket(node, group) / is_join(node, group)           §3.3
    ├── diamond_root_for(sink, group)    -> Optional[NodeKey]    §4.1.4
    ├── is_diamond_root_for(node, sink, group)                   §4.1.4
    ├── is_slb(node) -> bool                                     §6
    ├── dst_input_keys(node, group) / src_output_keys(edge)      §9.1
    └── passthrough_keys(node) -> Dict[str, Dict]                §1.4

设计原则：
- StaticPlan 是 **纯查询接口**——构造一次后所有方法 O(1)/O(small)。
- 不持有任何运行期状态（运行期由 BucketRegistry / NodeController 持有）。
- 节点身份用 ``NodeKey = str``（即 InterfaceNode/GraphCallNode 的 ``full_name``）。
- 边身份用 ``EdgeId = str``，按 ``"{src}->{dst}#{group}#{src_field}"`` 命名（同一对
  src→dst 在同 OR group 上每个字段各一条边——便于按字段命中过滤 §9.1）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple, Union

from omni_flow.control_flow.graph.graph_parser import (
    Dependency,
    Graph,
    GraphCallNode,
    InterfaceNode,
)

NodeKey = str       # "role.interface.name" 或 "role.graph_call.name"
SlotId = str        # "SLOT::{sink}::{group}::via::{src}"  —— 一条 sink 的直接前驱边
EdgeId = str        # "{src}->{dst}#{group}#{src_field_or_'*'}"
OrGroupId = str     # "input_0" / "input_1" / "_default" / "wait_0" / "finish_0"

# abc-merge 合成 group（activate_by_count 节点级跨-OR-group AND 汇聚）：
# 声明了 activate_by_count 的节点，其所有 inputs OR-group 在桶层归一到这个合成
# group——所有组的 slot 并进同一个节点级桶，等所有 activate_by_count trigger 字段
# 达阈值才 fire 一次（与老控制流 ActivateByCountGate「整节点一个桶」语义对齐）。
# 用前缀 "__" 避免与正常 "input_N" / "wait_N" / "finish_N" 撞名。
ABC_MERGE_GROUP = "__abc__"

# ---- 内部边类型（解析期算定，不向外暴露） ---------------------------------

EDGE_KIND_DATA_FORWARD = "DATA_FORWARD"   # 普通数据流（inputs / inputs_or）
EDGE_KIND_GC_WAIT = "GC_WAIT"             # graph_call 的 wait_outputs_or
EDGE_KIND_GC_FINISH = "GC_FINISH"         # graph_call 的 finish_flags_or

# graph_call sink 组的 kind 真源头：edge_kind → GraphCallResult.kind。
# 运行期识别"这是不是 graph_call 终点组"统一查 StaticPlan.gc_sink_kind，
# 不再靠 or_group 名 "wait_"/"finish_" 前缀做字符串特例。
_GC_EDGE_KIND_TO_SINK = {EDGE_KIND_GC_WAIT: "wait", EDGE_KIND_GC_FINISH: "finish"}


@dataclass(frozen=True)
class Edge:
    """图中一条有向边（source → dst），按字段粒度。

    一对节点之间在同 OR group 上若有多个字段流动，会展开成多条 Edge，
    便于运行期 §9.1 字段命中过滤。
    """
    edge_id: EdgeId
    src: NodeKey
    dst: NodeKey
    or_group: OrGroupId
    src_field: Optional[str]       # 上游 yield 字段（None 表示"未知字段"——例如 Placeholder 流出，按 dst_field 兜底）
    dst_field: str                 # 下游 OR group 中接收字段名（local_name 末段）
    kind: str = EDGE_KIND_DATA_FORWARD


@dataclass(frozen=True)
class CtrlEdge:
    """节点 yield 完成后该向哪些 sink 直接发 ctrl 信号（§3.4）。

    每条 ctrl_edge 对应运行期一组 ARRIVED/SLOT_EOS/UNREACHABLE 三件套的目标。
    """
    producer: NodeKey
    sink: NodeKey
    or_group: OrGroupId
    slot_id: SlotId
    # 该 ctrl 对应的字段集——producer yield 时按字段命中决定发 ARRIVED 还是 UNREACHABLE(empty)
    src_fields: FrozenSet[str]
    dst_fields: FrozenSet[str]


# ============================================================================
# 解析辅助
# ============================================================================

# Placeholder 来源（Dependency.source 形如 'Placeholder(name="...")' 或 "unknown"）
PLACEHOLDER_SOURCE_PREFIX = "Placeholder"
UNKNOWN_SOURCE = "unknown"


def _is_placeholder(dep_source: str) -> bool:
    return dep_source.startswith(PLACEHOLDER_SOURCE_PREFIX) or dep_source == UNKNOWN_SOURCE


def _parse_dependency_source(dep: Dependency) -> Optional[Tuple[NodeKey, Optional[str]]]:
    """从 Dependency 提取 (上游节点 NodeKey, 上游字段)。

    Dependency.source 的两种形态：
      1) "role.interface.name"          + source_output="field"      → (NodeKey, "field")
      2) "role.graph_call.name"         + source_output="field"      → (NodeKey, "field")
      3) "role.graph_call.name.field"   + source_output=None         → (NodeKey, "field")  ← 旧形态
      4) "Placeholder(name=...)" / "unknown"                          → None  (无前驱)

    注意形态 3 在 simple_llm.py 里出现：``entry.graph_call.send_request.text``
    表示 "send_request 的 text Placeholder 字段流入下游"——上游就是 send_request
    GraphCallNode 自身（作为图入口生产者），字段是 "text"。
    """
    src = dep.source
    if _is_placeholder(src):
        return None

    parts = src.split(".")
    # 标准 3 段："role.{interface|graph_call}.name"
    if len(parts) == 3 and parts[1] in ("interface", "graph_call"):
        return src, dep.source_output

    # 4 段（旧形态）："role.graph_call.name.field" —— field 是 source 末段
    if len(parts) == 4 and parts[1] in ("interface", "graph_call"):
        node_key = ".".join(parts[:3])
        field_name = dep.source_output if dep.source_output is not None else parts[3]
        return node_key, field_name

    # 兜底：source 本身就是 NodeKey（极少见）
    return src, dep.source_output


def _local_name_to_field(local_name: Optional[str]) -> str:
    """从 Dependency.local_name 抽出"下游 OR group 中接收字段名"。

    local_name 的形态：
      - 'role.interface.name.field'     → "field"
      - 'role.graph_call.name.field'    → "field"
      - 'Placeholder(name="text")'      → "text"  ← 顶层 graph_call 的入参 Placeholder
    """
    if local_name is None:
        return "_unnamed"
    if local_name.startswith("Placeholder"):
        # 形如 'Placeholder(name="text")'
        try:
            return local_name.split('"')[1]
        except IndexError:
            return local_name
    parts = local_name.split(".")
    return parts[-1] if parts else local_name


def _is_slb_node(node: Union[InterfaceNode, GraphCallNode]) -> bool:
    """该节点是否需要序列依赖保障（§6 入站排队的唯一锚点）。

    判据统一为 ``load_balance.keep_sequential_order``：所有策略都派生自
    ``graph_define.LoadBalance``，解析期由 graph_parser 落成
    ``LoadBalanceInfo(name, details)``，``details`` 即 ``asdict(策略实例)``，
    恒含 ``keep_sequential_order`` 字段。

    - ``SessionLoadBalance``（即 ``KeyedLoadBalance`` 默认特例）→ True
    - ``KeyedLoadBalance(keep_sequential_order=True)`` → True
    - ``KeyedLoadBalance(keep_sequential_order=False)`` / RoundRobin /
      Broadcast → False
    """
    if not isinstance(node, InterfaceNode):
        return False
    lb = node.load_balance
    if lb is None:
        return False
    details = lb.details if isinstance(lb.details, dict) else {}
    return bool(details.get("keep_sequential_order", False))


def _slot_id(
    sink: NodeKey, group: OrGroupId, src: NodeKey,
    src_or_group: OrGroupId = "_default",
) -> SlotId:
    """slot 的标准命名（§4.2：sink + group + 直接前驱节点 + 上游 OR group 唯一确定）。

    把 src_or_group 加进来是因为 OR group 独立触发语义下，同一上游节点
    在同一帧 yield 可能从不同 OR group 各激活一次 → 各自向下游同一 slot 路径
    发不同状态（ARRIVED + UNREACHABLE 同时）。把上游 OR group 也写进 slot id
    可以让下游桶把"prefix_matching/input_0 fire" 和 "prefix_matching/input_1 unreachable"
    视为不同 slot，互不干扰。
    """
    return f"SLOT::{sink}::{group}::via::{src}@{src_or_group}"


def _edge_id(src: NodeKey, dst: NodeKey, group: OrGroupId, src_field: Optional[str]) -> EdgeId:
    return f"{src}->{dst}#{group}#{src_field or '*'}"


def _parse_name_map_pairs(rules: List[str]) -> List[Tuple[str, str, Dict[str, str]]]:
    """解析 name_map_pairs 字符串规则为三元组（§9.2）。

    每条规则形如 ``"<input_src>-><input_dst>:<output_src>-><output_dst>"``：
      - 冒号 ``:`` 分隔"输入对 / 输出对"。
      - 每对内 ``->`` 分隔 src/dst。
    返回 ``[(input_src, input_dst, {output_src: output_dst}), ...]``。
    output 部分缺省（无冒号或冒号后为空）时 output_sub 为空 dict。
    格式非法的规则跳过（容错，不抛）。
    """
    out: List[Tuple[str, str, Dict[str, str]]] = []
    for rule in rules or []:
        if not rule or "->" not in rule:
            continue
        in_part, _, out_part = rule.partition(":")
        in_src, _, in_dst = in_part.partition("->")
        in_src, in_dst = in_src.strip(), in_dst.strip()
        if not in_src or not in_dst:
            continue
        output_sub: Dict[str, str] = {}
        if out_part and "->" in out_part:
            o_src, _, o_dst = out_part.partition("->")
            o_src, o_dst = o_src.strip(), o_dst.strip()
            if o_src and o_dst:
                output_sub[o_src] = o_dst
        out.append((in_src, in_dst, output_sub))
    return out


# ============================================================================
# StaticPlan：所有静态产物
# ============================================================================

@dataclass
class StaticPlan:
    """所有运行期静态判据的唯一来源（§3 / §4 / §6）。"""

    # ── 节点表 ──────────────────────────────────────────────────────────
    interface_nodes: Dict[NodeKey, InterfaceNode] = field(default_factory=dict)
    graph_call_nodes: Dict[NodeKey, GraphCallNode] = field(default_factory=dict)

    # ── 边表 ────────────────────────────────────────────────────────────
    # 全部 Edge 按 edge_id 索引；按需建多种反向索引提供 O(1) 查询。
    edges: Dict[EdgeId, Edge] = field(default_factory=dict)
    # (sink, or_group) -> List[Edge]
    edges_into: Dict[Tuple[NodeKey, OrGroupId], List[Edge]] = field(default_factory=dict)
    # src -> List[Edge]（含所有 group / 所有 sink）
    edges_out_of: Dict[NodeKey, List[Edge]] = field(default_factory=dict)

    # ── slot 表（§4.2 / §4.9）──────────────────────────────────────────
    # (sink, or_group) -> Dict[SlotId, src_NodeKey]
    _slots: Dict[Tuple[NodeKey, OrGroupId], Dict[SlotId, NodeKey]] = field(default_factory=dict)
    # (sink, or_group) -> Set[SlotId]   关键 slot 缓存
    _critical_slots: Dict[Tuple[NodeKey, OrGroupId], FrozenSet[SlotId]] = field(default_factory=dict)
    # (sink, or_group) -> diamond_root NodeKey or None
    _diamond_root: Dict[Tuple[NodeKey, OrGroupId], Optional[NodeKey]] = field(default_factory=dict)
    # ctrl_edges 按 (producer_node, producer_group) 索引（§3.4 + GraphCallNode source/sink 分身）。
    # 设计要点：
    #   - InterfaceNode：所有 group 的出向 ctrl_edges 都相同（forward 输出不区分被哪个 OR group 触发）
    #   - GraphCallNode：``input_*`` group（source 身份）持有出向；``wait_*``/``finish_*``（sink 身份）一律空。
    # 这样从拓扑层面就排除了"GraphCallNode 作 sink 的 inbound 触发它作 source 的 outbound"反向回路。
    _ctrl_edges: Dict[Tuple[NodeKey, OrGroupId], List[CtrlEdge]] = field(default_factory=dict)

    # ── 节点出口字段集（src yield 时哪些字段可能被命中）────────────────
    # node -> set of field names produced
    _node_output_fields: Dict[NodeKey, Set[str]] = field(default_factory=dict)

    # ── OR group 字段集 ────────────────────────────────────────────────
    # (sink, or_group) -> set of dst field names
    _or_group_dst_fields: Dict[Tuple[NodeKey, OrGroupId], Set[str]] = field(default_factory=dict)

    # ── graph_call sink 组身份（§3.4 sink 分身）────────────────────────
    # (graph_call_node, wait_/finish_ group) -> "wait" | "finish"。build 期由
    # edge_kind(GC_WAIT/GC_FINISH) 落定，是 GraphCallResult.kind 的真源头；
    # 运行期判别终点组、推 GraphCallResult 都查它，替代 or_group 名前缀特例。
    _gc_sink_kind: Dict[Tuple[NodeKey, OrGroupId], str] = field(default_factory=dict)
    # graph_call 出口结果 rename：wait / finish 各自使用独立映射。
    _gc_wait_output_name_map: Dict[NodeKey, Dict[str, str]] = field(default_factory=dict)
    _gc_finish_flag_name_map: Dict[NodeKey, Dict[str, str]] = field(default_factory=dict)

    # ── passthrough（§1.4）──────────────────────────────────────────────
    _passthrough: Dict[NodeKey, Dict[str, Dict]] = field(default_factory=dict)

    # ── config_from_graph：图定义期为 interface 静态绑定的配置 ──────────────
    # node -> config dict。运行期经 RequestMeta.config_from_graph 注入 forward。
    # 多图各自持有一份 StaticPlan，故同名 (role, interface) 在不同图可有不同 config。
    _config: Dict[NodeKey, Dict[str, Any]] = field(default_factory=dict)

    # ── name maps（§9.2）：forward 前 input rename / forward 后 output rename ──
    _input_name_map: Dict[NodeKey, Dict[str, str]] = field(default_factory=dict)
    _output_name_map: Dict[NodeKey, Dict[str, str]] = field(default_factory=dict)
    # name_map_pairs 解析后的三元组：node -> List[(input_src, input_dst, {output_src: output_dst})]
    _name_map_pairs: Dict[NodeKey, List[Tuple[str, str, Dict[str, str]]]] = field(default_factory=dict)
    # activate_by_count 原始声明：node -> {trigger_field: 静态int 或 Dependency(动态)}
    _activate_by_count: Dict[NodeKey, Dict[str, Any]] = field(default_factory=dict)

    # ── batching 策略（§DynamicBatching）─────────────────────────────────
    # node -> 策略名（如 "DynamicBatching" / "ContinueBatching"）。未声明的节点
    # 不入表，查询时返回 "NoBatching"。运行期 RoleImpl 据此决定该 interface 的
    # forward 是否走 DynamicBatchingManager 攒批。max_batch_size / max_wait_ms
    # 不在图结构里，运行期从 config.yaml 的 dynamic_batching 节点读取。
    _batching: Dict[NodeKey, str] = field(default_factory=dict)

    # ── SLB 节点集 ──────────────────────────────────────────────────────
    _slb_nodes: Set[NodeKey] = field(default_factory=set)

    # ============== 公开查询 API（运行期调用） ==========================

    @property
    def nodes(self) -> Set[NodeKey]:
        return set(self.interface_nodes.keys()) | set(self.graph_call_nodes.keys())

    # ── abc-merge（activate_by_count 节点级跨-group AND 汇聚）──────────────
    def is_abc_merge_node(self, node: NodeKey) -> bool:
        """该节点是否声明了 activate_by_count（→ 启用节点级单桶合并语义）。

        声明了 activate_by_count 的节点，其多个 inputs OR-group 在运行期归一到
        合成 group ``ABC_MERGE_GROUP``，所有组 slot 并入一个节点级桶、一次 fire。
        见 [[ABC_MERGE_GROUP]] 注释。仅 InterfaceNode 适用（GraphCallNode 的
        wait_/finish_ 语义不参与）。
        """
        return bool(self._activate_by_count.get(node))

    def _real_input_groups(self, node: NodeKey) -> List[OrGroupId]:
        """该节点真实的 inputs OR-group 列表（input_0..input_{n-1}），不含合成组。"""
        if node in self.interface_nodes:
            n = self.interface_nodes[node]
            return [f"input_{i}" for i in range(len(n.inputs_or))]
        if node in self.graph_call_nodes:
            n = self.graph_call_nodes[node]
            return [f"input_{i}" for i in range(len(n.inputs_or))]
        return []

    def or_groups(self, node: NodeKey) -> List[OrGroupId]:
        """返回该节点所有 inputs OR group id（GraphCallNode 还含 wait_/finish_ 组）。

        abc-merge 节点：所有 inputs 组归一到单个合成组 ``ABC_MERGE_GROUP``——
        对外只报这一个（SLB total_or_groups=1、桶路由只建一个桶）。GraphCallNode
        的 wait_/finish_ 组不受影响（activate_by_count 只作用于 inputs 数据组）。
        """
        if self.is_abc_merge_node(node):
            if node in self.graph_call_nodes:
                n = self.graph_call_nodes[node]
                ids = [ABC_MERGE_GROUP]
                ids += [f"wait_{i}" for i in range(len(n.wait_outputs_or))]
                ids += [f"finish_{i}" for i in range(len(n.finish_flags_or))]
                return ids
            return [ABC_MERGE_GROUP]
        if node in self.interface_nodes:
            n = self.interface_nodes[node]
            return [f"input_{i}" for i in range(len(n.inputs_or))]
        if node in self.graph_call_nodes:
            n = self.graph_call_nodes[node]
            ids = [f"input_{i}" for i in range(len(n.inputs_or))]
            ids += [f"wait_{i}" for i in range(len(n.wait_outputs_or))]
            ids += [f"finish_{i}" for i in range(len(n.finish_flags_or))]
            return ids
        return []

    def direct_predecessors(self, node: NodeKey, group: OrGroupId) -> Set[NodeKey]:
        slots_map = self.slots(node, group)
        return set(slots_map.values())

    def slots(self, node: NodeKey, group: OrGroupId) -> Dict[SlotId, NodeKey]:
        # abc-merge 合成组：并所有真实 inputs 组的 slot（slot id 全局唯一，不冲突）。
        if group == ABC_MERGE_GROUP and self.is_abc_merge_node(node):
            out: Dict[SlotId, NodeKey] = {}
            for g in self._real_input_groups(node):
                out.update(self._slots.get((node, g), {}))
            return out
        return dict(self._slots.get((node, group), {}))

    def slot_required_fields(self, node: NodeKey, group: OrGroupId) -> Dict[SlotId, FrozenSet[str]]:
        """每条 slot 声明的下游字段集（§9.1-bis 字段覆盖判据用）。

        一条 slot 由 (sink, group, src@src_og) 确定；它声明的字段 = 该 src 往本
        (sink, group) 提供的全部 dst_field。同一 src 的多条 slot（按 src_og 拆分）
        共享同一字段集——因为字段来源是"该 src 节点"，与上游 OR group 无关。

        桶侧 ``slot_satisfied`` 用它做 subset 检查：slot 满足 ⇔ slot∈slot_eos 且
        received 字段并集 ⊇ slot_required_fields[slot]。与上游 ctrl_edge 全量命中
        互为防线（§4.7 / §9.1-bis）。
        """
        slot_map = self.slots(node, group)
        if not slot_map:
            return {}
        # 按 src 节点聚合 dst_field。abc-merge 合成组并所有真实组的 edges_into。
        edge_groups = (
            self._real_input_groups(node)
            if (group == ABC_MERGE_GROUP and self.is_abc_merge_node(node))
            else [group]
        )
        src_fields: Dict[NodeKey, Set[str]] = {}
        for g in edge_groups:
            for e in self.edges_into.get((node, g), []):
                src_fields.setdefault(e.src, set()).add(e.dst_field)
        out: Dict[SlotId, FrozenSet[str]] = {}
        for slot_id, src in slot_map.items():
            out[slot_id] = frozenset(src_fields.get(src, set()))
        return out

    def is_join(self, node: NodeKey, group: OrGroupId) -> bool:
        return len(self.direct_predecessors(node, group)) >= 2

    def has_bucket(self, node: NodeKey, group: OrGroupId) -> bool:
        # §3.3 has_bucket = is_join。abc-merge 节点的合成组**强制有桶**——
        # 把所有真实组（含单前驱直连组）归一到一个节点级桶累积，消灭直连分叉。
        if group == ABC_MERGE_GROUP and self.is_abc_merge_node(node):
            return True
        return self.is_join(node, group)

    def gc_sink_kind(self, node: NodeKey, group: OrGroupId) -> Optional[str]:
        """graph_call 终点组身份：是 sink 组返回 "wait"/"finish"，否则 None。

        这是运行期识别"该 (node, group) 是不是 graph_call 出口通道"的**唯一**判据，
        源头是 build 期的 edge_kind（GC_WAIT/GC_FINISH），不依赖 or_group 名前缀。
        返回值同时就是要 push 的 ``GraphCallResult.kind``。
        """
        return self._gc_sink_kind.get((node, group))

    def gc_sink_name_map(self, node: NodeKey, kind: str) -> Dict[str, str]:
        """graph_call wait/finish 结果返回业务侧前使用的字段映射。"""
        if kind == "wait":
            return dict(self._gc_wait_output_name_map.get(node, {}))
        if kind == "finish":
            return dict(self._gc_finish_flag_name_map.get(node, {}))
        return {}

    def critical_slots(self, node: NodeKey, group: OrGroupId) -> FrozenSet[SlotId]:
        if group == ABC_MERGE_GROUP and self.is_abc_merge_node(node):
            acc: Set[SlotId] = set()
            for g in self._real_input_groups(node):
                acc |= self._critical_slots.get((node, g), frozenset())
            # activate_by_count 阈值为 0 的 slot 是显式「可选」——缺席/UNREACHABLE
            # 不应让合并桶 DEAD。从 critical 集中剔除（否则 t2i 无 cond image 时
            # image_embeds/vae_latents 的 UNREACHABLE 会误杀整桶 → generate_image
            # 永不 fire）。静态阈值 0 在此剔；动态阈值（运行期才知）由桶侧 slot
            # 数量判据兜底（threshold 解析为 0 时 slot_satisfied 立即 True）。
            static_thresh = self.slot_count_thresholds(node, ABC_MERGE_GROUP)
            optional = {s for s, th in static_thresh.items() if th == 0}
            return frozenset(acc - optional)
        return self._critical_slots.get((node, group), frozenset())

    def diamond_root_for(self, sink: NodeKey, group: OrGroupId) -> Optional[NodeKey]:
        return self._diamond_root.get((sink, group))

    def is_diamond_root_for(self, node: NodeKey, sink: NodeKey, group: OrGroupId) -> bool:
        return self.diamond_root_for(sink, group) == node

    def ctrl_edges(
        self, producer: NodeKey, producer_group: Optional[OrGroupId] = None,
    ) -> List[CtrlEdge]:
        """节点 yield 完成后该向哪些 sink 直接发 ctrl 信号。

        ``producer_group`` 是触发本激活的 OR group。GraphCallNode 用此区分
        source（input_*）/ sink（wait_*/finish_*）身份：
          - ``input_*``：返回 source 端出向（指向 graph 内部下游节点）
          - ``wait_*`` / ``finish_*``：返回空（graph_call 终点没有下游）

        InterfaceNode 一律返回全部出向（forward 输出不区分被哪个 group 触发）。
        """
        if producer_group is None:
            # 兼容旧调用：返回该 producer 的全部 source 端出向
            agg: List[CtrlEdge] = []
            for (n, g), ces in self._ctrl_edges.items():
                if n == producer:
                    agg.extend(ces)
            return agg
        # abc-merge 合成组：fire 在 ABC_MERGE_GROUP 上发生；出向边也直接登记在
        # (producer, ABC_MERGE_GROUP) 下（slot 构造期下游对 abc 上游只建一条
        # @__abc__ slot，_compute_ctrl_edges 据此注册），故走下方普通路径即可，
        # 不再聚合 input_N（聚合会把同一下游重复发 N 次 → 下游 N 倍过火）。
        return list(self._ctrl_edges.get((producer, producer_group), []))

    def is_slb(self, node: NodeKey) -> bool:
        return node in self._slb_nodes

    def dst_input_keys(self, node: NodeKey, group: OrGroupId) -> FrozenSet[str]:
        return frozenset(self._or_group_dst_fields.get((node, group), set()))

    def src_output_keys(self, edge: Edge) -> FrozenSet[str]:
        return frozenset({edge.src_field}) if edge.src_field else frozenset()

    def node_output_fields(self, node: NodeKey) -> FrozenSet[str]:
        return frozenset(self._node_output_fields.get(node, set()))

    def passthrough_keys(self, node: NodeKey) -> Dict[str, Dict]:
        return dict(self._passthrough.get(node, {}))

    def config(self, node: NodeKey) -> Dict[str, Any]:
        """该 interface 在本图定义期静态绑定的 config（→ RequestMeta.config_from_graph）。"""
        return dict(self._config.get(node, {}))

    def input_name_map(self, node: NodeKey) -> Dict[str, str]:
        """forward 调用前对 input_params 的 key 重命名（§9.2）。{原名: forward 期望名}"""
        return dict(self._input_name_map.get(node, {}))

    def output_name_map(self, node: NodeKey) -> Dict[str, str]:
        """forward 返回后对输出 dict 的 key 重命名再发下游（§9.2）。{forward 返回名: 下游期望名}"""
        return dict(self._output_name_map.get(node, {}))

    def name_map_pairs(self, node: NodeKey) -> List[Tuple[str, str, Dict[str, str]]]:
        """条件式配对 rename 三元组列表（§9.2）。

        每项 ``(input_src, input_dst, {output_src: output_dst})``：仅当 forward
        的 input_params 实际带过 ``input_src`` 时，才同时应用该项的 input rename
        （input_src→input_dst）与 output rename（output_src→output_dst）。
        """
        return [(a, b, dict(c)) for (a, b, c) in self._name_map_pairs.get(node, [])]

    def activate_by_count(self, node: NodeKey) -> Dict[str, Any]:
        """节点声明的 activate_by_count 原始 dict（§4.7-count）。

        {trigger_field: 静态 int | Dependency(动态)}。运行期/解析期分别消费。
        """
        return dict(self._activate_by_count.get(node, {}))

    def field_count_thresholds(self, node: NodeKey) -> Dict[str, int]:
        """activate_by_count 的**静态 int** 部分：trigger 字段名 → 阈值（含 0）。"""
        abc = self._activate_by_count.get(node, {})
        return {
            f: int(v) for f, v in abc.items()
            if isinstance(v, int) and not isinstance(v, bool)
        }

    def field_dynamic_count(self, node: NodeKey) -> Dict[str, str]:
        """activate_by_count 的**动态**部分：trigger 字段名 → 提供阈值的 count 字段名。"""
        abc = self._activate_by_count.get(node, {})
        dyn: Dict[str, str] = {}
        for trig_field, v in abc.items():
            if isinstance(v, int) and not isinstance(v, bool):
                continue
            count_name = getattr(v, "local_name", None) or getattr(v, "name", None)
            if count_name:
                dyn[trig_field] = str(count_name).rsplit(".", 1)[-1]
        return dyn

    def batching_strategy(self, node: NodeKey) -> str:
        """该 interface 声明的批处理策略名（缺省 "NoBatching"）。

        运行期 RoleImpl 据此决定该节点 forward 是否走 DynamicBatchingManager
        攒批。max_batch_size / max_wait_ms 不在图里，从 config.yaml 读取。
        """
        return self._batching.get(node, "NoBatching")

    def is_dynamic_batching(self, node: NodeKey) -> bool:
        """该节点是否声明 DynamicBatching（攒批后整批一次 forward）。"""
        return self.batching_strategy(node) == "DynamicBatching"

    def slot_count_thresholds(self, node: NodeKey, group: OrGroupId) -> Dict[SlotId, int]:
        """把 activate_by_count 的**静态 int** 阈值映射到本 (node, group) 的 slot。

        activate_by_count 的 key 是字段名；本方法找到该 (node, group) 里承载该字段
        的 slot（按 edge.dst_field 匹配），把阈值挂到 slot 上。供桶的数量判据用
        （§4.7-count）。动态 Dependency 阈值不在此处理（运行期由 controller 解码
        后写 bucket）。

        一个字段可能由多条 slot 提供（同字段多 src，罕见）——都挂上同一阈值。
        """
        abc = self._activate_by_count.get(node, {})
        if not abc:
            return {}
        # 只取静态 int 阈值（含 0）
        static_thresh = self.field_count_thresholds(node)
        if not static_thresh:
            return {}
        # 字段 → 承载它的 slot 集合（按 edge.dst_field）
        # 同一 slot 可能承载多个 count 字段；真实用法里它们阈值相同（同帧到达）。
        # 防御：若不同，取 max（最苛刻者），保证不会因取到较小阈值而提前触发。
        # abc-merge 合成组：并所有真实组的 slot + edges_into。
        is_abc = group == ABC_MERGE_GROUP and self.is_abc_merge_node(node)
        edge_groups = self._real_input_groups(node) if is_abc else [group]
        slot_map = self.slots(node, group)
        edges_all = []
        for g in edge_groups:
            edges_all.extend(self.edges_into.get((node, g), []))
        out: Dict[SlotId, int] = {}
        for slot_id, src in slot_map.items():
            # 该 slot（= src@src_og）承载的 dst_field 集合
            slot_fields = {e.dst_field for e in edges_all if e.src == src}
            for f, n in static_thresh.items():
                if f in slot_fields:
                    out[slot_id] = max(out.get(slot_id, n), n) if slot_id in out else n
        return out

    def slot_dynamic_count(self, node: NodeKey, group: OrGroupId) -> Dict[SlotId, str]:
        """data-slot → 提供其阈值的 count 字段名（动态阈值，§4.7-count）。

        activate_by_count 里 value 是 Dependency（动态）的项：key（trigger 字段）
        对应的 data-slot 映射到该 Dependency 的 local_name（count 字段名）。
        运行期 controller 等 count 字段到达、解码为 int 后写 bucket 阈值。
        """
        abc = self._activate_by_count.get(node, {})
        if not abc:
            return {}
        # 动态项：value 不是 int（是 Dependency / Placeholder 解析产物）
        dyn = self.field_dynamic_count(node)  # trigger_field -> count_field_name
        if not dyn:
            return {}
        # trigger 字段 → 承载它的 data-slot。abc-merge 合成组并所有真实组。
        is_abc = group == ABC_MERGE_GROUP and self.is_abc_merge_node(node)
        edge_groups = self._real_input_groups(node) if is_abc else [group]
        slot_map = self.slots(node, group)
        edges_all = []
        for g in edge_groups:
            edges_all.extend(self.edges_into.get((node, g), []))
        out: Dict[SlotId, str] = {}
        for slot_id, src in slot_map.items():
            slot_fields = {e.dst_field for e in edges_all if e.src == src}
            for trig_field, count_name in dyn.items():
                if trig_field in slot_fields:
                    out[slot_id] = count_name
        return out


# ============================================================================
# MultiGraphPlan：多图组装产物（REFACTOR_PROMPT.md §1.4 / §A.9）
# ============================================================================

@dataclass
class MultiGraphPlan:
    """多图组装产物：每 gid 一张 ``StaticPlan`` + 跨图路由表。

    单图场景退化为只有 1 个 gid（``plans`` / ``name_to_gid`` 各一条），
    所有单图调用点经 ``sole_plan`` / ``sole_gid`` 取唯一项即可。

    gid 派生与 name_to_gid 由 ``graph_parser.derive_graph_id`` /
    ``build_name_to_gid`` 负责；本容器只承接结果并提供运行期查询。
    """

    plans: Dict[str, StaticPlan]            # gid -> 该图的 StaticPlan
    name_to_gid: Dict[str, str]             # graph_call name -> gid（跨图唯一）

    def parser_for(self, gid: str) -> StaticPlan:
        """按 gid 取 StaticPlan；找不到 → KeyError（gid 路由失败即配置/路由错）。"""
        try:
            return self.plans[gid]
        except KeyError as e:
            raise KeyError(
                f"no StaticPlan for graph_id={gid!r}; "
                f"known gids={list(self.plans.keys())}"
            ) from e

    def gid_for_name(self, name: str) -> str:
        """graph_call name -> gid；找不到 → KeyError。"""
        try:
            return self.name_to_gid[name]
        except KeyError as e:
            raise KeyError(
                f"no graph_call named {name!r}; "
                f"known names={list(self.name_to_gid.keys())}"
            ) from e

    def plan_for_name(self, name: str) -> StaticPlan:
        """graph_call name -> 该图的 StaticPlan（entry 起 graph_call 用）。"""
        return self.parser_for(self.gid_for_name(name))

    def lookup_by_node(self, role: str, interface: str) -> Optional[StaticPlan]:
        """跨图查找承载 ``role.interface.*`` / ``role.graph_call.*`` 的 plan。

        前提（启动期 validate_graph_parsers 已校验）：(role, interface) 跨图唯一
        指向同一 backend handler。命中任一即可；都没有返回 None。
        """
        for plan in self.plans.values():
            for nk in plan.nodes:
                parts = nk.split(".")
                if len(parts) == 3 and parts[0] == role and parts[2] == interface:
                    return plan
        return None

    @property
    def all_nodes(self) -> Set[NodeKey]:
        """所有图的节点并集（遍历型方法：forward 收集 / remote-addr 枚举用）。"""
        out: Set[NodeKey] = set()
        for plan in self.plans.values():
            out |= plan.nodes
        return out

    @property
    def all_graph_call_nodes(self) -> Set[NodeKey]:
        """所有图的 graph_call 入口节点并集（默认 source forward 注入用）。"""
        out: Set[NodeKey] = set()
        for plan in self.plans.values():
            out |= set(plan.graph_call_nodes.keys())
        return out

    def is_dynamic_batching_node(self, node: NodeKey) -> bool:
        """跨图判定：任一图把该 node 标为 DynamicBatching 即视为攒批节点。

        RoleImpl._collect_self_methods_as_forward 在按 node_key 注入 forward 时调用，
        决定走攒批包装器还是普通单请求包装器。前提同 lookup_by_node：(role, interface)
        跨图唯一指向同一 backend handler，故策略一致；任一图命中即可。
        """
        for plan in self.plans.values():
            if node in plan.interface_nodes and plan.is_dynamic_batching(node):
                return True
        return False

    @property
    def sole_gid(self) -> str:
        """单图退化：返回唯一 gid；多图调用此属性是逻辑错误。"""
        if len(self.plans) != 1:
            raise RuntimeError(
                f"sole_gid called on multi-graph plan (gids={list(self.plans.keys())})"
            )
        return next(iter(self.plans))

    @property
    def sole_plan(self) -> StaticPlan:
        """单图退化：返回唯一 StaticPlan。"""
        return self.plans[self.sole_gid]


# ============================================================================
# StaticPlan.build：从 GraphParser 的 structured_graph 构造 StaticPlan
# ============================================================================

def build_static_plan(graph: Graph) -> StaticPlan:
    """从 GraphParser 的 structured_graph 构造 StaticPlan。"""
    plan = StaticPlan(
        interface_nodes=dict(graph.interface_nodes),
        graph_call_nodes=dict(graph.graph_call_nodes),
    )

    # ── 1. 节点输出字段表 ────────────────────────────────────────────────
    # 用于 §9.1 字段命中：node yield 时 sink 按其出场字段决定 ARRIVED / UNREACHABLE
    for nk, n in plan.interface_nodes.items():
        fields: Set[str] = set()
        for _idx, (var_name, _consumers) in n.outputs.items():
            if var_name:
                fields.add(var_name)
        plan._node_output_fields[nk] = fields
    for nk, n in plan.graph_call_nodes.items():
        # GraphCallNode 作为 source（即 graph_call 入口）的输出字段 = 它自己的
        # inputs_or 里的 Placeholder 字段（业务侧 send_request(input_params=...) 传进来的）
        # —— 这些 Placeholder 在下游 InterfaceNode 的 inputs 里被引用为
        # "entry.graph_call.send_request.<field>"。
        fields: Set[str] = set()
        for grp in n.inputs_or:
            for d in grp:
                fields.add(_local_name_to_field(d.local_name))
        # GraphCallNode 同时是 sink：wait_outputs_or / finish_flags_or 的字段是它接收的，
        # 不算"输出"。所以这里只收 inputs_or 里的 Placeholder。
        plan._node_output_fields[nk] = fields

    # ── 2. passthrough_keys ─────────────────────────────────────────────
    for nk, n in plan.interface_nodes.items():
        if n.passthrough_keys:
            plan._passthrough[nk] = dict(n.passthrough_keys)

    # ── 2a. config（→ RequestMeta.config_from_graph）─────────────────────
    for nk, n in plan.interface_nodes.items():
        if getattr(n, "config", None):
            plan._config[nk] = dict(n.config)

    # ── 2a'. batching 策略（DynamicBatching 攒批）────────────────────────
    # InterfaceNode.batching_strategy 是 BatchingStrategyInfo（name + details）；
    # 仅存策略名，运行期 RoleImpl 据此选 DynamicBatchingManager 路径。
    for nk, n in plan.interface_nodes.items():
        bs = getattr(n, "batching_strategy", None)
        if bs is not None and getattr(bs, "name", None):
            name = bs.name
            if name.startswith("BatchingStrategy."):
                name = name[len("BatchingStrategy."):]
            if name and name != "NoBatching":
                plan._batching[nk] = name

    # ── 2b. name maps（§9.2）：input_name_map / output_name_map ──────────
    # InterfaceNode 两者都有；GraphCallNode 只有 input_name_map（出站请求 rename）。
    for nk, n in plan.interface_nodes.items():
        if getattr(n, "input_name_map", None):
            plan._input_name_map[nk] = dict(n.input_name_map)
        if getattr(n, "output_name_map", None):
            plan._output_name_map[nk] = dict(n.output_name_map)
        if getattr(n, "name_map_pairs", None):
            parsed = _parse_name_map_pairs(n.name_map_pairs)
            if parsed:
                plan._name_map_pairs[nk] = parsed
        if getattr(n, "activate_by_count", None):
            plan._activate_by_count[nk] = dict(n.activate_by_count)
    for nk, n in plan.graph_call_nodes.items():
        if getattr(n, "input_name_map", None):
            plan._input_name_map[nk] = dict(n.input_name_map)
        if getattr(n, "wait_output_name_map", None):
            plan._gc_wait_output_name_map[nk] = dict(n.wait_output_name_map)
        if getattr(n, "finish_flag_name_map", None):
            plan._gc_finish_flag_name_map[nk] = dict(n.finish_flag_name_map)
        # activate_by_count：GraphCallNode 同 InterfaceNode 也可声明（§4.7-count）。
        # 其 inputs_or 已在 step 4 建 slot（line ~581），数量判据查询方法
        # （slot_count_thresholds / slot_dynamic_count）按 node 泛化，无需特判。
        if getattr(n, "activate_by_count", None):
            plan._activate_by_count[nk] = dict(n.activate_by_count)

    # ── 3. SLB 节点集 ───────────────────────────────────────────────────
    for nk, n in plan.interface_nodes.items():
        if _is_slb_node(n):
            plan._slb_nodes.add(nk)

    # 帮助函数：返回 src 节点的所有 OR group id（"input_0/1/...""）。
    # 对 GraphCallNode 而言，sink 身份的 wait_*/finish_* 不视为"出向 group"——
    # source 出向只在 input_* 上；该函数返回 input_* 列表即可。
    def _src_or_groups(src: NodeKey) -> List[OrGroupId]:
        # abc-merge 节点 fire 恰好一次（整节点单桶），对外只有一个输出身份
        # ABC_MERGE_GROUP——下游不能按它的 input_0..N 把 slot 拆成 N 条，否则
        # 一次 fire 在 ctrl_edges 聚合时被发 N 个 ARRIVED（下游 direct 节点 N 倍过火）。
        if plan.is_abc_merge_node(src):
            return [ABC_MERGE_GROUP]
        if src in plan.interface_nodes:
            n = plan.interface_nodes[src]
            return [f"input_{i}" for i in range(len(n.inputs_or))]
        if src in plan.graph_call_nodes:
            n = plan.graph_call_nodes[src]
            return [f"input_{i}" for i in range(len(n.inputs_or))]
        return ["_default"]

    # ── 4. 构造 Edge / OR group dst fields / slot 表 ────────────────────
    # 按"上游节点 + 上游 OR group"细化 slot：同一上游节点的不同 OR group 视为
    # 不同 slot，避免 OR group 独立触发时同一上游对同 slot 既 ARRIVED 既
    # UNREACHABLE 的语义冲突。
    def _add_edges_for_or_groups(
        sink: NodeKey,
        groups: List[List[Dependency]],
        group_id_prefix: str,
        edge_kind: str,
    ):
        for gi, deps in enumerate(groups):
            group_id: OrGroupId = f"{group_id_prefix}{gi}"
            # graph_call sink 组（wait_/finish_）的 kind 由 edge_kind 落定，供运行期
            # gc_sink_kind 查询识别终点组（不靠 group 名前缀）。即使该组全是
            # Placeholder 入参（无图内 Edge）也登记，保证判别完整。
            _sink_kind = _GC_EDGE_KIND_TO_SINK.get(edge_kind)
            if _sink_kind is not None:
                plan._gc_sink_kind[(sink, group_id)] = _sink_kind
            slot_map: Dict[SlotId, NodeKey] = {}
            dst_fields: Set[str] = set()
            for d in deps:
                dst_field = _local_name_to_field(d.local_name)
                dst_fields.add(dst_field)
                parsed = _parse_dependency_source(d)
                if parsed is None:
                    # Placeholder 入参：跨 graph_call 边界，由调用方注入；
                    # 不形成图内 Edge / slot（它的"前驱"是 graph_call 调用方而非图节点）。
                    continue
                src, src_field = parsed
                # 若上游字段没显式带，但 dst_field 是字段名 → 用 dst_field 作 src_field 兜底
                effective_src_field = src_field if src_field is not None else dst_field
                eid = _edge_id(src, sink, group_id, effective_src_field)
                edge = Edge(
                    edge_id=eid,
                    src=src,
                    dst=sink,
                    or_group=group_id,
                    src_field=effective_src_field,
                    dst_field=dst_field,
                    kind=edge_kind,
                )
                # 边可能因同一字段重复出现而重复（DSL 里写了两遍同字段）——以 edge_id 去重
                if eid not in plan.edges:
                    plan.edges[eid] = edge
                    plan.edges_into.setdefault((sink, group_id), []).append(edge)
                    plan.edges_out_of.setdefault(src, []).append(edge)
                # slot：按 "上游节点 + 上游 OR group" 拆分 —— 上游每个 OR group 各
                # 产生一条独立 slot。同一上游节点出现 K 个 OR group 就有 K 条 slot。
                for src_og in _src_or_groups(src):
                    slot_id = _slot_id(sink, group_id, src, src_og)
                    slot_map[slot_id] = src
            plan._slots[(sink, group_id)] = slot_map
            plan._or_group_dst_fields[(sink, group_id)] = dst_fields

    for nk, n in plan.interface_nodes.items():
        _add_edges_for_or_groups(nk, n.inputs_or, "input_", EDGE_KIND_DATA_FORWARD)
    for nk, n in plan.graph_call_nodes.items():
        _add_edges_for_or_groups(nk, n.inputs_or, "input_", EDGE_KIND_DATA_FORWARD)
        _add_edges_for_or_groups(nk, n.wait_outputs_or, "wait_", EDGE_KIND_GC_WAIT)
        _add_edges_for_or_groups(nk, n.finish_flags_or, "finish_", EDGE_KIND_GC_FINISH)

    # ── 5. 后续静态产物（菱形 / critical / ctrl_edges）────────────────────
    _compute_diamond_roots(plan)
    _compute_critical_slots(plan)
    _compute_ctrl_edges(plan)
    return plan


# ============================================================================
# 菱形 root 计算（§4.1.4）
# ============================================================================

def _all_ancestors_via_data_edges(plan: StaticPlan, start: NodeKey) -> Dict[NodeKey, int]:
    """从 start 反向 BFS 沿 DATA_FORWARD 边走，返回 {ancestor: 最短距离}。

    距离用于判定"哪个共同祖先最浅"。包含 start 自身（距离 0）。
    GC_WAIT / GC_FINISH 边不算入数据流上溯（那是回调通道，不是上游依赖）。
    """
    dist: Dict[NodeKey, int] = {start: 0}
    queue: List[NodeKey] = [start]
    while queue:
        current = queue.pop(0)
        # 反向：找"以 current 为 dst 的边"的所有 src
        for (sink, _grp), edges in plan.edges_into.items():
            if sink != current:
                continue
            for e in edges:
                if e.kind != EDGE_KIND_DATA_FORWARD:
                    continue
                if e.src not in dist:
                    dist[e.src] = dist[current] + 1
                    queue.append(e.src)
    return dist


def _find_forward_sccs(plan: StaticPlan) -> List[Set[NodeKey]]:
    """Tarjan 找 DATA_FORWARD 子图上所有真环 SCC（含自环单点）。"""
    # 正向邻接表：src -> [dst, ...]
    succ: Dict[NodeKey, List[NodeKey]] = {n: [] for n in plan.nodes}
    for (sink, _grp), edges in plan.edges_into.items():
        for e in edges:
            if e.kind != EDGE_KIND_DATA_FORWARD:
                continue
            succ.setdefault(e.src, []).append(sink)

    index_counter = [0]
    stack: List[NodeKey] = []
    on_stack: Set[NodeKey] = set()
    indices: Dict[NodeKey, int] = {}
    lowlink: Dict[NodeKey, int] = {}
    sccs: List[Set[NodeKey]] = []

    def strongconnect(v: NodeKey) -> None:
        # 迭代版 Tarjan，避免深图撞 Python 递归栈。
        work: List[Tuple[NodeKey, int]] = [(v, 0)]
        indices[v] = lowlink[v] = index_counter[0]
        index_counter[0] += 1
        stack.append(v)
        on_stack.add(v)
        while work:
            node, i = work[-1]
            neighbors = succ.get(node, [])
            if i < len(neighbors):
                work[-1] = (node, i + 1)
                w = neighbors[i]
                if w not in indices:
                    indices[w] = lowlink[w] = index_counter[0]
                    index_counter[0] += 1
                    stack.append(w)
                    on_stack.add(w)
                    work.append((w, 0))
                elif w in on_stack:
                    lowlink[node] = min(lowlink[node], indices[w])
            else:
                if lowlink[node] == indices[node]:
                    comp: Set[NodeKey] = set()
                    while True:
                        w = stack.pop()
                        on_stack.discard(w)
                        comp.add(w)
                        if w == node:
                            break
                    # 单点且无自环的平凡 SCC 忽略。
                    if len(comp) > 1 or node in succ.get(node, []):
                        sccs.append(comp)
                work.pop()
                if work:
                    parent = work[-1][0]
                    lowlink[parent] = min(lowlink[parent], lowlink[node])

    for n in plan.nodes:
        if n not in indices:
            strongconnect(n)
    return sccs


def _scc_is_dead(plan: StaticPlan, scc: Set[NodeKey]) -> bool:
    """SCC 死环判定：所有节点、所有 OR group、所有 slot src 都在 SCC 内。

    OR 语义下 group 内任一 slot 满足即激活，因此只要 group 里存在一条
    src 在 SCC 外的 slot（混合 group 也算），节点就能从环外被激活。
    """
    for node in scc:
        for group in plan.or_groups(node):
            edges = plan.edges_into.get((node, group), [])
            data_srcs = {e.src for e in edges if e.kind == EDGE_KIND_DATA_FORWARD}
            if not data_srcs:
                # 该 group 无 forward 前驱，不构成"环外入口"，继续查下一个。
                continue
            if not data_srcs.issubset(scc):
                # 存在至少一条环外 src → OR group 可被环外先激活 → 有入口 → 放行。
                return False
    return True


def _compute_diamond_roots(plan: StaticPlan) -> None:
    """对每个 has_bucket=True 的 (sink, group) 计算 diamond_root（§4.1.4）。

    算法：
      1. 收集 sink 在该 group 的所有直接前驱 P = {p1, p2, ...}（|P| ≥ 2）。
      2. 对每个 p∈P 算 ancestors(p)（含 p 自己）。
      3. 公共祖先 = ∩ ancestors(p)。
      4. 取公共祖先中"距 sink 平均距离最近"的节点作为 root；若公共祖先为空，
         用 sink 所在 graph_call 的根 GraphCallNode 兜底（顶层入口）。
    """
    # 预计算每个节点的祖先集合（lazy，按需）
    ancestors_cache: Dict[NodeKey, Dict[NodeKey, int]] = {}

    def get_ancestors(n: NodeKey) -> Dict[NodeKey, int]:
        if n not in ancestors_cache:
            ancestors_cache[n] = _all_ancestors_via_data_edges(plan, n)
        return ancestors_cache[n]

    # 找 GC 入口节点（兜底用）：所有 graph_call_nodes 都视为各自子图的根
    # 这里若某 sink 找不到公共祖先，就尝试它"在静态图上能反向到达的最浅 GC 节点"
    for (sink, group), preds in [
        ((s, g), plan.direct_predecessors(s, g))
        for (s, g) in plan._slots.keys()
    ]:
        if len(preds) < 2:
            plan._diamond_root[(sink, group)] = None
            continue

        # 求公共祖先
        anc_lists = [get_ancestors(p) for p in preds]
        common: Set[NodeKey] = set(anc_lists[0].keys())
        for a in anc_lists[1:]:
            common &= set(a.keys())

        if not common:
            # 公共祖先为空——理论上不应该出现（因为 sink 至少有 GC 根作为共同源）；
            # 兜底用 sink 自己（这种情况下"diamond_root = sink"实际上让汇聚桶
            # 退化为按 producer_yield_idx 直接分桶——见 §4.1 规则 A）。
            plan._diamond_root[(sink, group)] = None
            continue

        # 取所有共同祖先里"到 sink 最深"（即在 sink 上方最浅 = 距 sink 最远？
        # 不，应该取最深、最接近 sink 的——这样 root 越靠近 sink 越好，
        # 因为外层 root 包含内层）。
        # 实际上"反向 BFS 最短距离"语义下：dist 大 = 离得远 = 靠近源；
        # dist 小 = 离得近 = 靠近 sink。我们要"最近 sink 的公共祖先"——
        # 即 max over preds of min_dist 最小的那个？
        # 更稳：以"任一直接前驱 p 到候选 root 的距离"求 max（最长链）作为深度，
        # 取深度最大的（最靠近 sink 的公共祖先）。

        def depth_to_sink(root_candidate: NodeKey) -> int:
            # 候选 root 到 sink 的距离 = 1 + max over p∈preds of dist(p, root_candidate)
            return 1 + max(
                anc_lists[i].get(root_candidate, 10**9) for i in range(len(preds))
            )

        # 选距 sink 最近的（depth_to_sink 最小）
        candidates = sorted(common, key=lambda r: (depth_to_sink(r), r))
        plan._diamond_root[(sink, group)] = candidates[0]


def _compute_critical_slots(plan: StaticPlan) -> None:
    """§4.4.4：slot 关键 ⇔ OR group 内存在字段只能由该上游节点提供。

    新 slot 粒度（按"上游节点 + 上游 OR group"）下，同一上游节点的多条 slot
    共享 critical 性——只要某字段唯一来自该 src，该 src 的所有 slot 都 critical。
    （上游不同 group 是"同一节点的多次激活"，对下游字段提供能力等价。）

    注意：critical 的真正语义是"完全没有该 src 的任何 slot satisfied 时才 DEAD"。
    桶 fire 判定改为"required slot 集中至少有同 src 一条 slot satisfied"——
    在 BucketRegistry 里实现。
    """
    for (sink, group), slot_map in plan._slots.items():
        # 该 OR group 必需字段集
        required_fields = plan._or_group_dst_fields.get((sink, group), set())
        # 同 src 提供哪些字段（按 src 节点聚合）
        src_fields: Dict[NodeKey, Set[str]] = {}
        for edge in plan.edges_into.get((sink, group), []):
            src_fields.setdefault(edge.src, set()).add(edge.dst_field)

        # 找 critical 的 src 节点：某字段只能由该 src 提供
        critical_srcs: Set[NodeKey] = set()
        for src, fields_here in src_fields.items():
            for f in fields_here:
                if f not in required_fields:
                    continue
                # 该字段是否还有别的 src 提供？
                others = [s for s, fs in src_fields.items() if s != src and f in fs]
                if not others:
                    critical_srcs.add(src)
                    break

        # 把这些 critical_srcs 的所有 slot（按上游 group 拆分的）都标 critical
        critical: Set[SlotId] = set()
        for slot_id, src in slot_map.items():
            if src in critical_srcs:
                critical.add(slot_id)
        plan._critical_slots[(sink, group)] = frozenset(critical)


# ============================================================================
# ctrl_edges 计算（§3.4）
# ============================================================================

def _compute_ctrl_edges(plan: StaticPlan) -> None:
    """对每个 producer 算"yield 完成时该向哪些 sink 直接发 ctrl"。

    索引键是 ``(producer, producer_group)``：
      - InterfaceNode：每个 producer OR group 各登记一份"专属 ctrl_edges"——
        每个 sink 路径选出"slot_id 含本 producer group"的那条 slot。
      - GraphCallNode：仅 source 身份（``input_*``）；sink 身份（``wait_*`` /
        ``finish_*``）天然空。

    新 slot 模型（"上游节点 + 上游 OR group"细化）下，同一 (producer→sink) 路径
    解析期会展开成 K 条 slot（K = producer 的 OR group 数）。本函数把每条 slot
    分发给对应的 producer group——保证运行时上游某 group fire 时只往自己
    那条 slot 发 ctrl，避免与其他 group 的 slot 串台。
    """
    # 先收集每条 ce 并按 (producer, slot_src_og) 分桶。slot_src_og 是 slot_id 末段
    # "@xxx" 部分（解析期写入的"上游 group"标记）。
    by_producer_and_src_og: Dict[Tuple[NodeKey, OrGroupId], List[CtrlEdge]] = {}
    for (sink, group), slot_map in plan._slots.items():
        for slot_id, src in slot_map.items():
            edges_for_slot = [
                e for e in plan.edges_into.get((sink, group), [])
                if e.src == src
            ]
            src_fields = frozenset(
                {e.src_field for e in edges_for_slot if e.src_field}
            )
            dst_fields = frozenset({e.dst_field for e in edges_for_slot})
            ctrl = CtrlEdge(
                producer=src,
                sink=sink,
                or_group=group,
                slot_id=slot_id,
                src_fields=src_fields,
                dst_fields=dst_fields,
            )
            # 解析 slot_id 末段 "@<src_og>"
            src_og = slot_id.split("@", 1)[1] if "@" in slot_id else "_default"
            by_producer_and_src_og.setdefault((src, src_og), []).append(ctrl)

    # 注册到 (producer, src_og) 索引——src_og 直接取自 slot 构造期写入的 "@" 后缀，
    # 与 _src_or_groups 一致：普通节点为 input_N；abc-merge 节点为 ABC_MERGE_GROUP
    # （abc 节点 fire 一次、对外单一输出身份，下游对它只有一条 slot/ctrl_edge）。
    # 直接按 by_producer_and_src_og 的键注册，不再假设 producer 一定按 input_N 出向。
    for (producer, src_og), ces in by_producer_and_src_og.items():
        plan._ctrl_edges.setdefault((producer, src_og), []).extend(ces)


# ============================================================================
# 解析期 fail-fast 校验（§3.6）
# ============================================================================

class StaticPlanError(ValueError):
    """解析期校验失败。"""


def validate_static_plan(plan: StaticPlan) -> List[str]:
    """§3.6 fail-fast 校验。返回违规列表（空表示 OK）。

    目前实现：
      1. graph_call 的 wait_outputs_or / finish_flags_or 字段必须有上游节点产出。
      2. 死环：DATA_FORWARD 子图上的强连通分量若「每个节点、每个 OR group、
         每条 slot 的 src 都在 SCC 内」即报错——环上没有任何环外入口能启动
         第一轮。合法环（至少一个节点的某 OR group 含至少一条环外 src——
         OR 语义下混合 group 也算）放行。
    （嵌套菱形外层 sink group 未覆盖所有内层 sink 的校验留作后续 Phase。）
    """
    errors: List[str] = []

    # 1. wait_outputs_or / finish_flags_or 引用必须有上游产出
    for nk, gc in plan.graph_call_nodes.items():
        for groups, label in [
            (gc.wait_outputs_or, "wait_outputs_or"),
            (gc.finish_flags_or, "finish_flags_or"),
        ]:
            for gi, deps in enumerate(groups):
                for d in deps:
                    parsed = _parse_dependency_source(d)
                    if parsed is None:
                        continue
                    src, src_field = parsed
                    if src not in plan.nodes:
                        errors.append(
                            f"{nk}.{label}[{gi}] references unknown node {src!r}"
                        )
                        continue
                    produced = plan._node_output_fields.get(src, set())
                    effective = src_field if src_field is not None else _local_name_to_field(d.local_name)
                    if effective not in produced and effective != "_unnamed":
                        errors.append(
                            f"{nk}.{label}[{gi}] expects field {effective!r} from {src!r} "
                            f"but {src!r} produces {sorted(produced)}"
                        )

    # 2. 死环检测：DATA_FORWARD 子图上 SCC 若每个节点、每个 OR group、每条
    # slot 的 src 都在 SCC 内 → 静态可证起不来。任一 OR group 存在至少一条
    # 环外 src（OR 语义下混合 group 也算）即放行。
    for scc in _find_forward_sccs(plan):
        if _scc_is_dead(plan, scc):
            errors.append(
                f"data-flow dead cycle: {sorted(scc)}. "
                f"Every node in this cycle can only be activated via upstreams also "
                f"inside the cycle — nothing can start the loop. Add an OR group with "
                f"at least one slot whose source is outside the cycle."
            )

    # 3. activate_by_count 静态阈值不能为负（§4.7-count，fail-fast，与老版本一致）。
    #    动态阈值在运行期严格解码并拒绝负数，不在静态计划阶段校验。
    for nk, abc in plan._activate_by_count.items():
        for field, val in abc.items():
            if isinstance(val, int) and not isinstance(val, bool) and val < 0:
                errors.append(
                    f"{nk}.activate_by_count[{field!r}] static count must be >= 0, got {val}"
                )

    # 4. activate_by_count 的 trigger keys 必须**等于** inputs_or 字段集合（去除
    #    已注入的动态 count 字段）。每个 inputs_or 数据字段都必须有一条 count 规则
    #    告诉判据"它的阈值是多少"；反之不允许 trigger 一个 inputs_or 里没有的字段。
    #    （§4.7-count，与老版本 graph_parser 的同名校验语义一致。）
    #
    #    inputs_or 是 OR-AND 结构：不同 group 字段可不同，比较的是**所有 input group
    #    字段的并集**。互斥路径（t2i 4 字段 / ti2i 6 字段）下并集 = 全 6 字段，
    #    activate_by_count 必须给全 6 个 trigger，t2i 用 vit_count/vae_count=0 表达
    #    "该字段本轮不参与"。
    #    动态 count 字段（如 vit_count）本身也在 inputs_or 里（成为桶的 slot），但它
    #    是"阈值来源"不是"被判数量的数据字段"，比较时从 inputs_or 字段集合里剔除。
    for nk, abc in plan._activate_by_count.items():
        if not abc:
            continue
        # 动态 count 字段名（Dependency.local_name 的裸名）
        count_field_names: Set[str] = set()
        for _trig, val in abc.items():
            if isinstance(val, int) and not isinstance(val, bool):
                continue
            cn = getattr(val, "local_name", None) or getattr(val, "name", None)
            if cn:
                count_field_names.add(str(cn).rsplit(".", 1)[-1])
        # inputs_or 字段并集（仅 input_* group；wait_/finish_ 不算）。
        # 用 _real_input_groups 取真实声明的 input_N 组——不能用 or_groups()，
        # 因为 abc-merge 节点的 or_groups() 已归一成合成组 ABC_MERGE_GROUP。
        inputs_field_names: Set[str] = set()
        for g in plan._real_input_groups(nk):
            inputs_field_names |= plan._or_group_dst_fields.get((nk, g), set())
        inputs_field_names_excl_counts = inputs_field_names - count_field_names
        trigger_keys = set(abc.keys())
        if trigger_keys != inputs_field_names_excl_counts:
            errors.append(
                f"{nk}.activate_by_count keys must equal inputs_or fields "
                f"(excluding dynamic count fields); "
                f"trigger_keys={sorted(trigger_keys)}, "
                f"inputs_or_fields_excl_counts={sorted(inputs_field_names_excl_counts)}, "
                f"count_fields={sorted(count_field_names)}"
            )

    # 5. 动态 count 字段（activate_by_count 里 value 为变量引用的，如
    #    ``image_embeds: vit_count``）**必须**作为某条 inputs_or group 的字段出现，
    #    即成为桶的真实 slot。否则运行期 controller 的 _resolve_dynamic_count 永远
    #    在桶收到的 payload 里找不到该 count 字段值 → resolve_count_threshold 永不
    #    调用 → 对应 data-slot 的动态阈值永不解析 → bucket.slot_satisfied 恒 False
    #    → can_fire 永远 False → 节点静默卡死、永不激活（实测现象：上游数据全到齐、
    #    节点却从不 forward）。
    #
    #    第 4 条校验比较 trigger_keys 时**剔除**了 count 字段，故 count 不在
    #    inputs_or 也能通过第 4 条——必须由本条独立兜住，把"卡死"从运行期静默故障
    #    提前到图解析期 fail-fast。
    for nk, abc in plan._activate_by_count.items():
        if not abc:
            continue
        count_field_names: Set[str] = set()
        for _trig, val in abc.items():
            if isinstance(val, int) and not isinstance(val, bool):
                continue
            cn = getattr(val, "local_name", None) or getattr(val, "name", None)
            if cn:
                count_field_names.add(str(cn).rsplit(".", 1)[-1])
        if not count_field_names:
            continue
        inputs_field_names: Set[str] = set()
        for g in plan._real_input_groups(nk):
            inputs_field_names |= plan._or_group_dst_fields.get((nk, g), set())
        missing_counts = count_field_names - inputs_field_names
        if missing_counts:
            errors.append(
                f"{nk}.activate_by_count 引用的动态 count 字段 "
                f"{sorted(missing_counts)} 必须出现在 inputs_or 里（成为桶的 slot），"
                f"否则运行期阈值永不解析、节点卡死。请把它加入某条 inputs_or group "
                f"（例如与一个必定产出的字段同组）。"
                f"inputs_or_fields={sorted(inputs_field_names)}, "
                f"count_fields={sorted(count_field_names)}"
            )

    return errors
    