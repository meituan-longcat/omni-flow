"""Bucket 与 BucketRegistry —— 桶状态机（仅汇聚点 has_bucket=True 的节点）。

按 REFACTOR_PROMPT.md §4 / §A.2 / §A.4 实现。

核心模型（一句话）：桶 ID 是 4 元组 ``(gc_rid, owner_node, or_group, activation_id)``；
``required_inputs`` 来自静态拓扑，运行期通过填 ``received_inputs / slot_eos /
unreachable_inputs`` 推进状态。slot 满足 ⇔ ``slot ∈ slot_eos AND received[slot] ≥ 1``；
桶可触发 ⇔ ``required ⊆ received_satisfied ∪ unreachable``（§4.7）。

本模块不做：
- multi-yield 自动判定（在 NodeController，§5.3）
- ctrl_edges 路由（在 NodeController / IO loop，§3.4）
- ActivityTracker 注册（§7）
- SLB 入站排队（§6）
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, FrozenSet, List, NamedTuple, Optional, Set, Tuple

from omni_flow.control_flow.graph.static_plan import (
    NodeKey,
    OrGroupId,
    SlotId,
)

logger = logging.getLogger(__name__)


# ============================================================================
# BucketId（§4.1 / §A.1）
# ============================================================================

class BucketId(NamedTuple):
    """桶 4 元组身份。

    activation_id 由 §4.1 公式从上游 producer_yield_idx 递归算定——同一上游
    激活的同一次 yield、流向同一 (sink, or_group) 的所有路径共享 activation_id，
    自然累积进同一桶；多帧 yield 自动分桶。
    """
    gc_rid: str
    owner_node: NodeKey
    or_group: OrGroupId
    activation_id: str


def compute_activation_id(
    *,
    gc_rid: str,
    upstream_activation_id: str,
    upstream_node: NodeKey,
    upstream_producer_yield_idx: int,
    downstream_or_group: OrGroupId,
    downstream_node: NodeKey,
) -> str:
    """§4.1.2 公式 A（普通递推：下游不是汇聚点）。

    multi-yield K 帧 → 上游每帧 producer_yield_idx 不同 → K 个不同 activation_id
    → 下游分 K 桶。
    """
    payload = "|".join([
        gc_rid,
        upstream_activation_id,
        upstream_node,
        str(upstream_producer_yield_idx),
        downstream_or_group,
        downstream_node,
    ])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def compute_activation_id_diamond(
    *,
    gc_rid: str,
    diamond_root_activation_id: str,
    diamond_root_node: NodeKey,
    diamond_root_producer_yield_idx: int,
    downstream_or_group: OrGroupId,
    downstream_node: NodeKey,
) -> str:
    """§4.1.2 公式 C（菱形累积：下游是汇聚点 has_bucket=True）。

    使用 ``diamond_root`` 的 (activation_id, node, producer_yield_idx) 作为
    输入——这样汇聚点的所有路径（直连 + 多条间接）共享同一 activation_id，
    自然累积；而菱形 source K 次 yield 产生 K 个不同 root → 下游分 K 桶。
    """
    payload = "|".join([
        gc_rid,
        diamond_root_activation_id,
        diamond_root_node,
        str(diamond_root_producer_yield_idx),
        downstream_or_group,
        downstream_node,
    ])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


# ============================================================================
# FramePayload（桶里 received_inputs[slot] 的元素）
# ============================================================================

@dataclass
class FramePayload:
    """到达桶的一帧数据。

    - ``data``：字段 dict（业务侧 yield 的 data，已经过 output_name_map 重命名）
    - ``producer_yield_idx``：上游对该 slot 的第几次 yield（同 slot 同激活内
      局部计数，从 0 开始）。桶内排序用（§5.5）。
    - ``seq_id``：消息上的分段保序标签（§5.1）。bucket 自身不消费 seq_id；
      仅供 SLB 节点的 controller 在出站时参考。
    - ``diamond_roots``：沿路径继承的菱形源链（§4.1.3 透传 + §4.1.2 公式 C 用）。
      汇聚节点 fire 时取末帧 payload 的 diamond_roots 作为本激活的 inbound 状态。
      类型 ``List[Any]``——避开循环 import：实际是 ``transport.DiamondRootEntry``。
    - ``meta``：透传字段，框架不解释（业务用）。
    """
    data: Dict[str, Any] = field(default_factory=dict)
    producer_yield_idx: int = 0
    seq_id: Optional[Tuple[NodeKey, int]] = None
    first_seq: Optional[Tuple[NodeKey, int]] = None
    diamond_roots: List[Any] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)


# ============================================================================
# Unreachable reason（§4.4.1）
# ============================================================================

class UnreachableReason(str, Enum):
    EMPTY = "empty"               # forward 跑完但一帧 yield 都没产出
    ERROR = "error"               # forward 抛异常
    CANCEL = "cancel"             # 节点被 cancel
    DEAD_PROPAGATE = "dead_propagate"  # 上游桶 DEAD 递归传播


# ============================================================================
# BucketState（§4 状态机）
# ============================================================================

class BucketState(str, Enum):
    WAITING = "WAITING"   # 等齐输入
    FIRING = "FIRING"     # can_fire 通过，正在调 forward
    DONE = "DONE"         # forward 完成 + ctrl 全发
    DEAD = "DEAD"         # 关键 slot 不可达


# ============================================================================
# Bucket（§4.3）
# ============================================================================

@dataclass
class Bucket:
    """汇聚点桶。

    要点：
    - ``required_inputs`` 来自静态 plan，构造后不可变。
    - ``received_inputs[slot]`` 是 List 而非 Set——同 slot 可被中间 multi-yield
      pre-sink 多次填充（§4.1 规则 C 累积语义）。
    - ``slot_eos`` 标记上游对该 slot 已不再发更多 payload（每次 yield 完成时
      上游发 SLOT_EOS；UNREACHABLE 与 SLOT_EOS 互斥）。
    - ``critical_slots`` 来自静态 plan：关键 slot 不可达 ⇒ 桶直接 DEAD。
    """

    bucket_id: BucketId

    # ── 静态构造期固定 ───────────────────────────────────────────────
    required_inputs: FrozenSet[SlotId] = frozenset()
    critical_slots: FrozenSet[SlotId] = frozenset()
    # 新 slot 模型（"上游节点 + 上游 OR group"细化粒度）下：
    # 同一上游节点会贡献多条 slot（每个上游 OR group 一条）。fire 判定按
    # "上游节点"粒度做 OR——同 src 任一 slot satisfied 即代表该 src 已贡献。
    # slot_to_src: slot id → 上游节点 NodeKey
    slot_to_src: Dict[SlotId, NodeKey] = field(default_factory=dict)
    # slot_required_fields: slot id → 该 slot 声明的下游字段集（§9.1-bis）。
    # slot_satisfied 用它做字段覆盖（subset）检查，不是"received 非空即满足"。
    slot_required_fields: Dict[SlotId, FrozenSet[str]] = field(default_factory=dict)
    # slot_count_thresholds: slot id → 数量阈值（activate_by_count，§4.7-count）。
    # 声明了阈值的 slot 改用"数量判据"：satisfied ⇔ received 帧数 ≥ 阈值。
    #   - 阈值 = N≥1：攒够 N 帧才算满足（per-frame fan-out 凑齐 N 走一轮）；
    #   - 阈值 = 0：可选 slot，立即满足（不阻塞，缺席也放行）；
    #   - 未声明（不在此 dict）：走默认 slot_eos + 字段覆盖判据。
    # 动态阈值（运行期标量决定）由 controller 解码后写入；静态 int 解析期写入。
    slot_count_thresholds: Dict[SlotId, int] = field(default_factory=dict)
    # slot_dynamic_count: data-slot id → 提供其阈值的 count 字段名（动态阈值，§4.7-count）。
    # 运行期 count 字段到达 → controller 解码为 int → 调 resolve_count_threshold 把
    # 解出的阈值写进 slot_count_thresholds[data_slot]。未解析前 data_slot 视为"未满足"。
    slot_dynamic_count: Dict[SlotId, str] = field(default_factory=dict)

    # ── abc-merge（activate_by_count 节点级合并桶）─────────────────────
    # is_abc_merge=True 时，fire / 判死按**字段(trigger field)粒度**判（_field_status），
    # 而非上游 src 粒度——修复"同一 src 喂多个 OR-group 时跨-group AND 被吞"的缺陷。
    # field_count_thresholds: trigger 字段 → 静态阈值；动态阈值（field_dynamic_count
    # 里的字段）由 controller 解 count 标量后调 resolve_field_threshold 写入。
    is_abc_merge: bool = False
    field_count_thresholds: Dict[str, int] = field(default_factory=dict)
    field_dynamic_count: Dict[str, str] = field(default_factory=dict)
    # ── 运行期累积 ───────────────────────────────────────────────────
    received_inputs: Dict[SlotId, List[FramePayload]] = field(default_factory=dict)
    slot_eos: Set[SlotId] = field(default_factory=set)
    unreachable_inputs: Set[SlotId] = field(default_factory=set)
    # 每个 slot 上游报 UNREACHABLE 时附带的 reason 与 error_payload。
    # 桶 DEAD 后用于向下游透传 reason（§4.4.6）。
    unreachable_reasons: Dict[SlotId, UnreachableReason] = field(default_factory=dict)
    error_payloads: Dict[SlotId, Dict[str, Any]] = field(default_factory=dict)

    state: BucketState = BucketState.WAITING

    # 记录最近一次出站时的 producer_yield_idx / seq_id（DEAD 时透传给下游用）
    last_producer_yield_idx: int = 0
    last_outbound_seq_id: Optional[Tuple[NodeKey, int]] = None

    # ── 路由元信息（任一进来的信号上的稳定字段，DEAD 时 _propagate_dead 用）──
    # 这些字段在第一条进入桶的信号（ARRIVED 或 UNREACHABLE）时由 NodeController
    # 写入；后续信号若已写则不覆盖。即使桶 DEAD 时 received_inputs 是空（关键
    # slot UNREACHABLE 没数据），也能从这取出 session_id / seq_id / diamond_roots
    # 用于 DEAD 透传时的下游路由（activation_id 公式 C 用 diamond_root 算）。
    inbound_session_id: Optional[str] = None
    inbound_seq_id: Optional[Tuple[NodeKey, int]] = None
    inbound_first_seq: Optional[Tuple[NodeKey, int]] = None
    # diamond_roots 是 list of transport.DiamondRootEntry——避开循环 import 用 Any
    inbound_diamond_roots: List[Any] = field(default_factory=list)

    # ─────────────── 内部工具 ────────────────────────────────────────

    def slot_satisfied(self, slot: SlotId) -> bool:
        """slot 真正满足。两种判据：

        1. **数量判据**（slot 在 slot_count_thresholds 中，activate_by_count，§4.7-count）：
           - 阈值 0：可选 slot，立即满足（不阻塞，模态不需要时缺席也放行）；
           - 阈值 N≥1：received 累积帧数 ≥ N 即满足（per-frame fan-out 凑齐 N 走一轮）。
           数量判据**不要求 slot_eos**——因为"凑够 N 帧就走"，不等上游声明发完。
        2. **默认判据**（slot ∉ slot_count_thresholds）：slot ∈ slot_eos 且字段覆盖
           （§9.1-bis）：received_inputs[slot] 字段并集 ⊇ slot_required_fields[slot]。
           向后兼容：required_fields 未知（空集）时退化为"received 非空即满足"。
        """
        # ── 数量判据（activate_by_count）──────────────────────────────
        if slot in self.slot_count_thresholds:
            threshold = self.slot_count_thresholds[slot]
            if threshold <= 0:
                return True  # 可选 slot，立即满足
            return len(self.received_inputs.get(slot, [])) >= threshold

        # 动态阈值未解析：count 字段还没到 / 还没解码 → 阈值未知 → 不满足
        if slot in self.slot_dynamic_count:
            return False

        # ── 默认判据（slot_eos + 字段覆盖）────────────────────────────
        if slot not in self.slot_eos:
            return False
        payloads = self.received_inputs.get(slot)
        if not payloads:
            return False
        required = self.slot_required_fields.get(slot)
        if not required:
            # 字段集未知：退化为旧判据（received 非空即满足）
            return True
        got: Set[str] = set()
        for p in payloads:
            got |= set(p.data.keys())
        return required <= got

    def received_satisfied(self) -> Set[SlotId]:
        return {s for s in self.required_inputs if self.slot_satisfied(s)}

    @staticmethod
    def _append_counted_value(values: List[Any], value: Any) -> None:
        """追加一帧值，并展开跨 Role tensor 的列表包装。"""
        if (
            isinstance(value, (list, tuple))
            and value
            and all(hasattr(item, "dtype") and hasattr(item, "shape") for item in value)
        ):
            values.extend(value)
        else:
            values.append(value)

    def merge_payloads(self) -> Dict[str, Any]:
        """合并输入；count > 1 的字段保留前 N 帧，其余字段取末帧。"""
        merged: Dict[str, Any] = {}
        for slot in sorted(self.received_inputs):
            payloads = self.received_inputs[slot]
            if payloads:
                merged.update(max(payloads, key=lambda p: p.producer_yield_idx).data)

        if not any(threshold > 1 for threshold in self.field_count_thresholds.values()):
            return merged

        # 仅 activate_by_count 且 count > 1 的桶需要跨帧排序与聚合。
        # 普通桶及 count <= 1 的桶保持上面的末帧覆盖快速路径。
        ordered_payloads = sorted(
            (
                (payload.producer_yield_idx, slot, payload)
                for slot, payloads in self.received_inputs.items()
                for payload in payloads
            ),
            key=lambda item: item[:2],
        )
        field_providers = self._field_providers()
        for field, threshold in self.field_count_thresholds.items():
            if threshold <= 1:
                continue
            # 与 _field_status 使用同一 provider 集合，避免其它 slot 中偶然出现的
            # 同名字段被计入聚合，导致 can_fire 统计与实际交付的数据不一致。
            providers = set(field_providers.get(field, ()))
            if not providers:
                if self.slot_required_fields:
                    # 正常 StaticPlan 中 activate_by_count 字段必有 provider；已有
                    # 元数据却找不到属于静态计划不一致，不能退化后静默误聚合。
                    raise RuntimeError(
                        f"activate_by_count field {field!r} has no declared provider slot"
                    )
                # 仅兼容完全没有 required-fields 元数据的手工 Bucket / 旧 RegistryView。
                providers = set(self.received_inputs)
            frame_values = [
                payload.data[field]
                for _, slot, payload in ordered_payloads
                if slot in providers and field in payload.data
            ][:threshold]
            if len(frame_values) != threshold:
                raise RuntimeError(
                    f"activate_by_count field {field!r} expected {threshold} values, "
                    f"got {len(frame_values)}"
                )
            values: List[Any] = []
            for value in frame_values:
                self._append_counted_value(values, value)
            merged[field] = values

        return merged

    def resolve_count_threshold(self, data_slot: SlotId, threshold: int) -> None:
        """动态阈值解析：count 字段到达解码后，把阈值写进 data_slot（§4.7-count）。

        由 controller 在解码 count 标量后调用。写入后该 data_slot 转入"数量判据"
        （len(received) ≥ threshold）。负数是非法阈值，不能降级为 0（可选）。
        """
        threshold = int(threshold)
        if threshold < 0:
            raise ValueError(f"count threshold for slot {data_slot!r} cannot be negative")
        self.slot_count_thresholds[data_slot] = threshold

    def _field_providers(self) -> Dict[str, List[SlotId]]:
        """trigger 字段 → 能提供它的 slot 列表（按 slot_required_fields 反查）。

        一个字段可能由多条 slot 提供（OR-alternative，如 full_text_emb 来自
        get_embedding 的多个上游 OR-group），运行期任一条到货即贡献该字段的 count。
        """
        out: Dict[str, List[SlotId]] = {}
        for slot, fields in self.slot_required_fields.items():
            for f in fields:
                out.setdefault(f, []).append(slot)
        return out

    def _field_effective_threshold(self, f: str) -> Optional[int]:
        """字段 f 的有效阈值：静态 int 直接取；动态未解析返回 None（= 未知/阻塞）。

        动态阈值解析后由 ``resolve_field_threshold`` 写进 ``field_count_thresholds``，
        届时这里返回解析值。
        """
        if f in self.field_count_thresholds:
            return self.field_count_thresholds[f]
        if f in self.field_dynamic_count:
            return None  # 动态、尚未解析
        return None

    def resolve_field_threshold(self, f: str, threshold: int) -> None:
        """动态 activate_by_count 阈值解析：count 标量到达解码后写入（§4.7-count）。"""
        threshold = int(threshold)
        if threshold < 0:
            raise ValueError(f"count threshold for field {f!r} cannot be negative")
        self.field_count_thresholds[f] = threshold

    def _field_status(self) -> Dict[str, str]:
        """abc-merge：每个 activate_by_count trigger 字段的状态（**字段粒度**）。

        - "satisfied"   : 阈值已知且 (阈值≤0 或 该字段到货帧数 ≥ 阈值)
        - "unreachable" : 阈值未达成，且能提供它的 slot **全部** unreachable（再也凑不齐）
        - "pending"     : 其它（还在等货 / 动态阈值未解析）
        计数：跨"能提供该字段的所有 slot"统计 data 里带该字段 key 的 payload 数。
        """
        providers = self._field_providers()
        all_fields = set(self.field_count_thresholds) | set(self.field_dynamic_count)
        out: Dict[str, str] = {}
        for f in all_fields:
            thr = self._field_effective_threshold(f)
            slots = providers.get(f, [])
            count = sum(
                1
                for s in slots
                for p in self.received_inputs.get(s, [])
                if f in p.data
            )
            if thr is not None and (thr <= 0 or count >= thr):
                out[f] = "satisfied"
            elif slots and all(s in self.unreachable_inputs for s in slots):
                out[f] = "unreachable"
            else:
                out[f] = "pending"
        return out

    def _src_status(self) -> Dict[NodeKey, str]:
        """每个上游 src 在本桶上的状态（按 src 粒度聚合多条 slot）。

        - "satisfied" : 该 src 至少有一条 slot satisfied
        - "unreachable" : 该 src 所有 slot 都 unreachable
        - "pending" : 还没有任何 slot satisfied 或 unreachable，等
        """
        # 收集该 src 的所有 slot
        src_slots: Dict[NodeKey, List[SlotId]] = {}
        for slot, src in self.slot_to_src.items():
            src_slots.setdefault(src, []).append(slot)
        if not src_slots:
            # 没有 slot_to_src 信息（向后兼容旧 view）—— 退化为按 slot 粒度判定
            return {}

        out: Dict[NodeKey, str] = {}
        for src, slots in src_slots.items():
            if any(self.slot_satisfied(s) for s in slots):
                out[src] = "satisfied"
            elif all(s in self.unreachable_inputs for s in slots):
                out[src] = "unreachable"
            else:
                out[src] = "pending"
        return out

    def can_fire(self) -> bool:
        """§4.7 触发判据。

        - **abc-merge 桶**（is_abc_merge，activate_by_count 节点级合并）：按**字段
          (trigger field)粒度** AND——每个阈值≥1 的字段都 satisfied 才 fire；阈值 0
          可选字段不卡门。修复"同一上游 src 喂多个 OR-group 时被 src 粒度吞掉跨-group
          AND"的缺陷（见 _field_status）。
        - 普通 join 桶（slot_to_src 已知）：按 src 粒度判定
            * 所有 src 状态 = satisfied 或 unreachable（不能 pending）
            * 至少有一个 src 是 satisfied（不全 unreachable）
            * 没有 critical_src 是 unreachable
        - 旧模型兼容：``slot_to_src`` 空时退化按 slot 粒度。
        """
        if self.state != BucketState.WAITING:
            return False

        # abc-merge：按**字段(activate_by_count trigger field)粒度**判，避免"同一上游
        # src 喂多个 OR-group 时，satisfy 其一即误判整 src 满足、吞掉跨-group AND"。
        # fs 为空（异常：声明了 abc 但无字段阈值）时落回下方 src 粒度兜底。
        fs = self._field_status() if self.is_abc_merge else {}
        if fs:
            # 任一 required（阈值≠0）字段未 satisfied（pending/动态未解析/unreachable）→ 不 fire
            for f, st in fs.items():
                if st != "satisfied" and self._field_effective_threshold(f) != 0:
                    return False
            # 防御：至少收到过一帧，避免全可选+全缺席时空 fire
            return any(self.received_inputs.get(s) for s in self.required_inputs)

        src_status = self._src_status()
        if src_status:
            # 新模型：按 src 粒度
            if any(st == "pending" for st in src_status.values()):
                return False
            if not any(st == "satisfied" for st in src_status.values()):
                return False
            # critical src（任一其下 slot 在 critical_slots 里的 src）UNREACHABLE → 不 fire
            critical_srcs = {self.slot_to_src[s] for s in self.critical_slots if s in self.slot_to_src}
            for csrc in critical_srcs:
                if src_status.get(csrc) == "unreachable":
                    return False
            return True

        # 兼容旧模型（slot_to_src 空）—— 单测用
        rs = self.received_satisfied()
        covered = self.required_inputs <= (rs | self.unreachable_inputs)
        if not covered:
            return False
        if self.critical_slots & self.unreachable_inputs:
            return False
        if not rs:
            return False
        return True

    def collect_payloads_sorted(self) -> Dict[SlotId, List[FramePayload]]:
        """桶 fire 时把 received_inputs 按 producer_yield_idx 排序后返回。"""
        out: Dict[SlotId, List[FramePayload]] = {}
        for slot, payloads in self.received_inputs.items():
            out[slot] = sorted(payloads, key=lambda p: p.producer_yield_idx)
        return out


# ============================================================================
# BucketRegistry（§A.4）
# ============================================================================

@dataclass
class _RegistryStaticView:
    """BucketRegistry 需要的静态信息子集（解耦 StaticPlan，方便单测注入）。"""

    def required_inputs(self, owner: NodeKey, group: OrGroupId) -> FrozenSet[SlotId]:
        raise NotImplementedError

    def critical_slots(self, owner: NodeKey, group: OrGroupId) -> FrozenSet[SlotId]:
        raise NotImplementedError

    def has_bucket(self, owner: NodeKey, group: OrGroupId) -> bool:
        raise NotImplementedError

    def slot_to_src(self, owner: NodeKey, group: OrGroupId) -> Dict[SlotId, NodeKey]:
        """slot id → 上游节点 NodeKey 的映射。

        新 slot 模型按"上游节点 + 上游 OR group"细化命名：同一上游节点会
        贡献多条 slot（每个上游 OR group 一条）。桶 fire 判定按"上游节点"
        粒度做 OR——同 src 任一 slot satisfied 即代表该 src 已贡献。
        """
        return {}

    def slot_required_fields(self, owner: NodeKey, group: OrGroupId) -> Dict[SlotId, FrozenSet[str]]:
        """slot id → 该 slot 声明的下游字段集（§9.1-bis 字段覆盖判据用）。"""
        return {}

    def slot_count_thresholds(self, owner: NodeKey, group: OrGroupId) -> Dict[SlotId, int]:
        """slot id → 静态数量阈值（activate_by_count，§4.7-count）。

        只含**静态 int** 阈值（解析期算定）；动态阈值由 controller 运行期解码后
        写入 bucket，不经此接口。未声明 activate_by_count 的节点返回空 dict。
        """
        return {}

    def slot_dynamic_count(self, owner: NodeKey, group: OrGroupId) -> Dict[SlotId, str]:
        """data-slot id → 提供其阈值的 count 字段名（动态阈值，§4.7-count）。"""
        return {}

    def is_abc_merge(self, owner: NodeKey, group: OrGroupId) -> bool:
        """该 (owner, group) 是否为 activate_by_count 节点级合并桶（ABC_MERGE_GROUP）。

        abc-merge 桶的 fire/判死按**字段(activate_by_count trigger field)粒度**判，
        而非上游 src 粒度——见 Bucket._field_status。非 abc 桶返回 False。
        """
        return False

    def field_count_thresholds(self, owner: NodeKey) -> Dict[str, int]:
        """activate_by_count 的**静态 int** 部分：trigger 字段名 → 阈值。"""
        return {}

    def field_dynamic_count(self, owner: NodeKey) -> Dict[str, str]:
        """activate_by_count 的**动态**部分：trigger 字段名 → 提供其阈值的 count 字段名。"""
        return {}


class StaticPlanRegistryView(_RegistryStaticView):
    """从 StaticPlan 提取 BucketRegistry 需要的接口。"""

    def __init__(self, plan):
        from omni_flow.control_flow.graph.static_plan import StaticPlan
        assert isinstance(plan, StaticPlan)
        self._plan = plan

    def required_inputs(self, owner: NodeKey, group: OrGroupId) -> FrozenSet[SlotId]:
        return frozenset(self._plan.slots(owner, group).keys())

    def critical_slots(self, owner: NodeKey, group: OrGroupId) -> FrozenSet[SlotId]:
        return self._plan.critical_slots(owner, group)

    def has_bucket(self, owner: NodeKey, group: OrGroupId) -> bool:
        return self._plan.has_bucket(owner, group)

    def slot_to_src(self, owner: NodeKey, group: OrGroupId) -> Dict[SlotId, NodeKey]:
        return dict(self._plan.slots(owner, group))

    def slot_required_fields(self, owner: NodeKey, group: OrGroupId) -> Dict[SlotId, FrozenSet[str]]:
        return self._plan.slot_required_fields(owner, group)

    def slot_count_thresholds(self, owner: NodeKey, group: OrGroupId) -> Dict[SlotId, int]:
        return self._plan.slot_count_thresholds(owner, group)

    def slot_dynamic_count(self, owner: NodeKey, group: OrGroupId) -> Dict[SlotId, str]:
        return self._plan.slot_dynamic_count(owner, group)

    def is_abc_merge(self, owner: NodeKey, group: OrGroupId) -> bool:
        from omni_flow.control_flow.graph.static_plan import ABC_MERGE_GROUP
        return group == ABC_MERGE_GROUP and self._plan.is_abc_merge_node(owner)

    def field_count_thresholds(self, owner: NodeKey) -> Dict[str, int]:
        return self._plan.field_count_thresholds(owner)

    def field_dynamic_count(self, owner: NodeKey) -> Dict[str, str]:
        return self._plan.field_dynamic_count(owner)


class BucketRegistry:
    """每 GC 一个；负责桶的 lazy 创建 / 路由 / tombstone。

    设计：
    - ``live_buckets``: 主表，按 BucketId 查桶。桶 DONE/DEAD 后从主表删除。
    - ``tombstone_keys``: BucketId 集合，记录已结束的桶；迟到信号在入口短路丢弃。
    - 所有方法**同步**——并发由调用方（NodeController IO loop）持有；本 Phase
      不引入锁。多线程访问需外层串行化。

    回调 hook：
    - ``on_fire(bucket)``：can_fire 通过时调用（NodeController 用此调度 forward）
    - ``on_dead(bucket, reason)``：桶 DEAD 时调用（用于递归向下游传 UNREACHABLE）
    """

    def __init__(self, gc_rid: str, view: _RegistryStaticView):
        self.gc_rid = gc_rid
        self._view = view
        self.live_buckets: Dict[BucketId, Bucket] = {}
        self.tombstone_keys: Set[BucketId] = set()
        # 同步回调（用于单测；NodeController 端用 pending 队列方式更安全）
        self.on_fire: Optional[Callable[[Bucket], None]] = None
        self.on_dead: Optional[Callable[[Bucket, UnreachableReason], None]] = None
        # 两条 pending 队列：信号入口（同步）只追加；调用方 (NodeController) 在
        # 信号处理后调 pop_pending_*() 取出 await 调度。这样：
        # - BucketRegistry 内部完全同步，单测不用改
        # - NodeController 把 fire/dead 的 forward 调用挂在 await 链上（不 create_task），
        #   保证 happens-before：上游 send 返回时下游 forward 已完整跑完。
        self._pending_fires: List[Bucket] = []
        self._pending_deads: List[Tuple[Bucket, UnreachableReason]] = []

    # ── 内部 ─────────────────────────────────────────────────────────

    def _get_or_create(self, bid: BucketId) -> Optional[Bucket]:
        if bid in self.tombstone_keys:
            logger.debug("[BucketRegistry] tombstoned id=%s", bid)
            return None
        b = self.live_buckets.get(bid)
        if b is not None:
            return b
        # 校验该 (owner, group) 真是 has_bucket=True
        if not self._view.has_bucket(bid.owner_node, bid.or_group):
            logger.error(
                "[BucketRegistry] not a bucket node: owner=%s group=%s",
                bid.owner_node, bid.or_group,
            )
            return None
        b = Bucket(
            bucket_id=bid,
            required_inputs=self._view.required_inputs(bid.owner_node, bid.or_group),
            critical_slots=self._view.critical_slots(bid.owner_node, bid.or_group),
            slot_to_src=self._view.slot_to_src(bid.owner_node, bid.or_group),
            slot_required_fields=self._view.slot_required_fields(bid.owner_node, bid.or_group),
            slot_count_thresholds=dict(self._view.slot_count_thresholds(bid.owner_node, bid.or_group)),
            slot_dynamic_count=dict(self._view.slot_dynamic_count(bid.owner_node, bid.or_group)),
            is_abc_merge=self._view.is_abc_merge(bid.owner_node, bid.or_group),
            field_count_thresholds=dict(self._view.field_count_thresholds(bid.owner_node)),
            field_dynamic_count=dict(self._view.field_dynamic_count(bid.owner_node)),
        )
        self.live_buckets[bid] = b
        logger.debug(
            "[BucketRegistry] created bucket id=%s required=%s critical=%s",
            bid, sorted(b.required_inputs), sorted(b.critical_slots),
        )
        return b

    def _retire(self, b: Bucket, new_state: BucketState) -> None:
        b.state = new_state
        self.tombstone_keys.add(b.bucket_id)
        self.live_buckets.pop(b.bucket_id, None)
        logger.debug("[BucketRegistry] retired %s -> %s", b.bucket_id, new_state)

    # ── 信号入口（与 §9.3 数据帧 schema 对接） ────────────────────────

    def on_arrived(
        self,
        bid: BucketId,
        slot: SlotId,
        payload: FramePayload,
        *,
        implies_eos: bool = False,
    ) -> None:
        """ARRIVED + 数据帧到达。

        ``implies_eos=True`` 表示本帧原子完成“数据到达 + slot 结束”，用于单 yield
        或 per-yield 分裂桶，省掉独立 SLOT_EOS 帧。累积桶必须保持 False，等上游
        generator 耗尽后再接收显式 SLOT_EOS。
        """
        b = self._get_or_create(bid)
        if b is None:
            return
        if slot not in b.required_inputs:
            logger.warning(
                "[BucketRegistry] unknown slot %s for bucket %s required=%s",
                slot, bid, sorted(b.required_inputs),
            )
            return
        if slot in b.unreachable_inputs:
            # 已经标 unreachable 又来数据 —— 撤销 unreachable，按数据来处理
            # （理论上同一 slot 不会先 UNREACHABLE 再 ARRIVED；防御性兼容）
            logger.warning("[BucketRegistry] late ARRIVED on unreachable slot %s/%s", slot, bid)
            b.unreachable_inputs.discard(slot)
            b.unreachable_reasons.pop(slot, None)
        b.received_inputs.setdefault(slot, []).append(payload)
        if implies_eos:
            # 原子提交：必须先 append 数据，再写 EOS，最后只做一次 fire 判定。
            b.slot_eos.add(slot)

        # 普通 ARRIVED 默认继续等显式 SLOT_EOS；原子提交以及 activate_by_count
        # （按帧数/字段阈值、不依赖 EOS）在本次 ARRIVED 后立即尝试 fire。
        if implies_eos or b.slot_count_thresholds or b.slot_dynamic_count or b.is_abc_merge:
            self._maybe_fire(b)

    def on_slot_eos(self, bid: BucketId, slot: SlotId) -> None:
        """SLOT_EOS：上游对该 slot 已不再发更多 payload。"""
        b = self._get_or_create(bid)
        if b is None:
            return
        if slot not in b.required_inputs:
            return
        b.slot_eos.add(slot)
        self._maybe_fire(b)

    def on_unreachable(
        self,
        bid: BucketId,
        slot: SlotId,
        reason: UnreachableReason,
        error_payload: Optional[Dict[str, Any]] = None,
    ) -> None:
        """UNREACHABLE：上游不会再为该 slot 发任何 payload（empty/error/cancel/dead_propagate）。

        新 slot 模型（按"上游节点 + 上游 OR group"细化）下：
          - 同一上游 src 有多条 slot；某条 slot UNREACHABLE 不代表 src 整体不可达
          - 仅当 critical src 的"所有 slot 都 unreachable"才算 src 真不可达 → 桶 DEAD
        """
        b = self._get_or_create(bid)
        if b is None:
            return
        if slot not in b.required_inputs:
            return
        # 迟到信号：数据已到则静默丢弃（§4.4.3 规则 1）
        if b.received_inputs.get(slot):
            logger.debug("[BucketRegistry] late UNREACHABLE on filled slot %s/%s", slot, bid)
            return
        b.unreachable_inputs.add(slot)
        b.unreachable_reasons[slot] = reason
        if error_payload:
            b.error_payloads[slot] = error_payload

        # abc-merge：按**字段粒度**判死，但只对**硬不可达**（ERROR / CANCEL）生效。
        #
        # abc-merge 桶跨上游**所有激活**汇聚到同一常量 activation_id 桶（见
        # controller._handle_inbound 的 ABC_MERGE_GROUP 归一）。同一条 slot 会**先后**
        # 收到不同激活的信号：generate 的 recompute / only_prefill 激活耗尽时补发
        # **软** UNREACHABLE（EMPTY / DEAD_PROPAGATE，语义="本激活没带这些字段"），而
        # decode 激活晚 ~42s 才带真数据 ARRIVED。软不可达**不代表**字段彻底没了——
        # 故软不可达只记录、不判死，留给晚到的真数据走 on_arrived 撤销 unreachable
        # 自愈（line 644）。否则单候选字段（如 prefill_prefix_len 在旧拓扑只有一条
        # critical slot）会被第一个软不可达立刻 _mark_dead + tombstone，晚到的 decode
        # 帧被 _get_or_create 因 tombstone 丢弃 → generate_image 永不激活（CoT 出文
        # 不生图）。这保留了旧 bcd5bc1 的核心保护，且不依赖"字段恰好有多条候选 slot"。
        #
        # 硬不可达（ERROR / CANCEL）语义是真出错/被取消，按字段粒度判死：某个
        # required（阈值≥1）字段的所有候选 slot 都硬不可达、再也凑不齐 → 整桶 DEAD。
        # 阈值 0（可选）字段不可达不杀桶（t2i 无 cond image 时 image_embeds）。
        if b.is_abc_merge:
            _is_soft = reason in (
                UnreachableReason.EMPTY,
                UnreachableReason.DEAD_PROPAGATE,
            )
            if not _is_soft:
                fs = b._field_status()
                for f, st in fs.items():
                    thr = b._field_effective_threshold(f)
                    if st == "unreachable" and thr is not None and thr >= 1:
                        self._mark_dead(b, reason)
                        return
            self._maybe_fire(b)
            return

        # 判定 critical src 是否完全不可达
        if slot in b.critical_slots:
            # 该 slot 所属的 src
            src = b.slot_to_src.get(slot)
            if src is None:
                # 旧模型兼容：直接按 slot 粒度 DEAD
                downstream_reason = (
                    UnreachableReason.DEAD_PROPAGATE
                    if reason == UnreachableReason.EMPTY else reason
                )
                self._mark_dead(b, downstream_reason)
                return
            # 新模型：检查同 src 所有 slot 是否全部 unreachable
            sibling_slots = [s for s, ss in b.slot_to_src.items() if ss == src]
            all_unreachable = all(s in b.unreachable_inputs for s in sibling_slots)
            any_received = any(b.received_inputs.get(s) for s in sibling_slots)
            if all_unreachable and not any_received:
                downstream_reason = (
                    UnreachableReason.DEAD_PROPAGATE
                    if reason == UnreachableReason.EMPTY else reason
                )
                self._mark_dead(b, downstream_reason)
                return

        # 其它情况继续等（也可能此时 fire 条件已经满足——非 critical slot 不可达 +
        # 其他都满足）
        self._maybe_fire(b)

    # ── 触发 ─────────────────────────────────────────────────────────

    def _maybe_fire(self, b: Bucket) -> None:
        if not b.can_fire():
            return
        b.state = BucketState.FIRING
        logger.debug("[BucketRegistry] firing bucket %s", b.bucket_id)
        # 旧式单测兼容：如果挂了 on_fire 同步回调，立即调用（用于单测断言）
        if self.on_fire is not None:
            self.on_fire(b)
        # NodeController 路径：放进 pending 队列，由调用方 await 取出
        self._pending_fires.append(b)
        # FIRING → DONE 由 NodeController 在 forward + ctrl 全发完后调
        # mark_done() 切。

    def _mark_dead(self, b: Bucket, reason: UnreachableReason) -> None:
        # 旧式单测兼容
        if self.on_dead is not None:
            self.on_dead(b, reason)
        # NodeController 路径
        self._pending_deads.append((b, reason))
        self._retire(b, BucketState.DEAD)

    def fail_bucket(
        self,
        b: Bucket,
        error_payload: Dict[str, Any],
    ) -> None:
        """将框架内部处理失败的桶落为 ERROR，并排队向下游传播。

        merge/count 解码发生在业务 forward 之外，不能依赖 ``_run_forward`` 的异常
        收尾。该入口同时支持 WAITING 和 FIRING 桶，确保失败后写 tombstone，不留下
        永远无法再次 fire 的 live bucket。
        """
        if self.live_buckets.get(b.bucket_id) is not b:
            return
        b.error_payloads.setdefault("__bucket_runtime__", dict(error_payload))
        self._mark_dead(b, UnreachableReason.ERROR)

    # ── pending 队列出口（NodeController 同步路径用）─────────────────

    def pop_pending_fires(self) -> List[Bucket]:
        out = self._pending_fires
        self._pending_fires = []
        return out

    def pop_pending_deads(self) -> List[Tuple[Bucket, UnreachableReason]]:
        out = self._pending_deads
        self._pending_deads = []
        return out

    # ── 由 NodeController 显式调用 ───────────────────────────────────

    def mark_done(self, bid: BucketId) -> None:
        """forward + ctrl 全发完后调，桶进入 DONE 并写 tombstone。"""
        b = self.live_buckets.get(bid)
        if b is None:
            return
        self._retire(b, BucketState.DONE)

    # ── 查询 / 调试 ──────────────────────────────────────────────────

    def get_bucket(self, bid: BucketId) -> Optional[Bucket]:
        return self.live_buckets.get(bid)

    def is_tombstoned(self, bid: BucketId) -> bool:
        return bid in self.tombstone_keys

    def in_flight_count(self) -> int:
        return len(self.live_buckets)

    def dump_state(self) -> List[Dict[str, Any]]:
        """调试用：返回所有 live 桶的 (id, required, received, eos, unreachable, state)。"""
        out = []
        for bid, b in self.live_buckets.items():
            out.append({
                "bucket_id": bid,
                "required": sorted(b.required_inputs),
                "received_satisfied": sorted(b.received_satisfied()),
                "slot_eos": sorted(b.slot_eos),
                "unreachable": sorted(b.unreachable_inputs),
                "state": b.state.value,
            })
        return out
