"""ActivationSLBController（§6）：SessionLoadBalance 节点的激活粒度排队 + 出站 seq 生成。

按 REFACTOR_PROMPT.md §6 / §6.5-bis 实现。

核心：
- 排队粒度 ``QueueKey = (session_id, gc_rid, role.interface)`` —— 同 key 严格串行
- 入站的是"激活就绪事件"（``ActivationReadyEvent``，已由 Bucket 判完"等齐 input"），
  SLB 仅按 seq_id 排序 + 严格串行，不再自己判齐
- group 落定机制：同一帧（seq）在每个 OR group 上各落定一次（fire 或 DEAD），
  N 个 group 全落定才推进 expected_next_seq（解决"一帧 yield → 多 group 激活"的乱序）
- 入站按 ``first_seq`` 钉死 ``expected_next_seq`` 起点（解决网络乱序首帧不是 seq=0）
- 出站：``counters`` GC 内单调递增，``first_seqs`` 跨激活共享

本模块 **不**：
- 调 forward（业务侧 callback；由 NodeController 注入 ``run_activation_fn``）
- 直接接 transport（由 NodeController 在 ``run_activation_fn`` 内部走）
- 维护 activation_id（由 NodeController 算）
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Dict, List, Optional, Tuple

from omni_flow.control_flow.graph.static_plan import NodeKey
from omni_flow.control_flow.runtime.transport import FrameMessage

logger = logging.getLogger(__name__)


QueueKey = Tuple[str, str, NodeKey]   # (session_id, gc_rid, role_interface_name)


# ============================================================================
# 激活粒度排队（§6 + 用户语义"OR group 独立触发，每个 ready 的 group 各 fire 一次"）
#
# 注：早期设计的"消息级排队" SLBController（on_inbound + 单 seq 单 forward）已删除。
# 重构后 SLB 节点上"一帧 yield = 多个 OR group 各激活一次"，消息粒度表达不了，
# 权威实现为下方 ActivationSLBController（按激活粒度排队 + group 落定机制）。
# ============================================================================

@dataclass
class ActivationReadyEvent:
    """一次"激活就绪"事件——准备调 forward 的所有信息已具备。

    - 直连 ARRIVED 触发：每条 ARRIVED 一个事件
    - 汇聚桶 fire 触发：桶 fire 一个事件

    SLB 按 ``seq_id[1]`` 排队：跨 yield 严格序，同 yield 内按到达序串行。

    字段：
    - ``seq_id``：排队键（来自上游 multi-yield 节点透传或自身生成）
    - ``first_seq``：钉死 expected 起点用（§6.2）
    - ``or_group``：本激活属于哪个 OR group——用于"group 落定"机制（§4.7 重构后）
    - ``seq_range``：本激活覆盖的所有 seq（关键：汇聚桶里 pre-sink multi-yield M
      帧累积时，桶里多个 payload 可能携带不同 seq_id；本 fire 事件代表这些 seq
      在该 group 上**全部**落定。SLB 用此把 seq_range 内每个 seq 都标 settled）。
      默认 None 表示"仅 ``seq_id`` 本身"。
    - ``run_fn``：本事件的 forward 调用闭包（NodeController 准备好后传进来）
    - ``session_id`` / ``gc_rid``：SLB QueueKey 第一二段
    - ``debug_tag``：调试用——记录激活来源（"direct/input_0"/"bucket/input_2"）
    """
    seq_id: Optional[Tuple[NodeKey, int]]
    first_seq: Optional[Tuple[NodeKey, int]]
    or_group: str
    run_fn: Callable[[], Awaitable[None]]
    session_id: Optional[str]
    gc_rid: str
    seq_range: Optional[List[int]] = None
    debug_tag: str = ""
    # 同 seq 内二级保序键：每个上游节点 → 该 src 触及本桶的 yield 序（同 src 多帧取
    # min）。SLB 据此让 decode（prefix_matching yield=1）等 recompute（yield=0）先跑。
    src_yield_idx: Dict[NodeKey, int] = field(default_factory=dict)


# 处理一次 ActivationReadyEvent 的 callback。NodeController 注入。
RunActivationFn = Callable[[ActivationReadyEvent], Awaitable[None]]


@dataclass
class _ActivationQueueState:
    """每个 QueueKey 一份的"激活粒度"队列状态。

    新模型（"group 落定"机制）：
    - ``pending[seq]``: 该 seq 下已 fire 入队的 ActivationReadyEvent 列表
    - ``settled_groups[seq]``: 该 seq 下已落定的 OR group 集合（fire 或 DEAD）
    - ``expected_next_seq``: 期望 fire 的下一个 seq；初始用 first_seq 钉死
    - ``in_flight``: head 在跑则 True，等本激活完成后才推下一个

    推进条件：``in_flight=False`` 且 ``pending[next_committed_seq]`` 空 且
    ``settled_groups[next_committed_seq]`` 覆盖了所有 OR group → 推 next+1。
    """
    pending: Dict[int, list] = field(default_factory=dict)  # list of ActivationReadyEvent
    settled_groups: Dict[int, set] = field(default_factory=dict)  # seq -> Set[or_group]
    expected_next_seq: Optional[int] = None
    in_flight: bool = False
    # 兼容字段（与 _QueueState 共用计数）
    counters_seq: int = 0
    first_seq: Optional[Tuple[NodeKey, int]] = None
    # 同 seq 内二级保序前沿：seq → {上游节点 → 已跑过的最高 yield_idx}（初始 -1）。
    # 放行 event ⟺ 它每个 src 的 yield_idx <= 前沿+1；跑完抬前沿。per-seq 隔离。
    yield_frontier: Dict[int, Dict[NodeKey, int]] = field(default_factory=dict)


class ActivationSLBController:
    """激活粒度的 SLB 队列（per SLB node），含"group 落定"推进机制。

    入队的是"激活就绪事件"（``ActivationReadyEvent``），已经完成了"等齐 input"的
    判定（由 Bucket 负责）。SLB 仅负责按 seq_id 排序 + 严格串行。

    **group 落定机制（防"yield 顺序错乱"）**：

    SLB 节点静态有 N 个 OR group。每帧 yield 在每个 group 上都会落定一次：
      - fire 落定：``submit_fire(ev)`` —— 该 group 在该 seq 下产生了一次激活，事件入队
      - DEAD 落定：``submit_group_dead(seq, or_group, session_id, gc_rid, first_seq)``
                  —— 该 group 在该 seq 下不会激活（直连 UNREACHABLE / 汇聚桶 DEAD）

    SLB 推进 ``expected_next_seq`` 的条件（缺一不可）：
      1) 当前 seq 已落定的 group 数 ≥ ``total_or_groups``（所有 group 状态明朗）
      2) 当前 seq 的 fire 队列已排空（已入队的事件全跑完）
      3) 不在 in_flight

    满足后 expected_next_seq += 1，循环检查下一帧是否可推进。

    跨 seq 严格保序；同 seq 内按 fire 入队顺序串行。
    """

    def __init__(self, *, node_key: NodeKey, interface_name: str,
                 total_or_groups: int,
                 run_activation_fn: RunActivationFn):
        self.node_key = node_key
        self.interface_name = interface_name
        self.total_or_groups = total_or_groups
        self._run = run_activation_fn
        self._queues: Dict[QueueKey, _ActivationQueueState] = {}

    @staticmethod
    def _qkey(ev: ActivationReadyEvent, interface_name: str) -> QueueKey:
        sid = ev.session_id if ev.session_id is not None else ""
        return (sid, ev.gc_rid, interface_name)

    def _state(self, qkey: QueueKey) -> _ActivationQueueState:
        st = self._queues.get(qkey)
        if st is None:
            st = _ActivationQueueState()
            self._queues[qkey] = st
        return st

    def _init_expected_if_needed(
        self, st: _ActivationQueueState,
        seq_id: Optional[Tuple[NodeKey, int]],
        first_seq: Optional[Tuple[NodeKey, int]],
    ) -> None:
        """第一次见某 qkey 时，用 first_seq 钉死 expected_next_seq 起点（§6.2）。"""
        if st.expected_next_seq is not None:
            return
        if first_seq is not None:
            st.expected_next_seq = first_seq[1]
        elif seq_id is not None:
            st.expected_next_seq = seq_id[1]
        else:
            st.expected_next_seq = 0

    async def submit_fire(self, ev: ActivationReadyEvent) -> None:
        """提交一个 fire 落定事件——该 OR group 在该 seq 下激活了 forward。

        如果 ev.seq_range 给定（汇聚桶累积多 seq fire 的场景），事件的"实际
        排队 seq"取 ``min(seq_range)``，并把 seq_range 内每个 seq 都在本
        OR group 下标 settled。这样 SLB 推进 expected 时能跨过这一桶累积的
        K 个 seq，按"该桶覆盖 seq 范围"推进而不卡。
        """
        qkey = self._qkey(ev, self.interface_name)
        st = self._state(qkey)
        self._init_expected_if_needed(st, ev.seq_id, ev.first_seq)

        # 决定本事件入队 seq + 落定哪些 seq 的 group
        if ev.seq_range:
            seq_int = min(ev.seq_range)
            settled_seqs = list(ev.seq_range)
        else:
            seq_int = ev.seq_id[1] if ev.seq_id is not None else st.expected_next_seq
            settled_seqs = [seq_int]

        st.pending.setdefault(seq_int, []).append(ev)
        for s in settled_seqs:
            st.settled_groups.setdefault(s, set()).add(ev.or_group)
        logger.debug(
            "[ActSLB %s] FIRE seq=%d group=%s tag=%s seq_range=%s settled@seq=%d/%d qkey=%s",
            self.interface_name, seq_int, ev.or_group, ev.debug_tag,
            settled_seqs, len(st.settled_groups[seq_int]), self.total_or_groups, qkey,
        )
        await self._try_advance(qkey)

    async def submit_group_dead(
        self, *, seq_id: Optional[Tuple[NodeKey, int]],
        first_seq: Optional[Tuple[NodeKey, int]],
        or_group: str,
        session_id: Optional[str],
        gc_rid: str,
    ) -> None:
        """提交一个 DEAD 落定信号——该 OR group 在该 seq 下不会激活。

        触发场景：
          - 直连 group 收到 UNREACHABLE 时（本节点是 SLB）
          - 汇聚 group 桶 DEAD 时（本节点是 SLB）
        """
        sid = session_id if session_id is not None else ""
        qkey = (sid, gc_rid, self.interface_name)
        st = self._state(qkey)
        self._init_expected_if_needed(st, seq_id, first_seq)

        seq_int = seq_id[1] if seq_id is not None else st.expected_next_seq
        st.settled_groups.setdefault(seq_int, set()).add(or_group)
        logger.debug(
            "[ActSLB %s] DEAD seq=%d group=%s settled=%d/%d qkey=%s",
            self.interface_name, seq_int, or_group,
            len(st.settled_groups[seq_int]), self.total_or_groups, qkey,
        )
        await self._try_advance(qkey)

    # 兼容旧 API
    submit = submit_fire

    @staticmethod
    def _event_releasable(ev: "ActivationReadyEvent", frontier: Dict[NodeKey, int]) -> bool:
        """event 是否可放行：它每个上游 src 的 yield_idx 都 <= 该 src 前沿+1。

        空 src_yield_idx（单 event / presink 累积 / 直连）恒放行；decode(idx=1) 在
        recompute(idx=0) 跑完前被挡；同 idx 并列兄弟都放行、流式不互卡。
        """
        for src, idx in ev.src_yield_idx.items():
            if idx > frontier.get(src, -1) + 1:
                return False
        return True

    async def _try_advance(self, qkey: QueueKey) -> None:
        st = self._state(qkey)
        if st.in_flight or st.expected_next_seq is None:
            return

        # 循环：尝试在当前 seq 跑队头；若当前 seq 落定满 + 队空 → 推 next_seq
        # 同步推多步直到无事可做 / 进入 in_flight
        while True:
            expected = st.expected_next_seq
            events = st.pending.get(expected, [])
            if events:
                # 同 seq 内二级保序：挑第一个前沿就绪（_event_releasable）的 event 放行。
                frontier = st.yield_frontier.setdefault(expected, {})
                settled_now = (
                    len(st.settled_groups.get(expected, set())) >= self.total_or_groups
                )
                pos = None
                for i, e in enumerate(events):
                    if self._event_releasable(e, frontier):
                        pos = i
                        break
                if pos is None:
                    # 无就绪 event：group 未落定满 → 更早 yield 可能在路上，阻塞等；
                    # 已落定满 → 桶都到齐、不会再有更早 yield，放行最小 idx 者防死等
                    # （覆盖 presink 前置帧本地 pending、只剩大 idx 命中帧的场景）。
                    if not settled_now:
                        return
                    pos = min(
                        range(len(events)),
                        key=lambda i: (
                            min(events[i].src_yield_idx.values(), default=0), i
                        ),
                    )
                ev = events.pop(pos)
                if not events:
                    del st.pending[expected]
                st.in_flight = True
                try:
                    await self._run(ev)
                finally:
                    st.in_flight = False
                # 跑完抬高该 event 各 src 的前沿到实际跑的 idx（"已跑到的最高水位线"，
                # 判据 idx<=前沿+1 里已含 +1，故此处不用 +1）。用 =idx 而非 +=1 是为容忍
                # 跳号：presink 前置帧 pending 后可能只跑 idx=3，+=1 会算错水位。取
                # max 防倒退（同 seq 多 event 抬同一 src 时单调不降）。
                for src, idx in ev.src_yield_idx.items():
                    if idx > frontier.get(src, -1):
                        frontier[src] = idx
                # 跑完后继续循环：同 seq 还有事件 → 继续；空了看落定能否推进
                continue

            # 当前 seq 队列空。如果该 seq 所有 group 已落定 → 推进；否则等。
            settled = st.settled_groups.get(expected, set())
            if len(settled) >= self.total_or_groups:
                logger.debug(
                    "[ActSLB %s] advance seq %d → %d (settled=%s)",
                    self.interface_name, expected, expected + 1, sorted(settled),
                )
                # 清理本 seq 的状态
                st.settled_groups.pop(expected, None)
                st.yield_frontier.pop(expected, None)
                st.expected_next_seq = expected + 1
                continue

            # 当前 seq 还有 group 没落定 → 等
            return

    # ───── 出站 seq / first_seq 生成（§6.3）─────────────────────────

    def allocate_outbound_seq(
        self,
        msg: FrameMessage,
    ) -> Tuple[Tuple[NodeKey, int], Tuple[NodeKey, int]]:
        """forward 每帧出站时取一个 (seq_id, first_seq)。

        与旧 SLBController.allocate_outbound_seq 同语义：计数器 GC 内单调递增
        （跨激活共享）；first_seq 在 GC 内第一次出站时记录。
        """
        sid = msg.session_id if msg.session_id is not None else ""
        qkey = (sid, msg.gc_rid, self.interface_name)
        st = self._state(qkey)
        slb_seq = st.counters_seq
        st.counters_seq = slb_seq + 1
        outbound_seq_id = (self.node_key, slb_seq)
        if st.first_seq is None:
            st.first_seq = outbound_seq_id
        return outbound_seq_id, st.first_seq

    # ───── 调试查询 ─────────────────────────────────────────────────

    def queue_state_for(self, session_id: str, gc_rid: str) -> Dict:
        qkey = (session_id, gc_rid, self.interface_name)
        st = self._state(qkey)
        return {
            "expected_next_seq": st.expected_next_seq,
            "in_flight": st.in_flight,
            "pending_seqs": sorted(st.pending.keys()),
            "pending_total": sum(len(v) for v in st.pending.values()),
        }
