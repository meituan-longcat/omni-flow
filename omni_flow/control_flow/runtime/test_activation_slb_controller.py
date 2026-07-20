"""ActivationSLBController 单测（§6 / §6.5-bis）。

按 REFACTOR_PROMPT.md §6 的权威行为写断言（不是复述实现）：

- §6.1  排队粒度 QueueKey=(session, gc, interface)：同 key 严格串行；跨维度独立。
- §6.2  first_seq 钉死 expected 起点（_init_expected_if_needed）——expected 从
        first_seq 起算，而非第一条到达的实际 seq。
- §6.2/§6.5-bis  group 落定推进：当前 seq 上 total_or_groups 个 OR group 全落定
        （submit_fire 或 submit_group_dead）+ fire 队列排空 + 非 in_flight → expected+1。
- 跨 seq 严格序；同 seq 内按 fire 入队序串行。
- §6.5-bis  seq_range：菱形累积桶一次 fire 覆盖多 seq，这些 seq 一并标 settled，
        expected 推进能一次跨过整段。
- §6.3  出站 allocate_outbound_seq：counters GC 内单调递增（跨激活共享）；first_seq
        首次出站记录、其后复用。
- §6.4  跨 graph_call 独立：不同 gc_rid 各自独立队列/计数器。

注：本类**不**实现旧 SLBController 的"上游 EOS 跳号兜底"——推进改靠 group 落定，
故不测 on_upstream_eos / 跳号（那是已删除的早期设计，§15.4）。
"""

from __future__ import annotations

import unittest
from dataclasses import dataclass
from typing import List, Optional, Tuple

from omni_flow.control_flow.runtime.slb_controller import (
    ActivationReadyEvent,
    ActivationSLBController,
)


# ── 测试脚手架 ──────────────────────────────────────────────────────────


class _Recorder:
    """记录 run_activation_fn 的调用顺序，用 debug_tag 标识每次激活。"""

    def __init__(self) -> None:
        self.calls: List[str] = []

    async def run(self, ev: ActivationReadyEvent) -> None:
        self.calls.append(ev.debug_tag)


def _ctrl(
    rec: _Recorder,
    *,
    total_or_groups: int = 1,
    node_key: str = "llm.merge",
    interface_name: str = "merge",
) -> ActivationSLBController:
    return ActivationSLBController(
        node_key=node_key,
        interface_name=interface_name,
        total_or_groups=total_or_groups,
        run_activation_fn=rec.run,
    )


def _ev(
    *,
    seq: Optional[int],
    group: str,
    tag: str,
    first_seq_n: Optional[int] = 0,
    session: Optional[str] = "s",
    gc: str = "gc",
    seq_range: Optional[List[int]] = None,
    node_key: str = "llm.merge",
    src_yield_idx: Optional[dict] = None,
) -> ActivationReadyEvent:
    seq_id = (node_key, seq) if seq is not None else None
    first_seq = (node_key, first_seq_n) if first_seq_n is not None else None
    return ActivationReadyEvent(
        seq_id=seq_id,
        first_seq=first_seq,
        or_group=group,
        run_fn=lambda: None,  # ActivationSLBController 调 run_activation_fn(ev)，不用 ev.run_fn
        session_id=session,
        gc_rid=gc,
        seq_range=seq_range,
        debug_tag=tag,
        src_yield_idx=src_yield_idx or {},
    )


@dataclass
class _MsgStub:
    """allocate_outbound_seq 只读 msg.session_id / msg.gc_rid。"""

    session_id: Optional[str]
    gc_rid: str


# ── §6.2 first_seq 钉死起点 + 单 group 顺序 ─────────────────────────────


class TestActivationSLB(unittest.IsolatedAsyncioTestCase):

    async def test_single_group_in_order_fires_immediately(self):
        """单 OR group：seq 0,1,2 顺序到 → 立即依序 fire。"""
        rec = _Recorder()
        slb = _ctrl(rec, total_or_groups=1)
        await slb.submit_fire(_ev(seq=0, group="g0", tag="f0"))
        await slb.submit_fire(_ev(seq=1, group="g0", tag="f1"))
        await slb.submit_fire(_ev(seq=2, group="g0", tag="f2"))
        self.assertEqual(rec.calls, ["f0", "f1", "f2"])

    async def test_first_seq_pins_expected_start(self):
        """§6.2：首帧 first_seq=(node,5) → expected 从 5 起，seq 5 立即 fire（不卡 0）。"""
        rec = _Recorder()
        slb = _ctrl(rec, total_or_groups=1)
        await slb.submit_fire(_ev(seq=5, group="g0", tag="f5", first_seq_n=5))
        self.assertEqual(rec.calls, ["f5"])
        await slb.submit_fire(_ev(seq=6, group="g0", tag="f6", first_seq_n=5))
        self.assertEqual(rec.calls, ["f5", "f6"])

    async def test_out_of_order_arrival_reordered_by_seq(self):
        """乱序到达（seq 2 先于 0/1）→ 仍按 seq 序 fire（跨 seq 严格序）。"""
        rec = _Recorder()
        slb = _ctrl(rec, total_or_groups=1)
        await slb.submit_fire(_ev(seq=2, group="g0", tag="f2"))
        self.assertEqual(rec.calls, [], "seq2 不该先于 seq0 fire")
        await slb.submit_fire(_ev(seq=1, group="g0", tag="f1"))
        self.assertEqual(rec.calls, [], "seq1 仍卡在 seq0 之后")
        await slb.submit_fire(_ev(seq=0, group="g0", tag="f0"))
        self.assertEqual(rec.calls, ["f0", "f1", "f2"])

    # ── §6.2/§6.5-bis group 落定推进 ────────────────────────────────────

    async def test_multi_group_waits_all_groups_settled_before_advancing(self):
        """2 个 OR group：seq0 只 fire 了 g0 → 不能推进到 seq1，直到 seq0 的 g1 落定。"""
        rec = _Recorder()
        slb = _ctrl(rec, total_or_groups=2)
        # seq0 的 g0 fire；seq1 的 g0 也来了，但 seq0 还没全落定 → seq1 必须等
        await slb.submit_fire(_ev(seq=0, group="g0", tag="s0g0"))
        await slb.submit_fire(_ev(seq=1, group="g0", tag="s1g0"))
        self.assertEqual(rec.calls, ["s0g0"], "seq0 仅 g0 落定，seq1 不能抢跑")
        # seq0 的 g1 也 fire → seq0 两 group 落定 → 推进到 seq1，s1g0 跑
        await slb.submit_fire(_ev(seq=0, group="g1", tag="s0g1"))
        self.assertEqual(rec.calls, ["s0g0", "s0g1", "s1g0"])

    async def test_group_dead_counts_as_settled(self):
        """submit_group_dead 也算落定：seq0 g0 fire + g1 DEAD → 推进到 seq1。"""
        rec = _Recorder()
        slb = _ctrl(rec, total_or_groups=2)
        await slb.submit_fire(_ev(seq=1, group="g0", tag="s1g0"))  # 先到，等
        await slb.submit_fire(_ev(seq=0, group="g0", tag="s0g0"))
        self.assertEqual(rec.calls, ["s0g0"], "seq0 g1 未落定，seq1 等")
        # g1 在 seq0 上 DEAD（不激活）→ seq0 落定满 → 推进
        await slb.submit_group_dead(
            seq_id=("llm.merge", 0), first_seq=("llm.merge", 0),
            or_group="g1", session_id="s", gc_rid="gc",
        )
        self.assertEqual(rec.calls, ["s0g0", "s1g0"])

    async def test_all_groups_dead_advances_without_fire(self):
        """整帧无激活（所有 group DEAD）也要推进，不能卡住后续帧。"""
        rec = _Recorder()
        slb = _ctrl(rec, total_or_groups=2)
        await slb.submit_fire(_ev(seq=1, group="g0", tag="s1g0"))  # 等 seq0 落定
        await slb.submit_group_dead(
            seq_id=("llm.merge", 0), first_seq=("llm.merge", 0),
            or_group="g0", session_id="s", gc_rid="gc",
        )
        await slb.submit_group_dead(
            seq_id=("llm.merge", 0), first_seq=("llm.merge", 0),
            or_group="g1", session_id="s", gc_rid="gc",
        )
        self.assertEqual(rec.calls, ["s1g0"], "seq0 全 DEAD 应跨过，seq1 放行")

    async def test_same_seq_fire_order_serialized(self):
        """同 seq 内多个 fire 事件按入队顺序串行（§6.5-bis "同 seq 内按 fire 入队序串行"）。

        契约：同一帧的多个 group fire 是在该 seq 推进发生**之前**全部就位的。用
        total_or_groups=2 把 seq0 卡住（未集满不推进），先后塞 g0、g1 两个 fire——
        二者都在 seq0 上、推进前到位，应按入队序 a→b 依次跑，跑完 seq0 落定满才推进。
        """
        rec = _Recorder()
        slb = _ctrl(rec, total_or_groups=2)
        await slb.submit_fire(_ev(seq=0, group="g0", tag="a"))
        # g0 fire 后 seq0 仅 1/2 落定，不推进；此时 g1 fire 仍落在 seq0
        await slb.submit_fire(_ev(seq=0, group="g1", tag="b"))
        self.assertEqual(rec.calls, ["a", "b"])

    # ── 同 seq 内二级保序（run-level 桶间按上游 yield 序阻塞）────────────────

    async def test_same_seq_blocks_later_yield_until_earlier_runs(self):
        """decode(prefix_matching yield=1)先到也必须等 recompute(yield=0)先跑（阻塞保序）。"""
        rec = _Recorder()
        slb = _ctrl(rec, total_or_groups=3)
        pm = "llm.prefix_matching"
        # decode(idx=1)先到：1 > 前沿(-1)+1=0 → 阻塞，不跑
        await slb.submit_fire(
            _ev(seq=0, group="g_dec", tag="decode", src_yield_idx={pm: 1})
        )
        self.assertEqual(rec.calls, [], "decode(idx1)先到应被挡住，等 recompute(idx0)")
        # recompute(idx=0)到：0 <= 0 → 跑；前沿抬到 0 → decode(1<=1)解锁
        await slb.submit_fire(
            _ev(seq=0, group="g_rec", tag="recompute", src_yield_idx={pm: 0})
        )
        self.assertEqual(
            rec.calls, ["recompute", "decode"],
            "recompute(idx0)先跑，前沿推进后 decode(idx1)才放行",
        )

    async def test_same_seq_same_yield_idx_no_block(self):
        """同一上游对不同桶给相同 yield_idx（并列，非定序）→ 不互相阻塞，流式跑。"""
        rec = _Recorder()
        slb = _ctrl(rec, total_or_groups=3)
        pm = "llm.prefix_matching"
        await slb.submit_fire(_ev(seq=0, group="g0", tag="a", src_yield_idx={pm: 0}))
        self.assertEqual(rec.calls, ["a"], "idx0 立即跑，不等其他 group")
        await slb.submit_fire(_ev(seq=0, group="g1", tag="b", src_yield_idx={pm: 0}))
        self.assertEqual(rec.calls, ["a", "b"], "同 idx 并列，b 也立即跑")

    async def test_same_seq_lone_high_idx_released_when_settled(self):
        """累积桶只剩大 idx 命中帧：落定满后兜底放行，不被前沿卡死。"""
        rec = _Recorder()
        slb = _ctrl(rec, total_or_groups=1)  # 单 group：fire 即落定满
        br = "llm.branch_a"
        await slb.submit_fire(
            _ev(seq=0, group="g0", tag="acc", src_yield_idx={br: 3})
        )
        self.assertEqual(
            rec.calls, ["acc"],
            "累积桶单 event、落定满 → 放行，不被大 idx 前沿卡死",
        )

    # ── §6.5-bis seq_range（菱形累积桶一次 fire 覆盖多 seq）────────────────

    async def test_seq_range_settles_whole_span_and_advances_past(self):
        """seq_range=[0,1,2] 的一次 fire → seq 0/1/2 全标 settled → 推进直接跳到 seq3。"""
        rec = _Recorder()
        slb = _ctrl(rec, total_or_groups=1)
        # 一个 fire 事件覆盖 seq 0..2（菱形 root 累积）
        await slb.submit_fire(
            _ev(seq=0, group="g0", tag="span", seq_range=[0, 1, 2])
        )
        self.assertEqual(rec.calls, ["span"])
        # 后续 seq3 直接放行（说明 expected 已跨过 0/1/2 到 3）
        await slb.submit_fire(_ev(seq=3, group="g0", tag="f3"))
        self.assertEqual(rec.calls, ["span", "f3"])

    async def test_seq_range_enqueues_at_min_seq(self):
        """§6.5-bis：seq_range 事件按 min(seq_range) 入队——乱序到达仍正确排序。"""
        rec = _Recorder()
        slb = _ctrl(rec, total_or_groups=1)
        # 先来一个覆盖 [2,3] 的事件（min=2）→ 应等 seq0/1
        await slb.submit_fire(
            _ev(seq=2, group="g0", tag="span23", seq_range=[2, 3], first_seq_n=0)
        )
        self.assertEqual(rec.calls, [], "min(seq_range)=2 不该先于 seq0/1")
        await slb.submit_fire(_ev(seq=0, group="g0", tag="f0", seq_range=[0, 1]))
        self.assertEqual(rec.calls, ["f0", "span23"])

    # ── §6.1 / §6.4 隔离 ────────────────────────────────────────────────

    async def test_queues_isolated_across_gc(self):
        """§6.4：不同 gc_rid 各自独立队列——一个 gc 卡住不影响另一个。"""
        rec = _Recorder()
        slb = _ctrl(rec, total_or_groups=1)
        # gc_a 的 seq1 先到（卡，等 seq0）；gc_b 的 seq0 到 → 立即 fire（不受 gc_a 影响）
        await slb.submit_fire(_ev(seq=1, group="g0", tag="a_s1", gc="gc_a"))
        await slb.submit_fire(_ev(seq=0, group="g0", tag="b_s0", gc="gc_b"))
        self.assertEqual(rec.calls, ["b_s0"], "gc_b 独立放行，不被 gc_a 卡的 seq1 影响")

    async def test_queues_isolated_across_session(self):
        """§6.1：不同 session 各自独立队列。"""
        rec = _Recorder()
        slb = _ctrl(rec, total_or_groups=1)
        await slb.submit_fire(_ev(seq=1, group="g0", tag="s1_seq1", session="s1"))
        await slb.submit_fire(_ev(seq=0, group="g0", tag="s2_seq0", session="s2"))
        self.assertEqual(rec.calls, ["s2_seq0"])

    # ── §6.3 出站 seq / first_seq ───────────────────────────────────────

    async def test_outbound_seq_monotonic_and_first_seq_pinned(self):
        """§6.3：counters GC 内单调递增（跨激活共享）；first_seq 首次出站记录后复用。"""
        rec = _Recorder()
        slb = _ctrl(rec, total_or_groups=1)
        msg = _MsgStub(session_id="s", gc_rid="gc")
        sid0, first0 = slb.allocate_outbound_seq(msg)
        sid1, first1 = slb.allocate_outbound_seq(msg)
        sid2, first2 = slb.allocate_outbound_seq(msg)
        self.assertEqual(sid0, ("llm.merge", 0))
        self.assertEqual(sid1, ("llm.merge", 1))
        self.assertEqual(sid2, ("llm.merge", 2))
        # first_seq 永远是首次出站的 seq_id
        self.assertEqual(first0, ("llm.merge", 0))
        self.assertEqual(first1, ("llm.merge", 0))
        self.assertEqual(first2, ("llm.merge", 0))

    async def test_outbound_counters_isolated_across_gc(self):
        """§6.4：出站计数器也按 (session,gc,interface) 隔离。"""
        rec = _Recorder()
        slb = _ctrl(rec, total_or_groups=1)
        a = _MsgStub(session_id="s", gc_rid="gc_a")
        b = _MsgStub(session_id="s", gc_rid="gc_b")
        sid_a0, _ = slb.allocate_outbound_seq(a)
        sid_a1, _ = slb.allocate_outbound_seq(a)
        sid_b0, _ = slb.allocate_outbound_seq(b)
        self.assertEqual(sid_a0, ("llm.merge", 0))
        self.assertEqual(sid_a1, ("llm.merge", 1))
        self.assertEqual(sid_b0, ("llm.merge", 0), "gc_b 计数器从 0 独立起算")


if __name__ == "__main__":
    unittest.main()
