"""timeline 核心单元测试（M1）。

覆盖：t-digest 分位精度 + merge + 序列化；RunningStat；Span.intervals 取差 + 单调；
WindowedStat 滑窗；Aggregator 双轨；TimelineRecorder 加锁记录 + 会话化 profile；
record no-op（关闭态 / forward 外）。
"""

from __future__ import annotations

import numpy as np
import pytest

from omni_flow.control_flow.timeline import config
from omni_flow.control_flow.timeline.aggregator import Aggregator, StatSnapshot
from omni_flow.control_flow.timeline.event import Span, SpanKey
from omni_flow.control_flow.timeline.recorder import TimelineRecorder
from omni_flow.control_flow.timeline.stats import RunningStat, TDigest


# ── t-digest ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("gen", [
    lambda: np.random.uniform(0, 1000, 50000),
    lambda: np.random.exponential(50, 50000),
    lambda: np.random.normal(100, 15, 50000),
])
def test_tdigest_accuracy(gen):
    data = gen()
    td = TDigest(delta=100)
    for x in data:
        td.add(float(x))
    for q in (0.1, 0.5, 0.9, 0.99):
        true = np.percentile(data, q * 100)
        est = td.quantile(q)
        rel = abs(est - true) / (abs(true) + 1e-9)
        assert rel < 0.03, f"p{q} rel err {rel:.3%} too big (true={true}, est={est})"


def test_tdigest_merge_lossless():
    data = np.random.exponential(50, 80000)
    parts = [TDigest(delta=100) for _ in range(4)]
    for i, x in enumerate(data):
        parts[i % 4].add(float(x))
    merged = TDigest(delta=100)
    for p in parts:
        merged.merge(p)
    for q in (0.5, 0.9, 0.99):
        true = np.percentile(data, q * 100)
        est = merged.quantile(q)
        assert abs(est - true) / (abs(true) + 1e-9) < 0.03


def test_tdigest_serialize_roundtrip():
    td = TDigest(delta=100)
    for x in np.random.exponential(50, 20000):
        td.add(float(x))
    d = td.to_dict()
    td2 = TDigest.from_dict(d)
    assert abs(td2.quantile(0.5) - td.quantile(0.5)) < 1e-6
    assert abs(td2.quantile(0.99) - td.quantile(0.99)) < 1e-6


def test_tdigest_empty_and_edge():
    td = TDigest()
    assert td.quantile(0.5) != td.quantile(0.5)  # nan
    td.add(5.0)
    assert td.quantile(0.5) == 5.0
    td.add(float("nan"))
    td.add(float("inf"))
    assert td.quantile(0.9) == 5.0  # nan/inf ignored


def test_running_stat():
    st = RunningStat()
    for x in [1.0, 2.0, 3.0, 4.0]:
        st.add(x)
    assert st.count == 4
    assert st.avg == 2.5
    assert st.vmin == 1.0
    assert st.vmax == 4.0
    other = RunningStat()
    for x in [5.0, 6.0]:
        other.add(x)
    st.merge(other)
    assert st.count == 6
    assert st.vmax == 6.0
    assert abs(st.avg - 21.0 / 6) < 1e-9


# ── Span 取差 + 单调 ─────────────────────────────────────────────────────

def test_span_intervals_diff():
    key = SpanKey("gc1", "llm", "llm.generate", "act1")
    sp = Span(span_key=key)
    from omni_flow.control_flow.timeline.event import Event
    sp.events = [Event("_a", 1.0, 0), Event("_b", 1.5, 1), Event("_c", 3.0, 2)]
    ivs = sp.intervals()
    assert ivs == [("_a", "_b", pytest.approx(0.5)), ("_b", "_c", pytest.approx(1.5))]


def test_metric_intervals_generic_chain():
    """通用相邻取差：所有单次点（框架点+用户 mark）按记录顺序自动切段，无需特化。

    诉求：业务只插一个 name+时间戳，系统自动和前一个/后一个做差，看清整条链路每段。
    新增点无需改 metric_intervals。
    """
    from omni_flow.control_flow.timeline.event import Event
    key = SpanKey("gc", "llm", "llm.generate", "a", "input_0")
    sp = Span(span_key=key)
    # 真实时序：_activate → probe1 → probe2 → _yield(多实例,排除出链) → _end
    sp.events = [
        Event("_activate", 1.0, 0),
        Event("prefill_start", 1.1, 1),
        Event("prefill_done", 1.5, 2),
        Event("_yield", 1.6, 3, {"yield_idx": 0}),
        Event("_end", 1.7, 4),
    ]
    got = dict(sp.metric_intervals())
    # 所有单次点相邻取差，框架点去 "_" 前缀，用户点原样，统一 <prev>→<next>
    assert got["activate→prefill_start"] == pytest.approx(0.1)
    assert got["prefill_start→prefill_done"] == pytest.approx(0.4)
    # _yield 是多实例点被排除出链 → prefill_done 直连 end
    assert got["prefill_done→end"] == pytest.approx(0.2)
    # 无 link: / user: 前缀（已统一为通用相邻取差）
    assert not any(m.startswith("link:") or m.startswith("user:") for m in got)



def test_metric_intervals_dispatch_wait_names_are_canonical():
    """Dispatch/backpressure semantics are named in the collected data, not in UI."""
    from omni_flow.control_flow.timeline.event import Event
    sp = Span(span_key=SpanKey("gc", "llm", "llm.generate", "a", "input_0"))
    sp.events = [
        Event("_send_begin", 1.0, 0, {"yield_idx": 0}),
        Event("_send_done", 1.2, 1, {"yield_idx": 0}),
        Event("_send_begin", 1.3, 2, {"yield_idx": 1}),
        Event("_send_done", 1.5, 3, {"yield_idx": 1}),
    ]
    got = sp.metric_intervals()
    names = [name for name, _ in got]
    assert names.count("downstream_dispatch_wait") == 2
    assert "first_output_dispatch_wait" in names
    assert "subsequent_output_dispatch_wait" in names
    assert "_send" not in names

def test_total_dt_cross_clock_composition():
    """total = 跨角色首跳(wall) + 本地全程(monotonic)；O(1) 取首尾。"""
    from omni_flow.control_flow.timeline.event import Event
    # 有上游：total = 50ms(wall) + (5.5-5.0=500ms 本地)
    sp = Span(span_key=SpanKey("g", "llm", "llm.generate", "a", "input_0"),
              remote_send_wall=1000.0, arrive_wall=1000.05)
    sp.events = [Event("_start", 5.0, 0), Event("_activate", 5.04, 1),
                 Event("_end", 5.50, 2)]
    assert sp.total_dt() == pytest.approx(0.55)
    # 图入口无上游：退化纯本地全程
    sp2 = Span(span_key=SpanKey("g", "entry", "entry.src", "a", ""))
    sp2.events = [Event("_activate", 1.0, 0), Event("_end", 1.2, 1)]
    assert sp2.total_dt() == pytest.approx(0.2)
    # 空 span
    assert Span(span_key=SpanKey("g", "e", "n", "a", "")).total_dt() is None


def test_record_activate_isolates_reused_key():
    """同 span_key 被复用（旧 span 未 close）时，record_activate 先隔离旧激活，
    避免产出 iface_end→activate / begin→begin / end→end 畸形跨激活区间。"""
    config.set_enabled(True)
    try:
        rec = TimelineRecorder("llm")
        agg = rec.aggregator
        k = SpanKey("g", "llm", "llm.embedding_lookup", "a", "input_0")
        # 第一次激活【故意不 close】（模拟 _run_forward 重入 / 漏 close）
        rec.record_activate(k)
        rec.record(k, "_iface_begin"); rec.record(k, "_iface_end"); rec.record(k, "_end")
        # 第二次复用同 key → 应先 close 旧 span 再开新
        rec.record_activate(k)
        rec.record(k, "_iface_begin"); rec.record(k, "_iface_end"); rec.record(k, "_end")
        rec.close_span(k)
        agg.flush()
        names = set(agg.snapshot().data.keys())
        # 无跨激活畸形
        assert not any("_iface_end→activate" in n or "iface_begin→_iface_begin" in n
                       or "_iface_end→_iface_end" in n for n in names), names
        # 两次激活各产出干净 iface 段（count=2）
        m = "embedding_lookup/input_0/iface_begin→iface_end"
        assert m in agg.snapshot().data and agg.snapshot().data[m]["cum"].count == 2
    finally:
        config.set_enabled(False)


def test_recorder_monotonic_clamp():
    config.set_enabled(True)
    try:
        rec = TimelineRecorder("llm")
        key = SpanKey("gc1", "llm", "n", "a")
        rec.record(key, "_a", ts=10.0)
        rec.record(key, "_b", ts=5.0)   # 逆序 → 钳到 10.0
        with rec._lock:
            evs = rec._active[key].events
        assert evs[1].ts == 10.0
        for _a, _b, dt in rec._active[key].intervals():
            assert dt >= 0
    finally:
        config.set_enabled(False)


# ── WindowedStat ─────────────────────────────────────────────────────────

def test_windowed_stat_expiry():
    from omni_flow.control_flow.timeline.aggregator import WindowedStat
    w = WindowedStat(bucket_sec=10, n_buckets=90)
    base = 1_000_000.0
    # 旧数据（15min+ 前）
    w.add(1.0, base)
    # 最近数据
    now = base + 1000  # ~16min 后
    for _ in range(100):
        w.add(2.0, now)
    recent = w.window(60, now)
    assert recent.count == 100
    assert recent.vmin == 2.0 and recent.vmax == 2.0  # 旧 1.0 已过期


# ── Aggregator 双轨 ──────────────────────────────────────────────────────

def test_aggregator_dual_track():
    agg = Aggregator(flush_interval=100.0, windows=(60, 300, 900))
    key = SpanKey("gc1", "llm", "llm.generate", "a")
    from omni_flow.control_flow.timeline.event import Event
    for i in range(50):
        sp = Span(span_key=key)
        sp.events = [Event("_activate", float(i), 0),
                     Event("_end", float(i) + 0.02, 1)]
        agg.submit(sp)
    agg.flush()
    snap = agg.snapshot()
    name = "generate/activate→end"   # node "llm.generate" → iface "generate"
    assert name in snap.data
    assert "cum" in snap.data[name]
    assert snap.data[name]["cum"].count == 50
    assert "w60" in snap.data[name]
    # 序列化 roundtrip
    d = snap.to_dict()
    snap2 = StatSnapshot.from_dict(d)
    assert snap2.data[name]["cum"].count == 50


def test_aggregator_cross_role():
    agg = Aggregator(flush_interval=100.0)
    key = SpanKey("gc1", "entry", "entry.recv", "a")
    from omni_flow.control_flow.timeline.event import Event
    sp = Span(span_key=key, remote_send_wall=1000.0, arrive_wall=1000.05)
    sp.events = [Event("_start", 5.0, 0)]
    agg.submit(sp)
    agg.flush()
    snap = agg.snapshot()
    from omni_flow.control_flow.timeline.aggregator import CROSS_ROLE_METRIC
    name = f"recv/{CROSS_ROLE_METRIC}"          # node "entry.recv" → iface "recv"
    assert name in snap.data
    assert abs(snap.data[name]["cum"].avg - 0.05) < 1e-6


def test_aggregator_or_group_split():
    """同一 node 不同 OR group 的同名区间应分开统计（前缀含 or_group）。"""
    agg = Aggregator(flush_interval=100.0)
    from omni_flow.control_flow.timeline.event import Event
    for og, n in [("input_0", 3), ("input_1", 5)]:
        key = SpanKey("gc", "llm", "llm.generate", "a", og)
        for i in range(n):
            sp = Span(span_key=key)
            sp.events = [Event("_activate", float(i), 0),
                         Event("_end", float(i) + 0.1, 1)]
            agg.submit(sp)
    agg.flush()
    snap = agg.snapshot()
    assert snap.data["generate/input_0/activate→end"]["cum"].count == 3
    assert snap.data["generate/input_1/activate→end"]["cum"].count == 5


def test_record_value_counting():
    """record_value：数值直接统计（非取差），报表以 "#name" 展示。"""
    agg = Aggregator(flush_interval=100.0)
    key = SpanKey("gc", "llm", "llm.embedding_lookup", "a", "input_0")
    for bs in (16, 32, 32, 64):
        sp = Span(span_key=key)
        sp.values = [("batch_size", float(bs))]
        agg.submit(sp)
    agg.flush()
    snap = agg.snapshot()
    name = "embedding_lookup/input_0/#batch_size"
    assert name in snap.data
    st = snap.data[name]["cum"]
    assert st.count == 4
    assert abs(st.avg - 36.0) < 1e-9   # (16+32+32+64)/4
    assert st.vmin == 16 and st.vmax == 64


def test_record_value_repeated_preserves_weighted_samples():
    config.set_enabled(True)
    try:
        rec = TimelineRecorder("llm")
        key = SpanKey("gc", "llm", "llm.generate", "a", "input_0")
        rec.record(key, "_activate", ts=1.0)
        rec.record_value_repeated(key, "tpot_ms", 12.5, 8)
        rec.record(key, "_end", ts=1.1)
        rec.close_span(key)
        rec.aggregator.flush()
        st = rec.aggregator.snapshot().data["generate/input_0/#tpot_ms"]["cum"]
        assert st.count == 8
        assert st.avg == 12.5
    finally:
        config.set_enabled(False)
        rec.stop()


def test_recorder_record_value_api():
    """TimelineRecorder.record_value 端到端：enabled 时进 span.values。"""
    config.set_enabled(True)
    try:
        rec = TimelineRecorder("llm")
        key = SpanKey("gc", "llm", "llm.generate", "a", "input_0")
        rec.record(key, "_activate", ts=1.0)
        rec.record_value(key, "n_tokens", 128)
        rec.record_value(key, "n_tokens", "bad")   # 非数字 → 忽略，不抛
        rec.record(key, "_end", ts=1.2)
        rec.close_span(key)
        rec.aggregator.flush()
        snap = rec.aggregator.snapshot()
        vname = "generate/input_0/#n_tokens"
        assert vname in snap.data
        assert snap.data[vname]["cum"].count == 1
        assert snap.data[vname]["cum"].avg == 128.0
    finally:
        config.set_enabled(False)
        rec.stop()


# ── StatSnapshot merge（跨角色/实例）─────────────────────────────────────

def test_snapshot_merge():
    def make(n, val):
        agg = Aggregator(flush_interval=100.0)
        key = SpanKey("gc", "r", "n", "a")
        from omni_flow.control_flow.timeline.event import Event
        for _ in range(n):
            sp = Span(span_key=key)
            sp.events = [Event("_activate", 0.0, 0),
                         Event("_end", val, 1)]
            agg.submit(sp)
        agg.flush()
        return agg.snapshot()

    s1 = make(30, 0.1)
    s2 = make(70, 0.1)
    s1.merge(s2)
    name = "n/activate→end"          # node "n" → iface "n"
    assert s1.data[name]["cum"].count == 100


# ── TimelineRecorder 会话化 profile ──────────────────────────────────────

def test_recorder_profile_session():
    rec = TimelineRecorder("llm")
    key = SpanKey("gc1", "llm", "llm.generate", "a")
    from omni_flow.control_flow.timeline.event import Event

    rec.begin_profile_session("sess1")
    assert config.is_enabled()
    try:
        # 记两个点并 close → 进 session 专用轨
        rec.record(key, "_activate", ts=1.0)
        rec.record(key, "_end", ts=1.5)
        rec.close_span(key)
        snap = rec.end_profile_session("sess1")
        assert not config.is_enabled()
        name = "generate/activate→end"   # node "llm.generate" → iface "generate"
        assert name in snap.data
        assert snap.data[name]["cum"].count == 1
        assert abs(snap.data[name]["cum"].avg - 0.5) < 1e-6
    finally:
        config.set_enabled(False)
        rec.stop()


# ── record no-op ─────────────────────────────────────────────────────────

def test_record_noop_when_disabled():
    import omni_flow.control_flow.timeline as tl
    config.set_enabled(False)
    rec = TimelineRecorder("llm")
    tl.set_recorder(rec)
    tl.record("foo")  # no span, disabled → no-op, no raise
    assert len(rec._active) == 0


def test_record_noop_outside_forward():
    import omni_flow.control_flow.timeline as tl
    config.set_enabled(True)
    try:
        rec = TimelineRecorder("llm")
        tl.set_recorder(rec)
        tl.record("foo")  # enabled but no current span → no-op
        assert len(rec._active) == 0
    finally:
        config.set_enabled(False)


def test_record_inside_span_context():
    import omni_flow.control_flow.timeline as tl
    config.set_enabled(True)
    try:
        rec = TimelineRecorder("llm")
        tl.set_recorder(rec)
        key = SpanKey("gc1", "llm", "llm.generate", "a")
        token = tl.set_current_span(key)
        try:
            tl.record("tokenize")
            tl.record("_reserved_prefix_stripped")
        finally:
            tl.reset_current_span(token)
        with rec._lock:
            tags = [e.tag for e in rec._active[key].events]
        assert tags == ["tokenize", "reserved_prefix_stripped"]
    finally:
        config.set_enabled(False)


# ── 并发：后台 flush 线程 + 并发 snapshot（防 dict-changed-size / 撕裂读）──

def test_aggregator_concurrent_flush_and_snapshot():
    """后台线程持续 submit+flush，同时多线程狂 snapshot：不抛异常、计数不丢。

    冒烟 + 完整性回归：验证 _flush_once 的 absorb 阶段与 snapshot 互斥（同一把锁）。
    修复前 _absorb 不持锁，snapshot 读 _cum/_win 与之并发 → 撕裂读 / 潜在
    dictionary-changed-size（CPython GIL 下多被掩盖，free-threaded 下会崩）。持锁后
    并发安全，且 count 完整。
    """
    import threading

    agg = Aggregator(flush_interval=0.001, windows=(60, 300))
    agg.start()
    stop = threading.Event()
    errors = []
    n_submitted = [0]

    from omni_flow.control_flow.timeline.event import Event

    def producer():
        i = 0
        while not stop.is_set():
            key = SpanKey("gc", "r", f"node{i % 20}", "a")  # 多种 metric key
            sp = Span(span_key=key)
            sp.events = [Event("_activate", float(i), 0),
                         Event("_end", float(i) + 0.01, 1)]
            agg.submit(sp)
            n_submitted[0] += 1
            i += 1

    def snapshotter():
        try:
            while not stop.is_set():
                snap = agg.snapshot()
                # 触发对每个 RunningStat 的读（撕裂读也可能在这里炸）
                for wins in snap.data.values():
                    for st in wins.values():
                        _ = st.avg
                        _ = st.pct(0.99)
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=producer)]        # 单生产者 → n_submitted 精确
    threads += [threading.Thread(target=snapshotter) for _ in range(3)]
    for t in threads:
        t.start()
    import time as _time
    _time.sleep(1.0)
    stop.set()
    for t in threads:
        t.join(timeout=5.0)
    agg.stop()

    assert not errors, f"concurrent snapshot raised: {errors[:3]}"
    # 最终 flush 后计数应与 submit 数一致（无丢失）。node{i%20} → 20 个 iface 前缀，
    # 每个 metric 拆成 "nodeK/activate→end"，跨全部前缀累加应等于 submit 数。
    agg.flush()
    final = agg.snapshot()
    total = sum(st["cum"].count for name, st in final.data.items()
                if name.endswith("/activate→end"))
    # Saturating the bounded writer queue may drop diagnostics instead of
    # blocking the application. Every submission must still be accounted for.
    assert total + agg.diagnostics()["dropped_spans"] == n_submitted[0]


def test_background_aggregation_never_blocks_writer_and_reports_overflow():
    import threading
    from omni_flow.control_flow.timeline.event import Event

    agg = Aggregator(max_pending=2, flush_interval=0.001)
    entered, release, submitted = threading.Event(), threading.Event(), threading.Event()
    original = agg._absorb

    def slow_absorb(*args):
        entered.set()
        assert release.wait(5)
        original(*args)

    agg._absorb = slow_absorb
    span = Span(SpanKey("g", "r", "n", "a"),
                events=[Event("_start", 0, 0), Event("_end", 1, 1)])
    agg.start()
    agg.submit(span)
    producer = None
    try:
        assert entered.wait(2)

        def produce():
            for _ in range(3):
                agg.submit(span)
            submitted.set()

        producer = threading.Thread(target=produce)
        producer.start()
        assert submitted.wait(1), "producer waited for statistics aggregation"
        assert agg.diagnostics()["pending_spans"] == 2
        assert agg.diagnostics()["dropped_spans"] == 1
    finally:
        release.set()
        if producer is not None:
            producer.join(2)
        agg.stop()
        agg.flush()
    assert agg.snapshot().data["n/start→end"]["cum"].count == 3
