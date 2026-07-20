# omni-flow 分布式 Timeline / Profiling 设计文档

状态：草案 v1 · 分支 `feautre/timeline` · 2026-07-10

## 0. 目标与非目标

### 0.1 目标

在 control_flow 引入**框架级 timeline 工具**，用于观测一次 `graph_call`（gc_rid）在
多角色（entry / llm / diffusion / ...）之间流转的端到端耗时构成。核心诉求：

1. **框架层自动打点**：在关键生命周期切面（远端发起 → 数据抵达 → 拷贝完成 →
   序列依赖满足 → 用户激活 → 每次 yield → 接口发送 → 下游发起）自动记录时间戳，
   业务零负担。
2. **用户可扩展打点**：暴露 `record(name)` 接口，业务在 forward 内部任意位置补点。
3. **分布式各自统计**：每个角色只统计**自己进程内**的区间耗时（本地时钟自洽），
   不做跨机时钟对齐；跨角色区间通过在消息上**同步下游发起时间戳**由接收方换算。
4. **增量聚合**：加锁的单调递增记录，取相邻点差值即区间耗时；本地不全量保留原始
   点，**定期合并**成 count / avg / p10 / p50 / p90 / p99 等分位统计。
5. **数据回收**：设计一个把各角色本地聚合结果**回收到全局角色**的流程（broadcast /
   Redis 拉取），产出一张全局 timeline 报表。
6. **profile 开关**：默认关闭（零开销热路径），按 env / config 打开。

### 0.2 非目标

- 不做跨机 wall-clock 纳秒级对齐（NTP/PTP 级别）。跨角色耗时用"下游发起时间戳
  同步 + 接收方本地换算"近似，误差 = 单程网络 + 序列化，已足够定位瓶颈。
- 不替代 sglang 内部 `start_profile/stop_profile`（torch profiler）——那是算子级，
  本工具是**框架编排级**，二者正交。
- 不引入新的常驻 RPC 通道；回收复用现有 `ServiceRegistry`（Redis）与 `ZmqServer`。

---

## 1. 与现有架构的接入点（事实基础）

> 下列 file:line 为设计锚点，实现时以真实代码为准。

| 生命周期阶段（用户描述） | 代码位置 | Timeline 语义 |
|---|---|---|
| (a) 远端发起发送请求 | `controller.py:_send_one` (L1284) `transport.send` | 出站帧打 `send_ts`，写入 `framework_meta` |
| (b) 数据抵达（跨进程入站） | `role.py:_handle_omni_flow_request` (L958) | `arrive_ts`：帧落到本进程 IO loop |
| (c) 数据拷贝结束 | `role.py:1005` `copy_output_to_input` 之后 | `copy_done_ts` |
| (d) 序列依赖 / 桶 fire 完成 | `controller.py:_dispatch_from_bucket` (L738) / `_route_to_bucket` (L512) | `dep_ready_ts`：所有 slot 到齐、桶 fire |
| (e) 用户激活（forward 启动） | `controller.py:_run_forward` (L889) `register` 之后、`gen = forward_fn(...)` (L950) | `activate_ts` |
| (f) 每次 yield | `controller.py:_run_forward` while-loop (L967–L1035) | `yield_ts[i]`：多帧列表 |
| (g) 接口自身耗时 | activate_ts → generator 耗尽 | 派生区间 |
| (h) 数据发送耗时 | `_emit_yield` (L1117) → `_send_one` 返回 | 派生区间 |
| (i) 下游发起时间戳同步 | `FrameMessage.framework_meta` (transport.py:131)，`_send_one` 注入 (L1324) | 跨角色接力 |

**关键复用点：**
- `FrameMessage.framework_meta: Dict[str, Any]`（transport.py:131）已被 `_send_one`
  逐帧透传（controller.py:1324）、`_route_to_bucket` 写入桶 payload meta
  （controller.py:563）。这是**天然的时间戳接力通道**，无需改 wire schema——
  `frame_to_wire` 已把 `framework_meta` 收进 `meta.meta`（transport.py:324）。
- `ActivityKey(gc_rid, owner_node, activation_id)`（activity.py:30）是每次激活的
  唯一键，作为 timeline span 的天然聚合维度。
- `ActivityTracker` 已用 `time.monotonic()`（activity.py:104）——timeline 本地时钟
  统一用 `time.monotonic()`（单调、不受 NTP 回拨影响）。
- `ServiceRegistry`（register.py:327）提供 `set_kv/get_kv/list_append/get_kv_by_prefix`
  （L1057–L1185）和 `get_roles_addresses`（L733）——回收通道。
- 依赖 `numpy>=2.4.6`（setup.py:22）——分位数计算可用 `numpy.percentile`。
- 配置：env 前缀 `OMNI_FLOW_*`（logging.py），`RequestMeta.config_from_graph`
  （role.py:93）注入图定义期 config——profile 开关双通道。

---

## 2. 概念模型

### 2.1 三层数据结构

```
Event（原始点）         —— (span_key, tag, ts_monotonic, [attrs])  最细粒度，热路径产生
   ↓ 相邻取差
Span（一次激活的一段）  —— (span_key, [Event...])  按 activation 归组，一次 forward 一个
   ↓ 定期 merge（按 tag-pair）
Stat（增量聚合）        —— (role, tag_pair) → RunningStat{count, sum, min, max, tdigest/reservoir}
   ↓ recycle（broadcast / redis）
GlobalReport           —— 全角色 Stat 汇总成一张端到端表
```

- **Event**：一个时间戳点。`tag` 是阶段名（如 `arrive` / `copy_done` / `activate` /
  `yield.0` / 用户自定义 `record("tokenize")`）。热路径只做一次 `time.monotonic()` +
  一次带锁 append，开销纳秒级。
- **Span**：一次激活（一个 `ActivityKey`）内所有 Event 的有序列表。区间耗时 =
  相邻（或指定 tag 对）Event 的 ts 差。
- **Stat**：把大量 Span 的同名区间（tag_pair，如 `copy_done→activate`）**增量**合并成
  分位统计，**不保留原始 Span**（内存有界）。
- **GlobalReport**：回收阶段把各角色 Stat 汇总。

### 2.2 为什么"取差"而非"配对 start/stop"

用户明确要求"加锁的递增记录逻辑，取差就是区间耗时"。即 timeline 只记录**单调递增的
时间点序列**，区间是派生量。好处：
- 打点 API 极简（只有 `record(tag)`，无需 `start(tag)/stop(tag)` 配对，不会漏 stop）。
- 天然支持 multi-yield：yield 0/1/2... 就是连续追加的点，区间自动是相邻差。
- 合并阶段才决定"哪些 tag_pair 要统计"，打点期不关心语义。

---

## 3. 模块与文件布局

新增目录 `omni_flow/control_flow/timeline/`：

```
timeline/
  __init__.py          # 导出 record / timeline_enabled / get_recorder
  clock.py             # now() = time.monotonic()；wall_now() 仅用于报表展示
  event.py             # Event / Span dataclass
  recorder.py          # TimelineRecorder（进程级单例，加锁递增记录 + span 管理）
  stats.py             # RunningStat（增量 count/avg/min/max + 分位估计）
  aggregator.py        # 定期 merge：Span → Stat（后台线程 / 显式 flush）
  recycle.py           # 回收：本地 Stat → Redis / broadcast → GlobalReport
  config.py            # profile 开关解析（env + graph config）
  context.py           # contextvars：当前 span_key 传播（forward 内 record 免传参）
  report.py            # GlobalReport 渲染（文本表 / json）
  test_*.py
```

设计原则（对齐现有代码风格）：
- `from __future__ import annotations`，`@dataclass`，全量 type hint，中文 docstring
  带小节引用（对齐 controller.py / activity.py 风格）。
- 关闭时（profile off）所有公共 API 是**空操作快返回**——第一行 `if not _ENABLED: return`。

---

## 4. 核心数据结构

### 4.1 Event / Span（event.py）

```python
@dataclass(frozen=True)
class Event:
    tag: str            # 阶段名。框架点用保留前缀 "_" (如 "_start")；用户点无前缀
    ts: float           # time.monotonic()，进程内单调
    seq: int            # 进程内全局递增序号（同一 ts 下的稳定排序 + 丢点检测）
    attrs: Optional[Dict[str, Any]] = None   # 可选：payload_bytes / yield_idx 等

@dataclass
class Span:
    span_key: SpanKey           # (gc_rid, role, node, activation_id)
    events: List[Event]         # 按 append 顺序（= 时间顺序，单调保证）
    remote_send_ts: Optional[float] = None   # 上游注入的"下游发起时间戳"(§6)
    closed: bool = False

    def intervals(self) -> List[Tuple[str, str, float]]:
        """相邻取差 → [(from_tag, to_tag, dt_seconds)]。"""
        out = []
        for a, b in zip(self.events, self.events[1:]):
            out.append((a.tag, b.tag, b.ts - a.ts))
        return out
```

`SpanKey` 用 `NamedTuple(gc_rid, role, node, activation_id)`——直接对应
`ActivityKey`（activity.py:30）再加 `role`，天然可与在飞集合对齐。

**单调性保证**：`record()` 内先取 `now = monotonic()`，若 `now < last_ts` 则钳到
`last_ts`（monotonic 理论上不回退，但跨 `time.monotonic()` 调用点防御性钳位，
保证"取差非负"这一用户要求恒成立）。

### 4.2 TimelineRecorder（recorder.py）——加锁递增记录

进程级单例（每个 RoleImpl 一个）。职责：管理"活跃 span 表"+ 加锁 append + 关闭
span 后转交 aggregator。

```python
class TimelineRecorder:
    def __init__(self, role: str, aggregator: "Aggregator", *, enabled: bool):
        self._role = role
        self._enabled = enabled
        self._agg = aggregator
        self._lock = threading.Lock()          # 保护 _active + _seq
        self._active: Dict[SpanKey, Span] = {}
        self._seq = 0

    # ── 热路径 API ───────────────────────────────
    def open_span(self, key: SpanKey, *, remote_send_ts=None) -> None:
        if not self._enabled: return
        with self._lock:
            sp = self._active.get(key)
            if sp is None:
                sp = Span(span_key=key, events=[], remote_send_ts=remote_send_ts)
                self._active[key] = sp

    def record(self, key: SpanKey, tag: str, *, attrs=None, ts=None) -> None:
        if not self._enabled: return
        with self._lock:
            sp = self._active.get(key)
            if sp is None:                      # 容错：未 open 先 record → lazy open
                sp = Span(span_key=key, events=[])
                self._active[key] = sp
            now = ts if ts is not None else _clock.now()
            if sp.events and now < sp.events[-1].ts:
                now = sp.events[-1].ts          # 单调钳位（§4.1）
            sp.events.append(Event(tag=tag, ts=now, seq=self._seq))
            self._seq += 1

    def close_span(self, key: SpanKey) -> None:
        if not self._enabled: return
        with self._lock:
            sp = self._active.pop(key, None)
        if sp is not None:
            sp.closed = True
            self._agg.submit(sp)                # 转交聚合（不在锁内做重活）
```

**锁粒度**：只在 dict get/set + list append + 整数自增时持锁——纳秒级，绝不跨
`_clock.now()` 之外的任何 IO/await（对齐 transport.py:464 "绝不跨 await 持锁"约定）。
`_agg.submit` 在锁外调，聚合的重活（分位 merge）不阻塞热路径打点。

**线程模型**：record 可能来自 ZmqServer IO loop 线程（入站切面 §5.b/c）、GC runtime
loop（forward 切面 §5.d–h）、业务 forward 内（用户 record）。`threading.Lock`（非
asyncio.Lock）因此是必需的——跨线程共享（对齐 role.py:327/479 用 threading 锁）。

### 4.3 RunningStat（stats.py）——增量分位（内置手写 t-digest）

**决策已定**：分位数用**内置手写 t-digest**（`stats.py` 内 ~150 行，无第三方依赖，
对齐"仅依赖 numpy"的现状）。t-digest 满足全部要求：可增量 `add`、可跨角色/跨实例
无损 `merge`、有界内存（compression δ 控制质心数，默认 δ=100 → 几百 KB）、分位误差
尾部 < 1%。

```python
@dataclass
class RunningStat:
    count: int = 0
    total: float = 0.0
    min: float = inf
    max: float = -inf
    _digest: TDigest = field(default_factory=lambda: TDigest(delta=100))

    def add(self, dt: float) -> None:
        self.count += 1; self.total += dt
        self.min = min(self.min, dt); self.max = max(self.max, dt)
        self._digest.add(dt)

    def merge(self, other: "RunningStat") -> None:      # 回收阶段跨角色/跨实例合并
        self.count += other.count; self.total += other.total
        self.min = min(self.min, other.min); self.max = max(self.max, other.max)
        self._digest.merge(other._digest)               # 质心并集后 compress

    @property
    def avg(self): return self.total / self.count if self.count else 0.0
    def pct(self, q): return self._digest.quantile(q)   # q ∈ {0.1,0.5,0.9,0.99}
```

**TDigest 内置实现要点**（`stats.py`）：
- 状态 = 有序质心列表 `[(mean, weight), ...]` + total_weight + **未压缩追加缓冲**
  `(_buf_x, _buf_w)`。
- `add(x)`：**append-only 入缓冲，O(1) 摊还**（不做每点有序插入，避免 `list.insert`
  的 O(n) 移位）。缓冲超过 `max(32, δ)` 才触发 `compress`；`quantile`/`to_dict` 读前
  若缓冲非空也先 flush 一次。
- `compress()`：缓冲并入质心 → **一次性排序** → 线性归并（相邻质心 weight 未超
  `4·total·q·(1-q)/δ` 上限则加权平均合并）。摊还成本 O(n log n) / 每 ~δ 个点一次。
- `merge(other)`：把 other 的质心 + 其缓冲都并入本缓冲，统一 `compress`——**跨角色
  汇总的关键**，无损。
- `quantile(q)`：按累积 weight 线性插值。
- **可序列化**：`to_dict()` 导出 `[(mean, weight)]` 列表（JSON-able），供 §7 回收随
  ZmqServer 响应传输；`from_dict()` 还原。质心数有界 → 传输体积小（几 KB/角色）。
- **实测精度**：δ=100 下 p10/50/90/99 相对误差 < 0.15%，merge 无损。

### 4.4 Aggregator（aggregator.py）——定期合并 + 累计/滑窗双轨

把关闭的 Span 增量吸收进统计表，然后**丢弃原始 Span**。**决策已定**：每个 tag_pair
维护**累计总量 + 多滑动窗口（1min / 5min / 15min）双轨**。

- **累计轨（cumulative）**：`RunningStat`，进程启动以来的全量累积，永不清空。
- **滑窗轨（windowed）**：每个窗口用**环形分桶**近似——把窗口切成 K 个子桶（bucket），
  每桶一个 `RunningStat`，按 wall-clock 时间片轮转；查询时 merge 窗口内所有活跃子桶。
  过期子桶（超出窗口）在轮转到时被重置。三个窗口共享同一套子桶粒度（如 10s/桶）：
  1min=6 桶、5min=30 桶、15min=90 桶，用一个 90 桶的环覆盖最长窗口，短窗口取尾部 N 桶。

```python
class WindowedStat:
    """环形分桶滑窗。bucket_sec=10, n_buckets=90 → 覆盖 15min。"""
    def __init__(self, bucket_sec=10, n_buckets=90):
        self._buckets: List[Tuple[int, RunningStat]] = [...]  # (epoch_idx, stat)
    def add(self, dt: float, now_wall: float) -> None:
        idx = int(now_wall // self._bucket_sec)
        slot = idx % self._n_buckets
        if self._buckets[slot][0] != idx:          # 轮转到新时间片 → 重置该桶
            self._buckets[slot] = (idx, RunningStat())
        self._buckets[slot][1].add(dt)
    def window(self, span_sec: int, now_wall: float) -> RunningStat:
        """merge 最近 span_sec 内未过期的桶 → 一个合并 RunningStat。"""
        cutoff = int(now_wall // self._bucket_sec) - span_sec // self._bucket_sec
        out = RunningStat()
        for epoch_idx, st in self._buckets:
            if epoch_idx > cutoff: out.merge(st)
        return out

class Aggregator:
    def __init__(self, *, flush_interval=5.0,
                 windows=(60, 300, 900), bucket_sec=10):
        self._lock = threading.Lock()
        self._cum: Dict[Tuple[str, str], RunningStat] = {}         # 累计轨
        self._win: Dict[Tuple[str, str], WindowedStat] = {}        # 滑窗轨
        self._pending: List[Span] = []
        # 后台线程每 flush_interval 秒 drain _pending → _cum + _win

    def submit(self, span: Span) -> None:
        with self._lock: self._pending.append(span)

    def _flush_once(self) -> None:
        with self._lock:
            batch, self._pending = self._pending, []
        now_wall = time.time()
        for sp in batch:
            for from_tag, to_tag, dt in sp.intervals():
                self._cum.setdefault((from_tag, to_tag), RunningStat()).add(dt)
                self._win.setdefault((from_tag, to_tag), WindowedStat()).add(dt, now_wall)
            # 跨角色区间（上游 send_wall → 本地 arrive_wall）单独统计（§6）
            if sp.remote_send_ts is not None and sp.events:
                cross_dt = sp.arrive_wall - sp.remote_send_ts     # 见 §6，wall clock
                self._cum.setdefault(("_upstream_send", "_start"), RunningStat()).add(cross_dt)
                self._win.setdefault(("_upstream_send", "_start"), WindowedStat()).add(cross_dt, now_wall)

    def snapshot(self) -> "StatSnapshot":
        """回收时读一份不可变快照：每 tag_pair 出 {cum, w1m, w5m, w15m} 四份
        RunningStat（各自可序列化，供 §7 broadcast 传回 collector）。"""
```

合并触发：①后台线程定时（默认 5s，`OMNI_FLOW_TIMELINE_FLUSH_SEC`）；②`_pending`
超阈值（如 4096 span）立即 flush；③进程退出 / 显式 `flush()`。**丢弃原始 Span 后内存
有界**——保留 O(tag_pair × (1 累计 + 90 桶)) 个 RunningStat，每个几 KB t-digest，总量
可控（tag_pair 数级别通常 < 50）。

> **滑窗 vs 累计的用途**：累计看"整体分布"（长稳压测均值），滑窗看"最近趋势/毛刺"
> （某时刻 p99 突然抬高 → 定位间歇性抖动）。报表两轨并列（§10）。


---

## 5. 框架自动打点切面（逐点落位）

所有切面调用 `recorder.record(span_key, "_tag")`（框架 tag 带 `_` 前缀，与用户 tag
隔离）。`span_key` 由 `ActivityKey` + role 组装。**每处都用 `if recorder.enabled` 快
判**，关闭时零成本。

### 5.1 入站三点（role.py `_handle_omni_flow_request` L958–1063）

一帧从远端抵达本进程，依次打三点：

```python
# L972 之后：帧解析完成，最早可打的"抵达"点
t_start = _clock.now()
# ... wire_to_frame ...
# L1010 之后：copy_output_to_input 完成
# ... copy ...
# 用 msg.gc_rid + to_node + activation_id 组 span_key，一次性回填两点：
key = SpanKey(msg.gc_rid, self.name, msg.to_node, msg.activation_id)
recorder.open_span(key, remote_send_ts=_extract_send_ts(msg))  # §6
recorder.record(key, "_start", ts=t_start)
recorder.record(key, "_copy_done")            # copy 之后的当下
```

注意：入站切面跑在 **ZmqServer IO loop 线程**，与 forward 切面（GC runtime loop）
可能不同线程/loop——`threading.Lock` 保证安全（§4.2）。

### 5.2 依赖满足点（controller.py `_dispatch_from_bucket` L738 / `_route_to_bucket`）

桶 fire = 所有 slot 到齐、序列依赖满足。在 `_dispatch_from_bucket` 构造 `actx`
（L774）之前打：

```python
key = SpanKey(self.ctx.gc_rid, local_role, self.node_key, bucket.bucket_id.activation_id)
recorder.record(key, "_dep_ready")
```

直连节点（无桶）无此点——其"依赖"即单帧到达，`_start` 已覆盖。为让报表统一，
直连路径 `_dispatch_direct`（L696）也补一个 `_dep_ready`（= 与 `_start` 几乎重合，
区间趋零，语义上表示"无 join 等待"）。

### 5.3 激活 / yield / 发送点（controller.py `_run_forward` L889）

```python
# L912 register 之后
key = SpanKey(self.ctx.gc_rid, local_role, self.node_key, actx.activation_id)
recorder.record(key, "_activate")             # 用户激活（§(e)）

# 用户 interface（forward generator）执行前后——切出接口本身耗时
recorder.record(key, "_iface_begin")          # generator 循环开始前
# ... while-loop: 逐帧 anext / yield / send ...
recorder.record(key, "_yield", attrs={"yield_idx": local_idx})   # 每帧一点（多实例）
recorder.record(key, "_send_begin", attrs={"yield_idx": yield_idx})  # _emit_yield 出站前
# ... await _dispatch_to_ctrl_edge ...
recorder.record(key, "_send_done", attrs={"yield_idx": yield_idx})
recorder.record(key, "_iface_end")            # generator 耗尽（用户代码跑完）

# finally：forward 彻底结束（收尾 unregister / release_tmp_cache 之前）
recorder.record(key, "_end")
recorder.close_span(key)                       # 转交 aggregator
```

派生区间（aggregator 经 `Span.metric_intervals()` + `Span.total_dt()` 算）：

**通用相邻取差（可扩展，无需硬编码每个 tag）**：把所有"单次点"（除多实例点外的全部
tag，含框架点 `_start`/`_copy_done`/`_dep_ready`/`_activate`/`_iface_begin`/`_iface_end`/
`_end`/`_pushed` 与用户 `mark` 点）按记录顺序（events 按 seq 单调）相邻配对，产出
`<prev>→<next>`（框架点去 `_` 前缀）。**新增任何框架点 / 用户插入点都自动成为链路一
段，无需改 `metric_intervals`**。完整链路：
`start→copy_done→dep_ready→activate→iface_begin→iface_end→end`，其中
**`iface_begin→iface_end` = 用户 interface（forward）本身耗时**（含其内部 await 与逐帧
yield+send 交错），`activate→iface_begin` = 调度到用户代码启动，`iface_end→end` = 框架
收尾。用户在 forward 内 `mark("kv_alloc_begin")` 等插入点会进一步细分 iface 段。

**多实例点特殊配对**（仅 `_yield` / `_send_begin` / `_send_done` 三个，因 multi-yield
缓冲追溯发送而乱序，不能相邻取差）：
- `_send`：每个 `_send_begin→_send_done`，按 yield_idx 配对（§(h) 出站耗时）。
- `_yield→_yield`：按 yield_idx 排序的相邻帧（decode TPOT）。

**total（端到端，`Span.total_dt()`，O(1)）**：整条链路耗时，**跨两个时钟域拼接**：
`total = (上游发起→本地抵达, wall clock) + (本地首个点→最后一个点, monotonic)`。
第一段用 wall（跨机可比，含 NTP 偏差，即 `cross_role_dt`）；第二段用 monotonic（本进程
精确）。events 单调，首尾即 min/max，**O(1) 取用不排序**（大 decode span 每帧一次 close
也无额外开销）。无上游 send wall（图入口）时退化为纯本地全程。**与 `iface_begin→iface_end`
不同**：后者仅用户接口段，`total` 含跨角色首跳 + 入站拷贝 + 调度 + 接口 + 收尾全程。

> **span_key 的 activation_id 一致性**：入站帧的 `activation_id`（msg）与 forward 里
> `actx.activation_id` 在直连路径下相同（`_dispatch_direct` 直接取 msg）；桶路径下
> forward 用的是 `bucket_id.activation_id`（可能经 abc-merge 归一）。因此入站点与 forward
> 点可能落在**不同 span_key**——入站是"每条上游帧"，forward 是"每次激活"。**汇聚/
> abc-merge 节点的入站 span（只有 _start/_copy_done）不会被 forward close**，由 §11
> 的陈旧 span 回收器（reaper）兜底 flush，否则跨角色单跳 / 入站拷贝耗时会永久丢失。

### 5.4 forward 内注入 span_key（context.py）

用户在 forward 里调 `record("foo")` 不应手动传 span_key。用 `contextvars.ContextVar`：
`_run_forward` 在调 `forward_fn` 前 `token = _current_span.set(key)`，forward 返回后
`reset(token)`。`record()` 用户版读 `_current_span.get()`。contextvars 天然随
`await` 传播且协程隔离，多请求并发不串。

---

## 6. 跨角色时间戳同步（§(i) 下游发起时间戳）

### 6.1 问题

角色 A（llm）发帧给角色 B（entry）。想统计"A 发起 → B 抵达"这段（网络 + 排队）。但
A 和 B 时钟不可比（不同机器）。用户方案：**在消息上同步下游发起时间戳**。

### 6.2 机制：随帧携带 send 时钟 + 接收方双时钟锚点

复用 `framework_meta`（无需改 wire schema）。`_send_one`（controller.py:1304 构造
FrameMessage 处）注入：

```python
framework_meta["_tl_send_mono"] = _clock.now()          # A 的 monotonic（仅 A 内可比）
framework_meta["_tl_send_wall"]  = time.time()          # A 的 wall clock（跨机可比，粗）
```

接收方 B 在 `_handle_omni_flow_request` 抵达点：

```python
send_wall = msg.framework_meta.get("_tl_send_wall")
arrive_wall = time.time()                                # B 的 wall
cross_dt = arrive_wall - send_wall                       # 跨角色近似耗时（含时钟偏差）
```

- **精度**：`cross_dt` 含 A/B wall clock 偏差。生产环境机器普遍 NTP 同步到毫秒级，
  对"定位哪一跳慢了几十~几百 ms"足够。偏差可在回收阶段用"A→B 与 B→A 往返对消"
  进一步校正（可选增强，v1 不做）。
- **span 内区间仍全部用 monotonic**（精确）；**仅跨角色这一跳用 wall clock**。二者在
  报表里分列，不混淆。

### 6.3 端到端链路拼接

每帧 `framework_meta` 累积一条 `_tl_hop` 面包屑（可选，profile 深度模式）：
`[(role, node, send_wall), ...]`。到达图终点（entry sink）时，这条链就是完整的
"发起角色 → ... → 终点"路径 + 每跳 wall 时间戳，可直接画甘特图。为控制 payload 膨胀，
默认只带**最近一跳**（`_tl_send_wall`），全链面包屑仅在 `OMNI_FLOW_TIMELINE=trace`
时开启。

---

## 7. 数据回收流程（分布式 → 全局）

**决策已定**：回收用 **broadcast 拉取（pull）**，collector 能力实现在 `RoleImpl` 上，
由 entry（或任意角色）主动调用。**不做 Redis 周期推**——避免 Redis 常写、避免周期延迟，
且与"entry 主动调"最契合。

### 7.1 角色与职责

- **各角色（producer）**：本地 `Aggregator` 持有累计+滑窗双轨统计（§4.4）。全部角色
  在 `RoleImpl.__init__` 往**已有的 `ZmqServer`**（`self.http_server`，role.py:435——
  名字叫 http_server 但实为 ZmqServer，与 transport 同一条 zmq 通道）注册一条只读
  **zmq route** `/_timeline_dump_`。**不新增任何 http server / 不给每个角色开对外
  http 接口**——采集与控制全部复用现有 zmq。
- **collector**：`RoleImpl` 的进程内能力（方法 `collect_timeline()`）。entry 直接
  `await self.collect_timeline()` 即可拉全局报表——**entry 进程内调用，无需自身发 http**。
- **唯一对外 http 入口在 entry**：entry 用户按需在自己的图/接口上暴露**一个** http/业务
  接口（如 `GET /timeline`），其 handler 内部调 `collect_timeline()` 返回报表。框架**不**
  强制这个入口的形态——entry 用户自定义；框架只保证 `collect_timeline()` 可用。

```
   用户/压测脚本
        │ http（仅此一处，entry 用户自定义）
        ▼
   ┌─────────┐   zmq /_timeline_dump_ (broadcast pull)   ┌────────┐
   │  entry  │ ───────────────────────────────────────▶ │  llm   │
   │(collector)│ ◀─────────── stats snapshot ──────────── │ diff.. │
   └─────────┘                                            └────────┘
   entry 进程内直接调 collect_timeline()，走 zmq 拉各角色，无角色级 http
```

### 7.2 RoleImpl 上的方法（zmq route + 进程内 collector）

```python
class RoleImpl(...):
    # __init__ 中往已有 ZmqServer 注册（role.py:440 附近，与 ROUTE_OMNI_FLOW 并列）：
    #   self.http_server.register_route("/_timeline_dump_", self._handle_timeline_dump)
    # 这是 zmq route，不是新 http endpoint。

    async def _handle_timeline_dump(self, zmq_req) -> Dict[str, Any]:
        """只读、幂等 zmq handler：返回本进程 timeline 快照（累计+滑窗双轨，
        t-digest 序列化）。body 可带 {session} 拉某 profile session 的增量轨（§7.5）。"""
        body = await zmq_req.json()
        snap = self._timeline_recorder.snapshot(session=body.get("session"))
        return {"role": self.name, "instance_id": self.instance_id,
                "enabled": timeline_enabled(), "stats": snap.to_dict()}

    async def collect_timeline(self, *, session=None) -> "GlobalReport":
        """collector 能力（进程内调，通常 entry 调）：broadcast 拉全角色快照 → 汇总。

        遍历服务发现全部角色实例，向每个 /_timeline_dump_ 发 zmq 请求，
        t-digest 跨实例/跨角色 merge。"""
        report = GlobalReport()
        all_roles = self.server_register.get_all_roles()        # register.py:715
        tasks = [self._dump_one(rn, m, session)
                 for rn, metas in all_roles.items() for m in metas.values()]
        for role_name, snap in await asyncio.gather(*tasks):
            if snap is not None:
                report.merge_role(role_name, snap)              # RunningStat.merge
        return report

    async def _dump_one(self, role_name, meta, session):
        try:
            resp = await self.http_server.send_request(         # 同 ZmqTransport 的 zmq 原语
                host=meta.ip, port=meta.port, path="/_timeline_dump_",
                json_data={"session": session}, http_timeout=5.0, return_error=True,
            )
            if resp and not resp.get("error"):
                return role_name, StatSnapshot.from_dict(resp["stats"])
        except Exception as e:
            logger.warning("[timeline] dump %s@%s:%s failed: %s",
                           role_name, meta.ip, meta.port, e)
        return role_name, None
```

复用点：`get_all_roles()`（register.py:715）拿全角色地址；`ZmqServer.send_request`
（zmq_server.py:894，**与 ZmqTransport 同一 zmq 发送原语**）发拉取请求；t-digest
`merge`（§4.3）跨实例（dp_size>1）与跨角色无损汇总。**全程 zmq，零新增 http**。

### 7.3 跨实例 / 跨角色合并语义

- **同角色多实例**（dp_size>1，多个 ip:port）：`merge_role` 内对同 tag_pair 的
  RunningStat 逐个 `merge`——t-digest 质心并集，得到该角色的整体分布。
- **跨角色**：GlobalReport 按 `(role, tag_pair)` 分层保存，报表按角色分组展示；跨角色
  端到端链（§6）单独用 `_upstream_send→_start` 这类跨角色 tag_pair 串联。
- **累计轨与滑窗轨各自 merge**：快照的 cum / w1m / w5m / w15m 四份分别汇总，报表四列。

### 7.4 本地内存控制

- 原始 Span：flush 后即丢（§4.4），不落盘。
- Stat：累计轨 O(tag_pair) + 滑窗轨 O(tag_pair × 90 桶) 个 t-digest，几 MB 内，常驻。
- **拉取后不清空本地**：累计轨是累积量，collector 每次拉都是当前全量快照，幂等；滑窗
  轨自带过期（环形桶轮转），无需手动清。collector 侧不持久化，每次 `collect_timeline`
  重新汇总（无状态）。

### 7.5 会话化 profile 控制（start / stop / collect，全走 zmq）

**需求**：像 `SglangBackend.start_profile / stop_profile`（sglang_backend.py:648/664）
那样，**发请求**开/关一段 profiling，stop 时收集这段结果。区别于 §9 的"进程启动定
开关"——这是**运行期、可反复开关的采样窗口**。

**与 sglang 的关键差异（按你的要求）**：sglang 给每个实例开对外 http（`/start_profile`）。
我们**不这么做**——控制信令走**已有 zmq 通道**，各角色**不额外对外暴露 http**；只有
**entry 对外开一个 http 入口**，entry 进程内用 zmq 广播驱动其余角色。

#### 7.5.1 两条框架 zmq route（各角色注册在已有 ZmqServer）

在 `RoleImpl.__init__`（role.py:440 附近，与 `ROUTE_OMNI_FLOW` 并列——**不放
`_add_http_route_path`**，因业务子类 override 它且不调 super；放基类 `__init__` 保证
框架 route 一定注册）：

```python
self.http_server.register_route("/_timeline_ctrl_", self._handle_timeline_ctrl)  # start/stop
self.http_server.register_route("/_timeline_dump_", self._handle_timeline_dump)  # §7.2 只读
```

`/_timeline_ctrl_` body `{action: "start"|"stop", session}`，是**zmq route 非 http**：

```python
async def _handle_timeline_ctrl(self, zmq_req) -> Dict[str, Any]:
    body = await zmq_req.json()
    action, session = body["action"], body.get("session")
    if action == "start":
        session = session or _gen_profile_session()
        self._timeline_recorder.begin_profile_session(session)   # _ENABLED=True + 专用轨
        return {"status": "started", "session": session}
    else:  # stop
        snap = self._timeline_recorder.end_profile_session(session)  # 冻结 + 返回增量快照
        return {"status": "stopped", "session": session, "stats": snap.to_dict()}
```

**session 化增量统计**：session 期间 recorder 额外挂一个**专用 aggregator**只吸收本
session 的 Span（t-digest 不支持精确减法，专用轨最干净）；`begin` 开轨、`stop` 冻结并
返回、随后丢弃。即打开 profile 时同时喂"常驻双轨"（§4.4）+ "本 session 专用轨"。

#### 7.5.2 编排：entry 进程内一键 start / bench / stop / collect

`RoleImpl` 提供 `profile_cluster`——**entry 进程内直接调**（无需 entry 自身发 http）：

```python
class RoleImpl(...):
    async def profile_cluster(self, run_workload, *, session=None):
        """分布式 start/stop_profile：zmq 广播 start → 跑负载 → zmq 广播 stop 收结果。
        entry 进程内调用；控制与采集全程 zmq，不经任何角色级 http。"""
        session = session or _gen_profile_session()
        metas = self.server_register.get_all_roles()             # register.py:715
        await self._broadcast_ctrl(metas, {"action": "start", "session": session})
        try:
            await run_workload()                                 # 业务压测 / 一次请求
        finally:
            results = await self._broadcast_ctrl(metas, {"action": "stop", "session": session})
        report = GlobalReport()
        for role_name, resp in results:
            if resp and not resp.get("error"):
                report.merge_role(role_name, StatSnapshot.from_dict(resp["stats"]))
        return report                                            # 这段窗口的全集群 timeline

    async def _broadcast_ctrl(self, metas, body):
        """向全角色 /_timeline_ctrl_ 发 zmq 请求（复用 ZmqServer.send_request）。"""
        tasks = [self.http_server.send_request(
                    host=m.ip, port=m.port, path="/_timeline_ctrl_",
                    json_data=body, http_timeout=5.0, return_error=True)
                 for _rn, ms in metas.items() for m in ms.values()]
        ...  # gather，返回 [(role_name, resp)]
```

- 全程 zmq（`send_request` = ZmqTransport 同一原语）。`run_workload` 由调用方传（发 N 条
  graph_call 压测 / 一次真实请求）。返回的 `GlobalReport` 就是**这次 start→stop 之间**
  的全集群端到端 timeline——即"发请求收集 profiling 结果"。

#### 7.5.3 导出到指定路径（output_path）

`collect_timeline` 与 `profile_cluster` 都接受可选 `output_path`，非空则把报表落盘：

```python
await self.profile_cluster(run_workload=wl, output_path="/data/prof/run1.json")
await self.collect_timeline(output_path="/data/prof/snapshot.txt")
```

- `.json` 结尾 → 结构化 dict（`GlobalReport.to_dict()`，含 t-digest 质心，可二次分析）。
- 其它后缀 → 文本表（`render_text`，四窗口 cum/w60/w300/w900）。
- 落盘失败只 log warning，不影响返回的 `GlobalReport`（旁路，不阻塞采集）。
- 由 `RoleImpl._timeline_export` 实现：自动建父目录（`os.makedirs(exist_ok=True)`）。

#### 7.5.4 entry 唯一对外 http 入口（完整示例）

框架已在 `RoleImpl` 备好全部能力（`collect_timeline` / `profile_cluster` + 两条 zmq
route 自动注册）。entry 子类只需 override `_add_http_route_path` 暴露**一个**对外入口
（对齐 `SglangBackend._add_http_route_path` 注册 `/start_profile` 的写法，
sglang_backend.py:644），handler 内部调框架能力——控制与采集全程走 zmq，不给其余
角色开对外 http。

```python
from omni_flow.control_flow.roles.role import RoleImpl


class MyEntry(RoleImpl):

    def _add_http_route_path(self, http_server):
        # 仅 entry 对外暴露这两个入口；各角色的 /_timeline_dump_ /_timeline_ctrl_
        # 由框架在 RoleImpl.__init__ 自动注册（zmq，不对外）。
        http_server.register_route("/timeline", self.http_get_timeline)
        http_server.register_route("/timeline/profile", self.http_profile)

    async def http_get_timeline(self, request) -> dict:
        """拿当前全集群 timeline 快照（累计 + 滑窗），不改开关。

        body（可选）: {"session": "...", "output_path": "/data/tl.json"}
        """
        body = await request.json()
        report = await self.collect_timeline(
            session=(body or {}).get("session"),
            output_path=(body or {}).get("output_path"),   # 可选：导出到路径
        )
        return {"success": True, "report": report.to_dict()}

    async def http_profile(self, request) -> dict:
        """一键 start → 跑负载 → stop → 收结果（sglang start/stop_profile 分布式版）。

        body（可选）: {"n": 200, "session": "...", "output_path": "/data/run1.json"}
        """
        body = await request.json() or {}

        async def workload():
            # 你的压测逻辑：发 N 条请求（按实际 graph 名 / 入参 / 调用方式改）。
            # graph_call_with_cancel 用回调收结果（on_result），需传 session_id：
            async def _sink(_res):   # on_result: 每帧回调，返回 True 继续
                return True
            for i in range(body.get("n", 100)):
                await self.graph_call_with_cancel(
                    name="send_request",
                    session_id=f"prof-{i}",
                    input_params={"text": "...", "max_new_tokens": 128},
                    on_result=_sink,
                )

        report = await self.profile_cluster(
            run_workload=workload,
            session=body.get("session"),
            output_path=body.get("output_path"),           # 可选：.json / 文本
        )
        return {"success": True, "report": report.to_dict()}
```

调用（走 zmq，与 transport 同一 `ZmqServer.send_request` 原语；也可经既有 http 网关）：

```python
# 1) 拿当前快照（需已开启采集：env OMNI_FLOW_TIMELINE=on 或先跑过 profile）
resp = await client.send_request(entry_ip, entry_port, "/timeline", {})
print(resp["report"])                      # {role: {metric: {win: {count/avg/p50/...}}}}

# 2) 跑一段 profile 并落盘（自动全集群 start→跑负载→stop→收结果）
resp = await client.send_request(
    entry_ip, entry_port, "/timeline/profile",
    {"n": 200, "output_path": "/data/prof/run1.json"},
)
```

要点：
- **开关自动**：`profile_cluster` 内部 zmq 广播 `start` 会打开全集群 `_ENABLED`、`stop`
  时收结果——无需预设 env。若要**常开采集**（让 `/timeline` 随时有数据），设
  `OMNI_FLOW_TIMELINE=on`（默认关）。
- **返回形态**：`report.to_dict()` 结构化（含 t-digest 质心，可二次分析）；
  `report.render_text()` 人读文本表（cum + w1m/w5m/w15m 四列）。
- **导出**：传 `output_path`，`.json` → 结构化、其它后缀 → 文本表，自动建父目录。
- **报表读法**：关注 `total`（端到端）、`iface_begin→iface_end`（用户接口耗时）、
  `_yield→_yield`（TPOT）、`dep_ready→activate`（调度/等桶）、
  `_upstream_send→_start`（跨角色单跳）、`_send`（出站）、业务 `mark`/`#` 自定义点。

#### 7.5.5 与 sglang torch-profiler 的关系

正交可叠加：`profile_cluster(also_torch_profile=True)` 可在 zmq 广播 timeline start 的
同时，也向 llm 的 sglang `/start_profile` 发请求，一次编排同时拿**框架编排级 timeline**
+ **算子级 torch trace**。当前只做 timeline 侧，叠加 torch profiler 留待需要时补。


---

## 8. 用户接口（API）

### 8.1 打点：`record`

```python
from omni_flow.control_flow.timeline import record

async def generate(self, meta, input_params):
    record("gen.start")
    tokens = await self.prefill(...)
    record("gen.prefill_done", attrs={"n_tokens": len(tokens)})
    for step in decode_loop():
        yield frame                 # 框架自动打 _yield.i
        record("gen.step")          # 用户补点：每步 decode
```

- `record(tag, *, attrs=None)`：无参 span_key——从 `contextvars` 取当前激活（§5.4）。
- **作用域仅限 forward 内**（决策已定）：`record` 依赖 `_run_forward` 设置的
  contextvars span 上下文。在 forward（async generator）之外调用 → no-op + 一次 debug
  日志（不抛）。不支持 graph_call 消费侧或后台线程打点（如需，M4 再加显式传 key 的
  `record_for(span_key, tag)`）。
- profile 关闭时是空函数快返回，业务代码无需加 `if`。
- 用户 tag **不带 `_` 前缀**，与框架 tag 隔离；报表分区展示。

### 8.2 查询：`get_report`（可选，调试用）

```python
from omni_flow.control_flow.timeline import get_local_report
print(get_local_report())              # 本进程 Stat 文本表（累计+滑窗）
# 全局报表由 collector 能力提供（§7.2，任意 RoleImpl 实例）：
report = await role.collect_timeline()  # broadcast 拉取全角色 → GlobalReport
```

### 8.3 与 RequestMeta 集成

`RequestMeta`（role.py:84）加一个便捷方法 `meta.record(tag)`，等价于全局 `record`，
方便已持有 meta 的旧式 forward 直接用（无需 import）。

---

## 9. profile 开关（config）

**决策已定**：**全局单一开关，默认关闭**。整个进程一个布尔 `_ENABLED`，on 则所有角色
所有切面打点，off 则热路径零开销。不做角色/接口粒度细分（M4 需要时再加）。

开关来源两级（高 → 低）：

1. **env** `OMNI_FLOW_TIMELINE`：`off`（默认）/ `on` / `trace`（trace 额外开 §6.3 全链
   面包屑）。对齐 logging.py 的 env 传递惯例——父进程设、spawn 子进程继承。
   辅助参数：`OMNI_FLOW_TIMELINE_FLUSH_SEC=5`（aggregator flush 周期）、
   `OMNI_FLOW_TIMELINE_WINDOWS=60,300,900`（滑窗，§4.4）、
   `OMNI_FLOW_TIMELINE_TDIGEST_DELTA=100`（t-digest 压缩度）。
2. **graph config**：`RoleImpl(config={"timeline": {"enabled": true}})`——进程级覆盖 env，
   方便不改环境变量的部署直接在 config 里开。

`config.py` 在 `RoleImpl.__init__` 早期 `resolve_enabled(env, config)` 解析一次，构造
`TimelineRecorder(enabled=...)`。**enabled=False 时 Aggregator 后台线程不启动、
`/_timeline_dump_` 返回 `enabled: false`**——真正零开销。

开关状态存进程级模块变量 `_ENABLED`（`timeline/config.py`），`record()` / 各切面
第一行读它——避免每次查 config dict。

> 运行期远程开关（`/_timeline_ctrl_` route，对齐 sglang start_profile/stop_profile
> role.py:648）留到 M4，v1 只在进程启动时定开关。

---

## 10. 报表格式（report.py）

### 10.1 单角色区间表（累计轨 + 滑窗轨双列）

每个 tag_pair 出两组数：**cum**（累计，进程启动以来）与滑窗 **w1m/w5m/w15m**
（§4.4）。默认展示 cum + w1m（最近趋势），`--windows` 可展开全部。

```
role=llm  node=llm.generate   (count 建议 ≥ 100 才看分位)
  interval                    | window | count   avg     p10     p50     p90     p99    max
  _dep_ready→_activate        | cum    |  1024  0.8ms   0.2ms   0.6ms   1.9ms   4.1ms  12ms
                              | w1m    |    88  0.7ms   0.2ms   0.5ms   1.7ms   3.9ms   9ms
  _activate→_yield.0 (prefill)| cum    |  1024 42.0ms  31.0ms  40.0ms  55.0ms  88.0ms 210ms
                              | w1m    |    88 45.0ms  33.0ms  43.0ms  60.0ms  95.0ms 180ms  ← 最近变慢
  _yield.i→_yield.(i+1) (TPOT)| cum    |  58k  18.0ms  15.0ms  17.5ms  22.0ms  35.0ms  90ms
  _send_begin.i→_send_done.i  | cum    |  59k   0.6ms   0.2ms   0.5ms   1.1ms   2.8ms  15ms
  gen.prefill_done→gen.step   | cum    |  58k   ...                                        (用户点)
```

滑窗轨的价值：cum 会被历史稀释，w1m 能立刻暴露"最近一分钟 p99 抬高"这类间歇抖动。

### 10.2 全局端到端链（跨角色 wall clock）

```
gc end-to-end (wall, ~ms accuracy):
  entry.send_request  --send-->  llm.get_embedding    p50=2.1ms   p99=9ms   (网络+排队)
  llm.get_embedding   --self-->                       p50=5ms
  llm.merge_input     --dep -->                        p50 wait=30ms         (SLB 排队)
  llm.generate        --self-->                        p50=1200ms
  llm.generate        --send-->  entry(sink)          p50=1.8ms
  TOTAL p50 ≈ ...
```

跨角色跳用 §6 wall clock（标注 `~ms`），角色内区间用 monotonic（精确）。

---

## 11. 性能与正确性

- **热路径开销（enabled）**：每点 = 1×`monotonic()` + 1×`threading.Lock` +
  1×list.append。典型一次激活 ~6 框架点 + N yield 点。锁竞争：单进程内多 loop/线程
  共用一把锁，但持锁窗口纳秒级；若实测竞争高，可分片（按 gc_rid hash 到 K 把锁）。
- **热路径开销（disabled）**：`record` 第一行 `if not _ENABLED: return`——一次布尔判断。
- **Aggregator 并发正确性**：`_flush_once` 的 **drain + absorb 全程持 `self._lock`**，
  与 `snapshot`（同锁）互斥。否则 absorb 新增 dict key / 改 RunningStat / WindowedStat
  与 snapshot 的读遍历并发 → 撕裂读 / `dictionary changed size during iteration`
  （CPython GIL 常掩盖，free-threaded 会崩）。absorb 仅纳秒级 `add`，持锁不显著影响
  `submit`（submit 只 append pending，短暂持锁）。`submit` 超阈值时也调 `_flush_once`，
  与后台线程同锁串行，安全。有并发压力测试守护（`test_aggregator_concurrent_*`）。
- **内存 + 陈旧 span 回收（reaper，已实现）**：活跃 span 随在飞请求数 O(inflight)；
  正常 close 后转 Stat 并释放。但**汇聚 / abc-merge 节点的入站帧 span**（key = 每条上游
  帧的 activation_id）不会被 forward（key = 激活 id）close，异常 / cancel 路径也可能漏
  close。若不回收：既内存泄漏，又因永不进聚合而**看不到跨角色单跳 / 入站拷贝耗时**。
  `TimelineRecorder.reap_stale(max_age_sec=300)` 扫 `_active`，把"最后一个事件早于阈值"
  的 span 强制 flush 进聚合；由 aggregator 后台线程每轮 flush 前经 `pre_flush_hook` 调用。
  span 的首尾事件即 min/max（seq 单调），判超时 O(1)。有测试守护
  （`reap_stale` flush 出汇聚节点入站指标）。
- **graph_call sink 帧的显式 close**：entry 收 llm 每个 token 帧走 `_push_gc_result` 分支
  不跑 forward，controller `on_inbound` sink 分支补 `_pushed` 点 + `close_span`，即时产出
  `_start→_pushed`（整帧接收耗时）等；避免依赖 300s reaper 才可见。
- **span_key 复用隔离（防跨激活串）**：同一 `(gc_rid, node, activation_id, or_group)`
  可能被 `_run_forward` 复用——SLB 重放 / DynamicBatching 攒批回填多次触发 / 同 gc_rid
  多轮。若旧 span 未 close 就被新激活的点追加，一个 span 里会出现两组
  `activate→iface_begin→iface_end`，通用相邻取差就产出 `iface_end→activate` /
  `begin→begin` / `end→end` 这类**畸形跨激活区间**（曾在 DynamicBatching 的 embedding_lookup
  上暴露）。对策：`_run_forward` 打 `_activate` 改走 `recorder.record_activate(key)`——
  它检测当前 key 的 span 是否**已含 `_activate`**（=上次激活已开始、本次是复用），是则先
  `close_span` 把旧激活干净 flush 再新建，从本次 activate 重开；首次激活（span 只有入站
  `_start`/`_copy_done`，无 `_activate`）不切，保留 `start→activate` 跨阶段语义。有测试
  守护（`test_record_activate_isolates_reused_key`）。
- **异常/cancel 路径**：`_run_forward` 的 `finally` 保证 `close_span` 一定被调；
  error/cancel 分支也补 close，避免 span 泄漏。
- **不改变业务语义**：所有打点是旁路观测，不参与控制流决策；失败（如 Redis 不可达）
  只 log warning，绝不影响 graph_call。

---

## 12. 实施里程碑

- **M1（核心本地）✅ 已完成**：clock / event / recorder / stats(内置 t-digest) /
  aggregator（累计+滑窗双轨）+ §5 框架 6 切面 + `record` 用户 API（仅 forward 内）+
  全局单开关（默认关）。产出：单角色本地区间表（cum + w1m/w5m/w15m）。
  **实现修正**：multi-yield 缓冲会打乱事件相邻序，故 `_yield`/`_send_*` 作多实例点单独
  配对（`_yield→_yield` TPOT / `_send`），其余单次点走通用相邻取差
  （`start→copy_done` / `dep_ready→activate` / `iface_begin→iface_end` 等），
  tag 不带 index（收进 attrs），避免 count=1 碎片化。后续演进为通用相邻取差 + total +
  interface begin/end + start/end 命名，详见 §5.3。
- **M2（跨角色）✅ 已完成**：§6 `_send_one` 注入 `_tl_send_wall` → wire `meta.meta`
  透传 → 接收端 `open_span(remote_send_wall)` → aggregator `_upstream_send→_start`
  指标。wall clock 近似（含 NTP 偏差）。
- **M3（回收 + 会话化 profile）✅ 已完成**：`RoleImpl` 上两条 zmq route
  `/_timeline_dump_`（只读快照）+ `/_timeline_ctrl_`（start/stop 会话化 profile），
  全走已有 ZmqServer；`collect_timeline` / `profile_cluster` broadcast 拉取 + 跨实例/
  跨角色 t-digest merge + `GlobalReport` 渲染；**导出到指定路径 `output_path`**
  （.json 结构化 / 文本表，§7.5.3）。各角色不额外开对外 http，entry 进程内调。
- **M4（增强，未做）**：trace 全链面包屑甘特图、往返对消校正时钟偏差、帧级 join 等待
  追踪、角色/接口粒度开关、叠加 sglang torch profiler（`also_torch_profile`）。

---

## 13. 决策记录（已拍板）

1. **collector 归属**：实现为 `RoleImpl` 的能力（`collect_timeline` / `profile_cluster`
   方法 + 两条 zmq route `/_timeline_dump_` `/_timeline_ctrl_`），**任意角色可调**，
   entry 用户直接用；框架不绑定具体 entry。（§7）
2. **分位实现**：**内置手写 t-digest**（无第三方依赖，可跨角色/实例 merge，实测分位
   误差 < 0.15%）。（§4.3）
3. **跨机时钟**：**wall clock 近似即可**，不做往返校正（M4 视 NTP 实测再定）。（§6）
4. **join 打点粒度**：**gc_rid+node 聚合**，不做帧级"每帧等桶多久"追踪。（§5.3）
5. **回收通道**：**broadcast 拉取（pull）**，不做 Redis 周期推。（§7）
6. **本地 Stat**：**累计 + 滑窗双轨**，滑窗为**多窗口 1min/5min/15min**（环形分桶）。（§4.4）
7. **profile 开关**：**全局单一开关**（env `OMNI_FLOW_TIMELINE` + config），**默认关闭**。（§9）
8. **record 作用域**：**仅 forward 内**（contextvars），forward 外 no-op。（§8.1）
9. **会话化 profile 接口**：运行期 start/stop/collect **全走已有 zmq 通道**
   （`/_timeline_ctrl_` start/stop + `/_timeline_dump_` 只读，两条 zmq route），**各角色
   不额外开对外 http**；entry 进程内直接调 `profile_cluster` / `collect_timeline`，
   **仅 entry 对外暴露一个用户自定义 http 入口**。支持 `output_path` 导出报表到指定
   路径（.json / 文本）。（§7.5）

### 仍需实现期确认（非阻塞）

- **锁分片**：单把 `threading.Lock` 若在超高 QPS 下成瓶颈，按 gc_rid hash 分 K 把锁
  （§11）。先单锁，实测再定。
- **多图**：span_key 含 gc_rid（唯一）天然隔离多图，报表按 graph_id 分组即可，预计
  无需额外处理——实现时验证。



---

# Timeline / Profiling 使用说明

框架级分布式打点工具：观测一次 `graph_call` 在多角色（entry / llm / ...）之间流转的
端到端耗时分解。设计细节见 [DESIGN.md](DESIGN.md)，本文只讲**怎么开、怎么看**。

---

## 1. 开启（config.yaml）

**统一在 config.yaml 顶层配一处**，所有角色进程都读这里（launch 把整份 config.yaml
作为 `global_config` 注入每个角色）：

```yaml
# config.yaml 顶层（与 llm: / entry: 同级）
timeline:
  enabled: true

llm:
  ...
entry:
  ...
```

开关优先级（高 → 低）：

1. **env** `OMNI_FLOW_TIMELINE`：`on` / `off` / `trace`（显式设置时覆盖 config）。
2. **顶层 config** `timeline.enabled`：全框架统一开关（推荐）。
3. **角色级 config** `<role>.timeline.enabled`：个别角色单独开/关时覆盖顶层。

默认**关闭**，关闭时热路径零开销。开启后各角色进程启动会打一行确认日志：

```
[timeline] role=llm   enabled=True (role_cfg_has_timeline=False global_cfg_has_timeline=True)
[timeline] role=entry enabled=True (... global_cfg_has_timeline=True)
```

> 若这行显示 `enabled=False` 或 `global_cfg_has_timeline=False`，说明 config 没读到——
> 检查 config.yaml 顶层是否有 `timeline:` 块。

---

## 2. entry 接入 HTTP（一行）

entry 角色暴露对外接口拿报表。**只需在建好对外 HttpServer 后调一行**：

```python
class Entry(RoleImpl):
    def __init__(self, graph_path, config, **kwargs):
        super().__init__(name="entry", graph_path=graph_path, config=config, **kwargs)
        self.start()
        self.outer_http_server = HttpServer(host="127.0.0.1", port=8181)
        self.outer_http_server.register_route('POST', '/request', self._handle_http_request)
        # ↓ 一行接入 timeline HTTP
        self.mount_timeline_http(self.outer_http_server)
        self.outer_http_server.start()
```

`mount_timeline_http` 自动注册两个对外 route（默认 prefix `/timeline`）：

| 方法 & 路径 | 作用 |
|---|---|
| `GET  /timeline` | 拿当前全集群 timeline 快照（累计 + 滑窗），JSON |
| `POST /timeline/profile` | 一键 start → 跑负载 → stop → 收这段窗口的结果 |

内部通过 zmq 向所有角色广播拉取 + t-digest 跨实例/跨角色合并，**各角色不额外开对外
http**。可选参数 `prefix=` 自定义路径。

`graph.py`（图定义 DSL）**无需任何改动**——框架自动打点，业务零负担。

---

## 3. 命令行查看（curl）

```bash
# 拿快照
curl http://127.0.0.1:8181/timeline | python3 -m json.tool

# 跑一段 profile（可选 output_path 导出到文件；.json 结构化 / 其它后缀文本表）
curl -XPOST http://127.0.0.1:8181/timeline/profile \
     -H 'Content-Type: application/json' \
     -d '{"output_path": "/tmp/prof.json"}'
```

返回结构：`{"success": true, "report": {<role>: {<metric>: {<window>: {count/total/vmin/vmax/digest}}}}}`。

---

## 4. Web UI 查看（推荐）

curl 的 JSON 难读，Web UI 提供表格化界面。

### 启动

```bash
cd omni_flow/deploy/webui
bash start.sh
# 或：OMNI_WEBUI_PORT=7860 OMNI_BACKEND_URL=http://127.0.0.1:8181 bash start.sh
```

环境变量：

| 变量 | 默认 | 说明 |
|---|---|---|
| `OMNI_WEBUI_PORT` | `7860` | Web UI 监听端口 |
| `OMNI_WEBUI_HOST` | `0.0.0.0` | Web UI 监听地址 |
| `OMNI_BACKEND_URL` | `http://127.0.0.1:8181` | entry 后端地址（决定 timeline 默认 URL） |

### 使用

1. 浏览器打开 `http://<host>:7860/`，顶栏点 **timeline** tab。
2. 左侧 **URL 输入框**默认预填 `http://127.0.0.1:8181/timeline`，**可编辑**（改成任意
   entry 地址），回车或点 **refresh** 拉取。
3. 勾 **auto 5s** 自动每 5 秒刷新。
4. 左侧 **windows** 芯片可切换展示的时间窗口（cum / w60 / w300 / w900）。
5. 右侧按角色分卡片展示区间表：metric × window × count/avg/p10/p50/p90/p99/max。

> **反向代理注意**：若通过 `.../proxy/7860/` 这类带前缀的网关访问，页面资源用相对路径
> 引用，能正确解析；timeline 拉取由 Web UI 服务端代理（`/api/timeline`）到 entry，
> 浏览器不直连 8181，无 CORS / 混合内容问题。

---

## 5. 报表怎么读

### 指标（metric）命名

指标名带前缀区分：**`<interface>[/<or_group>]/<metric>`**。

- `<interface>`：node 末段（如 `generate` / `embedding_lookup` / `send_request`），让同
  role 下不同 interface 分开统计。
- `<or_group>`：该激活的 OR group（如 `input_0` / `input_1`），无分组（图入口）时省略。
- 例：`generate/input_1/total`、`generate/input_2/iface_begin→iface_end`、
  `embedding_lookup/input_0/#batch_size`。

**命名规则**：单次点相邻取差的 metric = `<prev>→<next>`，框架点**去掉 `_` 前缀**
（如 `iface_begin→iface_end`）；多实例点 / 合成点保留 `_` 前缀（`_send`、`_yield→_yield`、
`_upstream_send→_start`）；`total` 与 `#<name>` 无前缀。

| metric | 含义 |
|---|---|
| `total` | **端到端总耗时**：上游发起 → 最后一个点（跨角色首跳 wall + 本地全程 monotonic 拼接） |
| `_upstream_send→_start` | 跨角色单跳（上游发起 → 本角色接收到请求，含网络+序列化，wall clock 近似） |
| `start→copy_done` | 数据拷贝（TensorMeta → AllocationInfo） |
| `dep_ready→activate` | 调度延迟（依赖满足/桶 fire → forward 启动） |
| `activate→iface_begin` | 调度到用户代码启动（generator 循环前） |
| `iface_begin→iface_end` | **用户 interface（forward）本身耗时**（含内部 await / 逐帧 yield+send） |
| `iface_end→end` | 框架收尾（unregister / release_tmp_cache） |
| `start→pushed` / `copy_done→pushed` | graph_call sink 帧（entry 收每个 token）的接收耗时 |
| `_yield→_yield` | 帧间隔（decode TPOT，多 yield 场景） |
| `_send` | 单帧出站三件套耗时（含跨进程反压：递归等下游收完） |
| `<A>→<B>` | 相邻单次点（框架点 / 用户 `mark` 插入点）自动切段——新增点无需改代码 |
| `#<name>` | 业务 `record_value()` 的计数/数值统计（count/avg/min/max/分位，非取差） |

> **`total` vs `iface_begin→iface_end`**：前者是整条链端到端（含上游发起→接收→拷贝→
> 调度→接口→收尾），后者只有用户 interface 段。要看"上游发请求到最后 return"的总耗时
> 看 `total`；要看纯接口耗时看 `iface_begin→iface_end`。完整链路：
> `start→copy_done→dep_ready→activate→iface_begin→iface_end→end`。

### 窗口（window）

- **cum**：累计——进程启动至今全量，永不过期，看**整体分布**。
- **w60 / w300 / w900**：最近 1 / 5 / 15 分钟——环形分桶滑窗，看**最近趋势/毛刺**。

> **滑窗为空是正常的**：若请求跑完后超过窗口时长没再发新请求，对应滑窗自然归零，只剩
> cum。想让滑窗有值：发请求后**立刻**刷新。

### 数量与统计意义

- `count` 是"区间样本数"，不是"请求数"。一次请求经过 N 个 interface、每个可能多 yield，
  数量会翻倍，属正常。
- **样本少时 p99 ≈ max**（t-digest 特性）。想让 p99/p90 有统计意义，多跑请求
  （几百上千次）后再看。

---

## 6. 业务自定义打点（可选）

在 forward（async generator）内任意位置补点，无需传参：

```python
from omni_flow.control_flow.timeline import record, record_value

async def generate(self, meta, input_params):
    record("prefill_start")
    record_value("n_prompt_tokens", len(input_params["text_ids"]))  # 计数/大小
    ...
    record("prefill_done")
    for tok in decode_loop():
        yield frame            # 框架自动打 _yield（TPOT）
        record("decode_step")  # 可选：耗时点（相邻取差）
```

两种 API：

- **`record(tag)`**：时间戳点，聚合时相邻取差得区间，报表里 `user:A→B`。
- **`record_value(name, number)`**：数值/计数（如 batch_size、n_tokens、queue_len），
  **不取差**，直接统计该数字的 count/avg/min/max/分位，报表里 `#name`。

共同点：仅 forward 内 + 开关开启时生效，否则 no-op（业务代码无需加 `if`）；名字不带
`_` 前缀（框架保留）。

---

## 7. 排查清单

| 现象 | 原因 / 处理 |
|---|---|
| `report: {}` 全空 | 开关没开（看启动日志 `enabled=`）；或没跑过请求；或未在 entry 调 `mount_timeline_http` |
| 只有 cum 有数据，滑窗全空 | 正常——最近窗口内无新请求，发请求后立刻刷新 |
| p99 == max | 样本太少，多跑请求 |
| Web UI 无样式（很原始） | 反向代理前缀问题——资源已用相对路径，硬刷新（Ctrl+Shift+R）清缓存 |
| 启动日志 `global_cfg_has_timeline=False` | config.yaml 顶层缺 `timeline:` 块 |
