# control_flow 正式单栈性能、资源与静态审计

审计日期：2026-08-03  
环境：Linux 5.10 x86_64，CPython 3.12.3  
依据：正式单栈 `omni_flow/control_flow/DESIGN.md` 第 23、24 节

## 0. 2026-08-09 实施状态

本文第 4.1--4.3 保留 2026-08-03 原始归因数据作为历史基线；当前生产代码已完成以下优化，不得再将对应候选写成“尚未实现”：

- `stable_topological_sort` 已从 all-pairs O(n²) 转为按 path shape/ordinal 分层的 O(n log n)；n=128 p95 从历史约 144 ms 降至约 1.9 ms。
- 本地 trusted event factory 已避免 DataEvent/Lease/Result 构造时的二次 ID 派生；LeaseRegistry 已建立 root 语义索引。
- transport replay 已按 `(RequestKey, family, message_id)` 做 identity-only 去重，不再递归扫描业务 payload；CanonicalDelivery/envelope 的双重 payload canonicalize 优化前提已消失。
- canonical ID 的无序容器排序键和最终 JSON 编码已切换为直接依赖 `orjson>=3.11.1,<4`，保留原 canonical tree、排序结果和 BLAKE2b-128 字节 golden；类型/字段元数据使用有界缓存。
- prefix occurrence key 在同一 delivery 内只派生一次；self-contained LeaseSeal 直接携带并校验 canonical 完整 child 集合，不再携带重复的 count/digest；predecessor successor 使用有序 dict 免除 release sort；ABC first-N 使用逐 field 游标，每条 contribution 最多扫描一次。
- causal lease 的 4 root + 8 child 层级保持不变；生产热路径把独立 LeaseDeclare 原子并入 parent LeaseSeal 的 canonical `child_ids`，并用 LeaseSealBatch 合并同一目标、同一语义边界的 seal。代表小图实际 transport attempt 从 30 条降到 17 条（Data 7、Seal 4、SealBatch 3、Result 3），没有采用“只保留 root”的语义降级。
- 同机 HEAD worktree 对照：prefix contribution p50 `137.4→67.1 us`，ABC threshold=256 p50 `42.3→21.4 us`，predecessor n=2000 p50 `17.76→16.74 ms`、2,000 次代表 ID 派生 p50 `30.61→15.22 ms`。
- legacy 相对 gate 已改为独立 worktree/子进程：固定基线 `78b91d83133de7f12c80e80259079616d4009694` 与当前工作树分别运行同一 fixture，避免同名 Python runtime 的模块缓存冲突。首次稳定复测显示当前纯控制流小图 CPU/GC `6.09/0.85 ms`、p95 `6.29/0.95 ms`、peak `917,760/489,984 B`，相对门禁真实失败，不能再把此前 module-level skip 或 current-only gate 写成相对性能通过。

## 1. 结论

本目录同时记录运行正确性和性能债务，但不单独决定功能替换状态。当前决策把 legacy 相对 CPU/peak 门槛后置为 **post-functional optimization**：数据和硬断言保留，失败不阻塞本阶段功能替换。

- 资源生命周期已建立可执行回归：每轮 graph call/取消后，context、handler、task、lease、contribution、route cache 和 inflight 都必须释放；terminal fence 只允许保留 TTL/LRU 有界的轻量 tombstone。
- 静态切换目标检查通过：正式 `control_flow` 生产代码不导入已删除的旧 runtime，不使用已删除的协议字段；全仓公开 import 都能在正式包解析。目录 cut-over 已完成，不存在运行时双栈。
- `stable_topological_sort` 的 O(n²) 风险已消除，当前 n=128/depth=4 的 p95 约 1.9 ms。
- DESIGN 要求新旧无业务计算对照：p95/吞吐回退不超过 10%，CPU/峰值内存回退不超过 15%。恢复真实基线子进程后四项当前均失败；显式 `performance_gate` 保留硬失败，作为后续性能优化验收，不是当前功能 cut-over blocker。该 fixture 不含模型计算，只量化控制流固定成本，不能外推为模型 E2E 同比例回退。

## 2. 可执行命令

CI 有界检查：

```bash
python3 -m pytest -q -s omni_flow/control_flow/tests/performance \
  -m performance_fast --tb=short
```

真实旧版相对性能 gate（默认自动建立临时 detached worktree）：

```bash
OMNI_FLOW_RUN_PERFORMANCE_GATE=1 \
python3 -m pytest -q -s omni_flow/control_flow/tests/performance \
  -m performance_gate --tb=short
```

该 gate 是 opt-in。默认基线为 `78b91d8`，可用 `OMNI_FLOW_LEGACY_COMMIT` 指定其它 commit，或用 `OMNI_FLOW_LEGACY_WORKTREE` 复用已有基线工作树。两侧均在独立解释器运行 `_relative_benchmark_worker.py`，输出统一 JSON 后在当前测试进程执行 10%/15% 硬断言。

cProfile 对 async coroutine 的“调用次数”包含每次 suspend/resume，不能当作实际发送消息数。以 transport history 的 attempt 为准：固定基线代表图为 7 条/GC；优化前当前实现为 30 条/GC（Data 7、Declare 8、Seal 12、Result 3）；现行实现为 17 条/GC（Data 7、Seal 4、SealBatch 3、Result 3）。现行仍保留全部 12 个 lease 及其 parent-child closure，只消除了 8 条独立 DECLARE 往返并合并同边界 SEAL。一次本机初测当前 CPU/GC 约 `5.06 ms`，相对本轮修改前约 `6.09 ms` 有改善，但仍显著慢于约 `0.85 ms` 的基线，真实相对 gate 尚未通过。

显式运行慢速 soak：

```bash
OMNI_FLOW_RUN_SLOW_PERF=1 \
OMNI_FLOW_SOAK_GC_COUNT=2000 \
OMNI_FLOW_SLOW_PERF_ITERATIONS=100000 \
python3 -m pytest -q -s omni_flow/control_flow/tests/performance \
  -m performance_slow --tb=short
```

慢速项默认跳过，避免普通单元测试被压力轮次拖慢。慢速 2,000 GC/100,000 次 microbenchmark 尚未作为本次结果执行，不能把“默认跳过”解释为通过。

## 3. microbenchmark 结果

下表来自同一轮 `performance_fast`。每次操作在 `tracemalloc` 开启时采样，因此绝对时延包含内存追踪开销，只适合本实现内的回归和同条件对照。

| 场景 | 轮次 | p50 | p95 | peak | retained/终态 |
|---|---:|---:|---:|---:|---:|
| TokenPath LCP，depth32/fan16 | 2,000 | 446.8 us | 453.3 us | 73,040 B | +72,268 B |
| stable topo，n128/depth4 | 8 | 1.87 ms | 1.99 ms | 167,100 B | +145,608 B |
| predecessor order lane 一次释放 2,000 successor | 20 | 17.2 ms | 17.3 ms | 568,386 B | +3,660 B |
| DedupInbox 接收 2,000 唯一 delivery（strict standalone） | 2,000 | 670.2 us | 680.0 us | 4,513,758 B | +4,510,662 B |
| DataEvent transport codec round trip | 2,000 | 274.4 us | 281.4 us | 88,211 B | +83,796 B |
| prefix contribution 2,000 条 | 2,000 | 69.1 us | 77.4 us | 825,744 B | +824,383 B |
| ABC threshold=256 | 256 | 21.7 us | 27.1 us | 133,308 B | +42,512 B |
| 历史 InMemoryCancelStore（已删除）10,000 次操作 | 10,000 | 30.9 us | 64.8 us | 2,278,738 B | 历史数据，仅用于解释被移除方案，不是现行验收 |

复杂度审查：

- LCP 为 O(path_count × common_depth)，空间由返回前缀决定。
- stable topo 当前按 shape/ordinal 分层并使用 ready heap，不再构造 pair edge。
- predecessor lane 的 admit/mark 依赖哈希索引；successor 用有序 dict 保留到达次序，批量 release 不再另行排序。
- 上表 DedupInbox 是保留完整 canonical bytes 的 strict 独立合同测试；生产 transport replay 当前使用 identity-only fingerprint。两者都在 `discard_request` 时释放。
- PrefixBucket/ABC contribution 在 bucket fire 或 request cleanup 前随 contribution 数增长。ABC selected 已使用 field cursor 增量扫描，不再每次从 entries 头部重扫。
- 上表的 InMemoryCancelStore、session epoch 和 intent heap 已从现行实现删除。当前 ServiceRegistry 对 graph hash、session active set 和 cancel marker 设置 TTL；Role 另有短期 process-local fence。

## 4. 新旧无业务同图对照（2026-08-03 历史数据）

对照方法如下，禁止用不同规模的 isolated primitive 数字冒充：

1. 旧、新 parser 分别加载同一个 `gc_sink_multi_producer.py`；编译时间不计入 graph-call 热路径。
2. 两边使用相同四节点小菱形、相同输入字段和只构造 dict 的 async-generator forward；两边都从公开 graph-call facade 收集 wait/finish，新实现额外验证唯一成功 SYSTEM_FINISH。
3. 同一 Python 进程内各 warm-up 5 轮，再交错执行 30 轮；每轮带 2 秒硬超时。
4. 报告 wall p95/throughput、`process_time` CPU 和同条件 `tracemalloc` peak，并按 DESIGN 断言 10%/15% 相对门槛。
5. 记录不可完全同构处：旧协议产生 ARRIVED/SLOT_EOS/UNREACHABLE 帧并由 ActivityTracker 判 idle；新协议产生 DataEvent/settlement/lease/SYSTEM_FINISH 并执行 RequestKey 清理。

本机结果：

| 指标 | legacy | 新实现 | 新实现/legacy | DESIGN 门槛 | 结果 |
|---|---:|---:|---:|---:|---|
| steady wall p95 | 21.267 ms | 9.701 ms | 0.456 | ≤ 1.10 | 通过 |
| steady throughput | 47.2 GC/s | 107.6 GC/s | 2.279 | ≥ 0.90 | 通过 |
| steady CPU / GC | 1.171 ms | 9.249 ms | 7.897 | ≤ 1.15 | **失败** |
| steady tracemalloc peak（10 轮） | 287,821 B | 724,746 B | 2.518 | ≤ 1.15 | **失败** |
| cold wall p95 | 21.253 ms | 9.070 ms | 0.427 | 报告项 | 新实现更快 |
| cold throughput | 47.9 GC/s | 112.9 GC/s | 2.356 | 报告项 | 新实现更快 |
| cold CPU / GC | 1.003 ms | 8.818 ms | 8.791 | 报告项 | 新实现更高 |
| cold tracemalloc peak（10 轮） | 311,826 B | 769,925 B | 2.469 | 报告项 | 新实现更高 |

噪声控制与限制：parser/compiler 均在计时前完成；旧日志调到 CRITICAL；执行顺序逐轮反转；每边使用相同图文件、字段和 async-generator forward。steady 模式分别复用旧 transport/tracker/scheduler 与新 engine；cold 模式每轮重建对应控制对象。两套协议本身并不完全同构：旧版仍产生 ARRIVED/SLOT_EOS 等控制帧且约 20 ms 才被 event-loop readiness 唤醒，新实现生成 DataEvent/settlement/lease/SYSTEM_FINISH 并执行 RequestKey 清理。新增的正确性动作必须保留，但仍需在门槛内实现。

### 4.1 profiling 归因

相同 steady 小菱形各跑 20 GC 的 cProfile：

- legacy：68k 左右调用，累计约 0.426 s；`epoll.poll` 约 0.382 s，是 20 ms wall 台阶的主要来源。真正 controller send/dispatch/forward 累计均在几十毫秒内，因此 legacy wall 快慢不能代表 CPU 成本。
- 新实现：约 899k 调用，累计约 0.445 s；`canonical_serialize` 调用 4,100 次、累计约 0.261 s，递归 `_canonical_value` 约 0.200 s，`deterministic_id` 3,560 次、约 0.154 s；DedupInbox `accept` 与 engine `_emit_yield` 各约 0.1 s 量级。这里是 CPU 回退的主因。
- 编译：legacy p50 61.59 ms，新实现 p50 62.32 ms，差异约 1%；编译不是当前主要回退。
- 只构造控制对象：legacy transport/tracker/scheduler p50 0.0018 ms，新 engine（含 route materialization）p50 0.1300 ms。cold/steady 总时延接近，说明每消息协议工作远大于 engine 构造成本。
- 历史 A/B 曾比较已删除的 InMemoryCancelStore；该数字不再代表现行代码。当前性能门禁只统计 ServiceRegistry graph marker/session index/tombstone/active endpoint 与 Role 本地 fence。
- InMemoryTransport 绕过 TransportWireCodec；codec 成本由第 3 节独立 microbenchmark 报告，不能误算进同进程 graph-call 数字。

tracemalloc 的新实现主要分配源：

- `protocol/ids.py` canonical value/serialize/deterministic ID 字符串与临时结构；单项约 34--53 KB/10 GC；
- `transport/in_memory.py` history/attempt tuple 与 delivery bookkeeping，约 35--42 KB；
- 每 GC 的 `asyncio.Lock` 与多组 `asyncio.Queue`，各约 30--38 KB；
- legacy 主要来源在 controller frame/tombstone/static-plan 辅助结构，最大单项约 31 KB。

优先且可独立实施的前三项优化及安全边界：

1. **RequestKey/静态拓扑 ID 分层缓存。** 先只缓存由 frozen `RequestKey`、namespace、node/route/group/slot 字符串、ordinal 和 immutable token identity 组成的 deterministic ID 中间结果；graph-static 项活到 `CompiledGraph`，request-dynamic 项只活到 `GraphCallContext.close()`。缓存 key 必须包含原完整 namespace 和完整不可变输入，最终仍调用当前 canonical serializer/哈希，不能缩短或重排输入，因此不会扩大跨 request ID 碰撞面。禁止缓存 payload、user_meta、framework_meta、任意 dict/list 或 forward 返回值；这些嵌套值即使外层 dataclass frozen 仍可能被调用方原地修改。
2. **一次 canonicalize，多消费者共享。** 在 transport 接收解码已经完成、或本地发送做完 detached `event_to_wire` 之后，生成一个只在该次 delivery/dispatch 生命周期内有效的 immutable canonical bytes；DedupInbox、terminal fingerprint 和观测 codec 复用它，ACK 完成后释放。不能把 bytes 永久挂到原 `ProtocolEvent`，除非先把所有嵌套 mapping/list 深冻结，否则 payload 后续修改会造成缓存与对象不一致。第一批优化不得直接把完整 bytes 换成短 digest；若以后采用 digest，必须保持完整 canonical golden 测试，并明确接受 cryptographic collision 模型，不能静默把“不同内容必冲突”降级成未经评审的概率语义。
3. **lazy runtime synchronization objects。** 没有 waiter/并发 predecessor 的 node 不创建 Queue/Event/Lock；共用 dispatcher 时仍以 RequestKey + node + activation 作为完整隔离 key。对象只能归属于一个 GraphCallContext，terminal close 必须取消并 await task、断开 callback、清空 mailbox 后释放；禁止跨 request 复用带数据的 Queue、Future 或 task。先以对象数/peak 改善为目标，不改变事件顺序、ACK 点或 settlement 时机。

每批优化都必须同时跑：canonical ID/golden wire 测试、同一 identity exact retry/冲突测试、跨 session 同 gc_id 隔离、100 轮资源 soak 和显式 legacy performance gate。任何 cache hit 都只能消除重复计算，不能跳过 DedupInbox、terminal fence 或协议 invariant 校验。

批次 1 实验结论（已撤回生产改动）：曾按上述边界实现 context-local deterministic ID cache，并增加 golden、hit/miss、mutable-input rejection、跨 session、nested/并发和 close 清零测试。代表性小菱形每 GC 实测 `hits=0, misses=27`；graph-static route 首次只有 7 个 miss，后续新 Engine 才命中，而 Engine 构造本身约 0.13 ms。steady gate 的 peak 从 724,746 B 变为 730,174 B，没有内存收益；CPU 变化落在跨轮噪声内。由于 request 内这些 ID 本来就是唯一值，cache 只增加 dict lookup/retention，故该生产批次及专用测试已精确撤回，不进入优化 2/3 的生产实现。

批次 2 仅完成设计评估，未修改生产。建议的 transport-private `CanonicalDelivery` 会在本地 send 入口或远端 decode 校验后，对 `event_to_wire` 的 detached 值做一次 canonicalize，同时持有 detached event 与 immutable bytes；DedupInbox/terminal fence 只能接收这个可信 envelope，不能接受调用方随意传入的 bytes。原事件中的 payload/metadata 即使随后原地修改，也不能改变 envelope；生命周期只覆盖一次 send 的 retries/duplicate dispatch，最终 ACK/失败后释放，不进入跨 request cache。

该判断在当时成立：小菱形每 GC 约 178 次 deterministic ID 和 27 次 DedupInbox fingerprint，旧 transport 自身不做每消息 replay fingerprint，所以普通单投递为 **0 次可共享序列化**。阶段 2a 后前提已经改变：transport replay admission 现在会在 handler 前 fingerprint 全部 30 个消息，同一 27 个非 Result 消息随后又由 DedupInbox 对完全相同的 `event_to_wire` 内容 fingerprint。第 4.3 节重新量化为每 GC 27 次实际重复；旧“0 次”结论只保留为决策历史，不能继续用于否决新版设计。

此外，stable topo 的 O(n²) pair-edge 构造是独立的算法优化项；它没有出现在这个四节点 cProfile 热点中，但 n=128 microbenchmark 已证明不能忽略。

### 4.2 deterministic ID 逐项审计与独立快路径原型（历史分析，优化已落地）

`test_identity_fastpath_prototype.py` 对一次代表性小菱形调用捕获所有 deterministic ID 输入；测试只 monkeypatch 观测调用，不改 production。一次 cold capture 共 185 个 ID、54,451 canonical bytes，其中 7 个 `compiled-route` 属于 graph-static 构造，其余 178 个与第 4.1 节 steady cProfile 的每 GC 数量一致。

| namespace | 次数/GC | canonical bytes/GC | 当前 p50/GC |
|---|---:|---:|---:|
| lease | 59 | 22,366 | 0.905 ms |
| lease/children | 32 | 3,560 | 0.313 ms |
| lease-seal | 24 | 5,784 | 0.314 ms |
| lease-declare | 16 | 4,592 | 0.221 ms |
| occurrence | 10 | 6,530 | 0.243 ms |
| delivery | 14 | 4,232 | 0.172 ms |
| event | 11 | 1,687 | 0.108 ms |
| compiled-route | 7 | 2,080 | 0.105 ms |
| result | 6 | 1,348 | 0.080 ms |
| activation/direct | 3 | 901 | 0.044 ms |
| activation/prefix | 2 | 1,122 | 0.046 ms |
| activation/graph-call | 1 | 249 | 0.013 ms |

四个 lease namespace 合计 131 次、36,302 bytes，约占调用数 70.8%、bytes 66.7%、当前 ID p50 66.6%，因此若以后减少协议内 ID 次数，应先证明 lease identity 没有被多个语义阶段误做重复派生；不能只因热点高就合并不同 namespace。

同一批 185 个 material 的独立 p50 成本拆分如下。各阶段单独计时，数值之和只用于归因，不能冒充端到端时延：

| 阶段 | p50/185 个 | 占当前 2.631 ms 的比例 |
|---|---:|---:|
| `_canonical_value` tree build | 1.159 ms | 44.0% |
| stdlib `json.dumps` | 1.126 ms | 42.8% |
| UTF-8 encode | 0.013 ms | 0.5% |
| BLAKE2b-128 + hex | 0.134 ms | 5.1% |
| 其余参数校验/函数调用 | 约 0.199 ms | 7.6% |

类型访问计数为：dataclass 135、tuple 426、str 1,132、int 59；该代表图没有 Mapping、set、bytes 或非 ASCII identity 输入。因此 mapping sort 和 Unicode 不是当前图的热点，不能把针对它们的优化写成 CPU gate 修复。原型仍用额外 edge corpus 覆盖 mapping/set 排序、引号/反斜线/控制字符、UTF-8、bytes、float 和 dataclass，以防小图样本形成错误 golden。

第一次手写 Python streaming JSON 原型完整逐字节相等，但 p50 3.401 ms，仅为当前实现的 0.78 倍，已否决。第二个独立原型保持完全相同 canonical tree 和 BLAKE2b，只做两件事：按 class 缓存 `_qualified_type`/`dataclasses.fields` 元数据，并用 `orjson.dumps` 生成 JSON。它对全部 185 个实采输入和 edge corpus 均逐字节等于现 `canonical_serialize`，最终 digest 也逐个相等；p50 从 2.631 ms 降到 1.188 ms，热点加速 **2.215 倍**。其中 tree build 从 1.159 降到 0.959 ms，JSON dump 从 1.126 降到 0.062 ms。

该原型已于 2026-08-09 进入生产：`orjson>=3.11.1,<4` 已写入 `setup.py`，生产替换 canonical tree 的最终编码器以及 mapping/set 的排序键编码器；类型归一化、排序结果和 BLAKE2b 输入保持不变。`test_protocol_ids.py` 保留 stdlib 逐字节对照和固定 digest golden，另以 10,000 组随机嵌套 mapping/set 在实施时核对旧编码字节。

lazy reducer 原型同样没有改 production：跳过 `GraphCallContext.start()` 的 eager coordinator start，依赖 `NodeRuntime._ask()` 首事件启动。10 次小菱形 eager/lazy 都启动了 40 个 reducer，说明代表图每个 node 都实际使用；峰值只从 10,113,906 B 到 10,029,191 B，改善 0.84%，不足以作为当前 peak gate 方案。隔离构造 100 个 reducer 显示 Queue + task 的启动态约保留 4.33 KB/node，因此理论收益只存在于“已建 context 但从未收到事件”的大量 local node；当前代表图为 0 个。Event 与两个 Lock 是每 GraphCallContext 各一个而非每 node，延迟 NodeRuntime 启动不会消除它们。该方案暂不进入 production；若有稀疏大图数据，再以未触达 node 比例 × 约 4.33 KB 估算上限并做真实 workload gate。

### 4.3 ID 语义对象数、调用栈与结构性消重上限（历史分析，候选 1/2/小项已落地）

`test_identity_derivation_structure.py` 在同一个无故障 InMemory graph call 中同时捕获 deterministic ID 输入/调用栈、实际 transport message 对象和 LeaseRegistry resolve 检查。下表是优化前历史捕获，排除 7 次 cold-only `compiled-route`，因此当时总数严格对应运行期 178 次：

| namespace | 实际生成 | unique material | 语义对象/值 | 主要重复调用栈 |
|---|---:|---:|---:|---|
| activation/graph-call | 1 | 1 | 1 个 source activation | `_run_source`，无重复 |
| activation/direct | 3 | 3 | 3 个 direct activation | `DirectGroup.accept`，无重复 |
| activation/prefix | 2 | 2 | 2 个 prefix activation | `PrefixBucket.finalize`，无重复 |
| event | 11 | 4 | 4 个 yield event，展开为 7 个 DataEvent route facet | `_run_forward` 4；`DataEvent.__post_init__` 7 |
| delivery | 14 | 7 | 7 个 DataEvent route facet | `_emit_yield` 7；`DataEvent.__post_init__` 7 |
| occurrence | 10 | 2 | 2 个 prefix occurrence | sender `_emit_yield` 2；receiver `key_for` 4；紧接着 `accept→key_for` 又 4 |
| lease | 59 | 13 | 4 root + 8 child + 1 未读 context root | `_emit_yield` 4，`_route_memberships` 8，`scope_slot_resolved` 46，context init 1 |
| lease-declare | 16 | 8 | 8 个 LeaseDeclare | factory 8；`__post_init__` 8 |
| lease-seal | 24 | 12 | 12 个 LeaseSeal | factory 12；`__post_init__` 12 |
| lease/children | 32 | 9 个 digest value | 12 个 sender child set + 12 个 receiver child set | factory 12；empty `__post_init__` 4；`_can_resolve` 16（12 个 record，其中 4 个重复验证） |
| result | 6 | 3 | 3 个 ResultEnvelope | factory 3；`__post_init__` 3 |

Transport 实际发送 30 个互不相同的对象：DataEvent 7、LeaseDeclare 8、LeaseSeal 12、ResultEnvelope 3；没有 ZMQ codec/wire serialization。delivery ID 仍被 DedupInbox、predecessor order、ACK 和 direct activation identity 使用，lease message 仍驱动 reducer 的 causal DAG，因此“InMemory 无网络”不等于可以删除这些协议对象。可删除的是同一可信本地构造路径的重复派生；网络 decode 仍必须执行 canonical 校验。

现行捕获为 61 次运行期 ID、17 个 transport attempt：DataEvent 7、LeaseSeal 4、LeaseSealBatch 3、ResultEnvelope 3。LeaseSeal/children 仍覆盖 4 root + 8 child；独立 LeaseDeclare 为 0。12 次可 resolve 检查对应 12 个 lease，证明优化没有把 child DAG 折叠为 root-only。新的 self-contained seal 在 factory/wire decode 校验 canonical `child_ids`，registry 同时支持 child-first 和 parent-first 到达；batch 在 coordinator 中逐 seal reduce 并逐个 drain action。

优先级最高的三个结构候选如下；都只在一次对象/dispatch 生命周期内传递结果，不建立跨 GraphCallContext cache：

1. **trusted factory / untrusted decode 双入口：41 次。** 内部 factory 已从完整字段派生 ID 后，构造本地 frozen event 时不再让 `__post_init__` 重新 hash；直接 public constructor 和 wire decode 继续走现有完整校验。可消除 event 7、delivery 7、declare 8、seal 12、result 3、empty children 4 次。trusted 标记不得来自 wire/payload，也不能成为用户可伪造参数。
2. **LeaseRegistry root 语义索引：46 次。** DECLARE/SEAL 合并 metadata 时维护 `(RequestKey, scope_id, occurrence_key, slot_id) → root record`，`scope_slot_resolved` 直接查询；删除每次 bucket readiness scan 的 `make_lease_id`。索引归 NodeRuntime/GraphCallContext，discard/fence 时一起释放；冲突 metadata 和多 root 必须继续报 invariant error。
3. **transport-private trusted canonical envelope：27 次 fingerprint。** 阶段 2a 的 replay admission 已对全部 30 个消息计算 detached `event_to_wire` canonical bytes；27 个非 Result 消息进入 NodeRuntime 后，DedupInbox 又计算一次相同 bytes。原型把 57 次 fingerprint replay 降为 30 次，p50 从 5.518 ms 降到 2.864 ms，省 2.654 ms。DedupInbox 仍必须比较/保存完整 canonical bytes，不能只接收 message_id 或未经认证的 digest。envelope 必须持有 fingerprint 时刻的 detached wire snapshot（或从该 snapshot 构造的深冻结 event）；不能把旧 bytes 与之后可能被调用方原地修改的浅 frozen event 配对。ZMQ decode 后可直接建立可信 envelope；InMemory 必须把 detach/deep-freeze 开销计入最终 gate。

候选 1+2 把 deterministic workload 从 178 次/2.719 ms 降为 91 次/1.395 ms，省 1.325 ms；加候选 3 不计 snapshot 构造的 2.654 ms，独立 replay 乐观上限为 **3.979 ms/31.6%**。随后 `test_canonical_envelope_prototype.py` 把安全成本纳入：每条本地消息只做一次递归 detached `event_to_wire`，canonicalize 后将所有 mutable JSON 字段深冻结到 trusted event snapshot，并计入 30 次 contextvar set/get/reset。double fingerprint p50 5.584 ms，安全 envelope 3.328 ms，实际省 2.256 ms；同轮候选 1+2 省 1.223 ms，组合 3.478 ms / 完整 GC CPU 12.701 ms = **27.4%**，仍超过 20% 筛选线。remote prototype 会 strict decode 后在 receiver 本地重算 bytes，明确忽略 sender claimed bytes；原事件或 wire 在 build 后原地修改不影响 handler snapshot/fingerprint；两个 concurrent dispatch 及 handler exception 后 contextvar token 都正确隔离/恢复。

该 canonical envelope 原型不再是生产候选：identity-only replay 已移除 transport/DedupInbox 对业务 payload 的双重 canonicalize。保留原型仅作历史安全设计记录。

较小的 ID 结构消重也已经落地：同一次 `_process_data` 传递已算出的 `(BucketKey, prefix)` 省 4 次；删除从未读取的 `GraphCallContext._root_lease_id` 省 1 次；在上一版 69 次实采基础上，删除与完整 `child_ids` 重复的 children digest 派生再省 8 次。历史估算的 trust-boundary floor 为 74 次/stdlib 1.140 ms/orjson 0.545 ms；现行结构因加入 LeaseSealBatch identity 且保留完整 child DAG，实采为 61 次运行期 ID。

以上仍是独立 replay/monkeypatch 模型，不是 production 端到端实测收益，也不授权本次改 canonical envelope production。实施者必须逐批跑 exact retry/conflict、mutable nested payload、wire golden、nested/concurrent/exception contextvar、100 GC retained-state 和真实 legacy CPU/peak gate；若实际 dispatch 接线后组合收益低于 20%，应拒绝该批次，不能改为信任可变 event。

`setup.py` 已声明 `orjson>=3.11.1,<4`。目标镜像仍需确认 x86/ARM、Python 3.10--3.12 wheel 和离线源可用；该项属于发布验收，不得在运行时静默切换为其他 canonical bytes。

## 5. 资源 soak（默认运行正确性 gate）

fast soak 运行 100 个交替正常/取消 GC；阶段 2a 改为 fail-closed admission 后，该长 soak 的 retained-request budget 至少覆盖全部轮次，另由小容量/可注入时钟用例专门验证 budget 拒绝和 TTL 回收。每轮检查：

- `engine._contexts` 不含已完成 RequestKey；
- request handler、graph binding、bootstrap single-flight 为零；
- runtime task 已结束，activation、DedupInbox、lease、prefix/ABC bucket 和 contribution event 为空；
- canonical route、pending route、transport inflight/pending 均为空；
- 分段强制 GC 后 context 弱引用存活数不超过 1，不随轮次线性上升；
- terminal tombstone 不超过 32，独立注入时钟测试在 TTL 后归零。

HandlerRegistry 默认保留有限期 retained request/terminal fence；terminal 与 accepted replay 使用相同 TTL，并同时受每 request/global replay admission budget 约束。容量不是静默 LRU 淘汰：预算耗尽会在 handler 执行前明确拒绝新请求。晚包由 transport terminal fence、Role process-local fence 和 ServiceRegistry cancel marker 共同拒绝，不能复活业务。

阶段 2a 已把 replay admission 接到 dispatch：首次消息以 `(RequestKey, family, message_id)` 建立 single-flight，handler 成功后才发布 accepted fingerprint/result；exact retry 返回已接受结果，conflict 在业务前失败；SYSTEM_FINISH 的 accepted replay 与 terminal fence 在同一临界区提交，并为 final 预留控制面容量。聚焦 transport/bootstrap/soak 回归为 41 passed/1 skipped；原先 strict xfail contract 已不存在。真实 ZMQ/多进程故障矩阵仍由 cluster gate 决定，不能用 InMemory 结果替代。

现行实现没有 InMemoryCancelStore 或 durable outbox。ServiceRegistry marker TTL 到期后允许相同 gc_id 成为新 generation；终态优先级由 GraphLifecycle 的 `cancel > error > success` 决定，而不是 Redis first-terminal-wins。

### 5.1 retained replay 的 1/10/20/100 GC scaling

`test_transport_replay_scaling_prototype.py` 在稳定阶段 2a 上复用一个 Engine/InMemoryTransport 连续运行 100 个完整小菱形，并只在 GC 1/10/20/100 开 cProfile。GraphCallHandle 会早于 reducer close 完成唤醒，测试额外等待 request handler index 清零后才取 lifecycle-boundary size；否则会把当前 GC 的 4 个 handler 误报为 retained leak。下表是 30 消息/GC 版本的历史采样；现行断言已按 17 replay、34 history entry/GC 更新并通过，尚未用新 profile 数字覆盖历史耗时列。

| GC | profiled CPU | terminal/admitted/generation | replay/index | handler/index/graph/flight | history |
|---:|---:|---:|---:|---:|---:|
| 1 | 33.10 ms | 1 / 1 / 1 | 30 / 30 | 全 0 | 60 |
| 10 | 32.95 ms | 10 / 10 / 10 | 300 / 300 | 全 0 | 600 |
| 20 | 32.93 ms | 20 / 20 / 20 | 600 / 600 | 全 0 | 1,200 |
| 100 | 33.03 ms | 100 / 100 / 100 | 3,000 / 3,000 | 全 0 | 6,000 |

未 profile 的 CPU p50 分段为 GC 2--19 约 13.0 ms、21--50 约 13.1 ms、51--99 约 13.1 ms，首尾差在约 1% 噪声内，没有随 retained request 数线性增长。2b-i graph ownership 接线后每 GC 固定 30 次 transport fingerprint、106 次 terminal prune 调用；GC 10/20/100 都只检查 106 次 OrderedDict live head，没有遍历 10/20/100 个 tombstone。cleanup 每次只检查当前 request 的 4 个 indexed handler。cProfile 的主要累计项在四个采样点稳定：canonical serialize 约 19--20 ms、178 次 deterministic ID 约 8 ms、30 次 transport fingerprint 约 7 ms。

terminal/replay/admitted/generation 的线性 retained size 受默认 5 分钟 TTL、10,000 request/全局 record budget 限制；它没有进入 hot-path 全表扫描。此前在 owner 修改中间态观察到 14→42 ms 的跨 GC 增长，在稳定 O(1) admission/index 版本上不可复现，不能继续作为最终实现结论。

`InMemoryTransport.history` 以每次 attempt/delivered 各一条写入，本图为 60 条/GC。审计发现其原实现无界后已做最小资源修复：`history_max_entries` 默认 10,000，内部为线程安全 bounded deque，公开 `history` 每次返回独立 list snapshot，并提供 `history_capacity`、`history_dropped` 和 `clear_history()`；设为 0 可关闭记录。list snapshot 保持旧公开形状的迭代、索引、切片、比较以及调用方本地 append/clear，但任何写入都不会暴露或修改内部 deque。全仓 AST 审计确认正式实现的消费者只有迭代/list comprehension/`len`/比较，没有内部 ring 写入。该 100 GC profile 产生 6,000 条，尚未触顶；独立 transport 测试验证 ring 只保留尾部且修改 snapshot 不影响 ring，fast resource soak 使用 cap=64 并断言越界后长度不超过 64、`history_dropped > 0`。这只改变诊断 retention，不改变 dispatch、ACK、handler、fault plan 或 replay 状态。真实 ZMQ transport 没有该 list。

bounded history、handler/replay cap、task/context/inbox/lease cleanup 和取消后无残留属于运行正确性，不属于可后置的吞吐优化；它们继续由默认 `performance_fast`/功能回归执行并阻塞功能替换。

## 6. 静态替换审计

自动 AST 检查覆盖：

- 正式 production 不导入已删除的旧 runtime；`protocol/ids.py` 中 staging 包名兼容值只用于维持切换前后的 canonical callable ID，不是 import。
- production 代码不引用 `seq_id`、`first_seq`、`producer_yield_idx`、`SLOT_EOS`、`EOS`、`diamond_roots`、`FrameMessage` 等删除字段；`CtrlKind` 只出现在说明注释。
- runtime/execution 中没有用 `asyncio.sleep`/`time.sleep` 驱动 GC idle、order 或 lease progress，也没有 production `anext` 首帧探测。
- 允许的 sleep 仅用于 transport 故障注入、batch cooperative drain、Role 进程启动 readiness barrier 和测试超时模拟。
- 没有 production TODO/FIXME。`NotImplementedError` 仅位于 load-balance 抽象基类和 Entry HTTP 抽象入口。
- GCScheduler、request-limit、Role active controls、handler 和执行上下文均以 `RequestKey(session_id, gc_id)` 隔离；取消 Redis key 同时包含 session_id 与 gc_id。

公开 import target 审计会遍历正式包之外的全仓 Python 文件，验证每个 `omni_flow.control_flow...` module/attribute 均在当前正式单栈包中存在；不再把已删除的开发期目录当作可执行 import target。为 data-flow/deploy 现有消费者，`runtime.transport` 显式重导出五个旧 route 常量：`ROUTE_OMNI_FLOW`、`ROUTE_GRAPH_CALL_CALLBACK`、`ROUTE_STATUS`、`ROUTE_TIMELINE_DUMP`、`ROUTE_TIMELINE_CTRL`。

`examples/longcat_lion/test_cancel_session.py` 已迁移到 GraphCallHandle、ServiceRegistry marker/endpoint 与 Role receipt 契约；公开 import 审计同时覆盖 examples 中的测试文件。

## 7. 功能 cut-over 与后置性能验收

当前功能替换仍要求以下运行正确性条件同时成立：

- fast 与选定 slow soak 无红测、无超时；
- 生产 ABC/集群/真实 Redis 测试矩阵通过；
- 最终目录替换后再跑一次外部 import 和 capability handshake smoke。

上述任一运行正确性条件缺失都属于功能阻塞；bounded history/resource soak 明确包含在内，不得把“测试未运行”写成“通过”。

以下项目转入 post-functional optimization backlog，当前不阻塞功能 cut-over：

- stable topo 大规模上限的持续回归（O(n²) 实现已替换）；
- 第 4 节 legacy 相对 p95/吞吐、CPU、peak 的 DESIGN 10%/15% 性能验收；
- 持续对剩余 lease/dispatch 工作做 profile 驱动优化，使已恢复的独立子进程相对 gate 转绿。

后置不改变验收标准：显式 `performance_gate` 继续硬断言原阈值，数据继续保留；只有优化后实际转绿，才能声明“性能验收通过”。默认功能套件不运行该显式 gate。
