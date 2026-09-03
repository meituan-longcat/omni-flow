# Global Parameters Memory Pool 设计

> 模块：`omni_flow/data_flow/global_params_memory_pool/`
> 状态：实现基线，2026-08
> 传输粒度：**只支持 chunk-wise complete-page transfer**

## 1. 范围与硬约束

Global Parameters Memory Pool 为 KV cache、history tensor 和其它不可变全局参数提供：

- L1（GPU）/L2（CPU）/L3（SSD）多级缓存；
- request offload 与周期水位 offload；
- demand upload 与 preload upload；
- 跨 MemoryManager 的 remote copy-to；
- TP degree 不一致时基于语义标签的 reshard/permutation；
- Redis 中的 layout、provider、session page chain、running 和 subscriber 元数据。

本版本只有一种发布与传输可见性：

> 一个 token chunk 完成后，只发布其中已经完整写完的 page；一个 page 只有全部
> `PagedMemory` component、全部要求的物理 location 都完成 copy/fence 后，才可见。

不再支持 layer-wise publish、逐层 KV hook、partial provider、半页/半字段 promotion。
`OMNI_FLOW_KV_PUBLISH_MODE=layer` 只作为旧配置兼容入口，运行时告警并退化为
`chunk`；它不会启用另一套实现。

“chunk”在本文有三个不同层次，必须区分：

| 名称 | 含义 |
|---|---|
| prefill chunk | 一次 forward 已完成的 token 区间；只发布新完成的整 page |
| transfer batch | 一个物理事务中一起搬运的多个完整 page |
| staging chunk | 固定 remote staging arena 的容量分配单位，不代表 page 可部分发布 |

核心不变量：

1. logical page identity 不包含 tier、slot、device、注册顺序或 raw pointer；
2. queued intent 不持 provider source slot；slot 只在 worker admission 后解析和 pin；
3. copy 前完整 preflight，copy 后完整 fence，metadata commit 永远在 fence 之后；
4. 缺 component、shape/dtype 不符、schema epoch 变化都 fail closed；
5. completion 未知时 quarantine，绝不把可能仍被 DMA 写入的地址放回 allocator；
6. preload 是性能优化；任意通知丢失都不能破坏 demand path 的正确性；
7. session page chain 与 provider residency 是两条正交元数据轨道。

## 2. 模块边界

```text
GlobalParamsPoolMixin (memory_pool.py)
  ├─ public alloc/get/publish/free API
  ├─ Redis/meta bridge and subscriber notification
  ├─ remote two-phase requester/provider protocol
  └─ preload dispatch

SlotsManager (slots_manager.py)
  ├─ L1/L2/L3 topology and SlotRef ownership
  ├─ match/COW/offload/upload transaction
  ├─ all-pages residency validation
  └─ scheduler integration

TransferScheduler (transfer_scheduler.py)
  ├─ OFFLOAD lane
  ├─ UPLOAD lane
  └─ REMOTE_COPY_TO lane

Physical helpers
  ├─ transfer_plan.py              slot-independent tier pairing
  ├─ layout_kernels.py             block ↔ universal codec
  ├─ remote_copy_admission.py      provider two-phase token
  ├─ remote_staging_buffer.py      fixed-address bounded arena
  ├─ remote_reshard.py             semantic TP plan
  ├─ remote_reshard_runtime.py     admitted staging/permute/fence
  ├─ upload_presence.py            typed per-page upload single-flight
  ├─ capacity_admission.py         keyed L1 admission + request capacity lease
  ├─ page_allocation.py            immutable/COW/private page intent
  ├─ history_schema.py             atomic persisted-history row schema
  └─ history_snapshot.py           session history plan + exact field snapshot

GlobalParamsMetaManager (meta_manager.py)
  └─ layout/provider/session/running/subscriber/plock
```

`TransferScheduler` 统一的是 admission、优先级、deadline、fixed wave、依赖和终态；
它不是一条全局 FIFO。D2H、H2D 和 NIC 必须使用独立 resource lane，避免三个方向
互相产生 head-of-line blocking。

## 3. Identity、layout 与 slot 状态

### 3.1 Logical identity

跨 tier 不能用 `PagedMemory.gen_page_memory_map` 的原始 key 直接配对。原始 key
包含 physical slot，且聚合 tensor list 会丢失 TP/PD endpoint 身份。

本地传输使用：

```text
LogicalMemoryKey =
  (sub schema, slice schema, mid_shape, post_shape, dtype, page_size)

ComponentKey =
  (LogicalMemoryKey, actual sub-name combination, semantic slice selector)
```

二者均不包含 slot、device、tier 和 PagedMemory list rank。lower-tier 去重和传输
inventory 必须复用同一 identity。

### 3.2 SlotRef

| 字段 | 语义 |
|---|---|
| `page_id` | canonical page；`None` 表示 unbound/private slot |
| `compute_ref_ids` | 业务或事务 lease；非空不可驱逐 |
| `loading_task_ids` | 当前 slot 是 copy destination |
| `offloading_task_ids` | 当前 slot 正向更低 tier 搬运 |
| `uploading_task_ids` | 当前 slot 正被更高 tier/远端读取 |
| `last_access_time` | LRU |

普通命中必须同时满足：

- `page_id_to_slot[page_id] == slot`；
- `SlotRef.page_id == page_id`；
- slot 不在 free/unbound 集合；
- 没有 loading/offloading；
- schema epoch 一致；
- required locations 是 `slot_valid_locations[slot]` 的子集。

### 3.3 Layout schema snapshot

`LevelStorage.snapshot_layout_schema()` 在同一把锁下返回：

- PagedMemory 列表；
- LayoutMeta 列表；
- group layout id；
- schema epoch；
- valid location 集。

remote descriptor 构造、destination map 和最终 commit 都绑定该 snapshot。
`commit_uploaded_slots` 在锁内做 epoch CAS；schema 变化时整 page 进入
`STALE_SCHEMA`，不能按旧 map 发布。

服务开始接流后应冻结 PagedMemory schema。teardown 必须先停止 admission、drain
所有 loading/uploading/offloading/RDMA，再注销 MR 和释放 PagedMemory。

### 3.4 Immutable page identity

`page_id` 同时标识逻辑内容和物理 bytes 版本，一经 publish 永不原地修改。残页续写先从旧
page COW 到 private slot，写入完成后生成新 page ID，并通过 metadata publication 原子替换
session page 链中的旧 ID。旧 ID、旧 provider 和旧 tier cache 保持自洽，按普通引用与淘汰
生命周期回收；订阅者只需预加载新 ID，不需要 reload、generation 或 provider 排除规则。

```text
read old immutable page → COW private target → append → fence
  → publish fresh page_id + replace session mapping
  → notify ordinary preload(page_id=new_id)
```

## 4. 统一调度

### 4.1 三类任务

| Task | Reason | Lane | 优先级 |
|---|---|---|---|
| `OFFLOAD` | `REQUEST` / `WATERMARK` | `{name}:offload` | REQUEST 高 |
| `UPLOAD` | `DEMAND` / `PRELOAD` | `{name}:upload` | DEMAND 高 |
| `REMOTE_COPY_TO` | remote request | `{name}:remote` | 单 name 有界 NIC lane |

每个 lane 的 worker 独占对应 stream/资源。首版并发度为 1；若提高到 N，必须为每个
lane worker 配置独立 stream、fence 和 reservation budget。

### 4.2 Fixed wave

三个方向都支持固定等待窗口。task 的 `ready_at` 对齐下一个 monotonic 周期边界：

```text
transfer_batch_window_ms
  ├─ offload_batch_window_ms
  ├─ upload_batch_window_ms
  └─ remote_copy_batch_window_ms
```

独立 task 可以在同一 wave 被 admission；一个 task 本身可以携带多个 page。当前不会
把不同请求的任意 payload 强行拼成一笔 DMA。跨请求只在相同 page 的 presence 或调用方
已经形成的 page batch 上合并，避免扩大一次 copy 失败的 quarantine blast radius。

### 4.3 Deadline 与 cancel

deadline 一律是绝对 `time.monotonic()` 时间，不能在每个 tier 重置预算。

| 发生点 | 行为 |
|---|---|
| queue 满/未 admission | request waiter 直接超时或 try-once 失败；无 allocator 状态 |
| QUEUED | 可删除 waiter/task；无 reservation |
| admitted、未 launch | safe rollback reservation |
| COPYING/RDMA | waiter 可超时 detach；物理任务继续 drain/fence |
| fence 完成、未 commit | 校验 identity/schema/generation；deadline 本身不撤销已经完成的合法物理 copy，事务提交可达 topology，超时 waiter 只回滚自己的 ownership |
| completion 未知 | source/destination/staging quarantine |
| 已 commit | topology 保持；只回滚该请求新增的 ownership |

同一 flight 的 waiter 各自持 deadline。短 deadline DEMAND 超时不能取消仍有 PRELOAD
或其它 DEMAND waiter 的物理任务。`blocking=False, timeout=0` 是 try-once，不是
“进入 worker 后立即超时”。

## 5. OFFLOAD

### 5.1 两个来源，一个 lane

请求容量回收与周期水位维护都提交 `OFFLOAD`：

- REQUEST：带 `min(request timeout, offload_timeout_s)`；
- WATERMARK：后台周期采样，只提交 logical deficit，不提前选 victim。

水位策略使用高低水位 hysteresis。worker admission 后重新采样
`free + pending_free`，再计算剩余 deficit；排队期间业务释放已经达到 target 时，本次
maintenance 直接结束，不按过期快照继续多降级。

WATERMARK 的最终 disposition 是 `RETURN_TO_FREE`，不能把 slot 留在 synthetic
internal request 上。

### 5.2 L1 → L2 → L3 cascade

规划从高 tier 向低 tier收集需求，执行按相反方向：

```text
reserve complete route
  → L2 victim → L3 copy/fence/commit
  → reuse L2 slot
  → L1 victim → L2 copy/fence/commit
  → reuse/return L1 slot
```

每条边独立记录 `RESERVED/COPYING/FENCED/COMMITTED`。较低边已经 commit 后，
较高边失败时保留该合法 lower copy，不伪装成整事务回滚。

本地 layout 为：

```text
L = [T, *mid_shape, *slice_shape, *post_shape]
B = L.reshape(T, no, nh, hd)
U = B.permute(2, 1, 0, 3).unsqueeze(1).contiguous()

no = prod(mid_shape)
nh = prod(slice_shape)
hd = prod(post_shape)
U[h, 0, o, t, d] == B[t, o, h, d]
```

L1 使用 block layout，lower tier 使用 universal layout。shape/dtype/numel 在任何
copy 前全量校验，codec 失败禁止退回 raw copy。

### 5.3 Offload 与 provider metadata

`cprov` 的唯一语义是“本 MemoryManager 存在完整、可被 remote
copy-to 直接读取的 L1 副本”。L2/L3 的 universal-layout page 是本地持久
副本，不是 `cprov`；L1→L2 成功后不得把 lower-only page 重新发布为
provider。如果 offload 失败或超时后 page 仍以完整 L1 形态存在，才需要
ensure-present 补偿。

`offload_metadata_strict` 控制 L1 provider desired-state 与 slot 复用的耦合程度：

| 模式 | copy/fence 后的顺序 | ACK 失败或未知 |
|---|---|---|
| strict（默认） | copy 前 pin L1 metadata lease → lower copy/fence/commit → ordered ensure-absent → 全页 ACK → 删除 L1 mapping/复用 slot | offload 对调用方失败；保留 L1 mapping 与 metadata lease，将 ensure-present 排在可能晚到的 absent 之后，直到最终 ACK 前 slot 不可复用 |
| non-strict | lower copy/fence/commit → 复用 L1 slot → 将 desired absent 写入合并的进程内 outbox | 不阻塞物理 offload；worker 执行时重新校验实际完整 L1 residency，决定 absent 或 present；远程读仍通过 L1 mapping/schema/location 校验 fail closed |

图中每个 `GlobalParameters.recomputable` 是与 metadata strictness 独立的参数能力，
默认 `false`，并统一控制该参数的 offload 与 upload：

- `true`：仍在 L1 slot 复用前 strict ensure-absent，仍检查 plock；有 active
  session 时仍要求撤销后保留完整 candidate group。idle page 可以撤销最后一个
  provider；安全回滚的 upload 超时可作为 cache miss 交给调用方重算；
- `false`：REQUEST 与 WATERMARK 都先做 validate-only 候选筛选，并在 copy 后的
  strict commit 原子复验“撤销后仍有另一套完整 provider”。适用于 Diffusion/AR
  跨 role 消费、且消费者不能从请求输入重建 KV 的场景；该模式要求
  `offload_metadata_strict=true`，upload 超时必须向调用方抛错。

因此“Redis 中是否必须留有另一副本”不会放宽 provider metadata 正确性：只要
L1 mapping 已删除，无论此开关取值如何，本 endpoint 的 `cprov` 都必须删除；若
offload 超时后 L1 仍完整驻留，则必须按序补偿 ensure-present。

strict 的 reconciliation wait budget 独立于 offload deadline。它限制调用方等待，
不是 Redis socket 硬取消；因此 wait budget 超时后，可能还在执行的 absent 必须
与补偿 present 走同一有序 reconciler，并由 metadata lease 阻止 L1 ABA 复用。

strict ACK 确实位于 slot 复用关键路径，但 N 个 page 不是 Python 逐 page 同步提交。
当前 `evict_pages(..., all_or_none=True)` 使用一个 batch Lua 执行完整的
validate-then-commit：Lua 在同一个 Redis 原子区间内读取最新 candidate groups，检查每页
plock、running owner 和候选组完整性，然后才执行 SREM。任一页被保护时整批返回 rejected，
且 **零 SREM**；全部通过时才一次提交整批 ensure-absent。已经 absent 的 page 只有确认
该 endpoint 在所有 target layout 上都没有 plock 时才是幂等 ACK；cprov absence 不证明
已经取得 descriptor 的 reader 已释放物理地址，plock 仍必须阻止 slot reuse。

strict 调用显式携带 `layout_ids`。脚本已经在 Redis script cache 中时，每个不超过
128 页的 metadata wave 只有一个 `EVALSHA` request/response，即一轮 Redis RTT。candidate
groups 的 GET 已经移入 Lua，因此没有 Python 侧 candidate GET→commit 的 TOCTOU，也不再
通过 pipeline 触发 registered-script 的 `SCRIPT EXISTS` preflight。

这里有两层边界：

1. `GlobalParamsMetaManager.evict_pages(..., all_or_none=True)` 的一次直接调用就是一个
   Lua atomic wave，硬上限为 `_PAGE_EVICT_BATCH_MAX_PAGES=128`；超过上限在任何 SREM 前
   fail fast。
2. `SlotsManager` 的 strict transaction 可以超过 128 页。它在 transaction-wide L1
   metadata lease 下按原顺序拆成多个不超过 128 页的 all-or-none wave；所有 wave ACK 前
   都不删除 L1 mapping、不复用 slot。若后续 wave rejected、timeout 或 reply unknown，
   acquisition journal 会把 earlier successful wave 的 ensure-present 排在已提交/可能晚到
   的 ensure-absent 后补偿；补偿 ACK 前 transaction-wide lease 继续阻止 ABA 复用。

因此“单 RTT”只描述一个 warm metadata wave。一个 N 页 strict transaction 的稳态控制面
下界是 `ceil(N / 128)` 个顺序 RTT；它仍是一个 slot/topology transaction，不会在 wave
之间暴露部分 free slot。以下也是多轮慢路径：

- 首次执行、`SCRIPT FLUSH` 或 Redis failover 后发生 `NOSCRIPT`：先失败的 `EVALSHA`，再
  `SCRIPT LOAD` 和重试 `EVALSHA`；
- `layout_ids=None` 的兼容调用需要先 `SMEMBERS` 解析目标 layout；strict offload 不走该路径；
- 非 all-or-none 的 allocator/deepest-tier 扫描如果首窗中 protected page 太多，会继续提交
  后续 bounded Lua window；
- 连接重建、Redis 重试和控制面故障仍会增加等待，并按 unknown ACK 语义保留 metadata lease。

普通 quota 模式每个 Lua window 也最多处理 128 页。`all_or_none=False` 在一个原子区间内
验证并最多撤销 quota 个 page，但允许跳过 protected page；它用于选择性 deepest-tier
回收，不用于 strict L1 commit。不同 offload transaction 目前不会自动组成一个 Redis
batch，单 RTT metadata wave 也不代表跨请求 payload 已经组成一笔 DMA。

这个破坏性 ensure-absent 不能与 lower DMA 提前并行：如果 Redis 先成功而 copy/fence
随后失败，期间将出现本节点明明仍有完整 L1、却已无法被其它节点发现的 provider gap。

降低 ACK 对请求 P99 的首选方式不是削弱提交顺序，而是由 watermark 在请求到来前维持
已经 ACK 的 spare slots；开启 alternate-provider 策略时只选择有冗余 provider 的页面。其次是让一个 offload
transaction 携带兼容的多页，摊薄 Lua/网络固定开销。当前单 Lua 已消除 strict 热路径中
candidate GET 与逐页 pipeline 的额外网络 wave；下一步收益来自受控的跨事务 metadata
micro-batch、脚本预热以及更高的 ACKed-spare 命中率，而不是 ACK 前复用 slot。只有明确接受
metadata 最终一致和暂时不可发现风险的部署才应使用 non-strict。尤其当本节点是活跃
session 的最后 provider 时，candidate 保护可能持续拒绝异步 withdraw；在专用
unserviceable-withdraw/promote 协议完成前，non-strict 只适合具有其它完整 provider 或
外部修复机制的部署。

现有协议没有可安全复用的 preauthorization。prepare token 若不能同时约束后续 provider
selection、plock acquire 以及 running/candidate 变化，prepare 后的授权就可能失效。异步
commit 可以减少请求线程占用，但 metadata-pending slot 仍只能计入 pending，不能在 ACK
前暴露给 allocator。

`evict_pages` 会执行 plock/running/candidate-group 保护并破坏性撤销 provider，
不是普通只读“审批”。以下不受 strict/non-strict 开关放宽：

1. queue/admission 超时前不访问破坏性 meta API；
2. copy 前建立完整 transaction journal，copy/fence 失败时按最终 L1
   residency 恢复 desired state；
3. deepest-tier 物理 drop 始终要求 Redis running/plock/candidate-group 授权
   ACK，不允许在 non-strict 模式下删除未授权的最后副本；
4. running timeout 仍先 drain/fence，再依据实际 canonical residency 决定
   absent/present；
5. 只有完整 L1 page 可 ensure-present，绝不以 lower-tier bytes 代替 remote
   provider 可服务性校验。

PD 拓扑不天然意味着 provider 冗余。prefill 首次 publish 后通常仍是该 page 的唯一完整
provider；decode 的订阅只是通知路由，不产生 `cprov`。只有 decode 完成整页 upload、通过
schema/location 校验并 publish 后，Redis candidate group 才证明第二套可服务副本存在。TP
不一致时“第二台机器在线”也不够：一个 candidate group 可能由多个 layout/provider 共同覆盖，
必须逐 layout 保持完整。

当参数 `recomputable=false` 时，REQUEST 与 WATERMARK 使用相同的
副本保障规则：

1. admission 后对完整 LRU 做 `validate_only + require_alternate_provider`，只筛选撤销本 endpoint
   后仍保留完整 candidate group 的 page；只统计 ServiceRegistry 当前存活的 MM，已不在
   all-index 的孤儿 `cprov/plids` 会在同一 Lua 原子区间清理；这个阶段不撤销正常 provider，
   也不把全部 LRU 标成 in-flight；
2. lower copy/fence 后，strict ensure-absent 在同一个 Lua 原子区间再次执行
   `require_alternate_provider` 并提交 SREM，关闭 validate/copy 期间替代 provider 消失的 TOCTOU；
3. L2/L3 中已有 bytes 只允许省略物理 copy，不能绕过两次 provider 校验；lower-tier page 仍不是
   remote provider；
4. watermark 的 eligible 少于目标时提交可用的 partial batch；eligible 为零是成功 no-op，
   并进入 no-progress backoff，不能作为异常每个 tick 抢 lane/刷日志。

参数允许重算时，watermark 跳过 validate-only 全 LRU 扫描，但仍在 copy/fence 后 strict
ensure-absent，并受 active session/plock 保护；idle unique page 可被回收。这样完整模型可重算的
LLM/PD 场景不为非必要的副本冗余牺牲容量。全局 watermark 默认关闭；重算能力必须由图定义显式开启。

## 6. UPLOAD

### 6.1 PRELOAD 与 DEMAND single-flight

`UploadPresenceRegistry` 不创建 worker，只维护 logical presence：

```text
PageKey = (name, page_id, destination tier, layout id, schema epoch)
```

PRELOAD 和 DEMAND 对同一 PageKey join 同一 physical future；DEMAND 可提升尚未执行的
PRELOAD。多页交叉请求只立即 submit 自己 owner 的 page，再等待 joined page，避免
`[A,B]` 与 `[B,A]` 各持一个 owner 后互等。

MemoryManager 的 PRELOAD 派发有两层背压：有界公开 queue，以及在 dequeue 前取得的有界
executor permit；不能把公开 queue 偷偷搬入 `ThreadPoolExecutor` 的无界内部队列。
PRELOAD 另受 admission quota 限制，默认至少为 DEMAND 保留一个总 semaphore permit，保证
请求能够进入 presence、join 同一 flight 并完成 priority donation。

终态是 typed outcome：

- `READY`
- `KNOWN_MISS`
- `FAILED_SAFE`
- `UNKNOWN_QUARANTINED`
- `STALE_SCHEMA`

outcome 必须在 commit、rollback 或 quarantine 完成后才发布。waiter 被唤醒后仍执行一次
all-pages barrier；不能把 Event 被 set 当成 residency 证明。

### 6.2 Source order 与 final validator

upload source 顺序为：稳定完整 L2 → L3 → remote。L2/L3 正在 loading/offloading 是
transient，不是 known miss。

最终 validator 在 COW 之前一次性检查整个 matched prefix：

- schema epoch/group layout；
- page map 与 SlotRef；
- request compute ref；
- loading/offloading 为空；
- required physical locations 完整。

全批预检成功才补 request refs；任一 page 失败不留半批 lease。写路径的 private COW slot
允许 `page_id=None`，必须使用独立 row expectation，不能套 canonical validator。

### 6.3 CUDA stream 可见性

私有 upload/offload/copy stream 在读取 source 或写 destination 前，必须等待这些 tensor 所在
device 的 PyTorch current stream。只在 copy 后调用 `copy_stream.synchronize()` 不足以建立
producer→copy 顺序：producer 尚未完成时，copy stream 可以先读取旧 bytes。

batched memcpy、vectorized copy 和 layout transfer 在 enqueue 前记录 current-stream event，
由目标 copy stream `wait_event`；自定义 kernel 的临时 device pointer table 同时
`record_stream`，防止 Python wrapper 返回后其 allocation 在 kernel 消费前被复用。metadata
commit 仍只发生在所有参与 copy stream fence 成功之后。

## 7. REMOTE_COPY_TO

### 7.1 两阶段 admission

provider 侧协议：

```text
phase 1: name + page ids + schema + semantic data keys
  → queue in {name}:remote
  → worker admission
  → resolve current L1 slot/tensors
  → install source uploading lease

phase 2: attach requester addresses
  → validate exact page/component/layout token
  → synchronous copy
  → release provider lease after completion
```

queued `REMOTE_COPY_TO` closure 不得捕获 provider slot、tensor、raw pointer 或 I/O
marker。真正执行时重新取 slot，防止 queue 中的物理地址发生 ABA。phase-2 page 集和
component 集必须与 phase-1 token 精确相等；空、缺失、重复、额外项都在 DMA 前拒绝。

requester 的 L1 target 和 staging 是已经 admission 的 UPLOAD 事务资源，不属于 provider
queued intent。它们受固定容量和 timeout 背压。

### 7.2 Exact fast path

只有 source/target group layout 完全同序、无 replica、全部 component/locations resident、
物理 codec 与 nbytes 相同时，才允许 provider L1 直接写 requester final L1。

remote cache fill 永远覆盖完整 page；业务 `sub_names_list` 只过滤最终返回 view，不能
把只拉 hash/embedding 的结果发布成完整 page。

### 7.3 TP mismatch：sub component 与大块内部都要 permute

注册 rank、设备号和 PagedMemory list 顺序都不是 tensor identity。TP 变换使用：

```text
LogicalAtomV1 = (sub_labels, slice_labels)
```

处理分两层：

1. **sub component 路由**：由 `sub_names_list` 的笛卡尔组合选择整块 tensor，例如
   `('k_buffer','17')`、`('v_buffer','17')`；source/target 注册顺序可不同；
2. **块内 permutation**：在选中的大块 `[T,*mid,*slice,*post]` 内，按 semantic
   slice/head labels gather 到 `UNIVERSAL_V1`，再 scatter 到目标 TP layout。

因此支持：

- TP1 → TPN fan-out/scatter；
- TPN → TP1 gather；
- 同 TP 不同 head/sub 注册顺序 permutation；
- 等价 coverage 的 PD replica 选择和 target fan-out；
- `T>1`、`mid>1`、`post>1` 的大块。

coverage gap 或非 replica 的 partial overlap 直接失败。一个 page 可包含不同 dtype/shape
字段；runtime 按 codec 分组，但所有 group 共用一个 page transaction，全部成功后一次 commit。

permutation placement 以每个 codec group 的最大 semantic atom coverage 决定，而不是以
TP 数或 registration rank 猜测：

| 条件 | placement |
|---|---|
| source/target 物理与 semantic layout 完全一致 | `DIRECT` |
| `source_max_atoms > target_max_atoms`，且所有选中 source endpoint 位于同一已知 peer | `SENDER` |
| target 较大、coverage 相等但需重排、source 跨多个 peer、peer 未知 | `RECEIVER` |

一个 page 有多个 dtype/shape codec group 时，只有所有需要 sender permutation 的 group 都能
落在同一个 source peer，才启用 sender path；否则整 page 回退 receiver，避免拆成多个 peer
后失去全页原子性。placement decision、source/target semantic shard 和 provider physical key
共同写入 versioned phase-1 token，phase 2 必须逐字段复验，tamper 或 schema/rank 漂移都在
DMA 前 fail closed。

sender path 在 provider remote lane admission 后才解析/pin L1 source，并从 provider 固定
staging arena 取得 workspace，把 source 大块转换为 target-native shard，再直接 DMA 到
requester final L1。receiver path 则先把 source-native shard 写入 requester fixed staging，
再在 requester gather/scatter/permutation。二者都遵守“queued provider intent 不含
slot/tensor/raw pointer/staging lease”；只有 worker admission 后才取得物理资源。

### 7.4 固定 staging buffer

`RemoteStagingBufferPool` 在 MemoryManager 启动时按可见 GPU 预分配固定 arena，并一次
注册给 transfer engine。hot path 只取得连续 chunk view，不再临时 `torch.empty`。

```text
RESERVED
  → RDMA_INFLIGHT
  → RDMA_DONE
  → CUDA_INFLIGHT
  → RELEASED
  └──────────────→ QUARANTINED
```

lease 携带 chunk generation 防 ABA。receiver placement 下，provider native shard 先写
requester source staging segment，requester 在固定 arena 中 gather/scatter/permutation 到
final L1；sender placement 下，provider 在自己的固定 arena 中先生成 target-native segment，
再写 requester final L1。两条路径都记录并等待对应 device/transport fence 后才 commit。
prelaunch 失败可 rollback；RDMA/CUDA completion 未知时相关 chunk 永久隔离到进程 teardown。

任意 blocking 多页 upload（不只 preload notification）都可能一次包含上百个 page，
但固定 arena 不允许把它们全部先 bind staging 再开始 DMA。receiver-side reshard 每页
在 commit 前同时保留 native wire image 和 canonical image；sender-side 的 canonical 与
target-native output 也受同一完整页
footprint 上界限制。因此统一 UPLOAD admission 按实际 complete L1 page 的物理字节数和
staging chunk 粒度计算保守 owner wave：

```text
chunks_per_page = ceil(2 * complete_L1_page_bytes / staging_chunk_bytes)
wave_pages      = max(1, staging_chunk_count // chunks_per_page)
```

可用 `OMNI_FLOW_REMOTE_STAGING_MAX_PAGES_PER_WAVE` 只向下限制 wave。每个 owner wave
有独立的 `TransferTask`、future、内部 req-id、typed presence 和 slot journal；所有 wave
先 submit/bind 再等待，避免交叉 owner/join 环，单 worker upload lane 则保证前一 wave
完成 fence/commit 并释放 staging 后才执行下一 wave。原调用最终仍只通过一次全 page
residency/schema barrier。preload dispatcher 还会在进入统一 admission 前按同一容量顺序拆分
通知，使单 wave 失败不会吞掉后续 page，并让并发 DEMAND 在每个边界重新 join/复验。
无 staging pool 保持单批兼容；non-blocking 保持单次 try-once。首个 reservation 可按配置
timeout 等待无关的在先 wave；同一 descriptor batch 已持有任一 staging lease 后，
后续 reservation 一律 `timeout=0` try-once。因为先前 lease 只会在该 planning loop
之后的 DMA/fence callback 释放，继续等待只会形成 `N × staging_timeout`
的自等待，不可能产生容量进展。

### 7.5 Schema、plan 与 placement cache

MetaManager 继续缓存 immutable `(param_name, layout_id)` layout。一次 remote batch 内，
MemoryManager 还会按 provider layout set 复用 compatibility、source endpoint/rank 与 receiver
endpoint snapshot，避免对每个 page 重建同一 schema 视图。

runtime 的 per-codec plan、整页 plan-set 和 placement 各使用一个 process-local、有界
LRU（当前 `maxsize=256`）。cache key 不是展开后的 `RemoteReshardPlanV1`：ordered
source/target `ShardDescriptorV1.to_wire()` 先 canonical JSON 编码，再生成固定 32-byte
SHA-256 schema fingerprint；placement key 额外包含 endpoint→peer tuple。这样 warm hit 不再
递归 hash Cartesian atoms、gather/scatter 列表或完整 plan。

三个 cache 都按 key single-flight：同一 cold key 只有一个 owner 执行 factory，followers 等待
其 immutable 结果；不同 key 可并行，factory 不在全局 cache lock 内。schema/order、endpoint
或 peer 改变都会形成新 key；`cache_clear` 的 generation 会阻止旧 in-flight 结果回填已清空的
cache。key 不含 page、slot、tensor 或 raw pointer，phase 2 仍在 worker admission 后解析物理
资源并逐字段复验。cache 只是易失的进程内 CPU 优化，不是 Redis/durable correctness state，
factory 异常不会缓存。

## 8. Chunk-wise KV publish

### 8.1 唯一生产模式

`RequestCache.finish_forward` 只在 extend/prefill forward 完成后调用：

1. 计算本轮 `[prefix_len, prefix_len + extend_len)` 新完成的整页区间；
2. 只取 `floor(end / page_size)` 之前的完整 page；
3. 以 `(rid, page_begin, page_end)` 幂等；
4. CP 下按同一下标成对过滤 `(page_id, slot)`；
5. 投递后台 `kv-chunk-publish-worker`；
6. worker 发布完整 layout，`retain_session_mapping=False`；
7. 请求 slot 回收前 `wait_kv_chunk_publish` 必须完成，避免旧 task 读到复用后的 slot。

不满一页的尾部不能提前暴露。它由 backend 的 residual flush 在稳定边界发布。

### 8.2 Provider 与 session 两条轨道

从旧 layer-wise 设计保留的关键原则是“两条轨道”，不是 partial provider：

| 轨道 | 权威写入者 | 语义 |
|---|---|---|
| provider cprov | 完整 page publish | 哪个 MM 可提供完整 immutable page |
| session page chain | backend `_KVBookkeeper` | token 位置对应的有序 page_id 链 |

chunk worker 仍只在 post-forward 提前注册完整 provider 并触发 preload，不写 session chain；
backend publish 仍是 session chain 的唯一权威写入者。Redis Set 使重复 cprov 发布幂等。
这个 early-provider worker 及其按 forward-chunk 的 task 没有被 backend final batch 合并或删除。

backend 轨道按 role 分流：decode 保留 `drain_full_pages` 的逐页低延迟发布，使 consumer 能尽早
preload；prefill callback 不再逐页 drain，并将对外 frame 缓冲到 scheduler drain/finalizer。
finalizer 先在本地构造连续 page-id/slot chain，以一次 acknowledged multi-page
`publish_global_params` 提交剩余 KV；再以一次连续 append 提交 history；两者都完成后才允许
prefill handoff。sampled handoff token 被隔离为 history-only pending tail，KV batch 只覆盖已经
真实 forward 的 input hash。

顺序固定为 `KV metadata ACK → history append → handoff`。任一调用失败都不推进本地 cursor；
如果 KV 已提交而 history append 失败，外部状态可能已经部分提交，request 与 capacity lease
必须 poison，禁止从同一个 bookkeeper 重试。这里的“一批”是一 request final publish，不代表
不同 request 的 payload 被合成同一 DMA 或 Redis transaction。

### 8.3 TP/CP/同机多角色

- TP：每个 rank 发布自己的完整 layout；candidate group 定义完整 shard 集；
- CP：用相同下标过滤 page 和 slot，不允许非连续 CP 子集写 session chain；
- 同机多角色：subscriber identity 是 `(MM ip, MM port, role)`；只有三者都等于
  publisher 才排除，避免共享 MM 的 prefill/decode 互相漏通知；
- 空 session 不注册 subscriber。

兼容开关：

```bash
OMNI_FLOW_ENABLE_CHUNKWISE_KV_PUBLISH=1
```

旧 `OMNI_FLOW_ENABLE_LAYERWISE_KV_PUBLISH` 仅作为 enable 开关 fallback；
`OMNI_FLOW_KV_PUBLISH_MODE` 无论配置什么都不会恢复 layer 模式。

### 8.4 Cold duplicate 收口与 capacity admission

`capacity_admission.py` 提供 keyed FIFO controller 和 `PageAdmissionLease`。SGLang backend
把 token/hash 语义转换为 content page IDs 与 physical demand，并决定 strict publish
完成与 framework release 的终态时机。该 controller 仍是每个 backend
process-local，不是跨 actor 的全局容量服务。

LLM/LongCat 已删除 compute-side `PageFillRegistry`。不同 session 的 cold duplicate
不再等待 owner 完成 decode，而是各自完成 authoritative global-prefix match、
容量准入、private-slot 分配和 engine dispatch。这使它们能进入 SGLang dynamic
batch，避免页对齐 prompt 的 private tail/COW 把 TTFT 串行化。代价是同一 cold
content chain 可能被重复计算、重复占用 request-private permits，并执行幂等
metadata publish。

正确性在 MM 边界收口：cold miss 在 admission 中按 private physical pages 计费；
并发 writer 发布相同 immutable content page ID 时，L1 canonical publish 在锁内保留
唯一 `page_id -> slot` 映射，后到 private slot 不覆盖 canonical mapping，并在该
request 释放 compute ref 后回收。已存在页的 L2/L3/remote upload 仍由
`upload_presence.py` 的 `UploadPresenceRegistry` 做 typed per-page single-flight；它去重的是
物理搬运，不是 cold engine compute。

容量 admission 按“shared canonical content key + request-private/COW page”计账：

- canonical key 的首个 active ref 收取一个 permit，后续 active ref 只增加 refcount；即使 Redis
  `cprov` 命中但本节点 L1 miss，首次本地 materialization 仍必须收费，不能把 global hit 当成
  local free slot；
- writable suffix、非对齐 prefix-tail COW 与 aligned force-copy COW 按 request 收取 private
  permit；COW 的 canonical source 同时保留 shared charge；没有稳定 canonical identity 时
  fail-safe 计为 private；
- FIFO head 在锁内重新计算当前 missing shared keys，并一次取得完整 reservation，不能逐 permit
  部分占有；超过 budget 的单 request 只在 controller 完全 idle 时独占整个 budget；
- same-rid rollover 转移 opaque reservation，增长只补 delta；ref/permit 持有到 framework/MM
  release barrier 后才释放。

如果持有 capacity 的 generate lease 进入不可恢复或 completion-unknown 状态，其 slot/ref 保持
quarantine，整个 backend admission controller 同时进入 poison：当前 waiter 被唤醒，后续 waiter
立即得到 restart-required `KVPageAdmissionPoisonedError`，避免永久 FIFO head-of-line wait。
已有 in-flight request 可以 drain；恢复方式是重启 actor。普通 pre-admission 失败不应 poison。
这套 keyed accounting 与 MemoryManager 的 upload presence/canonical publish 配合，
使同一 canonical key 最终收敛到本地一份 canonical slot；cold compute 本身
不再合并。

### 8.5 LLM、Diffusion 与 Preprocess 的公共接口边界

公共层包含四组 MM-facing 小合同，外加一类 process-local 并发原语；它们不解释或决定 token、
hash seam、CFG 或模型字段策略，字段声明只作为待校验数据传入：

```text
page allocation / readiness
  allocate_page_intent(name, intent, req/session) -> PageSlotAssignment
  wait_pages_ready_strict(name, session, page_ids) -> PagesReadyResult

history control / typed plan
  match_session_prefix_strict(...) -> Mapping wire result
  HistoryPrefixMatch.from_wire(result) -> HistoryPrefixMatch
  get_history_plan_strict(session, range) -> HistorySessionPlan

history data
  get_global_params_strict(...) -> exact values                 # lower-level
  read_history_snapshot(plan, fields, req) -> HistorySnapshot   # compute preferred

persisted row schema
  PersistedHistorySchema.from_cache_info(...) / from_specs(...)
  schema.complete_tensors(values, row_count, defaults) -> complete field mapping
```

facade 位于 `data_flow/memory_manager_client.py`；`match_session_prefix_strict`
保留服务端 wire mapping，调用者必须立即用 `HistoryPrefixMatch.from_wire`
转成 typed value，不得直接按 dictionary truthiness 分支。其下的公共
值对象/原语位于：

| 模块 | 最小合同 |
|---|---|
| `page_allocation.py` | `PageAllocationIntent`、`PageSlotAssignment`、`plan_contiguous_pages` |
| `history_schema.py` | `HistoryFieldSpec`、`PersistedHistorySchema` 及原子 append 的唯一补全规则 |
| `history_snapshot.py` | `HistoryPrefixMatch`、`HistorySessionPlan`、`HistorySnapshot` 及 typed availability/plan/snapshot error |
| `capacity_admission.py` | keyed FIFO `KeyedPageAdmission` 与可 move/release 的 `PageAdmissionLease` |

这里刻意没有做一个“大而全 SGLang base class”。page allocation/history snapshot 是 MM
物理与 wire 合同；capacity admission 是 process-local 并发原语。compute adapter 可以只用
其中需要的部分，不必继承 LLM 的 token bookkeeper、Diffusion 的 CFG 状态或 Preprocess 的
session join 状态。

`PageAllocationIntent` 只有 ordered immutable `read_page_ids`、一个可选
`cow_source_page_id` 和 `private_pages`。client 在同一调用内完成 strict RPC、slot 数量/完整
match 校验和失败 cleanup；返回值分成 `read_slots/cow_slot/private_slots`。因此 LLM 的页对齐
decode seam、非对齐 tail COW 与 Diffusion 的 condition-prefix + independent branch scratch
使用同一物理接口，但它们为何选择 COW、哪些页可复用仍由各 compute adapter 决定。

History 与 KV 不共用 identity。`HistorySessionPlan.param_name` 与生成该 plan 的 pool 强绑定，
`read_history_snapshot` 不允许把 opaque storage ID 换到另一个 pool 读取。
`HistorySessionPlan.storage_page_ids` 是 mutable session 的物理
定位链；LLM/Diffusion 必须先按它读取 hash rows，再在 compute 层派生 immutable KV content
page IDs，禁止把 storage IDs 直接交给 KV matcher。typed plan 同时把 session-global range 转成
direct storage-page 相对 offset，snapshot 对每个 requested field 做 exact row 校验。snapshot
读取显式使用 read-only 页，不触发 `last_page_need_copy`；transport failure 不能伪装成 missing
session，只有 `HistorySessionMissingError` 可以进入“新 session”分支。

对 RequestCache-backed writer，History persisted fields 只有一个选择规则：
`inputs ∪ (outputs - server_outputs)`。这意味着 output-only 的 content hash 必须和输入字段一起
原子持久化，而 `multi_tokens` 之类只返回给调用方的 server output 不得写入 storage group。
LLM、Preprocess 与 LongCat CFG sibling 使用同一个 `PersistedHistorySchema` 完成字段选择、
dtype/shape 校验和缺省值物化，不能各自手写字段 union 或补零规则。Diffusion direct generate
不 append history；它用 `from_specs` 显式声明本地 storage schema，并校验本地 field-map，不能把
`from_specs` 误解为再次从 input/output 集合推导上述 union。

`read_history_snapshot` 是带计划复验的严格读，不宣称 Redis/data-plane 跨 RPC 原子事务：
它在数据读取后用相同 logical range 再取一次 typed plan，并比较 logical range、storage page
chain 和 metadata；append、truncate、换页或 session 消失都会以
`HistorySnapshotChangedError` fail closed。运行期 session lease 仍是阻止同页并发覆盖的前置
条件；未来若允许同一 storage page 在 plan identity 不变时原地改写，需要在 metadata 中加入
revision token 或提供单 RPC revision-validated read，不能仅依赖这次 optimistic validation。

三个 adapter 的职责固定为：

- Preprocess：执行 history match/truncate/append 和模型 metadata hook；missing session 可作为新
  session，transport/malformed plan 必须 fail closed；
- LLM：生成 token/hash/content page chain，决定 global prefix match、seam/COW、publish 与
  `KV ACK → history append → handoff`；
- Diffusion：读取上游 condition history/KV，连续 row 可用相同 COW planner；N-branch 保持
  canonical prefix read-only，每个 branch 只拿独立 private scratch，不发布 scratch。branch
  当前必须使用 parent session；跨 session branch 在具备逐 branch lifecycle lease 前直接拒绝。
  `_build_slot_plan` 的公共入口按所有同时存活 row/branch 的 physical page footprint 做 aggregate
  hard-cap，覆盖 kv-only、CFG=1/2、prefix reuse 与 N-branch；等于容量允许，超限在任何 MM
  分配前 fail closed。

旧 dictionary/`None` 风格 client API 仅保留兼容。上述生产 adapter 的 strict history read、
page allocation 与 readiness 路径不做 `hasattr` 或 silent fallback；这些 strict facade 保持
transport、remote、protocol、session-missing 与 page-not-ready 的不同 typed 终态。其它仍使用
legacy envelope 的调用在 §8.6 单独列出。keyed capacity 当前只有 LLM 需要
compute-level 预算；
Diffusion 的 immutable prefix 已由上游产生，其 branch scratch 仍由同一个 MM page intent
权威分配。未来其它 backend 可以复用 intent/snapshot，而无需继承 SGLang 私有状态机。

### 8.6 History/KV 公共接口目录与迁移对应

本节是 `history_info` 与 `kv_cache` compute adapter 的接口索引。它描述当前公开调用、旧接口
对应、identity 与 ownership 边界；模型如何产生 token/hash、何时 COW、CFG/N-branch 如何
分行仍属于 compute 层，不进入这些数据层值对象。

#### 8.6.1 四条调用链

```text
history write
  model values
    -> PersistedHistorySchema.complete_tensors(...)
    -> append_to_global_parameters(...)                 # 既有 RPC，签名/wire 不变
    -> session lock / residual-page COW / metadata ACK
    -> subscriber notify / True

history read
  optional Preprocess availability/control:
    match_session_prefix_strict(...) -> HistoryPrefixMatch.from_wire(...) -> match
  all consumers:
    get_history_plan_strict(...) -> HistorySessionPlan
    -> Preprocess only: match.require_covers(plan)
    -> read_history_snapshot(plan, fields, req_id)
    -> strict data read -> exact rows -> re-read plan -> require_unchanged
    -> compute adapter reads hash rows -> derives immutable KV content page IDs

KV slot allocation
  compute policy
    -> PageAllocationIntent
    -> allocate_page_intent(...)                        # strict existing-MM wire
    -> PageSlotAssignment(read_slots, cow_slot, private_slots)
    -> engine access -> release_tmp_cache(req/session)

LLM process-local capacity and cold convergence
  PageAdmissionDemand -> physical hard-cap -> PageAdmissionLease.reserve_to(...)
    -> MM allocation -> scheduler/MM release barrier -> lease.release()
  concurrent cold duplicates -> independent private slots / engine dispatch
    -> canonical content publish dedup -> late private-slot cleanup
```

前两条 history 调用链与 KV allocation 是 MM-facing 合同；`PageAdmissionLease`
只是 LLM backend 进程内的容量所有权，不是 MM RPC，也不拥有实际 slot、tensor
或 compute ref。Cold duplicate 的正确性由 private allocation 与 MM canonical publish 收口。

#### 8.6.2 Identity 与 ownership

| 值 | 含义 | 谁创建/释放 | 禁止的混用 |
|---|---|---|---|
| `session_id` | mutable history/session chain 的逻辑 owner | control/compute lifecycle；session terminal 时释放 | 不能当 page、slot 或 admission token |
| history `storage_page_id` | `HistoryPrefixMatch.matched_page_ids`、`HistorySessionPlan.storage_page_ids` 中的 opaque mutable storage locator | MM/metadata 管理；snapshot 只借用 | 不能直接传给 KV prefix matcher |
| KV content `page_id` | compute 从有序 hash rows 派生的 immutable chained content identity | compute 生成，MM 发布 provider；session mapping 由调用方显式选择，当前 LLM 不保留 | 不能当本地 slot 或 history locator |
| local `slot` | 当前 MM/level 上的物理页索引 | MM allocator；由 req/session ref 生命周期保护 | 不能跨 MM、layout 或重启复用为逻辑 ID |
| `req_id` | 一次 MM 临时 compute-ref/cleanup owner | compute 创建；`release_tmp_cache` 收口 | 不是 session identity |
| `PageAdmissionReservation` | 某一 `KeyedPageAdmission` 内的 opaque permit token | controller 创建；lease 原对象释放/转移 | 不是 MM ref/slot；不可复制或跨 controller 释放 |

因此完整 history→KV 转换必须是：

```text
storage_page_ids -> strict history hash-row read -> compute gen_page_ids -> KV content page_ids
```

任何 `storage_page_ids -> KV matcher` 的直接连接都是 identity bug。

#### 8.6.3 MM-facing facade 与旧接口对应

生产 adapter 使用的 facade 形状如下；省略的参数仍以当前 Python 签名为准，所有 strict sibling
都复用既有 server method/wire，不要求服务端协议升级：

```python
match_session_prefix_strict(
    param_name, session_id, query_page_ids,
    truncate_mismatch=False, truncate_len=None,
    check_candidate_groups=True,
) -> Mapping

get_history_plan_strict(
    session_id, start_len=0, end_len=-1,
    param_name="history_info", *, timeout=None,
) -> HistorySessionPlan

get_global_params_strict(
    name, req_id, sub_names_list=None, session_id=None, page_ids=None,
    last_page_need_copy=True, start_len=None, end_len=None,
    tensor_buffer=None, tolist=False, *, blocking=True, timeout=None,
) -> values

read_history_snapshot(
    plan, fields, *, req_id, tolist=False, tensor_buffer=None, timeout=None,
) -> HistorySnapshot

wait_pages_ready_strict(
    name, session_id, page_ids, timeout=10.0,
) -> PagesReadyResult

allocate_pages_strict(
    name, page_ids, alloc_num, *, req_id, session_id=None,
    copy_last_page=False, blocking=False, timeout=None,
) -> PageAllocationResult

allocate_page_intent(
    name, intent, *, req_id, session_id=None,
    blocking=False, timeout=None,
) -> PageSlotAssignment

append_to_global_parameters(
    param_name, session_id, req_id, update_tensor_dict,
    start_idx=None, session_metadata=None,
) -> True
```

| 当前调用 | 返回/完成合同 | 旧接口或旧内联逻辑 | 兼容与收紧点 |
|---|---|---|---|
| `match_session_prefix_strict(...)` + `HistoryPrefixMatch.from_wire` | typed availability/control；`require_covers(plan)` 要求完整 provider prefix | `match_session_prefix(...) -> dict/None` 后按 truthiness 分支 | wire/参数不变；transport/remote/protocol 不再伪装成 missing；truncate 仍须显式选择 |
| `get_history_plan_strict(session, range, param_name)` | `HistorySessionPlan`，绑定 pool、logical range、storage IDs、relative offsets 与 metadata | `get_history_page_plan(...) -> dict` | wire 不变；bool/float/string/page-count/range/offset 矛盾全部 fail closed；只有 `HistorySessionMissingError` 表示权威不存在 |
| `get_global_params_strict(...)` | strict values 或 typed RPC/protocol error；预分配 buffer 要求 exact fields/rows | `get_global_params(...)` 吞错误为 `None/{}/[]` | data RPC 开始后的失败会 best-effort `release_tmp_cache`；transport deadline 只比 server deadline 多固定 grace |
| `read_history_snapshot(plan, fields, req_id, ...)` | `HistorySnapshot`；storage-relative read、exact rows、plan→data→plan 复验 | adapter 自己拿 plan page IDs 调 `get_global_params` 并手工切片/验长 | preferred compute facade；成功 read 的 refs 仍由 request lifecycle 释放，复验失败由 client best-effort cleanup |
| `wait_pages_ready_strict(name, session, page_ids, timeout)` | `PagesReadyResult(ready, timed_out, missing)`；`all_ready/blocked` 明确 | `wait_kv_pages_ready(...) -> dict/None` | 使用同一 wire；missing 由 client 补出，server timeout 不再被默认 5 秒 transport timeout 提前截断 |
| `allocate_pages_strict(name, page_ids, alloc_num, ..., copy_last_page)` | `PageAllocationResult(matched, new)` | `alloc_global_params_by_page_ids(...) -> (matched,new)/None` | 使用同一 wire；RPC/shape/count 错误 typed fail closed，失败按 req/session best-effort cleanup；blocking 显式 `timeout=T` 是 server operation budget，transport 自动加 60 秒 fence/rollback grace |
| `allocate_page_intent(name, intent, req/session, ...)` | `PageSlotAssignment` | LLM/Diffusion 分别手工拆 `matched/new` | strict allocation 后调用 `intent.bind`；semantic bind 失败也 cleanup；`blocking=True` 同路 join UploadPresence/residency |
| `match_global_page_prefix(param_name, query_page_ids)` | raw content-prefix mapping | 同名既有接口 | 仍是 legacy raw-dict facade；当前 LLM 仅以 `.get`/`int` 消费，缺少 typed wire validator，且不保留 typed transport taxonomy |
| `publish_global_params(...)` | 明确 ACK，提交 KV provider 与可选 session mapping | 同名既有接口 | wire 不变；当前 LLM 使用 `retain_session_mapping=False`；不是 typed-strict sibling；成功不等于 history 已 append |
| `append_to_global_parameters(param_name, session_id, req_id, tensors, start_idx, session_metadata)` | 明确 `True` ACK | 同名既有 client/server 接口 | **签名、method 和 payload 未变**；caller 先做 schema completion，服务端 metadata ACK 后才 notify/返回；当前仍用 legacy error envelope，非 `*_strict` taxonomy |
| `release_tmp_cache(req_id, session_id)` | 明确 release ACK | 同名既有接口 | 释放 MM compute refs，不释放或伪造 admission permit；仍是 legacy error envelope |

legacy dictionary/`None` facade 仍保留给旧调用方，但 LLM、Diffusion 和 Preprocess 的上述新生产
路径不做 `hasattr`/silent fallback。完整合法的旧 tensor mapping 可以继续 append；依赖缺字段、
`None`、short match 或 malformed success response 的调用会更早失败，这是有意的兼容性收紧。

仍未 typed 化的边界要单独识别：`match_global_page_prefix` 仍返回 raw mapping；
`append_to_global_parameters`、`publish_global_params`、`release_tmp_cache` 要求 ACK，但 transport/
remote failure 仍经 legacy envelope 折叠。不能把 strict history read/allocation/readiness 的错误分类
泛化到所有 MemoryManagerClient 方法。

#### 8.6.4 值对象合同

| 模块 | 构造/操作 | 结果 |
|---|---|---|
| `history_schema.py` | `PersistedHistorySchema.from_cache_info(...)` / `from_specs(...)`；`complete_tensors(values, row_count, defaults=...)` | frozen ordered schema；完整 tensor mapping |
| `history_snapshot.py` | `HistoryPrefixMatch.from_wire(raw)`；`require_covers(plan)` | typed availability；完整 provider coverage 或 typed failure |
| `history_snapshot.py` | `HistorySessionPlan.from_wire(session, raw, param_name=...)`；`require_end(...)`；`require_unchanged(current)`；`snapshot(fields, raw_values)` | typed plan / exact `HistorySnapshot` |
| `page_allocation.py` | `plan_contiguous_pages(...)` 或 `PageAllocationIntent(...)`；`intent.bind(matched, new)` | `PageSlotAssignment` |
| `capacity_admission.py` | `PageAdmissionDemand(...)`；`await lease.reserve_to(demand)`；`move/transfer_to/release/poison` | process-local permit ownership |

`PersistedHistorySchema`：

- `from_cache_info(...)` 按 input 声明顺序，再追加 non-server output，冻结
  `inputs ∪ (outputs - server_outputs)`；output-only hash 因此不会遗漏；
- `from_specs(...)` 用于已有完整 storage descriptor 的 consumer/registrar，不推导字段 union；它只
  校验本地 schema/field-map，当前不能单凭 reuse metadata 证明另一 actor 的 dtype/post-shape/page
  layout 等价，跨角色兼容仍需共同配置与 contract test；
- `complete_tensors(values, row_count, defaults)` 拒绝未知/server-only 字段、错误 dtype/shape/row；
  缺字段按声明 default 或零物化，不能把 `None` 发送给 atomic storage group；
- `post_shape=(1,)` 为兼容既有 producer 接受 `(N,)` 与 `(N,1)`，其它 shape 必须精确。

`HistoryPrefixMatch` / `HistorySessionPlan` / `HistorySnapshot`：

- Match 只证明 session/provider prefix availability，不是 data read plan；
- Plan 把 session-global `[start,end)` 转成选中 storage page slice 的相对
  `[start_in_page, storage_end_len)`，并绑定 `param_name`；
- Snapshot 只暴露 exact logical rows/metadata，不暴露可被误当 KV identity 的 page IDs；
- snapshot 是 optimistic revalidation，不是 Redis 与 data-plane 的单 RPC 原子快照。当前 running
  session lease 是避免原地覆盖的前置；未来若允许相同 plan identity 原地改写，需要 revision token。

`PageAllocationIntent` / `PageSlotAssignment`：

```text
intent.read_page_ids                 <-> legacy paged_hash_ids 的 immutable 前段
intent.cow_source_page_id            <-> query 末页 + last_page_need_copy=True
intent.private_pages                 <-> alloc_num
assignment.read_slots                <-> matched immutable slots
assignment.cow_slot                  <-> matched 末页的 private writable copy
assignment.private_slots             <-> fresh new slots
```

`bind()` 要求 immutable query 全命中、matched 不多不少、private slots 数量精确。它不会把 short
match 的后缀误解释为 scratch。`position_slots` 只适合一条 contiguous logical row；Diffusion
independent branch 必须分别使用 `read_slots` 与 `private_slots`。Intent IDs 是 immutable KV
content IDs，Assignment 中的值才是物理 slots。当前 LLM decode 以
`blocking=True` 调用 `allocate_page_intent`；该 allocation 在同一路径中 join
`UploadPresenceRegistry` 并确认请求 layout 的本地 residency，因此不再先单独调用
`wait_pages_ready_strict`。通用 strict readiness facade 仍保留给显式 readiness 查询、其他调用者与兼容路径；
`blocking=False` 的 allocation 不能被扩大解读为已完成 remote/provider residency join。

`PageAdmissionDemand` / `PageAdmissionLease`：

- demand 的去重 content IDs 是 shared keys；suffix、scratch 与 COW 是 private pages；COW source
  仍保留 shared charge；`intent.total_pages` 因而不能直接替代 COW physical demand；
- backend 在 admission/MM 之前另做 `demand.total_pages <= physical page_count` hard-cap；active
  budget 较小导致的 oversized request 只能在 controller idle 时 exclusive，不能突破物理容量；
- `reserve_to` 单调增长，只取 delta；same-rid rollover 用 `move/transfer_to` 搬动完全相同的 opaque
  reservation 对象；
- scheduler terminal 与 MM/framework ref release 都完成后才 `release`；moved/released stale cleanup
  幂等；completion/ownership 不可证明时 `poison` 保留 quarantine，并使当前/后续 waiter fail-fast；
- 这只是每个 LLM backend process-local 的 permit accounting。它不替代
  `allocate_page_intent`，也不是跨 actor 的 authoritative MM capacity service。

Cold duplicate 收口：

- global match 仍是每个 request 的 authoritative snapshot；已命中 content IDs 进入
  shared admission keys，当时未命中的页按 request-private footprint 计费；
- 不同 session 的 cold duplicate 可同时进入 engine，各自的 private slot 在 request
  release barrier 前不会被回收；
- 相同 content ID 的多个 writer 由 L1 canonical publish 保留唯一 mapping，后到
  private slot 保持 unbound 并随 compute ref 回收；
- `UploadPresenceRegistry` 仍对已存在页的 lower-tier/remote upload 做 typed
  single-flight，不参与 cold forward 去重。

#### 8.6.5 Adapter 使用矩阵

`D` 表示直接使用，`I` 表示经继承/宿主间接使用，`—` 表示不使用。

| Adapter | Schema | HistoryPrefixMatch | Plan/Snapshot | Intent/Assignment | AdmissionLease | 保留在 compute 层的策略 |
|---|---:|---:|---:|---:|---:|---|
| `PreprocessMixin` | I：宿主注入；D：writer/join completion | D | D | — | — | tokenize、join/truncate/new-session、metadata 与模型 aux-input |
| LLM `SglangBackend` | D：`from_cache_info` | I | D | D | D | token/hash chain、decode seam/COW、bookkeeper、publish/handoff |
| `DiffusionSglangBackend` | D：`from_specs` 本地声明/map 校验；direct generate 不 append | I：仅继承 preprocess entry | D | D | —：仅 per-request aggregate hard-cap | condition reuse、CFG/N-branch、scratch 与 quarantine |
| LongCat `SglangBackendNext` | D+I：父 schema + sibling completion | I | I：复用父 strict snapshot | I：父 helper | D+I：父 lifecycle + 子类 additional demand/active check | assistant suffix、CFG sibling、scheduler group/rollback/terminal |

不要因为两个 compute 文件都叫 `SglangBackend` 就推断它们共享 admission 状态：LLM/LongCat 使用
`PageAdmissionLease`；Diffusion 使用 typed history/page intent 和 aggregate
hard-cap，但当前没有 keyed FIFO lease；Preprocess 完全不做 KV slot allocation。

#### 8.6.6 Append、完成顺序与原子性

`append_to_global_parameters` 的公开 client 签名和 server wire 保持兼容。client 把共享池内 tensor
编码为 buffer/offset `AllocationInfo`，其它 tensor 以内联 value 编码；服务端要求同一 append 中
所有字段有相同第一维长度，在 session lock 内完成页链解析、残页 COW、写入与 metadata publish。
缺省 tensor 若不在 shared pool 会通过 `tolist()` inline，因此大维度 model default 必须关注 RPC
payload，不能把 schema completion 当作零成本操作。

当前成功边界为：

```text
complete schema tensors
  -> append data under session lock
  -> publish session/page metadata ACK
  -> schedule subscriber notify from on_meta_published
  -> server True -> client True
```

`start_idx` 是 exact logical mutation offset，可以覆盖/替换 suffix；生产 history writer 必须显式传入，
不能依赖 `None` 被解释成稳定的“自动 tail append”。生产 writer 在 RPC 前提交完整
storage-field group；generic server 本身没有 schema/version，只校验本次传入字段首维相同。成功
ACK 发布一个连续 logical range，但异常路径没有通用 rollback，因此不能把 generic append 称为
原子 mutation。它与 KV publish 也是两个调用，不是跨对象 transaction。LLM finalizer 保持：

```text
strict KV metadata ACK -> history append ACK -> local cursor commit -> handoff
```

如果 KV 已提交而 history append 失败，不能回滚成“二者都没发生”；request/capacity lease 必须
poison/quarantine，禁止从同一 bookkeeper 重试。Prefill finalizer 当前把 residual bookkeeper
history/tail 至多合为一次连续 append；prompt history 仍由 preprocess 路径写入。Decode 保留在线
完整页发布/append 与终态 residual flush。批次变化不改变 append wire，也不把多个 request 合成
一个 transaction。

append 目前没有 strict sibling：transport/remote 失败最终表现为 generic no-ACK `RuntimeError`，
可能属于 completion-unknown，非幂等 append 不得盲重试。non-`True` 也不能反推“什么都没发生”：
本地 mapping 可能已经绑定，Redis metadata 可能已经提交，或者易失 retry 稍后完成 commit+notify。
ACK 覆盖的是 metadata commit 与 notification 入队/调度，不覆盖 subscriber 的实际送达；最终读取
正确性仍由 DEMAND 路径保证。

#### 8.6.7 失败分类、cleanup 与当前非目标

| 终态 | 调用方行为 |
|---|---|
| `HistorySessionMissingError` | 唯一权威的 new-session absence；LLM `only_prefill` 还可因短/incomplete snapshot 进入自身 defer 终态，不能把二者都解释成 missing session |
| `HistoryAvailabilityError` / `HistoryPlanError` | provider coverage 或 plan 非法，fail closed，不默认 truncate |
| `HistorySnapshotError` / `HistorySnapshotChangedError` | short/malformed read 或 plan 变化；best-effort 释放已取得 read refs 后失败 |
| `PageAllocationPlanError` | MM 结果不能满足 intent；按 req/session cleanup 后失败 |
| `MemoryManagerTransportError` / `MemoryManagerRemoteError` / `MemoryManagerProtocolError` | strict facade 保留错误类别，不能映射为 cache miss |
| `PagesReadyResult.blocked` | server 已返回的 timed-out/missing page 集；compute 转为自己的 ready-timeout 终态 |
| append 非 `True` | 当前 legacy facade 抛 generic `RuntimeError`；不表示 authoritative session missing |
| `PageAdmissionPoisonedError` | capacity reuse 已不可证明，停止接新请求并重启 owning LLM actor |

strict allocation/data read 在 RPC 或 semantic bind/validation 失败后按 req/session best-effort cleanup；
成功取得的 refs 则由正常 request/framework barrier 释放。append 的 generic server 路径尚未为
match-or-alloc 后所有 copy/assert/publish 异常建立统一 `try/finally`，因此异常完成时仍可能遗留
append-internal ref；当前 LLM 选择 poison/quarantine，而不是假定普通 cleanup 已证明安全。这是已知
清理缺口，不应被“明确 ACK”表述掩盖。

当前明确非目标：

- history snapshot 不是带 revision 的跨 Redis/data-plane 原子 RPC；
- KV publish 与 history append 不是跨对象原子 transaction；
- `PageAdmissionLease` 不是跨 actor/节点全局服务；
- Diffusion 尚未接 LLM keyed admission；它使用 aggregate physical hard-cap；
- legacy facade 暂不删除，但生产 adapter 不再依赖其 `None`/dictionary 容错。

#### 8.6.8 回归索引

| 合同 | 核心测试 |
|---|---|
| history schema/default/shape | `test_history_schema.py` |
| history plan/snapshot/identity/revalidation | `test_history_snapshot.py`、`test_history_adapter_contract.py` |
| strict MM facade、append ACK、cleanup | `data_flow/test_memory_manager.py` |
| page intent/bind/COW/order | `test_page_allocation.py` |
| cold duplicate 不串行、canonical publish 收口 | `compute_flow/llm/test_sglang_generate_concurrency.py`、`test_writer_device_pd_cross_dev.py` |
| keyed admission/rollover/poison | `test_capacity_admission.py`、`compute_flow/llm/test_sglang_prefix_admission.py` |
| Preprocess match/join/strict append/readback | `compute_flow/preprocess/test_join_mode.py` |
| LLM KV→history ordering/final batch | `compute_flow/llm/test_kv_bookkeeper_residual_batch.py`、`sglang_backend_test.py` |
| Diffusion contiguous/CFG/N-branch/rollback | `compute_flow/diffusion/sglang_backend_test.py` |
| LongCat sibling schema/aggregate lease/rollback | `examples/longcat_next/tests/test_cfg_sibling_lifecycle.py` |

## 9. Metadata、subscriber 与失败恢复

### 9.1 Redis 事实

| Key | 含义 |
|---|---|
| `layout:{param}:{lid}` | immutable LayoutMeta |
| `page:{param}:{pid}:{lid}:cprov` | 完整 provider set |
| `page:{param}:{pid}:lids` | page 的 layout 索引 |
| `sess:{param}:{sid}:pages` | 有序 session page chain |
| `page:{param}:{pid}:sids` | page → session 反向索引 |
| `running:{sid}` | session owner lease |
| `sess:{param}:{sid}:subs` | preload subscriber membership |
| `plock` | provider transfer lease |

不再使用 `pprov/pprovs` 作为生产传输状态。

### 9.2 Publish ACK 与 notify 顺序

正确顺序必须是：

```text
local page bind
  → Redis provider/session commit ACK
  → enqueue subscriber notification
  → subscriber PRELOAD joins UPLOAD presence
```

不能在 meta commit 未确认时 fire-and-forget notify；否则 subscriber 首次拉取会看到 session
或 provider 缺失，而后续 metadata retry 成功时没有第二次通知。失败 publication 会进入
**进程内易失** retry queue（当前最多 3 次）；只有成功 ACK 后才触发对应 notify，retry 成功
也会触发原 completion callback。它不是 durable outbox，进程退出后不保证继续重试。

ACK callback 会保存当时的 subscriber endpoint 快照；10 ms 批处理 flush 使用
`snapshot ∪ current subscribers`，因此 graph lifecycle 先释放 Redis membership 时，晚到的
metadata ACK 仍有通知路由。通知当前是 best-effort hint，没有 transport ACK 或自动重试；
最终 correctness 由 DEMAND upload 保证。

subscriber 由 graph runtime owner 管理。当前 member 编码了 owner id，但 TTL 仍作用于整个
Redis Set；renew 也只追加 endpoint 并续整个 key。因而一个活 owner 可能延长 stale owner，
endpoint 变化也可能遗留旧地址。owner-scoped hash/zset（`expire_at`）及 Lua
replace/purge/read 是后续目标，不能把当前 Set TTL 当作已经具备 per-owner GC。

### 9.3 Node death 与 notification

node watcher 使用 `all - alive` 并带连续 miss grace；确认死亡后：

- 删除该节点 cprov；
- 修复空 plids；
- 扫描并删除该 endpoint 的 subscriber membership；
- 只有完整清理成功才从 all-node index 删除。

preload notification 在独立 executor 中发送，不阻塞 forward/publish 主线程。当前发送
Future 尚未形成 transport ACK/retry 闭环；消费并记录异步发送异常是后续目标。subscriber
通知只是 hint；收到通知的 receiver 仍通过 typed presence 和最终 residency validator
判断 READY。

## 10. 配置

重算能力属于数据本身，而不是 MemoryManager 资源组。图定义按参数声明：

```python
history_info = GlobalParameters()  # 默认不可重算
kv_cache = GlobalParameters(recomputable=True)  # 完整模型可重建
```

```yaml
memory_manager:
  global_params_cpu_radio: 2.0
  global_params_ssd_radio: 4.0
  global_params_ssd_path: /local_nvme/omni_flow_gp

  offload_timeout_s: 0.1
  offload_metadata_strict: true
  offload_metadata_reconcile_timeout_s: 5
  upload_timeout_s: 0.5
  remote_copy_timeout_s: 30

  transfer_batch_window_ms: 2
  offload_batch_window_ms: 2
  upload_batch_window_ms: 2
  remote_copy_batch_window_ms: 2

  remote_staging_buffer_mb: 64
  remote_staging_chunk_mb: 4
  remote_staging_timeout_s: 0

  watermark_offload_enabled: false
  watermark_trigger_free_ratio: 0.10
  watermark_target_free_ratio: 0.20
  watermark_interval_s: 0.10
  watermark_max_slots_per_task: 32
```

`global_params_ssd_radio > 0` 时必须配置可写的 `global_params_ssd_path`。staging device
按 MemoryManager 可见 GPU 建立，不依赖临时 HBM pool 的 capacity。

`offload_metadata_strict` 默认为 `true`。显式 YAML/JSON/构造参数优先于
`OMNI_FLOW_OFFLOAD_METADATA_STRICT`，其次才是默认值。
`GlobalParameters.recomputable` 默认为 `false`，没有资源级 YAML 或用户环境变量。
Role 从图中提取能力，并在 page-count 协商和分配 RPC 中传给按参数名唯一的
`SlotsManager`；同名参数若收到不同值会 fail closed。history/state 使用默认值；普通可重建
KV 显式设为 `true`。Bagel、HunyuanImage-3、Lance image/video、Cosmos
generator/action/forward 和 SmolVLA 的 KV 保持 `false`，因为下游 Diffusion/Action Expert
消费上游发布的 KV 且没有等价重算入口。DeepSeek PD 两侧均为完整模型，Cosmos reasoner
也可由 history 重算，因此其 KV 显式设为 `true`。
`offload_timeout_s` 默认 `0.1` 秒（100ms），可由正式配置或
`OMNI_FLOW_OFFLOAD_TIMEOUT_S` 覆盖。它是调用方的 offload SLA：超时前尚未 launch 的
copy 会取消；已经开始的 DMA/IO 必须 drain/fence 后才能回滚或提交，不能为满足 100ms
而提前复用 completion 未知的 buffer。不可重算 workload 因没有替代 provider 而在该
期限内无法驱逐时，RPC 仍返回失败，但服务端只记录 warning；真实 Redis/copy/协议错误仍
记录 error。
`upload_timeout_s` 的有效默认值为 `0.5` 秒，可由正式配置或
`OMNI_FLOW_UPLOAD_TIMEOUT_S` 覆盖。两个 timeout 的 launcher schema 默认均为 `None`，
由 SlotsManager 统一应用环境变量和有效默认值，避免配置归一化提前覆盖环境变量。物理
upload 超时只有在完成 fence 与安全回滚后，才可在参数 `recomputable=true` 时转成
cache miss；请求自身 deadline、completion unknown、Redis/布局错误始终抛错。精确读取 API
即使收到 miss 也会抛错，只有本来支持 miss/recompute 的分配调用方会真正执行重算。
`offload_metadata_reconcile_timeout_s` 是调用方等待有序 reconciliation 的
budget，不能当作 Redis socket 超时；未知 completion 期间 L1 metadata lease
仍保持。non-strict outbox 是进程内易失结构，不是 durable queue。普通 desired-state
entry 会受容量限制；持有 reconciliation lease 的 entry 不可丢弃，必要时可超过 soft cap，
因此它不是严格的内存上限。

`watermark_offload_enabled` 的全局默认值仍是 `false`。配置层
拒绝 `offload_metadata_strict: false` 的组合，运行时还要求 withdraw 与 republish 两侧 callback
均存在；是否要求另一完整 provider 只由独立开关控制。no-progress backoff 默认为
`max(1s, 10 × watermark_interval_s)`，可用
`OMNI_FLOW_WATERMARK_NO_PROGRESS_BACKOFF_S` 覆盖，且不会小于一个 watermark interval。

只要 L1 SlotsManager 配置了任一 provider metadata callback，withdraw、republish、layout
schema、至少一个 PagedMemory 和非空 layout ID 就必须同时存在；任何缺失都在规划前 fail
closed。两侧 callback 均未配置的 local-only pool 不触发该 bridge 校验，但既有 deepest-tier
eviction arbiter 契约不变。共享同一 param/namespace 的
provider 必须对同名参数使用一致的 `recomputable` 定义；单个 MemoryManager 会拒绝冲突，
每个 MemoryManager 在首次创建参数池前还会通过 Redis
`policy:<param>:recomputable` 持久键原子登记并校验该能力，因此共享 namespace 的独立
launcher 也会在冲突时 fail closed。该键与 layout 定义一样不设置 TTL；如果数据语义确实
发生变化，应使用新的 `global_params_namespace`，不能在仍可能存在旧数据时原地切换。
该约束按新版本整体部署设计：不支持复用缺少 policy 键的旧 MM/Redis 数据，也不支持同一
namespace 内混跑旧版 MemoryManager；升级时应使用空 namespace 或新的 namespace。

SGLang keyed admission 的进程级上限由 `OMNI_FLOW_KV_ACTIVE_PAGE_BUDGET` 控制，默认不超过
本 backend 的物理 page 数；`OMNI_FLOW_KV_ADMISSION_HEADROOM_PAGES` 从该上限预留容量，二者
都在 actor 启动时校验。它们限制 active request 对本地 L1 canonical/private slot 的并发需求，
不改变单 request 的模型 token-capacity 校验，也不能把 global `cprov` 命中解释成本地 resident。

## 11. 生命周期与不影响其它功能

本次重构保持以下公开行为：

- KV-only、history-only、无 lower tier 的配置仍可运行；
- `sub_names_list` 业务过滤仍在最终返回时生效；
- COW、writer device residency、PD broadcast、TP/CP shard 规则不变；
- remote exact-layout 保留 direct fast path；
- preload 失败退化为 demand，而不是返回半页；
- speculative/model 计算路径不直接依赖 TransferScheduler 内部类型。

shutdown 顺序：

1. stop new graph/request admission；
2. close upload presence；
3. stop watermark producer；
4. cancel queued tasks；
5. drain/fence running local/RDMA/CUDA work；
6. stop publication/notification retry；
7. unregister transfer-engine memory；
8. release staging 和 PagedMemory。

`free_global_params` 是动态 teardown，不能借用“进程马上退出”的假设。整个
SlotsManager 被删除时，必须以 `require_metadata_drained=True` 停止；如果
ordered reconciler 在预算内未 drain，API 失败并保留 manager、MR 和 buffer，
不允许 daemon 在地址释放后晚到 SADD。部分 PagedMemory schema 替换仍要求上层
先停止该 role 的 request admission；运行中热拔单个 replica 不在本版本契约内。

不能在有 in-flight transfer 时调用 `free_global_params`。

## 12. 测试与压测

### 12.1 核心回归

| 测试 | 重点 |
|---|---|
| `test_chunkwise_publish.py` | post-forward 整页、CP 成对过滤、slot reuse barrier |
| `test_transfer_scheduler_contract.py` | lane、fixed wave、priority、deadline、cancel/drain |
| `test_slots_manager_transfer_scheduler_integration.py` | offload/upload 集成、watermark、并发 join |
| `test_tier_transfer_contract.py` | slot remap、TP/PD、codec、rollback、L1/L2/L3 cascade |
| `test_upload_presence.py` | PRELOAD/DEMAND single-flight 和 typed outcome |
| `test_remote_copy_admission.py` | queued provider intent 不持物理资源 |
| `test_remote_staging_buffer.py` | fixed arena、generation、backpressure、quarantine |
| `test_remote_reshard*.py` | sub semantic routing、TP1↔N、重排、mixed dtype、大块 permutation |
| `test_remote_transfer_fail_closed_contract.py` | full-page/schema/parser/provider lease |
| `test_meta_manager.py` | provider/running/subscriber/驱逐事务 |
| `test_tier_transfer_contract.py` 的 metadata cases | strict ACK/reply loss/late completion lease、non-strict desired-state 收敛、lower-only 不发布 |
| `test_sglang_prefix_admission.py` | keyed shared/private/COW accounting、FIFO、oversize、same-rid rollover、poison |
| `test_sglang_generate_concurrency.py` | 覆盖页对齐 cold duplicate 并发进 engine 与 global-provider/local-L1 容量分离 |
| `test_kv_bookkeeper_residual_batch.py` | prefill multi-page KV→history 顺序、cursor/partial failure |
| `test_capacity_admission.py` | lease move/release/poison 与并发压力 |
| `test_page_allocation.py` / `test_history_schema.py` / `test_history_snapshot.py` | LLM/Diffusion 共同 page intent、唯一 persisted schema、storage/content identity 分离、exact history range 与读后 plan 复验 |
| `test_history_adapter_contract.py` | real client facade 下的 stateful Preprocess→LLM→Diffusion session 继承；storage ID 进入 KV allocation 立即失败 |
| `data_flow/test_memory_manager.py` | typed allocation/readiness/history control/data facade 的 transport/remote/protocol/cleanup、strict ready 与 read-only snapshot 参数 |
| `compute_flow/preprocess/test_join_mode.py` | typed history missing/truncate/metadata 与 append 继承 |
| `compute_flow/diffusion/sglang_backend_test.py` | continuous COW、N-branch read/private、strict history snapshot |
| `test_remote_reshard_runtime.py` 的 cache cases | compact fingerprint、并发 cold single-flight、schema/peer invalidation |

### 12.2 环境

```bash
source omni_flow/deploy/create_env.sh
${PYTHON} -m pytest -q <tests...>
```

`create_env.sh` 固定当前 Python 的绝对路径，并把仓库内
`megatron-mlp`、`sglang/python` 放在 user site-packages 之前。所有交付测试和服务压测
必须在该环境中运行，避免误导入系统安装的 SGLang。

### 12.3 Qwen3-VL 压测

```bash
bash omni_flow/examples/benchmark/start_service.sh \
  --backend omniflow \
  --example qwen3_vl

bash omni_flow/examples/benchmark/realworldqa/run.sh \
  --backend omniflow \
  --concurrency 8
```

除客户端 success rate 外，还必须检查新日志中：

- 无 `[offload] ... not found in L2/L3 map`；
- 无 transfer preflight/schema/shape/dtype 错误；
- 无 staging/slot quarantine 持续增长；
- 无 allocator 600s handler timeout；
- 无 subscriber notify 未处理异常；
- chunk publish 在 slot release 前完成。

### 12.4 三路与 TP 本机压测

同一 `TransferScheduler` 的 OFFLOAD、UPLOAD、REMOTE_COPY_TO 三条 lane 可用以下脚本并发
压测：

```bash
bash omni_flow/data_flow/global_params_memory_pool/benchmarks/global_params_transfer_stress/run.sh \
  --iterations-per-lane 1000 \
  --workers-per-lane 4 \
  --remote-tp-iterations 100 \
  --remote-tp-concurrency 8 \
  --remote-tp-transport loopback_staging_copy \
  --tp-modes 1:1,1:2,2:1,2:2-reorder,2:4,4:2 \
  --device cuda:0 \
  --output /tmp/global_params_three_lane_cuda.json
```

只压 remote TP runtime：

```bash
bash omni_flow/data_flow/global_params_memory_pool/benchmarks/remote_tp_stress/run.sh \
  --transport loopback_staging_copy \
  --iterations 500 --concurrency 16 --device cuda:0 \
  --output /tmp/remote_tp_stress.json
```

验收不仅看吞吐，还要求：三 lane 执行区间有交集、fixed-wave 对齐、queued timeout
零 copy、running timeout 已 drain/fence、pre-admission 零 physical source、语义 atom
逐项一致、staging lease/quarantine/worker/flight 最终为零。

这两个脚本是本机调度与 tensor correctness 压测。JSON 会明确标记三路主负载为
`local_synthetic_copy_no_rdma`。remote TP 默认 CPU 模式是
`full_two_phase_loopback`：它覆盖 phase-1 token、provider admission/pin、sender/receiver
placement、phase-2、fixed staging 与资源终态，但 transport 只是进程内 `ctypes.memmove`。
CUDA 模式必须显式选择 `loopback_staging_copy`，只压 fixed staging/permutation runtime，
不会伪装成两阶段 NIC/RDMA。真实 transport 性能仍需在两台 MemoryManager 上运行服务级
benchmark。

### 12.5 两机 PD 编排闸门

服务级 benchmark 的环境编排属于证据合同，而不只是测试脚本细节。当前 harness 自建 Ray 时：

1. 在 head/worker 都加入集群后，再在实际 label 节点各执行一次 4 GiB full-footprint MR gate；
2. 两个 Ray daemon 都继承仓库根目录 `PYTHONPATH`、同一 Python overlay 和相同 Rust-ZMQ 模式，
   不能只依赖稍后注入的 role actor 环境；
3. 两端显式使用相同的 Ray object-store 上限；当前默认 2 GiB/host，避免 plasma 与
   MemoryManager L2、MR probe 在 `/dev/shm` 上争用不可控的自动比例；
4. Ray 临时目录使用短 hash marker，保证 AF_UNIX 路径不超过 Linux 107-byte 上限，同时保留可
   复验的 PID ownership；head/worker 均由独立 `setsid` session 启动，不依赖调用 `start` 的 shell；
5. readiness 同时检查 launcher、Entry、Redis role discovery 和直接 role status；`start` 默认再
   执行 90 秒稳定窗口并写 `service_stability.json/log`，每次 `benchmark` 还会 fresh revalidate；
6. runtime preflight 先写 host-local 临时文件，再有界重试复制小型证据到 run directory；共享文件
   系统失败仍使 gate 失败，但不能让证据写入阻塞 native cleanup；
7. stop 的 Ray object cleanup 使用 15 秒硬 deadline。GCS 不可达时记录超时，继续用短 marker 与
   已保存 PID 白名单回收，不能在连接重试中无限挂住，也不能退化为全局 `ray stop`/按进程名杀进程。

这组闸门区分三类失败：模型/MemoryManager 功能失败、Ray 生命周期失败、artifact 文件系统失败。
只有三者均通过的 run 才能进入性能表；一次 `service_readiness.json=ready` 不能覆盖之后消失的
GCS，持久化 state 也不能代替 benchmark 入场前的实时角色校验。

最终 unified history/KV 快照的真实两机验收 run 为 `hkv1a`（P1→D2）与 `hkv2a`
（P2→D1）；两端 runtime source digest 均为
`f2ba39a3c86c8197813fddcfbfc034a52745c9bb634b5d490caa79c635146c9a`。两边各执行
65-request cold 和同服务 65-request warm replay，四个窗口均为 65/65、
`real_correct=true`、fatal=0。P1→D2 cold/warm 为 4.810961/6.954431 req/s，TTFT
p50/p95 分别为 432.054356/1763.020241 ms 与 382.849872/671.512796 ms；P2→D1
cold/warm 为 4.704337/5.900850 req/s，TTFT p50/p95 分别为
421.495505/1596.365973 ms 与 426.917985/557.511714 ms。cold 分别观察到 148/134
条窗口内 remote-copy 与 receiver-placement structured rows，即 74/67 个 logical batches
（requester 与 provider 各记一行），不是 148/134 次物理 copy；warm 均为 0，符合已驻留
prefix，且只在 warm 把该证据 gate 设为 optional。两台 MM 的 runtime log 均明确为
`offload_metadata_strict=true`、`watermark_offload_enabled=true`，但四个 analyzer 的
`watermark_offload.count` 都是 0；这不是实际 victim/withdraw 证据。

该 DeepSeek graph 真实覆盖 common Global Parameters transport 与 LLM adapter，不包含
Diffusion role；因此不能把它表述为“真实 Diffusion GPU PD E2E”。Diffusion 的复用边界由
`compute_flow/diffusion/sglang_backend_test.py` 和
`test_history_adapter_contract.py` 覆盖，后者在 real client facade 下让 Preprocess
truncate/append、LLM 派生 content KV IDs、Diffusion 分配 read-only prefix + independent
private scratch，并禁止 history storage IDs 进入 KV matcher。

## 13. 性能模型与优化罗盘

本节描述性能优化的判断顺序。任何收益必须先通过第 1 节的不变量；吞吐、P50 或 P99
都不能作为提前复用地址、跳过 fence/ACK 或扩大 unknown-completion 回收范围的理由。

### 13.1 延迟分解与正确性闸门

一次需要 urgent offload 的分配可近似分解为：

```text
T_alloc = T_queue + T_plan + T_copy/fence + T_metadata_ack + T_topology_commit
```

| 阶段 | 可以优化 | 不可改变 |
|---|---|---|
| queue | priority、fixed-wave 周期、后台 spare | admitted 前不持物理资源 |
| plan | schema snapshot、兼容 page grouping | 完整 preflight 与 generation 校验 |
| copy/fence | codec/vectorized batch、独立 stream | launch 后必须 drain，unknown 必须 quarantine |
| metadata ACK | 单 Lua、控制面 batch、后台隐藏 | strict ACK 前 L1 mapping/lease/slot 不可复用 |
| topology commit | 全批校验、缩短锁区 | 不允许部分 mapping 可见 |

没有触发 offload、直接取得已经可分配 spare 的请求不承担
`T_copy/fence + T_metadata_ack`。因此请求 P99 的首要目标是减少 urgent offload 比例，
其次才是压缩已进入 slow path 的 ACK RTT。

### 13.2 四层 batching 边界

| 层次 | 当前行为 | 它不代表什么 |
|---|---|---|
| scheduler fixed wave | 把 task 的 `ready_at` 对齐到相同周期，统一 admission | 不代表 task payload 已合成一笔 DMA |
| `TransferTask` page batch | 一个事务携带多个完整 page，共享 journal/终态 | 不代表与其它 request 自动合批 |
| `TransferPlan` physical bucket | 同 direction/device/dtype/nbytes/layout spec 的 operation 进入 vectorized copy 或 layout-conversion batch | 不代表 Redis commit batch |
| metadata batch Lua | 一个 Redis 原子区间校验/提交多个 page | 不代表数据面只有一个 kernel、memcpy 或 RDMA WR |

因此 `tasks_per_wave`、`wave_count` 只能证明 fixed-wave admission，不能作为 physical
batch size。数据面优化必须另外统计 kernel/memcpy/RDMA 次数、每批 page/byte 数和 fence；
控制面优化必须统计 Redis command wave 与 ACK latency。

未来若合并不同 `TransferTask` 的物理 payload，batch executor 至少要约束同
direction、resource lane、source/destination device、codec、schema epoch 和 stream，并在
任何 launch 前完成所有 task 的 preflight。完成后仍要逐 task 返回 journal/result；不能让
一个无关请求把另一请求的 deadline、rollback 或 quarantine 边界吞掉。

### 13.3 优化优先级

| 优先级 | 项目 | 当前状态 | 验收重点 |
|---|---|---|---|
| P0 | strict ACK batch Lua | 已完成：warm 每个 ≤128 页 wave 1×`EVALSHA`；大 transaction 在 lease 下有序分 wave | per-wave 零 partial SREM、late-wave 失败补偿、NOSCRIPT 恢复 |
| P0 | Qwen3-VL mRoPE 共享池输出 | 已完成：大 tensor 消除非池 inline boxing，失败兼容回退 | warning、CPU allocation、端到端 TTFT/E2E |
| P0 | keyed L1 admission + canonical cold-publish convergence | 已完成 shared canonical/private-COW 计账、poison fail-fast 与 MM canonical dedup；compute prefix flight 已删除，cold duplicate 各自 private admission 并发进 engine | C16 TTFT/真实 engine batch、private capacity wait、duplicate publish convergence、remote-warm 并发、restart-required failure |
| P0 | fixed-staging capacity-bounded upload | 已完成所有 blocking owner upload 的 complete-page footprint 分波、统一最终 barrier、preload 边界复验与 same-batch 后续 reserve try-once | 任意多页 API 无 self-wait、partial-submit 收口、wave 资源终态、DEMAND/PRELOAD 去重 |
| P1 | prefill final multi-page publish | 已完成；decode 保留在线逐页，prefill finalizer 一次 strict KV batch 后一次 history append | pages/call、notify/preload backlog、ACK-before-handoff、partial failure poison |
| P1 | remote schema/plan/placement cache | 已完成 bounded LRU + compact fingerprint + per-key cold single-flight | hit/miss/build time、schema/peer invalidation、cache memory |
| P1 | watermark 维护 ACKed spare | 已完成可配置 alternate-provider prefilter、post-copy strict ACK、partial/no-op 与 backoff；全局默认关闭 | eligible/skip、urgent-offload 比例、spare 命中、REQUEST P99、provider 可服务性 |
| P1 | 跨 offload transaction metadata micro-batch | 未实现 | 同 param/layout/desired-state、逐 waiter ACK、bounded blast radius |
| P2 | 跨 task compatible physical batch | 未实现 | 真正 kernel/WR 数、吞吐、独立 journal 与 quarantine |
| P2 | 动态 TP placement cost model | 未实现；当前为 deterministic coverage heuristic | wire bytes、两侧 queue/staging wait、permute GPU 时间 |
| P3 | 双机不同 TP 真实 transport 压测 | 已完成 strict-mode TP1→2、TP2→1 冷态与暖态服务回归 | 真实请求、NIC/RDMA、P99、MR/staging/lease/actor 终态；仍不等价于裸带宽基准 |

DeepSeek C16 使用同一启动/压测脚本的删除后回归为 256/256 成功：平均
TTFT 从 8662 ms 降到 257 ms，throughput 从 1.683 升到 12.805 req/s。这是
compute flight 删除的当前验收证据，不应与历史 PD 报告中不同 cache temperature/
topology 的数据直接混比。

P1/P2 不是默认按顺序全部打开。先用相同硬件、模型、page schema 和并发重放基线，只有
目标阶段确实占主导时才启用对应优化。

### 13.4 Watermark 如何隐藏 strict ACK

Watermark 只能提前支付 ACK，不能取消 ACK。参数 `recomputable=true` 时为：

```text
pending_free（规划值，不可分配）
  → lower copy/fence/commit
  → strict ensure-absent：检查 plock/active session + ACK
  → L1 topology commit
  → ACKed free slot（allocator 可见）
```

参数 `recomputable=false` 时，在 lower copy 前增加 validate-only
全 LRU 筛选，并在 strict ensure-absent 中原子复验 alternate provider。该策略也作用于
REQUEST，不是 watermark 专属；关闭时不会做这两项冗余副本检查。

REQUEST 可以抢占尚在 queue 中的 WATERMARK，但不能中断已经 launch 的 copy。
`watermark_max_slots_per_task` 同时限制后台单任务的 head-of-line blocking。水位应根据
突发请求的 page 分配量和并发调节，并关注 ACKed-spare 命中率，而不是只追求更高 free ratio。
watermark 的首层 admission 使用 victim-only count：已有 `free_slots` 始终留给前台 allocator，
不会在 validate-only Redis RTT 或 lower copy 期间被 maintenance request 暂时摘走；级联目标层
仍按普通事务预留实际 destination slot。

只有无法重算跨 role KV 的 resource 才应显式开启 alternate-provider；不能把“两个 role
都在线”当成冗余证明。
safe-only predicate 对每个 page 单独检查 candidate group：unique prefill page、只存在 L2/L3 的
page、decode 尚未完成 publish 的 page 都计入 `skipped`，绝不降级；已由 decode 或其它节点完整
publish 的 page 才计入 `eligible`。`[WATERMARK-DIAG]` 在 transfer diagnostics 开启时记录每个
logical validation 的 candidates/eligible/skipped，task metadata 同时保留累计值。

当 `eligible < desired` 时任务成功提交 partial batch；`eligible == 0` 时成功 no-op，并暂时将该
tier 的 `evictable_slots` 对 controller 报为零以执行 backoff。这个机制避免 unique 为主的 PD
冷启动池每 100 ms 重复失败，但也意味着它无法独自解决 cold-start 的容量等待；仍需
capacity-aware admission 约束每个 cold request 的 private footprint。

### 13.5 TP placement 的性能含义

当前 placement 首先服从语义完整性，再使用确定性 heuristic：

- exact layout 使用 `DIRECT`，不占 permutation staging；
- source 最大 semantic-atom coverage 大于 target 且所有 sender group 位于同一 known peer
  时使用 `SENDER`，在 provider fixed staging 先变成 target-native shard，减少 wire bytes；
- target coverage 更大、equal-coverage reorder、multi-peer gather 或 peer unknown 时使用
  `RECEIVER`，在 requester fixed staging gather/scatter；
- mixed codec group 不能全部落到同一 sender peer 时，整页回退 receiver，保持 page 原子性。

TP 数变化不必然意味着 semantic atom 被切分。DeepSeek-V2-Lite 的本次真实 TP1→2
运行中，目标侧两个 MLA KV shard 是相同完整语义副本，`source_max_atoms ==
target_max_atoms == 1`。此时只跨机发送一份并在 requester 侧 fan-out 能保持约
1.99 MiB/page 的 wire payload；若强制 sender 生成两个 target-native 副本，wire bytes
反而约翻倍。因此该路径选择 `RECEIVER` 是 replica-aware 的成本决策，不是 peer 信息缺失
或 sender 协议回退。只有 source 端单 peer 的最大 semantic coverage 确实大于 target 时，
例如契约压测中的 partitioned TP1→2/TP2→4，才选择 `SENDER`。

未来动态选择可在两条都语义合法时比较：

```text
cost(side) =
    estimated_wire_bytes / transport_bandwidth
  + permute_bytes / effective_gpu_bandwidth(side)
  + queue_wait(side)
  + staging_wait(side)
```

phase-1 token 仍要固化 placement 和 semantic/physical binding，phase 2 逐字段复验。
动态 cost 只能在 admission 前选择路径，不能在已绑定 slot/MR 或 DMA launch 后迁移。
本机 CPU loopback 中 sender/receiver 的耗时主要包含 Python 和小 tensor 开销，不能据此
判断真实 NIC 上哪一侧更快。

### 13.6 Qwen3-VL role-boundary 序列化

Qwen3-VL 的 `_build_join_aux_inputs` 最终产生 `(T, 3) int64` mRoPE。旧路径创建普通
CPU tensor，跨两个 graph/role boundary 时各执行一次 `tolist → msgpack → unpack →
torch.tensor`，同时产生大量 boxed Python integer。当前实现通过 request-owned CPU
`create_output` 直接得到共享池 tensor，copy 完最终值后在同一 tensor 上原地执行 history
shift；`create_output` 不可用、抛错或返回错误 shape/dtype/device 时回退旧 inline 行为，
不影响功能兼容。

默认 `OMNI_FLOW_INLINE_COPY_MAX_BYTES=4096` 仍允许很小的 pooled CPU tensor 主动走
small-inline fast path。典型 `1361×3×int64` 约 32 KiB，会走共享地址路径；不能把本优化
表述为所有尺寸均强制 RDMA 或完全无 copy。

2026-08-15 日志样本中，768 次 join 对应 1536 条 non-pool inline warning，约 50.2 MB
raw int64、627 万个整数和约 176 MB boxed 临时对象。对 `1361×3` tensor 的独立
`tolist+msgpack+unpack+torch.tensor` 微基准为 p50 1.42 ms/次，旧路径每请求两次约
2.8 ms；稀有 GC 下单次 p99 可到 31 ms。这只是序列化热点微基准，不等价于 GPU、Redis
或端到端吞吐收益；最终仍以同配置服务压测为准。

### 13.7 可观测性合同

| 方向 | 必须观察的量 |
|---|---|
| scheduler | 各 lane queue latency、ready wave size、admitted/running/expired、lane overlap |
| physical transfer | page/bytes per physical batch、kernel/memcpy/RDMA WR count、copy/fence latency |
| strict metadata | ACK latency、commands/ACK、pages/EVALSHA、NOSCRIPT retry、protected/aborted ratio、lease duration |
| watermark | pending deficit、ACKed spare depth、urgent-offload ratio、REQUEST 被 running maintenance 阻塞时间 |
| remote TP | placement count、estimated/actual wire bytes、provider/requester staging wait、lease/quarantine |
| prefix/admission | cold duplicate engine concurrency、shared/private/charged page、queue wait、controller poison |
| planner cache | hit/miss、cold owner/build time、schema/peer invalidation、entry/bytes estimate |
| publish/preload | pages per acknowledged call、finalizer wait、notify count、preload queue depth/backlog |
| service | success rate、TTFT/TPOT/E2E P50/P95/P99、吞吐、GC pause、错误日志计数 |

现有 stress JSON 已覆盖 scheduler wave、queue/copy latency、placement、staging 与清理中的一部分；
`[TRANSFER-DIAG]` 还覆盖真实 offload 的 planning/copy/fence/strict-ACK/topology commit，
以及 remote provider/requester 的 planner、RDMA、sender/receiver permutation。日志分析器
按 benchmark 开始时的 byte offset 切分 `service.log`，并解析 JSON 的 `placement` 与非零
phase；不得用字段名正则命中次数推导真实 permutation/ACK 次数。仍缺失的计数不能用
`tasks_per_wave` 推导 DMA batching 收益。

### 13.8 2026-08-15/16 基线

以下数据来自同一 working-tree snapshot，用于回归正确性和发现数量级退化，不是跨机器
性能承诺：

| 场景 | 配置/transport | 结果 | 可解释范围 |
|---|---|---|---|
| 三路本机调度 | CPU，500×3 primary，8 workers/lane，2 ms wave；`local_synthetic_copy_no_rdma` | 1500/1500，0 failure；三 lane overlap、deadline probe、cleanup 全通过；primary elapsed 0.270 s | scheduler/admission correctness；不能代表真实 D2H/H2D/NIC 吞吐 |
| remote TP 两阶段 | CPU，6 种 TP mode，各 100，concurrency 8；`full_two_phase_loopback` | 600/600，elapsed 11.670 s；0 lease/admission/scheduler leak | phase1/phase2、placement、fixed staging、semantic correctness；transport 是 `ctypes.memmove`，不是 RDMA |
| Qwen3-VL RealWorldQA（mRoPE 优化前） | OmniFlow，concurrency 8，765 samples | 765/765；3.043 req/s；TTFT p50/p95 2218.827/3423.395 ms；E2E p50/p95 2586.975/3883.749 ms；rule accuracy 0.6967 | 当前服务级端到端 before 基线；跨硬件/模型版本不可直接比较 |
| strict ACK command contract | 单个 ≤128 页 explicit-layout wave；cold after `SCRIPT FLUSH` | warm `[EVALSHA]`；cold `[EVALSHA, SCRIPT LOAD, EVALSHA]`，随后回暖 | 每个 Redis wave 的合同，不是整个大 transaction 或端到端 offload latency |
| 双机 DeepSeek P2→D1（real9） | 2×H20/host，concurrency 8，strict ACK，真实 Mooncake；65 requests | cold 65/65、3.898 req/s，TTFT p50/p95 418.194/3369.928 ms；warm 65/65、5.933 req/s，TTFT p50/p95 431.336/476.170 ms | TP2→1、receiver gather、真实请求与两机资源终态；不是裸 RDMA 带宽 |
| 双机 DeepSeek P1→D2（real10） | 同上，目标 TP2 为完整 MLA replica fan-out | cold 65/65、3.420 req/s，TTFT p50/p95 399.502/5512.511 ms；warm 65/65、6.947 req/s，TTFT p50/p95 425.190/457.868 ms | replica-aware receiver fan-out、真实请求与两机资源终态；sender partition 路径由独立两阶段压测覆盖 |
| 优化后双机 P1→D2 qualification（after8） | strict ACK + safe watermark，65 requests/concurrency 8；同一服务此前已运行 correctness 与 17-request cold/warm 波次 | 65/65、5.303 req/s，TTFT p50/p95 475.491/1196.689 ms；prefill `publish_global_params` 65 calls；remote/receiver gate 通过 | 证明 batch publish、不同 TP remote-copy 与 watermark-on 共存；服务已预热，不能作为 real10 cold 的隔离性能对比；after8 本身未验证后来新增的独立 Ray session 与自动稳定闸门 |
| 容量修复后双机 P2→D1 qualification（after3） | strict ACK + safe watermark，全新 harness-owned service；correctness、17-request cold/warm 后运行 65 requests/concurrency 8 | 65/65、3.128 req/s，TTFT p50/p95 794.167/1820.393 ms，E2E p50/p95 2291.145/4045.367 ms；remote/receiver=132 | 证明 107-page preload 经 capacity-derived waves 在真实 P2→D1 receiver gather 路径可完成，strict/watermark 均为 true；工作负载顺序与缓存温度不同，不是与 real9/real10/after8 的 apples-to-apples 性能对比 |
| 公共接口后双机 P1→D2（`refactor-common-p1d2-20260816-a`） | 新服务，strict ACK + safe watermark；65 cold + 65 immediate warm，concurrency 8 | cold 65/65、4.895 req/s，TTFT p50/p95 445.897/1560.225 ms，148 structured rows/74 logical batches；warm 65/65、6.722 req/s，TTFT p50/p95 420.611/559.555 ms，remote rows=0；两次 `real_correct=true` | common GP + LLM adapter 真实 GPU PD；warm zero 是窗口化驻留命中，不是冷路径证据；不覆盖 Diffusion GPU PD |
| 公共接口后双机 P2→D1（`refactor-common-p2d1-20260816-a`） | 同上，P2→D1 receiver gather | cold 65/65、4.929 req/s，TTFT p50/p95 439.535/1683.541 ms，134 structured rows/67 logical batches；warm 65/65、5.705 req/s，TTFT p50/p95 443.003/827.265 ms，remote rows=0；两次 `real_correct=true` | common GP + LLM adapter 真实 GPU PD；同样不能外推 Diffusion GPU PD |
| 最终 unified history/KV 双机 P1→D2（`hkv1a`） | digest `f2ba39a3…46c9a`，新服务，strict ACK + safe watermark；65 cold + 65 immediate warm，concurrency 8 | cold 65/65、4.810961 req/s，TTFT p50/p95 432.054356/1763.020241 ms，E2E p50/p95 1167.618282/4665.391055 ms，148 rows/74 batches；warm 65/65、6.954431 req/s，TTFT p50/p95 382.849872/671.512796 ms，remote rows=0；两次 `real_correct=true` | common GP + LLM adapter 真实 GPU PD；watermark 开启但 `watermark_offload=0`；不覆盖 Diffusion GPU PD |
| 最终 unified history/KV 双机 P2→D1（`hkv2a`） | 同一 digest 与严格配置，P2→D1 receiver gather | cold 65/65、4.704337 req/s，TTFT p50/p95 421.495505/1596.365973 ms，E2E p50/p95 1332.946435/3831.212845 ms，134 rows/67 batches；warm 65/65、5.900850 req/s，TTFT p50/p95 426.917985/557.511714 ms，remote rows=0；两次 `real_correct=true` | common GP + LLM adapter 真实 GPU PD；watermark 开启但无 victim/withdraw；同样不能外推 Diffusion GPU PD |

对应 artifact 为 `/tmp/global_params_three_lane_final_cpu.json` 与
`/tmp/qwen3_vl_refactor_realworldqa_c8_20260815_summary.json`。它们是本机临时文件；正式
对比应把 JSON、git revision/dirty state、GPU/CPU、Redis 拓扑、模型配置和日志一同归档。
最新双机统一接口 artifact 已随 DeepSeek 专用 harness 迁至
`omni_flow/examples/deepseek_v2_llm_only/bench_2node_pd/runs/{hkv1a,hkv2a}/`；其
`benchmark_{cold,warm}.json` 与 `analysis_{cold,warm}.json` 是当前 workspace 的 local-only
冻结证据（`runs/` 默认不入库）；已提交的 `RESULTS_2026-08-17.md` 是可移植的
结果摘要。
四次 analyzer 的 fatal scan 同时覆盖 workload service window 和全部非 service 历史日志；
`staging_quarantine`、`transfer_failure`、`subscription_failure`、`strict_ack_failure`、
`offload_timeout` 与 `unknown_completion` 均为 0。watermark 在 runtime 为开启状态，但这些
窗口没有 destructive watermark demotion 成功记录，因此这里只能证明 safe controller 与请求
路径共存，不能用它测量真实 physical offload strict-ACK latency。`hkv1a` cold/warm 与
`hkv2a` cold/warm 的 broad offload-pattern count 分别是 842/650/796/650，而
watermark-specific count 全部为 0；前一组是 analyzer 活动匹配，不能解释成 victim、copy 或
withdraw 次数。

batch ACK 落盘时的 Redis 验证快照为：`TestEvictPages` 27 passed、`test_meta_manager.py`
全量 209 passed、tier/scheduler integration 62 passed；覆盖 warm/cold command wave、
candidate 原子读取、all-or-none 零 partial SREM、quota、64-bit page id 和 128 页 cap。

双机 cold 的关键结论是容量等待，而不是 ACK 或 RDMA。real9 唯一真实 89-page L1→L2
offload 总计 4602.580 ms，其中 planning 4342.607 ms、copy 253.212 ms、strict ACK
1.371 ms；real10 的 1-page offload 总计 4848.110 ms，其中 planning 4838.744 ms、copy
7.561 ms、strict ACK 0.954 ms。两者的 ACK 都低于总耗时 0.04%。暖态命中后不再发生
remote copy/physical offload，吞吐升至 5.933/6.947 req/s 且 TTFT p95 均低于 477 ms。
冷路径阶段排序为：`prefix/capacity-offload planning + KV-ready tail >> requester
planner/permutation >> 单次 publish RPC >> strict ACK/provider RDMA`。requester planner 的
p50 约 14–16 ms，而 provider RDMA 常见为 sub-ms。

real9 的旧 prefill backend publish 为 1125 次（`10×107 + 55×1`），real10 为 913 次
（`8×107 + 57×1`）；单 call p95 分别约 4.46/4.39 ms，且 publish 与 decode preload call
近似 1:1，旧运行出现 preload backlog peak 443/250。它不是 4–5 秒 cold tail 的首因，却是
明确的 page-count amplification。这些历史 qualification 当时包含 process-local prefix
single-flight、keyed capacity admission、prefill final multi-page publish 与 remote planner/schema
cache；其中 compute prefix flight 后续因 C16 TTFT 串行化已删除。after8 的 65-request
服务 timeline 已实际观测到 prefill `publish_global_params=65`，因此“每 request 一次”的调用数
下降不再只是静态推演。该波次之前同一服务已经运行 correctness 与 17-request cold/warm，且开启
safe watermark，所以 5.303 req/s 与 TTFT 改善不能单独归因于某一优化，也不能直接覆盖 real10
cold 基线。after3 已在全新 harness-owned P2→D1 服务上验证 90 秒稳定闸门、逐波新鲜
readiness、capacity-derived preload waves 和最终资源回收；P1→D2 after8 仍不能补做这组后来
新增的独立 daemon 生命周期闸门。任何对比都不能以放松 strict ACK 换取表面延迟。

after1 暴露的不是 planner cache miss，而是固定 staging 的整批 admission 错误：107 页
receiver-gather preload 在任何 DMA 之前逐页保留 native+canonical workspace，用完 arena
后每个后续页再等 10 秒，而前面 lease 只能在 planning loop 后释放。同时
`wait_kv_pages_ready` 服务端预算为 10 秒，IPC client 却用默认 5 秒截断返回。
当前实现已将 preload 拆成 footprint-derived waves，同批已有 lease 后的 reserve 改为
try-once，并使 IPC deadline 恒为 `server_timeout + 1s` 的有界 grace。after3 的单请求、
17 请求 cold/warm 和 65 请求波次全部通过，是这三项修复的真实两机验证。

after3 的 65-request 波次进一步给出当时的瓶颈排序。prefill 最终 publish 为 65 calls/171
pages，client p95 7.593 ms、server p95 3.264 ms；它已经消除旧逐页调用放大，也不是
TTFT p95 1820.393 ms 的主因。旧实现中首个长前缀的 7 个 single-flight followers 等待 p95
1235.443 ms，prefill capacity admission p95 104.325 ms，decode `wait_kv_pages_ready`
p95/max 为 801.160/1080.089 ms。两次 bulk receiver waves（64/42 pages）的 planner
分别为 478.290/276.699 ms，receiver permutation 为 114.566/64.067 ms，provider RDMA
仅 16.374/10.654 ms；64 个稳态单页的 planner p50/p95 为 9.195/15.882 ms，而 RDMA
p50/p95 为 0.341/0.394 ms。这些数据表明当时的 prefix-owner wait 本身已是 TTFT
关键路径；当前实现已删除该 wait，不再将这组历史排序当作现行架构。

该波次虽启用了 strict watermark，但 791 条 offload diagnostics 全部是 `pages=0/no_copy`，
没有发生 destructive demotion，也没有可量化的 strict ACK。no-copy planning p95 1.408 ms、
total p95 3.702 ms，说明周期扫描/日志是可优化的次级控制面开销；不能把 JSON 中出现
`strict_ack_ms` 字段的次数误当成真实 ACK 次数。后续应优先对 no-progress diagnostics
限频，并持续记录 candidate/eligible/skipped/backoff，而不是关闭 safe-only 校验。

after8 主波次的 requester planner p50/p95 为 10.172/14.381 ms，但首次 54-page cold build
仍达到 464.729 ms；这符合 bounded cache 将 cold cost 留给单 owner、稳态复用 immutable plan 的
预期，而不是“规划成本消失”。同一波次 provider RDMA p50/p95 为 0.343/0.400 ms，receiver
fan-out/permutation 为 63.953/68.722 ms。优化罗盘因此保持：继续缩短首个大 schema/placement
build，并优先优化 receiver GPU permutation；不要为亚毫秒 RDMA 或 strict ACK 放松安全闸门。

每次性能改动至少重复第 12 节的 correctness gate，并在完全相同的服务配置上做 before/after。
真实 remote TP 服务行为已由双 MemoryManager、不同 TP、真实 NIC/RDMA 回归确认；原始
NIC 带宽、WR 合并收益仍只能用独立 transport benchmark 确认，不能由请求吞吐反推。

## 14. 当前边界

- 只支持 complete-page chunk-wise transfer；不支持 layer-wise/partial page；
- watermark 全局默认关闭；每个 `GlobalParameters.recomputable` 默认关闭。不可重算参数只降级
  已有替代完整 candidate group 的 L1 page，不会把 lower-only bytes 发布成 provider，也不能
  回收 unique page；显式允许重算的参数可回收 idle unique page，但 active session/plock 与
  strict metadata ACK 不放宽；
- fixed wave 是 admission wave，不自动合并任意跨请求 payload；
- remote TP reshard 要求 source/target semantic atom coverage 完全相等，不做未知 reshard；
- fixed-staging upload wave 使用完整 L1 物理页的 2× 保守上界，不是动态的逐 codec
  最优 packing；所有 blocking owner API 都受该边界，preload 还会预先顺序拆通知；
  小 arena/特大单页仍会 fail closed；
- wave 上限按 requester arena 计算；不同参数名共享 pool 时由 reserve 做有界背压，尚无
  process-global 的跨参数原子 wave admission。provider arena 若配置得更小会安全失败，
  因此生产配置应保持两侧 staging 容量/粒度一致；
- keyed admission、MM upload presence 和 reshard cache 都是 process-local；cold compute 当前
  没有 process-local 或跨 actor single-flight，会用重复计算换取 engine batching/TTFT；
  reshard cache 也不是 correctness state；
- page intent/history snapshot 是 compute-agnostic typed adapter，不会自动统一 LLM 与 Diffusion
  的 model policy；History session storage IDs 与 KV content IDs 必须始终分离；
- history snapshot 当前是 plan→data→plan 的 optimistic validation，并非跨 Redis/data-plane 的
  原子 snapshot；同页原地写必须继续由 session lifecycle lease 排除；
- Diffusion aggregate KV hard-cap 以保守 physical page footprint 计费；N-branch 不假设跨 branch
  共享，跨 session branch 在具备独立 lifecycle lease 前不支持；
- 当前真实 DeepSeek 两机 PD graph 只实例化 LLM adapter；Diffusion 只有 focused + stateful
  cross-adapter 覆盖，尚无真实 Diffusion GPU PD artifact；
- capacity controller poison 后新请求 fail-fast，必须重启对应 SGLang actor 才能恢复；
- keyed admission 已按当前逻辑 page allocator 验证；attention-CP>1 下“逻辑 page 与每 rank
  物理 slot”的倍率仍需真实容量受限 E2E，当前实现宁可保守独占，也不据静态公式放宽并发；
- multi-page KV publish 与 history append 不是跨对象原子事务；KV ACK 后 history 失败会保留
  已提交 KV、poison request/capacity lease，并禁止同 bookkeeper retry；
- publication retry 是进程内易失队列，notification 是 best-effort；
- strict reconciliation budget 不会硬取消正在阻塞的 Redis 调用；未知期间
  以 L1 metadata lease/quarantine 换取正确性；
- MetaManager 的单个 all-or-none Lua wave 硬上限为 128 页；SlotsManager 会在
  transaction-wide lease 下拆分更大的 strict transaction，late-wave 失败时有序补偿
  earlier wave；当前不会把不同 transaction 自动合批；
- non-strict 的进程内 outbox 在进程崩溃后不保证继续收敛，但 remote descriptor
  仍逐页验证完整 L1 并 fail closed；活跃 session 最后 provider 的异步 withdraw 在专用
  unserviceable-withdraw 协议完成前可能被 candidate 保护持续拒绝；
- subscriber Set 尚未实现 per-owner TTL 与 endpoint replace/purge；
- unknown RDMA/fence 的 quarantine 只能在服务 drain/restart 后回收；
- Redis Cluster 的跨 key Lua 原子性尚未支持；
- sliding-window KV 尚未支持。

这些边界均 fail closed；不得以 raw-copy fallback、忽略缺 key 或提前发布 metadata 的方式
“提高可用性”。
