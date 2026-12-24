# Data Flow 运维排障准则与验证基线

本文档沉淀 Data Flow 在多机 PD、3-Tier 存储（GPU/NPU → Host → Local SSD）与混合注意力（Full / SWA / Linear）场景下经过压测验证的运维不变量、高频根因排障与实测基线。架构与协议细节见 [ARCHITECTURE.md](ARCHITECTURE.md) 与 [PROTOCOLS.md](PROTOCOLS.md)。

## 1. 运维与超参数审计准则

- **强不变量（禁止绕过）**：
  - Redis 强制 `maxmemory-policy noeviction`；禁止为目录 Key（`:gb:` / `:gpage:` / `:page:` / `:replicas:` / `:rgroups:`）设置 TTL。
  - 所有容量卡死与尾延迟尖刺必须通过资源所有权、前缀拓扑、大页不变量与异步确认根治，**禁止通过无限拉长 TTL/超时掩盖归还漏洞**。
  - `HANDOFF_PROTECTION_TTL` 默认 `15s`（可通过 `OMNI_FLOW_HANDOFF_PROTECTION_TTL_MS` 调整，上限 `120s`）；`reclaim_wave.rs` 的提前释放仅限主 L1 池，绝不提前剥离冷层（Host/SSD）未消费的 PD handoff pin。
- **推荐生产基线参数**：
  - 4k 节点 / 长上下文集群开启逻辑大页：`OMNI_FLOW_REDIS_MACRO_PAGE_TOKENS=8192` + `OMNI_FLOW_REDIS_GPAGE_BUCKETS=65536`；混合模型 `sequence_checkpoint_stride` 自动对齐 `macro_page_tokens`（1 大页 : 1 边界 Linear/SWA checkpoint）。
  - 多网卡主机必须显式指定 `OMNI_FLOW_HOST_IP`、可信对端白名单 `OMNI_FLOW_V2_REMOTE_PEER_IPS` 与鉴权 `OMNI_FLOW_V2_PEER_TOKEN`。
  - 开启 Device 池时建议 `preload_max_concurrency=8`、纯缓存场景可设 `OMNI_FLOW_REDIS_APPENDONLY=0`。

## 2. 高频故障与根因排障清单

| 现象 | 根因定位 | 机制保证 / 处置 |
|---|---|---|
| **多机冷请求突发 TCP 连接风暴** | 早期 `live_mm_endpoints()` 对所有冷请求广播全集群 `LookupPages` | 仅对 `require_complete == true` 且缺失亚大页时按 `PEER_FALLBACK_LOOKUP_WAVE_PEERS=8`（上限 `32`）波次探测并命中即早停 |
| **单 DP 跨机 split-DCP 远端拉取报 `Stale`** | 单机节点只持部分 `0..stride` 条带却以大页发布到 Redis | `MacroDirectory::has_complete_local_stripes_for` 校验完整本地条带；跨机 split-DCP 自动回退细页发布，单机逐 rank DCP 统一汇聚到全局边界 `macro_page_id` |
| **3-Tier 小 Host SSD 乒乓 / Checkpoint 误逐 KV 大页** | GPU 回写已落 SSD 的页或 Host checkpoint 下沉误触发父大页驱逐 | `tier_group_has_cold_backup`（同时覆盖直拷与 `LayoutMergePolicy`）直接安全退休 GPU 源页；`rebind_checkpoint_replica` 在 Host→SSD 下沉时无缝转移父大页保护 |
| **多波次 / 全量 Preload 命中后 Prefill 显存久占不释** | Speculative preload 或多波次前景传输未在消费后及时释放源端 pin | 前景多波次 publish 后与 100% 本地命中预加载页时，经有界 `HANDOFF_ACK_MAX_INFLIGHT=64` 异步发送非笛卡尔 `AckHandoffExported`（`<0.2ms` 释放） |
| **Redis `OOM` 触发误判 `Quarantined`** | 将确定性 `OOM` / `OOM_ROLLED_BACK` 归类为未确认完成态 | `is_definite_pre_execution_oom` 识别确定性失败并干净回滚本地物理槽位，绝不泄漏或隔离健康槽位 |
| **Backed GPU 大页下沉遇更冷 Host Checkpoint 活锁** | `evict_macro_block_detailed` 在 `require_fine_backups=true` 下对无 SSD 备份的 Host 边界 checkpoint 校验冷备份失败导致 `DeferredPartialMacro` 死循环 | 严格更冷介质（`storage_rank(ckpt) > storage_rank(scope)`）的边界 checkpoint 在 backed 下沉时予以保留，仅在真正无备份驱逐（`backed_only=false`）时协同释放 |
| **部分命中 `Prefix` 停泊自唤醒致 13s–98s 需求盲区 & 多组件 `LayoutMergePolicy` 超 `MAX_PIN_SLOTS`** | `Prefix` 捕获 `reclaim_ticket` 后释放本地 `state.local` 读锁立即自推 `reclaim_revision`，导致持续空转且 `TierMaintenance` 看不见停泊需求；`reshard_batch_with_gate` 单次 `pin_many` 超 `1024` 槽上限退化为单页串行 | `release_for_capacity_retry` 通过 `batch_notifications` 合并释放后刷新 `refresh_capacity_wait_tickets`，并在 `capacity_parked` 重试中前置 `short_recoverable` 检查；`layout.rs::transform_replicas_chunked` 按 `MAX_PIN_SLOTS` 自动分块执行 |
| **多卡 TP `LayoutMergePolicy` 孤立单 rank 碎片阻塞容量需求活锁** | Rank 1 提前驱逐已备份页且冷层后续 LRU 淘汰后，Rank 0 残留孤立单 rank 分片；`idle_pages_missing_filtered` 在检查兄弟 rank 前先按 `limit` 截断 LRU 堆，使 `limit` 个孤立旧页永久遮蔽后续可合并完整页并饿死前景分配 | `store.rs::idle_pages_missing_matching` 在入堆与尾链剥离前执行兄弟 rank 合并谓词过滤；`tiers.rs` 优先选择存在 `demand_deficit` 的 rank 作为 anchor，并在需求压力下仅剩永久不可合并孤立单 rank 分片时直接回收（单测 `layout_merge_skips_orphaned_single_rank_shards_and_retires_orphans_under_demand`） |
| **本地布局变换读未计入 `RuntimeTierCostTracker` & 打包 `sender_permute` 缺 `layout_integrity` 回执** | `transform_materialization` / `transform_packed_materialization` / `copy_allocations_to_packed` 绕过 `begin_local_copy_guards`，导致本地 CPU/SSD 格式转换读不更新带宽 EWMA 与在途拥塞；`verify_packed_materialization_layout` 校验通过后未输出 `[TRANSFER-DIAG]` `omni_flow.layout_integrity` | 统一在 `layout.rs` 与 `store.rs` 接入 `begin_local_copy_guards` 与 `omni_flow.layout_integrity` 回执；`ServiceRequest::Evict` 支持可选 `layout` 字段以精确驱逐规范冷层副本 |
| **满冷层（Host/SSD）下 `TierGroup`/`Copy` 需求下沉漏订 `reclaim_ticket` 致 30s+ 级联死锁** | `WorkPlan::capacity_tickets` 对 `retire_source=true` 的 `TierGroup`/`Copy` 仅订阅物理释放 `ticket(target)` 而未订阅 `reclaim_ticket(target)`；当满 Host/SSD 目标池因瞬时读锁或 handoff pin 首次回收返回 `freed=0` 时，停泊波次在读锁释放或 handoff 过期后永不唤醒，继而阻塞前景 GPU 分配超 `HANDOFF_PROTECTION_TTL(15s)` 致远端亚大页尾页失效（`matched=9984, required=13841`） | `work.rs::WorkPlan::capacity_tickets` 为 `retire_source=true` 的 `TierGroup`/`Copy` 同步订阅 `reclaim_ticket(target)`；`tiers.rs::set_tier_group_capacity_retry` 在目标池仍 `avail==0` 且命中终端层/活跃 handoff 时挂接有界退避兜底（`20..250ms`），彻底消除 30s 死锁（单测 `tier_group_waiting_on_full_terminal_target_wakes_immediately_when_target_reader_drops`；`cp2_to_dpa2` 10 分钟压测 `err: 1→0`，`max_stall: 8.1s→3.5s`） |
| **极端低容量（GPU/Host/SSD 饱和）与远端超时/断连死锁及误隔离（Round-4 全面审计）** | ① `connect_source` 对 `RemoteBusy` 无限重试无总截止时间，双端 Host staging 饱和时互锁；② `Materialization::poll_with` 同轮次混合 `Complete`+`FailedSafe` 丢弃未 fence 的打包 `wave_staging` 永久泄漏 Host Tmp；③ `PeerSessionControl` 空闲 keepalive 长连接持续占满 `RemoteServer::handshakes`，令新 RDMA 握手全被 `RemoteBusy` 拒收；④ 3-Tier 下中间层 Host 全被读锁占满而 SSD 有空时，`backup_has_capacity` 递归返回 `true` 阻断 L1 未备份页驱逐且 `tiers.rs` 满池扫描回绕吞掉 `cursor.finished()`；⑤ Host staging 耗尽时 `PrefixWork::refresh_capacity_wait_tickets` 仅查 GPU 目标池导致 100% CPU 空转活锁；⑥ `Copy(Demand)`/`Reshard` 在满无下游池缺回收与 `reclaim_ticket` 订阅；⑦ 远端 TCP 无 `SO_KEEPALIVE`/`TCP_USER_TIMEOUT`、导出前未探活已超时断连客户端、`RemoteRead::finish` 写 ACK 失败误隔离健康接收端显存、活跃 RDMA 缺看门狗上限及 `PeerSession::wait_outgoing_drained` 无超时 | ① `connect_source` 严格执行总 `deadline`；② `poll_with` 异常分支显式 `stage.fenced()` 回收已完结波次；③ `RemoteServer` 分离 `live_tasks` 与 `handshakes`（keepalive 空闲释放握手配额）并有界化拒收写超时；④ `TierMaintenance` 维护 `demand_stalled` 并在中间层满且无页可下沉时通过 `events.reclaimable` 唤醒上游 L1 放行驱逐，同时修复 `tiers.rs` 回绕 `completed_cycle` 与 `defer` `reclaim_ticket` 订阅；⑤ `PrefixWork` 透传 `was_target_short` 避免 staging 瓶颈空转；⑥ 绑定 `TierMaintenance` 时 `Copy(Demand)`/`Reshard` 接入 `reclaim_transfer_capacity` 与 `reclaim_ticket`；⑦ `native_runtime::io::tcp` 启用 `SO_KEEPALIVE`/`TCP_USER_TIMEOUT` 与 `is_peer_closed` 导出前探活、`RemoteRead` 接入 `poll_with_deadline` 与 `FailedSafe` 保护、`PeerSession` 接入 `wait_outgoing_drained_timeout` 与 handoff 到期唤醒 |

## 3. 已验证性能与精度基线

### 3.1 2026-12-19 2 节点 10 分钟分布式 3-Tier Offload/Upload + Layerwise + 精度压测（基线 `22fc7def1` + 专项修复）

（4×H20-3e RDMA，600s 持续短/长混合流量、强制小容量 GPU→Host→SSD 3 级 offload + upload、周期性 cancel、6 次 post-upload 8K 贪婪精度探针与 100% canary 校验；全部 4 组拓扑通过 `omni_flow/ci/pd/run_dist_tiered_stress.sh` 门禁，`failures=[]`）

| 分布式拓扑 Case | 状态 | 成功请求 (短/长) | Cancel / Err | Canaries / Probes | Max Stall / Raw `EVAL` | Redis 内存 |
|---|---|---:|---:|---|---:|---:|
| **`pp2_to_tp2`** (SGLang PP=2 → TP=2) | **PASS** | **393** (220S / 173L) | 21 / **0** | `True` / **12/12** | `7.9s` / **0** | `3.35 MiB` |
| **`dpa2_to_cp2`** (SGLang DPA=2 → CP=2) | **PASS** | **653** (445S / 208L) | 23 / **0** | `True` / **12/12** | `4.3s` / **0** | `3.64 MiB` |
| **`cp2_to_dpa2`** (SGLang CP=2 → DPA=2) | **PASS** | **514** (265S / 249L) | 25 / **0** | `True` / **12/12** | `5.3s` / **0** | `3.60 MiB` |

- 局部修复收益（`pp2_to_tp2` 同负载对照）：修复 `Prefix` 容量停泊自唤醒与 `reshard_batch_with_gate` 槽位分块后，T=0 8K 探针最大 TTFT 由 **`100,123 ms → 3,694 ms`**（**-96.3%**），10 分钟总吞吐由 `210 req → 393 req`（**+87.1%**），`pin batch exceeds distinct slot limit` 退化次数由 `6 → 0`。

### 3.1.1 专项稳定性与精度回归测试矩阵（CI 入口）

- **统一压测门禁框架**：`omni_flow/ci/pd/tiered_stress.py`（单元测试：`omni_flow/ci/pd/test_tiered_stress.py`），模型无关地校验 3-Tier Offload/Upload、Layerwise staged preload、流中取消、三类确定性 Canary（算术 / 8K 长文针 / 多轮因果）、多轮 >=8K Post-Upload 贪婪探针、Redis 零原始 `EVAL`、MM 零 `Quarantined`、SSD 物理落盘活性及日志异常门禁。
- **单机 Nightly 稳定性 CI**：
  - `omni_flow/examples/qwen4/ci/ci.yaml`：`pd_macro_3tier_checkpoint_stress`（Qwen4-35B-A3B Hybrid Linear+SWA+QSA+PLE+MTP，16K 上下文 + Macro 8K + 3-Tier CPU/SSD + Host 边界 Checkpoint 驱逐保护；300s 实测 `191/191 OK`，`0` 错误，`max_stall=9.0s`，`SSD=5,808 MiB`，`6/6` post-upload 探针全过）。
- **逐字节 GPU/NPU 通用 3-Tier `CPU→SSD` + 格式转换 + 远端 RDMA + Layerwise 校准与长稳压测套件**：
  - 校准门禁：`OMNI_FLOW_HOST_IP=<RDMA_IP> OMNI_FLOW_SOAK_GID_INDEX=7 python3 -m pytest -v -s omni_flow/data_flow/tests/native_python/test_native_distributed_tiered_layerwise_soak.py -k "not sustained"`（4 项：本地 `TP=4↔TP=2_perm↔TP=1_rev` 冷 SSD 往返、`PP=2×TP=2→PP=1×TP=1` + `macro_pages=4` 3 层 SSD 转换、双 Daemon RoCE v2 RDMA 全 3 层 `RemoteDevice/RemoteHost/RemoteFile` 格式转换 + `OMNI_FLOW_VERIFY_REMOTE_BYTES=1` BLAKE3 & Host 参考 `omni_flow.layout_integrity`、4 阶段 Layerwise Staged Preload + 远端乱序转换 + 流中 Abort 原子性 + 采纳后落盘 SSD 重传）。
  - 10 分钟长稳压测（300s Phase A + 300s Phase B）：附加 `OMNI_FLOW_SOAK_SECONDS=300 OMNI_FLOW_SOAK_REPORT=/tmp/gpu_soak_report.json` 并运行 `-k test_sustained_3tier_format_conversion_remote_and_layerwise_soak`。

### 3.1.2 2026-12-19 基线 `c149adf0c` 复测与 10 分钟逐字节 GPU + RoCE v2 RDMA 长稳校准实测

- **4 项 H20-3e GPU + RoCE v2 RDMA 逐字节校准门禁（`test_native_distributed_tiered_layerwise_soak.py -k "not sustained"`）**：**4/4 PASS**（`140.4s`，真实驱逐 L1+L2 并经 `snapshot` 验证仅剩冷 SSD；覆盖本地 `LocalFile`、远端 `RemoteDevice/RemoteHost/RemoteFile`、`sender_permute`/`receiver_permute`、BLAKE3 + Host 参考 `omni_flow.layout_integrity` 与预发布 4 阶段 Layerwise `staged_wave → staged_commit` 及流中 abort 零泄漏）。
- **10 分钟逐字节长稳压测（`OMNI_FLOW_SOAK_SECONDS=300`，实测 `622.5s`，`EXIT=0`，零错零泄漏）**：
  - **Phase A（300s 本地饱和 3-Tier `GPU→CPU→PackedFileVolume SSD (SyncData)` + 异构格式转换 + 取消）**：发布 `10,784` 页、真冷 SSD `TP=2→TP=1` 乱序恢复 `66` 批（`LocalFile=78`）、`TP=2` 乱序读 `2,406` 批（`LocalHost=288`）、取消 `449w+10r`、逐字节校验 **`10,267` 页 `0` 错**；RSS `5665.2→5725.2 MiB`、`ssd_fds=2` 恒定、`quar=0, held=0`。
  - **Phase B（300s 双 Daemon RoCE v2 RDMA PD + `OMNI_FLOW_VERIFY_REMOTE_BYTES=1` + 4 阶段 Layerwise）**：`756` 轮（`RemoteDevice=672` 批/`4,150` 样本、`RemoteHost=69` 批/`70` 样本、`RemoteFile=40` 批/`34` 样本）、4 阶段 Layerwise 预发布 `staged_commit` **`605`** 次（`2,873` `staged_wave`）+ 流中 abort **`151`** 次 + 读取消 `84` 次、**`4,254` 条 BLAKE3 回执 + `5,687` 条 Host 参考 `omni_flow.layout_integrity` 回执**、逐字节校验 **`6,804` 页 `0` 错**；双端 `ssd_fds=2→2`、`quar=0, held=0`。
- **同基线全量单测与单机 H20 LLM PD CI 复测**：
  - `qwen4/pd_macro_3tier_checkpoint_stress`（300s）：`187/187 OK (130S/57L)`, `cancel=14`, `err=0`, `stall=8.9s`, `SSD=5,808 MiB`, `raw_eval=0`, `q_pg=0`, **15/15 8K offload→upload 探针全对**；仅 `M=2` 短 `multiturn` canary（`#cached-token=0` 纯重算未走缓存）触发模型对 `"session record/codeword"` 措辞拒答（`T=0`、`M=4`、`FINAL` 含 46-token 缓存命中轮均准确输出 `ORBITAL-99`）。

### 3.1.3 2026-12-19 基线 `ab47eca2a` / `b4358b73d` + `TierGroup` `reclaim_ticket` 唤醒修复全覆盖实测

- **双机 4×H20-3e RoCE v2 RDMA 10 分钟 3-Tier + Layerwise 压测（4/4 PASS，`err=0, q_pg=0, raw_eval=0, failures=[]`）**：
  - `pp2_to_tp2`: `291 OK (160S/131L)`, `cancel=18`, `stall=6.0s`, `SSD=5832 MiB`, `canaries=True`, `probes=12/12`;
  - `dpa2_to_cp2`: `590 OK (373S/217L)`, `cancel=25`, `stall=5.5s`, `SSD=5832 MiB`, `canaries=True`, `probes=15/15`;
  - `cp2_to_dpa2`: `457 OK (227S/230L)`, `cancel=23`, `stall=3.5s`（修复前 `8.1s` / 33.3s 死锁 `err=1`）, `SSD=5832 MiB`, `canaries=True`, `probes=12/12`;
  - **Qwen4-35B-A3B 2 节点 1P1D (`TP=2→TP=2`, 8K Macro + 3-Tier CPU/SSD + RoCE v2 RDMA)**：`check_http.py --check-long-fallback` **PASS**（9/9 + 长文回退冷/热命中，`42` 条 RDMA `omni_flow.transfer_batch` 实证）。
- **逐字节 H20 GPU + RoCE v2 RDMA 校准与 10 分钟长稳压测（5/5 PASS，`759.1s`，`0` 错 `0` 泄漏）**：
  - Phase A（300s）：`10,380` 发布、`10,597` 页逐字节校验 `0` 错、`LocalFile=44 / LocalHost=326`、`ssd_fds=2`；
  - Phase B（300s）：`736` 轮 RDMA PD、`589` 次 4 阶段 Layerwise `staged_commit`（`2,797` `staged_wave`）+ `147` 中途 abort、`4,144` BLAKE3 + `5,541` `omni_flow.layout_integrity` 回执、`6,636` 页逐字节校验 `0` 错；

### 3.1.4 2026-12-19 死锁 / 极端低容量 / 超时断连全面加固回归实测

- **Rust 单元测试全绿**：`omni-native-runtime --features io` **`164/164`**、`omni-flow-data-flow-v2 --lib` **`1,805/1,805`**、`preload_receiver` **`25/25`**、`omni-flow-control-core` **`595/595`**、`omni-flow-llm-engine` **`273/273`**（含 6 项新增死锁/超时/keepalive/3-tier/staging 回归单测）。
- **H20 GPU + RoCE v2 RDMA 逐字节校准与极端低容量超时混沌压测**：
  - `test_native_distributed_tiered_layerwise_soak.py -k "not sustained"`：**4/4 PASS**（`137.4s`，BLAKE3 + `omni_flow.layout_integrity` 全绿）。
  - 新增 `test_native_low_capacity_and_timeout_chaos.py`（L1=8 / L2=8 / L3=12 超紧 3-Tier、8 并发发布/远端乱序拉取 + 30% 短超时取消 + 4 阶段 Layerwise Abort，45s）：**PASS**（`pub_ok=594`, `decode_ok=1,255` 逐字节校验 `0` 错, `timeouts_cancels=123`, `lw_aborts=70`, `max_op_s=1.01s`, `recovery_s=0.22s`, 双端 `quarantined_pages=0, held_references=0`）。
- **端到端 H20 PD CI & 双机 RDMA 复测**：
  - `qwen4 / pd_macro_3tier_checkpoint_stress`（300s）：**PASS**（`184 OK [125S/59L]`, `cancel=14`, `err=0`, `max_stall=7.9s`, `SSD=5,808 MiB`, `raw_eval=0`, `canaries=True`, `probes=True`, `0` 日志异常）。
  - `deepseek_v2_llm_only / local_pd_concurrency`：**3/3 子任务 PASS**（`gsm8k=0.6719`, `mmlu_pro=0.3359`, `pd_load=512/512`, `7.790 req/s`, `TPOT P50 6.66ms`, `TTFT P50 152.85ms`, `0` 日志异常）。
  - 2 节点 4×H20 RoCE v2 RDMA `cp2_to_dpa2`（300s）：**PASS**（`217 OK [105S/112L]`, `cancel=11`, `err=0`, `q_pg=0`, `max_stall=3.8s`, `SSD=5,832 MiB`, `raw_eval=0`, `canaries=True`, `probes=True`）。

### 3.1.5 2026-12-19 ~ 12-20 Session Hold / PeerSession / 角色转换与调度器死锁根治及配置收敛（分支 `feature/role-conv-cache-aware-20261214`）

- **关键死锁 / Hang 与 Fail-Closed 根治（15 项）**：
  - `serve_peer_session_read` `ProducerOutcome::Unknown` 路径先 `drop(outgoing_guard)` 再调用 `teardown_peer_session_key`（根除 100% 永久自死锁），并为 `teardown_peer_session_key` 增加 `wait_io_drained_timeout(PEER_REMOTE_READ_TIMEOUT)` 超时安全 quarantine 兜底。
  - `Sessions::{evict_idle_for_capacity, reset_execution, quiesce}` 改为 detached `Task::spawn_background` + `promise` + `catch_unwind`，`rewind_private_tail` 增加 RAII 清理守卫，`sweep`/`evict_idle_for_capacity` 对 `Ok(false)` 复位 `reaping`，消除调用方取消即永久 hang `release_scoped`/`Sessions::close` 的隐患。
  - 角色转换 / `retire_registration` 先销毁涉及待退休池的 `PeerSession` 并通知远端对端，`retire_pool_replicas` 清理目标池上空闲 `staged_reservations` / `staged_sources` 与 `handoff_protections` 并 `reap_publications()`，根除角色转换时被 15s–86400s TTL 阻塞的回收失败。
  - 修复 `PeerSessionBinding::release` 提前置位、PeerSession `CommitSync` 失败未快速破环、`acquire_peer_session` 无界 `wait_materialized`、PeerSession prepare 缺失空闲驱逐与失败泄漏、`negotiate_capacity` 服务端/客户端无超时死循环、`preload/source.rs` 远端 ACK 静默挂死、`registry.rs` Redis 串行回收无熔断、`ExternalKvStore` 停机同步刷 4096 队列与 lease 无界持仓，以及客户端 4 处 `cancel_producers` 持锁 `Busy` 死循环。
  - 修复 `CapacityEvents::wait_worker_changed_async` / `worker.rs` 停机与工作接力丢唤醒（引入 `worker_wake_{all,fast}_rev` 单调计数、在 `enable()` 前检查防旧观察者窃取 `notify_one()` 许可、`notify_workers_all()` 递增唤醒代数）；修复 `TierMaintenance::demand_stalled` 在上游 L1 分配 `Executing` 间隙被误清导致 3 层 L1 饿死（改用 `[ticket, reclaim_ticket]` 自动失效并跳过向已 `demand_stalled` 温层的无效 offload）；修复 `prefix.rs` rediscover 过度将瞬态 `Transfer` 写入 `excluded_exact` 且 `require_complete_request` 未按 `last_rediscover_error` fail-closed 的缺陷。
- **超参数收敛、配置易用性与规范升级**：`limits.rs` 由 `94` 个去重精简为 `48` 个高内聚常量；删除死常量 `MAX_ANCESTRY_PRODUCERS` 与死配置 `ExternalKvConfig::max_inflight_writes`；统一 `DIRECT_IO_ALIGNMENT`/`MAX_IOV_COUNT`/`TIER_RPC_ACTIVITY_QUIET_WINDOW`/`PRELOAD_DELIVERY_DRAIN_TIMEOUT`/`RECLAIM_HOTNESS_TOUCH_THROTTLE`；为 `ServiceConfig`/`RemoteConfig`/`TransferLimits` 补齐 `#[serde(default)]` 次级默认值；支持规范键 `global_params_{cpu,ssd}_ratio`（兼容 `*_radio` 别名并互斥校验）；为 `PrefixCostConfig` 提供 `profile: "disabled"|"auto"|"static_rdma"|"conservative"` 轻量预设与局部覆写；升级 `.agents/skills/omni-flow-pr-review/SKILL.md` 新增死锁/Hang/故障注入强制审查清单并同步更新 `CONFIGURATION.md` 与 `SCHEMA_V2.md`。
- **实测验证（H20 `10.238.143.114` + 新编 Release Native Overlay）**：
  - Rust 全量单测与集成：`omni-flow-llm-engine --lib` **`279/279`**、`omni-flow-data-flow-v2 --lib` **`1,816/1,816`**（`three_tier_demand_evicts_l1` `50/50`、`ample_capacity_cow` `30/30`）、`relaxed_metadata` **`40/40`**（1 ignored）、`peer_session` **`12/12`**（含双 daemon Mooncake TransferEngine `Unknown` 断连不自死锁 + 角色转换 `retire_registration` 全链路）、`service_process::registration_retirement` **`PASS`**、`preload_receiver` **`25/25`**、`remote_async_admission` **`4/4`**。
  - Python 配置/注册/Session Hold：`test_config_v2.py` **`53/53`**、`test_native_matching_config.py` + `test_deployment.py` **`29 passed / 21 subtests passed`**、`test_management_registration.py` **`24/24`**、`test_native_session_hold_defaults.py` **`16/16`**。
  - H20 GPU + RoCE v2 RDMA 实机混沌与长稳：`test_native_distributed_tiered_layerwise_soak.py` **`4/4`** + 30s×2 长稳压测（Phase A 400 页 / Phase B 252 页 `0` 错、`146` BLAKE3 回执、`195` layout 回执、`19` staged commits、`4` aborts、`ssd_fds=2`）；`test_native_low_capacity_and_timeout_chaos.py` **`PASS`**（45s: `pub_ok=536, decode_ok=1163, timeouts_cancels=125, lw_aborts=71, max_op_s=1.24s, recovery_s=0.26s, unexpected=0`；最终 Release Overlay 30s 复验: `pub_ok=316, decode_ok=726, timeouts_cancels=76, lw_aborts=44, max_op_s=1.42s, recovery_s=0.24s, unexpected=0, quarantined_pages=0`）。

### 3.1.6 2026-12-20 全量最新基线（`ea7488ddd`..`8f51e30b8`）单机 + 双机 PD CI、3-Tier 压测与历史回归全覆盖复测

- **Rust / Python 单测与故障集成全绿**：
  - Rust：`omni-native-runtime --features io` **`166/166`**、`omni-flow-control-core` **`600/600`**、`omni-flow-llm-engine` **`280/280`**、`omni-flow-data-flow-v2 --lib` **`1,816/1,816`**、`relaxed_metadata` **`40/40`**、`preload_receiver` **`25/25`**、`remote_async_admission` **`4/4`**、`service_process::registration_retirement` **`PASS`**、`peer_session`（双 daemon Mooncake TE）**`12/12`**。
- **H20 GPU + RoCE v2 RDMA 逐字节校准、低容量混沌与 60s×2 长稳压测**：
  - `test_native_low_capacity_and_timeout_chaos.py`（45s）：**PASS**（`pub_ok=755, decode_ok=1,577, timeouts_cancels=79, lw_aborts=80, max_op_s=0.92s, recovery_s=0.10s, unexpected=0`）。
  - `test_native_distributed_tiered_layerwise_soak.py`：**4/4** 校准门禁 **PASS**（`140.0s`）+ 60s×2 长稳 **PASS**（Phase A `2,108` 发布/`2,224` 页 `0` 错/`ssd_fds=2`；Phase B `112` 轮 RDMA PD、`90` staged commits + `22` aborts、`706` BLAKE3 + `924` `omni_flow.layout_integrity` 回执、`1,172` 页 `0` 错、`ssd_fds=2`）。
- **单机 H20 1P1D PD / EPD Smoke、精度/负载 CI 与 3-Tier 300s 压测（9/9 PASS，`0` 错误，`0` 日志异常）**：
  - `deepseek_v2_llm_only / local_pd_concurrency`：**3/3 子任务 PASS**（`gsm8k=0.6719 [128/128]`, `mmlu_pro=0.3672 [128/128]`, `pd_load=512/512, 7.872 req/s, TTFT P50 150.29ms, TPOT P50 6.66ms, raw_eval=0`）。
- **双机 4×H20 RoCE v2 RDMA 分布式 3-Tier + Layerwise 压测与 Qwen4 2-Node RDMA PD（5/5 PASS，`err=0, q_pg=0, raw_eval=0, failures=[]`）**：
  - `pp2_to_tp2`（300s）：`199 OK (112S/87L)`, `cancel=10`, `stall=7.0s`, `SSD=5,832 MiB`, `canaries=True`, `probes=15/15`；
  - `dpa2_to_cp2`（300s）：`316 OK (207S/109L)`, `cancel=12`, `stall=3.9s`, `SSD=5,832 MiB`, `canaries=True`, `probes=15/15`；
  - `cp2_to_dpa2`（300s）：`259 OK (133S/126L)`, `cancel=11`, `stall=7.0s`, `SSD=5,832 MiB`, `canaries=True`, `probes=15/15`；
  - `qwen4_2node_tp2_rdma_pd`（`TP=2→TP=2`, 8K Macro + 3-Tier CPU/SSD）：`check_http.py --check-long-fallback` **PASS**（`44` 条 RDMA `omni_flow.transfer_batch` 实证，双端零异常）。

### 3.1.7 2026-12-21 `feature/qwen4-epd-roleconv-stress-20261220` Data Flow 优化审计修复、不变量文档沉淀与全量复验

- **根因修复与护栏沉淀（见 [INVARIANTS.md](INVARIANTS.md)）**：
  - `Device::strided_wave_pool` 在 `Device` 上以 `Mutex<Option<Arc<WavePool>>>` 持有共享池强引用（保持严格 DAG `Device -> Arc<WavePool> -> NativeWave -> Arc<Context>` 无环），根除 `Weak` 缓存无强持有者导致每次 strided copy 重建/销毁 `64 MiB` Pinned 内存 + `48` 条 CUDA Stream 的退化，并补充存活期复用 + 销毁期零泄漏双断言单测。
  - `io_uring::BatchIoOutcome::Fallback { mem_rejected }` 严格区分驱动拒绝直写内存（`EINVAL|EFAULT`）与瞬时/系统调用回退（`Ring::new` 失败、`ENOSYS`/`EOPNOTSUPP`），防止误置全局 `DIRECT_PINNED_IO_REJECTED` 永久毒化零拷贝路径；同步内核权威 `sq_head` 游标并消除 `coalesce_direct_runs` 冗余 `retain`。
  - `RedisMetadata::flush_pending_directory` 对已缓存的 `group_records` 对称执行 publish ACK `upsert_group_replica_if_cached` 与 withdraw ACK `remove_group_replica` 并统一递增变更代数，根除本地发布 ACK 后副本在下次后台刷新前短暂“消失”或被并发旧读覆写的竞态。
  - `TierMaintenance` / `reclaim_wave.rs` 实现进度门控 `demand_pressure_since`（已备份回收成功即无条件清零、`500ms` 满池重入宽限期）、多级链最深非终端瓶颈先退让（下游非终端全满时上游采用 `2×offload_timeout_ms`、`DEFAULT_OFFLOAD_EVICTION_TIMEOUT_MS=5000ms`），并打通 `StrictConfigModel`（`deploy/launch/config.py`）与 Ray MM Actor 环境变量白名单（`deploy/launch/launch.py`）全部 5 跳配置透传。
- **受控 A/B 实测（同 H20 GPU 0 + 本地 NVMe `512 MiB` 128×4 MiB 页，逐字节校验）**：
  - `NVMe -> CUDA`：`origin/master`（`87d99efe4`）`168.76–171.97 ms`（`2.91–2.96 GiB/s`）→ 修复版 **`79.94–80.74 ms`（`6.19–6.26 GiB/s`，吞吐 `+112%` / 延迟 `-53%`）**；
  - `CUDA -> NVMe`：`115.53 ms`（`4.33 GiB/s`）→ **`115.03 ms`（`4.35 GiB/s`，NVMe 物理写满带宽且消除 `AlignedBuf` 双拷贝）**。
- **Rust / Python 单元与集成全绿**：
  - Rust：`omni-flow-data-flow-v2 --lib` 全绿（含 12/12 新增与加固对抗单测）、`relaxed_metadata` / `preload_receiver` / `remote_async_admission` / `service_process::registration_retirement` / `peer_session` **`14/14`**、`omni-flow-control-core --lib`、`omni-flow-llm-engine --lib`、`omni-native-runtime --features io` **`166/166`**。
- **H20 GPU + RoCE v2 RDMA 混沌、3-Tier 长稳、单机 PD CI 与双机 4×H20 压测全绿（`err=0, q_pg=0, raw_eval=0`）**：
  - 低容量/超时混沌（45s）：**PASS**（`pub_ok=812 [+7.5%]`, `decode_ok=1,789 [+13.4%]`, `timeouts_cancels=60`, `lw_aborts=85`, `max_op_s=1.15s`, `recovery_s=0.12s`, `unexpected=0`）。
  - 3-Tier 格式转换与 Layerwise 校准（**4/4 PASS**）+ **10 分钟（300s×2）逐字节长稳**（**PASS**）：Phase A `10,000` 发布/`10,129` 逐字节校验 `0` 错（`LocalFile=72, LocalHost=115, LocalDevice=2,726`, RSS `5,672→5,725 MiB`, `ssd_fds=2`）；Phase B `746` 轮 RDMA PD、`6,724` 页 `0` 错（累计 **`16,853` 页零错**）、`4,199` BLAKE3 + `5,615` `omni_flow.layout_integrity` 回执、`597` staged commits + `149` aborts + `82` read cancels、`RemoteDevice=4,096 / RemoteHost=69 / RemoteFile=34`、双端 `ssd_fds=2`。

### 3.2 单机 / 2 节点核心功能与精度基线（2026-12-17 ~ 12-18）

- **Qwen4-35B-A3B（SGLang 1P1D Text PD & Multimodal EPD，贪婪解码）**：
  - `gsm8k` (100/512): Standalone `0.79` vs PD **`0.79`** (`0.0 pp`)；`mmlu_pro` (100/512): Standalone `0.51` vs PD **`0.51`** (`0.0 pp`)；`realworldqa` (100/64): Standalone `0.79` vs EPD **`0.79`** (`0.0 pp`)；`mathvision` (50/1024): Standalone `0.42` vs EPD **`0.42`** (`0.0 pp`)。
  - 300s 持续高压压测（Macro 8K）：`170/170 OK`，`0` 错误，`short_ttft` P50 `762.7ms` / P99 `3,222.3ms`，`0` 原始 `EVAL`。
- **Gemma-4-E4B-it（SGLang 1P1D PD，SWA=512 + Full + 18 层 KV 共享）**：
- **DeepSeek-V2-Lite-Chat（1P1D PD CI & 2 节点 6 组跨轴矩阵）**：
  - `gsm8k` `128/128 (0.6641)`、`mmlu_pro` `128/128 (0.3594)`、`pd_load` `512/512 (7.843 req/s, TTFT P50 147.8ms, TPOT P50 6.65ms)`；
  - 2 节点跨轴矩阵 `p1d1 / ptp1dtp2 / ptp2dtp1 / dpa2_to_cp2 / cp2_to_dpa2 / pp2_to_dpa2` **6/6 PASS**。
- **Xiaomei Qwen3-Omni Realtime PD (`C=32`, 60s)**：
  - `prefill_c32`: `3,423/3,423` (`mean 67.65ms`)；`decode_c32`: `384/384` (`TTFT mean 24.33ms / P99 26.53ms`, `TPOT mean 14.88ms`)。

### 3.3 4k 节点规模 Redis 元数据容量账（`:gb:` 分桶 + 逻辑大页 `macro_page_tokens=8192`）

- 单条边界大页目录项经 LEB128 压缩后约 `10 B`（细页 64 tok/page 聚合 128 页为 1 条，写入与内存放大降低 **`128×`**）。
- 典型 4k 节点 × 每节点 200 GiB 冷热缓存 ≈ `5 × 10^7` 大页边界项，Redis 内存占用控制在 `< 2 GiB` 量级（无需集群分片即可单主+多从哨兵 HA 承载）。

### 3.4 Ascend 910B2C NPU 3-Tier CPU/SSD、多分布式拓扑、高压压测与端到端 CI 基线（2026-12-19，基线 `c1fb7e85c`）

- **NPU 硬件门禁与压测 CI 统一入口**：`bash omni_flow/ci/run_ci.sh device --backend npu --artifact-dir <NEW_ABSOLUTE_ARTIFACT_DIR> [--soak] [--stress-seconds N]`；CUDA 使用同一命令并改为 `--backend cuda`（需显式设置 `OMNI_FLOW_V2_CUDA_DEVICE`）。
  - 常规门禁覆盖：`test_config_v2.py`（48 用例）、`test_native_npu_device.py`（3 层 offload/upload、TP=2→TP=1 转换、取消围栏、SSD-first 拒绝）、`test_native_npu_distributed_stress.py`（5 项多分布式拓扑与 RoCE v2 RDMA PD 正确性门禁）及 `test_deployment.py`。
  - `--soak` 增加 GPU/NPU 共用的逐字节 3-Tier CPU/SSD、远端 RDMA、Layerwise 校准及低容量/超时 chaos 套件，日志写入 `pytest-tiered-soak.log`。
  - `--stress-seconds <N>` 隐含 `--soak`，将 NPU 原生饱和驱逐/PD、通用 3-Tier/RDMA/Layerwise 各持续阶段及 chaos 阶段设为 N 秒；报告分别写入 `stress-report.json` 与 `tiered-soak-report.json`。
  - 底层独立排障仍可调用 `bash omni_flow/data_flow/scripts/ci_native_npu.sh <ARTIFACT_DIR> [--stress [SECONDS]]`。
- **NVMe `PackedFileVolume`（`O_DIRECT` + 2-Wave Slot-Major 合并）与 RoCE v2 RDMA 吞吐实测（`SyncData`）**：
  - **H20 GPU + XFS NVMe**：64 组件 `PackedFileVolume` 将 daemon SSD FD 由 `128 → 2`；纯 `SSD → GPU` 达 **`3.42 GiB/s`**（`packed64` 128 MiB / 36.6ms）与 **`4.26 GiB/s`**（`large2` 512 MiB / 117.5ms），逐字节校验 100% 通过。
  - **Ascend 910B2C NPU + XFS NVMe**：64 组件 `PackedFileVolume` `ssd_fds=2`，纯 `SSD → NPU` 达 **`3.01 GiB/s`**（128 MiB / 41.5ms）；8×100G Mellanox RoCE v2 RDMA 波流水线（`32 MiB/wave`）256 MiB 端到端 Prefill→Decode 耗时 `112.3ms`（`2.23 GiB/s`），64 MiB `RemoteFile`（Prefill L3 SSD → RoCE v2 RDMA → Decode NPU）耗时 `27.5ms`（`2.28 GiB/s`）。
- **Ascend 910B2C 多分布式拓扑 + 双阶段高压长稳压测（`ci_native_npu.sh --stress 60`，`EXIT=0`，`27 passed / 0 failed`）**：

| 测试项 / 拓扑 | 硬件规模与传输 | 关键实测指标 | 正确性与泄漏审计 |
|---|---|---|---|
| **`TP=4 ↔ TP=2`**（3 层 L1/L2 CPU/L3 SSD） | 6 NPU / 32 组件 `PackedFileVolume` | `ssd_fds=2`，冷 SSD→TP=2 乱序 head 转换 + 反向 TP=2→TP=4 扇出 | 逐字节 `EXACT` / `quar=0, held=0` |
| **`PP=2×TP=2 → PP=1×TP=1`** | 5 NPU / 16 层分 2 stage | L3 SSD 合并 16 层 + head 反转恢复 | 逐字节 `EXACT` / `quar=0, held=0` |
| **`macro_pages=4`**（3 层 SSD + 异构 TP） | 3 NPU / `TP=2 → TP=1` | 逻辑大页跨层冷恢复 + head 乱序转换 | 逐字节 `EXACT` / `quar=0, held=0` |
| **`DP=2`**（双独立 TP=2 副本） | 4 NPU / RoCE v2 RDMA + Redis | 双向跨副本 KV 复用 | 逐字节 `EXACT` / `quar=0, held=0` |
| **双 Daemon RoCE v2 RDMA PD** | 6 NPU / `32 MiB/wave` + Redis | 256 MiB 波流水线 + 64 MiB `RemoteFile` + 跨节点 `TP=2→TP=4` + `prefix_cost` 回归门控 | 逐字节 `EXACT` / `[TRANSFER-DIAG]` 实证 / `quar=0` |
| **Phase A 高压饱和驱逐压测（60s）** | 5 NPU / L1=16, L2=16, L3=32 `SyncData` | 发布 `1,920` 页、冷 SSD 恢复 `48` 批、TP=2 读 `424` 批、注入 `79w+6r` 取消 | 校验 **`3,461`** 页 `0` 错 / RSS `5401.4→5457.1 MiB` / `ssd_fds=2→2` / `quar=0, held=0` |
| **Phase B RoCE v2 RDMA PD 压测（60s）** | 5 NPU / 双 Daemon RDMA + Redis | `301` 轮、`587` 物理 RDMA 回执（`RemoteDevice:562 / RemoteHost:22 / RemoteFile:3 / LocalHost:558`）、`33` 取消 | 校验 **`2,216`** 页 `0` 错 / 双端 `quar=0, held=0` |

- **Ascend 910B2C 端到端 LLM 推理 CI（SGLang + NPU Device Pools + 3-Tier L1/L2 CPU/L3 SSD，`check_http.py` 全量 9 请求契约：Catalog / Graph HTTP / SSE / 多轮因果 KV / 4×并发重复 / 流中取消恢复）**：
  - 已统一声明在 `omni_flow/examples/llm_only/ci/ci.yaml` 的 weekly NPU suites；通过 `bash omni_flow/ci/run_ci.sh examples --model llm_only --suite <SUITE_ID> --resource-inventory <INVENTORY>` 选择运行，模型 ID 由 `/v1/models` 自动发现。
  - 新增 weekly suites 按每个角色 `TP=1` 声明真实资源：Non-PD 使用 1 NPU，1P1D 使用 2 NPU；SGLang 复用同一配置与硬件抽象。
  - Qwen3-8B Non-PD/PD 在同一 MMLU-Pro 请求批次内采集精度、TTFT、TPOT 与吞吐，避免精度和性能重复发起推理。

| 模型与架构 | 部署形态 | NPU 卡数 | 启动就绪 | `check_http.py` 结果 |
|---|---|---:|---:|---|
| **Qwen3-4B**（Dense / SGLang） | `1P1D PD`（TP=1 → TP=1，3-Tier CPU+SSD） | 2 NPU | `55s` | **PASS**（9/9，热 SSE `0.17s`，多轮 `2+2=4→+1=5` `0.16s`） |
| **Qwen3-8B**（Dense / SGLang） | `Non-PD`（TP=2，3-Tier CPU+SSD） | 2 NPU | `134s` | **PASS**（9/9，热 SSE `0.17s`，多轮 `0.16s`） |
| **Qwen3-8B**（Dense / SGLang） | `1P1D PD`（TP=2 → TP=2，3-Tier CPU+SSD） | 4 NPU | `57s` | **PASS**（9/9，热 SSE `0.22s`，多轮 `0.22s`） |
| **Qwen4-35B-A3B**（Hybrid Linear+Full MoE + QSA + EAGLE / SGLang） | `Non-PD`（`http_tp2_npu` TP=2） | 2 NPU | `129s` | **PASS**（9/9，热 SSE `0.98s`，流中取消恢复 `1.27s`） |
| **Qwen4-35B-A3B**（Hybrid Linear+Full MoE + QSA + EAGLE / SGLang） | `1P1D PD`（TP=2 → TP=2，3-Tier CPU+SSD，`stride=64` checkpoint） | 4 NPU | `135s` | **PASS**（9/9，热 SSE `1.15s`，流中取消恢复 `1.26s`） |
