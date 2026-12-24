# Data Flow 正确性与性能不变量手册（优化准入护栏）

本文档定义 `omni_flow/data_flow` 在内存生命周期、硬件异步 IO、分布式元数据缓存、多级存储驱逐与配置透传上的**不可破坏不变量**。所有性能优化、数据结构压缩、并发重构与新特性在合入前必须逐项自查，避免“修复一处引入次生退化或隐蔽死锁”。

架构设计见 [ARCHITECTURE.md](ARCHITECTURE.md)，协议见 [PROTOCOLS.md](PROTOCOLS.md)，配置见 [CONFIGURATION.md](CONFIGURATION.md)，实测排障见 [OPERATIONS.md](OPERATIONS.md)。

---

## 1. 硬件资源所有权与生命周期 DAG（严禁循环引用与热路径重建）

- **强引用拓扑必须是严格有向无环图（DAG）**：
  - `Device` → `Arc<WavePool>` → `NativeWave` → `Arc<Context>`。
  - **禁止**在 `Context` 上持有 `Arc<WavePool>`（会与 `NativeWave -> Arc<Context>` 形成 `Arc` 强引用环，永久泄漏显存/Pinned 内存与 CUDA/NPU Stream）。
  - **禁止**用进程级 `static OnceLock<Mutex<HashMap<_, Arc<WavePool>>>>` 持有强引用（会跨设备销毁/测试隔离永久泄漏）。
  - **禁止**只依赖 `WavePool::shared_for_context` 的 `Weak` 缓存而不由 `Device`（或显式 owner）持有至少一个 `Arc<WavePool>`；否则无并发重叠时每次调用结束即析构池，下一次调用被迫重做 `16 × 4 MiB cuMemHostAlloc` + `48 × cuStreamCreate`（数十至数百毫秒级严重退化）。
- **反回归单测强制要求**：凡涉及 `Weak` 共享缓存或对象池复用，单测**必须同时断言两段生命周期**：
  1. 释放调用侧临时 `Arc` 后、**宿主 `Device` 仍存活时**：`weak.upgrade().is_some()` 且二次获取满足 `Arc::ptr_eq`；
  2. 销毁宿主 `Device` 后：`weak.upgrade().is_none()` 且底层释放计数归零。

---

## 2. 物理异步 IO / DMA / `io_uring` / GDS 围栏与非毒化回退

- **物理完成围栏先于回收与可见性**：
  - 任何 DMA（CUDA/NPU/RDMA）或内核异步文件 IO（`io_uring` / `pread` / `pwrite` / GDS）在收到确定完成回执前，**绝对禁止**释放、复用或覆盖 `Wave` staging、`StoragePin` 或 `AlignedBuf`。
  - 当 `io_uring_enter` 返回错误或零进展且无法确认所有已消费 SQE 完成时，必须返回 `BatchIoOutcome::Quarantined`，由调用方显式 `std::mem::forget` 隔离在途缓冲并丢弃该 ring，绝不归还空闲池。
  - `io_uring` 批量循环必须以内核权威游标 `sq_head - chunk_start_sq_head` 同步 `submitted`（含 `EINTR` 重试分支），且在部分提交场景下不得以超出在途数的 `min_complete` 阻塞。
- **异步任务取消（Drop）安全**：
  - 多波次流水线（如 `DirectPinnedWaveOp`）必须在每个阻塞 IO 闭包内独立持有 `Arc<OwnedPinnedWave>` 与 `StoragePin` 所有权，确保外层 `async fn` Future 随时被取消/Drop 时底层缓冲与 fd 仍持续存活至阻塞系统调用返回。
- **全局能力降级闩锁（Latch）严禁误伤**：
  - 如 `DIRECT_PINNED_IO_REJECTED` 等进程级静态降级开关，**只能**在目标能力返回确定性内存拒绝错误（`EINVAL` / `EFAULT`）时置位；绝不得把 `io_uring` 瞬时资源错误（`ENOMEM` / `EMFILE`）或无关系统调用回退（`ENOSYS` / `EOPNOTSUPP`）等同于驱动拒绝直写 Pinned 内存而永久毒化零拷贝路径。
- **设备上下文切换必须 RAII 还原**：
  - 如 GDS `cuFile*` 或跨卡操作调用 `cudaSetDevice` 时，必须通过 `CudaDeviceGuard` 在离开作用域（含错误提前返回）时恢复线程原有设备上下文。

---

## 3. 分布式元数据与多层缓存一致性（7 转换对称矩阵）

每当在 `LocalState` 或 `RedisMetadata::Directory` 引入紧凑索引、热缓存或二级视图（如 `group_pages` / `group_records` / `fine_to_macros`），**必须逐项验证以下 7 个状态转换对称闭合**，缺一不可：

| # | 生命周期转换 | 强制不变量 |
|---|---|---|
| 1 | **本地入队（Pending Publish / Withdraw）** | 读路径必须将 `pending_page` 叠加在所有缓存视图之上；本地撤回 tombstone 立即屏蔽远端旧副本。 |
| 2 | **发布 ACK（Publish Flush ACK）** | 若逻辑页已存在于二级缓存（如 `group_records`），**必须对称执行 `upsert`** 并递增变更代数（`directory_withdraw_epoch`），防止 `acknowledge` 清理 `pending` 后本地新副本从热缓存瞬间“消失”或被并发读覆写。 |
| 3 | **撤回 / 吊销 ACK（Withdraw / Revoke ACK）** | 必须同步移除对应二级缓存副本并递增变更代数，避免并发在途读在 ACK 后将已撤回副本复活。 |
| 4 | **缓存读填充（Read Fill）** | 仅当读前/读后变更代数一致时才可写回缓存；空冷未命中（`rows.is_empty()`）**禁止**写入 `refresh` / `group_cached`（避免后台轮询污染）。 |
| 5 | **后台异步刷新（Background Refresh）** | 必须走 `EVALSHA`（零原始 `EVAL`）、按变更代数防覆写、并将远端已全部撤回的死页彻底清理出缓存与刷新集合。 |
| 6 | **显式失效（`invalidate_cached_pages`）** | 必须同步清理一级 `cached`/`records` 与所有二级索引（如 `group_records`/`group_cached`），但保留未刷盘的 `pending` 变更。 |
| 7 | **容量淘汰与懒物化（Eviction / Promotion）** | 缓存达到上限时必须淘汰旧项接纳新项（如 `insert_bounded_map`），**禁止**达到上限后静默丢弃新条目导致永久 blackout；本地紧凑 `group_pages` 被严格租约/局部写触碰时必须完整物化到 `pages` 再执行校验。 |

- **强约束**：目录/目录刷新路径**严格禁止**新增原始 Redis `EVAL`（只允许预注册 `EVALSHA`），所有目录 Key 禁止设置 TTL。

---

## 4. 多级存储驱逐、需求传播与超时兜底反馈环

- **锁序铁律（禁止 AB-BA 死锁）**：
  - `TierMaintenance` 内部锁序固定为：`monitor` → `policies` → `merges` → `demand_stalled` → `demand_pressure_since` → `offload_timed_out`。任何读/写 helper 禁止逆序获取。
  - 持有 `PageCell` 互斥锁时禁止跨页再获取兄弟 `PageCell` 锁或 `PoolInventory` 锁。
- **进度门控压力时钟（禁止健康流量误触发超时）**：
  - `reclaim_capacity` 必须先检查已备份回收（`backed_only` / `preserve`）；**凡回收后满足 `available >= self_needed`，无论此前是否超时都必须无条件调用 `clear_demand_pressure`**。
  - 仅在受下游 offload 保护阻断且仍 `available < self_needed` 时，才启动/推进 `observe_demand_pressure`。
  - `demand_pressure_since` 记录 `(first_seen, last_seen)`，防止 100ms `tick` 在重入间隙清空满池计时，同时在池恢复空闲后立刻释放状态。
- **多级链最深瓶颈先退让（Deepest-Bottleneck-First Staggering）**：
  - 在 N 级无环分层链（如 `GPU -> CPU -> SSD`）中，若直接下游目标全部饱和（`available == 0`）且存在非终端下游（自身仍有下沉路由且未 `demand_stalled`），上游层使用 `2 × offload_timeout_ms`、最深非终端瓶颈层（如 `CPU`）使用 `1 × offload_timeout_ms`。
  - 这样 `CPU` 先释放冷页、迅速打通 `GPU -> CPU` 通道，避免 `GPU` 与 `CPU` 同刻超时导致不必要的热 KV 丢失与前缀级联删除；若 `CPU` 全被 pin 死，`GPU` 仍在 `2 × offload_timeout_ms` 硬上界内脱困，绝不死锁。
- **前缀闭包与大页一致性**：
  - 无备份直接驱逐（`backed_only = false`）必须遵守 tail-first 与 `PrefixTopology` 后序级联规则，严禁留下缺少祖先的孤儿冷后缀页；
  - 已备份下沉（`backed_only = true`）不得因更冷介质（Host/SSD）上的边界 checkpoint 无更冷备份而陷入活锁；
  - 等待满池目标的 `retire_source = true` 作业必须同时订阅 `ticket(target)` 与 `reclaim_ticket(target)`，防止读锁/handoff 释放后丢唤醒。

---

## 5. 配置项与环境变量 5 跳透传契约

凡新增或修改 Data Flow 可配置参数/环境变量，**必须一次性打通全部 5 跳**（缺任何一跳都会在 YAML Strict 校验或 Ray 隔离 Actor 启动时静默失效或报错）：

1. **YAML Schema 层**：`omni_flow/deploy/launch/config.py`（`MemoryManagerConfig` 继承 `StrictConfigModel`，`extra="forbid"`）+ 单测 `omni_flow/deploy/launch/tests/test_config_v2.py`。
2. **Daemon 配置拼装层**：`omni_flow/data_flow/deployment.py`（`build_native_config` 校验边界并序列化）+ 单测 `omni_flow/data_flow/tests/python/test_deployment.py`。
3. **Ray / 隔离进程环境透传层**：`omni_flow/deploy/launch/launch.py`（`_memory_manager_observability_env` 白名单；Ray Actor 刻意不继承 driver 环境）+ 单测 `omni_flow/deploy/launch/tests/test_precheck_capacity.py`。
4. **Rust 运行时与统一上限层**：`omni_flow/data_flow/src/global_param/limits.rs` + `service/daemon/{config,tiering,runtime}.rs`（明确优先级：`YAML 显式值 > 环境变量 > limits.rs 默认值`，并遵守 `#[serde(deny_unknown_fields)]`）。
5. **配置文档层**：同步更新 `omni_flow/data_flow/CONFIGURATION.md`（配置表、环境变量清单与 `limits.rs` 常量表）。

---

## 6. 优化与修复合入前强制自检清单

- [ ] **通用性**：优化位于共享层，零模型名/角色名/CI case 特化（遵循仓库根目录 `AGENTS.md`）。
- [ ] **默认值评估**：若改变了 `limits.rs` 或 `config.py` 的生产默认值（High 影响级），必须在目标 3-Tier / 分布式拓扑下与 `master` 做同负载 A/B 实测，确认无吞吐/命中率/精度退化。
- [ ] **对抗性单测**：新增测试不仅测 happy path，还需覆盖“存活期复用 vs 销毁期释放”、“本地写 ACK 叠加已有远端热缓存”、“正常进度清零超时 vs 多级同时饱和退让”、“`EINTR`/部分失败/取消/容量耗尽”。
- [ ] **最小回归门禁**：
  - Rust：`cargo test -p omni-flow-data-flow-v2 --lib`、`relaxed_metadata`、`preload_receiver`、`remote_async_admission`、`peer_session`、`native_device`（含 CUDA 零拷贝校验）；
  - Python：`test_config_v2.py`、`test_precheck_capacity.py`、`test_deployment.py`、`test_native_matching_config.py`、`test_hang_and_resource_recovery.py`；
  - H20 实机：低容量/超时混沌（`test_native_low_capacity_and_timeout_chaos.py`）、3-Tier 格式转换与 Layerwise 长稳（`test_native_distributed_tiered_layerwise_soak.py`）、单机/双机 RDMA PD CI 与 3-Tier 压测（验证 `err=0, raw_eval=0, quarantined=0, SSD 活性 > 0`）。
