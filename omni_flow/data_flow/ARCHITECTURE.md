# Data Flow 架构设计

## 1. 设计原则与模块分层

Data Flow V2 以单进程 Rust MM daemon（`omni-data-flow-v2`）为同机物理资源唯一权威，遵循四条硬边界：

1. **存储与语义解耦**：`global_param` 物理页与元数据层只按 `(parameter, revision, schema, component, page_id)` 管理不可变定长字节页，不感知模型结构或注意力类型（Full/MLA/SWA/Linear）；序列页边界（`global_param::sequence`）与稀疏 checkpoint 契约（`global_param::checkpoint`）以纯协议子模块方式内聚在同一权威之下。
2. **物理池与预算隔离**：`global_param`（KV/状态页）、`tmp_param`（请求级临时张量）与 `weight_share`（只读权重共享）各持独立物理池与配额，互不借用。
3. **控制面与数据面分离**：控制面负责请求作用域（`RequestScope`）、权限 grant、元数据目录与调度；数据面负责 Host/Device/File/ExternalKV 物理槽位、CUDA VMM/IPC、Mooncake TransferEngine（RDMA/TCP）与 `tensor_kernels.so` 批量拷贝/重排。
4. **Rust 原生异步边界**：每次请求中的 MM 分配、加载、发布确认、前缀匹配与释放均走 Rust owned Future（`NativeCompletionPort`），禁止 Python 用 `to_thread`/executor 包装同步 IO；`client/*.py` 仅作薄参数适配与一次性启动注册。

## 2. 正交子系统

### 2.1 Memory & Transport（`src/memory/`）

- **Host 池**：POSIX shm / `memfd` 共享内存；开启设备池时在启动阶段对全部 Host 池执行一次 CUDA `cuMemHostRegister(..., DEVICEMAP)` 或 Ascend `aclrtHostRegister` 预 pin，消除运行期首次 offload/restore 的百毫秒级 pin 尖刺。
- **Device 池（CUDA + Ascend NPU 统一运行时抽象）**：通过 `src/memory/backends/device/{abi.rs,npu.rs}` 统一设备内存/流/事件/IPC 接口（受通用开关 `OMNI_FLOW_ENABLE_DEVICE_POOLS` 控制，涵盖 CUDA VMM/IPC 与完整 Ascend ACL 运行时），按模型组件对齐槽位组分配并通过 DLPack 零拷贝暴露给 SGLang；单次对齐批拷贝按 `MAX_COPY_BATCH_PAIRS`（512）自动分片，避免超过 `MAX_SLOTS=1024` 槽位上限退化为逐页拷贝。
- **File 池（`PackedFileVolume` + `O_DIRECT` + `io_uring` + GDS）**：本地 NVMe/SSD 多目录条带槽位卷（支持 `OMNI_FLOW_SSD_EXTRA_DIRS`），内置 `O_DIRECT` `preadv`/`pwritev`（含 `EINTR`/`EAGAIN`/短读安全回退）、Linux `>= 5.15` 无依赖 `io_uring` 批量执行器与 CUDA-only GDS（NPU 严格 fail-closed）。
- **ExternalKV（`external_kv.rs`）**：无状态共享冷层（POSIX/3FS），支持异步写回、容量水位与可选 TTL 回收。
- **Remote Transport（`transfer_engine.rs` / `remote.rs`）**：直接通过 `libtransfer_engine.so` C ABI 驱动 Mooncake RDMA（RoCE）或 TCP，支持零拷贝直写目标 HBM、有界 Host staging、源端 GPU strided permute 与单次请求内跨批合并。

### 2.2 Global Param（`src/global_param/`）

- **ReplicaStore（`replicas/`）**：
  - 按 `PageIdentity` + `ReplicaKey` 管理副本状态机：`Allocating -> Installing -> MetadataPending -> Ready -> Removing -> Quarantined`。
  - 严格区分物理引用计数（`SlotContent`）、请求级发布保护（`SessionPageProtection` / `handoff_protection`）与阶段性预加载预留（`StagedIncomingReservation`）。
  - 任何物理完成态未知的 IO 均进入 `Quarantined`，永不提前复用槽位。
  - 针对同一模型全部对齐组件池，通过 `pool_group` 实现原子槽位分配、整组批量采用（`adopt_inner` 单次锁/池）与整组并行回收（`reclaim_wave.rs`）。
  - **统一逻辑前缀树（`prefix_topology.rs`）与命名空间隔离逻辑大页目录（`macro_page.rs` / `macro_ops.rs`）**：
    - 在 `L1 ∪ CPU ∪ SSD` 上维护全局前缀拓扑，支持尾→头叶节点淘汰、`peel_tail_chain` 批量剥尾、跨层/同层后序级联回收（`collect_all_tail_descendants_for_set`）及 `TierEvictionPolicy::SparseBackedDemotion`。
    - 全部大页模板、边界索引与 1:1 Linear/SWA checkpoint 挂载表均按 `MacroNamespace { parameter, revision, schema }` 严格隔离，活跃挂载大页永不从模板/checkpoint 索引中淘汰，未挂载冷模板按有界 LRU（`65_536`）淘汰。
    - 边界 checkpoint 从 Host 下沉到 SSD 时经 `rebind_checkpoint_replica` 原子转移父大页保护，Host 干净释放槽位且不误逐 KV 大页；`ComponentParallelDomain.publish_owner` 接入运行时发布门控，非 `publish_owner` 冗余副本仅本地驻留不重复写 Redis。
  - **分片 Handoff 保护与 6-Tier 在线成本模型（`session_protection.rs` / `tier_cost.rs`）**：
    - `HandoffProtections` 按 `PageIdentity` 哈希分为 32 分片 + 无锁 `AtomicUsize` 活跃计数；`RuntimeTierCostTracker` 实时追踪 6 层介质（`LocalDevice..RemoteFile`）在途字节、吞吐 EWMA、波次级纯只读探索（`claim_wave_explore_tier`）与双参数（线性+二次项）抗乱序在线计算回归（仅在 `prefix_cost.enabled` 时按需上报）。
    - `LayoutSpec` 经全局 intern 共享编译后 `Arc<Layout>`，上限提升至 `MAX_COMPONENT_LAYOUTS = 65_536`。
- **Metadata（`metadata/` + `MetaStore` 抽象）**：
  - 通过 `metadata/backend.rs::MetaStore` 统一抽象逻辑元数据操作（目录查询、前缀亲和、布局目录、后台刷盘）与底层 Redis / Local 后端实现。
  - **生产默认采用 Relaxed Directory 模式**：本地读/淘汰即时推进，通过异步事件驱动后台队列（FIFO 有界波次）同步到 Redis，同时保留严格的 generation 单调围栏、provider 心跳/epoch 隔离与死节点扫描清理。
  - **紧凑组级与大页分桶 Redis 编码（`:gb:` / `:gpage:` + `:rgroups:` + `:replicas:`）**：
    - 启动/首次发布时，不可变物理池元信息驻留于 `{prefix}:replicas`（`r_<16-hex>` 与 `v:<short_id>` 已校验索引）及 `{prefix}:rgroups`（`g_<16-hex>` 模板）；
    - 细页模式下每个逻辑页仅写 **1 个** `{prefix}:gpage:<page_id>` Hash Key；生产开启逻辑大页（`macro_page_tokens=8192`）与 `:gb:` 分桶 LEB128 编码后，`< 8K` 散页零 Redis 写入、每完整大页仅写 1 条边界记录（`~10 B`/项，4k 节点 `< 2 GiB` Redis 内存），并配合 `prefix_affinity.rs`（含多机单 DP `endpoint_aliases` 归因与 session sub-macro 信用叠加）驱动 Control Flow Cache-Aware 调度；
    - 非对齐独立池（`pool_group == 0`）仍精确写逐组件 `:page:`，避免单组件驱逐导致 `:gpage:` 幽灵项。
  - **全量缓存 `EVALSHA` 与联合 Checkpoint 事务（`redis_pool.rs` / `strict.lua` / `session_publication/`）**：全部生产 Lua 脚本均经缓存 `EVALSHA` 执行（零原始 `EVAL` 传输）；稀疏状态 checkpoint 文档原子提交并采用静态有界并行 `CheckpointReadOperation` 恢复，已退休 `:checkpoint:` 按有界队列自动清理。
  - **Redis OOM 安全处理**：连接初始化强制校验 `maxmemory-policy=noeviction`；写入遇 `OOM` / `OOM_ROLLED_BACK:` 视为确定性执行前失败，干净回滚本地物理槽位，绝不误标 `Quarantined`。
- **TransferScheduler（`transfers/`）**：
  - 统一有界字节预算、优先级老化、前台优先退让、多级水位异步 offload（`Device -> Host -> File`，`LayoutMergePolicy` 支持波次合并 `reshard_batch_with_gate` 及穿透 SSD 冷备直接退休）、前缀匹配物化（`PrefixWork` 前置 `ensure_source_layouts` + 波次探索）、发布流水线（`ProducerWork`）、Layer-Wise 预加载（`preload/` 含跨机 PP single-flight 整槽预留）与并发巡检 `PeerSession` 同步（`peer_session.rs`）。

### 2.3 Sequence & Checkpoint / Tmp / Weight Share

- `src/global_param/{sequence,checkpoint}/`：序列页身份/边界规划（`sequence`）与稀疏序列 checkpoint（SWA/Linear 状态锚点）元数据与恢复契约（`checkpoint`），所有物理页统一托管给 `ReplicaStore`。
- `src/tmp_param/`：请求间临时张量输出、零拷贝交接与可选 LRU 缓存，独立容量池（见 [src/tmp_param/README.md](src/tmp_param/README.md)）。
- `src/weight_share/`：跨角色/同机只读模型权重 memfd/IPC 共享（见 [src/weight_share/README.md](src/weight_share/README.md)）。

### 2.4 Service & Client SDK（`src/service/`, `client/`）

- **Daemon IPC（`src/service/`）**：本地 Unix socket 长度前缀二进制帧，绑定 `OwnerToken`；客户端进程崩溃/EOF 时服务端自动回收其全部未释放请求与锁。
- **Rust SDK（`client/rust/`）**：分离控制面与数据面连接池、请求级批量序列化与原生重排/分配契约。
- **PyO3 扩展（`client/native/`）**：向 Python 暴露 `Client`、`NativeResources`、`NativeComputeSessions`、`NativePreloadHandle`、DLPack 零拷贝视图与无 GIL 异步桥接。
- **Python 适配层（`client/*.py`）**：薄封装配置解析、模型池注册发现与 forward/sequence 生命周期组合（见 [client/README.md](client/README.md)）。
