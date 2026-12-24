# Data Flow 运行时协议与 PD 传输契约

## 1. 统一请求生命周期（Prepare / Allocate / Compute / Publish / Release）

1. **请求作用域（`RequestScope`）**：每次图调用经 `begin_request` 建立独占作用域；所有分配、前缀读租约、producer grant 与发布回执均归属该作用域。结束/取消（`end_request_named` / `cancel_named_request`）只回收本请求所有权，并在物理 IO / CUDA stream 栅栏确认排空后才归还槽位。
2. **前缀匹配与分配（`PrefixWork` + `AllocationGroup`）**：
   - 先本地查热池与冷层（`Host`/`File`/`ExternalKV`），再通过 Redis `:gpage:` 目录发现远端 Ready 副本；
   - `PrefixWork` 遇临时容量不足进入 FIFO `capacity_parked` 等待时，释放已持读租约与本地 pin 但保留已发现候选集，唤醒后仅复检本地驻留、避免重复 Redis 发现；
   - 读命中页返回只读 `read_slots`，部分命中尾页分配 `cow_slot` 并由 MM 完成有界字节拷贝，新增 token 分配 `private_slots`。
3. **计算期权限与物理围栏（`ForwardProducerGuard` / `ForwardWorkerGuard`）**：
   - 引擎计算前通过 `prepare_forward` 取得受权限保护的槽位 grant；计算完成记录实际 CUDA stream（`record_completion` / `record_completion_async`），MM 原生等待真实 GPU event 完成后才允许发布或释放私有槽位。
4. **异步发布与本地复用行为**：
   - Prefill/Decode 仅对**本请求新写入的私有完整页**（以及终态尾页，若启用 `publish_final_tail`）提交异步发布；**已经存在且本地复用的只读命中页（`read_slots`）不会重新发布**，同一逻辑页在同一物理槽位上重复 adopt 也会在 `ReplicaStore::adopt_inner` 走 `reuse_ready` 直接复用租约而不重复写 Redis。
   - 这是因为 Data Flow 元数据目录键（`:gpage:` / `:page:` / `:replicas:` / `:rgroups:`）**刻意不设 Redis Key TTL**（`strict.lua` 与 `registry.lua` 显式拒绝 `PTTL >= 0`），副本有效性完全由物理驱逐撤回（`withdraw`）与 provider 心跳/epoch 围栏（`cleanup`）维护，不存在因 TTL 过期需要“重发布续期”的语义。
   - 请求结束前统一校验全部发布回执；取消或失败仍严格遵守真实 IO 栅栏。

## 2. 纯 `L1Block(P)` 布局与 `PageStripe` 契约

- Data Flow **已彻底移除 token 级交错（`L1Cyclic`）与 4K/8K 大页折叠（`MacroArena`）**。
- 全部物理存储统一为 **纯 `L1Block(P)`**：每个逻辑页 `page_id` 恒定承载连续 `P` 个逻辑 token（由引擎与 Prefill/Decode 共同约定的 `page_size`，如 64 或 128）。
- **DCP / KVP（Context / KV Parallelism）页级切分**：
  - 物理存储维持 `L1Block(P)` 细页不变的同时，元数据与驱逐支持按可配置逻辑大页（`macro_page_tokens=8192`）收敛，远端大页命中通过 `is_dynamic_slot_lookup()` 在源端按细页动态解析真实 `(slot, gen)`；单 DP 跨机 split-DCP（任一 MM 仅持有 `0..stride` 真子集）经 `has_complete_local_stripes_for` 确定性回退细页发布，单机逐 rank DCP 经 `record_and_try_assemble_local_stripe` 汇聚至唯一全局边界 `macro_page_id`；`live_mm_endpoints` 远端兜底严格门控在 `require_complete == true` 且按波次（`8` 节点/波、上限 `32`）命中即早停。
  - 支持 Hi-Sparse / 异构 CPU L1 层的 `TierEvictionPolicy::SparseBackedDemotion`。
- **混合注意力（Full / SWA / Linear）对齐**：
  - Full Attention、Sliding Window Attention（SWA）与 Linear/GDN 状态页的并行域由 `DistributedParallelTopology` 与 `ComponentParallelDomain` 统一表达（含多机冗余 KVP `kvp_replica`、跨机 strided `replica_stride` 多 head 切分及拓扑无关语义 head slice 命名）；
  - SWA/Linear 稀疏状态通过 `sequence_checkpoint` 以对齐多字段池 + 联合 checkpoint 文档持久化，调用方直接透传 KV 链计算的 `boundary_macro_page_ids`（零重解析、支持多模态/加盐 `page_id`），在 `MacroDirectory` 按 1:1 边界挂载，且开启 `prefix_cost` 截断时自动将 `cut_alignment_pages` 对齐到 `lcm(cut_align, macro_pages)`。

## 3. 跨节点 / 跨拓扑 PD 传输映射

所有分布式维度（单机/多机 × `TP` × `PP` × `DP` × `DCP/KVP` × `Full/SWA/Linear`）统一为两层正交坐标：

1. **存储身份层**：
   - **PP 跨机**：不同 PP stage 持有不相交的组件子集（如 stage 0 持 `layer 0..13`，stage 1 持 `layer 14..26`），按组件自动路由到对应 MM，互不重排。
   - **DP / 多副本（2P2D / 1P3D / 3P1D）**：不同 DP 组或 Prefill 副本构成独立副本组，拉取时择优选择健康副本，绝不混拼。
   - **TP 跨机**：同一组件按 `slice_axes`（KV heads）切分；当 `kv_heads < tp_size` 时多 rank 构成同语义副本，接收端自动去重选一。
   - **DCP/KVP**：按逻辑 `page_id` 归属（`page_idx % dcp_size`）路由，天然无跨 rank 拼页。
2. **重排执行策略（`ReshardPlan` / `remote_materializer.rs`）**：
   - **Direct（零拷贝 RDMA 直写 HBM）**：源分片布局与目标一致（如 `TP2 -> TP2`、`PP2 -> PP2`、`DPA2 -> CP2`、`DCP1 -> DCP2` 等），直接 RDMA 写入目标显存，零 staging 拷贝（`copy_ms P50 = 0.00ms`）。
   - **Sender Permute**：单台源机覆盖目标矩形分片时，在源端 GPU 经 `omni_flow_strided_copy_v1` 压缩重排后直发，节省网络带宽。
   - **Receiver Permute**：单页需跨多台源机拼装时（如多机 `TP2 -> TP1`），源端原样发至接收端 Host staging，由接收端 `BoundPlan` 一次性合并写目标显存。

## 4. 方向门控 Layer-Wise Staged Preload

- **方向门控**：仅在正向 `Prefill -> Decode` 订阅链路开启分层流式传输；反向 `Decode -> Prefill` 反馈订阅不走 layer-wise，且屏蔽只读前缀回声、`BelowL1` 仅绑定已注册反馈层的组件。
- **源端流式触发（`StageProgressEmitter` + `StagedPrefillSession`）**：
  - 通用排除非写入的 KV-shared 上层（`layer_id >= num_hidden_layers - num_kv_shared_layers`）；
  - 每完成 `OMNI_FLOW_STAGED_PRELOAD_LAYER_STRIDE` 层（通过 CUDA event 非阻塞确认），经直连控制面发送紧凑 stage wave，在未完成全部层前即触发 Decode 端异步 RDMA 拉取；
  - 最终 `commit()` 将 `commit=true` 合并到最后一个刷出 stage，并与完整页发布保持一致。
- **接收端整槽预留与前台接管（`StagedIncomingReservation` + `StagedStreamBuffer`）**：
  - 首次 stage 到达时按全组件对齐整槽预留（与正式 `Ready` 池隔离管理），每波到达刷新 `STAGED_STREAM_IDLE_TTL`（3s 滑动超时）；
  - 跨 IP PP stage 并发到达同一逻辑页集合时经 `acquire_staged_reservation_slot`（`tokio::sync::watch` single-flight）串行分配一次整槽并共享复用，消除 TOCTOU 竞态；乱序到达的 `commit=true` 与最后层波次通过 `commit_seen` 可交换汇合；
  - Decode 前台到达时直接接管已落盘层（并经 `merge_disjoint` 合并 chunked-prefill 多分块预留），解除 preload 超时托管，剩余未到层无缝补拉，实现 **零 Miss、零重复拉取**；
  - 容量吃紧被跳过或被前台接管的流置 `skipped=true`，后续到达的同流 stage 立即跳过，消除 `freed=0` 空扫抖动。
- **Handoff 保护与释放**：
  - 在开启远端 peer 传输（`has_remote_handoff()`）或同 MM 多 GPU 共享 PD 场景（`has_peer_handoff_pool()`）时，Prefill 发布页受 `HANDOFF_PROTECTION_TTL`（默认 `15s`，`LookupPages` 活跃查询按同 owner 续期，上限 `4×TTL`）保护不被本地水位提前淘汰；
  - 全路径 preload（含 assigned `ReceiverWork`）均保持 `speculative` 保护源端 pin，待前景 Decode 消费（多波次远端物化 `finish()` 确认后，或 100% 本地命中预加载页时经 `preloaded_remote_handoffs` 溯源）通过有界 `HANDOFF_ACK_MAX_INFLIGHT=64` 异步发送非笛卡尔 `AckHandoffExported` 立即释放 Prefill pin。

## 5. 对称 `PeerSession` 同步

- 针对需要会话内多轮实时同步的 PD 场景（如 `xiaomei_qwen3_omni`），提供基于 `(session_id, page_idx)` 的对称 `PeerSession` 状态机：自动按订阅者建链/扩容、按页范围执行 NVLink D2D / GPUDirect RDMA 同步（支持异构 TP 重排），并在断连/崩溃/取消/TTL 到期时主动关闭对端。

## 6. 异常 Fail-Fast 与 Fail-Closed 不变量

- **Prefill 异常（Fail-Fast）**：Prefill 侧报错（如超上下文、引擎异常）立即终止当前 graph call 并广播 staged preload abort，Decode 侧零进入、零挂起。
