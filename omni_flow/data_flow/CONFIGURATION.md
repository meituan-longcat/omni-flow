# Data Flow 配置与运控参数

## 1. 部署侧配置（`resource.yaml` → `memory_manager`）

| 配置项 | 说明 |
|---|---|
| `cpu_capacity_gb` | 本节点 Host 内存池容量（开启设备池时启动期一次性 CUDA `DEVICEMAP` 预 pin） |
| `native_device_tmp_gb` | 每张设备卡上的原生 `tmp` 工作池容量（KV pool 由推理引擎启动期自注册） |
| `native_max_host_gb` | Daemon Host 侧总内存硬上限（含 KV Host 池、tmp、staging 与共享权重） |
| `global_params_cpu_ratio` / `global_params_ssd_ratio` | 模型 KV 相对热池容量的 CPU（L2）/ SSD（L3）冷层比例（`>0` 时启用对应冷层；兼容旧别名 `global_params_{cpu,ssd}_radio`，两者显式同时设置且值不同时报错） |
| `global_params_cpu_capacity_gb` / `global_params_ssd_capacity_gb` | 模型 KV 的 CPU（L2）/ SSD（L3）冷层显式容量（单位 GiB，与对应 `*_ratio`/`*_radio` 互斥；按 canonical 页字节数折算为不超过该预算的页数） |
| `global_params_ssd_path` / `global_params_ssd_durability` | 本地 SSD（L3）目录绝对路径与持久性模式（`buffered` / `sync_data`） |
| `global_param_tiers` | 按参数定制的多级冷层列表；每层可声明 `ratio` 或 `capacity_gb` / `capacity_bytes`（三选一） |
| `global_params_external_kv` | 无状态共享冷层配置：支持 `driver`（`three_fs` USRBIO / `three_fs_kvcache` 3FS vnext 原生 SDK / `posix`）、`storage_mode`（`object` / `segment` 追加段，默认 `segment_mb=256`）、`write_policy`（`on_publish` / `on_evict` / `on_request_finish` 别名 `on_decode_finish`）、`direct_device_passthrough`（GPU/NPU 双注册直通开关，`passthrough_slab_mb`/`passthrough_slab_count`）、`kvcache_library`/`kvcache_launcher_config`/`kvcache_table`/`touch_on_read`、`dedup_cache_entries` 及水位/TTL GC 参数 |
| `native_matching` | 元数据目录同步周期、缓存上限与按参数匹配策略（`require_complete`, `remote_min_blocks`, `prefix_cost`）；`prefix_cost` 支持轻量预设 `profile: "disabled" | "auto" | "static_rdma" | "conservative"` 并可局部覆写单层/重算参数 |
| `watermark_offload_enabled` / `watermark_interval_s` / `watermark_max_slots_per_task` | 水位异步 offload 开关、巡检周期（秒）与单波批大小（`1..128`）；不会淘汰受 `handoff_protection` 保护的交接中页 |
| `watermark_trigger_free_ratio` / `watermark_target_free_ratio` | 触发/停止后台水位 offload 的空闲比例阈值（自动换算为 `high_percent` / `low_percent`） |
| `offload_timeout_ms` | 容量阻塞等待下游 offload 的超时兜底（毫秒，`0..600000`，`0` 关闭，未配置时继承 `OMNI_FLOW_DATA_FLOW_OFFLOAD_TIMEOUT_MS` 或默认值 `5000`；多级链中非终端下游饱和时自动由最深瓶颈层先触发） |
| `metadata_mode` | `redis`（跨节点 PD 必选）、`local`（纯单机免 Redis）或 `auto` |
| `metadata_redis_url_env` | 可选：为 Data Flow 元数据指定独立 Redis 连接环境变量（优先于 `OMNI_FLOW_REDIS_CONNECTION`） |
| `disaggregation_gid_index` | RoCE RDMA GID 索引（如 H20 集群通常为 `7`） |
| `native_remote_max_connections` | 单 MM 跨节点远端并发连接/预加载并发上限（`1..1024`，默认 `512`） |
| `native_preload_metadata_mb` | 每条跨节点预加载通道允许保留的元数据字节预算（MiB，`0..64`，`0` 关闭预加载入口） |

## 2. 关键环境变量

- **原生二进制与库定位**：
  - `OMNI_FLOW_V2_DAEMON`：`omni-data-flow-v2` 可执行文件路径
  - `OMNI_FLOW_NATIVE_LIBRARY`：`omni_flow_data_flow_v2_native.so` 路径
  - `OMNI_FLOW_V2_TRANSFER_LIBRARY`：`libtransfer_engine.so` 路径
  - `OMNI_FLOW_DATA_FLOW_KERNEL_LIBRARY`：`tensor_kernels.so` 路径
  - `OMNI_FLOW_MM_NATIVE_LIBSTDCXX_PRELOAD`：向 MM 子进程注入新版 `libstdc++.so.6`（避免污染引擎进程）
- **跨节点 Peer 与 Layer-Wise 预加载**：
  - `OMNI_FLOW_HOST_IP`：本机主业务 IP（多网卡环境必须显式指定，防止 split-brain）
  - `OMNI_FLOW_V2_REMOTE_PEER_IPS`：可信对端 IP 白名单（逗号分隔）
  - `OMNI_FLOW_V2_PEER_TOKEN`：跨节点 MM 控制面共享鉴权凭据
  - `OMNI_FLOW_ENABLE_STAGED_PRELOAD`：`1` 开启正向 `Prefill -> Decode` Layer-Wise Staged Preload（默认开启/按图订阅方向生效）
  - `OMNI_FLOW_STAGED_PRELOAD_LAYER_STRIDE`：每个流式 stage 包含的层数步长（如 `3` 或 `4`）
- **逻辑大页与 Redis 元数据治理**：
  - `OMNI_FLOW_REDIS_MACRO_PAGE_TOKENS` / `OMNI_FLOW_REDIS_MACRO_PAGE_COUNT`：逻辑大页粒度（推荐 `8192` tokens；`0`/`1` 为细页模式），也可在 `resources.redis` 配置
  - `OMNI_FLOW_REDIS_GPAGE_BUCKETS` / `OMNI_FLOW_REDIS_GROUP_DIRECTORY`：`:gb:` 紧凑分桶哈希桶数（如 `65536`）与分组目录索引开关（默认开启）
  - `OMNI_FLOW_REDIS_MAX_MEMORY` / `--redis-max-memory`：Redis 内存上限（强制配 `noeviction` + 启动期容量预算校验）
  - `OMNI_FLOW_REDIS_APPENDONLY`：设为 `0` 可关闭纯缓存压测/生产场景的 AOF 写放大
- **设备池、SSD I/O、流控与成本自适应**：
  - `OMNI_FLOW_ENABLE_DEVICE_POOLS`：显式启用 CUDA / Ascend NPU 设备池与预 pin
  - `OMNI_FLOW_FILE_IO_ENGINE` / `OMNI_FLOW_FILE_DIRECT_IO` / `OMNI_FLOW_FILE_GDS` / `OMNI_FLOW_FILE_IO_CONCURRENCY` / `OMNI_FLOW_SSD_EXTRA_DIRS`：本地 SSD 卷 I/O 引擎（`pread`/`io_uring`）、`O_DIRECT`、CUDA GDS、异步文件并发度与多盘条带目录
  - `OMNI_FLOW_3FS_USRBIO_RINGS`：3FS USRBIO ring 数量覆盖
  - `OMNI_FLOW_RDMA_HOST_LOCATION` / `MC_FORCE_TCP`：Mooncake TransferEngine 主机本地 NUMA/位置覆盖与强制 TCP 传输开关
  - `OMNI_FLOW_REMOTE_PIPELINE_WAVE_BYTES`：跨机远端读波次字节上限
  - `OMNI_FLOW_HANDOFF_PROTECTION_TTL_MS`：覆盖默认 `15000ms` 的 PD handoff 保护宽限期（上限 `120000ms`）
  - `OMNI_FLOW_DATA_FLOW_OFFLOAD_TIMEOUT_MS`：覆盖默认 `5000ms` 的需求 offload 超时兜底阈值（`0` 禁用，上限 `600000ms`；已纳入 `launch.py` Ray MM Actor 透传白名单）
  - `OMNI_FLOW_PREFIX_COST_AUTO`：启用 6-Tier 在线带宽/计算成本自校准与前缀盈利截断
- **诊断开关**（默认关闭，性能对齐压测时按需打开）：
  - `OMNI_FLOW_SGLANG_TTFT_DIAGNOSTICS=1`、`OMNI_FLOW_TRANSFER_DIAGNOSTICS=1`、`OMNI_FLOW_VERIFY_REMOTE_BYTES=1`

## 3. 核心运控超参数收敛（`src/global_param/limits.rs`）

所有跨模块批大小、容量上限、并发度、退避与超时边界统一收敛在 `omni_flow/data_flow/src/global_param/limits.rs`（共 48 个去重核心常量，单模块内部数据结构参数就地私有化），禁止跨模块散落重复硬编码常量：

| 分组 | 常量 | 默认值 | 功能说明 |
|---|---|---:|---|
| 统一批与表上限 | `DEFAULT_PAGE_WAVE` | `128` | 标准本地页波大小（拷贝、发布、协作读、调度波、水位批上限） |
| | `DEFAULT_WIRE_BATCH_ROWS` | `256` | 标准协议/命令批大小（Redis 目录命令、RPC 批、预加载帧、分段 stage、前缀发现波） |
| | `DEFAULT_INVENTORY_LIMIT` | `4096` | 标准单 daemon 清单上限（原子驱逐行、目录刷盘、活跃订阅/主机表、发布 lane） |
| | `DEFAULT_TABLE_LIMIT` | `65536` | 标准单 daemon 索引/表上限（会话、传输记录、组件布局、PeerSession 页、冷大页模板缓存） |
| | `REQUEST_OPERATION_LIMIT` / `MAX_PUBLICATION_GEOMETRY_ROWS` | `16384` / `1048576` | 单请求操作/域上限与单次发布展开几何行上限 |
| 退避与轮询 | `RETRY_BACKOFF_INITIAL_MS` / `RETRY_BACKOFF_MAX_MS` | `10ms` / `1000ms` | 分层/发现/预加载统一指数退避上下界 |
| | `FAST_POLL_INTERVAL` / `MAINTENANCE_POLL_INTERVAL` / `RECOVERY_POLL_INTERVAL` | `20ms` / `50ms` / `250ms` | 热轮询、维护清扫与元数据恢复轮询三档节奏 |
| 回收与分层 | `RECLAIM_MAX_PARALLEL_GROUPS` / `RECLAIM_MAX_RETIREMENT_WIDTH` / `HEADROOM` | `16` / `8` / `4` | 并发回收池组数、单组退休宽度与额外预留槽位上限 |
| | `TIER_FOREGROUND_QUIET_WINDOW` / `TIER_RPC_ACTIVITY_QUIET_WINDOW` | `500ms` / `2s` | 前台引用归零静默窗口与 RPC 活动让行窗口 |
| | `DEFAULT_OFFLOAD_EVICTION_TIMEOUT_MS` / `MAX_OFFLOAD_EVICTION_TIMEOUT_MS` | `5000ms` / `600000ms` | 需求 offload 超时回退直接前缀一致驱逐的默认值与配置上限（`0` 关闭） |
| | `EXTERNAL_KV_RECLAIM_PAGES` / `RECLAIM_HOTNESS_TOUCH_THROTTLE` | `4` / `1ms` | 3FS 冷恢复单次回收页数与前缀/大页热度节流间隔 |
| 帧与缓存 | `MAX_METADATA_PIPELINE_BYTES` / `MAX_METADATA_ATOMIC_COMMAND_BYTES` | `8 MiB` / `64 MiB` | 常规 Redis pipeline 与联合 CAS 载荷上限 |
| | `REMOTE_REQUEST_FRAME_BYTES` / `PRELOAD_CONTROL_FRAME_BYTES` | `4 MiB` / `1 MiB` | 跨节点控制帧与预加载控制帧上限 |
| | `SESSION_PUBLICATION_CACHE_SESSIONS` / `PRELOAD_MAX_QUEUED_BATCHES` | `256` / `1024` | 会话文档缓存上限与预加载订阅队列最大波数 |
| 预加载与交接 | `STAGED_STREAM_IDLE_TTL` / `HANDOFF_PROTECTION_TTL` | `3s` / `15s` | Layer-Wise 波间滑动空闲超时与 PD 交接源端防淘汰宽限期 |
| | `PRELOAD_DELIVERY_DRAIN_TIMEOUT` / `PRE_EXPORTED_STAGED_TTL` | `25s` / `30s` | 请求释放时预加载交付排空上限与预发布溯源保留期 |
| | `PRELOAD_DEFAULT_IDLE_TIMEOUT` / `HANDOFF_ACK_MAX_INFLIGHT` | `300s` / `64` | 预加载接收流默认空闲超时与异步 `AckHandoffExported` 并发上限 |
| PeerSession | `PEER_CONTROL_POOL_MAX_IDLE_PER_PEER` / `KEEPALIVE_IDLE` | `16` / `30s` | 跨节点控制面长连接池大小与空闲回收时间 |
| | `PEER_SESSION_DEFAULT_TTL_MS` / `PEER_REMOTE_READ_TIMEOUT` | `60s` / `60s` | 会话租期默认值与单次远端 RDMA 读/排空上限 |
| | `PEER_FALLBACK_LOOKUP_MAX_PEERS` / `WAVE_PEERS` / `PING_CONCURRENCY` | `32` / `8` / `16` | `require_complete` 亚大页探测上限/波宽与并发 PeerSession Ping 宽度 |

## 4. Redis 部署与内存约束

- **强约束**：Redis 必须配置 `maxmemory-policy noeviction`；Data Flow 在连接初始化时强制校验，拒绝 `allkeys-lru` 等静默驱逐策略（防止丢失仍在被引用的元数据/锁）。
- **高可用多副本（`--redis-mode resource`）**：参见 `omni_flow/utils/redis_management/README.md`。每个独立物理节点运行 1 个 Redis + 1 个 Sentinel（`quorum=2`、`min-replicas-to-write 1`、`min-replicas-max-lag 5`、`appendonly yes`）；3 节点即可构成 1 主 + 2 从（3 副本）HA 拓扑，4 节点则形成 1 主 + 3 从（4 副本）。
- **内存上限建议**：启动 Redis 时应通过 `--redis-max-memory` / `OMNI_FLOW_REDIS_MAX_MEMORY` 显式配置 `maxmemory`（由 `deployment.py`、`cli.py`、`launch.py`、`start.sh` 统一透传并执行启动期预算校验），具体单 Key 内存实测与容量评估见 [OPERATIONS.md](OPERATIONS.md)。
