# 技术报告：`omni_flow/data_flow` 内存管理与数据传输子系统

> 本报告汇总 `omni_flow/data_flow` 子系统的架构与实现要点，供各计算角色（Prefill/Decode/Diffusion/Vision 等）理解其依赖的内存与数据平面。

## 1. 概览与定位

`omni_flow/data_flow` 是 Omni-Flow 分布式 LLM 推理引擎的**内存管理与跨进程/跨机数据平面**。它服务于 **Prefill/Decode 分离 (P/D disaggregation)** 架构，核心职责是：

- 为各 Worker（Prefill/Decode 角色）提供**零拷贝的临时张量交换**；
- 管理**分页 KV-Cache（global parameters）** 的多级缓存（HBM/CPU/SSD）与跨机共享；
- 通过 **RDMA（Mooncake TransferEngine）** 完成跨节点数据搬运；
- 用 **Redis** 作为分布式元数据中枢，协调“哪个节点持有哪个 page”。

代码规模约 **15.5K 行**（不含测试），采用 **C/S 架构**：服务端 `MemoryManager`（独立进程，每机一个）+ 客户端 `MemoryManagerClient`（嵌入各 Role 进程），两者经 **ZMQ IPC**（同机）/**TCP**（跨机）通信，并通过 **共享内存 + CUDA IPC** 共享物理内存。

### 模块结构

```
data_flow/
├── memory_manager.py          # 服务端集成器(集成两套池 + RPC 派发 + 共享权重)
├── memory_manager_client.py   # 客户端 RPC 封装(各 Role 进程内调用)
├── transfer_engine.py         # Mooncake RDMA 传输引擎薄封装
├── ipc_meta.py / tensor_meta.py  # 跨进程/跨机张量元数据
├── tmp_buffer_memory_pool/    # 临时 buffer 池(TmpBufferPoolMixin)
└── global_params_memory_pool/ # 分页 KV-Cache 池
    ├── paged_memory.py        # 物理分页 buffer 层
    ├── slots_manager.py       # 多级 slot 管理 + 淘汰/迁移(核心引擎, 3126 行)
    ├── meta_manager.py        # Redis 分布式元数据(2953 行)
    ├── memory_pool.py         # GlobalParamsPoolMixin(主机侧 API)
    ├── layout_meta.py         # 布局内容寻址(SHA-256 layout_id)
    └── kernels/               # 自定义 CUDA layout 转换核
```

`MemoryManager` 以 **Mixin 组合** 方式聚合两块互不相干的能力（`memory_manager.py:75`）：

```python
class MemoryManager(TmpBufferPoolMixin, GlobalParamsPoolMixin, SessionLockManager):
```

## 2. 服务端集成层 `MemoryManager`

`memory_manager.py` 只保留“集成 + 跨切面”职责，具体实现下放到两个 Mixin。关键设计：

- **ZMQ 统一路由**：`_handle_request`（`:375`）是唯一入口，按 `method` 字段反射派发到对应方法。**所有阻塞方法经 `run_in_executor` 移入线程池**，避免 RDMA 同步等待（`batch_transfer_sync_read` ~5ms）阻塞 event loop 引发连锁超时。
- **动态端口 + 服务发现**：`port=0` 动态绑定、`host=0.0.0.0` 监听全部接口（P/D 跨节点必需），启动后注册到 `ServiceRegistry`（Redis），并写入 `--info-file` 供 launcher 直读。
- **共享权重（Shared Weights）**：`alloc_shared_weight`（`:601`）实现**抢占式加载**——首个进程拿 `should_load=True` 并置 `state=loading`，写完调 `mark_shared_weight_loaded` 翻成 `ready`；后到进程**在 client 端本地轮询**，而非 server 端 `condition.wait` 阻塞，规避多副本启动时线程池占满死锁。
- **生命周期与跨切面**：`release_tmp_cache`（`:505`）按 `req_id` **同时**释放 tmp buffer 与 global params slots；`reassign_tmp_cache_refs`（`:542`）用“先加后减、无归零窗口”的引用转移，解决 DynamicBatching 合批输出的 use-after-free。

代码中大量内联 **BUG-xx 注释**（如 BUG-33 绑定 role_name 修复死节点清理、cprov 残留导致 ZMQ 超时）记录了真实生产教训。

## 3. 临时 Buffer 池 `tmp_buffer_memory_pool`

**用途**：Worker 之间传递的中间张量（激活/参数）。预留一大块 slab 切分，避免每请求新建 OS 张量。

- **分配模型**：slab 是 `[num_chunks, chunk_size]` 的 **2-D uint8 张量**，`buffer.view(-1)` 为线性全局地址空间。偏移是全局字节偏移（`chunk_idx = offset // chunk_size`）。每个 chunk 独立的 `MemoryFragmentManager` 维护**有序空闲链表**，O(log N) 的 best-fit 分配与合并 free，并防双重释放。
- **引用计数 + LRU 缓存**：`_ref_counts` 分配时为 1，`add_ref` 支持零拷贝复用，`free` 减到 0 才真正回收；`_lru_cache`（OrderedDict）支持按 `cache_key` 借用已写入块，OOM 时只淘汰 `ref==0` 的空闲块。`find_alloc_by_ptr` 用 O(log N) 反查把切片指针解析回所属块。
- **数据平面 `copy_output_to_input`**：按 **四级回退**——(a) 内联值填充 →(b) 同设备零拷贝 add_ref →(c) 同机跨卡物理 `.copy_()` →(d) 跨机 RDMA `batch_transfer_sync_read`。
- **并发**：每池单把 `threading.Lock`，`_*_locked` 系列假定持锁。
- **IPC**：CPU/SSD 走 `/dev/shm/omni_flow/*.bin` 的 `torch.from_file(shared=True)`（按文件名重建，无需传 fd）；GPU 走 `reduce_tensor` 的 CUDA IPC handle。因 mmap 各进程虚拟地址不同，`IpcMeta.server_data_ptr` 携带服务端真实地址供 RDMA 注册。

## 4. 全局参数池 `global_params_memory_pool`（KV-Cache 核心）

五个模块清晰分层：**物理 buffer → 多级 slot 管理 → 主机 API → 分布式元数据**。

### 4.1 `paged_memory.py` — 物理分页层

`PagedMemory` 为每个 `(name, device, layout)` 预分配一大张量，形状为分层布局 `(*sub_name_shape, dummy + page_count*page_size, *mid_shape, *slice_shape, *post_shape)`——外层 `sub_names_list`（如 layer）、内层 `slice_names_list`（如 K/V）。`get_slice_tensor` 按 `(sub_names, page_idx, slice_idx)` 三元组返回张量视图或 `AllocationInfo`。`get_candidate_groups` 用**集合覆盖**枚举，为“单节点布局只能部分覆盖一个 page”的场景找最小 provider 组合。`LayoutMeta` 用 SHA-256 算出 16 位确定性 `layout_id`，实现**布局内容寻址**，跨节点身份一致。

### 4.2 `slots_manager.py` — 多级 slot 引擎（最核心）

将 `page_id → slot` 映射到最多三级（**L1 GPU / L2 CPU / L3 SSD**），驱动淘汰、跨级迁移与零拷贝布局转换。

- **淘汰策略**：`TinyLFU`（Count-Min Sketch 频率 + 周期衰减）+ `MultiTierLRU`（冷→热 4 个频率档，各自 OrderedDict），`evict_candidates` 冷优先、提前退出。
- **引用计数用 `Set[str]` 而非计数器**：`SlotRef` 含 `compute_ref_ids`（请求持有者）+ 三个在途 I/O 集合（`loading_/offloading_/uploading_task_ids`）。`can_evict()` 要求四集皆空。集合带来**幂等 acquire、精准 discard、无负计数、互不串扰**。
- **零拷贝布局转换** `_ZeroCopyLayoutConverter`：L1 NHD 块栈 ↔ 通用 `(nh,1,no,nt,hd)`，优先用 KVBM CUDA 核**直接写入目标 buffer**（零额外 GPU 分配），回退 PyTorch。
- **核心 API**：`match_or_alloc`（`:2348`）是中央入口——跨级 match/upload、miss 时 alloc；`publish` 仅建映射不动引用；`free_slots`/`free_page_ids` **强制传 req_id** 做 discard；`lease` 为 RAII 上下文管理器。
- **并发亮点**：`match_or_alloc` 的 **per-page-id upload 去重**（借鉴 kvbm presence-marker）：`_upload_in_flight: Dict[page_id, Event]` 让 N 个并发同 page 请求 → 1 次真实 I/O + N−1 次内存命中（30s 有界等待后转无界，防惊群，owner 失败 waiter 接管）。`slot_writer_device`（BUG-PD-CROSS-DEV）追踪 slot 实际写入的物理卡，确保跨卡 COW 从真实源拷贝。
- **逐参数重算能力**：图中每个 `GlobalParameters` 的 `recomputable` 默认 `false`，仅可重建的 KV 显式设为 `true`。Role 同时下发 capability-name 映射与逐资源重算能力；共享 Redis namespace 的 MemoryManager 会持久登记并拒绝同名参数的能力冲突。不可重算参数的 L1 驱逐必须在 Redis 原子复验另一套完整 provider，upload 超时必须抛错；可重算参数只有在完成 fence 与安全回滚后，才可把 upload 超时作为 miss 交给调用方重算。
- **不可变 page ID**：page 一经 publish 后 bytes 不再变化；残页续写通过 COW 生成新 page ID，并在 metadata ACK 时原子更新 session page 链。旧 provider 只对应旧 ID，订阅方继续走普通 preload/single-flight，不存在同 ID 版本 reload。

### 4.3 `meta_manager.py` — Redis 分布式元数据

`GlobalParamsMetaManager` 以 Redis 为唯一真相源，协调多节点。**所有关键写用 Lua 脚本保原子，读用 Pipeline 省 RTT**。Schema 在 `gpmm:` 命名空间下按 `param_name` 组织（layouts / sessions / page replicas）。关键 API：`match_session_prefix`（最长公共前缀匹配，带候选组完整性校验）、`publish_pages_complete`（注册 `ip:port` 为完整 provider）、`get_page_providers`（按优先级选候选组，可加引用锁）、`evict_pages`（**三层保护**：副本使用锁 plock + session running 锁 + 候选布局完整性，Lua 内重确认闭合 TOCTOU）。`_node_watch_loop` 用 `dead = all − alive` 加去抖清理死节点。**无需进程内锁**——正确性全靠 Lua 原子 + 幂等 SADD/SETNX + 惰性过期锁。

### 4.4 `memory_pool.py` — `GlobalParamsPoolMixin`（主机 API）

把 slots、paged memory、transfer engine、meta server 串起。关键路径：`alloc_global_params`（建 PagedMemory 并注册 RDMA）、`get_global_params`（信号量限流 + token 级首尾页裁剪）、`append_to_global_parameters`（写入/COW，含 BUG-27/36 残页 `partial_in_place` 逻辑）、`batch_copy`（跨节点 RDMA 拉取，用 `search_for_transfer`/`free_for_transfer` 括住）、**preload 流水线**（fire-and-forget 队列 → 派发线程 → 线程池 → 批量订阅者通知）。残页发布新 page ID 后与普通新页共用同一 preload、presence 和 transfer scheduler 路径。`sync_global_params_page_count` 两阶段协商 P/D 共同 `page_count = min`，防 prefill 较大尺寸溢出 decode buffer。

### 4.5 kernels — 自定义布局转换核

在**块栈**（`nl*no` 个分散 `[nt,nh,hd]`）与**通用**（单块连续 `[nh,nl,no,nt,hd]`）间转换，使 page 下沉低层级时变成一次连续 gather。`tensor_kernels.cu` 提供模板化 CUDA 核（block↔universal gather/scatter、`cudaMemcpyBatchAsync`、向量化对齐拷贝）；`build_kernels.py` 用 nvcc 多 arch 编译胖二进制；`stubs.c` 为 CPU-only/CI 机提供 `abort()` 桩 + `is_stub_build()=true`，Python 包装层据此**透明回退到 PyTorch 实现**。私有 copy stream 会显式等待 source/destination current stream，并在全部 copy stream fence 后才提交 slot metadata。

## 5. 客户端与传输引擎

- **`MemoryManagerClient`**：同步 RPC（`_send_request_direct_sync`），thread-local 缓存 DEALER socket 规避 libzmq 竞态。文件头部 docstring 完整描述了 **Tmp Buffer 7 步流程**和 **Global Params（初始化/Prefill/Decode/清理）生命周期**。Prefill 主路径：`acquire_session_running` → `match_session_prefix` → `add_session_subscriber` → `alloc_global_params_by_page_ids` → `append_to_global_parameters`；Decode：`alloc_global_params_page_for_decode` → `publish_global_params` → `get_global_params`。
- **`TransferEngine`**：封装 Mooncake RDMA。Global Params 按 page 行边界分块注册；Tmp Buffer 保持单个连续 allocation、按配置上限分块注册，并把 producer MR 边界写入 `TensorMeta`。接收端在提交 batch 前同时按 source/target MR 边界拆分逻辑 copy，保证 Mooncake 0.3.5 的每个 transfer item 都完整落在单个注册区。传输异常直接抛错并记录 `ERROR`，避免失败被包装成成功后产生 0 字节 KV 或静默数据损坏。

## 6. 测试

`run_all_data_flow_tests.sh` 串行跑 10 个 `test_*.py`（P/D key 对齐、transfer engine pair、shared weight、memory manager、tmp pool、meta manager、paged memory、layout kernels、slots manager、global params pool），每个 20 分钟超时，区分 PASS/SKIP/TIMEOUT/FAIL。`bench_manager.py` 用 64 线程压测 meta-manager 全生命周期，报告 p50/p95/p99 与 publish 吞吐。

## 7. 设计主题与评价

**优点：**

- **统一的 Set-based 引用计数**（compute + 3 个 I/O 集）实现幂等、可审计、无负数的引用管理。
- **零拷贝贯穿**：CUDA IPC、`/dev/shm` mmap、目标指针直写 CUDA 核、四级数据平面回退。
- **借鉴 kvbm** 的 TinyLFU、MultiTierLRU、presence-marker 去重、RAII lease。
- **原子性纪律**：进程内靠锁/条件变量/Event，跨节点靠 Redis Lua + 双确认抗 TOCTOU。
- **内容寻址布局**（SHA-256 layout_id）让跨节点缓存共享无歧义。
- 大量 **BUG-xx 注释**沉淀生产经验，凸显 P/D 分离下的真实坑（端口残留、跨卡写入、ZMQ 超时降级）。

**可关注的权衡/技术债**（代码中坦诚标注）：

- alloc 临界区过长，持锁期间做 RDMA 注册；全量广播注册循环——均为已知性能 TODO。
- 单文件体量偏大（slots_manager 3126 行、meta_manager 2953 行），理解成本高。
- 强依赖 Redis 与 Mooncake，部署/容错复杂度集中在元数据层。

总体上，这是一个**为 P/D 分离 LLM 推理量身定制、工程成熟度高**的多级 KV-Cache 与数据传输子系统：分层清晰、零拷贝优化深入、并发与分布式一致性处理细致，且通过密集的 bug-fix 注释体现了显著的生产打磨。
