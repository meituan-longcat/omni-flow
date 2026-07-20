# KV Cache 分层（按层）发布设计

## 背景与目标

原有 KV cache 发布是**按 token-page、整层**的：一个 page 只有等**整个前向**
（所有层）都写完后，才由 `publish_global_params("kv_cache", ...)` 发布一次
（发布点在 `omni_flow/compute_flow/llm/sglang_backend.py:{590,1271,1695}`）。

KV buffer 是一次 alloc 的一组 `PagedMemory`——每个 `(sub_name, layer)` 对是一个
独立 `PagedMemory`（如 `k_buffer/0`、`v_buffer/0`、`k_buffer/1` …），完整 layout 为
`sub_names_list=[sub_names, layer_ids]`，`slice_names_list=[head_ids]`
（见 `omni_flow/compute_flow/utils/shared_kv_and_weight.py`）。

**目标**：把发布从「整层」细化到「按 chunk / 按层」——让接收端的传输与前向计算
重叠，而不是等最后一层写完、整个前向结束后才一次性发布。这是 **prefill 阶段**的
优化；decode 保持 sglang_backend 中原有的按 page 发布逻辑。

> **两种发布粒度，由 `OMNI_FLOW_KV_PUBLISH_MODE` 选择（默认 `chunk`）：**
>
> - **`chunk`（默认，对齐 sglang PD）**：整段 prefill 前向**结束后**（`write_to_
>   request_cache`，`is_chunked<=0`）把 chunk 投递到后台 worker，worker **循环所有层**
>   一次性逐层发布 meta——与「下一个 batch 的计算」重叠。这正是 sglang PD 的
>   `send_kv_chunk → transfer_worker` 方案：PD 本身**不做**前向内按层触发。实现简单，
>   无需在 KV pool 上装 `set_kv_buffer` 钩子。
> - **`layer`（本项目自研的更细粒度 overlap）**：逐层发布任务在前向**开始**处入队，
>   worker 随每层 KV 写完的信号（`set_kv_buffer` 钩子 → `notify_kv_layer_done`）**逐层
>   发布**，与**后续层的计算**重叠；前向结束后 `finalize_kv_publish_sync` 做一次同步
>   完整发布 + 取消未发完的层。大 chunk / 层数多时，层间 overlap 能进一步压低尾延迟
>   （PD 没有实现这个，`LayerDoneCounter` 是 hicache KV *加载*专用、语义/方向都不对，
>   故自建线程级逐层信号）。
>
> **总开关**：`OMNI_FLOW_ENABLE_LAYERWISE_KV_PUBLISH`（默认开启，`=0` 关闭两种模式）。
> 两种模式共用同一后台 `_kv_publish_worker` 与 meta 侧 pprov 累加/晋升链路；区别只在
> **入队时机**与 **worker 是否等逐层信号**（`layer_gen` 是否为 `None`）。分层/分片发布
> 都只写 meta 侧 pprov（**不碰本地 slot→page 映射**，那是 role 循环同步整量 publish 的
> 职责），因此不会与后续轮次的 slot 复用竞争。

## 核心设计

### 1. 不新增 layer_ids 参数，复用 sub_names_list

「层」只是 kv_cache layout `sub_names_list=[sub_names, layer_ids]` 的第二根轴。
分层发布 = 发布 `sub_names_list=[sub_names, [str(L)]]` 这一**组合子集**。因此不额外
暴露 `layer_ids`，全程复用 `sub_names_list`——与 alloc / get_global_params 的入参
形状一致，且天然支持任意组合子集（不限于按层）。

sub_names 随模型而异（MHA 为 `['k_buffer','v_buffer']` 甚至含 scale buffer，MLA 为
`['kv_buffer']`），**不写死**：由 `RequestCache.alloc_global_params`（覆写）在申请
kv_cache 时缓存本 shard 的 sub_names 与 layer_ids
（`register_kv_sub_names` / `register_kv_layer_ids`）。

### 2. 保留完整 layout_id，元数据层加「partial-provider」集合

meta 层（`meta_manager.py`）新增 `pprov`(partial-provider) Redis 键族：
`gpmm:page:{param}:{page_id}:{lid}:pprov:{ip:port}` —— 一个 **layer/组合成员集合**。

- `publish_pages_partial(members, total_members, ...)`：把本次组合累加进 pprov；
  当某 page 的 pprov 凑齐 `total_members`（本 layout_id 的全部组合）时，由 Lua
  **原子晋升**为完整副本（写 `cprov` + `plids`，带 session 时联动写回 session
  page List），并 `DEL pprov`。
- 晋升前该 page 对下游（`get_page_providers` / `match_session_prefix` 的
  candidate_groups 校验）**不可见**——下游始终只认完整副本。
- 未晋升的 pprov 挂宽松 TTL（复用 sess_ttl），防止中断请求残留孤儿集合。

`total_members` 由本地完整 layout 推导（`_collect_local_sub_keys` 遍历所有本地
PagedMemory 的组合并集大小），**per-rank-local**，是晋升的权威阈值。

**分片发布不写 session page List**：`publish_global_params_partial` 调用
`publish_pages_partial` 时传 `session_id=None`，只做「provider 注册 + 凑齐晋升」，
不联动写 session。原因：
1. session 的完整 page 链由 **role 循环的整量 publish**（`sglang_backend`，
   CP-agnostic，写全量**连续** page）权威维护；
2. CP 下本 rank 只持有轮询过滤后的**非连续** page 子集，若在此写 session，其 index
   计算（假设 page 从 `start_len` 连续编号）会把 page 写到错误 List 下标、污染
   `total_len`。

接收端预取时二者独立：session page 链读 role 循环写的记录，provider 读分片晋升
写的 `cprov`。（`publish_pages_partial` 仍保留带 session 的能力与测试，只是当前
调用方不使用。）

### 3. 发布链路

两种模式共用后台 `_kv_publish_worker` 与 pprov 累加/晋升，区别在入队时机与是否等
逐层信号。

#### 3a. chunk 模式（默认，对齐 sglang PD）

前向**结束后**投递整段 prefill，worker 循环所有层一次性发布——与下一个 batch 计算
重叠。无逐层信号、无 `set_kv_buffer` 钩子。

```
① forward 结束：write_to_request_cache (is_chunked<=0)
     └─ _maybe_enqueue_prefill_kv_publish(omni, rid)        # layer_gen=None；CP 轮询过滤/rid 幂等
          └─ enqueue_kv_chunk_publish(...)                  # 投递整段 prefill 到后台队列

② 后台 _kv_publish_worker（daemon）：对 task 的每一层直接
     └─ publish_kv_layer(L) → publish_kv_partial([sub_names,[str(L)]])
          → MM.publish_global_params_partial → meta.publish_pages_partial (凑齐→晋升→通知)
```

#### 3b. layer 模式（自研，前向内层间 overlap）

逐层发布任务在前向**开始**处入队，worker 随每层 KV 写完的信号逐层发布，与后续层的
计算重叠；前向结束后做一次同步完整发布 + 取消未发完的层。

```
① forward 开始：read_from_request_cache_wrapper (extend/prefill 模式)
     ├─ _install_kv_layer_publish_hook(model_runner)   # 首次 forward 惰性装钩子（幂等）
     └─ _maybe_enqueue_layerwise_at_forward_start
          ├─ reset_kv_layer_progress()            # 清零已完成层 + 递增 generation
          └─ 每个 req: enqueue_kv_chunk_publish(..., layer_gen=gen)  # CP 轮询过滤/幂等

② forward 逐层写 KV：sglang set_kv_buffer / set_mla_kv_buffer 写完第 L 层
     └─（omni_flow 侧 monkeypatch 钩子）
          └─ RequestCache.notify_kv_layer_done(L - start_layer)   # 推进逐层进度

③ 后台 _kv_publish_worker（daemon）：对每个 task 的每一层
     ├─ 若本 rid 被取消 → 放弃剩余层
     ├─ wait_kv_layer(L, layer_gen)               # 阻塞到该层已写；generation 翻篇则放弃
     └─ publish_kv_layer(L) → publish_kv_partial([sub_names,[str(L)]])
          → MM.publish_global_params_partial → meta.publish_pages_partial (凑齐→晋升→通知)

④ forward 结束：write_to_request_cache (is_chunked<=0)
     └─ finalize_kv_publish_sync
          ├─ 标记本 rid 取消位 → worker 放弃未发完的层
          └─ 同步一次性发布全部层（兜底，保证完整发布/晋升）
```

**逐层信号**是 Python 线程级（`threading.Condition` + 已完成层数 + generation），不用
sglang 自带的 `LayerDoneCounter`（那是 CUDA event、给 hicache KV *加载*用的 GPU 流序，
前向**写** KV 时根本不触发它）。`set_kv_buffer` 钩子用 monkeypatch 装在 KV pool 实例上
（sglang 是 git submodule，改子模块会在 reset 时丢失）。仅 layer 模式安装此钩子。

> ⚠️ **钩子安装时机（本项目踩过的坑）**：**不能在 `init_buffer` 阶段装钩子**——sglang
> 的 `model_runner` 里 `init_buffer()`（model_runner.py:529）**先于** `init_memory_pool()`
> （:637）执行，而 `token_to_kv_pool` 到 `init_memory_pool` 才创建。若在 init_buffer 装，
> `getattr(model_runner, "token_to_kv_pool", None)` 返回 None → 钩子**静默装不上**，表现为：
> 无「installed set_kv_buffer」日志、`set_kv_buffer` 未被 monkeypatch、`notify_kv_layer_done`
> 永不触发、worker `wait_kv_layer` 一直等到 5s 超时/被 finalize 取消 → 日志
> `[kv-publish-worker] cancelled published=0/27 elapsed_ms≈3000-5000`，**逐层 overlap 完全
> 没发生**（KV 仅靠 finalize 兜底，比 chunk 模式还慢）。
> **正解：惰性安装**——在 `read_from_request_cache_wrapper`（layer 模式、**首次 forward**
> 时）调 `_install_kv_layer_publish_hook(self.model_runner)`，此刻 pool 一定已存在；幂等
> 去重（`pool._omni_kv_layer_hook_installed`）。装成功的标志是日志
> `[kv-publish] installed set_kv_buffer layer hooks on MLATokenToKVPool` +
> worker `done ... published=27/27`（而非 `cancelled 0/27`）。

> ⚠️ GPU 异步注意：`set_kv_buffer` 发起的是**异步** CUDA kernel，Python 返回时 GPU
> 写未必完成。`notify_kv_layer_done` 在 Python 返回处触发，因此 worker 可能在 GPU 写
> 完成前就发布该层**元数据**（Redis pprov）。这对元数据是安全的——接收端真正拉取该
> 层 KV（RDMA 读 GPU 显存）发生在 notify→preload→search_and_copy 往返之后，远晚于
> GPU 写完成；且 forward 结束的 finalize 同步发布再兜底一次。

### 3b. 阻塞性审计（前向线程绝不被 I/O 阻塞）

明确约定：**逐层发布绝不阻塞 GPU 前向；forward 全部完成后的完整发布允许阻塞。**

| 触点 | 所在线程 | 是否阻塞 | 说明 |
|------|----------|:---:|------|
| `set_kv_buffer → _notify_layerwise_kv_publish → notify_kv_layer_done` | **前向线程** | 否 | 仅 `threading.Condition` 锁 + int 自增 + `notify_all`，无任何 I/O/网络/Redis；锁持有仅微秒。worker 的 `wait()` 会释放锁，故前向线程 `notify` 即刻拿锁。 |
| `read_from_request_cache_wrapper → _maybe_enqueue_layerwise_at_forward_start` | **前向线程**（forward 入口） | 否 | reset（cond 锁）+ 本地 CP 过滤 + `queue.put`（无界队列，非阻塞）。真正的 MM 发布**推迟到 worker 线程**。 |
| `_kv_publish_worker`（逐层 `publish_kv_layer` → MM RPC → Redis） | **后台 daemon 线程** | — | 与前向完全解耦；阻塞也只阻塞自己。 |
| `_process_preload_task`（订阅端增量预取 → `get_global_params`） | **MM 侧后台线程池** | — | 在 MemoryManager 进程的 preload 线程池执行，与前向无关。 |
| `write_to_request_cache_sample → finalize_kv_publish_sync` | 前向后（sample 之后） | **允许阻塞** | 一次同步 MM RPC（一次发全部层，非 27 次）。按约定，完整发布可阻塞。 |

结论：前向线程上的两处触点（`notify_kv_layer_done`、`_maybe_enqueue_*`）都只做内存态操作 + 入队，**无同步 MM/Redis 调用**；所有网络发布都在后台线程。逐层路径对 forward 零阻塞。

### 4. 接收端（订阅者）：receiver 驱动的逐层增量 preload

**组合键 = 层轴 × head 轴 联合三维**：kv_cache 完整 layout 是 `sub_names_list=[sub_names,
layer_ids]`（层轴）× `slice_names_list=[head_ids]`（head 轴，TP 分片）。combo-key 编码为
`sub段\x1f层\x1e head段`（`\x1e` 分隔 sub 段与 slice 段，`\x1f` 分隔轴内取值）。发布端
`publish_global_params_partial` 同时收 `sub_names_list` + `slice_names_list`，
`_sub_names_list_to_keys(sub, slice)` 展开成联合组合键；订阅端 `_collect_local_sub_keys`
遍历本地每个 PagedMemory 的 `(sub_names_list, slice_names_list)` 联合展开——**value 只存 sub
段元组**（供还原 `sub_names_list`，slice 段不进 `get_global_params` 入参，由本地 PagedMemory
身份隐式匹配）。`slice=None`（无 head 轴布局）时退化为二维层组合，向后兼容。

**完整性判定在订阅端本地账本**（不再靠发布端 pprov→cprov 晋升作为 preload 触发）：
发布端**每发一层就通知一次**（`_submit_notify` 携带本轮 `sub_keys` 联合组合键，逐层发布时
是「单层 × 本 shard head 分片」），订阅端据 `sub_keys` **增量拉取本轮新增的组合**，在本地
账本 `_preload_recv_ledger`（`{(name,session,page): {"loading":set, "loaded":set,
"cond":Condition}}`）里记账；当某 page 的 `loaded` 覆盖本地完整 layout 组合（含 head 轴）→
该 page **ready**。

**三种触发统一到同一账本 + 去重 + join**（`memory_pool.py`）：
1. **逐层通知**：`_process_preload_task` 收到带 `sub_keys` 的任务 → 求「本轮组合 ∩ 本地
   layout」中**尚未 loading/loaded** 的组合（去重跳过在载/已载）。求交即「本地是否需要」判定
   ——发布端组合含本地**没有的 head-slice** 时自动被剔除（不加载）。把需要的记入 `loading`，
   用 `_combo_keys_to_sub_names_list` **只从 sub 段**还原 `sub_names_list` 只拉这些层（本地
   所有 slice 由 PagedMemory 覆盖），完成后移入 `loaded` 并 `cond.notify_all()`。→ **前 10 层
   到了就 preload 前 10 层**。
2. **全量到来**（role 循环 `publish_global_params` / `publish_kv_full` 的整量通知，`sub_keys
   =None`）：账本对该 page 取「全部组合 − 已 loading/loaded」= 剩余，**合并成一次**拉取
   （不重复拉在载的层）——即「标记已在载、剩余整体合并加载」。
3. **真实请求（decode）**：`wait_kv_pages_ready`（decode generate 入口调，
   `sglang_backend.py`）对每个 prefix page——已 ready 立即返回；有组合在 loading 则
   `cond.wait` 等在途完成；有组合无人预取则**主动**入队一次全量 preload 再等。全部 page
   ready 后才继续 `match_and_evict`，替代原来「缺则 assert 报错」为「主动拉 + 等」。

**批处理合并**：`_submit_notify` 窗口（默认 10ms）内把同 `(name, session)` 的多层通知按
`[start,end]` 取并集、**`sub_keys` 取并集**（任一为 None=全量→吸收为 None），合并成对每个
订阅者的**单个请求**——逐层发布 27 次不会打成 27 个 HTTP。

> 说明：发布端 pprov→cprov **晋升逻辑保留**，但只用于**跨 rank candidate_groups 完整性
> 兜底**与下游 provider 匹配，**不再是 preload 的触发条件**。早期「晋升即整量通知」的设计
> （只有最后一层触发、订阅端整量拉）已被本 receiver 驱动的增量方案取代——那种做法下逐层
> publish 的提前量对订阅端零收益、退化成 page 级整量预取，等于按层实现失去意义。

> 规整子集约束：`_combo_keys_to_sub_names_list` 要求组合集能用一个 `sub_names_list`
> 的笛卡尔积精确表达（如「全部 sub_name × 若干层」）；不规整时返回 None → 该批退回整量拉
> （安全兜底）。逐层发布天然规整（全 sub_name × 单层）。

### 4b. 订阅者注册与同机跨角色 preload

**订阅集合**存于共享 Redis（`gpmm:sess:{param}:{sid}:subs`），成员编码为
`{ip, port, ipc_path, role}`（`meta_manager._encode_subscriber`）。`role` 是订阅方角色名。

**注册时机与位置**：订阅在 RoleImpl 按 session 路由、选完下游地址后注册——
`role.py:_resolve_and_register_remote_addrs`。对枚举到的**每个下游 role**，用
`ServiceRegistry.batch_get_mm_info` 反查该下游 role 的 **MM 地址**（role 心跳时写入
`omni:mm_map:{ip}:{port}`），调 `add_session_subscriber(kv_cache/history_info,
ip=下游role的MM ip, port=下游role的MM port, role=下游role名)`。graph_call 结束/异常时
`_unregister_preload_subscribers` 反注册（幂等）。

**同机多角色的关键**：部署是**每物理节点一个 MM**，同节点的 `llm` / `llm_prefill`
**共享同一个 MM 的 (ip, port, ipc_path)**。因此 publisher 排除自己**不能只看 MM 地址**
（会把同机他角色一并排除），也**不能只看 role**（不同节点可能有同名角色）。排除条件是
**(ip, port, publisher_role) 三者共同匹配**（`_should_exclude_subscriber`）：
```python
if sub_role is not None and publisher_role is not None:
    return (sub_ip, sub_port, sub_role) == (self.ip, self.port, publisher_role)
return (sub_ip, sub_port) == (self.ip, self.port)   # 旧格式/合并多角色 → 退回按地址
```
于是 `llm_prefill` 发布 kv_cache 时，同机 `llm`（同 MM 地址、不同 role）**不被排除**、
能收到 preload 通知——同机跨角色/跨 device 的 preload 由此打通。同机通知走 IPC
（`sub_ipc_path` 非空时 ZmqServer 自动选 IPC 通道），零网络开销。

> ⚠️ **排除必须用「发布方角色」而非「MM 自己的 role_name」**（本项目踩过的坑）：
> 一个 MM 服务多个角色，其 `self.role_name` 是 `"memory_manager_..."`，**永不等于**任何
> 订阅方 role。若用它做排除等于**谁都不排除**，发布方会给自己发一次冗余 preload。
> 正确做法：`publish_global_params` 的 RPC envelope 里带的 `role_name`（发布方角色）经
> `_submit_notify(publisher_role=role_name)` 透传到排除判定。批处理窗口内若合并了**不同
> 角色**的发布，`publisher_role` 置 `None`，退回按 (ip,port) 排除（保守 superset，安全）。

**只对真实 session 订阅**：`_resolve_and_register_remote_addrs` 在 startup/warmup 期以
`session_id=""` 预解析远端地址（仅挂 transport），此时 `_register_preload_subscribers`
**直接跳过**——否则会往 Redis 写一堆 `gpmm:sess:{param}::subs`（空 session）的孤儿订阅，
既泄漏又无对应 graph_call 生命周期反注册。订阅只在 graph_call 期间（真实 session_id）
建立、结束时配对反注册。

**幂等**：同 (session, 下游role) 重复注册是 Redis SADD 去重；preload 内部再按
(page, layout) 匹配一次，已存在即跳过。旧格式成员（无 role）读出 `role=None`，向后兼容。

### 4c. 三类 session_id 语义 + 两条正交轨道

publish/notify/preload 里的 `session_id` 有**三种独立用途**，别混淆：

| 用途 | 谁需要 session_id | 说明 |
|------|:---:|------|
| **provider/page 副本注册**（pprov/cprov） | **不需要**（partial 传 `session_id=None`） | 只按 (page_id, layout_id) 注册「谁持有这个 page 的完整 KV」，与哪个 session 无关 |
| **session page 链维护**（page List） | **需要**（role 循环 `publish_global_params`） | 把「session 第 N 段 token → 哪些 page_id」写进 `gpmm:sess:{param}:{sid}:pages`；**role 循环独占写入** |
| **通知订阅者**（preload notify） | **需要真实 session** | `_submit_notify(name, 真实session)` → `get_session_subscribers(name, session)` 从 Redis subs 集合找订阅者 |

**两条正交轨道**（preload 时合流）：
```
        ┌─ 轨道A：provider 可见性（谁持有该 page 完整 KV）
        │    partial → pprov 累加 → 凑齐晋升 cprov（session_id=None，与 session 无关）
publish ─┤
        └─ 轨道B：session page 链（session 第 N 段 token → 哪些 page_id）
             role 循环 publish_global_params → update_session_pages（session_id 必需）

notify（真实 session_id）→ 订阅者（Redis subs，按 session）
   → 订阅方 preload：用轨道B 解析要哪些 page_ids，用轨道A(cprov) 找 provider 拉数据
```

**为什么 partial 发布能不带 session_id 却仍完整工作**：它只负责轨道A；轨道B 有 role 循环
兜底权威写入；通知有独立的 Redis 订阅集合（按 session）。三者解耦，缺一不可但互不依赖对方
的 session 写入。

### 4d. 已审计并修复的漏洞

1. **多 device 同 MM 的 `get_global_params` 断言崩溃**：一个 MM 持有多张卡的 kv_cache
   buffer 时，`gen_page_memory_map` 对同 key 产生多个 alloc_info，旧断言 `len==1` 崩。
   修复：`_get_global_params_impl` 逐 device 处理并展平（`{slot: [alloc_info per dev]}`），
   单 device 行为不变；preload 只用其副作用（`_groupwise_slot_copy` 已把 KV 镜像到组内
   全部 device），result 本身丢弃。
2. **空 session 订阅泄漏**：startup 的 `session_id=""` 会写孤儿 subs——已在
   `_register_preload_subscribers` 加 `if not session_id: return` 守卫。
3. **排除自己用错 role（自我通知）**：见 4b 的 ⚠️——已改用 publisher_role。
4. **layer 模式钩子从未安装**（见 3b 的 ⚠️「钩子安装时机」）：`init_buffer` 早于
   `init_memory_pool`，pool 尚未创建 → 钩子静默装不上 → 逐层 overlap 完全失效、worker
   `cancelled 0/27` 白等 5s。修复：改为首次 forward 惰性安装。



## 分布式拓扑正确性（TP / CP / 多机）

RequestCache **按 rank 单独部署**，分层发布在每个 rank 上运行，各用自己的 MM
client、自己的 `omni_flow_info`（本 rank 的 slots/page_ids）、自己的本地 layout。

- **TP**（各 rank head_ids 不同 → slice_names_list 不同 → group_layout_id 不同）：
  这是**设计机制**。一个 page 只有当所有 TP rank 的 layout_id 都到齐
  （candidate_groups 完整）才算完整；`publish_pages_partial` 只把**本 rank 的
  layout_id** 在其层到齐后晋升为该 layout_id 的 cprov，跨 rank 完整性由既有
  candidate_groups 兜底。因此**每个 rank 都必须发布自己那份**（不加 rank 过滤）。
- **CP**（各 cp rank 负责不同 token 段，slot 数量约减少 cp 倍，各存不同 KV）：
  slot 的物理缩减已在各 rank 自己计算「剩余 slot」时天然完成（`page_count` /
  `get_page_count("kv_cache")` 本就是 per-rank 缩减后的值），无需在 sglang_backend
  额外处理。page_id 是 token 内容哈希，各 cp rank 的 page_id 天然不相交；发布时按
  `page_id % cp_size == cp_rank` **轮询过滤**（`_maybe_enqueue_prefill_kv_publish`），
  各 rank 只发自己的 page，无 `(page_id, layout_id)` 冲突。
- **多机**：每台机器的每个 rank 各自发布本地 shard，无需额外处理。

### 附带修复：跨机 TP 的 get_page_providers bug

发现并修复一个**既有 bug**（非本特性引入）：当 candidate group 的多个 lid 落在
**不同节点**时，`get_page_providers` 旧实现因 `common(∩provs)=∅` 误判整组不可用返回
None。修复：把「覆盖」（组内每 lid 至少有一个 provider）与「公共 provider」拆开，
coverage 判定可用性，common 仅在非空时用作单节点优选。跨节点时各 lid 用各自
provider 并分别加锁。

## 关键文件

- `omni_flow/data_flow/global_params_memory_pool/meta_manager.py`：`_pprov_key`、
  `publish_pages_partial`、两段晋升 Lua、`_compute_session_page_args`（与
  complete 复用）、`get_page_providers` 跨节点修复；subscriber 增加 `role` 字段
  （`_encode_subscriber` / `add`/`remove`/`get_session_subscribers`）。
- `omni_flow/data_flow/global_params_memory_pool/memory_pool.py`：
  `publish_global_params_partial`、组合键派生（`_sub_names_list_to_keys` /
  `_collect_local_sub_keys` / `_full_layout_sub_key_count`）、晋升即整量 notify；
  `_notify_subscribers_preload` 按 (ip,port,role) 排除自己（同机跨角色 preload）。
- `omni_flow/data_flow/memory_manager.py`：（无分层专用状态，通知/预取沿用既有）。
- `omni_flow/data_flow/memory_manager_client.py`：`publish_global_params_partial`；
  `add`/`remove_session_subscriber` 增加 `role` 入参。
- `omni_flow/control_flow/roles/role.py`：`_resolve_and_register_remote_addrs` 对全部
  下游 role 注册 preload 订阅（`_register_preload_subscribers` /
  `_unregister_preload_subscribers`）。
- `omni_flow/compute_flow/llm/request_cache.py`：`register_kv_sub_names/layer_ids`、
  `publish_kv_partial`/`publish_kv_layer`/`publish_kv_full`（chunk 模式**一次 partial
  带完整 layout 全部组合→立即晋升**，不走完整 `publish_global_params`，避免其
  session_id 断言与残页 end_len 校验）、后台 `_kv_publish_worker`、
  `_maybe_enqueue_prefill_kv_publish`（CP 轮询）、`write_to_request_cache` 接线。
- `omni_flow/compute_flow/utils/shared_kv_and_weight.py`：不动（注册在 RequestCache
  覆写里完成）。

## 语义速查

| 场景 | 行为 |
|------|------|
| 模式选择 | `OMNI_FLOW_KV_PUBLISH_MODE=chunk`（默认）/ `layer` |
| chunk 模式入队 | 前向后 `write_to_request_cache`，worker 循环所有层直发（无逐层信号） |
| layer 模式入队 | 前向开始 `read_from_request_cache_wrapper`，worker 等 `set_kv_buffer` 逐层信号 |
| 某层写完（layer 模式） | worker 发布该层分片 → pprov += 该层组合 |
| page 所有层到齐 | Lua 原子晋升 → cprov + 整量通知订阅端（**不写 session**，session 由 role 循环独占） |
| 下游匹配未晋升 page | 不可见（candidate_groups 校验截断） |
| TP：page 跨 rank | 各 rank 发各自 layout_id，candidate_groups 要求全到齐 |
| CP：page 归属 | `page_id % cp_size == cp_rank`，各发各的 |
| 订阅端收到晋升通知 | 整量 preload（buffer 启动已 alloc，写入既有 buffer） |
| prefill / decode | prefill 走分层发布；decode 保持 sglang_backend 按 page 发布 |

## e2e 实测与关键修复

在 DeepSeek-V2-Lite（MLA，单一 `kv_buffer`）单机 PD 两卡多轮对话 e2e 上实测发现并
修复了一个 KV 损坏 bug：

- **根因**：发布由后台 worker 异步执行（实测滞后约 300ms），其 `slots`/`page_ids`
  捕获于 enqueue 时刻。第二轮请求可能在 worker 尚未发完第一轮时就命中并复用同一
  slot；早期实现里 worker 会调 `slots_manager.storages[0].publish(slots, page_ids)`
  **重写本地 slot→page 映射**，与 role 循环的**同步**整量 publish 及第二轮的读取
  三方竞争，导致第二轮输出退化为重复串（"The post" ×N）。
- **修复**：
  1. 分层发布**不再写本地 slot→page 映射**（那是 role 循环整量 publish 的职责），
     只做 meta 侧 pprov 累加——从根源消除竞争；
  2. 引入 `finalize_kv_publish_sync`：整个 forward 完成后做一次**同步完整发布**，
     并**取消**本 rid 尚未跑完的逐层任务（worker 每层前查取消位），以完整发布为准。

- **对 MLA 的说明**：MLA 只有一个 `kv_buffer`，层数即 `total_members`；role 循环的
  同步整量 publish 会先把 page 写入 cprov，因此分层 pprov 累加对 provider 可见性无
  额外贡献（实测多为 finalize 一次性凑齐晋升）。分层发布的收益主要体现在**层数多、
  单层发布能与后续层计算显著重叠**的场景（需配合 `register_layer_transfer_counter`
  逐层完成信号）。

## 职责边界（为何两条 publish 路径都必须保留）

分层发布与 role 循环整量 publish **各司其职、都必须保留**：

| 路径 | 时机 | 写 session page List | 写 provider (cprov) |
|------|------|:---:|:---:|
| 分层发布（RequestCache，前向中逐层） | 早（page 各层落地即发） | ✗（`session_id=None`） | ✓（凑齐晋升） |
| role 循环整量 publish（sglang_backend） | 前向后 / decode 逐页 | ✓（**唯一**权威写入者） | ✓（幂等 SADD） |

- **session page List 由 role 循环独占写入**——它是 CP-agnostic、写全量**连续** page
  的唯一权威来源。分层发布故意不写 session（避免 CP 非连续子集污染索引）。因此
  **不能关闭 role 循环的 prefill publish**，否则 subscriber 预取时无法从 session 解析
  page_ids。
- 两条路径对同一 prefill page 的 **cprov 注册重叠是幂等 SADD**（`10.0.0.1:7000`
  重复 add 无副作用），且是**有意为之**：分层路径提前注册让订阅端尽早可见，role
  循环兜底并补齐 session。这是设计的一部分，不是可删除的冗余。

### role 循环的三处 kv_cache publish（sglang_backend.py）与残页规则

role 循环里对 `kv_cache` 的 `publish_global_params` 共**三处**，**全部发生在「本帧要收尾/退出」
的时刻，没有「中途」发布**（中途只在凑满整页时发满页，见下）：

| 位置 | 时机 | 发满页 | 发残页 |
|------|------|:---:|:---:|
| `sglang_backend.py:1312`（注册 matched prefix） | generate 入口 | ✓（`match_slots` 命中的满页写进 session redis，BUG-44） | ✗ |
| `sglang_backend.py:1746`（decode 循环 page 边界） | 每凑满一个 page | ✓ | ✗（未满页留到收尾） |
| `sglang_backend.py:606`（`_flush_pending_decode`） | **finish / cancel / early-flush** 收尾 | — | ✓（残页在此 flush） |

**残页只在收尾时 flush**：门控 `_need_early_flush`（sglang_backend.py:1962）=
`finish_normally and len(last_hash_ids)>0 and (有 decode tensor or recompute 帧 or
intermediate 帧)`。即**只在本帧结束**时才发残页——对应「要退出」的场景：
extend / recompute / decode 完成 / PD prefill 完成。**decode 进行中不发残页**，只在
page 边界（1746）发满页，符合「中途整页发布、不发残页」。

**残页截断规则** `kv_cache_publish_end`（sglang_backend.py:1829/1988/2072）：
```python
kv_cache_publish_end = prefill_len if _is_prefill_role else None
```
- **PD prefill 完成**（`_is_prefill_role`）：残页截断到 `prefill_len`，**排除 sampled
  token**，只发 prefill 前缀 KV——下游 decode 角色用 prefix-only hash 算 page_id 才能命中
  同一 slot（否则 sampled token 混入 hash → MISS）。
- **decode / 非 PD extend / recompute**（`None`）：残页**完整发布**（含刚 decode 的
  token，此时该 token 已 committed，属稳定 KV）。符合「其他情况都要发残页」。

**PD 下 prefill 与 decode 是两个独立角色、各跑一次 generate**：`llm_prefill` 结束时截断
发残页（对它就是「退出」，不是「中途」）；`llm` decode 接力是**新一次 generate**，逐 token
只在凑满整页时发（1746），未满残页留到 decode 结束才发（606）。因此不存在「prefill 完成
还要 decode 却把残页发出去」的情况。

### 分层/chunk 发布与三处 role publish 的关系（残页口径一致、无冲突）

- **口径一致**：chunk/layer 发布覆盖 prefill 段全部 `ceil(prefill_len/page_size)` 页
  （**含残页**），其 `page_ids` 来自 `all_full_paged_hash_ids`（基于 prefill hash 链、
  **不含 sampled token**）；与 role 循环 606 对残页截断到 `prefill_len` 的口径**完全一致**
  （都排除 sampled）。同一 (session, page) 的 cprov 是幂等 SADD，**不冲突**。
- **职责不同**：chunk/layer 发布 **只写 cprov、不写 session page List**（`session_id=None`），
  作用是「提前注册让订阅端早可见」；session List 仍由上表三处 role publish **独占**权威写入。
- **结论**：三处 role publish 的残页逻辑 + chunk/layer 发布 = 各司其职、口径一致、幂等叠加，
  无重复发布错页、无 KV 错位。


## 验证

### 单元测试（无 GPU / 无真 Engine，部分需 Redis）

```bash
# meta 层：分片累加→晋升、跨节点 TP provider、session 写回
TEST_REDIS_PORT=6379 python -m pytest \
  omni_flow/data_flow/global_params_memory_pool/test_meta_manager.py -q

# memory_pool mixin：组合键编码、notify 并集
python -m pytest \
  omni_flow/data_flow/global_params_memory_pool/test_global_params_pool.py::TestLayerwisePublishSubKeys \
  omni_flow/data_flow/global_params_memory_pool/test_global_params_pool.py::TestPreloadNotifyBatcher -q

# RequestCache 桥接：逐层扇出、rid 幂等、CP 轮询过滤
python -m pytest omni_flow/compute_flow/llm/test_layerwise_publish.py -q
```

### 端到端（两卡单机 PD，跨轮 KV prefix 复用）

```bash
# 1) 起 PD 服务（llm_prefill / llm 各占一卡，共享 MemoryManager）
OMNI_FLOW_MODEL_ROOT=DeepSeek-V2-Lite LOG_FILE=omni_flow.log \
  bash omni_flow/examples/deepseek_v2_llm_only/start_pd_1node.sh

# 2) 发多轮请求：round1 复用 round0 的 KV prefix，触发分层发布→订阅端整量预取
bash omni_flow/examples/deepseek_v2_llm_only/request_multi_round.sh

# 3) 校验日志（S1~S4 关键信号齐全、无 ERR 即通过）
python omni_flow/data_flow/global_params_memory_pool/verify_layerwise_publish.py \
  omni_flow/examples/deepseek_v2_llm_only/omni_flow.log
```

校验脚本核对的日志信号：
- **S1** `[kv-publish] enqueue prefill` —— 发布端 prefill 完成逐层入队（含 CP 过滤）；
- **S2** `[kv-publish-worker] done/cancelled ... published=N/M` —— 后台 worker 逐层发布进度；
- **S3** `[publish_partial] PROMOTED to complete` —— 某 page 凑齐全部层→原子晋升；
- **S4** `[preload] notify subscriber ...` —— 晋升即整量通知订阅端；
- **S5**（有订阅者时）`[preload] done ...` —— 订阅端整量预取完成。

正确性判据：round1 解码输出**连贯且与关闭本特性时一致**（KV 复用命中，未因分层
发布/预取产生错位）；`verify_*` 脚本退出码为 0。

## 遗留 / 后续

- 跨机 TP 的 `get_page_providers` 修复已包含在本次改动内，建议单独回归。
- 后台逐层发布线程为 daemon，随进程退出自动结束；`stop_kv_publish_worker` 仅供
  测试/显式清理调用。

