> 2026-09-21 调用侧迁移：公开入口已收敛为 `generate`；输入组装变为内部 hook，
> history/KV 使用 Data Flow v2 的 prepare/publish。下文旧 join/merge 与分步 MM
> 调用说明是迁移前设计。当前协议与原生实现边界以
> [COMPUTE_PROTOCOL.md](../../data_flow_v2/COMPUTE_PROTOCOL.md) 为准。

# SglangBackend `generate` 设计文档

本文档描述 `omni_flow/compute_flow/llm/llm_backend.py` 的 `generate` 数据流、
KV slot / page / publish / history 的时序与不变量、中断（pending_flush）语义，
以及它如何把独立的 history / 外部 KV 能力组合进一条主干、每个历史 bugfix 是被保留还是精简。

> **文件布局**：`sglang_backend.py` 是当前实现——`generate` 使用统一主干
> （`_HashPlan` + `_KVBookkeeper`），history 与外部 KV 分别由独立布尔能力位控制。
> 行为由 `omni_flow/compute_flow/llm/backends/tests/` 下的纯 Python 单测逐字段守护。
>
> **公共接口真相来源**：history/KV identity、strict MemoryManager facade、
> `PersistedHistorySchema`、`PageAllocationIntent`、`PageAdmissionLease` 及 legacy 对应统一记录在
> `../../data_flow/global_params_memory_pool/DESIGN.md` §8.5–8.6。本文件只描述 LLM compute policy，
> 不重复定义 data-flow wire/ownership。
>
> **Diffusion**：旧 V1 backend 已移除；当前实现见 `../diffusion/README.md`。
> LLM 与 diffusion 的 KV/权重资源仍复用 Data Flow 共享所有权协议。

---

## 0. SGLang runtime 边界

仓内 patched SGLang 不是可任意替换的 pip 依赖。共享导入引导位于
`runtime.py`，Engine 能力检查位于 `runtime_contract.py`：

1. 在任何 `import sglang` 之前调用 `bootstrap_bundled_sglang(...)`，固定本进程和
   子进程的 bundled 路径，并拒绝混用已加载的系统 SGLang。Preprocess 和 resident
   数值计算 worker 也复用此能力。
2. 在构造 Engine 前调用 `validate_sglang_runtime_contract(...)`，只验证实际启用的
   RequestCache、external KV、external forward 能力。旧 `diffusion_hooks` 参数已删除。
   Resident 数值计算 worker 不需要引入这个 Engine 校验模块。

PP 推理、管理 RPC 与外部 history/KV 的边界见 [SGLANG_PP_BOUNDARY.md](SGLANG_PP_BOUNDARY.md)。

`REQUEST_CACHE_MODULE_PATH` 是进程级、首次导入即冻结的 selector。测试发现可以在同一
解释器导入多个 adapter 模块，但真正构造 Engine 时若已缓存另一 adapter，能力校验必须
拒绝。该 runtime bootstrap 属于 compute/deploy 兼容层，不进入 global-parameter wire、
page ownership 或 history schema 合同。

---

### Backend 进程的启动 GC 策略

Role 配置 `freeze_gc_on_start` 默认为 `true`（必须为 boolean，不属于
`backend_params`）。模型和 `_post_engine_init()` 完成后、`Role.start()` 开放
请求准入前，backend 通过共享 `omni_flow.utils.startup` 调用一次 Python
`gc.freeze()`；Entry 的公开 HTTP 启动复用同一配置和操作。Prefill 与 Decode 使用
相同策略，不按角色名区分，也不向 Scheduler/Detokenizer 子进程传播。

冻结当前 tracked 对象可减少长寿命对象扫描造成的输出停顿；自动 GC 保持
开启，新对象正常回收。此操作是进程全局的，停服不调用 `gc.unfreeze()`，
否则会解冻其他库的 permanent objects。永久代中的不可达引用环可能保留
到进程退出；同进程热重载需单独验证。设 `freeze_gc_on_start: false` 并重启
actor 可关闭该策略，不需要逐请求检查或周期 GC 线程。

测量范围、TTFT p95 权衡和关闭态对照见
[启动策略验收](../../../../../.agents/skills/omni-flow-performance-optimization/references/findings.md)。

## 1. 独立 cache 能力

`history_info` 已从运行时移除（若旧图/旧配置仍绑定 `history_info`，启动时直接 fail-closed 报错）。当前仅由图上绑定的 `kv_cache` 派生 `_has_kv_cache` 与 `enable_omni_kv_cache`：

| 外部 `kv_cache` | 适用输入 | generate 行为 |
|:-:|---|---|
| ✗ | 直接请求输入 | SGLang 自管 RadixCache/KV，不经 MM 发布 |
| ✓ | 任意直接/多模态输入（含 `session_hold`） | MM 按内容页 hash 做 KV match/alloc/publish |

`engine_input_ids` 始终是真实模型 token IDs，RequestCache 不再把 content hash
写入 SGLang 请求后在 forward 前替换回来。若显式 `joined_hash_ids` 与输入 IDs
不同而 graph 未绑定 `kv_cache`，backend 会直接报配置错误。这样 native RadixCache
只处理 token identity 与 content identity 相同的纯文本路径。

---

## 2. generate 架构（统一主干）

三个抽象（都在 `sglang_backend.py`）：

### `_HashPlan`（dataclass）
`_resolve_hash_plan(meta, input_params, sampling_params)` 的产出，把能力组合差异
装进一个结构：`engine_input_ids / hash_ids / prefix_len / extend_len / prefill_len /
max_new_tokens / 帧类型标记 / enable_kv_publish / enable_history_append /
content_page_ids / matched_content_pages`。后两个字段保留 global match 调整前的
raw content identities/count，只用于 shared canonical 与 request-private/COW 的容量计费，
不表示 compute flight ownership。
启用 history 时在此读取 history 并对长读 truncate。短读/缺页按帧类型分流：最终 decode
fail-fast；`only_prefill` 则延迟物化并返回虚拟完成帧，详见第 3 节。

### `_KVBookkeeper`
封装 KV slot 簿记、decode 在线 batch publish 与 final batch。decode 每轮将
当前已就绪整页交给 `_emit_ready_pages`；prefill 不在 engine callback 中逐页 drain，而是在 scheduler terminal
之后由 `flush_residual` 一次准备连续 page-id/slot/hash rows，以一次 strict KV publish 和一次
history append 提交。这样消除了旧代码里 decode-loop 与 `_flush_pending_decode` 两份实现，
同时避免 cold prefill 的 per-page RPC/notify 放大。

方法：
- `alloc()` — L1 no-op（engine 用 arange）；L2/L3 调 `_alloc_kv_slots` 一次
  match/alloc（只查 prefix 整页+残页，extend 由 alloc_num 申请）+ PD assert。
- `omni_flow_info()` — 构造 `input_extra_infos["omni_flow"]`。
- `extend_decode(hash_ids, tensor)` — 推进自回归一-token tail；最后 sampled token 只进入 history，已有 forward KV 的 token 才进入 KV publish buffer。
- `drain_full_pages()` — 仅 decode 在线路径把当前已凑满的整页合并发布。
- `flush_residual()` — 顺序构造全部待提交 KV pages，一次 batch publish；再一次 append 连续
  history rows/tail。任一调用失败时本地 cursor 不提前推进。
- 活动请求在 session diagnostic state 中保存当前 bookkeeper 引用；它只用于
  观测，取消与准入正确性由 `_GenerateLease` 和 request finalizer 保证。

活动游标（单一真相来源，取代旧代码散落的局部变量）：
`last_hash_ids / last_page_id / unmatch_slots / next_unmatch_idx /
prefill_hash_prefix_len / kv_session_offset / history_write_cursor / acc_tensor /
pending_history_hash / pending_history_tensor`。其中 `last_page_id` 只表示实际已发布 KV
content chain 的父节点，绝不能由 history tail 推进。

### `generate` 主干
```
input_params = get_real_tensor(...)
parse sampling_params / input_extra_infos / max_new_tokens
try:
    plan = _resolve_hash_plan(...)      # prepare worker：匹配 → 静态 footprint 校验 → native 分配
except _PrefillOnlyHistoryUnavailable:
    yield {step: prefill_len, prefill_down: True, prefill_defer_reason: history_missing}
    return
if plan.is_intermediate_frame and extend_len == 0:
    yield {step: prefill_len, prefill_down: True, prefill_defer_reason: ...}
    return

# _reserve_kv_capacity 在 prepare worker 中同步校验物理页上限。
# 额外 footprint hook 同步计算请求局部状态，不提交 actor loop 工作。
# 真实容量等待、资源预留和取消由 native 分配器负责。
bk = _KVBookkeeper(self, plan, session_id, rid)
info = bk.omni_flow_info(...)
try:
    async_gen = engine.async_generate(input_ids=plan.engine_input_ids, ...)
    pump 独占 async_gen；公开 consumer 从有背压的 queue 取 output
    async for output in pump_queue:
        with session_lock:
            解析 output_ids / hash_ids / decode_tensor
            if suppress_fake_token: output_len = 0      # recompute 帧
            else: bk.extend_decode(hash_ids, decode_tensor)
            for i in range(output_len):
                组 output_dict（trigger / finish 合并 / prefill 记账）
                if not prefill_role:
                    bk.drain_full_pages()               # decode 每满页 publish KV(+history)
            sc.pending_flush = bk if bk.has_pending() else None  # 仅诊断镜像
        prefill 缓冲 or stream；处理 finish / trigger
finally:
    若未 dispatch：取消本地 TokenizerManager iterator
    若已 dispatch 且未正常结束：abort_request（幂等重试）
    drain engine iterator 到自然耗尽             # per-request terminal ACK
    bk.flush_residual()                                 # prefill 全量 batch；decode 终态 residual
    / 中断且未安全完成的 prefill 丢弃残页
    清 pending_flush
# 框架随后 release_tmp_cache；两个阶段都完成才开放同 session 准入
```

两种能力都关闭时仍走同一主干：`enable_kv_publish=enable_history_append=False` → `alloc`/`publish`/
`append`/`flush` 全 no-op，`engine_input_ids=真实 ids`，等价旧 `_generate_no_cache`
但复用统一 decode/yield/finish 逻辑。

### Cold duplicate 的并发与收口

不同 session 之间没有 compute-side `PageFillRegistry`。每个 request 只做一次
authoritative `_resolve_hash_plan`；cold miss 以 request-private pages 进入 capacity admission，
分配自己的 writable slots，然后直接进入 `engine.async_generate`。相同或重叠
prompt 因此可以被 SGLang 动态合批，不会因一个 owner 持有逻辑 flight 到整段
decode 结束而链式放大 TTFT。

多个 cold writer 可能重复计算同一 content chain；这是为 engine batching/TTFT 做的
明确取舍，不是免费去重。容量正确性由每个 request 的 private permits 保证；
发布正确性由 MM 收口：同一 immutable page ID 只保留一个 locked canonical
mapping，后到 private slot 不覆盖它，并随各自 request ref 释放。已存在页在
L2/L3/remote 之间的物理 upload 仍由 MM `UploadPresenceRegistry` 去重，与 cold
forward 是两个不同边界。

---

## 3. slot / page / publish 时序与不变量

### 第一性原理：slot 是严格位置序数组
**引擎契约（allocator.py `page_id = slots[pos // page_size]`，唯一权威）**：`slots[k]`
必须是第 k 页的物理 slot。一个请求占 session 位置 `[0, prefill_len+max_new)`，按页切分：
- 前 `prefix_full_pages` 页已驻留(HIT) → 复用 match slot；
- 从该页起全是写页（未命中/残页/decode）→ 按位置顺序拿写 slot。

### 核心简化：extend 页**不进 MM 匹配**（只查必须命中的页）

> **第一性原理**：extend 页的 KV 是本请求**新算**的。即便 MM 因上一轮 session 残留
> 命中它，那些 KV 是在**不同 prefix 上下文**下算的、语义不可复用（历史 BUG-46 根因），
> 命中了也一律当写页重算覆写。**故拿 extend 去 MM 匹配纯属无用功**，还会引入
> capping / surplus_matched / 连续命中断链 / 残页排序等整套复杂度。

因此 `_alloc_kv_slots` 的 MM 查询**只传 reuse 源**——prefix 整页 + prefix 残页：

1. `query_pages = prefix整页 + [prefix残页@prefix_full_pages]`（残页紧接整页，都是必命中项）。
   一次 `alloc_global_params_by_page_ids`：
   - `alloc_num = extend_decode_pages = total_pages - prefix_full_pages - (1 if 有残页)`
     —— extend 不进查询使写页数**确定**（不依赖 match 结果），直接算，无需两段式反推。
   - `last_page_need_copy = 有残页 or (页对齐 and force_copy)`（见下 COW 段）。
2. `reuse_slots = match_slots[:prefix_full_pages]`（复用前缀整页）。
   `rem_match = match_slots[prefix_full_pages]`（prefix 残页 slot，straddle 写页的 COW 源）。
   extend/decode 写页全在 `new_slots`（MM 按 alloc_num 申请的空 slot）。
3. **PD 契约断言**（decode 角色，非 prefill/recompute）：`reuse_slots` 必须全 HIT
   （`== prefix_full_pages`）、残页必须 HIT（`rem_match == 1`），否则
   `[KV-NOT-TRANSFERRED]` fail-fast（前缀 KV 缺失 = 上游未发布/进程重启，不许本地重算）。
4. **写页拼装**：`write_slots = rem_match + new_slots`（残页 COW 副本领头、extend/decode 随后）。
   `slots = reuse_slots + write_slots`，天然位置对齐。
5. slot 预算截断：`budget = write_pages_needed + (1 if 全命中且有残页 else 0)`，多余从尾部丢弃。
6. `last_hash_ids` 起点 = `reuse_slots` 长度 × ps（最后一个已 HIT 整页之后）。

**COW 只发生在查询列表最后一页**，故用 `last_page_need_copy: bool` 即可（无需按位置表达）：
- **有残页**：残页是 straddle 写页（首个写页含 `[页边界, prefix_len)` 的前缀 KV），
  需 COW 一份可写副本 → `last_page_need_copy=True`，副本就地落在 match 段末位（真实 MM 契约）。
- **decode 衔接补丁（force_copy_last_page）**：**仅纯前缀复用帧**（`prefix_len==prefill_len`，
  即 `extend_len==0`、need_decode）才触发——此时 extend 段为空，sglang 不 forward 任何位置，
  decode 起点 output（位置 `prefill_len-1`）不产生，须把它退回 extend 段重算。
  （`extend_len>0` 时 extend 段已含 `prefill_len-1` 天然 forward，force_copy 冗余，不触发。）
  seam token（此处 `prefill_len-1 == prefix_len-1`）位于页 `(prefix_len-1)//ps`：
  - **prefix 非页对齐**（有残页）：seam token 落在残页里，**残页 COW 已承载它**，force
    无需额外处理。
  - **prefix 页对齐**（无残页，`aligned_force`）：seam token 落在最后一个 prefix 整页，
    把它降级成写页并 COW（`last_page_need_copy=True`，降级后 `reuse -= 1`、
    `last_hash_ids` 回退一页让 decode 重写）。
  两种情况**互斥**（`has_remainder` 二选一），COW 目标恒是查询最后一页。
  （omni_flow_info 只调整 `prefix_len-1`；纯前缀复用下 `prefix_len-1 == prefill_len-1`。）

> **历史坑（hunyuan e2e 崩溃）**：早期把 extend 塞进查询、残页追加到列表末尾 → decode 帧
> extend 页未命中使 MM 连续命中断链、残页匹配不到 → `rem_match=[]` 断言炸。又有一版
> force_copy 无条件降级 `prefix_full_pages-1`：非对齐时那是个正确复用的整页，降级它既
> 覆写错页又白算一页。两个坑都由"extend 不进查询 + force 只在页对齐时降级"根治。

### history 与 KV 的一-token 边界

标准自回归回调返回 sampled token \(t_n\) 时，已完成 forward 的输入只到 \(t_{n-1}\)。
因此正常生成结束时必须维护：

\[
H = K + 1
\]

其中 \(H\) 是 history 逻辑 token 数，\(K\) 是实际物化并可复用的 KV token 数。最后
sampled token 必须写入 history，供下一 invocation 作为 seam input forward；但本轮不得
为它注册 KV provider，否则会把 slot 中未写入/旧数据声明为 cache hit。

`extend_decode` 用一个 pending tail 实现该不变量：上一 callback 的 tail 在下一 callback
到来时被提升为 KV；当前 batch 除末 token 外都可进入 KV；当前 batch 末 token成为新 tail。
finish 时 `flush_residual` 先发布所有 \(K\) token，再仅 append tail 到 history。

页数关系为：

\[
P_H=\lceil H/S\rceil,\quad P_K=\lceil (H-1)/S\rceil
\]

所以 history 不是固定比 KV 多一页：只有 \(H\bmod S=1\) 时多一页；其余情况页数相同。
即使页数相同，若 history 恰好整页（\(H\bmod S=0\)），最后一页内容边界仍不同：history
包含第 \(H\) 个 sampled token，KV 最后一页只有 \(S-1\) 个有效 token，因此二者不能共享
最后一个 content page ID。history 本身使用 session-scoped physical page ID，也不应与 KV
content page ID 做数值相等比较。

### Decode 在线逐页与 final batch

decode-loop 每轮把当前所有完整 KV page 交给 `_emit_ready_pages`：先一次发布 KV，
再一次 append 这些 page 中已 forward 的 history rows；`last_page_id` 与 `kv_session_offset` 只按实际
`kv_page_id/kv_pub_len` 推进，避免 sampled tail 或截断 chunk 污染后继 hash chain。

`flush_residual` 不复用 `_emit_ready_pages`。它先顺序构造全部剩余 page ID、slot、offset，
再执行一次 acknowledged multi-page KV publish 和一次连续 history append。Prefill 的所有
公开 frame 在此之前保持缓冲；decode 的完整页已经在线发布，final batch 通常只含 residual 与
history-only sampled tail。对外 handoff/finish 只能在两次 mutation ACK 后可见。

关键边界是 `history_write_cursor == kv_session_offset + 1`（存在 tail 时），或二者相等
（尚未采样/中间 recompute 帧）。不再要求 history 对外可见到 N 时 KV 也到 N；正确要求是
KV 至少到 N-1，并且每个已声明 provider 的 KV 行都真实完成 forward。

### History physical page 与 KV content page

启用 history 的 generate 通过 `_get_history_kv_page_plan()` 调用一次
`resolve_history_kv()`：MemoryManager 在同一个服务端操作内读取 session metadata 与 CPU
ids/hash、调用 Rust 派生 KV content page IDs，并批量探测全局最长 provider prefix。compute
flow 不再依次执行 metadata/read/match 三次 RPC。remainder hash 只用于残页/COW。
模型张量优先使用 preprocess 发布的 `[input_start_len, prefill_len)` 当前输入，缺失区间在
RequestCache 内按字段读取，不再预先恢复完整历史 embedding。

三类 ID 必须严格区分：history physical page ID 只定位存储；KV content page ID 用于
跨 session 复用；remainder hash 描述未满页内容，不能写入 session storage chain。


### Prefill-only 延迟物化与 history 缺页保护

`prepare_input` 先把逻辑输入写入 `history_info` 并输出 `prefill_len`，`generate`
随后才读取该长度的 hash 快照。两步之间没有跨 interface 的原子快照：同 session
的后续 `merge_input` 可能继续增长 history，缓存压力也可能驱逐前一 invocation 所依赖的
history page。因此 L3 读取有三种结果：

1. **长读**（实际可读长度大于 `prefill_len`）：只取 `[:prefill_len]`。后续 append
   不改变本 invocation 的 hash/page 计划。
2. **短读或缺页异常**（`ValueError`/`KeyError`）：
   - 最终 decode 帧继续 fail-fast。decode 需要精确输入，不能把缺失 history 当成功；
   - `only_prefill` 中间帧不调用 engine、不分配/publish KV，延迟到后续 invocation
     基于届时完整 history 重新匹配和物化。
3. **history 完整但 extend 太小或已全命中**：与缺页使用同一延迟出口，不调用 engine。

两类延迟都返回统一的**虚拟完成帧**：

```python
{
    "step": prefill_len,
    "prefill_down": True,
    "prefill_defer_reason": "history_missing" | "small_chunk" | "already_cached",
}
```

该帧表示“此 intermediate invocation 的逻辑长度已处理到 `prefill_len`”，不是“KV 已
物化完成”：它不含 `output_tokens`、`finish`、`prefill_len`、`kv_prefix_len` 或
`max_new_tokens`，因此不会激活 PD 最终 decode handoff。后续真正 decode invocation
会重新读取当前 history、重新执行 KV match，并把此前延迟的 suffix 全部纳入 extend。

这个保护仅适用于显式 `only_prefill=True`。不能根据 `max_new_tokens==0` 推断，因为
最终请求也可能合法地要求零生成，而最终 decode/history 一致性仍需 fail-fast。

---

## 4. 中断、iterator 终态与同 session 准入

`pending_flush` 只是诊断用的活动 `_KVBookkeeper` 引用；它不再承担并发准入正确性。
正确性由不会被 `SessionLockManager` idle cleaner 清除的 `_GenerateLease`
保证：同 session 后继请求在 hash lookup、KV/history 分配以及 engine dispatch
之前就必须先取得 lease。

### cancel hook 与真正的退出屏障

`cancel_generate` 只做控制面动作：

1. RoleImpl 在调用 backend hook 前安装 RequestKey 级 cancel fence，backend 随后
   在极短的 lease registry 锁内标记当前 activation lease 已取消；
2. 通过独立 control lane 唤醒可能阻塞的 MM allocation；
3. 锁外立即调用 `abort_request(rid)`，然后返回。

流式图会用同一个 RequestKey 多次激活 generate，所以 RoleImpl 的 request fence
覆盖 activation 之间的空档；backend 在 admission 前后读取该 fence，阻止排队或
迟到的 activation 访问 KV/history。

hook 不 flush、不清 bookkeeper、也不声称 SGLang 已经退出。资源所有者
`generate` 的 cancellation-resilient finalizer 按下列顺序同步等待：

1. 持续消费 engine iterator，不再把中间 output 放入公开 queue；
2. ReqState 已注册但 `api_server_dispatch_time==0` 时，在同一 event loop 取消本地
   pump。`_send_one_request` 内没有 await，因此该判断与 cancel 之间不存在跨过
   scheduler send 的协程竞态，也不会被 pause/model-update/tokenization 永久卡住；
3. 已进入 dispatch 时，只有 `api_server_dispatch_finish_time>0` 才幂等重发 abort；
   “send 可能成功但 finish timestamp 未写”的窗口无法本地证明，直接 quarantine；
4. iterator 只有自然耗尽才算 terminal；captured ReqState `finished=True` 只用于
   停止重复 abort，transport/handler 异常不能冒充 terminal ACK；
5. pump 成功只可能来自 SGLang iterator 自然抛出 `StopAsyncIteration`。该
   per-request iterator 在 scheduler terminal callback 后耗尽，因此它本身就是
   请求所有权交还 ACK；不再通过全局 `get_loads` communicator 做二次探测；
6. iterator ACK 后才能 `flush_residual()`（decode）或丢弃半成品 prefill，并清理
   本地 session 镜像。

整个 iterator drain + residual 处理在一个 shielded cleanup task 中完成。
二次取消可以延后抛出 `CancelledError`，但不能跳过正在运行的 MM worker
或上述 per-request ACK。

### 两阶段资源释放

lease 只在两个条件都成立后才向不同 rid 的同 session 后继请求开放：

- `backend_done`：SGLang iterator terminal ACK 和 Omni bookkeeper cleanup 已完成；
- `framework_resources_released`：框架的 `release_tmp_cache` 已成功返回。

`_release_idle_tmp_cache` 本身也会先同步等待 `backend_done_signal`，再真正调用
MM 释放。这是独立于 async-iterator `aclose()` 传播链的最后一层所有权保护：
即使新增包装器遗漏 close，也只会阻塞而不会提前归还 slot。开始 MM 释放时
lease 进入 `framework_release_started`，禁止 same-rid rollover 在正被释放的
RequestKey 下创建新引用。

同一 GraphCallContext 可能用相同 rid 连续激活 generate。这类等待者只等独立的
`backend_done_signal`，上一次 backend cleanup 完成后即可 rollover；不同 rid 仍然等
完整的两阶段 `done`。这避免“等待中的同 GC activation 本身阻止 graph idle，
graph idle 又是它被唤醒的条件”的死锁。

若 iterator 异常，或 dispatch 处于“可能已 send、但 finish timestamp 未写入”窗口，
backend 无法证明 scheduler 不再持有资源。此时必须
fail closed：毒化 lease、阻塞同 session 准入、不调用 `release_tmp_cache`，直到 actor
重启，而不是把可能仍在被写的 slot 返回公共池。

KV/history publish 也按同一原则处理。MM server 对 publish/append 返回显式 `True`
ACK，client 不接受 `None` 或模糊响应；任一 mutation 失败或超时都立即 poison lease。
decode `_emit_ready_pages` 与 final batch 都遵循 `KV ACK → history append → local cursor commit`。
两次 mutation 不是跨对象 transaction：若 KV 已提交而 history 失败，不能盲重试或发送下游
缓冲帧，必须保留 request allocations 并 poison，避免后继读取部分提交的 session 状态。

---

## 5. bugfix 根因 → 正确模型（从第一性原理重审，非盲从）

历史 28 个 bugfix 大多是"同一个正确模型被两段式 MM API + 三份重复实现割裂后打的补丁"。
从第一性原理（位置数组 + 单一 emit_page）重建后，按根因归类：

| 历史 bugfix | 根因 | 正确模型下 |
|---|---|---|
| capping BUG-46/48 | 两段式 alloc 把 prefix-match 与 extend-match 混在一次返回，多命中写页 slot 错位 | **消除**：extend **根本不进 MM 查询**——只查 prefix 整页+残页，没有 surplus/capping 概念 |
| 残页 slot prepend/append BUG-50/52 | 两段式把 remainder copy slot 单独分配后人肉插回 | **消除**：残页在查询列表里紧接 prefix 整页（位置 `prefix_full_pages`），MM 直接返回其 slot，写页 = `rem_match + new_slots` 天然位置序 |
| 两处 per-page publish BUG-2/29/40/41 ×2 | decode-loop 与 `_flush_pending_decode` 两份实现 | **消除重复**：decode 只保留 `_emit_ready_pages`；finalizer 用一次 KV batch + 一次 history append |
| `_flush_pending_decode` + `PendingFlushData` | 中断路径独立实现残页 publish + 快照序列化 | **删除**：活动 generate 在 iterator terminal ACK 后用 `bk.flush_residual` batch；cancel hook 不写 MM |
| last_hash_ids 单段 slice BUG-19/23/30/47 | 反复纠正残余 hash 起点 | 保留结论 = `reuse_pages*ps`（位置模型的直接推论） |
| BUG-2（KV 先于 history） | 顺序不变量 | 保留：decode `_emit_ready_pages` 与 final batch 都固定 `KV ACK → history append` |
| BUG-41/48/49 双游标 | 局部变量散落 + decode_start_step 回算出错 | 保留并强化：正常 finish 时 H=K+1；KV chain/offset 只按真实 publish 推进，history tail 独立 append |
| BUG-29（残页真实 chunk_len） | 残页误用 page_size | 保留：final batch 为每页记录真实 end/chunk_len，decode `_emit_ready_pages` 同样不用伪 page_size |
| BUG-40（纯前缀页不写 history） | — | 保留：`page_decode_count>0` 门（`test_bug40_multipage_prefix_publishes_no_history` 守护） |
| BUG-44（命中前缀登记 session） | 旧 KV 查找依赖 session chain | **删除语义**：KV 直接按 content page ID 全局匹配，`publish_matched_prefix` 为 no-op |
| BUG-9/21（预算截断/空页） | — | 保留：位置模型下截断多余写 slot |
| BUG-14/15/18/24/28 / KV-NOT-TRANSFERRED / INTERMEDIATE | 本质业务约束（tensor clone / decode 短读 fail-fast、prefill-only 缺页延迟 / 幂等 / iterator terminal ACK 后 flush / sampled tail 隔离 / 中间帧 flush） | 全部保留；prefill 专属截断已由通用 pending tail 状态机替代 |
| **hunyuan seam 崩溃**（残页排序 + force 误降级） | extend 塞进查询致残页断链；force 无条件降级整页覆写错页 | **根治**：extend 不进查询；force 只在页对齐时降级末整页（非对齐时残页 COW 已承载 seam） |

**消除项**（结构性重复/无用功，非语义）：extend 匹配（含 capping/surplus_matched/残页排序
整套）、`_flush_pending_decode` 整方法、`PendingFlushData` 快照类、prefill/final residual 的
per-page RPC loop。
**KV 正确性等价**——纯 python 穷举 harness（14382 全命中 + 1008 miss-断言 + 108 aligned_force
+ 4794 消费者契约用例）证明：全命中恒 `len(slots) >= total_pages`、`write_slots == slots[reuse:]`
（消费者位置索引契约）、decode-role miss 必触发断言、seam 页恒正确 COW。

### MM page allocation COW 契约（typed facade 复用原 wire）

当前 compute 入口是 `PageAllocationIntent -> allocate_pages -> PageSlotAssignment`；底层仍
复用 `alloc_global_params_by_page_ids` wire。`read_page_ids + optional cow_source_page_id` 对应
旧 query，`private_pages` 对应 `alloc_num`，COW source 必须处于 query 末页。完整旧→新映射、
strict cleanup 与 slot ownership 见 global pool `DESIGN.md` §8.6。
`last_page_need_copy=True` 且**全命中**时，MM 为末页分配一份可写副本、**就地替换
`ret_slots` 末位 matched slot**（副本落在 **matched 段**，`new_slots` 不含副本）；非全命中
时该末页本就是新分配 slot，无需 COW（预留的副本 slot 被释放）。故 `_alloc_kv_slots` 读
force/残页 COW 副本从 **`match_slots`** 取（查询最后一页），不是从 `new_slots`。
（LLM/diffusion 两个测试 fake 都按此契约建模——早期 fake 把副本追加到 `new_slots`，与真实
MM 相反，曾致 diffusion straddle `write_slots=list(new2)` 丢副本的隐藏 bug，已一并修正。）

decode 存在可复用 prefix 时，申请事务同时 join `UploadPresenceRegistry`、确认当前 actor
的 target residency、完成 COW/private allocation，不再先发独立 readiness RPC。MM 以
`blocking=False` 发起物理尝试，容量不足时客户端默认每 5ms 轮询；在途操作复用同一个
operation_id，offload 安全 fence/rollback 后才允许再次申请。prefill 和 decode 均不设
容量等待总超时；取消或异常立即停止申请重试，并等待已有物理操作安全退出。
`kv_allocation_timeout`、`kv_pages_ready_timeout` 已从 example 配置删除，旧键仅记录
忽略警告。通信故障检测与物理传输 deadline 保留，长时间容量等待改用 backpressure warning。

**test 覆盖**：每个 BUG 都有对应用例守护（BUG-40/44/14 → `TestBugCoverageGaps`；
BUG-15 → `test_short_read_fail_fast`；BUG-24/28 → `TestEarlyFlush`；KV-NOT-TRANSFERRED
→ `TestPDContract` / `TestPartialPrefixHit`；prefix 残页+decode publish 排序 →
`TestPrefixRemainderDecode`；中断 → `TestGenerateV2Interrupt`……共 44 用例）。
extend-不进-匹配 + force seam 的正确性另由纯 python 穷举 harness 覆盖（不依赖 GPU）。

---

## 6. 测试

`omni_flow/compute_flow/llm/backends/tests/` 下的纯 Python 回归测试集（如 `test_generate_python_parity.py`、`test_chunkwise_publish.py`、`test_kv_bookkeeper_*.py`、`test_request_contracts.py` 等）：
- 主路径覆盖 decode 满页 publish、decode 短读 fail-fast、recompute、残页
  early-flush 与流式输出；
- 能力组合覆盖真实 ids 直喂、history-only、KV-only、两者同时启用及两者都关闭；
- direct joined ids/hash/embedding 覆盖 RequestCache 的直接输入与 history fallback。
- `TestGenerateV2Interrupt`：cancel hook 只标记 + abort，活动 generate 在
  iterator terminal ACK 后发布已物化的 decode 残页，随后清空 pending state。
- `test_sglang_cancel_lifecycle.py`：覆盖 yield 后路由期取消、二次 cancel、
  阻塞中的 alloc/flush worker、预 dispatch abort 丢失窗口、stream error、
  iterator terminal ACK、session cleaner 过期、same-rid rollover 及 framework 两阶段释放。
- `test_sglang_generate_concurrency.py` 用页对齐 384-token
  prompt、`max_new_tokens=128` 守护两个 cold duplicate 同时进入 engine，并另行
  验证 global-provider hit 不会跳过 local-L1 capacity gate。

  - `TestPrefixRemainderDecode`：prefix 残页 + decode 跨页场景，publish 的
    `(prefix_len,end_len)` 严格单调递增、逐页无缺口无重叠（回应"按顺序发布"）。

> **测试 fake COW 契约**：`FakeMemoryManager.alloc_global_params_by_page_ids` 按**真实
> MM 契约**建模——`last_page_need_copy` 且全命中时副本**就地替换 `match_slots[-1]`**
> （留在 matched 段），不追加到 new_slots。`_alloc_kv_slots` 读残页/force COW 副本从
> match 段取，与此一致。

运行：
```
source omni_flow/deploy/create_env.sh
python3 -m pytest omni_flow/compute_flow/llm/backends/tests/test_generate_python_parity.py omni_flow/compute_flow/llm/backends/tests/test_chunkwise_publish.py -v
```

## 7. 后续

1. `sglang_backend.py` 已是图调用的统一实现；继续用完整 history + 外部 KV 的
   `graph_auto_dit.py` 做全功能 e2e 回归。
2. 中断路径已统一：RoleImpl 安装 RequestKey fence，`cancel_generate` 协作取消
   阻塞的 MM allocation 并发送 abort；资源所有者在
   iterator 自然耗尽之后再用 `_KVBookkeeper.flush_residual()` 执行 final batch；
   无法证明 scheduler terminal 时 poison，而不是提交或释放未知状态。

## Request-cache history 读取失败

history 保持分阶段消费：调度需要的 IDs/hash 不变，自定义 embedding 等字段在
forward 准备输入时按需补读，不在请求入队时预读整段 history。

forward 输入补读遇到 MM RPC 错误或超时后，以请求为单位记录错误，在 tensor
broadcast 前由 attention TP/CP ranks 同步。失败请求的输入行重置为字段默认值，保留原 batch
布局以完成其余请求的计算；失败行不回写 history、不发布本轮 KV，也不再调度。
output processor 等待失败 forward 的完成事件后返回 503 abort，释放资源且不将
失败前缀插入 radix cache。overlap 的旧结果也必须等待最新 forward，且只能清理一次。
backend 收到该错误后丢弃未提交尾部，不执行取消路径的 residual flush。

升级 SGLang 时，异常状态机和清理实现只迁移 `RequestCache`；SGLang 侧保持薄适配：
`ModelRunner.finish_request_cache_errors` 转发一次，prefill/decode result processor 在
消费结果前调用它并为失败 prefill 行维护 packed cursor，scheduler 仅跳过已经 terminal
的 chunked request。不要把 MM 异常分类、event 等待或释放协议复制进 scheduler。

这些读取使用 `get_global_params(managed_cleanup=True)`，由请求生命周期负责清理，
避免读失败时提前释放仍被 GPU 使用的同一请求的 MM 引用。普通调用默认保留自动清理。
模型输入填充 hook 中的 RPC 应通过 request-cache 读取辅助方法；不要在 hook 内部
将可能仅单 rank 抛错的 RPC 与 collective 混合，也不要吞掉 MM 错误。

Prefix prepare owns match/allocation and the native ready receipt in one cancellation epoch. `_KVBookkeeper` consumes the ready plan and initializes local publication cursors; it has no separate allocation API or MM allocation RPC.

## Session hold 与容量配置

资源策略统一放在角色 `config.yaml` 顶层，graph 只描述流程；这些字段不传给
SGLang engine 的 `backend_params`。共享实现不按模型或角色名称分支。

```yaml
session_hold: true
session_hold_idle_timeout_s: 10
session_hold_initial_allocation_timeout_ms: 1000
session_hold_growth_allocation_timeout_ms: 0
allocation_chunk_tokens: 512
```

hold 默认 false，空闲超时默认 10 秒，chunk 默认 0 token。超时范围为 0.001–86400 秒，chunk 为
非负整数。新预留输出容量取 chunk 与本次 max_new_tokens 的最大值，并按页
对齐；已有容量足够则复用，不逐次累加 chunk。采样预算、发布长度保持原语义。
非 hold 调用保留原有容量排队行为。hold owner 首次分配、成功分配后扩容的
排队超时分别由 session_hold_initial_allocation_timeout_ms（默认 1000 毫秒）和
session_hold_growth_allocation_timeout_ms（默认 0 毫秒）控制。两者范围均为
0–86400000 毫秒；正数向上取整为整数毫秒，使用原生调度器有限排队，超时失败。
0 表示仍尝试分配，但容量不足立即返回 Busy。容量已足够时正常复用。失败沿原有取消路径排空真实 IO 并释放该 owner，不能继续持有旧资源重试。
取消可唤醒等待；活动调用不受空闲回收影响。

Entry 的 `start_graph_call` / `graph_call_with_cancel` 支持可选
`session_hold=True/False` 覆盖角色默认值；未传时使用角色配置。
`cancel_graph_call(session_id, wait=True, release_session=True)` 结束整个 session，
指定 gc_id 时只释放匹配的调用代次。普通 cancel 保留已空闲的 hold；正在执行
的调用取消/失败会排空 IO 并回收该代资源。空闲超时后下一次调用重新匹配分配。
开启 hold 要求原生 MM 和 history-backed sequence，同一角色/session 串行执行。

Compute Flow 的 `session_resources.rs` 保留普通 MM request owner 与 sequence
句柄；物理资源所有权、发布、缓存和回收仍由 global_param 管理。每次 generate
照常校验发布回执，graph 临时资源照常清理。最终释放等待活动调用与真实 IO
排空。原生定时器只回收空闲 owner，不新增 Python 资源缓存或定时线程。
Control Flow 仅保留有 TTL 的取消路由，使两次 activation 之间也能最终释放。

SglangBackend 的 `_GenerationResources` 统一承载两种模式的执行计划、bookkeeper 和 writer；hold 额外保留
未发布尾行；它作为 Compute Flow owner 的业务数据存活，不在 Data Flow 增设
session 状态机。同一次公开 generate 内的连续计算段直接拼接新输入，复用原
writer 和槽位，不重新 prepare、导入 history 或匹配前缀。内部 worker checkpoint
只确认本段真实计算完成，不关闭 writer。同一 graph call 的公开 generate 分段保留业务状态；整个 graph call 的 terminal
收尾等待旧 writer 的最终发布和物理释放，然后才允许 terminal ACK 和后继调用。
准入不能覆盖尚未退役的业务 finalizer，即使引擎已经处于两次 activation 之间。容量不足时复用通用空槽申请能力新增 allocation span，
原 span 不转移、不重匹配、不做 COW；每个 span 仍受原 global_param 所有权约束。

首次准入由 `_prepare_generation_resources` 统一准备 KV/history 容量。普通调用
持有到本次结束，hold 可跨同一 graph call 的 generate 分段持有；内部热态计算段
直接返回已有状态，不调用 prepare 或分配接口。prefill 交接复用普通最终发布，
正式结果在 KV/history/稀疏状态全部回执校验后输出；session_hold 不延长交接 writer。容量不足由 Backend 判断，再为 KV/history 补新增页。
两者覆盖相同 token 范围，物理页按各自布局取整；有效长度允许 H=K+1。
hold writer 的发布预算在创建时固定，以模型实际 context 和 history 容量的较小值
减去初始输入长度为上界；不能用整个全局池容量，也不能在发布后随扩容改写
同一 writer 的预算。每次采样仍遵守当次 max_new_tokens。

history 发布从预留区选取尚未使用的页，复用普通写入的 schema、拷贝、producer
和完成 fence。跨扩容区写入不重新分配，已发布页禁止再次选择。已有不可变
history 残页在首次预留时按原协议 COW，先等待原有输入完成；之后仅发布整页，
公开 generate 的最终发布包含残页。预留区没有独立定时器或 session 状态机。

整页通过原有异步发布机制提交，每轮结束统一校验回执；部分页与尚未计算 KV
的采样尾行留在 backend。最终释放先排空 worker，再由 backend 发布残页并校验，
最后关闭 worker、producer 与 allocation。取消丢弃未提交尾行，但仍等待真实
IO fence。释放失败保留原 owner，重试不得重新提交已确认完成的发布。
显式截断结束旧 owner 后进入新一代正常准备，不能修改已发布的不可变页。

Data Flow 仅扩展通用句柄所需的 checkpoint、槽位映射、空 allocation span、
通用 history 预留页选择和本地游标读取；资源引用、发布、物理完成与回收仍走已有协议。
模型的延迟输入、音频反馈等语义继续复用输入/输出扩展点；不能从 MM 读取仍
由 backend 私有持有的未发布尾行。

hold 的 Tmp 复用由 `_GenerationResources.buffers` 投影原生 session request
所拥有的 workspace，复用现有输入拷贝/checkpoint 和输出描述符协议。容量按 KV
覆盖量预留；容量内输入 staging 原地写入，输出按实际完成行追加窗口，不覆盖
下游仍持有的旧行。增长保留旧 allocation 到最终释放；普通 graph call 的清理
不能释放 session request 的 Tmp。自定义输出分配 hook 保留其原有行为。

输入源引用在打包完成或失败时显式清理，不能依赖 Python GC。每轮 worker
真实完成 checkpoint 排空后才允许覆盖输入 staging；最终清理先完成发布和业务
清理，再关闭 worker 映射、parent workspace 和 Tmp。下游还有 live view 时物理
释放仍须拒绝，保留原 owner 供重试。这里不新增 Data Flow session 状态机。

取消路由续期、视图适配、输入拷贝和物理完成检查仍存在；热态免 Tmp 分配不
代表 generate 零操作或零 MM 调用。正确性和性能须分别通过真实模型 CI 与
音频间隔对照验证，CPU 测试不能替代端到端收益证明。

Qwen3 Omni、MiniCPM-o4.5 的 Talker 默认开启，Thinker 默认关闭；PersonaPlex
的 Moshi 默认开启。角色可独立配置。三个 Entry 在 WebSocket 关闭时发出最终
session cancel，HTTP 多轮会话可显式结束，或等待空闲超时。

异常处理：取消 hook、取消信号和资源释放的失败分别保留，独立清理继续执行，
不把业务清理失败覆盖为成功。创建 owner 使用共享原生 keyed gate，只串行同一
session 的创建/关闭边界；全局表锁不跨 MM RPC。超时回收按 session 独立推进，
一个未排空的真实 producer 不阻塞其他 session 回收，也不重复创建回收任务。
owner 创建后、资源准备前发布持久取消路由，同时原子读取原有取消标记；取消
先到达或路由注册失败时，回收刚创建的 owner，不继续准备资源。
