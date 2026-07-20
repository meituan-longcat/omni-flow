# SglangBackend `generate` 设计文档

本文档描述 `omni_flow/compute_flow/llm/sglang_backend.py` 的 `generate` 数据流、
KV slot / page / publish / history 的时序与不变量、中断（pending_flush）语义，
以及它如何把 L1/L2/L3 三级融合成一条主干、每个历史 bugfix 是被保留还是精简。

> **文件布局**：`sglang_backend.py` 是当前实现——`generate` 用融合三级的统一
> 主干（`_HashPlan` + `_KVBookkeeper`）。`sglang_backend_old.py` 保留旧的三份
> 并列实现（`generate` + `_generate_no_cache`(L1) + `_generate_kv_only`(L2)），仅
> 作对照/回滚参考。两者行为由 `sglang_backend_test.py`（44 用例）逐字段守护。
>
> **diffusion 对偶**：`../diffusion/sglang_backend.py` 的 `_alloc_kv_slots` 同款思路
> （Plan A：无 decode、prefix 完整命中或报错），也是**一次 MM 调用**（查询 prefix 整页+
> 残页、extend 由 alloc_num 申请、残页 straddle COW），与本文件共享同一 MM COW 契约。

---

## 1. 三级 cache 能力阶梯

由图里绑定的 `kv_cache` / `history_info` 两个 GlobalParameter 派生
`self._cache_level ∈ {1,2,3}`（见 `../DESIGN_request_cache_kv_switch.md`）：

| Level | kv_cache | history | prefix_matching 接口 | 输入 | generate 行为 |
|:-:|:-:|:-:|:-:|---|---|
| **L1** | ✗ | ✗ | ✗ | 全量 input_ids/text | sglang 自管 KV，不 publish、不 append |
| **L2** | ✓ | ✗ | ✗ | 全量 input_ids/text | 从 input_ids 算 page_id → 全局 KV pool match/alloc + **publish KV**，不落 history |
| **L3** | ✓ | ✓ | ✓ | 多轮增量 messages | prefix_matching 读 history hash 链 → **publish KV + append history** |

`history` 依赖 `kv`（前缀 page_id 由 hash 链算出），"有 history 无 kv" 非法。

三级的差异归约到三个正交维度，其余逻辑完全共享：

| 维度 | L1 | L2 | L3 |
|---|---|---|---|
| hash 源 | 请求 input_ids | 请求 input_ids | history_info hash 链 |
| prefix/extend | 0 / 全量 | 0 / 全量 | prefix_matching 给的 prefix_len/extend_len |
| engine input_ids | 真实 ids | 真实 ids | `[0,0]` dummy（patch_req_info 回填） |
| publish KV | ✗ | ✓ | ✓ |
| append history | ✗ | ✗ | ✓ |
| 帧类型 | 无 | 无 | prefill / recompute / intermediate |

---

## 2. generate 架构（融合三级）

三个抽象（都在 `sglang_backend.py`）：

### `_HashPlan`（dataclass）
`_resolve_hash_plan(meta, input_params, sampling_params)` 的产出，把三级差异
装进一个结构：`engine_input_ids / hash_ids / prefix_len / extend_len / prefill_len /
max_new_tokens / 帧类型标记 / enable_kv_publish / enable_history_append`。
L3 在此读 history + 短读 fail-fast（BUG-15）+ 长读 truncate。

### `_KVBookkeeper`
封装 KV slot 簿记 + 按页 publish + 残页 flush。核心是**一份按页 publish 原语**
`_emit_page`，被 decode 循环（`drain_full_pages`）与残页 flush（`flush_residual`）
共用——**消除了旧代码里 decode-loop per-page publish 与 `_flush_pending_decode`
while 循环两份几乎一样的实现**。

方法：
- `alloc()` — L1 no-op（engine 用 arange）；L2/L3 调 `_alloc_kv_slots` 一次
  match/alloc（只查 prefix 整页+残页，extend 由 alloc_num 申请）+ PD assert。
- `omni_flow_info()` — 构造 `input_extra_infos["omni_flow"]`。
- `publish_matched_prefix()` — BUG-44：命中前缀登记进 session。
- `extend_decode(hash_ids, tensor)` — 累积 decode 产出。
- `drain_full_pages()` — 每凑满一页 `_emit_page`。
- `flush_residual()` — 残页 chunk（真实 chunk_len）`_emit_page`。
- `snapshot_pending(sc)` — 锁内把活动游标快照进 `pending_flush`，供中断路径。

活动游标（单一真相来源，取代旧代码散落的局部变量）：
`last_hash_ids / last_page_id / unmatch_slots / next_unmatch_idx /
prefill_hash_prefix_len / kv_session_offset(BUG-41) / history_write_cursor(BUG-48/49) /
acc_tensor`。

### `generate` 主干
```
input_params = get_real_tensor(...)
parse sampling_params / input_extra_infos / max_new_tokens
plan = _resolve_hash_plan(...)          # 三级差异全部消解在这里
bk = _KVBookkeeper(self, plan, session_id, rid)
bk.alloc(); info = bk.omni_flow_info(...); bk.publish_matched_prefix()
try:
    async_gen = engine.async_generate(input_ids=plan.engine_input_ids, ...)
    async for output in async_gen:
        with session_lock:
            解析 output_ids / hash_ids / decode_tensor
            if suppress_fake_token: output_len = 0      # recompute 帧
            else: bk.extend_decode(hash_ids, decode_tensor)
            for i in range(output_len):
                组 output_dict（trigger / finish 合并 / prefill 记账）
                bk.drain_full_pages()                   # 每满页 publish KV(+history)
            bk.snapshot_pending(sc)                     # 中断兜底
        prefill 缓冲 or stream；处理 finish / trigger
finally:
    bk.flush_residual()（锁内，abort 前）+ 清 pending_flush + prefill drain
    abort_request; 清 active_generate_rid
```

L1 走同一主干：`enable_kv_publish=enable_history_append=False` → `alloc`/`publish`/
`append`/`flush` 全 no-op，`engine_input_ids=真实 ids`，等价旧 `_generate_no_cache`
但复用统一 decode/yield/finish 逻辑。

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

### 按页 publish（`_emit_page`，唯一原语）
每个页 chunk（decode-loop / 残页 flush / 中断恢复共用）：
- **(A) 先 publish KV**（顺序不变量：decode 看到 history.end_len=N 时 KV 必已 publish
  到 ≥N）。`prefix_len/end_len` 用 `kv_session_offset`（逐 chunk 精确推进）。残页用
  **真实 chunk_len** 而非 page_size。prefill 角色采样 token 截断到 prefill_len
  （`kv_cache_publish_end`）。write_slots 耗尽时补分配。
- **(B) 再 append history**：仅本 chunk 含 decode 数据时（纯前缀页不重写）。位置用
  `history_write_cursor`（不受 decode_start_step post-increment 干扰）。

**关键不变量**：`history_write_cursor - prefill_hash_prefix_len == kv_session_offset`
（last_hash_ids[0] 的 session 绝对位置）。跨整页/残页 drain 恒成立，故
`snapshot_pending` 的 `committed_step=history_write_cursor` 能被 `from_pending_flush`
正确重建游标。

---

## 4. 中断（pending_flush）语义

`pending_flush` 就是**活动 `_KVBookkeeper` 本体的引用**（同进程，无需克隆或另建快照
类型）。三个消费点：
1. **generate finally**（正常结束）：`flush_residual()` 在 abort_request **之前**
   把残页固定到 MM（abort 后 engine slot 被回收/脏化，再 publish 会读到错 KV），
   随后清 `pending_flush=None`。
2. **cancel_generate**（同 session 新请求打断）：见下方"中断路径加固"。
3. **preprocess**（下一轮读 history 前）：同样消费 `pending_flush`。

**为什么共享 bk 而非克隆**：generate 对 bk 的一切变更（`extend_decode` / `drain_full
_pages`）、每回调 `sc.pending_flush = bk if bk.has_pending() else None`、以及
finally / cancel 的 `flush_residual`，**全部在 `session_lock` 内串行**——同进程无并发
读写。且 `acc_tensor` 在 `extend_decode` 写入点就已 `clone()`/`cat()` 脱离引擎缓冲
（BUG-14 在源头解决，非快照时刻），故无内存别名问题。`flush_residual` 幂等（清空
`last_hash_ids`）：谁先 flush 谁 publish，另一方 no-op。**若 generate 未 finish 就退出**
（stream 中断/异常），finally 不 flush、`pending_flush` 保留 bk，由 cancel / 下一轮
preprocess 补 flush——这正是"同 session 打断把未发布残页发布完整"。

> 由此**删除了 `PendingFlushData` 类**（10 字段快照 + `snapshot_pending` /
> `from_pending_flush` 一对序列化/反序列化样板全部消失），三个类型精简为两个
> （`_HashPlan` 输入计划 + `_KVBookkeeper` 活动状态）。

### 中断路径加固（cancel_generate）

`SglangSessionJobData.active_generate_rids: Set[str]`——每个 generate 入场
`add(rid)`、finally `discard(rid)`。`cancel_generate` 三步、**abort 抢先锁外、
完成即返回**（不等旧 generate 退出）：
1. **短锁快照**所有 in-flight rid + 取 `pending_flush` 引用。
2. **锁外**逐个 `engine.abort_request(rid)`——长 prefill / 慢 MM IPC 下也第一时间
   中止 engine，不被 decode publish 回调持锁阻塞。**支持多 rid**（连续多个请求被
   打入，同 session 多个 generate in-flight 时全部 abort）。
3. **拿锁 flush 残页**：
   - **decode 角色** → `flush_residual()` 把已 decode 的残余 KV publish 完整（幂等，
     generate finally 若再 flush 为 no-op，不重复 publish）；
   - **prefill 角色被中断** → **跳过 flush**（半成品 prefill KV 不 publish，下游
     decode 会 recompute）。prefill 正常完成时在循环内 `return`、finally 已 publish
     完整 KV 并清 `pending_flush=None`，cancel 再来无残页可 flush → 天然不重复。

**无死锁论证**：generate 的 `with session_lock` 块内**无 `await`**（parse/
extend_decode/drain/snapshot 全同步，`yield` 在锁外），故持锁时间 = 一次回调的同步
工作，cancel 的 `lock.acquire()` 最多等一次回调即可。abort 移到锁外后 cancel 全程不
"持锁调慢 IPC"。cancel 无轮询、abort+flush 完即返回，不与 generate finally 互等。

---

## 5. bugfix 根因 → 正确模型（从第一性原理重审，非盲从）

历史 28 个 bugfix 大多是"同一个正确模型被两段式 MM API + 三份重复实现割裂后打的补丁"。
从第一性原理（位置数组 + 单一 emit_page）重建后，按根因归类：

| 历史 bugfix | 根因 | 正确模型下 |
|---|---|---|
| capping BUG-46/48 | 两段式 alloc 把 prefix-match 与 extend-match 混在一次返回，多命中写页 slot 错位 | **消除**：extend **根本不进 MM 查询**——只查 prefix 整页+残页，没有 surplus/capping 概念 |
| 残页 slot prepend/append BUG-50/52 | 两段式把 remainder copy slot 单独分配后人肉插回 | **消除**：残页在查询列表里紧接 prefix 整页（位置 `prefix_full_pages`），MM 直接返回其 slot，写页 = `rem_match + new_slots` 天然位置序 |
| 两处 per-page publish BUG-2/29/40/41 ×2 | decode-loop 与 `_flush_pending_decode` 两份实现 | **消除**：单一 `_emit_page` 原语（decode/残页/中断恢复共用） |
| `_flush_pending_decode` + `PendingFlushData` | 中断路径独立实现残页 publish + 快照序列化 | **删除**：`pending_flush` 直接持活动 bk 引用（同进程共享），cancel 拿锁 `flush_residual` 复用同一原语 |
| last_hash_ids 单段 slice BUG-19/23/30/47 | 反复纠正残余 hash 起点 | 保留结论 = `reuse_pages*ps`（位置模型的直接推论） |
| BUG-2（KV 先于 history） | 顺序不变量 | 保留：`_emit_page` (A)→(B)，是本质 |
| BUG-41/48/49 双游标 | 局部变量散落 + decode_start_step 回算出错 | 保留：KV 位置 ≠ history 位置是本质，收进对象、独立推进 |
| BUG-29（残页真实 chunk_len） | 残页误用 page_size | 保留：`_emit_page` 用 `len(chunk)`（本轮重构中测试再次发现并守住） |
| BUG-40（纯前缀页不写 history） | — | 保留：`page_decode_count>0` 门（`test_bug40_multipage_prefix_publishes_no_history` 守护） |
| BUG-44（命中前缀登记 session） | — | 保留：`publish_matched_prefix`（`test_bug44_matched_prefix_registered_to_session` 守护） |
| BUG-9/21（预算截断/空页） | — | 保留：位置模型下截断多余写 slot |
| BUG-14/15/18/24/28 / KV-NOT-TRANSFERRED / INTERMEDIATE | 本质业务约束（tensor clone / 短读 fail-fast / 幂等 / abort 前 flush / prefill 截断 / 中间帧 flush） | 全部保留，作为对应方法的显式条件 |
| **hunyuan seam 崩溃**（残页排序 + force 误降级） | extend 塞进查询致残页断链；force 无条件降级整页覆写错页 | **根治**：extend 不进查询；force 只在页对齐时降级末整页（非对齐时残页 COW 已承载 seam） |

**消除项**（结构性重复/无用功，非语义）：extend 匹配（含 capping/surplus_matched/残页排序
整套）、`_flush_pending_decode` 整方法、`PendingFlushData` 快照类、两份 per-page publish。
**KV 正确性等价**——纯 python 穷举 harness（14382 全命中 + 1008 miss-断言 + 108 aligned_force
+ 4794 消费者契约用例）证明：全命中恒 `len(slots) >= total_pages`、`write_slots == slots[reuse:]`
（消费者位置索引契约）、decode-role miss 必触发断言、seam 页恒正确 COW。

### MM `alloc_global_params_by_page_ids` COW 契约（data_flow 未改，原始接口）
`last_page_need_copy=True` 且**全命中**时，MM 为末页分配一份可写副本、**就地替换
`ret_slots` 末位 matched slot**（副本落在 **matched 段**，`new_slots` 不含副本）；非全命中
时该末页本就是新分配 slot，无需 COW（预留的副本 slot 被释放）。故 `_alloc_kv_slots` 读
force/残页 COW 副本从 **`match_slots`** 取（查询最后一页），不是从 `new_slots`。
（LLM/diffusion 两个测试 fake 都按此契约建模——早期 fake 把副本追加到 `new_slots`，与真实
MM 相反，曾致 diffusion straddle `write_slots=list(new2)` 丢副本的隐藏 bug，已一并修正。）

**test 覆盖**：每个 BUG 都有对应用例守护（BUG-40/44/14 → `TestBugCoverageGaps`；
BUG-15 → `test_short_read_fail_fast`；BUG-24/28 → `TestEarlyFlush`；KV-NOT-TRANSFERRED
→ `TestPDContract` / `TestPartialPrefixHit`；prefix 残页+decode publish 排序 →
`TestPrefixRemainderDecode`；中断 → `TestGenerateV2Interrupt`……共 44 用例）。
extend-不进-匹配 + force seam 的正确性另由纯 python 穷举 harness 覆盖（不依赖 GPU）。

---

## 6. 测试

`omni_flow/compute_flow/llm/sglang_backend_test.py`（44 用例，纯 Python fake，无 GPU）：
- 大部分用例跑融合 `generate`（cache_level=3 即 L3），保证零回归。
- 融合版用例：
  - `TestGenerateV2L3Parity`：decode 满页 publish、短读 fail-fast、recompute
    publish 前缀无 history、decode 残页 early-flush（与旧实现逐字段对齐）。
  - `TestGenerateV2L1`：真实 ids 直喂、零 MM publish/append。
  - `TestGenerateV2L2`：publish KV 无 history、相同 input_ids 前缀复用命中。
  - `TestGenerateV2Interrupt`：每回调 snapshot_pending → cancel_generate 独立
    flush 残页 [64,67)、pending_flush 清空。
  - `TestPrefixRemainderDecode`：prefix 残页 + decode 跨页场景，publish 的
    `(prefix_len,end_len)` 严格单调递增、逐页无缺口无重叠（回应"按顺序发布"）。

> **测试 fake COW 契约**：`FakeMemoryManager.alloc_global_params_by_page_ids` 按**真实
> MM 契约**建模——`last_page_need_copy` 且全命中时副本**就地替换 `match_slots[-1]`**
> （留在 matched 段），不追加到 new_slots。`_alloc_kv_slots` 读残页/force COW 副本从
> match 段取，与此一致。

运行：
```
source omni_flow/deploy/create_env.sh
python3 -m pytest omni_flow/compute_flow/llm/sglang_backend_test.py -v
```

## 7. 后续

1. `sglang_backend.py`（融合版）已是图调用的实现；`sglang_backend_old.py` 仅作
   对照/回滚参考，确认 e2e（`graph_auto_dit.py` L3）无回归后可删除。
2. 中断路径已统一：`cancel_generate` → `_KVBookkeeper.from_pending_flush(pf)
   .flush_residual()`，与 generate finally 共用同一份按页 publish 原语，
   `_flush_pending_decode` 已删除。
