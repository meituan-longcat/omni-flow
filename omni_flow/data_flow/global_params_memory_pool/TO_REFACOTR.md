请再梳理下当前history info 和kv cache 匹配逻辑，从merge input 开始到 genrate 到diffusion 完整链路，如何从sesssion id-> page ids 列表 -> history info 匹配->kv cache 匹配，需要结合订阅与驱逐逻辑，看哪些redis结构是必要的，哪些流程是必要的，能否简化合并，也可以接口增量接口和全量接口，是否全量接口就不需写入sesssion id-> page ids 列表

下面按当前实际代码梳理。先给核心结论：

> 当前 L3 链路中，只有 `history_info` 必须维护 `session_id → storage_page_ids`。  
> `kv_cache` 是由 history hash 链派生出来的全局内容寻址缓存，不需要也不应该维护 `session_id → kv_page_ids`。  
> `session_id` 在 KV publish 中仍需保留，但用途只是订阅路由、running lease 和日志，不代表需要建立 KV session page chain。

---

# 一、需要严格区分的三种 page ID

当前最容易产生混淆的是把以下三种 ID 都称为 `page_ids`。

## 1. History physical page ID

用途：

- 定位 `history_info` 的实际存储 slot；
- 是 session-scoped 的物理页；
- 由 `append_to_global_parameters()` 在写 history 时生成；
- Redis 中必须保存：

```text
session_id
  └── history_info storage_page_ids
```

它通常来自带时间戳和 session 的 dirty/full key，不具备跨 session 内容寻址语义。

## 2. KV content page ID

用途：

- 根据 token/hash 内容生成；
- 用于跨 session、跨 role、跨机器复用 KV；
- 通过：

```python
gen_page_ids(history_hash_ids, page_size)
```

生成；
- 相同 hash 前缀产生相同 KV page ID；
- 不应依赖 session page chain。

其索引关系是：

```text
kv_content_page_id
  └── layout_id
        └── provider ip:port
```

## 3. Prefix remainder hash/page ID

用于：

- 最后一张未满页；
- COW；
- decode seam token 重算；
- straddle 页续写。

它描述的是某段未满页内容，不等价于 history physical page，也不应被当成固定 session storage page。

---

# 二、完整端到端链路

## 1. `parse_request`

`parse_request` 将请求拆成不同 modality run：

```text
request
  ├── text run  → text_ids → embedding
  ├── image run → image → vision embedding
  └── audio run → audio → audio embedding
```

它不访问 history 和 KV，只负责：

- 解析 `session_id`、`rid`；
- 输出 `request_step` 控制帧；
- 输出各 modality run；
- text 帧携带真实 token；
- 非文本帧携带 `hash_id`、`pad_token_id`；
- encoder 负责产出相应 embedding。

`request_step` 的语义是：

- 未提供或 `-1`：在当前 history 尾部追加；
- \(N \ge 0\)：将 history 回滚到 token 位置 \(N\)。

---

## 2. `merge_input`：只构造 history，不匹配 KV

入口是 `PreprocessMixin.merge_input()`。

### 2.1 先读取 history session 元数据

`merge_input()` 调用：

```python
match_session_prefix(
    "history_info",
    session_id,
    None,
    truncate_len=step,
)
```

此时使用的是：

```text
gpmm:sess:history_info:{session_id}:meta
gpmm:sess:history_info:{session_id}:pages
```

如果只有 `request_step` 控制帧：

- 执行 history 截断；
- 清理被截掉 history pages 的反向 session 索引；
- 返回，不执行 tensor 写入。

如果有输入数据帧：

- 不执行 KV 匹配；
- 从 `history_state["total_len"]` 得到 `base_offset`；
- 新输入从这个位置继续写。

### 2.2 构造三类 history 数据

对 text 帧：

```text
history_input_ids      = text_ids
history_input_hash_ids = text_ids
history_input_embs     = text embedding
```

因此相同文本内容会生成相同 KV content page ID。

对 image/audio 等非文本帧：

```text
history_input_ids = pad_token_id × embedding_len
history_input_hash_ids[i] =
    round_hash XOR position_hash
history_input_embs = modality embedding
```

不能直接使用重复的 `pad_token_id` 作为 hash，否则大量视觉 token 会产生错误的重复内容页。

模型特有的 attention block 与 position grid 应写入 session `extra_metadata`
的版本化 namespace；不要新增按 token 展开的 history 轴。

### 2.3 写入 history storage

每帧调用：

```python
append_to_global_parameters(
    "history_info",
    session_id,
    rid,
    update_dict,
    start_idx=frame_start_len,
)
```

这个接口同时完成：

1. 根据 history session chain 查找旧物理页；
2. 未满页续写时执行 COW；
3. 为新增页申请 history storage slot；
4. 将真实 tensor 写入；
5. publish history physical pages；
6. 更新：
   - `history session → storage page list`
   - `history session meta.total_len`
   - `history physical page → sessions`
7. 通知 history subscriber preload。

最终只向 `generate` 输出：

```text
prefill_len = base_offset + total_extend
```

`merge_input` 不再向下游传 KV page IDs，因为 KV page ID 必须从最终 history hash 快照统一推导。

---

# 三、`generate` 中 history 匹配和 KV 匹配顺序

当前 L3 的顺序是正确的：

```text
session_id
  ↓
history session metadata
  ↓
history physical page IDs
  ↓
读取 history_input_hash_ids
  ↓
生成 KV content page IDs
  ↓
按全局 provider 匹配 KV
  ↓
计算 prefix_len / extend_len
```

## 1. 通过 session 定位 history physical pages

`_get_history_kv_page_plan()` 首先调用：

```python
get_history_page_plan(
    session_id,
    start_len=0,
    end_len=prefill_len,
)
```

Redis 一次 pipeline 返回：

```text
history page_size
history total_len
history physical storage_page_ids
```

之后调用：

```python
get_global_params(
    "history_info",
    page_ids=storage_page_ids,
    end_len=prefill_len,
)
```

读取 `history_input_hash_ids`。

关键点是：

- Redis 只负责告诉数据面 history 存在哪些物理页；
- 真正的 hash tensor 不存 Redis；
- 读取 tensor 后才生成 KV content page ID。

## 2. 从 history hash 链派生 KV content pages

```python
kv_page_ids = gen_page_ids(history_hash_ids, page_size)
```

这一步完全不依赖 KV 的 session chain。

因此 KV 匹配实际是：

```python
match_global_page_prefix("kv_cache", kv_page_ids)
```

它读取的是：

```text
page_id → layout IDs
page_id + layout ID → complete providers
layout candidate groups
```

不是：

```text
session_id → kv page list
```

## 3. 计算 KV prefix

```text
matched_pages = 从头连续可用的 KV content pages
prefix_len = matched_pages × page_size
extend_len = prefill_len - prefix_len
```

如果包括最后一个短页且所有 `kv_page_ids` 都可用：

```text
prefix_len = prefill_len
```

否则按第一个不可用页截断。

---

# 四、订阅与 preload 在匹配中的位置

KV 全局匹配成功，只证明：

```text
集群中存在完整 provider
```

不证明当前 decode 节点已经完成本地传输。

因此 decode 还会执行：

```python
wait_kv_pages_ready(
    "kv_cache",
    session_id,
    prefix_page_ids,
)
```

它保证：

- subscriber 通知触发的 preload 已完成；
- 或主动发起 missing pages 拉取；
- page 的本地 layout 已完整；
- `page_id → local slot` 仍然有效；
- slot 没被驱逐或复用。

完整时序是：

```text
prefill publish KV content page
  ↓
根据 session subscriber 列表通知 decode MM
  ↓
decode MM preload page IDs
  ↓
本地 page → slot 映射建立
  ↓
generate 按全局 page ID 匹配
  ↓
wait_kv_pages_ready 做本地 correctness join
  ↓
alloc/COW
  ↓
engine forward
```

## 为什么 KV publish 仍携带 `session_id`

即使 `retain_session_mapping=False`，仍然需要 `session_id`，因为：

1. 查询该 session 的 subscriber；
2. 通知正确的 downstream runtime；
3. 维护 preload ledger 的 session 隔离；
4. 日志和故障定位；
5. 与 running lifecycle 对齐。

所以建议把它命名为：

```text
routing_session_id
```

而不是删掉。

---

# 五、KV slot 分配和 decode seam

## 1. `_KVBookkeeper.alloc()`

`_alloc_kv_slots()` 接收：

- `history_hash_ids`
- `prefix_len`
- `prefill_len`
- `max_new_tokens`

它得到：

```text
reuse_slots
write_slots
full KV content page IDs
未完成尾部 hash
```

slot 数组严格按 token page 位置排序：

```text
slots[position // page_size]
```

## 2. full-match seam token

当：

```text
prefix_len == prefill_len
extend_len == 0
max_new_tokens > 0
```

虽然 KV 全命中，但要开始 decode，仍需把位置 `prefill_len - 1` 作为输入 forward，才能得到第一个输出 token。

当前流程是：

1. `_resolve_hash_plan()` 设置 `force_copy_last_page=True`；
2. `_alloc_kv_slots()` 为最后一页准备 COW slot；
3. `_KVBookkeeper.omni_flow_info()` 对 SGLang 暴露：

```text
prefix_len -= 1
extend_len += 1
```

4. seam token 被真实 forward；
5. 写到 COW 页，不覆盖共享 prefix page。

这个修复不依赖 KV session chain。

---

# 六、KV 与 history 的发布顺序

## 1. 已物化 token

`_KVBookkeeper._emit_page()` 的顺序是：

```text
先 publish KV
再 append 对应 decode history
```

KV 发布：

```python
publish_global_params(
    "kv_cache",
    session_id,
    rid,
    [kv_page_id],
    [slot],
    retain_session_mapping=False,
)
```

因此只写：

```text
page_id → layout/provider
```

不写：

```text
session_id → kv page_ids
page_id → session_id
```

随后已经 forward 的 decode token 才追加到 `history_info`。

这样可避免 history 对外声明了某个 token，但其 KV 尚未发布。

## 2. 最后 sampled token

自回归结束时：

\[
H = K + 1
\]

其中：

- \(H\)：history token 数；
- \(K\)：已物化 KV token 数。

最后 sampled token：

- 已经生成；
- 应进入 history，作为下轮输入；
- 但还没有作为输入 forward；
- 所以不能发布 KV。

因此 `flush_residual()`：

1. 发布所有已物化 KV；
2. append 对应 history；
3. 最后单独 append `pending_history_hash/tensor`；
4. 不为这个 tail 注册 KV provider。

下一轮由 seam forward 将它物化为 KV。

需要注意，history 不一定比 KV 多一整个页，只是多一个 token：

\[
P_H=\left\lceil\frac{H}{S}\right\rceil,\qquad
P_K=\left\lceil\frac{H-1}{S}\right\rceil
\]

---

# 七、LLM 到 diffusion 的链路

以 Hunyuan Image3 `auto_dit` 为例：

```text
merge_input
  ↓
LLM prefill generate
  ↓
输出 prefill_kv_len
  ↓
diffusion.generate_image(prefix_len=prefill_kv_len)
```

## 1. LLM prefill

LLM prefill：

- 从 `history_info` 读取 hash 链；
- 生成 KV content page IDs；
- publish KV；
- 输出 `kv_prefix_len`；
- graph 将其重命名为 `prefill_kv_len`。

## 2. Diffusion 读取同一条 history hash 链

Diffusion `_resolve_prefix_alloc_validate()`：

```python
get_global_params(
    "history_info",
    session_id=session_id,
    end_len=base_offset,
)
```

得到 LLM 写入的同一条 `history_input_hash_ids`。

然后：

```python
gen_page_ids(prefix_hashes, page_size)
```

因为算法和 hash 源完全相同，生成的 KV content page IDs 与 LLM publish 的完全一致。

## 3. Diffusion 严格匹配 KV

Diffusion 当前是 Plan A：

- prefix 必须完整匹配；
- 不支持 prefix recompute；
- 少一页就 fail-fast；
- prefix 尾部与 diffusion extend 同页时做 COW；
- extend 页申请新 slot。

公共 LLM-backbone diffusion 路径不发布 denoise KV：

- 上游 LLM history/KV 对 diffusion 只读；
- diffusion 多 timestep KV 是 scratch；
- 不应作为跨轮稳定 KV 发布。

这是合理的。

---

# 八、Redis 结构：哪些必要，哪些可删

## A. Layout 元数据

### `gpmm:layout:{param}:ids`

保存参数已注册的 layout ID。

必要，用于：

- 服务发现清理；
- layout 枚举；
- candidate group 验证。

### `gpmm:layout:{param}:{layout_id}`

保存 layout 定义。

必要，用于：

- sub-name/slice/layout 解释；
- 跨节点传输兼容性。

### `gpmm:layout:{param}:candidates`

保存候选完整 layout groups。

必要，用于：

- 判断一个 page 是否真的完整；
- TP/CP/多 layout provider 组合；
- 驱逐后是否仍有完整副本。

### `gpmm:layout:{param}:{layout_id}:prov`

当前没有有效读写链路，可以删除。

这是唯一明显的死结构。

---

## B. Session 数据

### `gpmm:sess:{param}:{session}:meta`

保存：

- `page_size`
- `total_len`
- `last_access_time`

对 `history_info` 必要。

对 `kv_cache` 在内容寻址模式下不必要。

### `gpmm:sess:{param}:{session}:pages`

保存 session 对应的物理 storage pages。

对 `history_info` 必要，因为需要：

```text
session → physical pages → history tensors
```

对 `kv_cache` 不必要，因为 KV 是：

```text
history hash → content page IDs → providers
```

### `gpmm:sess:{param}:{session}:subs`

保存本 graph runtime 的 downstream subscriber。

必要，但它是运行时路由结构，不是内容结构。

可考虑将多个 param 的重复 subscriber 合成：

```text
gpmm:sess:{session}:subs
```

然后 subscriber value 携带 param mask/set。不过当前按 param 拆分能直接按发布参数通知，改造收益有限。

### `gpmm:running:{session}`

保存：

```text
owner_id → expire_at_ms
```

必要，用于：

- graph runtime lease；
- 防止 active session 使用的 history/KV 被删除；
- 与 subscriber 同 TTL；
- 多 owner 并发持有。

---

## C. Page 数据

### `gpmm:page:{param}:{page_id}:{layout_id}:cprov`

完整 provider 集合。

必要，是 KV 内容寻址的核心。

### `gpmm:page:{param}:{page_id}:lids`

该 page 已经发布的 layout 索引。

必要，用于：

- provider 查询；
- 清理；
- 驱逐；
- 无 candidate group 时枚举 layout。

### `gpmm:page:{param}:{page_id}:sids`

page 到 session 的反向索引。

对 history 必要，用于：

- running session 驱逐保护；
- truncate/release 清除引用。

对不保留 session mapping 的 KV page 不会写该结构。

这是关键语义：

> KV content page 如果没有 `psids`，running session 无法通过 session 反向索引保护它的最后副本。

不过当前正确性仍由两个机制保障：

1. 请求执行期间 slot 有 `compute_ref_ids`，本地不可驱逐；
2. decode 通过 preload/provider lock 和 `wait_kv_pages_ready` 获取使用期保护。

因此对全局 KV 内容页不建立永久 session 引用是合理的。否则每个共享 KV page 会积累大量 session ID，反而增加维护成本。

### `gpmm:page:{param}:{page_id}:{layout_id}:{provider}:lock`

provider 使用锁。

必要，用于：

- preload/transfer 期间禁止驱逐正在读取的 provider；
- 避免 provider 查询后、数据复制前副本消失。

### `gpmm:cleanup:{provider}:{param}`

死节点清理的分布式互斥锁。

必要，防止多 MM 同时清理同一个失效 provider。

---

# 九、全量和增量接口应该如何定义

目前名字容易误导。

## 1. 当前所谓“全量接口”

`publish_global_params()` 实际表示：

> 某个 page 的当前 layout 已完整，可注册为 complete provider。

它不一定发布整个 session，也不一定更新 session chain。

所以更准确的接口应拆为：

```python
publish_content_pages(
    name,
    routing_session_id,
    req_id,
    page_ids,
    slots,
)
```

语义：

- 注册 `cprov`；
- 更新 `plids`；
- 通知 subscriber；
- 不写 session pages。

适用于：

- `kv_cache`
- chunk-wise 提前发布
- `_KVBookkeeper._emit_page()`
- diffusion 可复用 KV（如果模型允许）

## 2. Session storage 发布接口

history 使用：

```python
publish_session_pages(
    name,
    session_id,
    req_id,
    page_ids,
    slots,
    start_len,
    end_len,
    clear_page_ids=None,
)
```

语义：

- 注册 provider；
- 更新 session meta/page list；
- 更新 page→sessions；
- 支持回滚、覆盖、未满页 COW；
- 通知 subscriber。

适用于：

- `history_info`
- 其他需要从 session 恢复真实 tensor 的状态参数。

## 3. 增量接口

当前生产主路径是 chunk-wise complete publish，不再是 layer partial publish。

所以当前真正需要的“增量”不是 partial layout，而是：

```text
按页增量发布 complete page
```

即每次只发布新增的一个或一批完整 content pages。

这已经由 `_KVBookkeeper._emit_page()` 和 RequestCache chunk worker 实现。

如果未来重新引入 layer partial，需要单独接口：

```python
publish_page_layout_fragments(
    name,
    routing_session_id,
    page_ids,
    slots,
    layout_fragment,
)
```

并明确：

- 不能更新 session chain；
- fragment 聚齐完整 candidate group 后才晋升 complete provider；
- 通知必须保留 `page_ids ↔ sub_keys` association；
- decode 必须等 fragment ledger 聚齐。

当前既然 layer 模式已经删除，不建议保留未使用的 partial API 和相关 Redis 概念。

---

# 十、全量接口是否无需写 `session_id → page_ids`

答案要按参数类型区分。

## KV cache：是，不需要写

KV 已经完全走：

```text
history hash chain
  ↓
KV content page IDs
  ↓
global providers
```

当前生产代码已经正确使用：

```python
retain_session_mapping=False
```

包括：

- `_KVBookkeeper._emit_page()`
- RequestCache chunk publish
- diffusion 基类 KV publish

因此 KV session chain 可以视为兼容遗留能力，不应再由生产路径写入。

## History info：必须写

history 不能只靠 content page ID 找回，因为：

- history physical page ID 是存储身份；
- 支持回滚/覆盖；
- 非文本 embedding、position 等 tensor 不适合仅通过 hash 重构；
- 下一轮首先需要知道 session 当前逻辑长度和 physical pages。

所以 history 必须保留：

```text
session → meta + physical page list
```

---

# 十一、建议的简化方案

## 第一阶段：只改接口命名，不改 Redis 协议

建议新增两个明确接口：

```python
publish_content_pages(...)
publish_session_pages(...)
```

内部暂时继续复用 `publish_global_params()`。

然后逐步把：

```python
retain_session_mapping=False
```

调用迁移到 `publish_content_pages()`。

把 history append/publish 迁移到 `publish_session_pages()`。

完成后，业务层不再暴露布尔参数，避免调用方误用默认 `True`。

## 第二阶段：限定 KV 不允许 session mapping

在 MemoryManager 中加入约束：

```text
name == "kv_cache" 时禁止 retain_session_mapping=True
```

或者至少 warning。

这样可防止未来调用者重新建立 KV session chain。

## 第三阶段：删除无用路径

可以删除或收敛：

1. `_lprov_key()`；
2. 永久 no-op 的 `_KVBookkeeper.publish_matched_prefix()` 及调用；
3. 已删除 layer 模式对应的残留 partial publish 接口和测试；
4. `publish_pages_complete_batch()` 如果生产没有调用，可保留为内部优化，但不应作为业务主接口；
5. `match_session_prefix("kv_cache", ...)` 应标记 deprecated，KV 统一使用 `match_global_page_prefix()`。

## 第四阶段：简化 `match_session_prefix`

当前它同时承担：

- 查询 session 长度；
- 字面 page 前缀比较；
- truncate；
- candidate groups 验证；
- truncate mismatch；
- 更新反向索引。

建议拆成：

```python
get_session_state(param, session_id)
truncate_session(param, session_id, token_len)
match_session_storage_prefix(...)
```

`merge_input` 实际只需要：

```text
get total_len
或 truncate 到 step
```

不需要完整 candidate-group KV 匹配语义。

可以将 `merge_input` 的调用改成更直观的：

```python
history_state = truncate_or_get_session_length(
    "history_info",
    session_id,
    truncate_len=step,
)
```

---

# 十二、需要特别注意的回收语义

## 1. `release_tmp_cache`

只释放请求级 `compute_ref_ids`，不清 session history。

这是每次请求结束都应执行的。

## 2. lifecycle release

释放：

- running owner；
- subscriber。

不应自动删除 history session chain，否则多轮 session 无法继续。

## 3. `release_global_cache`

会删除：

- history session meta/pages；
- page→session 反向索引；
- preload state。

这是显式结束整个 session 时才能调用，不能在每个 graph call 后调用。

## 4. 驱逐

KV provider 被驱逐后：

- `match_global_page_prefix()` 会在第一个不可用页停止；
- LLM 可以从 history tensor recompute；
- diffusion Plan A 不支持 recompute，会 fail-fast。

因此如果 diffusion 必须跨 graph call 继续复用 LLM KV，需要：

- 保持同一个 graph runtime running lease；
- 或增加短期 KV pin/grace TTL；
- 或给 diffusion 增加 recompute 能力。

不能通过重新引入 KV session chain解决，因为 session chain 只能说明“曾经引用过该页”，不能凭空恢复已被驱逐的数据。

---

# 最终推荐模型

```text
Session namespace
├── history_info
│   ├── session meta: total_len/page_size
│   ├── session → physical storage pages
│   └── physical page → sessions
│
├── lifecycle
│   ├── running owners
│   └── subscribers
│
└── 不保存 session → KV pages

Global content namespace
└── kv_cache
    ├── content page ID ← hash chain
    ├── page → layout IDs
    ├── page + layout → providers
    ├── candidate groups
    └── transient provider locks
```

对应主链：

```text
session_id
  → history physical page plan
  → history hash tensor
  → KV content page IDs
  → global KV provider match
  → preload/local-ready join
  → slot alloc/COW
  → forward
  → publish KV content page
  → append history
```

这是当前代码已经基本形成的方向。最值得继续简化的是：**彻底把“session storage publish”和“content cache publish”拆成两个显式接口，移除业务层的 `retain_session_mapping` 布尔开关。**
