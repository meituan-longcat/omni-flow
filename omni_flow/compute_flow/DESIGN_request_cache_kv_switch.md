# RequestCache / KV-Cache 独立能力设计

## 目标

`history_info` 与 `kv_cache` 是两个正交的 GlobalParameter：

- `history_info` 保存请求级输入、输出与 hash 链，用于多轮上下文持久化；
- `kv_cache` 使用 MemoryManager 管理可跨 role、请求复用的外部 KV 页；
- 没有外部 `kv_cache` 时，SGLang 使用自己的 KV allocator/cache；
- 没有 `history_info` 时，backend 直接使用当前请求携带的完整输入。

backend 不再派生整数能力等级，也不要求 history 必须绑定外部 KV。

## 能力派生

两个 backend 都只从图节点绑定的 GlobalParameter 名称派生布尔值：

```python
bound = self._bound_global_param_names()
self._has_history_info = "history_info" in bound
self._has_kv_cache = "kv_cache" in bound
```

四种组合均合法：

| history_info | kv_cache | history 行为 | KV 行为 |
|---:|---:|---|---|
| 否 | 否 | 不读取、不追加 | SGLang 私有 KV |
| 是 | 否 | 读取并追加 history | SGLang 私有 KV |
| 否 | 是 | 不读取、不追加 | MM 前缀匹配、分配与 publish |
| 是 | 是 | 读取并追加 history | MM 前缀匹配、分配与 publish |

## SGLang 开关

两个 server 参数分别控制各自能力：

| 字段 | 含义 |
|---|---|
| `enable_request_cache` | 启用 RequestCache 的 history/参数 buffer 通路；绑定 history 或声明参数 buffer 时开启 |
| `enable_omni_kv_cache` | 启用 MM-backed KV pool；仅绑定 `kv_cache` 时开启 |

关闭 `enable_omni_kv_cache` 后，SGLang 自动使用自身
RadixCache/ChunkCache 与本地 token-to-KV allocator。

## LLM backend

`_resolve_hash_plan` 根据两个能力位独立决策：

- 无 history：使用当前请求的真实 `joined_input_ids`/`input_ids`；
- 有 history：读取 `history_info` 的 hash 链，direct joined tensors 仍可直接随
  engine 请求下发；
- 有外部 KV：进行 MM page match/alloc/publish；
- 无外部 KV：prefix 视为零并完整计算，由 SGLang 私有 KV 管理；
- 有 history：生成过程中追加 history；
- 无 history：完全跳过 history 存储。

`join_input` 图通过 `request_cache_input_tensors` 将 `joined_input_ids`、
`joined_hash_ids`、`joined_emb` 直接传给 RequestCache。请求切片超出 direct tensor
范围时，只有启用 history 的组合才允许逐字段回退到 `history_info`。

## Diffusion backend

Diffusion 同样直接使用 `_has_history_info` 与 `_has_kv_cache`：

- `_has_kv_cache=True`：通过 MM 构建 slot plan 并 publish KV；
- `_has_kv_cache=False`：使用本地顺序 slot；
- `_has_history_info=True`：初始化 history storage，读取/追加 hash 历史；
- `_has_history_info=False`：不创建、不访问 history storage。

history-only 模式使用 history hash 构建本轮逻辑计划，但不访问外部 KV page
capacity，也不 publish KV。

## 图与订阅

GlobalParameter 的 publish/subscribe 仍由图绑定关系决定。`kv_cache` 的 session
订阅和 PD 传输按 `(param_name="kv_cache", session_id)` 键控，与
`history_info` 是否存在无关。

## 验证矩阵

单元测试应至少覆盖：

1. 两者都无：真实输入直传，零 MM KV/history 调用；
2. history-only：history 可读写，零 KV match/publish；
3. KV-only：KV 可匹配/publish，零 history append；
4. 两者都有：完整 history + 外部 KV 路径；
5. `join_input` 的 joined ids/hash/embedding 可直接进入 `generate`。
