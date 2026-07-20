# RequestCache / KV-Cache 开关解耦设计

## 背景与动机

`omni_flow/compute_flow/llm/sglang_backend.py`（`SglangBackend`）与
`omni_flow/compute_flow/diffusion/sglang_backend.py`（`DiffusionSglangBackend`）
原先都**硬假设**每个 Role 一定同时绑定 `history_info` 与 `kv_cache` 两个
GlobalParameters，并把二者绑成一个 `enable_request_cache=2` 的整数信号。

实际部署里存在这些情况：
- 某 Role 不需要多轮 history（无 `history_info`）；
- 某 Role 不共享跨 role 的全局 KV pool，KV 交给 sglang 自己管（无 `kv_cache`）；
- 甚至两者都不需要（纯单发）。

原设计下这类 Role 仍会：注入 history_info RC 参数、跑 `patch_req_info` 读
history、开 sglang 的 `OmniFlowRadixCache` + `OmniPagedTokenToKVPoolAllocator`
（期望 MM 拥有 KV pool）、在 backend 里申请 KV slot —— 全部会失败或浪费资源。

**目标**：让 backend 从图里声明的 `global_parameters` **自动派生 cache 能力等级**，
按等级走不同的 KV / history 通路，同时保持 sglang 内部 KV 管理逻辑不受影响。

## 核心设计：三级 cache 能力阶梯（cache_level）

由图里绑定的 `kv_cache` / `history_info` 两个 GlobalParameter 派生
`self._cache_level ∈ {1,2,3}`：

| Level | global `kv_cache` | `history_info` | `prefix_matching` 接口 | 输入 | generate 行为 |
|:-:|:-:|:-:|:-:|---|---|
| **L1** | ✗ | ✗ | ✗ | 全量 input_ids/text | sglang 自管 KV，不 publish、不匹配 |
| **L2** | ✓ | ✗ | ✗ | 全量 input_ids/text | 从 input_ids 算 page_id → 全局 MM KV pool 前缀 match/alloc + **publish KV**；不落 history |
| **L3** | ✓ | ✓ | ✓ | 多轮增量 messages | `prefix_matching` 读 history hash 链 → generate **publish KV + append history** |

**关键约束**：`history_info` 依赖 `kv_cache`（前缀 page_id 由 hash 链算出），故
"有 history 无 kv" **非法**（两个 backend `__init__` 都 `raise ValueError`）。
**只有 L3 走 `prefix_matching` 图接口**；L1/L2 全量直传 input_ids/text。

映射到两个正交的 server_args 字段（sglang 侧门控用）：

| 字段 | 含义 | 取值 |
|------|------|------|
| `enable_request_cache` (0/1) | request_cache 的**输入/输出 param buffer** 机制（`read/write_to_request_cache`、`patch_req_info`），history 多轮通路走这里。 | L3 或声明了非空 input/output names → 1 |
| `enable_omni_kv_cache` (bool) | **外部 MM-backed 全局 KV pool**（`OmniFlowRadixCache` + `OmniPagedTokenToKVPoolAllocator`，跨 role/请求共享前缀 KV）。关闭时 sglang 用自带 RadixCache/allocator。 | L2+ (`cache_level>=2`) → 1 |

> **KV publish/subscribe + PD 数据传输是 `(param_name="kv_cache", session_id)`
> 键控的，与 history_info 完全正交**。graph_call 的订阅由
> `graph_parser.get_reachable_nodes_for_graph_call` 按每节点 bound 的
> `global_parameters` 名字收集，L2 role 绑了 `kv_cache` 就会自动
> `add_session_subscriber("kv_cache")` / `acquire_session_running`。故 L2 的
> 跨请求持久复用 + 同请求跨 role（llm→diffusion）复用 + PD 传输都成立，**无需 history**。

### 为什么两个字段而非单一整数阶梯

早期试过 `enable_request_cache` 单值阶梯（1/2/3）。问题：KV 与 param-buffer 两个
能力**语义正交**（L2 可以有 KV 无 param-buffer），用单整数表达会让 sglang 侧到处
写 `>= 2` / `== 2` 且含混。拆成两个布尔字段后，每个 sglang 门只判自己关心的那个。
`cache_level` 只是 backend 侧 generate 分流用的派生量，不下沉到 sglang。

## 开关派生：`_bound_global_param_names`

在 `omni_flow/control_flow/roles/role.py` 的 `RoleImpl` 上新增方法：
遍历 `self.graph_parsers[*].structured_graph.all_nodes`，取
`node.role == self.name` 的 `InterfaceNode` 上 `node.global_parameters` 的
`.name` 并集。测试模式 / 无 parser 时返回空集。

backend 在 `__init__` 里：
```python
_bound_gp = self._bound_global_param_names()
self._has_history_info = "history_info" in _bound_gp
self._has_kv_cache     = "kv_cache" in _bound_gp
```

**LLM 侧排序修复**：原 `__init__` 在 `super().__init__()`（解析图、建
`graph_parsers`）**之前**就装配 `request_cache_config`。已重排为 `super()` 先跑，
再派生开关、注入 history 参数、设 `enable_*`、建 Engine —— 已确认
`RoleImpl.__init__` 不读 `request_cache_config`/`enable_request_cache`，Engine
在方法末尾才构造，重排安全。

## 各层改动

### sglang 侧（submodule）
- `server_args.py`：新增 `enable_omni_kv_cache: bool` 字段 +
  `--enable-omni-kv-cache`（`type=int`）argparse。
- **MM-KV 门**改判 `enable_omni_kv_cache`：
  - `scheduler.py:786`（`OmniFlowRadixCache`）
  - `model_runner_kv_cache_mixin.py:152/199/819`（barrier / page-count sync /
    `OmniPagedTokenToKVPoolAllocator`）
  - `memory_pool.py:212/242`（`_alloc/_free_kv_cache` → 通过实例属性
    `enable_omni_kv_cache` 判断 KV buffer 是否 MM 分配）
  - `schedule_batch.py:2022`（`check_decode_mem` 短路，仅 MM 管 KV 时跳过本地
    allocator 可用量校验）
- **单例创建 + diffusion hooks 门**（`model_runner.py:520`、`scheduler.py:448`）
  改为 `enable_request_cache or enable_omni_kv_cache` —— 只要任一开着就要建
  RequestCache 单例，避免关掉 MM-KV 时裸 `if RequestCache:` 调
  `get_instance()`（无参）崩溃。
- **param-buffer 门**（`model_runner.py` 的 `patch_req_info` / `read_/write_`
  一组）保持判 `enable_request_cache`。

关门后自动落回 sglang 自带分支：`tree_cache` → stock RadixCache/ChunkCache；
`token_to_kv_pool_allocator` → stock (SWA/NPU/Paged) allocator。**无需改 sglang
的 else 分支**，天然维持内部 KV 管理。

### LLM backend (`llm/sglang_backend.py`)
- `__init__` 派生 `self._cache_level`（+ "有 history 无 kv → raise"）；
  `enable_request_cache = 1 if (cache_level==3 or 有 param buffer)`；
  `enable_omni_kv_cache = (cache_level>=2)`。history 参数注入 / `__init_storage`
  （读 kv_cache page_count 判 `enable_omni_kv_cache`）按 level 跳过。
- **generate 按 cache_level 三路分流**（在 `max_new_tokens` 就绪后、帧类型识别/
  history 读取之前）：
  - **L1 `_generate_no_cache`**：真实 ids 直喂 engine，只 yield token 帧，零 MM 调用。
  - **L2 `_generate_kv_only`**（本轮新增）：
    1. 取全量 `input_ids`（复用 `_coerce_token_ids`），`prefix_len=0`、
       `extend_len=prefill_len`。
    2. `_alloc_kv_slots_from_ids`（新增静态法，仿 diffusion `_alloc_kv_slots`）：
       `page_ids = gen_page_ids(input_ids)` → `alloc_global_params_by_page_ids
       ("kv_cache", ...)` 两段式 match+alloc。命中即跨请求/跨 role 复用。
    3. 已命中整页 `publish_global_params("kv_cache", prefix_len=0, end_len=...)`
       登记进 session；组 `input_extra_infos["omni_flow"]`（含 slots/page_ids）。
    4. 真实 ids 喂 engine，流式 yield；decode 产的 token 追加进 `last_hash_ids`。
    5. finally 里构造 `PendingFlushData(global_params_tensor_dict={})` 调
       `_flush_pending_decode` —— 空 tensor dict 让内部 history append 分支天然
       跳过，**只 publish KV**。
  - **L3**：现有全路径（读 history → alloc/publish KV + append history）**不变**。

### LLM request_cache 桥 (`llm/request_cache.py`)
- 实例新增 `enable_omni_kv_cache`（从 server_args 读）。
- `patch_req_info`：仅当 `HISTORY_INPUT_IDS_KEY in self.input_keys`（L3）才从
  history_info 回读 input_ids，否则跳过（L1/L2 的 ids 由 backend 直喂 engine）。
- `read_from_request_cache`：`input_keys` 空 → 置空 `request_cache_input` 早返回。
- `write_to_request_cache`：`output_keys` 空 → 原样返回，跳过 offset_map / append。

### diffusion backend (`diffusion/sglang_backend.py`)
- `__init__` 派生 `self._cache_level`（同 LLM + 同款 raise）。原单一
  `_enable_kv_prefix_bookkeeping` 拆成两个正交能力位：
  - `_enable_kv_reuse = (cache_level>=2)` —— 驱动 `_build_slot_plan` 是否走 MM
    alloc、`_publish_and_persist_kv` 是否 publish KV page。
  - `_enable_history_persist = (cache_level==3)` —— 驱动 `_persist_history` /
    `_init_history_storage`。
  （`_enable_kv_prefix_bookkeeping` 保留为 `_enable_kv_reuse` 的别名兼容旧引用。）
- `input_keys` 仅 L3 含 hash 链；`_init_history_storage` 仅 L3 建 history 池。
- `_build_slot_plan`：`not _enable_kv_reuse`（L1）或 `base_offset<=0` 时走
  recompute-from-scratch；L2+ 且 `base_offset>0` 走 inter-round reuse（
  `_resolve_prefix_alloc_validate` 的 hash 链由 `_derive_session_hash_seed` 派生，
  **不读 history_info**，故 L2 天然可用）。
- `_publish_and_persist_kv`：KV publish 照跑；`_persist_history` 仅
  `_enable_history_persist`（L3）时调用。
- `_messages_to_prompt_ids`：L1 混入 `blake2b(session_id | time_ns())` salt 使
  page_id 恒变（永不命中→单发）；L2+ 用真实内容 id（同 prompt 命中同 page → 复用）。
- **桥接**（`_maybe_build_llm_backbone`）：`enable_request_cache = (cache_level==3
  or input_keys)`、`enable_omni_kv_cache = (cache_level>=2)`，经 `backend_params`
  透传给嵌入式 Engine。**在 `backend_params.update(self._llm_backbone_params)`
  之后强制回写**，防止 YAML `llm_backbone_params` 里
  残留的 `enable_request_cache: 2` 覆盖派生开关（该键已从 `config.yaml` 删除）。

### diffusion request_cache 桥 (`diffusion/request_cache.py`)
- 原硬编码 `enable_request_cache = 2` 改为从 server_args 读 `enable_request_cache`
  + `enable_omni_kv_cache` 两个属性。
- **注**：diffusion 走 Scheduler-bypass，不经过 model_runner 的 param buffer
  hook，故 `enable_request_cache` 属性目前是 **vestigial（无判定读取）**，仅为
  接口对齐保留；KV 是否 MM 共享全由 `enable_omni_kv_cache` 判定。

## diffusion 的特殊性：Scheduler-bypass

diffusion backbone **完全绕过 sglang Scheduler**，`_build_forward_batch` 直接
构造 `ForwardBatch(out_cache_loc=slot_ids)`，**从不调用
`token_to_kv_pool_allocator.alloc()`**。因此：
- KV **写路径**用的是自造的固定 slot（`arange` 或 MM 记账算出的 token loc），
  与 allocator 类型无关。
- `enable_omni_kv_cache` 在 diffusion 侧只影响两件事：
  1. 底层 `token_to_kv_pool` 存储是 MM 共享池（`memory_pool._alloc_kv_cache`
     的 `enable_omni_kv_cache` 门）还是本地 `torch.zeros`；
  2. `_resolve_prefix_alloc_validate` / `_publish_and_persist_kv` 的 MM slot
     记账是否运行（`_enable_kv_reuse` 门，L2+）。
- L1（无共享 KV）：本地 KV 池 + `arange` 固定 slot，完全自洽，**自动走 sglang 自带
  存储**，无需额外分配逻辑。

## 状态矩阵（cache_level）

| Level | has_kv | has_history | erc | omni_kv | LLM 路径 | diffusion 路径 |
|:-:|:-:|:-:|:-:|:-:|---|---|
| **L1** | ✗ | ✗ | 0* | 0 | `_generate_no_cache`（真实 ids 直喂、零 MM） | 单发：本地 KV + `arange` slot + 伪 id 防命中 |
| **L2** | ✓ | ✗ | 0* | 1 | `_generate_kv_only`（input_ids 算 page_id、match/alloc + publish KV、不落 history） | KV 记账开、`_persist_history` 关；`base_offset>0`（跨 role）复用+publish |
| **L3** | ✓ | ✓ | 1 | 1 | 现有全路径（读 history → publish KV + append history），不变 | 全功能：MM 共享 KV + 跨轮复用（`graph_auto_dit` 即此） |
| 非法 | ✗ | ✓ | — | — | **__init__ raise**（history 依赖 kv） | **__init__ raise** |

> `*` erc（enable_request_cache）在 L1/L2 若图/YAML 声明了非空 param buffer
> input/output names 仍可为 1（与 KV 正交）。
>
> **KV publish/subscribe + PD 传输在 L2 成立**：机制按 `(kv_cache, session_id)`
> 键控，与 history 正交（见上文订阅收集）。L2 的 hash 源是请求自身 input_ids
> （文本帧 `hash_ids == input_ids`），page_id 可直接算，无需 history hash 链。
> `graph_auto_dit.py` 的 `llm.generate` / `diffusion.generate_image` 均绑
> `[history_info, kv_cache]` 即 L3，全功能路径零回归。

## 涉及文件

**主仓**
- `omni_flow/control_flow/roles/role.py` — `_bound_global_param_names`
- `omni_flow/compute_flow/llm/sglang_backend.py` — `_cache_level` 派生 + generate
  三路分流 + `_generate_no_cache`(L1) / `_generate_kv_only`(L2) + `_alloc_kv_slots_from_ids`
- `omni_flow/compute_flow/llm/request_cache.py` — 空 key guards + 实例属性
- `omni_flow/compute_flow/diffusion/sglang_backend.py` — `_cache_level` +
  `_enable_kv_reuse`/`_enable_history_persist` 拆分 + 按 level 分支 + 桥接强制回写
- `omni_flow/compute_flow/diffusion/request_cache.py` — 实例属性（enable_request_cache 标注 vestigial）
- `omni_flow/examples/hunyuan_image3_pipeline/e2e/config.yaml` — 删除 `enable_request_cache: 2` + 更新旁注

**sglang submodule**
- `server_args.py` — 新字段 + argparse
- `managers/scheduler.py`、`managers/schedule_batch.py`
- `mem_cache/memory_pool.py`
- `model_executor/model_runner.py`、`model_executor/model_runner_kv_cache_mixin.py`

## 验证建议

1. **L3 全功能回归**：跑 `graph_auto_dit.py` e2e（llm/diffusion 均绑
   `[history_info, kv_cache]`），确认 `enable_request_cache=1`
   `enable_omni_kv_cache=1`，MM 共享 KV + 多轮 history 复用无回归。
2. **L2**（有 kv 无 history）：构造只绑 `kv_cache` 的 role，两次相同 input_ids
   请求 → 第二次 `alloc_global_params_by_page_ids` 命中前缀（match_slots>0）、有
   `publish_global_params("kv_cache")`、**无** `append_to_global_parameters
   ("history_info")`；同 session 下游 role 订阅 preload 生效（验证 PD 数据同步
   在无 history 下完整）。
3. **L1**（无 kv 无 history）：确认 `enable_omni_kv_cache=0`（sglang 建 stock
   RadixCache）、backend 零 `alloc_global_params_by_page_ids("kv_cache")` 调用、
   LLM 走 `_generate_no_cache`、diffusion 走本地 KV + 伪 id 单发。
4. **CLI 透传**：确认嵌入式 diffusion Engine 的 ServerArgs 收到
   `--enable-omni-kv-cache N`（int 经 `dict_to_cli_args` → argparse 正常）。

> 未做端到端运行验证（本机缺 numpy/torch），仅完成全量 AST 语法校验 + 静态
> 门一致性核对。L2 的 `_generate_kv_only` 里 `_flush_pending_decode` 复用
> （空 tensor dict 跳过 history append）与 `committed_step` 偏移计算需重点 e2e 验证。
