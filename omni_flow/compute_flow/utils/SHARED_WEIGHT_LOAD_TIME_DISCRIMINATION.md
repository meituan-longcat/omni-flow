# 多进程权重共享 — Load 期判别方案设计文档

> 状态：**已实现，全链路 v2（owner 真构造 / follower meta 构造 + 跨类共享）**。
> 三条加载入口：
> - 主路径 `DefaultModelLoader.load_model`、RunAI streamer 都走
>   `shared_weight_v2.load_model_shared`（per-device 锁 + ckpt 哨兵分 owner/follower）。
> - 热更新走简化路径（见 §7）：直接 `load_weights + post`，不再 rebind/materialize。
>
> **owner / follower（ckpt+device 级）**：per-device 锁内用 ckpt 哨兵抢占决定角色——
> - **owner**（本 ckpt 在该卡首个）：真显存构造 → load → 校验和判别 → 逐 param 发布
>   远端 IPC（no-2×）。
> - **follower**（ckpt 已发布，如 diffusion 复用 LLM 同 ckpt 权重）：**Parameter→meta
>   构造**（关键——不 alloc 本地权重，否则在 owner 已占满的卡上真构造会 OOM）→
>   绑定 owner 的远端 IPC。
>
> **跨类共享**：share_name = ckpt_path + fqn。不同模型类加载同一 ckpt → 首个 owner
> 发布、其余 follower 绑定，交集权重只一份物理显存（修复跨类峰值翻倍 + OOM）。
>
> **同卡串行**：per-device 加载锁（MM 进程内锁，非 Redis，无 TTL——持锁者必 release，
> 其余循环死等）保证同卡任一时刻只有一个实例在构造+发布。
>
> mock 全链路单测：`omni_flow/compute_flow/utils/tests/test_shared_weight_*.py`（含 `test_shared_weight_views.py`、`test_shared_weight_strategy_reuse.py`、`test_shared_weight_factory_buffers.py`、`test_shared_weight_load_failure.py`）
> （校验和判别 / owner 发布 / **follower meta 构造防 OOM V3** / **跨类 Y 不翻倍 V4** /
> per-device 锁 / owner→follower 端到端 V6 / SkipWriteParameter 穷尽拦截）。
>
> 模块归并：权重共享相关全部集中在 `shared_weight_v2.py`；
> `shared_kv_and_weight.py` 只剩 KV 池 + 屏障 + MM 客户端单例；
> 旧 `shared_weight_allocator.py`（构造期 meta 方案）已删除。
> MM 侧新增 `acquire_device_load_lock`/`release_device_load_lock`
> （server: memory_manager.py，client: memory_manager_client.py）。
>
> 文档中每一条机制断言都标注了 `[已验证]` / `[待验证]` / `[设计推论]`，
> `[已验证]` 均有最小复现脚本 / mock 单测支撑（torch 2.9.1+cu128）。

---

## 1. 为什么放弃"构造期 meta"（根本动机）

模型 `__init__` 里有两种**结构上无法区分**的张量：

| | 真权重 | 构造期计算/赋值的张量 |
|---|---|---|
| 例子 | `q_proj.weight` | RoPE `inv_freq`、服务特有 buffer、临时量 |
| `__init__` 内是否被读/写 | 否（建完空着等 load） | **是**（立刻赋值/参与运算） |
| 能否落 meta | 能 | **不能**（meta 上 raise 或算出 garbage） |

构造期既不能靠**类型**（都是 `Parameter`/`Tensor`），也不能靠**大小**区分这两类。
纯 meta 方案强行让全部张量无值，于是：

1. 用户在 `__init__` 里对"计算型张量"的赋值/运算失效（meta 无真实存储）；
2. "服务特有变量"（每个实例应各持一份、**绝不能共享**）被误当权重。

**结论**：构造期**必须给真实显存**（保证用户操作不失效）；
**唯一能可靠区分"真权重 vs 非权重"的时点是 `load_weights`**——被
checkpoint 写过的才是真权重。

---

## 2. 判别信号：候选与验证结论

目标：判定一个 param 是否被 checkpoint 写过（=真权重），**且满足铁律**：

> **复用的必须是权重，绝不能错共享；漏判可以后补。**
> 即判别误差必须**单向偏安全**：宁可把真权重判成"非权重→各实例本地一份
> （正确，只是没省显存）"，绝不能把服务特有变量判成"权重→错误共享（正确性
> 事故）"。

| 候选信号 | 结论 | 证据 |
|---|---|---|
| `param._version` | ❌ `param.data.copy_()` 不动本体 version | `[已验证]` probe_v2 |
| 持有单一 `.data` view 监 version | ❌ per-view 计数，跨 view 不传播 | `[已验证]` probe_signals |
| storage `_version` | ❌ 同上 | `[已验证]` probe_signals |
| NaN canary | ❌ 部分写（TP shard 半填）→ 另一半仍 NaN → 误判 | `[已验证]` probe_signals |
| `.data`-return-self + override | ⚠️ `data.narrow().copy_()` 漏网 | `[已验证]` probe_quant |
| `__torch_function__` 子类 | ⚠️ airtight 但需改量化子类（缺口 D），load 期每算子进 Python | `[已验证]` probe_dispatch |
| **内容校验和（content checksum）** | ✅ **普通 storage 全写法覆盖、纯只读零侵入、失败方向偏安全** | `[已验证]` probe_checksum |
| **tensor-subclass flatten ABI** | ✅ **对外壳无 storage 的 INT8/FP8 packed Parameter 递归共享真实叶子** | `[已验证]` test V8 + H3 MM smoke |

### 2.1 最终选定：内容校验和

**机制**：load 前给每个普通-storage param 算一个廉价校验和（`abs().sum()` +
平方和），load + post-process 之后重算；**变了=被写过=真权重**。若 post-process
把它替换为 flattenable tensor subclass，则替换本身证明该 Parameter 已完成最终化，
发布阶段递归检查并共享它的 packed data/scale/zero-point 等普通 tensor 叶子。

**为什么它同时解决缺口 D 和铁律**：

1. **缺口 D 消解** `[已验证]`：普通 Parameter 路径**观察内容、不拦截调用、
   不包装子类、不碰 `weight_loader`**；无普通 storage 的 tensor subclass 不做
   reduction，而是使用 PyTorch `__tensor_flatten__/__tensor_unflatten__` 协议递归
   绑定其真实叶子。MemoryManager 不依赖 torchao 私有类名。
2. **全写法覆盖** `[已验证]`：`data.copy_` / `data.narrow().copy_()`（TP shard）
   / `data[a:b]=` / `data.mul_()`（post-process 缩放）全部改变内容 → 全部检出。
   这是 `.data`-return-self / `_version` 方案漏掉的部分写场景。
3. **失败方向偏安全** `[已验证]`：唯一失败模式是校验和碰撞（写入后三个统计量
   恰好全不变）。碰撞 → 判"未写" → 保留本地 → **各实例一份，正确，只是没省**。
   真权重被 checkpoint 写后三元组同时不变的概率天文级低；即便发生也只是少共享
   一个，符合"漏判可后补"。**绝不会发生"错共享服务特有变量"。**

**成本**：load 前后各 walk 一遍普通 param 算校验和——两次 fused reduction，
相对一次完整 load_weights 可忽略；且是一次性、非 forward 热路径。

> 量化 post-process 改形状或替换 Parameter 也兼容：普通最终 Parameter 按最终
> shape/dtype 发布；wrapper-subclass 按完整 metadata schema 和最终叶子发布。


---

## 3. 整体架构

### 3.1 判别不再需要 TrackParam 子类

选定内容校验和后，**owner 侧不再需要任何 Parameter 子类包装** —— 构造期就是
原生的（量化）Parameter，load 期只是旁路算两次校验和。这消除了原 `TrackParam`
方案对量化子类的侵入（缺口 D）。

唯一仍需的子类是 **follower 的 `SkipWriteParameter`**（现已实现，吞写）——
follower 绑定远端 IPC 后用它吞掉 load 期的重复写。

### 3.2 两个核心函数

**F1 `ensure_param_storage()` —— 构造后、load 前**

```
对每个 param（walk model.named_parameters）：
  查 MM registry（owner 已发布的"确认是权重"的 name 集合）：
    name ∈ registry  → follower 路径（见 3.4 的串行时序，逐 param 换、不留 2×）：
        alloc 远端 IPC → swap_tensors 换上 → 立即释放本地 → 包 SkipWriteParameter
    name ∉ registry  → owner 候选：保留构造期本地真显存，记录校验和 before
```

**F2 `finalize_shared_weights()` —— load_weights + 量化 post-process 之后**

```
owner：
  对每个 owner 候选 param：
    重算校验和 after；after != before  → 真权重：
        alloc 远端 IPC → 拷数据 → swap → 立即释放本地 → 发布 name 到 registry
    after == before                    → 非权重(服务特有/计算量)：保留本地，不发布
    final param 是 flattenable wrapper → 递归发布普通 tensor 叶子，按 schema 重建外壳
  mark 哨兵 ready（见 3.4）

follower：F1 已绑远端 + 已吞写，无需拷贝；name ∉ registry 的保留本地。
```

> **为什么在 post-process 之后** `[设计推论]`：量化会 repack、改 shape/dtype，
> 甚至把外层 Parameter 替换为零 data pointer 的 wrapper。必须发布最终布局；量化
> follower 先在 meta 上执行相同最终化以获得 schema，再绑定 owner 的真实叶子，
> 因而不重复 dense checkpoint I/O。

### 3.3 per-device 加载锁 + per-weight 所有权（统一路径）

**两个正交机制**共同保证"跨模型类不翻倍 + 严格 ≤1×"：

**(a) per-device 加载锁**（`acquire_role`/`release_role` → MM
`acquire_device_load_lock`）：同一张卡**任一时刻只有一个实例（不论模型类）在
构造 + 发布**。锁 key 是 **device**，不是 model_class——这是修复跨类峰值翻倍的
关键。第二个实例拿到锁时，第一个已把共享权重发布到 registry。

```
acquire_device_load_lock(device, owner_id=pid)   # 阻塞轮询直到拿到锁
  构造 real → snapshot 校验和 → load → post-process → publish_or_bind
release_device_load_lock(device, owner_id)        # 放行同卡下一个实例
```

> MM 端锁是进程内 `{device: owner_token}` 字典 + `threading.Lock`（MM 用
> `run_in_executor` 线程池，故加锁保护）。不依赖 Redis——MM 本就是同卡所有实例的
> 单一协调点。`[已验证]` test V5。

**(b) per-weight 所有权**（`publish_or_bind_weights`）：owner/follower **不再是
整实例级**，而是**每个 share_name 级**。对每个真权重逐 param
`alloc_shared_weight(share_name)` 抢占：

```
should_load=True （本实例是该 name 首个）→ owner：拷真实数据→远端 IPC，mark ready
should_load=False（已被别的实例/类发布）→ follower：swap 远端 + SkipWriteParameter 吞写
```

这样一个实例可以**同时**是"自己独有权重的 owner"和"跨类交集权重 Y 的 follower"。
B 先发布 Y、C 的同 share_name 命中 should_load=False → C 绑定 B 的 Y，**Y 只有
一份物理显存**。`[已验证]` test V4。

### 3.4 跨类命名：share_name = ckpt_path + fqn

`build_share_name(weight_root, fqn, param)`——前缀用 **ckpt 路径（model_path）**
而非 model_class 名。不同模型类加载**同一 ckpt** 的重叠权重 → 相同 share_name →
MM 端同一块 IPC → 真正跨类共享。再叠 TP/EP 拓扑后缀防切分撞名。

> 兜底：`publish_or_bind_weights` 对每个 alloc 回来的 shared 做 shape/dtype 校验，
> 撞名（同 name 不同权重）会 raise，不会静默错共享。

### 3.5 禁止 2× 峰值：per-device 锁 + 逐 param 即时释放

> **硬约束**：任何实例瞬时峰值 ≤ 1×（单份权重）+ O(单个最大 param)。

统一路径下所有实例都**真显存构造**（保证 §1 的 `__init__` 计算型张量赋值不失效），
不再区分 owner/follower 的构造方式。no-2× 由两点保证：

1. **per-device 锁串行**：同卡任一时刻只有一个实例在构造，不会 N 个实例的本地
   全量权重同时存在 → 无跨实例叠加。
2. **逐 param 即时释放**：`publish_or_bind_weights` 对每个权重
   alloc/bind→swap→`del`+`empty_cache`，额外瞬态只有"当前一个 param"，
   实测全程 ≤ 1×+ε `[已验证]` probe_stream。

```
for param in written_weights:            # 逐个，一次只多持有 1 个 param 副本
    shared, should_load = alloc_shared_weight(share_name)   # +1 param
    if should_load: shared.copy_(param)  # owner 拷数据
    swap_tensors(param, wrap(shared))    # 换成远端 storage
    del wrap; empty_cache()              # -1 param，立即归还本地
```

- **owner 实例**：构造本地 1×；逐 param 搬远端即释放本地 → 全程 ≤ 1×+ε。
- **binder 实例**（跨类交集 Y）：构造期该权重本地 1 份，绑定时 swap 成远端共享
  （0 增量）+ 立即释放本地那份 → 净增 0。远端 Y 是共享物理显存，不翻倍。

> **取舍**：统一"真显存构造"比旧"follower 全 meta 构造"多了 binder 实例构造期的
> 本地权重瞬态，但被 per-device 锁串行化 + 逐 param 释放兜住，仍 ≤1×。换来的是
> **单一代码路径**（无 owner/follower 分叉）+ **跨类正确共享**，且不再依赖
> "follower 对权重落 meta"那套白名单机制（连带消除其"__init__ 读权重数值踩 meta"
> 的残留风险）。


---

## 4. 已知缺口与边界（逐条对应应对）

| # | 缺口 | 性质 | 应对 |
|---|---|---|---|
| A | 部分写（`data.narrow().copy_()`，TP shard）漏判 | **已解** | 内容校验和观察内容、与写法无关，全覆盖 `[已验证]` probe_checksum |
| B | 同卡多实例并发构造 → 峰值叠加 | **已解** | per-device 加载锁串行化构造（§3.3a）+ 逐 param 即时释放（§3.5）`[已验证]` test V5 / probe_stream |
| C | 量化 post-process 改形状 | **已解** | post-process 后按最终 shape/dtype 或 packed schema/叶子发布 |
| D | 量化 Parameter 子类无外层 storage | **已解** | 递归消费公开 flatten ABI；MM 只管理普通叶子，meta follower 重建外壳 `[已验证]` V8 + H3 INT8/FP8 |
| E | 校验和碰撞（写后三统计量全不变） | 偏安全 | 碰撞 → 判"未写" → 保留本地 → 正确但不省显存；天文级低概率，符合"漏判可后补" |
| F | 构造期本地峰值 | 物理 1× | 真显存构造；publish_or_bind 逐 param 搬远端即释放本地（§3.5），全程 ≤ 1×+ε `[已验证]` probe_stream |
| G | 跨模型类共享（B、C 交集 Y） | **已解** | ckpt 哨兵分 owner/follower + share_name=ckpt_path+fqn：Y 只发布一份，follower 绑定复用 `[已验证]` test V4 |
| H | owner publish 中途失败 → 锁 release → 半发布 registry | 边界 | 已发布 name 的 IPC 数据完整（先 copy 后 mark）；owner 进程抛异常退出；未发布 name 由后续实例重新抢占为 owner。属罕见 config/shape bug `[设计推论]` |
| I | follower OOM（在 owner 已占满的卡上真构造） | **已解** | follower 走 `follower_param_meta_context`：Parameter→meta 构造（零本地权重）+ 绑定远端。回归自实测 OOM（diffusion 复用 LLM 同 ckpt）`[已验证]` 日志 + test V3/V6 |
| J | follower 的**服务特有 Parameter** 值丢失 | **已知边界** | follower meta 构造会把**所有** `nn.Parameter`（含 `__init__` 里赋值、非 checkpoint 的服务特有 param）落 meta → 其 `__init__` 赋值丢失 → `follower_bind_weights` fallback 成 `torch.zeros`（不再 `empty`：见 §9.3，基线可判别）。owner 不受影响（真构造）。**规避**：服务特有状态应放 **non-persistent buffer**（不被 meta patch，真显存保值）而非 `nn.Parameter`；或该 param 由 load_weights 从 ckpt 写入。另见 **回填（§9，已实现）**：首个 follower 在 load 后把独有**真权重**（checksum 判别被写过）发布进 IPC，后续同卡 follower 命中共享 → 独有权重也只一份物理显存；load 未写的服务特有 param 仍保留本地、不误共享。`[已验证]` test V3 / V7 |

> **铁律复述**：所有判别误差单向偏安全——漏判→各实例本地一份（正确，不省）；
> **永不**错判→错误共享服务特有变量。校验和 + "follower 只信 owner 的
> registry、不自判别" 双重保证了这一点。缺口 J 是 follower meta 构造的固有代价
> （与旧构造期 meta 方案同源），非新引入——服务特有状态用 buffer 规避。


---

## 5. 模块组织（归并后）

- **`shared_weight_v2.py`**（权重共享全部逻辑）：拓扑探测 `_detect_tp/ep_size_rank`、
  IPC 命名 `make_shared_weight_name` / `build_share_name`（ckpt_path 前缀）、
  `normalize_device`、`SkipWriteParameter`（吞写 param，穷尽 in-place override +
  `.data`-return-self）、内容校验和判别、per-device 锁 `acquire_role`/`release_role`、
  统一发布/绑定 `publish_or_bind_weights`（per-weight owner/follower）、高层编排
  `load_model_shared`。
- **`shared_kv_and_weight.py`**（仅基础设施）：`SharedKVAndWeightManager`
  单例 + MM 客户端 + KV 池 `alloc_global_params`/`free_global_params`/
  `sync_global_params_page_count` + 同步屏障 `kv_pool_barrier`。**不再含任何权重
  共享代码**。v2 通过 `mgr.params_manager` 用 MM 的
  `alloc_shared_weight`/`mark_shared_weight_loaded`/`get_shared_weight` +
  `acquire_device_load_lock`/`release_device_load_lock`。
- **`memory_manager.py` / `memory_manager_client.py`**：新增 per-device 加载锁
  RPC（server 端进程内 `{device: owner_token}` 字典 + `threading.Lock`）。
- **`shared_weight_allocator.py`**：已删除（旧构造期 meta 方案）。
- 模型侧改动：longcat `correction_bias` 传 Parameter 本体（现已改）**依然需要**
  （`swap_tensors` 保 identity 的前提不变）。

---

## 6. 测试

`omni_flow/compute_flow/utils/tests/test_shared_weight_*.py`：

- V1 校验和判别真权重 vs 服务特有（构造期赋值、不在 checkpoint 的 param）
- V2 单实例：真权重发布远端、非权重保留本地
- V3 同 ckpt 第二实例：真权重命中 registry → 绑定远端 SkipWriteParameter（IPC 同源）
- **V4 跨类共享**：B、C 不同模型类同 ckpt，交集 Y 只发布一份（物理份数==1）
- V5 per-device 锁：同 device 二次 acquire 阻塞、release 后放行
- V6 `load_model_shared` 端到端（发布 + 锁自动释放）
- **V7 follower 回填（§9）**：owner 发布子集 → 首个 follower 回填独有真权重
  （V7a `follower_bind_weights` 返回 fallback+zeros 基线 / V7b 回填 unique、跳过
  非权重 / V7c 二次 follower 命中共享、物理份数==1 / V7d `load_model_shared` 端到端）
- SkipWriteParameter 穷尽 in-place 拦截 + 读路径无副作用
- 哨兵 owner/follower 角色分流 + SkipWrite 吞掉 reload 写（V6）
- SkipWriteParameter 穷尽 in-place 拦截 + 读路径无副作用

---

## 7. 热更新（in-place reload）—— 简化路径

`model_runner.update_weights_from_disk` 复用**已构造**的 `self.model` 原地 reload，
调 `load_weights_and_postprocess(model, weights, target_device)`。

关键洞察：**初次 load 后，共享语义已固化在 param 类型里（per-weight）**——
- 某权重的 **owner 实例**：该 param 是指向 IPC 的普通 `Parameter`，重新 `copy_`
  即真写进共享显存；
- 该权重的 **binder 实例**（跨类交集 Y 的复用方）：该 param 是
  `SkipWriteParameter`，自动吞掉写、不污染共享显存。

因此热更新**无需再 rebind / materialize / 重新判别 / 重新抢 per-device 锁**，
`load_weights_and_postprocess` 简化为直接 `model.load_weights(weights)` + 量化
post-process。共享正确性由 param 类型天然保证。

> 这也是为什么旧的 `rebind_model_params_to_shared_weights` /
> `materialize_meta_buffers` / `mark_owned_weights_loaded` 全部删除后，热更新仍
> 正确：它依赖的不是那套机制，而是初次 v2 load 固化下来的 param 类型。

### 7.1 已知边界

- **per-weight 写覆盖**：热更新时每个权重只有其 owner 实例真写进共享 IPC，所有
  binder 实例（含跨类复用方）立即看到新值——这正是共享的目的。binder 各自的
  `load_weights` 被 SkipWrite 吞掉，不重复写、不冲突。跨类场景同理：交集 Y 的
  owner（先加载那类）重写 Y，另一类的 binder 吞写、读到新 Y。
- **不重抢 per-device 锁是安全的**：热更新是对已固化的 model 原地 reload，不新建
  IPC、不改 param 类型、无构造期峰值 → 无需串行化。多实例同时热更新时，各自只
  写自己 own 的权重（binder 吞写），无跨实例写冲突。
- 若热更新需要改变模型结构 / 形状（量化方案切换等），不在简化路径覆盖范围——
  那种场景应走完整 fresh-load（重新 `load_model`，重走 per-device 锁 + 判别）。

---

## 8. 后续真机验证项

1. longcat 多实例真机：**显存峰值严格 ≤ 1×**（owner + N follower 同卡）。
2. IPC 正确性：follower forward 输出与 owner 一致。
3. compile / cuda-graph 兼容：follower 的 SkipWriteParameter 在 capture 下行为正确。
4. 严格串行：哨兵在真实多进程并发启动下无 race。
5. 量化模型（含 `process_weights_after_loading` repack）端到端校验和判别正确。

---

## 9. follower 独有真权重回填 IPC（方案 A，已实现）

> 状态：**已实现**（`_publish_param` / `follower_backfill_weights` +
> `load_model_shared` follower 分支接入）。单测 V7a-V7d 覆盖回填与二次 follower 共享。
>
> 对应缺口 J 的"回填"应对：follower 有、owner 没有的真权重（如 diffusion 复用 LLM
> 同 ckpt 时的 `patch_embed` / `final_layer` / `time_embed` / `time_embed_2`），
> follower 在自身 load 完后把它们发布进 IPC，供**后续同卡 follower**命中共享，
> 闭合"独有权重永不进 IPC"的收益缺口。

### 9.0 文档 vs 当前代码的口径漂移（先澄清，避免误读）

§3.2/§3.3 描述的是**统一路径 `publish_or_bind_weights`**（owner/follower 不分叉、
per-weight 所有权）。但**当前 `shared_weight_v2.py` 实际是分叉实现**：

- owner 走 `owner_publish_weights`（真显存构造 → checksum 判别 → 逐 param 发布）；
- follower 走 `follower_param_meta_context`（Parameter→meta 构造）+
  `follower_bind_weights`（命中 registry 绑定、未命中 `torch.empty` 本地物化）。

本节方案**基于实际的分叉代码**落地。（文档 §3 的统一路径愿景与本次改动不冲突，
若将来收敛成统一路径，本节的回填逻辑天然被 per-weight 所有权覆盖，可整体删除。）

### 9.1 问题精确定位（已实证）

`load_model_shared` 的 follower 分支时序（当前代码）：

```
meta 构造 → follower_bind_weights → load_weights → postprocess
```

- **owner = LLM**（先抢到 ckpt 哨兵）：只构造 LLM 子集，发布 359 个权重；
  diffusion 专属的 38 个 param owner 从不持有、从不发布。
- **follower = diffusion**（后到）：构造完整模型（397 param）。
  `follower_bind_weights` 里这 38 个 `get_shared_weight` 返回 None → 走 else 分支
  `torch.empty` **本地物化**，之后由 follower 自己的 `load_weights` 填入真实数据。

**缺口**：这 38 个 param 是普通本地 `nn.Parameter`，**永不回填 IPC**。若同卡再起
第二个 diffusion follower，它对这 38 个同样 miss → 各自本地一份 → 白占 (N-1) 份。

> 实证：两份 e2e 日志（旧/新代码）均为 `bound(共享)=359 fallback(本地物化)=38`；
> 38 个 diffusion param 名在 MM 端**只出现 `get_shared_weight_meta: not found`**，
> 从无 `allocated` / `-> ready`（即从未进 IPC）。

### 9.2 关键约束：数据就绪时点

follower 的 38 个 fallback param 在 `follower_bind_weights` 阶段**尚无真实数据**
（刚 `torch.empty`），要等 `load_weights` + `postprocess` 跑完才是最终值（含量化
repack）。**故回填必须发生在 `postprocess` 之后**，不能在 bind 阶段就地做。这与
owner "在 post-process 之后才 publish" 的约束同源（§3.2 F2 / 缺口 C）。

### 9.3 方案 A：无条件回填 follower 独有真权重

三处改动，全部集中在 `shared_weight_v2.py`；**MM 侧无需改动**——直接复用现成的
`alloc_shared_weight` / `mark_shared_weight_loaded`。

**改动 1 — 抽出公共发布单元 `_publish_param`（owner/follower 共用）**

当前 `owner_publish_weights` 的循环体（alloc→copy→swap→mark，含 no-2× 的
`del`+`empty_cache`，及 should_load=False 时绑定复用）抽成一个 per-param 辅助：

```
_publish_param(manager, model_or_param, fqn, param, weight_root, device) -> bool:
    share_name = build_share_name(weight_root, fqn, param)
    shared, should_load = alloc_shared_weight(name, shape, dtype, device)
    shape/dtype 校验（不符 raise，防撞名错共享）
    if should_load:  shared.copy_(param.detach()); new = nn.Parameter(shared)
    else:            new = SkipWriteParameter(shared)          # 竞态：已被别人发布，绑定复用
    拷 vars → swap_tensors(param, new) → del → empty_cache
    if should_load:  mark_shared_weight_loaded(name, device)
    return should_load
```

`owner_publish_weights` 改为调用它（行为不变，纯重构，防止两处 publish 逻辑漂移）。

**改动 2 — `follower_bind_weights` 记录 fallback 清单 + load 前基线**

- else 分支：`torch.empty` **改 `torch.zeros`**（基线为 `(0,0,0)`，任何非全 0 权重
  load 后 checksum 必 `!=` 基线 → 判别方向绝对偏安全；只会漏判全 0 权重，无所谓）。
- 收集 `fallback_fqns`，并在物化后对每个 fallback param 记 `before[fqn] = param_checksum(param)`。
- 函数返回 `(fallback_fqns, before)`（原来无返回值）。

**改动 3 — 新增 `follower_backfill_weights` + 编排接入**

```
follower_backfill_weights(manager, model, weight_root, device, fallback_fqns, before):
    for fqn in fallback_fqns:
        param = model.get_parameter(fqn)
        if param_checksum(param) == before[fqn]:   # 未被 load 写过 → 非权重，保留本地
            continue
        _publish_param(manager, model, fqn, param, weight_root, device)
    log(backfilled=..., skipped_non_weight=...)
```

`load_model_shared` follower 分支（现 line 543-551）在 `postprocess` 之后加一行：

```
follower_bind_weights → (fallback_fqns, before)
load_weights
postprocess
follower_backfill_weights(..., fallback_fqns, before)   # 新增
```

### 9.4 为什么正确、无并发风险

- **数据就绪**：回填在 `load_weights`+`postprocess` 之后，param 已是最终值。
- **判别同源偏安全**：沿用 checksum diff（`zeros` 基线更稳），只回填"被写过"的真
  权重；follower 独有的非权重（服务特有/计算量）仍保留本地，不误共享。铁律不破。
- **无竞争**：per-device 加载锁全程持有到 `release_role`（`load_model_shared` 的
  `try/finally`），follower 回填时**独占该卡**。`alloc_shared_weight` 的
  `should_load` 抢占语义作二次保险：即便未来放宽锁，竞态也退化为"别人先发布→我
  绑定 SkipWriteParameter"，仍正确。
- **no-2×**：`_publish_param` 逐 param 搬远端即 `del`+`empty_cache`，瞬态额外只有
  当前一个 param（§3.5 同款）。
- **闭合缺口**：后续同卡 diffusion follower 到达时，38 个 name 已 ready →
  `follower_bind_weights` 命中 if 分支绑定共享 → 独有权重也只一份物理显存。

### 9.5 影响面与测试

- 改动仅 `shared_weight_v2.py`（1 文件 3 处）；MM、编排入口、模型侧均不动。
- `test_shared_weight_v2.py` 新增 **V7 follower 回填**：owner 只发布权重子集，
  follower 构造超集 → 首个 follower 回填独有权重（fallback→backfilled）；再起
  第二个 follower → 独有权重命中共享（bound 计数含独有、fallback=0）。
- 缺口表（§4）J 行的"应对"更新：从"只能本地物化"补为"首个 follower 回填 IPC、
  后续 follower 共享（§9）"。

### 9.6 边界

- **owner 覆盖面仍取决于启动顺序**：本方案不改"谁当 owner"。LLM 先到时 owner 仍
  只发 359；回填把差集补进 IPC，但**首个 diffusion follower 那一份差集权重是本地
  load 后 copy 进 IPC 的**（一次 copy 成本，38 个小 param，可忽略）。若希望 owner
  一开始就覆盖全集，需改角色判定（让"模型更全"的实例优先当 owner）——不在本方案。
- **owner 是全集、follower 是子集**的反向场景本就无缺口（follower 全命中），回填
  逻辑对其 `fallback_fqns` 为空、自然 no-op。

### 9.7 回填暴露的 MM server IPC 生命周期 bug 及根治（2026-07-01 实战）

首次在 `hunyuan_image3_pipeline/e2e` 跑回填即崩，暴露一个**潜伏已久、与回填无关**的
MM server bug。记此以免再踩。

**现象**：diffusion follower 回填最后一个独有权重 `final_layer.model.1.2.bias`
（`(32,)` bf16=64B）时，TP0/cuda:0 在 client 端重建 IPC 句柄崩：
`rebuild_cuda_tensor → t.set_() → RuntimeError: Trying to resize storage that is
not resizable`。worker 死 → 永不到 `kv_pool_barrier` → LLM owner 在 barrier 死等
（`arrived=2 expected=4`）→ 整个启动卡死。

**根因（不在回填代码，在 MM server）**：`memory_manager.py::alloc_shared_weight`
分配 tensor 后**只把 `IpcMeta`（纯元数据）存进 `shared_weights_dict`，tensor 作为局部
变量在 alloc 返回后被 GC**。CUDA IPC 导出的 storage 存活依赖引用计数：

- owner(LLM) alloc ckpt 哨兵（`(1,)` int8，地址 `0x402000000`）→ consumer 重建后不留引用；
- follower(diffusion) alloc 哨兵（cache hit）→ 同样不留引用；
- 两侧 consumer 释放 + **server 也不持有** → 哨兵 CUDA storage 被回收 → 地址还给 allocator；
- 45s 后回填的 64B 小张量 `bias` **复用了哨兵那块地址** `0x402000000` → 导出的新 IPC
  句柄与 consumer 侧 `CudaIPCTypes` 缓存残留的旧哨兵 mapping 撞基址 → `set_()` 落到脏
  storage → 崩。

> 之前没炸，只是从没在"哨兵地址被回收后又 alloc 小张量复用它"这个条件下运行过；
> 回填第一次制造了该条件。**并非回填逻辑本身错误**。

**根治（改 `memory_manager.py`）**：新增 `self.shared_weights_tensors: Dict[str,
torch.Tensor]`，`alloc_shared_weight` 分配后 `shared_weights_tensors[map_key] =
tensor` 持有**强引用**，与 `shared_weights_dict` 同 key、同生命周期、永不清理（共享
权重语义即进程存活期常驻）。CUDA storage 被 server 钉住 → 地址永不被 allocator 复用
→ `set_()` 脏句柄场景从根上消失。owner / 回填 / 后续 follower 命中全部受益。
**不额外浪费显存**：钉住的都是本就该常驻的权重，多留的哨兵仅几百字节。

**安全网（改 `shared_weight_v2.py`）**：`load_model_shared` follower 分支对
`follower_backfill_weights` 包 `try/except` 降级；`follower_backfill_weights` 内部
逐 param 也 try/except。回填是纯优化，任何失败只 log.warning、保留本地、继续走到
`kv_pool_barrier`，**绝不再让回填成为启动致命路径**。

**测试**：`test_shared_weight_v2.py`
- `V7e`：桩注入 alloc 失败 → 回填降级、模型仍可用（本地保留）、不抛出。
- `V7f`：真实 `MemoryManager.alloc_shared_weight` 后 `shared_weights_tensors` 持有
  强引用、GC 后地址不变（直击根因）。

