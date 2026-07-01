# omni-flow 控制流重构计划（结构化 Prompt）

> 基于分支 `feature/beta_diffusion_jingfu_3`（HEAD `5c470e8`）的当前实现重构。
>
> 本文档是对 `omni_flow/control_flow/` 当前控制流实现的彻底重构规范。
> 现有实现的核心问题：在原始的"数据信号 + 控制信号"框架上，为应对菱形依赖、多帧 yield、ECC、不可达、跨 GC 串行、frame_idx 帧序保序等场景，逐步堆叠了 `expend_path_list / wait_path / active_path / path_owner / accumulated_dependencies / diamond_partial_match / expected_ctrl_count / per-frame deepcopy / chunk_intermediate_sinks / propagated_other_dep_keys / pre-pass / M1~M4 contribution / pre_list / pending_data ack / active_senders 计数 / triggered_keys 墓碑 / no-fanout 兜底 / register_seq_unit_or_wait / seq_next_expected_frame / `_omni_flow_frame_idx` 显式标注` 等十余层补丁，单文件 `role.py` 已达 184KB、`graph_parser.py` 120KB、`dependence_manager.py` 59KB，且仍存在 `test_concurrent_gc_deadlock.py` 这类未修复的并发死锁。
>
> 重构目标：用**"桶（Bucket，4 元组按 activation_id 路由）+ SLB 节点排队 + 控制信号 + 业务零负担"**模型替换现有所有特例化机制，使语义可一句话讲清，并对**任意层数的菱形嵌套 / 多帧 yield**原生支持。**业务侧 forward 函数完全零负担**——旧契约"何时写 `_omni_flow_frame_idx`"整体取消，框架自动维护所有保序信息（§5 / §6）。

---

## 0. 重构边界（必须严格遵守）

> ⚠️ **本次重构只动 `omni_flow/control_flow/` 内部实现，不改任何外部接口**。
> 控制流之外的模块（`data_flow/` / `compute_flow/` / `discovery/` / `roles/batching_strategy/` / `roles/session_lock.py` / 业务 Role 实现 / sglang fork）一律不修改。下面列出**绝对不能改**的接口，重构必须在这条边界内完成。

### 0.1 与数据流（data_flow）的接口——保持原状

- **`TensorMeta` / `AllocationInfo`** 数据结构原样使用，控制流不重新定义。
- 上游 yield 出口的 dict value 类型（`TensorMeta` / `List[TensorMeta]` / `AllocationInfo`）保持原现有语义。
- `memory_manager.alloc_info_list_to_tensor_meta` 等转换函数原样调用。
- `release_tmp_cache(rid, session_id)` 等内存释放钩子语义不变。

### 0.2 与计算流（compute_flow）的接口——保持原状

- **业务 Role 的 forward 函数签名 / yield 协议不变**：
  - `async def forward(self, **input_params) -> AsyncIterator[Dict]`
  - yield 的 dict 含字段名、值类型、`meta` / `user_meta` 等特殊字段保持现有约定
- **`_omni_flow_frame_idx` 业务契约整体取消**（详见新 §5）：新模型 framework 自动判定 multi-yield 并维护所有保序字段（activation_id / producer_yield_idx / SeqId），业务 forward 不再需要写任何保序字段。旧业务文件中残留的 `_omni_flow_frame_idx` 标注会被新框架忽略，建议业务侧逐步清理但不强制。这是"业务侧不需要改一行代码"的强化版——比旧契约更宽松（旧契约要求按位置正确写，违反则 hang；新设计完全无要求）。
- **DSL 新增字段保留**（§1.4 新分支引入）：`Role.needs_kv_pool_barrier` / `_interface(passthrough_keys=...)` / `RoleRef` / `GlobalParametersRef` / `GlobalParameters.name` 自动回填——重构沿用，业务侧不感知。
- `interrupt(interface, session_id)` / `cancel_graph_call(rid, reason)` 等取消接口保持原签名。

### 0.3 与 transport 的接口——schema 改动是开放问题

- HTTP 路由 `/_omni_flow_` 与 `/_graph_call_callback_` 路径名保持。
- `router_callback_url` / `ipc_path` / 同机 IPC 快通道机制保持。
- **数据帧 payload schema 是否能改**：见 §13 开放问题——若不允许冷切换，则 §9.3 的 schema 改动需要降级为"在现有 schema 上加可选字段"，控制流内部按新字段工作、外部 sglang fork 暂不依赖新字段。
- 服务发现（`discovery/register.py`）、负载均衡（`load_balance_strategy.py`）的对外接口不动。

### 0.4 与会话 / 批处理的接口——保持原状

- `roles/session_lock.py`（SessionLockManager）原样保留，重构不动。
- `roles/batching_strategy/`（DynamicBatching 等）原样保留，控制流仍按 `BatchingStrategy` 配置选择策略。

### 0.5 重构允许动的范围

控制流**内部**可以彻底重写：

- `dependence/dep_contribution.py / dependence_manager.py` 整个改写
- `graph/graph_parser.py` 把运行期判据逻辑抽出，新增 `static_plan.py`
- `roles/role.py` 中的 `_parse_and_send_one_request / _process_dependency_and_forward / _handle_graph_call_callback / graph_call` 主流程下沉到新 `runtime/`
- `graph_call/pending_rid_tracker.py / progress_callback_sender.py` 重新设计

控制流**对外**调用接口（被业务 Role / 业务 graph 文件 / sglang 调用）一律保持向后兼容；数据帧 schema 在 §13 拍板之前按"可加新字段、不破坏旧字段"做。

### 0.6 落地实施提醒

每个 Phase（§12）合入主线前**必须额外验证**：

1. 业务侧 hunyuan / deepseek 等现有 graph 文件**不需要改一行**就能跑通；
2. sglang fork 不需要同步改动就能正常通信（除非 §13 拍板允许 schema 冷切换）；
3. `data_flow/` / `compute_flow/` / `discovery/` / `roles/session_lock.py` / `roles/batching_strategy/` 不被本次重构 PR 触及；
4. 上游业务侧的 yield 协议**业务零负担**——旧 `_omni_flow_frame_idx` 契约整体取消，新框架自动维护所有保序字段，业务 forward 不感知（旧标注被忽略，可逐步清理）。

任何违反这 4 条的 PR 必须先回到设计阶段重新讨论。

### 0.7 阅读须知

- 本文档假设阅读者已通读 `omni_flow/control_flow/` 现有实现，至少看过：
  - `graph/graph_define.py`、`graph/graph_parser.py`
  - `dependence/dependence_manager.py`、`dependence/dep_contribution.py`
  - `roles/role.py` 中的 `_parse_and_send_one_request` / `_process_dependency_and_forward` / `_handle_graph_call_callback` / `graph_call`
  - `graph_call/pending_rid_tracker.py`、`graph_call/progress_callback_sender.py`（含新加的 `active_senders` 计数）
  - `graph/test_graph/` 下的 6 个回归 graph
- 重构允许彻底改写、不保留向后兼容，但**必须保留**现有 graph DSL（`Role / _interface / _graph_call / Placeholder / GlobalParameters / Graph` 这套定义形式）以及外部对接接口（HTTP/IPC 路由、`/_omni_flow_`、`/_graph_call_callback_`、register/discovery、launch_order）。
  - 注：`Role.needs_kv_pool_barrier` 字段（同 device co-locate KV-pool 评估同步屏障）在 `feature/beta_diffusion_control_flow_refactor` 分支保留；重构沿用此字段。
- 重构后所有 `graph/test_graph/*.py` 的回归图都必须在新实现下跑通，并保持等价语义。新增测试用例见 §10。

---

## 1. 现有实现要点回顾（重构必须替换 / 必须保留 的边界）

### 1.1 图 DSL 与拓扑分析（必须保留）

- `graph_define.Role / _interface / _graph_call / Placeholder / GlobalParameters / Graph` 这套用户面 API **完全保留**。
- `GraphParser` 在导入 graph 文件前把 `Role` 替换为 `RecorderRole`，通过 AST 反射出每个 role 的调用、解包目数、参数名（含 `inputs / inputs_or / wait_outputs_or / finish_flags_or / global_parameters / load_balance / batching_strategy / input_name_map / output_name_map / wait_output_name_map / finish_flag_name_map`）。这套**反射建图机制保留**。
- 由 `GraphParser` 生成的中间结构（`Graph / InterfaceNode / GraphCallNode / Dependency / GlobalParameterInfo / BatchingStrategyInfo / LoadBalanceInfo`）保留。
- **拓扑分析必须重写**，新版只输出干净的"节点 + 有向边 + 拓扑标签"，不再耦合具体的运行时 dep 字段（见 §3）。

### 1.2 现有控制流的核心机制（重构后被统一替换）

| 现有机制 | 重构后由谁替代 |
| --- | --- |
| `expend_path_list / wait_path / active_path / path_owner / claim_owner / M1~M4 contribute_path / accumulated_dependencies / pre-pass` 一整套路径累积体系 | **slot 静态命名 + 集合判据**：slot 由解析期算定，ctrl 帧带 slot 标签直接归位，桶看 `required ⊆ received ∪ unreachable` 触发（§3.4 / §4.7） |
| `expected_ctrl_count / chunk_intermediate_sinks / propagated_other_dep_keys` | slot 数静态等于直接前驱数；每节点完成自动按 ctrl_edges 发 ctrl，无需运行期推导 |
| `seq_active_units / seq_wait_queue / extract_frame_idx` 第二/三层 seq | **§6 SLBController**：仅 SessionLoadBalance 节点排队，per `(session_id, gc_rid, role.interface)`，按 first_seq 钉死起点 + seq 严格串行 |
| `pending_rid_tracker / pending_data / active_senders` graph_call 终止检测 | **§7 ActivityTracker**：统一的"在飞节点单元"集合，集合空 → system_finish |
| `triggered_keys` 墓碑 | **§4.6 tombstone**：桶 DONE/DEAD 后保留 bucket_id 至 GC 结束 |
| `cancel_graph_call / 后台 _gc_cleaner_loop` | ActivityTracker + session-scoped GCQueue 统一管控（§6.6） |
| `graph_call_lock / dependency_lock` 全局锁 | **§8 每 GC 单 Actor**，去除全局大锁 |

> ⚠️ 现有 `test_concurrent_gc_deadlock.test_concurrent_same_session_gc2_deadlocks` 暴露的"同 session 并发两个 GC 时 GC2 卡死"必须根治——重构通过把跨 GC 串行提到 graph_call 调用入口（§6.6），切断"sink role 内排队 + 迟到回调写回 active"的死锁链。

### 1.3 必须保留的外部行为

- `Role.launch_order` 分阶段启动 + `needs_kv_pool_barrier` 同 device 同步屏障。
- HTTP/IPC 双 transport（`router_callback_url`、`ipc_path` 同机快通道）。
- `/_omni_flow_` 数据帧、`/_graph_call_callback_` 进度帧。
- 服务发现（`discovery/register.py`、`load_balance_strategy.py`）与 batching（`roles/batching_strategy/dynamic_batching.py`）。
- `output_name_map / input_name_map / wait_output_name_map / finish_flag_name_map` 的字段重命名语义。
- graph_call 的 `wait_outputs_or` 多次回调 + `finish_flags_or` 终止条件。
- `interrupt(interface, session_id)` / `abort` / `cancel_graph_call(reason)` 取消语义。
- 现有 `graph/test_graph/` 6 个回归图的语义。

### 1.4 新分支新增的 DSL 能力（必须在重构后继续支持）

> 本节是基于 `feature/beta_diffusion_control_flow_refactor` 分支（HEAD `e5686e2`）相对于先前快照的新增内容。重构后这些能力**全部保留**，slot 模型不影响这些 DSL 层特性。

#### 多图（multi-graph）支持

一个 RoleImpl 实例可同时承载多个 graph：

```python
# RoleImpl 接受 graph_path: str | List[str]
role_impl = RoleImpl(name="llm", graph_path=["graph_a.py", "graph_b.py"], ...)

# 内部按 gid 路由：
self.graph_parsers: Dict[str, GraphParser]   # gid → parser
self._name_to_gid: Dict[str, str]            # graph_call name → gid
```

`gid`（graph_id）派生规则：取该图首个 `graph_call` 的 name；若图无 `graph_call` 则用 path basename 兜底。详见 `graph_parser.py::derive_graph_id` / `assemble_graph_parsers`。

跨图启动期一致性校验（`validate_graph_parsers`）：

1. `graph_call` name 跨图唯一
2. `role.interface` 名跨图唯一
3. role `launch_order` / `needs_kv_pool_barrier` 跨图一致
4. 同名 `GlobalParameters` 跨图日志告警（具体属性匹配交业务保证）

运行期 graph_id 在请求 meta 链路中流动（`http_request.meta.meta["graph_call"]["graph_id"]`），所有路由方法（analyze_downstream / classify_graph_call_keys / get_reachable_nodes_for_graph_call / check_sequence_depency）按 gid 路由。

**slot 模型对接**：每个 GC 的 `BucketRegistry` 隶属某个 `gid`；运行期 `gc_rid` 与 `gid` 共同决定桶 ID 路由。重构期间 `BucketId` 的 `gc_rid` 字段已含 GC 唯一性，多图共享同一 ActivityTracker 但按 gid 隔离（详见 §A.10 组件作用域）。

#### `RoleRef` / `GlobalParametersRef`：跨图引用

多图共享同一组 Role / GlobalParameters 时，**仅一张图允许写 `Role(...)` 定义，其余图按相同变量名写 `RoleRef()` 引用**：

```python
# graph_define.py（定义图）
llm = Role(launch_order=1, needs_kv_pool_barrier=True)
history_info = GlobalParameters()

# graph_other.py（引用图）
llm = RoleRef()                    # 自动按变量名 "llm" 跨图绑定
history_info = GlobalParametersRef()
```

启动期校验：
- 同名 Role 仅能被一张图作为定义图
- 每个 RoleRef 必须有同名定义存在
- 否则 `ValueError`

`GraphParser` 期 `RecorderRoleRef` 与 `RecorderRole` 行为一致（`is_ref=True`），多图组装时按 name 解析回定义图实例。

**重构对接**：拓扑分析期把 ref 节点替换为定义图的真实节点，slot / ctrl_edges / has_bucket 等静态产物按合并后的全图算定。Ref 节点本身不进 BucketRegistry，但在 graph_call 路由时按 name 命中后正常激活。

#### `passthrough_keys`：业务侧字段透传

`_interface(passthrough_keys={...})` 让框架自动把 input 字段注入 forward 输出 dict（在 `output_name_map` 之前）：

```python
# DSL
llm.generate(
    inputs=[sampling_params, request_step, ...],
    passthrough_keys={
        "sampling_params": {},                              # 仅在 input 中存在时透传
        "request_step": {"return_none_if_missing": True},  # 缺失也注入 None
    },
)
```

属性：
- `return_none_if_missing` (bool, 默认 False)：True 时 input 缺失也以 None 注入；False 时缺失则不注入
- 空 dict `{}` 等价于"仅在 input 存在时透传"
- 若 forward 输出已含同名 key → `ValueError`（避免静默覆盖）

**slot 模型对接**：透传字段按 yield dict 字段命中规则参与下游 ctrl_edges dispatch（§9.1 字段过滤），与 forward 自己 yield 的字段同等待遇。即"业务 forward 没产出的字段，框架补上"。

#### `GlobalParameters.name` 自动按变量名回填

`GlobalParameters` 的 `name` 字段现在是 `Optional[str] = None`——graph 加载时按模块顶层变量名自动回填：

```python
# 旧写法（仍兼容）
history_info = GlobalParameters(name="history_info")

# 新写法（推荐）
history_info = GlobalParameters()      # name 自动回填为 "history_info"
```

`graph_parser._backfill_global_parameter_names` 在 `_auto_assemble_graph` / `_build_variable_name_map` 时执行。

#### `graph = Graph(...)` 可省略：模块作用域自动组装

graph 文件未显式定义 `graph = Graph(...)` 时，`_auto_assemble_graph` 自动从模块作用域收集所有 `RecorderRole` / `GlobalParameters` 实例组装成 Graph：

- 顶层 RecorderRole 实例自动入 `roles`
- 顶层 `GlobalParameters` 实例自动入 `global_parameters`（含 `name` 回填）
- 同 id 实例去重保留首次声明顺序
- 私有 `_xxx` 变量跳过

适用于单文件 graph 脚手架；多图 join 时由 driver 端按图分别 parse 后合并。

### 1.5 必须保留的全部现有能力清单（重构必须 1:1 支持）

> **本节是落地前最后一道兜底检查**：重构后控制流必须支持下方列出的**所有**当前分支已有能力。任一能力丢失即视为重构未完成。已在前述章节展开的引用对应章节；未单独章节展开的在本节补 § 引用 + 简明说明。

#### A. DSL 层（业务侧编写 graph 文件用到的所有特性）

| # | 能力 | 文档展开位置 |
| --- | --- | --- |
| A1 | `Role(launch_order=, needs_kv_pool_barrier=)` | §1.3 / §1.4 |
| A2 | `RoleRef()` 跨图引用 | §1.4 |
| A3 | `GlobalParameters(name=)` + 自动按变量名回填 | §1.4 |
| A4 | `GlobalParametersRef()` 跨图引用 | §1.4 |
| A5 | `Graph(roles=, global_parameters=)` 显式 + `_auto_assemble_graph` 自动组装 | §1.4 |
| A6 | `_interface` 全部 9 个参数：`name / inputs / inputs_or / batching_strategy / global_parameters / load_balance / join_by_inputs / input_name_map / output_name_map / passthrough_keys` | §3 / §9 / §1.4（passthrough_keys）；**`join_by_inputs` 详见 §1.5.附 1** |
| A7 | `_graph_call` 全部 9 个参数：`name / inputs / inputs_or / wait_outputs / wait_outputs_or / finish_flags / finish_flags_or / input_name_map / wait_output_name_map / finish_flag_name_map` | §1.3 / §0.2 |
| A8 | `BatchingStrategy.{NoBatching, DynamicBatching, ContinueBatching}` 三种策略 | §1.5.附 2 |
| A9 | `LoadBalanceStrategy.{RoundRobinLoadBalance, SessionLoadBalance, BroadcastLoadBalance}` 三种策略 | §1.5.附 3 |

#### B. 运行期机制

| # | 能力 | 文档展开位置 |
| --- | --- | --- |
| B1 | 多图（`graph_path: list`）+ gid 路由 | §1.4 / §A.9 MultiGraphPlan |
| B2 | 菱形依赖等齐 / 嵌套菱形（任意层数） | §4 / §4.5 |
| B3 | 多帧 yield + 嵌套 multi-yield source | §4.1 / §5 |
| B4 | 不可达 / empty / error / cancel reason 透传 | §4.4 |
| B5 | `passthrough_keys` 业务字段透传 | §9.2.5 |
| B6 | 序列依赖 SessionLoadBalance 排队 | §6 |
| B7 | DynamicBatching 接口批处理 | §1.5.附 2 |
| B8 | session_lock（`SessionJobLock` per-session per-job RLock） | §1.5.附 4 |
| B9 | `RequstCountLimitLock`（per-session 请求并发上限） | §1.5.附 5 |
| B10 | KV-pool barrier（`needs_kv_pool_barrier` + `kv_pool_barrier.wait()`） | §1.5.附 6 |
| B11 | `launch_order` 分阶段启动 + `wait_lower_order_roles_ready` | §1.5.附 7 |

#### C. graph_call API

| # | 能力 | 文档展开位置 |
| --- | --- | --- |
| C1 | `await graph_call(...)` 异步生成器，按帧 yield `GraphCallResult` | §6.6 / 附录 B |
| C2 | `graph_call_with_cancel(on_result, on_cancel, timeout)` 高级 wrapper | §1.5.附 8 |
| C3 | `cancel_graph_call(rid, reason)` / `interrupt(interface, session_id)` / `abort(...)` | §4.4.7 |
| C4 | `GraphCallResult` 类：kind ∈ {wait, finish, error}, 含 `resource_free_fn` 钩子 | §1.5.附 9 |
| C5 | `_test_mode`（子类直接注入 `graph_parsers` / `_name_to_gid`，跳过 GraphParser 构造） | §1.5.附 10 |

---

#### 附 1：`join_by_inputs`

`_interface(join_by_inputs=[ph1, ph2])`：声明这些 input 字段必须按 join 规则等齐才能触发激活——slot 模型下等价于"对应字段所在的 OR group 的 critical_slot 由 join_by_inputs 中的 placeholder 决定"，直接由 §3.3 / §4.4.4 critical_slot 判定覆盖。

#### 附 2：BatchingStrategy

- `NoBatching`：每个请求独立 forward，无批处理
- `DynamicBatching`：请求入队 `DynamicBatchingManager`（`roles/batching_strategy/dynamic_batching.py`），按窗口 / 大小聚合成 batch 后调一次 forward；forward 输出按请求拆回单条
- `ContinueBatching`：vLLM 风格连续批处理，业务侧 forward 自己管理 batch 状态（框架不做拆分）

slot 模型下：每个请求仍对应独立的 ActivityKey + 桶；DynamicBatching 在 controller 层把多个 ActivityKey 的 forward 调用合并到 `DynamicBatchingManager`，输出回来后按请求 ID 路由回各自的 ctrl_edges 通路。**业务侧不感知 batching；slot / ctrl_edges 行为不变**。

#### 附 3：LoadBalanceStrategy

- `RoundRobinLoadBalance`：默认；按轮询选 worker 实例
- `SessionLoadBalance`：同 session_id 路由到同一 worker 实例（业务侧需要 session 内状态保持时用）→ 该 worker 实例的 §6 SLBController 入站排队 + 严格串行
- `BroadcastLoadBalance`：同时下发到所有 worker 实例（如全实例广播配置更新）→ slot 模型下表现为"一个 ARRIVED ctrl 复制为 N 份按 dp_idx 分发"，下游 N 个独立 BucketRegistry 各自处理

#### 附 4：session_lock（`SessionJobLock` per-session per-job RLock）

`SessionLockManager.get_session_lock(session_id, job_name, cls)` 提供 per-session per-job 的 RLock 上下文管理器：

```python
with self.get_session_lock(session_id, "kv_cache_alloc", MyRole):
    # 同 session 同 job 名的多个并发请求互斥
    ...
```

业务侧（compute_flow）使用，控制流框架只需保留 SessionLockManager 实例可用。重构沿用 `roles/session_lock.py`，不在重构范围。

#### 附 5：`RequstCountLimitLock` per-session 请求并发上限

`_acquire_request_cache_limit_lock(session_id) → RequstCountLimitLock` 限制同 session 在 cache 资源紧张时的并发请求数（防 OOM）。业务侧 graph_call 内部用 `with` 持有。重构沿用此机制，控制流提供 `_acquire_request_cache_limit_lock` 入口。

#### 附 6：KV-pool barrier

`needs_kv_pool_barrier=True` 的 role 在评估 KV pool / page 大小前必须等同 device 所有同步成员就绪：

```python
# 业务侧 role 实现里
omni_flow.compute_flow.utils.kv_pool_barrier.wait()   # 同步等所有 needs_kv_pool_barrier=True 的 role 加载完
free_hbm = torch.cuda.mem_get_info()[0]
kv_pool_size = compute_kv_pool_size(free_hbm)
```

控制流在启动期按资源 layout 推算"同物理 device 上有多少同步成员"，barrier 由 compute_flow 模块实现；控制流只需保留启动顺序对接（§1.5.附 7）。

#### 附 7：`launch_order` 分阶段启动 + `wait_lower_order_roles_ready`

每个 role 启动时调 `wait_lower_order_roles_ready()`，等待所有 `launch_order < self.launch_order` 的 role 就绪后才对外服务。重构沿用此机制，控制流保留 `launch_order` 字段 + 启动期等待逻辑。

#### 附 8：`graph_call_with_cancel`

```python
async def graph_call_with_cancel(
    interface_name: str,
    session_id: str,
    input_params: dict,
    on_result: Callable[[GraphCallResult], Awaitable[bool]],   # 每帧回调，返回 False 触发 cancel
    on_cancel: Optional[Callable[[], Awaitable[None]]] = None,  # cancel 时调用
    timeout: Optional[float] = None,                            # 超时自动 cancel
):
    """高级 wrapper：封装 await graph_call() 的 async for 循环 + 超时定时器 +
    transport 断链检测，适合 entry 层使用。"""
```

控制流必须保留此 API。slot 模型下：`graph_call_with_cancel` 内部调 `graph_call()` + 监控 `on_result` 返回值 + 触发 `cancel_graph_call(rid)` → 走 §4.4.7 cancel 路径。

#### 附 9：`GraphCallResult` 类

```python
@dataclass
class GraphCallResult:
    kind: Literal["wait", "finish", "error"]
    data: Dict[str, Any]                    # wait/finish 类型：业务返回字段；error 类型：error 信息
    rid: str                                # graph_call rid
    resource_free_fn: Optional[Callable] = None
    """资源释放钩子。业务侧消费完 result 后必须调 result.resource_free_fn() 释放
    框架持有的临时资源（tmp_cache / tensor 引用等）。"""
```

slot 模型下：每条 ctrl/数据帧到达 graph_call 入口节点的 wait_outputs / finish_flags 桶时，框架封装为 `GraphCallResult` yield 给业务侧。`resource_free_fn` 由框架在生成 `GraphCallResult` 时绑定到对应 tmp_cache / tensor 引用。

#### 附 10：`_test_mode`

`RoleImpl.__init__(_test_mode=True)`：跳过 `GraphParser` 构造，子类必须自行赋值 `self.graph_parsers: Dict[str, GraphParser]` + `self._name_to_gid: Dict[str, str]`。重构后保留此机制，单测必需。

---

## 2. 重构后的核心模型（一句话总览）

> **桶（Bucket）只存在于汇聚点**——节点某 OR group 有 ≥2 个直接前驱（`is_join=True`，§3.3）。**直连节点（线性链 / 源节点 / 菱形 pre-sink 等单前驱节点）没有桶**——上游每帧 yield 完成后立即发 ARRIVED + 数据 + SLOT_EOS（同一帧三件套，共享当前 yield 的 activation_id），下游 controller 直接调度本节点 forward。**例外（菱形 pre-sink → 累积桶）**：当这条出边的下游是"本节点多 yield 累积进的同一个桶"时，命中帧只发 ARRIVED + 数据，**SLOT_EOS 推迟到 generator 耗尽**统一补发（§4-alt.3.1 "SLOT_EOS 延后"），避免桶在第一个命中帧就 fire 丢后续帧。SLOT_EOS 累积语义发生在下游汇聚桶里，pre-sink 自己仍是直连节点。
>
> **每条到达汇聚桶的路径**在图解析期被命名为一个静态 slot（`SlotId = edge_id`）；汇聚桶持有 `required_inputs (Set) / slot_required_fields (Dict[Slot,Set[field]]) / received_inputs (Dict[Slot, List[payload]]) / slot_eos (Set) / unreachable_inputs (Set)`，slot 满足 = 上游已 EOS 该 slot 且 received 字段并集覆盖该 slot 声明的全部字段（字段覆盖，§9.1-bis）。汇聚桶触发条件 = tombstone 未死 + required ⊆ received_satisfied ∪ unreachable。**桶 ID 是 4 元组 `(gc_rid, owner_node, or_group, activation_id)`**，activation_id 由 sha256 公式（§4.1）从上游 producer_yield_idx 递归算定——同一上游激活的同一次 yield 流向同一汇聚点 OR group 落同桶；多帧 yield 自动分桶。
>
> **桶嵌套通过 slot 静态命名 + ctrl 消息流表达**——内层 sink DONE 时按静态拓扑发 ctrl 填外层桶的某 slot，桶之间不持有对象引用。某节点不可达时向 ctrl_edges 发 UNREACHABLE 信号，桶按 slot 关键性决定是否 DEAD 并递归传播。
>
> **保序只在 SLB 节点**——SessionLoadBalance 节点是唯一保序锚点（§6）：入站按 SeqId 排队 + 严格串行 + 出站重打新 SeqId 给下游。其他节点（含直连、汇聚）不参与排队。**业务 forward 完全无感**——SeqId / producer_yield_idx / activation_id 全部由框架在 controller 层维护。
>
> **ActivityTracker 对所有节点统一**——每次激活注册一条 ActivityKey、forward + ctrl 发完后注销，跟节点有没有桶无关。in_flight 集合空 → graph_call system_finish。

五个核心概念（剩余各节均围绕它们展开）：

1. **Node Activation**：节点的一次"forward + yield"。一次激活可能产出 0 / 1 / 多帧 yield。所有节点（不论是否有桶）激活时都向 ActivityTracker 注册一条 ActivityKey。
2. **Bucket（仅汇聚点）**：图解析期识别为汇聚点（`is_join=True`：OR group 有 ≥2 个直接前驱）的节点，每个 `(gc_rid, owner_node, or_group, activation_id)` **4 元组**对应一个桶。`activation_id` 由 §4.1 的 sha256 公式从"上游 activation_id + 上游节点 + producer_yield_idx + 本 OR group + 本节点"递归算定。桶的 `required_inputs` 来自静态拓扑（slot 集合）；运行期通过填 `received_inputs / slot_eos / unreachable_inputs` 推进状态。**直连节点（含线性链中间节点 / 源节点 / 菱形 pre-sink）没有桶**——上游来一帧就 forward 一次。
3. **SeqId（分段保序标签）**：消息上的可选字段 `Optional[Tuple[NodeKey, int]]`，承担"分段点之间传递保序信息"的职责。**不贯穿 graph_call**——multi-yield 节点和 SLB 节点是两类生产者，普通节点只透传，SLB 节点入站消费。详见 §5。
4. **Control Signal**：节点每次 yield 完成都发一条控制信号（与数据帧合并发送，§9.3）。承载 `(producer_node, slot_id, activation_id, producer_yield_idx, seq_id, kind ∈ {ARRIVED, SLOT_EOS, PARTIAL, UNREACHABLE})`。**ARRIVED 与 SLOT_EOS 是 slot 完成的两个阶段；UNREACHABLE 与 SLOT_EOS 互斥；PARTIAL 是"本帧未命中、上游未结束"的旁路信号（下游忽略，§4-alt.3.1）**。**PARTIAL 被收窄到唯一场景**：只在「本节点多 yield」且「下游是累积桶」时对没命中帧发；其余没命中一律发即时 UNREACHABLE（§4-alt.3.1）。该场景下命中帧的 **SLOT_EOS 延后到 generator 耗尽**补发（让累积桶等齐所有帧再判 fire）。
5. **ActivityTracker**：全局唯一的"在飞节点单元"集合，统一对所有节点（不论是否有桶）跟踪 forward 生命周期；集合空 → graph_call system_finish。

> 所有现有的 `wait_path / active_path / expend_path_list / path_owner / accumulated_dependencies / ECC / propagated_other_dep_keys / M1~M4 contribute_path / pre-pass / SequentialChain / 业务 _omni_flow_frame_idx 标注 / fast path` 在新模型里全部消失——它们当年存在的理由通过"slot 静态命名 + activation_id 递归 + SeqId 分段 + SLB 排队"四类机制各管各的领域，运行期逻辑大幅简化。

### 2.5 多帧 yield 分桶机制（业务零负担）

> 新模型**整体取消**旧业务契约（旧版要求业务侧菱形 pre-sink 不写 `_omni_flow_frame_idx`、source / 嵌套 source / 线性 multi-yield 节点写）。**业务 forward 函数零负担**——既不写也不读任何保序字段，所有分桶 / 排序 / 排队信息由框架在 controller 层自动维护。

新模型分桶 / 排序的语义：

| 场景 | 实现机制 |
| --- | --- |
| source N 次 yield → sink N 个独立桶 | controller 自动给每帧打 producer_yield_idx → activation_id 公式吸收 → 下游分 N 桶 |
| 菱形 pre-sink 多 yield 累积到下游同一汇聚桶 | 同一上游激活内多次 yield 共享同一 activation_id（公式按"上游 activation_id"递归）→ 下游汇聚桶累积；桶内 payload 按 producer_yield_idx 自动排序 |
| source 身份判定 | controller 运行时按 `async for` yield 计数自动判定（§5.3）——同接口动态身份切换（hunyuan preprocess 文字单帧 vs 图文多帧）零业务负担 |
| 单帧拓扑 | 单 yield 节点不打 SeqId，下游全程透传 None；activation_id 公式按 producer_yield_idx=0 算定 |
| 嵌套 source（外层与内层都 multi-yield）| activation_id 公式天然递归吸收上游 activation_id → 任意层嵌套自动支持 |
| SLB 节点跨激活保序 | SLB 节点维护 `(session, gc, interface)` 计数器，入站按 SeqId 排队、严格串行、出站打新 SeqId。详见 §6 |

**业务侧契约**：与旧分支完全不同——旧分支要求业务侧根据节点在拓扑里的位置决定是否写 `_omni_flow_frame_idx`，新模型完全无要求。业务 forward 不需要因控制流重构改一行 yield 代码（旧契约本来就在业务侧很少被正确使用，违反时 hang 的脆弱契约现彻底消失）。

---

## 3. 拓扑分析（图解析期 → 静态产物）

### 3.1 图模型

把图建为有向图 `G = (V, E)`：

- `V`：所有 `InterfaceNode` 与 `GraphCallNode`（含 graph_call 入口与出口语义）。
- `E`：每条边带 5 元组属性 `(src, dst, src_output_keys, dst_input_keys, edge_kind)`，其中：
  - `edge_kind ∈ {DATA_FORWARD, GC_WAIT, GC_FINISH}`：
    - `DATA_FORWARD`：常规数据流（`inputs / inputs_or`）。
    - `GC_WAIT`：graph_call 的 `wait_outputs_or` 引用（"X 等 Y"）。
    - `GC_FINISH`：graph_call 的 `finish_flags_or` 引用。
  - `dst_input_keys` 用于决定下游节点 OR group 命中，`src_output_keys` 用于决定上游 yield 时哪些字段算"对这条边有效"。

**多图组装**（§1.4 多图）：每张 graph 文件 parse 出独立 `Graph` 对象，driver 端调 `assemble_graph_parsers` 组装 `Dict[gid, GraphParser]`。`RoleRef` / `GlobalParametersRef` 在多图组装阶段按变量名解析回定义图，slot / ctrl_edges 等静态产物按合并后的全图算定（详见 §A.9 StaticPlan 多图扩展）。

### 3.2 OR group 结构

下游节点的输入声明为 `inputs_or: List[List[Dep]]`。运行期沿用现有语义："任意一组（AND of fields within group）满足即触发本节点"。**汇聚点（has_bucket=True）的每个 OR group 对应一个独立 Bucket 槽位**，groups 之间互斥（任意一组先满足就激活本节点，其他组的桶被一并清理）。直连节点的 OR group 由 controller 在数据到达时按字段命中直接选择。

### 3.3 节点拓扑分类（取代现有 `diamond_partial_match / convergence_nodes`）

为每个节点 `v` 在每个 OR group `g` 上计算下列静态标签：

- `is_join(v, g)`：该 OR group 中 `len(direct_predecessors) >= 2`，即汇聚点。
- `is_diamond_join(v, g)`：在该 OR group 上至少存在两条来自共同祖先 `A` 的不同路径（其中至少一条经过中间节点）—— 即真菱形。`A` 是 `v.g` 的"菱形源"。
- **`has_bucket(v, g)`**（控制是否建桶的关键判定）：
  ```
  has_bucket(v, g) = is_join(v, g)
  ```
  即：节点 v 在 OR group g 上有 ≥2 个直接前驱时建桶；否则不建桶。

  `has_bucket=True` 的节点（汇聚点）按 §4-alt 完整桶机制运行。
  `has_bucket=False` 的节点是直连节点——上游每发一帧 controller 直接调度 forward，不进 BucketRegistry，不参与 §4-alt.6 触发判据。

  > **关于菱形 pre-sink 多 yield 的累积**：累积发生在**下游汇聚桶里**（下游本来就 `is_join=True`，下游桶通过 `slot_eos` + `received_inputs` 累积），不是发生在 pre-sink 自己身上。pre-sink 自己仍是直连节点：上游来一帧就 forward 一次。**命中帧发 ARRIVED + 数据**；不命中帧发 PARTIAL（**仅因为下游是累积桶**，下游忽略，§4-alt.3.1）。**SLOT_EOS 不再同帧发**——pre-sink → 累积桶是"多 yield + 累积桶"场景，命中帧的 SLOT_EOS 推迟到 generator 耗尽时由 `_flush_deferred_eos` 统一补发（否则第一个命中帧就会让桶 fire、丢后续帧，§4-alt.3.1"SLOT_EOS 延后"）。generator 耗尽时：命中过的边补发延后 SLOT_EOS（桶此刻判 fire）；全程没命中过的边补发 UNREACHABLE(empty)（桶 DEAD）。pre-sink 的多 yield 累积+分桶语义靠 §4.1 规则 C（diamond_root 决定 activation_id）实现——M 次 yield 产生的 M 帧 activation_id 全部相同，自然落同一汇聚桶；桶内多帧按 `producer_yield_idx` 保序。**注意**：这套"命中 ARRIVED / 不命中 PARTIAL / SLOT_EOS 延后"**只对"多 yield 且下游是累积桶"的边成立**；对普通直连边（下游非桶）、per-seq 分裂桶边、单 yield，不命中发即时 UNREACHABLE、命中同帧发 SLOT_EOS（§4-alt.3.1）。
- **`multi_yield(v)` 不在静态分类**：见 §2.5，是否多帧由运行时业务侧在 yield 时是否写 `_omni_flow_frame_idx` 字段判定，而不是静态声明。静态分析只识别"该节点的下游消费链路里**可能**遇到多帧"（即下游有 ReorderBuffer），但不预设 v 自己一定多帧。
  - 例外：被 `wait_outputs_or` 引用的节点天然是多帧入口（graph_call 多次回调），可静态识别。
- `nested_diamond_depth(v)`：v 所在的菱形嵌套层数（外层菱形的 sink 同时是内层菱形的 source 时 +1，可任意深）。该层数只用于估算桶嵌套深度上限，不影响触发判据。

### 3.4 静态控制信号边表

对每个 `(sink, group, source_diamond_root_A)` 三元组，在解析期穷举出：

- `expected_ctrl_count`：本次激活下，sink 期望从这个 source 收到的"末端 pre-sink ctrl"份数。等于"独立间接分支末端节点（terminal pre-sinks）"数量加上"是否有直连"（直连贡献 1）。
- `ctrl_edges`：`List[CtrlEdge]`，`CtrlEdge` 字段为 `producer / sink / or_group / slot_id / src_fields / dst_fields`（见 `static_plan.py` 的 `CtrlEdge`）。producer yield 时按 `src_fields` 命中决定发 ARRIVED 还是 UNREACHABLE(empty)；多层嵌套的 frame 维度**不**记在 ctrl_edge 上，而是由帧上的 `diamond_roots`（§4.1.3）承载。

> **关键判据明确化**："谁发 ctrl 给 sink" 不再用现有 `propagated_other_dep_keys` 的 ad-hoc 规则，而是直接读 `ctrl_edges`：每个 producer 在自己 yield 完成时按 `ctrl_edges` 给目标 sink 直接发，不需要 path_owner / claim_owner 来去重。

`ctrl_edges` 的计算规则（替换现有 `dep_contribution.collect_m1~m4`）：

1. 找出 `(sink, group)` 的所有"末端 pre-sink"集合 `T`：从 sink 反向 BFS 找直接前驱，对每个直接前驱 `p`，若 `p` 自身又是同一 `(sink, group)` 的菱形 source，则它会被进一步穿透（其上游会替它发 ctrl），不计入 `T`；否则 `p ∈ T`。
2. 对每个 `t ∈ T` 沿 t 的 frame 轴产出 `expected = expected * t.frame_count_static`（若 `t.multi_yield` 且 frame 数静态可推；不静态可推时记 `expected_per_frame`，运行期由 §5 frame reorder 推进）。
3. 若 `(sink, group)` 有从 `A` 直连的边，加 1。
4. 嵌套菱形：内层桶视为外层桶的"一个子桶"，外层桶的 `expected` 不展开内层细节，只在子桶（"内层 sink 的桶"）"完整结束"后将其计入 1 份外层 ctrl。这就是 §4.4 的递归桶嵌套。

### 3.5 序列依赖（取代现有 seq_unit / SessionLoadBalance 隐式通道）

序列依赖在 DSL 级别**显式化**：

- `LoadBalanceStrategy.SessionLoadBalance` 仍然保留，但语义重新定义：声明该接口"按 session 串行"，等价于在该接口的输入端加一个 **Sequential Bucket（§6）**。
- 新增显式标注 `_interface(..., sequential_key=lambda input: input["prefix_len"])`：当用户希望按业务键（如 prefix_len）排序而非到达序时，传入一个键提取函数。这个标注**取代**现有的 `seq_next_expected_prefix / record_seq_unit_extend` 自动抓字段。
- 跨 graph_call 的串行（同 session 多个 GC 排队）：由 §7 system finish 监督器在 GC 维度做 **session-scoped GC 串行队列**，**不**复用接口级 seq queue（杜绝 `test_concurrent_gc_deadlock` 死锁）。

### 3.6 解析期校验（fail-fast）

下列错误在解析期直接 raise，不进入运行：

1. graph 引用了未在 `Graph(roles=...)` 声明的 role / GlobalParameters。**已实现**——但在 `graph_parser.py::_validate_graph_completeness`（建图期），**不在** `validate_static_plan` 里。
3. graph_call 的 `wait_outputs_or / finish_flags_or` 字段不被任何节点输出（接收方永远不会被回调）。**已实现**（`validate_static_plan`，static_plan.py:1066-1089）。

> **`validate_static_plan` 的实际范围比本列表多**：除 check #3 外，它还实现了两项 `activate_by_count` 校验——(a) `activate_by_count` 的 key 必须属于该节点 inputs 声明的字段；(b) 动态阈值引用的 count 字段必须真实存在为一条 slot。以及 §9.1-ter 提到的"静态 int 阈值 < 0 报错"。这三项不在本节早期列表里，但已落地。

下列校验**尚未实现**（`validate_static_plan` 里是 TODO / pass，见 `static_plan.py` 末尾 Known-issues #2/#3），当前不会在解析期 raise，需要时按 Phase 推进补齐：

2. 嵌套菱形外层 sink 的 group 未覆盖所有内层 sink（避免内层 ctrl 找不到外层桶）。**未实现**（留待 Phase 3）。
4. 静态可识别的循环依赖（不允许节点 A 的某 OR group 直接或间接依赖 A 自己）。**未实现**（`_compute_diamond_roots` 用 BFS 不会死循环，但没有显式环检测 raise）。

> 注：原列表中的 "source 多帧 yield 但 sink 未承载 frame 维度"、"multi_yield=True 但下游不消费多次" 已删除——multi_yield 是运行时判定（§2.5），无法在解析期预判。代价：业务在 yield 写错 `_omni_flow_frame_idx` 字段会在运行时被发现（重复激活 / 桶等不齐），不在 fail-fast 范围内。

---

## 4. Bucket：核心数据结构（slot 模型）

桶的内部状态用 slot 集合表达：`required_inputs / received_inputs / slot_eos / unreachable_inputs`——slot 是边的静态命名（图解析期算定），ctrl 帧带 slot 标签直接归位。桶之间不持有引用，嵌套语义靠 slot 静态命名 + ctrl 消息流自动产生。

### 4.1 桶身份：BucketId 4 元组 + activation_id 唯一计算口径

#### BucketId 结构

桶 ID 由 4 元组唯一索引：

```python
class BucketId(NamedTuple):
    gc_rid: str                # 跨 GC 隔离
    owner_node: NodeKey        # 哪个节点的桶
    or_group: str              # 哪个 OR group(无 OR 时固定 "_default")
    activation_id: str         # 桶身份(§4.1.2 唯一计算公式)
```

#### 字段分工（避免与其他保序字段混淆）

| 字段 | 用途 | 位置 |
| --- | --- | --- |
| `activation_id` | **桶分桶**——上游运行时算定填到下游消息上 | 消息上 + 进 BucketId |
| `producer_yield_idx` | **桶内 payload 排序**——同 slot 同激活内局部计数 | payload 上 |
| `seq_id` / `first_seq` | **SLB 入站排队**——分段保序标签 | 消息上(详见 §5 / §6) |
| `diamond_roots` | **算 activation_id 的辅助状态**——沿路径继承的菱形源链 | 消息上(详见 §4.1.3) |

四类字段各管各的，**业务侧 forward 不感知任何一个**（全部由框架在 controller 层维护）。

#### 4.1.2 activation_id 唯一计算公式

> **真实符号名**：下方函数在代码里是 `controller.py::NodeController._compute_downstream_activation_id`（文档此前称 `compute_activation_id_for`，仅伪代码命名）。它内部据 `has_bucket` 二分调 `bucket.py::compute_activation_id_diamond`（规则 C）或 `compute_activation_id`（规则 A），两者都 sha256()[:16]。

**只有一条公式**——按下游属性二分：

```python
def compute_activation_id_for(upstream_msg, downstream_node, downstream_or_group):
    """
    上游运行时给下游 (downstream_node, downstream_or_group) 发消息时,
    计算该消息上要填的 activation_id。
    """
    if static_plan.has_bucket(downstream_node, downstream_or_group):
        # 下游是汇聚点(is_join=True)
        # → 用"该汇聚点的菱形源(diamond_root)"算 activation_id
        # → 菱形所有路径汇向同一桶,自然累积
        root = static_plan.diamond_root_for(downstream_node, downstream_or_group)
        # diamond_roots 是 list；按 root_node 遍历查找（见 controller._lookup_diamond_root）
        root_state = next(e for e in upstream_msg.diamond_roots
                          if e.root_node == root)            # 沿路径继承的状态
        return sha256(
            upstream_msg.gc_rid +
            root_state.root_activation_id +         # 菱形源的 activation_id
            root_state.root_node +                  # 菱形源的 node_key
            str(root_state.root_producer_yield_idx) +    # 菱形源在产生本激活时的 yield idx
            downstream_or_group +
            downstream_node
        ).hexdigest()[:16]

    else:
        # 下游不是汇聚点(单前驱)
        # → 普通递推公式:吸收当前上游的 producer_yield_idx
        # → multi-yield K 帧 → K 个不同 activation_id → 下游分 K 桶
        return sha256(
            upstream_msg.gc_rid +
            upstream_msg.activation_id +
            upstream_msg.from_node +
            str(upstream_msg.producer_yield_idx) +
            downstream_or_group +
            downstream_node
        ).hexdigest()[:16]
```

**关键不变量**：

- **同一上游激活、同一次 yield、流向同一汇聚点 OR group 的所有路径** → activation_id 相同（因为 root 字段相同）→ 落同一桶 → 菱形累积自动成立
- **multi-yield 菱形源 K 次 yield** → K 个不同 root → 下游汇聚点分 K 桶
- **multi-yield 非菱形源（直连下游）** → producer_yield_idx 进 sha256 → 下游分 K 桶
- **嵌套菱形** → diamond_roots 是 list-of-roots，每个 OR group 用对应层级的 root 算（§4.1.3）

#### 4.1.3 diamond_roots：沿路径继承的菱形源状态

每条数据帧 / ctrl 帧上携带 `diamond_roots` 字段——一个 list，每项是一个嵌套层级的菱形源状态条目（按 `root_node` 唯一，查找靠遍历，见 `controller.py` 的 `_lookup_diamond_root`）：

```python
diamond_roots: List[DiamondRootEntry]

@dataclass(frozen=True)
class DiamondRootEntry:                  # transport.py
    root_node: NodeKey                   # 菱形源 node_key
    root_activation_id: str              # 菱形源激活时自己的 activation_id
    root_producer_yield_idx: int         # 菱形源产生本帧时的 yield idx
    or_group_at_join: OrGroupId          # 该 root 在汇聚点命中的 OR group
```

**维护规则**（由 controller 在产生消息时填）：

1. **普通节点 / pre-sink**：原样**透传**入站 `diamond_roots` 不动
2. **菱形源节点**：自己产生消息时，把"自己作为某汇聚点 Z 的 root"这条 `DiamondRootEntry` 追加进 list（按 `root_node` 去重）。具体哪些 Z 把自己视为 root 由 `static_plan.is_diamond_root_for(self, downstream_join)` 决定（解析期算）
3. **汇聚点节点**：自己 forward 完产生下游消息时，作为新一段路径的起点——重置/继承 diamond_roots 取决于自己是否又是某下游汇聚点的 root

**典型场景对照**：

| 场景 | 节点 B 的 diamond_roots 维护 | 下游 Z 的 activation_id |
|---|---|---|
| 线性链 A→B→Z（Z 单前驱） | B 透传或 B 自己作为某 Z 的 root | 用规则 A 普通公式 |
| 菱形 A→{B, direct}→Z（B 是 pre-sink） | B 透传 A 写的 root（A 是 Z 的 diamond_root）| 用 A 的 root 算（B 多 yield K 次→activation_id 都相同→累积进同一桶） |
| 菱形源 A multi K → {B, direct} → Z | A 第 i 次 yield 写 root={A: (aid_A_i, A, i)}；B/direct 透传 | 不同 i → 不同 root → Z 分 K 桶 |
| 嵌套菱形外层 A→...→M→{D, direct}→Z（M 自己也是 Z 的 root）| diamond_roots 同时有 A 和 M 两层 | 按 Z 的 OR group 决定用哪层 root（§4.1.4 解析期算 `diamond_root_for(Z, or_group)`）|

#### 4.1.4 解析期需要算的两个静态产物

- `static_plan.has_bucket(node, or_group) -> bool`：节点 v 在 OR group g 上是否有 ≥2 个直接前驱（§3.3）
- `static_plan.diamond_root_for(downstream_join_node, or_group) -> NodeKey`：该汇聚点 OR group 的菱形源是哪个节点（反向 BFS 找最近的"多条路径分叉点"）

`is_diamond_root_for(node, downstream_join)` 是 `diamond_root_for` 的反向索引——节点产生消息时按这个查"我对哪些下游汇聚点是 root"，是则在 diamond_roots 里追加自己一条。

#### 没有"未来桶"概念

上游真发数据/ctrl 进来下游才 lazy 创建桶——上游没发对应 producer_yield_idx 的帧，下游就不会创建对应桶。这同时解决"跨请求 yield 数变化"和"嵌套 source 任意层数"两个问题，无需 tombstone 通配。

### 4.2 slot 是什么

> **slot = 一条到达 sink 桶的路径的静态名字。**

slot 是**边的属性**，不是节点的属性。Z 在 OR group g 上每有一个直接前驱 + 一条直接边，就有一个 slot。slot 名字由图解析期穷举（§3-alt）。

> **slot 何时算"满足"**：不是"这条边来了任意数据"就满足，而是**该 slot 声明的全部字段都到达**（字段覆盖，§9.1-bis / §4.7）。一条 slot 可能承载上游的多个字段（如 deepseek `prefix_matching → generate` 同时带 `prefix_len, recompute_len`），这些字段由上游**同帧 yield**一次性发出（同帧不变量），下游 subset 判定一次到齐才算 slot 满足。

举例：菱形 `A → {B, direct} → Z`：
- Z 有 2 个直接前驱：B、A（A 同时作为直连边的源）
- 因此 Z 有 2 个 slot：`SLOT_Z_via_B`、`SLOT_Z_direct_from_A`
- A 既经 B 间接、又直连 Z，**A 的间接贡献被 B 屏蔽**——SLOT_Z_via_B 由 B 完成时填，A 不直接填它
- slot 数 = sink 直接前驱数，**不是所有路径数**

嵌套菱形 `A → {B, C} → M → {direct, ...} → Z`：
- Z 的 slot：`SLOT_Z_via_M`、`SLOT_Z_direct_from_M_layer_source`（按 Z 直接前驱算）
- M 的 slot：`SLOT_M_via_B`、`SLOT_M_via_C`（按 M 直接前驱算）
- M 完成时给 Z 发 1 条 ctrl 填 `SLOT_Z_via_M`，B/C 的存在被 M 屏蔽
- 嵌套深度被自然分层吸收，不会组合爆炸

### 4.3 类设计

```python
@dataclass
class Bucket:
    bucket_id: BucketId  # (gc_rid, owner_node, or_group, activation_id) 4 元组

    # required / received / unreachable —— 单调
    required_inputs: FrozenSet[SlotId]   # 静态算定，构造后不变
    # 每条 slot 静态声明的字段集（= 该上游往本 sink/group 路径提供的全部字段）。
    # slot 满足判据用它做字段覆盖检查（§9.1-bis / §4.7），不是"received 非空即满足"。
    slot_required_fields: Dict[SlotId, FrozenSet[str]] = {}
    # received_inputs: Dict 而非 Set —— 同 slot 可被中间 multi-yield 节点多次填充
    # （契约见 §4.1 "中间节点多 yield 桶内累积"）
    received_inputs: Dict[SlotId, List[FramePayload]] = {}
    slot_eos: Set[SlotId] = set()    # 上游对该 slot 已 EOS（不再有更多 payload）
                                     # slot 真正满足 = slot ∈ slot_eos AND
                                     #   received[slot] 字段并集 ⊇ slot_required_fields[slot]
                                     # 见 §9.1-bis "全量命中 + 字段覆盖判据"
    unreachable_inputs: Set[SlotId] = set()       # 上游报 UNREACHABLE 时填
    error_payloads: Dict[SlotId, Dict] = {}       # reason="error" 时附带的 error_payload，
                                                  # 桶 DEAD 时透传到下游（见 §4-alt.3.6）

    # 关键性分类（§3-alt 解析期算定）
    critical_slots: FrozenSet[SlotId] = frozenset()
    # 关键 slot：业务硬依赖、无 OR 兜底，不可达时桶必须 DEAD 而非空触发
    # 非关键 slot：OR group 内有兄弟可兜底，不可达时只是 received 永不达，但其他 slot 到齐仍可触发

    # 数据：没有独立的 `payload` 字段——上游沿 slot 发的数据全部累积在
    # received_inputs[slot] 的 FramePayload 列表里（见上）。fire 时由 collect_inputs
    # 按字段名聚合、按 producer_yield_idx 排序后交给业务 forward。

    # 注：桶内 payload 排序按 producer_yield_idx（§5.5）；
    #     SequentialChain 概念已删除，桶 can_fire 通过即可 fire（无 chain 排队）。

    state: BucketState = WAITING
```

> **本代码块是说明性骨架，非真实类定义全集**。`runtime/bucket.py` 的实际 `Bucket` 还含解析期拷贝来的路由/判据字段：`slot_to_src`（slot→上游 src）、`slot_count_thresholds` / `slot_dynamic_count`（§9.1-ter 数量判据）、`is_abc_merge` + `field_count_thresholds` / `field_dynamic_count`（abc-merge 字段粒度闸门）、`unreachable_reasons`（每 slot 的 reason）、`inbound_diamond_roots`（§6.5-bis SLB root seq 用）。这里只列与本节"slot 集合判据"直接相关的字段。

**新增的字段**：`required_inputs (set)`, `slot_required_fields (dict)`, `received_inputs (dict)`, `unreachable_inputs (set)`, `critical_slots (set)`。

### 4.4 不可达传播 与 关键性分类

#### 4-alt.3.1 PARTIAL / UNREACHABLE 信号的产生

**每帧 yield 完成后**节点对自己每一条 ctrl_edges 出边**必须发一份**信号——按字段**全量命中（subset）**决定（§9.1 / §9.1-bis）。命中发 ARRIVED，不命中发什么取决于下游形态：

- **命中**（边声明字段被本帧**全部**命中）→ 发 **ARRIVED + 数据**，并把该边记入本激活的 `ever_arrived_edges`。SLOT_EOS 的发送时机分两种（见下"SLOT_EOS 延后"）。
- **不命中**（含部分字段未到齐）→ 默认发 **UNREACHABLE(empty)**（= 老控制流语义，即时结论）；**仅当**「本节点多 yield」**且**「这条边的下游是累积桶」这一**唯一窄场景**才改发 **PARTIAL**。

> **PARTIAL 的范围被严格收窄（关键）**：PARTIAL 只服务于一个真实场景——**菱形 pre-sink 多次 yield、落进同一个累积桶、靠多帧凑齐 / 末帧才满足**。判据 `_is_accumulation_bucket_edge`：下游 `has_bucket=True` **且** diamond_root 继承自上游（`root_state` 命中）⇒ 本节点 K 次 yield 落**同一个**桶累积（§4.1 规则 C，`root_producer_yield_idx` 固定）。其余一律发即时 UNREACHABLE：
> - **直连节点**（下游非桶）：本帧没命中即本帧结论，发 UNREACHABLE，由 `_propagate_unreachable_to_downstream` 处理。**不再**对直连多 yield 发 PARTIAL——早期把 PARTIAL 扩到所有直连多 yield 边曾打乱框架，这是被收回的根因。
> - **per-seq 分裂桶**（diamond_root 是本节点自己 / 没继承到 ⇒ 公式 C 把 `producer_yield_idx` 揉进 activation_id ⇒ K 次 yield 落 K 个独立桶）：本次没命中即那个桶的终态，立即 UNREACHABLE 让它收口/判死。
> - **单 yield**：没有"后续帧救回"一说，没命中即终态 → UNREACHABLE。

> **PARTIAL ≠ UNREACHABLE（语义）**：PARTIAL 表示"本帧没带齐该 slot 字段，但上游还没结束、后面可能还有满足帧"。累积桶收到 PARTIAL **一律忽略**（不判死/不算满足，§4-alt.3.3a）。**PARTIAL 绝不打死下游累积桶**——这修复了"前置残帧把累积桶关键 slot 提前打死、最后一帧救不回来"的 bug。

> **SLOT_EOS 延后（累积桶 + 多 yield 专属）**：命中帧本应同帧发 `ARRIVED + SLOT_EOS`，但 SLOT_EOS 会让桶判该 slot 结束 → 立刻 `_maybe_fire`。若累积桶的每个命中帧都同帧发 SLOT_EOS，桶会在**第一个**命中帧（另一关键 slot 已就位时）就 fire 并 tombstone，**丢掉后续命中帧**，且丢几帧取决于 dispatch 顺序（race）。正确语义是"等 presink 不再 yield，再判桶能否 fire（至少一帧带齐所有字段）"。因此**累积桶 + 多 yield**的命中帧只发 ARRIVED 累积（保序靠 `producer_yield_idx`），把 SLOT_EOS 记入 `deferred_eos_edges`，**推迟到 generator 耗尽**时由 `_flush_deferred_eos` 统一补发——桶此刻才判 fire。其余场景（直连 / 分裂桶 / 单 yield）仍同帧发 SLOT_EOS（命中即终态）。

**UNREACHABLE 是显式的 slot 级"彻底结束"信号**，由以下路径产生：

1. **上游 0 yield**：generator 直接结束、一帧都没产出 → 对所有 ctrl_edges 发 UNREACHABLE(empty)（`_send_zero_yield_unreachable`）。
2. **不命中即时发**（直连 / 分裂桶 / 单 yield 的没命中帧）：见上，逐帧即时 UNREACHABLE(empty)。
3. **累积桶边全程只发过 PARTIAL（一帧都没命中）**：generator 耗尽时，对 `partial_edges - ever_arrived_edges` 的边补发 UNREACHABLE(empty)（`_send_eos_unreachable_for_unhit_edges`）。**只要累积桶边有任意一帧命中过（在 `ever_arrived_edges`），就不补发 UNREACHABLE，而是补发延后的 SLOT_EOS（路径见上）。**

UNREACHABLE 是**显式信号**，由上游主动发出——下游不会"等久了没收到所以推断不可达"。这保证下游不会无限期挂着等（累积桶边的 PARTIAL 一定最终被耗尽时的 SLOT_EOS 或 UNREACHABLE 收尾），也不会被中途残帧误杀。

| # | 触发场景 | 信号 | reason 字段值 |
| --- | --- | --- | --- |
| 0 | 累积桶 + 多 yield：某帧字段未全量命中，generator 还没结束 | **PARTIAL** | （无 reason） |
| 0b | 累积桶 + 多 yield：命中帧（SLOT_EOS 延后到耗尽补发） | ARRIVED（+ 耗尽时 SLOT_EOS） | （无 reason） |
| 1a | forward 跑完了但一帧 yield 都没产出（0 yield） | UNREACHABLE | `"empty"` |
| 1b | 直连 / 分裂桶 / 单 yield：本帧不命中（即时） | UNREACHABLE | `"empty"` |
| 1c | 累积桶边全程只 PARTIAL、一帧没命中（耗尽补发） | UNREACHABLE | `"empty"` |
| 2 | forward 抛异常 | UNREACHABLE | `"error"`（附 error_payload） |
| 3 | 节点被 cancel | UNREACHABLE | `"cancel"` |
| 4 | 桶自己变 DEAD（递归传播） | UNREACHABLE | `"dead_propagate"` |

#### 4-alt.3.2 PARTIAL / UNREACHABLE 信号载荷（§9.3 部分）

```python
{
    "kind": "PARTIAL" | "UNREACHABLE",
    "slot_id": SlotId,                  # 哪个 slot
    "from_node": str,                   # 哪个上游节点报的
    "activation_id": str,               # 桶身份(下游按 4 元组 BucketId 直接路由)
    "producer_yield_idx": int,          # 上游本次 yield 局部序号(用于桶内排序)
    "seq_id": Optional[Tuple[str,int]], # SLB 入站排队标签(分段保序,§5)
    "reason": "empty" | "error" | "cancel" | "dead_propagate",  # 仅 UNREACHABLE 带
    "error_payload": Optional[Dict],    # reason="error" 时含 traceback / error_msg
}
```

> SLOT_EOS / UNREACHABLE / PARTIAL 三者关系：SLOT_EOS 表示"我对这个 slot 这一帧发完了（带数据）"；UNREACHABLE 表示"我不会再为这个 slot 发任何 payload（slot 级完结）"，与 SLOT_EOS 互斥；**PARTIAL 既不是完结也不带数据**——只是"本帧没带齐、后面再看"，下游忽略，不改变桶状态。

#### 4-alt.3.3 桶收到 UNREACHABLE 的处理

```python
def on_unreachable(b, slot, reason, error_payload=None):
    # 1. 迟到信号检查：数据已到则静默丢弃
    if b.received_inputs.get(slot):
        return

    # 2. 标记 slot 不可达
    b.unreachable_inputs.add(slot)

    # 3. error reason 透传到桶上（供后续 graph_call 错误处理用）
    if reason == "error" and error_payload:
        b.error_payloads[slot] = error_payload

    # 4. 关键 slot 判定 → 桶 DEAD
    if slot in b.critical_slots:
        b.state = DEAD
        # 递归传播：用同样 reason 向下游发 UNREACHABLE
        # cancel reason 透传保留 cancel 语义；error reason 透传保留 error 语义
        downstream_reason = "dead_propagate" if reason == "empty" else reason
        propagate_unreachable_downstream(b, reason=downstream_reason,
                                         error_payload=b.error_payloads)
        # 注意：本桶 DEAD 不影响兄弟 OR group 的桶（见 §4-alt.3.5）
        return

    # 5. 非关键 slot：继续等其他 slot，可能仍能触发
    #    can_fire 会检查 required ⊆ received_satisfied ∪ unreachable_inputs
    registry.maybe_fire(b)
```

> **abc-merge 桶的判死走字段粒度，且只对硬不可达（ERROR / CANCEL）生效**（`is_abc_merge` 分支，取代上面第 4 步的 critical-slot 判定）：
> - **软不可达（EMPTY / DEAD_PROPAGATE）一律不判死**——只记录 `unreachable_inputs`（已在第 2 步完成）后落到 `maybe_fire` 继续。语义："某个上游**激活**没带这些字段"，不代表字段彻底没了。abc-merge 桶跨上游**所有激活**归一到单桶（`ABC_MERGE_GROUP`，同一条 slot 会先后收到不同激活的信号），晚到的另一激活数据帧仍可走 `on_arrived` 撤销 unreachable 自愈（§4.4 line 644 自愈逻辑）。**若软不可达也判死，单 provider slot 的字段（如旧拓扑 `prefill_prefix_len` 只有一条 critical slot）会被第一个软 UNREACHABLE 立刻 tombstone，晚到的真数据被 `_get_or_create` 因 tombstone 丢弃 → 节点永不 fire**（auto_dit "CoT 出文不生图"卡死，bcd5bc1 修复的原始场景）。
> - **硬不可达（ERROR / CANCEL）才按字段粒度判死**：仅当某 **required（阈值 ≥ 1）trigger 字段的所有 provider slot 全部 unreachable**（`_field_status()` 该字段 = `"unreachable"`）才 DEAD；阈值 0 可选字段不可达不杀桶。判死 reason 透传原 reason（不再 EMPTY→DEAD_PROPAGATE 映射，因为软不可达已不走判死）。
>
> 这恢复了旧 control_flow "软不可达忽略"的核心保护，但用字段粒度方式保留新模型对硬错误的精度，**不依赖"字段恰好有多条 provider slot"这个巧合**（单 / 多 provider 拓扑都防得住）。详见 §9.1-ter。

#### 4-alt.3.3a 桶收到 PARTIAL 的处理（忽略）

```python
def on_partial(b_or_none, slot):
    # PARTIAL 不 lazy 建桶——不存在的桶直接忽略（否则全程 PARTIAL 的"伪桶"会被空建）
    b = registry.live_buckets.get(bid)
    if b is None:
        return
    if slot not in b.required_inputs:
        return
    # 只记一笔调试可观测，不进 received、不进 unreachable、不判死、不算满足
    b.partial_slots.add(slot)
    # 不调 maybe_fire / 不改 can_fire 判据
```

> PARTIAL 对桶状态机是**纯旁路**：`partial_slots` 仅用于 snapshot 调试，不参与 `can_fire` / `slot_satisfied` / 判死。该 slot 真正的结论由后续 ARRIVED（带齐字段）+ 耗尽补发的延后 SLOT_EOS，或 generator 耗尽时上游补发的 UNREACHABLE（§4-alt.3.1 路径 1c）决定。**收窄后 PARTIAL 只会发往累积桶**（`_is_accumulation_bucket_edge` 要求 `has_bucket=True`），所以 PARTIAL 一定路由到 `_route_to_bucket → on_partial`。**直连节点不再收 PARTIAL**（直连边的没命中帧发的是即时 UNREACHABLE）；controller 的"直连收 PARTIAL"分支收窄后已不可达，保留为防御性 no-op（绝不在直连 SLB 上对 PARTIAL 做 `submit_group_dead`，否则会误推进 seq）。

#### 4-alt.3.4 critical_slots 的精确定义（解析期算定）

> 关键 slot ⇔ 该 slot 所属的 OR group 内存在某字段 f，使得 f 在该 OR group 的输入字段列表里出现，**且 f 只能由这条 slot 这一条路径提供**（OR group 内无兄弟 slot 提供同名字段）。

形式化定义：

```python
def is_critical_slot(slot, sink_node, or_group):
    """slot 是否关键：OR group 内存在字段只能由这条 slot 提供"""
    fields_provided_by_slot = static_fields_on_edge(slot.edge)  # 该边上游声明发的字段集
    or_group_required_fields = sink_node.or_groups[or_group].input_fields

    for field in or_group_required_fields:
        if field not in fields_provided_by_slot:
            continue  # 这条 slot 不提供 f，跳过
        # 该字段在本 OR group 是否还有别的 slot 提供？
        sibling_slots = [s for s in slots(sink_node, or_group)
                         if s != slot and field in static_fields_on_edge(s.edge)]
        if not sibling_slots:
            return True  # f 仅靠这条 slot，slot 关键

    return False  # OR group 内每个 slot 提供的字段都有兄弟兜底，slot 不关键
```

**直觉解读**：

- 一条 slot 是关键的 ⇔ 它"独占"了至少一个 OR group 必需字段。
- OR group 内字段是 AND 关系（必须全到），不同 OR group 之间是 OR 关系（任一组到齐即触发）。
- 因此 critical_slot 是 **OR group 内**字段不可替代性的判定，与跨 group 兜底无关。

**举例**：

| graph 拓扑 | OR group 字段 | slot 关键性 |
| --- | --- | --- |
| `merge_input.inputs_or=[[direct_rid, emb_b]]` | direct_rid 只能由 A 直连提供，emb_b 只能由 B 提供 | 两个 slot 都关键 |
| `merge_input.inputs_or=[[round_id], [hash_id]]`（两个独立 OR group） | group 0 单字段 round_id，group 1 单字段 hash_id | 各 group 内都唯一 → 都关键，但**跨 group 是 OR**，group 0 整组 DEAD 不影响 group 1（见 §4-alt.3.5） |
| 单字段被多个 slot 共同提供（罕见） | 字段 f 由 slot1 和 slot2 都提供 | 哪条单独都不关键 |

> **abc-merge 例外**：声明了 `activate_by_count` 的节点（abc-merge，§9.1-ter），其多个 OR-group 归一到单桶、**跨 group 是 AND**（非默认的 OR），且判死/fire 按字段粒度。`StaticPlan.critical_slots` 对 `ABC_MERGE_GROUP` 会并所有真实组的 critical slot，再**剔除静态阈值 0 的可选 slot**（缺席/UNREACHABLE 不应杀桶）。

#### 4-alt.3.5 UNREACHABLE 与 OR group 兄弟的隔离

> **关键性是 OR group 局部的，不跨 group。** §4.7 OR group 互斥的语义是"先 ready 的 group cancel 兄弟 group"——重要补充：**未先 ready 的 group 之间互不影响**。

> **实现现状（2026-06，已知良性差异）**：`BucketRegistry.cancel_sibling_or_groups` 已定义，但**运行时 fire 路径目前未接入它**（只在单测调用）。后果：当某节点的某 OR group 在某帧 fire 后，同帧落败 OR group 里"已部分到达 slot 但关键 slot 只收到 PARTIAL"的桶**不会被即时 cancel，而是 WAITING 滞留到 GC teardown 才随 live_buckets 清理**。已实测确认良性——不 hang、不阻塞 `is_gc_idle`（WAITING 桶不持有 ActivityKey）、不影响结果，且这类滞留桶只持有小标量元数据（`request_step / prefix_len / max_new_tokens` 等），大张量（embedding / KV）在 fire 的 forward 路径里、不在此桶。**未接入的原因**：现有 `cancel_sibling_or_groups` 仅按 `(owner, or_group)` 匹配、不区分 activation_id/帧，multi-yield 下会跨帧误 cancel（race-drop 另一帧的输出）；正确实现需按 `inbound_diamond_roots`（帧身份）scoped + 处理"晚到的落败桶"（按 (owner,帧) tombstone），复杂度/风险显著大于收益，故暂不接入。

具体规则：

```python
# 同节点 v 的不同 OR group 桶在运行期并行存在
# group 0 桶 DEAD 不向 group 1 桶传 UNREACHABLE
# 仅当某 group ready → cancel 兄弟 group 的桶（这是已存在的 §4.7 规则）

def propagate_unreachable_downstream(dead_bucket, reason, error_payload):
    """桶 DEAD 时只向**它在静态拓扑中的下游**发 UNREACHABLE，
    不向兄弟 OR group 发——它们各自独立等待。"""
    for downstream_edge in static_plan.downstream_edges(dead_bucket.owner_node):
        target_slot = static_plan.slot_for_edge(downstream_edge)
        # 注意：downstream_edge 是节点级的，到达下游某个 OR group 是下游侧的事
        send_unreachable(downstream_edge.target,
                         slot=target_slot,
                         activation_id=dead_bucket.bucket_id.activation_id,
                         producer_yield_idx=dead_bucket.last_producer_yield_idx,
                         seq_id=dead_bucket.last_outbound_seq_id,
                         reason=reason,
                         error_payload=error_payload)
```

**反例**（不要这么实现）：节点 v 在 group 0 上的桶 DEAD → 向 v 在 group 1 上的桶发 UNREACHABLE → group 1 也跟着 DEAD。这破坏了 OR group 的"任一组满足即触发"语义，错误。

**举例**：`mutil_modal_loop_full.py` 的 `entry.send_request.wait_outputs_or` 有 3 组：

```python
[llm_decode_output_tokens, llm_decode_step]    # group 0
[llm_prefill_output_tokens, llm_prefill_step]  # group 1
[diffusion_output_tokens, diffusion_step]      # group 2
```

如果 llm_decode 路径不可达 → group 0 桶 DEAD，但 group 1（llm_prefill）和 group 2（diffusion）仍能正常触发，graph_call 用其中之一的输出 finish。

#### 4-alt.3.6 cancel vs error 的下游 reason 处理

UNREACHABLE 的 `reason` 字段一路透传到 graph_call 出口，由 ActivityTracker 统一决定 graph_call 的最终结果：

```python
def graph_call_finalize(gc_rid, activity_tracker):
    """所有 in_flight 清空时调用。"""
    reasons_seen = activity_tracker.collected_unreachable_reasons(gc_rid)

    if "cancel" in reasons_seen:
        # 优先级最高：用户显式取消
        return GraphCallResult(status="cancelled")

    if "error" in reasons_seen:
        # 任一路径报 error → graph_call 走 error 路径
        error_payload = activity_tracker.first_error_payload(gc_rid)
        return GraphCallResult(status="error", error=error_payload)

    if "empty" in reasons_seen or "dead_propagate" in reasons_seen:
        # 业务侧空 yield / 数据不全 → graph_call 走 system_finish 兜底
        return GraphCallResult(status="finish_empty")

    # 正常路径：所有桶都 DONE，业务自己 yield 了 finish
    return GraphCallResult(status="finish_normal")
```

**关键不变量**：

1. cancel reason 一路透传，不被 error / empty 覆盖——**用户主动取消的优先级最高**。
2. error reason 携带 error_payload（含 traceback / error_msg），由 graph_call 出口转给业务侧 error callback。
3. empty / dead_propagate 用 system_finish 兜底，避免业务侧无限挂起，但**不**走 error 路径——区别于真异常。
4. 桶在 on_unreachable 中收到 reason 时**透传不丢**：递归传播 UNREACHABLE 时本桶的 reason 决定下游收到的 reason（见 §4-alt.3.3 第 4 步）。

> 这套机制让现有 `_send_error_callback / cancel_graph_call / no-fanout 兜底 finish` 三套独立路径统一成"reason 字段在 UNREACHABLE 信号上透传 + ActivityTracker 出口分流"的单一机制。

#### 4.4.7 业务侧错误/取消 API 约定

**业务侧 forward 抛异常**：

```python
async def forward(self, **input_params):
    yield {"a": ...}
    raise RuntimeError("oom")  # 任意业务异常
```

框架行为（`runtime/controller.py::_run_forward`）：

```python
try:
    async for output_frame in node.forward(input_params):
        ...
except Exception as e:
    error_payload = {
        "traceback": traceback.format_exc(),
        "error_msg": f"{type(e).__name__}: {e}",
    }
    for downstream_edge in static_plan.ctrl_edges(node):
        send_to_downstream(
            downstream_edge,
            ctrl=UNREACHABLE(slot=..., reason="error", error_payload=error_payload),
        )
    # 不向调用者重新抛异常——异常已转换为 UNREACHABLE 沿下游传播
```

**框架对外 cancel API**（保留现有签名）：

```python
def cancel_graph_call(rid: str, reason: str = "cancelled") -> bool:
    """显式取消一个进行中的 graph_call。

    Returns:
        True 表示找到该 GC 并已发起取消；False 表示 GC 不存在或已结束。
    """
    if rid not in activity_tracker.gc_idle_events:
        return False
    activity_tracker.cancel_gc(rid)
    # cancel_gc 会标记所有 in_flight activity 的 cancelled=True
    # 各节点的 controller 协程在下次 yield / await 检查点感知后退出
    # 退出时按 reason="cancel" 发 UNREACHABLE 给下游
    return True

def interrupt(interface: str, session_id: str) -> None:
    """旧实现的接口，保留签名兼容业务侧。等价于按 (session_id, interface) 取消所有相关 GC。"""
    matching_gcs = [gc for gc in activity_tracker.gc_idle_events
                    if gc_belongs_to(gc, session_id, interface)]
    for gc in matching_gcs:
        cancel_graph_call(gc, reason="cancelled")
```

**业务侧 forward 内的取消感知**：

```python
async def forward(self, **input_params):
    while True:
        # 长时间循环必须在每次 yield 后检查 cancel
        # 框架 controller 会在每次 yield 后 if activity_info.cancelled: raise CancelledError
        # 业务侧不需要主动检查，但 forward 内部的 await 会自动响应 asyncio cancel
        yield {"step_output": ...}
```

框架在 controller 检测到 `activity_info.cancelled` 后向 forward 协程 `task.cancel()`——业务侧 `await` 自动抛 `CancelledError`，business `try/finally` 块仍会执行（用于资源清理）。

**协同关系**：

| 来源 | 触发动作 | 走哪条路径 |
| --- | --- | --- |
| 业务 forward `raise SomeError` | controller except → 发 UNREACHABLE reason="error" | 上方时序图 |
| 框架 `cancel_graph_call(rid)` | activity_tracker.cancel_gc → controller 检测 cancelled → task.cancel() → forward 抛 CancelledError → controller except → 发 UNREACHABLE reason="cancel" | 与 error 路径同样走 except 块，但 reason 不同 |
| 业务 forward 0 yield 直接 return | controller try 块结束（无异常）→ 发 UNREACHABLE reason="empty" | controller 的"正常退出但无 yield"分支 |
| 上游桶 DEAD 传 UNREACHABLE | 不进 controller，直接走 §4.4.3 on_unreachable 链 | reason="dead_propagate" |

### 4.5 嵌套桶（消息流而非对象图）

桶之间**不持有对象引用**。嵌套关系完全由 slot 静态定义 + 运行期 ctrl 通信表达：

```
内层 sink B(M) DONE 时：
  1. 查静态拓扑得到 "M 直接下游有谁"
  2. 给每个下游 D 发 1 条 ARRIVED ctrl，标 slot = "SLOT_D_via_M"
  3. 下游 D 的桶 received_inputs.add(SLOT_D_via_M)
```

外层桶 B(Z) **不知道** B(M) 这个对象的存在；它只知道自己 `required_inputs` 里有一个名叫 `SLOT_Z_via_M` 的 slot，谁来填它都行。M 完成时填，M 不可达时也是它填（填进 unreachable_inputs）。

任意嵌套层数都用同一规则递归生成——**没有 children 列表的"占位 + 后填"问题**，桶 lazy 创建时只读 `required_inputs`（静态），不依赖任何其他桶对象。

### 4.6 Bucket 的清理时机 与 Tombstone

桶生命周期细则：桶 DONE/DEAD 后从 live_buckets 主表删除，bucket_id 写入 tombstone_keys；迟到信号在 IO loop 入口被 tombstone 短路丢弃。

### 4.7 桶触发判据（权威定义）

```python
def can_fire(b: Bucket, registry: BucketRegistry) -> bool:
    """触发判据：运行期唯一权威。"""

    # ---- 条件 A：集合覆盖（slot 满足条件 = slot ∈ slot_eos 且字段覆盖）----
    # slot 真正满足 = slot ∈ slot_eos AND received_inputs[slot] 的字段并集
    #   覆盖该 slot 静态声明的全部 dst_fields（§9.1-bis 字段覆盖判据）。
    # 注意：不是"received[slot] 非空"就算满足——必须字段到齐。在同帧不变量下
    #   （§9.1-bis）上游全量命中保证一帧带齐字段，因此通常一帧即覆盖；这里的
    #   字段覆盖检查是与上游全量命中**互为防线**的下游侧权威判据。
    # 这条 EOS + 字段覆盖约束保证 pre-sink 多 yield 全部到齐才算 slot 满足。
    # 例外（activate_by_count，§9.1-ter）：声明了数量阈值的 slot 改用"数量判据"
    #   （len(received) ≥ 阈值；阈值 0 立即满足；不要求 slot_eos），优先于本默认判据。
    def slot_satisfied(s):
        if s not in b.slot_eos:
            return False
        got = set()
        for p in b.received_inputs.get(s, []):
            got |= set(p.data.keys())
        return registry.slot_required_fields(s) <= got   # subset：字段覆盖
    received_satisfied = {s for s in b.required_inputs if slot_satisfied(s)}
    covered = b.required_inputs <= (received_satisfied | b.unreachable_inputs)
    if not covered:
        return False

    # 关键 slot 不可达 → 桶应已在 on_unreachable 时直接 DEAD，此时不会进 can_fire
    # 这里加一道防御性 assert
    assert not (b.critical_slots & b.unreachable_inputs), \
        "关键 slot 不可达的桶不应到达 can_fire（应在 on_unreachable 直接 DEAD）"

    # 纯不可达兜底：required 全在 unreachable 里，received 空 → 桶 DEAD 而非触发
    # （详见 §4-alt.3：纯不可达情况下，所有 required slot 必然属于 critical_slots，
    #  on_unreachable 已经把桶置 DEAD 了。这里再判一次是冗余防御。）
    if not received_satisfied:
        return False

    # ---- 条件 B（已删除：原 SequentialChain.head 检查）----
    # 新模型下 SequentialChain 整体取消（§5.6 / §6.8）：
    # - 汇聚桶满即触发，无需 chain 排队
    # - 跨激活保序由 SLB 节点（§6）单独负责
    # - 直连节点收到消息直接 forward（§8.5）

    return True
```
| UNREACHABLE 处理 | `expected -= 1`，要 INVARIANT 4 防 expected<arrived | set 单调添加，天然不变 |
| 双载体 | ARRIVED ctrl + child DONE，要约定不双计 | 唯一通道：ctrl 带 slot 标签 |

> **运行期对上面"集合覆盖"判据的两处细化**（实现见 `runtime/bucket.py`）：
> 1. **普通 join 桶**按**上游 src 粒度**聚合（`_src_status`）——同一 src 的多条 slot 取 OR（任一 satisfied 即该 src 已贡献），fire = 所有 src 非 pending + ≥1 satisfied + 无 critical src unreachable。这对应"同一输入有多个候选上游（OR-alternative）"的语义。
> 2. **abc-merge 桶**（声明了 `activate_by_count`，`Bucket.is_abc_merge`）按**字段（trigger field）粒度**判（`_field_status`），见 §9.1-ter——因为 src 粒度在"同一 src 喂多个 OR-group"时会吞掉跨-group AND。
> 两条判据由 `is_abc_merge` 分流，互不影响。

### 4.8 桶生命周期

> **重要前置**：仅 `has_bucket(v, g) = True` 的节点参与桶机制（见 §3.3）。直连节点（线性链 / 源节点）不进 BucketRegistry，由 controller 在数据到达时直接调度 forward。

汇聚点桶的生命周期：

- **lazy 创建**：上游发 ARRIVED ctrl / 数据帧到达 → IO loop 调 `registry.get_or_create_bucket(...)`，找不到就从静态 plan 取 `required_inputs / critical_slots` 建一个新的 WAITING 桶。activation_id 由数据帧携带（上游运行时按 §4.1 公式算定）。
- **桶 ID**：`(gc_rid, owner_node, or_group, activation_id)` 4 元组唯一索引（§4.1）。
- **activation_id 公式**（§4.1 重申）：`sha256(gc_rid + 上游 activation_id + 上游 node + 上游 producer_yield_idx + 本 OR group + 本 node)[:16]`。同一上游激活、同一次 yield、流向同一汇聚点 OR group 的所有数据/ctrl 共享 activation_id，自动落同一桶。
- **producer_yield_idx**：每条数据帧 / ctrl 帧上携带的字段——上游对该 slot 的第几次 yield（同 slot 同激活内局部计数，从 0 开始）。这是 activation_id 公式的输入之一，也是桶内 payload 排序键（§5.5）。
- **OR group 互斥**：先 ready 的 group 立即 cancel 兄弟 group 的桶（DEAD 但不向下游传 UNREACHABLE，详见 §4.4.5）。
- **ActivityTracker 注册时机**：见 §7.1（汇聚桶进入 FIRING 前注册，forward + 全部 ctrl 发完后注销；与直连节点统一）。

直连节点的"生命周期"（无桶版，无保序）：

> 新模型下直连节点**不**走 SequentialChain——上游来一帧就 forward 一次，无入站排队。详见 §8.5。

- 上游来一帧（数据 + ctrl）→ controller 直接调 forward：
  1. `tracker.register(activity_key)`
  2. 调 forward
  3. **每次 yield 完成：命中字段发 ARRIVED + 数据**（共享当前 yield 的 activation_id / producer_yield_idx）。**SLOT_EOS**：默认同帧发（直连 / 分裂桶 / 单 yield）；**累积桶 + 多 yield 例外** → SLOT_EOS 延后到 generator 耗尽补发（§4-alt.3.1）。**不命中**：默认发即时 UNREACHABLE(empty)；**仅累积桶 + 多 yield** 改发 PARTIAL（下游忽略，§4-alt.3.1 / §9.1）
  4. forward 异常退出 → 给所有 ctrl_edges 发 UNREACHABLE(reason="error")；0 yield 直接 return → 发 UNREACHABLE(reason="empty")；generator 正常耗尽 → 命中过的累积桶边补发延后 SLOT_EOS（`_flush_deferred_eos`）、全程只 PARTIAL 没命中的累积桶边补发 UNREACHABLE(reason="empty")（`_send_eos_unreachable_for_unhit_edges`）
  5. `tracker.unregister(activity_key)`
- 没有 lazy 创建桶、没有 tombstone、没有 SequentialChain。
- 注：直连节点 multi-yield 时仍由 controller 自动维护 producer_yield_idx + SeqId（业务侧零负担），下游按 activation_id 分桶。"自己无桶"和"对下游分桶有贡献"不矛盾。

### 4.9 解析期负担：slot 静态分配

slot 模型把方案 A 运行期的 `expend_path_list / path_owner / claim_owner / M1~M4 contribute_path` 整套机制**前置到解析期**：

> 解析期对每个 sink `(v, g)` 反向 BFS，识别其直接前驱集合，每个直接前驱 + 直接边分配 1 个 slot id；间接路径上的中间节点不直接拥有到 v 的 slot（被屏蔽）。

伪代码：

```python
def compute_slots(graph) -> Dict[(node, or_group), Set[SlotId]]:
    slots = {}
    for v in graph.nodes:
        for g in v.or_groups:
            direct_preds = direct_predecessors(v, g)  # 反向 BFS 1 跳
            for p in direct_preds:
                for edge in edges_from(p, to=v, group=g):
                    slot_id = f"SLOT_{v}_{g}_via_{p}_edge{edge.id}"
                    slots.setdefault((v, g), set()).add(slot_id)
    return slots
```

每个 slot 在数据帧 schema 里带 1 个 string 标签（§9.3）。上游沿某条边发数据时，IO loop 自动加 slot 标签；下游桶 `received_inputs.add(slot_label)`。

> **解析期还需为每条 slot 算定 `slot_required_fields[slot]`**（= 该 slot 对应边上游声明的全部 `dst_fields`），运行期作为 `Bucket.slot_required_fields` 注入，供 slot 满足判据做字段覆盖检查（§9.1-bis / §4.7）。这与上游侧 `ctrl_edge.src_output_keys` 全量命中互为防线——同一组字段集，一个挡上游发送、一个挡下游满足。

代价：解析期循环 + slot 名字字符串占用。
收益：方案 A 的 `expend_path_list / path_owner / claim_owner / M1~M4 / pre-pass / propagated_other_dep_keys` **全部消失**。

---

## 5. SeqId 机制（分段保序标签）

> 取消"统一 frame_id 贯穿 graph_call"的旧设计。新设计中保序信息是**分段的局部标签**——每经过一个分段点就被消费 + 重新生成，不再贯穿整图。**业务 forward 完全无感**。

### 5.1 核心模型

`SeqId` 是消息上的一个可选字段，承担"在分段点之间传递保序信息"的职责：

```python
SeqId = Optional[Tuple[NodeKey, int]]
# (产生节点 key, 该节点下的序号)
# None 表示尚未进入任何分段(如纯线性单 yield 链路头部)
```

**两类分段点**（id 生产者 / 消费者）：

| 分段点类型 | 入站行为 | 出站行为 |
| --- | --- | --- |
| **multi-yield 节点** | 不消费上游 SeqId（不参与排队）| **覆盖**为 `(self.node_key, yield_idx)`，每次 yield 产生一个新 idx |
| **SLB 节点**（SessionLoadBalance）| **消费**上游 SeqId 用于入站排队（详见 §6）| **覆盖**为 `(self.node_key, slb_seq)`，slb_seq 由本节点计数器生成 |

**普通节点**（单 yield、非 SLB）既不消费也不生成 SeqId——入站什么样，出站原样透传。

> 关键不变量：**SeqId 不贯穿 graph_call**。每个分段点都是 SeqId 的截断 + 重生点，下游收到的 SeqId 永远只代表"最近一个分段点产生的"。

### 5.2 业务零负担

业务 forward 函数签名 / yield 协议**完全不变**，且**不需要写任何保序字段**：

- yield dict 不需要写 `_omni_flow_frame_idx`（旧契约**整体取消**）
- forward 不感知 SeqId 的存在
- SeqId 由框架在 controller 层自动管理（生成、透传、消费）

> 这条彻底消除了旧文档"业务侧必须正确写 `_omni_flow_frame_idx`、写错则 hang"的脆弱契约（旧 §10.3.10 不变量 1）。

### 5.3 SeqId 的产生 / 透传 / 消费

> **配套 first_seq 字段**：每条消息上除 `seq_id` 外还带 `first_seq` 字段——产生节点在 GC 内**第一次**产生消息时打的 seq_id，后续所有消息（含跨激活）都带同一个 first_seq。下游 SLB 用 first_seq 初始化排队 expected 起点（§6.2），解决"网络乱序导致第一帧不是先到"的问题。

**两个关键不变量**（§10.3.10 不变量 6 / 7）：

1. **seq 计数器 per gc_rid 单调递增、跨激活不重置**——multi-yield 节点 / SLB 节点的 yield_counter 按 GC 生命周期累加，不在每次 forward 调用时归零
2. **first_seq 跨激活共享**——GC 内第一次产生消息时记录，后续所有消息（含后续激活）都带同一个 first_seq

#### 产生（multi-yield 节点）

> **真实符号名/结构**：下方伪代码把 SeqId 状态画成 `NodeController.yield_counter: Dict[gc_rid, int]` / `first_seq_per_gc`，**实际代码**把它放在 per-node 的 `_NodeSeqState`（`yield_counter` / `first_seq`），存于 `GraphCallContext._node_seq_states`（ctx 本身已是 per-GC，故按 node 索引即等价"per gc_rid 隔离"）。出站 seq 计算入口是 `controller.py::_compute_outbound_seq`（非伪代码里的 `_emit_with_seqid`）。行为与下方等价。

controller 调用 `node.forward(...)` 时 enumerate 计数。**判定本激活是否是 multi-yield**靠运行时 yield 计数，不需要静态声明：

```python
class NodeController:
    yield_counter:     Dict[gc_rid, int]                 # GC 内单调递增,跨激活共享
    first_seq_per_gc:  Dict[gc_rid, Tuple[NodeKey, int]] # GC 内第一次出站记录,跨激活共享

    async def _run_forward(self, node, inbound_msg):
        gc_rid = inbound_msg.gc_rid
        buffered_first = None

        async for local_idx, output_dict in enumerate_async(node.forward(inbound_msg.payload)):
            if local_idx == 0:
                # 第 0 帧暂存,等看是否还有第 1 帧
                buffered_first = output_dict
                continue
            if local_idx == 1:
                # 第 1 帧来了 → 确认 multi-yield → 给前两帧追溯打 SeqId
                self._emit_with_seqid(gc_rid, buffered_first, inbound_msg)
                self._emit_with_seqid(gc_rid, output_dict, inbound_msg)
                buffered_first = None
                continue
            # local_idx >= 2 → 正常 multi-yield 路径
            self._emit_with_seqid(gc_rid, output_dict, inbound_msg)

        # generator 耗尽
        if buffered_first is not None:
            # 仅 1 帧 → 单 yield → 不打新 SeqId,透传入站 seq_id / first_seq
            send_to_downstream(payload=buffered_first,
                               seq_id=inbound_msg.seq_id,
                               first_seq=inbound_msg.first_seq)

    def _emit_with_seqid(self, gc_rid, output, inbound_msg):
        # 取本 GC 内单调递增 seq,跨激活不重置
        seq = self.yield_counter.get(gc_rid, 0)
        self.yield_counter[gc_rid] = seq + 1
        outbound_seq_id = (self.node_key, seq)

        # 第一次产生 → 记录 first_seq;后续复用
        if gc_rid not in self.first_seq_per_gc:
            self.first_seq_per_gc[gc_rid] = outbound_seq_id

        send_to_downstream(payload=output,
                           seq_id=outbound_seq_id,
                           first_seq=self.first_seq_per_gc[gc_rid])
```

**关键细节**：

- `enumerate_async` 的 `local_idx` 仅用于"识别第 0/1 帧实现 multi-yield 自动判定"，**不直接作为 seq**——seq 来自 `yield_counter[gc_rid]` 跨激活计数
- 同一节点在同 GC 内被多次激活，seq 连续递增（激活 1 yield M1 帧 → seq 0..M1-1；激活 2 yield M2 帧 → seq M1..M1+M2-1）
- first_seq 在 GC 内第一次产生时定为 `(node_key, 0)`（如果第一次激活就 multi-yield）或入站值（单 yield 退化）
- 跨 GC 状态独立——`yield_counter[gc_rid]` 和 `first_seq_per_gc[gc_rid]` 都是 dict 按 gc_rid 隔离

> 单 yield 退化分支：generator 只 yield 1 帧时不自己生成 SeqId，透传入站值。这保持纯线性链路无 SeqId 开销。

#### 产生（SLB 节点）

SLB 节点 controller 在出站时附自增 seq + 记录 first_seq（详见 §6.3）：

```python
class SLBController:
    counters:    Dict[QueueKey, int]
    first_seqs:  Dict[QueueKey, Tuple[NodeKey, int]]  # GC 内第一次出站记录

    async def _run_forward(self, msg):
        key = (msg.session_id, msg.gc_rid, self.interface_name)
        async for output in self.forward(msg.payload):
            slb_seq = self.counters.get(key, 0)
            self.counters[key] = slb_seq + 1
            outbound_seq_id = (self.node_key, slb_seq)

            # 第一次出站 → 记录 first_seq
            if key not in self.first_seqs:
                self.first_seqs[key] = outbound_seq_id

            send_to_downstream(payload=output,
                               seq_id=outbound_seq_id,
                               first_seq=self.first_seqs[key])
```

跨激活共享同一计数器和同一 first_seq——SLB 节点对下游表现为"同 QueueKey 内连续递增的 seq 流，all share 同一 first_seq"。

#### 透传（普通节点）

普通单 yield 非 SLB 节点的 controller 出站时 `outbound_seq_id = inbound_seq_id` 且 `outbound_first_seq = inbound_first_seq`，原样不动。这保证 `SLB_A → 普通节点 X → SLB_B` 链路中 SLB_B 仍能按 SLB_A 出站序排队（§6.5）。

#### 消费（SLB 节点入站）

SLB 节点入站收到消息时按 `inbound_seq_id` 排队（详见 §6.2）。拉到 head 调 forward 后，**inbound_seq_id 被丢弃**——本节点出站打的是新生成的 slb_seq，与入站 id 无关。

### 5.4 SeqId 与桶分桶的关系

**SeqId 不参与桶分桶**——桶分桶完全靠 `activation_id`，按 §4.1 的两条规则计算：

- **规则 A（默认）**：上游 producer_yield_idx 进入 sha256 → multi-yield K 次 → K 个独立桶
- **规则 C（菱形累积）**：发给汇聚点的 activation_id 由"菱形源（diamond_root）"决定 → 菱形所有路径共享同一桶；菱形源 multi K 次 → 下游分 K 桶

桶 ID 退化为 4 元组：

```python
BucketId = (gc_rid, owner_node, or_group, activation_id)
```

详细公式与等价性证明见 §4.1。multi-yield 场景（hunyuan modality fanout）和菱形 pre-sink 累积场景（hunyuan branch 多 yield）均由 §4.1 两条规则自动支持，**业务侧无标注**。

### 5.5 桶内 payload 排序

桶 `received_inputs[slot]` 累积同一 slot 的多个 payload（菱形 pre-sink 多 yield 场景）。桶 forward 时按 **payload 携带的 producer_yield_idx 字段**排序——这是单 slot 单激活内的局部计数：

```python
def collect_inputs(bucket):
    for slot, payloads in bucket.received_inputs.items():
        sorted_payloads = sorted(payloads, key=lambda p: p.producer_yield_idx)
        # 按字段名合并给业务侧
```

**注意**：`producer_yield_idx` 与 `SeqId` **是不同字段**——

| 字段 | 位置 | 含义 | 用途 |
| --- | --- | --- | --- |
| `producer_yield_idx` | payload 上 | 上游对该 slot 的第几次 yield（同 slot 同激活内局部计数）| 桶内 payload 排序 |
| `seq_id` | 消息上 | 最近分段点产生的 (node_key, seq) | SLB 入站排队 |

两者各管各的，不复用同一字段。

> **保序不被"早 fire"截断（§4-alt.3.1 SLOT_EOS 延后）**：要让"桶内累积全部满足帧再 fire"成立，命中帧的 SLOT_EOS 必须**推迟到 pre-sink generator 耗尽**才补发——否则第一个命中帧的同帧 SLOT_EOS 会让桶立刻 `_maybe_fire`，在另一关键 slot 已就位时**第一个满足帧就 fire 并 tombstone**，丢掉后续满足帧（且丢几帧随 dispatch 顺序漂移，race）。延后后：所有满足帧先 ARRIVED 累积（按 `producer_yield_idx` 保序、不阻塞后续帧），耗尽时统一补 SLOT_EOS → 桶此刻才判 fire。一帧都不满足时则补 UNREACHABLE → 桶 DEAD。

### 5.6 与原 frame_id 机制的对应

| 原文档机制 | 新方案 |
| --- | --- |
| frame_id 贯穿 graph_call | **取消**——SeqId 仅在分段点之间有效 |
| 业务侧写 `_omni_flow_frame_idx` 契约 | **取消**——业务零负担 |
| 字典序保序 SequentialChain（含直连节点）| **取消**——只有 SLB 节点有排队 |
| Fast path（frame_id=[] 跳过 chain）| **取消**——非 SLB 节点本来就不排队，无需 fast path 概念 |
| frame_id 进 BucketId 五元组 | **取消**——桶 ID 4 元组（含 activation_id）|
| 嵌套菱形 frame_id 列表层级 | **取消**——靠 activation_id 公式递归处理嵌套 |
| `make_outbound_frame_id` 规则 | **取消**——替换为运行时 yield 计数 + multi-yield 自动覆盖 SeqId |
| 同接口动态 source 身份切换（hunyuan preprocess 单帧 vs 多帧）| **自动支持**——靠 §5.3 的 yield 计数判定，无需任何静态/业务声明 |

---

## 6. SLB 节点排队（保序的唯一锚点）

> **保序需求只在 SessionLoadBalance 节点（`LoadBalanceStrategy.SessionLoadBalance`）落地**——其他节点（RoundRobin / Broadcast / 默认）一律按到达序处理，不排队。本节定义 SLB 节点的入站排队 + 出站 SeqId 生成规则。

### 6.1 排队粒度

每个 SLB 节点维护：

```python
@dataclass
class SLBController:
    node_key: NodeKey
    queues:             Dict[QueueKey, Dict[int, Message]]   # 入站排队(按 seq 索引)
    expected_next_seq:  Dict[QueueKey, int]                  # 期望下一个处理的 seq
    counters:           Dict[QueueKey, int]                  # 出站 seq 计数器
    first_seqs:         Dict[QueueKey, Tuple[NodeKey, int]]  # 出站 first_seq
    in_flight:          Dict[QueueKey, bool]                 # head 是否在跑
    upstream_eos:       Dict[QueueKey, bool]                 # 上游 EOS 标志(跳号兜底用)

QueueKey = Tuple[str, str, str]  # (session_id, gc_rid, role_interface_name)
```

**粒度说明**：

- 同 `(session_id, gc_rid, role_interface_name)` 内：**严格串行**——前一个 forward 跑完才拉下一个
- 跨 session / 跨 gc / 跨 interface：完全独立，互不影响
- 跨 graph_call **不**打通——`gc_rid` 进 QueueKey；同 session 多 GC 串行由 §6.6 GCScheduler 单独管，不复用 SLB 队列

### 6.2 入站排队流程（基于 first_seq 钉死起点）

> **核心机制**：SLB 用消息上的 `first_seq` 字段（§5.3）初始化 `expected_next_seq`——无论第一条到达 SLB 的实际 seq 是几（网络乱序），expected 永远从 first_seq 起算。这彻底解决"第一条到达不是上游第一帧"的乱序问题。

> **实现现状（与下方伪代码的差异）**：下方 `slb_inbound` 伪代码描述的是早期 `SLBController`（直接对**入站原始消息**排队，按上游 EOS 跳号兜底）。当前线上实现是 `runtime/slb_controller.py::ActivationSLBController`——入队的是**已等齐 input 的"激活就绪事件"**（`submit_fire` / `submit_group_dead`），推进 `expected_next_seq` 不再靠"上游 EOS 跳号"，而靠 **group 落定**：当前 seq 上所有 `total_or_groups` 个 OR group 都已落定（fire 或 DEAD）、且该 seq 的 fire 队列排空、且不在 in_flight 时才 `+1`。`first_seq` 钉死起点的核心机制不变（`_init_expected_if_needed`，§6.2 本节），但下方 `slb_inbound` / `slb_handle_upstream_eos` 伪代码与"上游 EOS 跳号兜底"小节仅作早期设计参考，权威实现见 `ActivationSLBController` 类 docstring 与 §6.5-bis。

```python
async def slb_inbound(self, msg):
    key = (msg.session_id, msg.gc_rid, self.interface_name)

    # 第一次见该 key → 用消息上的 first_seq 初始化 expected
    if key not in self.expected_next_seq:
        if msg.first_seq is not None:
            # 用 first_seq 钉死 expected 起点
            self.expected_next_seq[key] = msg.first_seq[1]
        else:
            # first_seq=None(罕见,如上游纯 single-yield)
            # 不需要排队 → 直接 forward(到达即处理)
            self.expected_next_seq[key] = msg.seq_id[1] if msg.seq_id else 0

    # 入队
    seq = msg.seq_id[1] if msg.seq_id else self.expected_next_seq[key]
    self.queues.setdefault(key, {})[seq] = msg

    await self._try_advance(key)


async def _try_advance(self, key):
    if self.in_flight.get(key):
        return  # head 在跑,等

    expected = self.expected_next_seq[key]
    msg = self.queues[key].pop(expected, None)
    if msg is None:
        # 期望的 seq 还没到 → 等
        # 上游 EOS 兜底:若已 EOS 且 expected 不会再来,跳号
        if self.upstream_eos.get(key):
            higher = [s for s in self.queues[key] if s > expected]
            if higher:
                self.expected_next_seq[key] = min(higher)
                await self._try_advance(key)  # 跳号后递归
            else:
                self._cleanup_key(key)        # 上游确实结束
        return

    self.in_flight[key] = True
    try:
        await self._run_forward(msg)
    finally:
        self.in_flight[key] = False
        self.expected_next_seq[key] = expected + 1
        await self._try_advance(key)  # 链式拉下一个
```

> **入站消息上的 seq_id / first_seq 在 head 被 pop 后即丢**——本节点 forward 不再使用它们，出站打的是本节点新生成的 (seq_id / first_seq)。

#### 上游 EOS / UNREACHABLE 处理（跳号兜底）

```python
async def slb_handle_upstream_eos(self, msg):
    """上游对该 key 发 SLOT_EOS 或最终 UNREACHABLE 时调用"""
    key = (msg.session_id, msg.gc_rid, self.interface_name)
    self.upstream_eos[key] = True
    await self._try_advance(key)
```

**触发时机**：

- 上游 multi-yield 节点 generator 耗尽时按 §9.1 / §8.5 给所有 ctrl_edges 发 SLOT_EOS → SLB 收到 SLOT_EOS 即调此函数
- 上游不可达发 UNREACHABLE 时同样触发
- 普通节点透传 SLOT_EOS / UNREACHABLE 给下游 SLB 时同理

这条机制覆盖：

- **上游正常结束**：发完所有帧再 EOS，SLB 不会卡
- **上游中途异常**：发 UNREACHABLE 给 SLB，SLB 跳过未到达的 seq
- **上游跳号**（罕见，如 SLB_A 在 GC 内对某 session 中途暂停服务，counters 跳过几个值）：SLB_B 看到 EOS 后跳到下一个实际 seq

### 6.3 出站 seq 生成

```python
async def _run_forward(self, msg):
    activity_key = make_activity_key(self, msg)
    tracker.register(activity_key)
    key = (msg.session_id, msg.gc_rid, self.interface_name)
    try:
        async for output in self.forward(msg.payload):
            slb_seq = self.counters.get(key, 0)
            self.counters[key] = slb_seq + 1
            outbound_seq_id = (self.node_key, slb_seq)

            # 第一次出站 → 记录 first_seq(GC 内复用,跨激活共享)
            if key not in self.first_seqs:
                self.first_seqs[key] = outbound_seq_id

            send_to_downstream(payload=output,
                               seq_id=outbound_seq_id,
                               first_seq=self.first_seqs[key])
        # SLOT_EOS / UNREACHABLE 同样使用最后一个 slb_seq 作为 outbound_seq_id
        # 且带 first_seq(下游 SLB_B 即使第一条收到的是 EOS,也能从 first_seq 初始化)
    finally:
        tracker.unregister(activity_key)
```

**计数器持续递增 + first_seq 跨激活共享**：

- `counters[key]` 在 graph_call 生命周期内单调递增——同一 SLB 节点对同 session 同 gc 同 interface 的多次激活共享同一个连续序号空间。这正是用户原 prompt 所说"不同的帧也应该打通"——跨激活共享计数。
- `first_seqs[key]` 在 GC 内第一次出站时记录，所有后续出站消息都带这个值——下游 SLB_B 用此值初始化 expected，永远正确。

### 6.4 跨 graph_call 独立

QueueKey 包含 `gc_rid` 字段——不同 graph_call 各自独立计数器和独立队列。同 session 多个 graph_call **不**共享 SLB 队列。

> 这与原文档 §3.5 "session-scoped GC 串行队列由 GCScheduler 在 GC 维度做"保持一致——SLB 是接口级排队，跨 GC 串行由 §6.6 GCScheduler 单独管。

### 6.5 SLB 串联场景

```
SLB_A → 普通节点 X → SLB_B
```

- SLB_A 出站打 `seq_id = (SLB_A, 0/1/2/...)`
- 普通节点 X **透传** seq_id 不变（§5.3 透传规则）
- SLB_B 入站按 seq_id 排队 → 同 session 内严格按 SLB_A 出站序处理

**关键**：普通节点 X 在中间不破坏保序——这与"加入无关中间节点不应改变 SLB_B 行为"的直觉一致。透传是 SLB 串联保序的基础。

### 6.5-bis 汇聚桶 fire 时给 SLB 的入站 seq（必须用菱形 root，不能用 payload 帧序）

当 **SLB 节点自己是汇聚点**（其某 OR group 有桶），桶 fire 后要把这次激活包成 `ActivationReadyEvent` 入 SLB 队列排队。**这个事件的入站排队 seq 必须用"请求级"序号 = 菱形 root 的 `(root_node, root_producer_yield_idx)`，绝不能用桶里 payload 的 seq。**

> **背景**：§5.4 / §5.5 已界定 `seq_id`（SLB 排队）与 `producer_yield_idx`（桶内排序）是**两个不同字段、各管各的**。桶里 payload 的 `seq_id` 来自上游（含 multi-yield 的 pre-sink）——那是 pre-sink 的"帧序号"，属于桶内部的事，**不该外溢成下游 SLB 的跨请求排队基准**。

**曾经的 bug（已修）**：`_dispatch_from_bucket` 早期实现把桶 fire 的 `seq_id` / `first_seq` 直接抄自桶里某条 payload（`_last_payload`，按 slot key 字母序偶然选）。当那条 slot 恰好是 multi-yield 的 pre-sink 时：

1. 抄到 pre-sink 的 `first_seq=(presink, 0)` → SLB `expected_next_seq` 被钉到 0；
2. 但累积桶只在 pre-sink **某一帧**（如末帧 seq=3）处 fire 一次；
3. pre-sink 的残帧（只发 PARTIAL、被丢弃）在 seq 空间留**永久空洞**（seq 0/1/2 永不落定）；
4. → SLB 永远等不到 seq0 落定 → **桶满足了也不 fire，卡死**。

（已有测试没暴露，纯属"图里多一条单-yield 兄弟 slot 把 `_last_payload` 带偏到 `first_seq=None`"的巧合。）

**正确实现（`_bucket_root_seq`）**：

```python
def _bucket_root_seq(bucket) -> Optional[(NodeKey, int)]:
    root_node = static_plan.diamond_root_for(bucket.owner_node, bucket.or_group)
    if root_node is None:
        return None                      # 非菱形 join → 退化用桶内 payload seq（旧行为）
    for e in bucket.inbound_diamond_roots:
        if e.root_node == root_node:
            return (root_node, e.root_producer_yield_idx)
    return None
```

- root 每 yield 一次 = 一个请求单元 = 一个累积桶 → root 的 yield 序**天生连续、无空洞**；
- 用它当 SLB 入站 seq：`seq_id = (root_node, root_yield_idx)`、`first_seq = (root_node, 0)`、`seq_range = [root_yield_idx]`；
- 把 pre-sink 的帧序号彻底隔离在桶内（仍按 `producer_yield_idx` 给桶内 payload 排序，§5.5），不外溢到 SLB。

> **效果**：菱形 pre-sink 多 yield、部分帧满足、下游是 SLB 累积桶时，桶在 generator 耗尽（延后 SLOT_EOS 补发，§4-alt.3.1）后 fire，SLB 按 root 请求序正确入队推进，不再因 pre-sink 帧序污染而卡死。

### 6.5-ter graph_call 终点组（wait/finish sink）的结果投递——**多生产者 join 必须在桶 fire 时 push**

graph_call 的 `wait_outputs_or` / `finish_flags_or` 在 `GraphCallNode` 上形成"终点组"（sink 身份），它的职责不是 forward，而是把到达的数据封成 `GraphCallResult` 推进 `_result_queue`（业务侧 `async for` 消费）。终点组有**两条到达路径**，必须用**同一判据 + 同一出口**处理：

1. **单生产者直连**（终点组只有 1 个前驱，无桶）：ARRIVED 帧在 `on_inbound` 即时 push 一条 `GraphCallResult`。
2. **多生产者 join**（终点组有 ≥2 个前驱，`is_join` → `has_bucket`）：入桶累积，**桶 fire 时**把合并结果整体 push 一条 `GraphCallResult`。典型：auto 路径 `wait_1 = [image_b64(decode), latents_summary(generate_image)]`。

**终点身份的判据：结构化 `gc_sink_kind`，不靠 or_group 名前缀。** wait/finish 的 kind 真源头是 build 期边上的 `edge_kind`（`GC_WAIT` / `GC_FINISH`，§3.1）。StaticPlan 在 `_add_edges_for_or_groups` 落一张 `(node, group) -> "wait"|"finish"` 表，运行期统一查 `gc_sink_kind`：

```python
def gc_sink_kind(self, node, group) -> Optional[str]:
    # GC_WAIT -> "wait", GC_FINISH -> "finish", 否则 None(= 非终点组)
    return self._gc_sink_kind.get((node, group))
```

返回值同时就是要 push 的 `GraphCallResult.kind`。控制器侧单/多生产者两路共用一个出口 `_push_gc_result(kind, rid, data)`。

> **为什么不用 `or_group.startswith("wait_"/"finish_")`**：那是运行期字符串特例，与本文档"终点身份靠拓扑（sink 组 `ctrl_edges` 为空集）、不靠运行期字符串判别"的口径相悖。`gc_sink_kind` 把判据收敛到 `edge_kind` 这个唯一真源头，且不依赖 group 命名约定。

**曾经的 bug（已修）**：`_dispatch_from_bucket`（桶 fire 派发入口）最初只为**计算节点**写，默认 `_run_forward`。当终点组是多生产者 join、走桶路径时：

1. 桶 fire → `_dispatch_from_bucket` → `_run_forward`；
2. 但 `GraphCallNode` 终点 `forward_fn is None` → `_send_zero_yield_unreachable` → 沿 `ctrl_edges` 发 UNREACHABLE；
3. 终点组 `ctrl_edges` 是空集（§3.4，sink 身份无下游）→ UNREACHABLE 哪也没传；
4. 而合并结果**从没 push 进 `_result_queue`** → client 的 `async for` 永久挂起、拿不到图。

根因不是任一路径写错，而是**两条到达路径的覆盖缺口**："终点 = push 结果、不 forward"这条规则当初只接进了单生产者直连路径（`on_inbound`），桶 fire 路径漏了。注意：空 `ctrl_edges` 只表达"不向下游传播"，**推导不出**终点必须做的那个正向动作（push 到 result queue）——所以终点组天生需要 `gc_sink_kind` 这个正向判据。

**修复**：`_dispatch_from_bucket` 在 `_run_forward` 前先查 `gc_sink_kind`，命中即 `_push_gc_result` + `mark_done` 返回；与单生产者直连 push 共用同一判据 + 同一出口。

> **回归守护**：`test_graph_call_sink_results.py` + 最小图 `gc_sink_multi_producer.py`（`wait_0` / `finish_0` 各 2 个生产者 → join → 桶）。测试**直接捕获 `ctx.push_result`** 投出的 `GraphCallResult`（现有 e2e 只断言 `transport.history` 里到达 sink 的 ARRIVED——那只证明信号到了节点、不证明结果进了 result queue，bug 正好漏在这一段）。已实证：把桶路径改回 `_run_forward` 后多生产者用例 `got 0` 失败、单生产者用例不受影响。

### 6.6 跨 graph_call 串行（不属于 SLB 排队）

同 session 并发多个 GC 的串行**不**走 SLB——独立由 ActivityTracker + session-scoped GCQueue 处理。

```python
# graph_call 入口（业务调用 await graph_call(...) 时进这里）
async def graph_call_entry(session_id: str, gc_rid: str, ...):
    # 1. 入场许可：可能阻塞
    await gc_scheduler.admit(session_id, gc_rid)

    # 2. 拿到许可后才创建任何 runtime 资源
    registry = BucketRegistry(gc_rid=gc_rid)
    activity_tracker.bind_gc(gc_rid)

    try:
        async for chunk in run_gc_main_loop(gc_rid, registry):
            yield chunk
    finally:
        # 3. GC 退出时通知 GCScheduler，下一个 GC 可入场
        gc_scheduler.on_gc_finished(session_id, gc_rid)
        registry.cleanup()
```

#### GCScheduler.admit 的实现

```python
class GCScheduler:
    queues: Dict[str, GCQueue]
    activity_tracker: ActivityTracker
    _lock: asyncio.Lock

    async def admit(self, session_id: str, gc_rid: str) -> None:
        """graph_call 入口调用。前面 GC 没结束则在这里 await 阻塞。"""
        enter_event = asyncio.Event()
        async with self._lock:
            q = self.queues.setdefault(session_id, GCQueue(session_id, deque()))
            entry = GCEntry(gc_rid=gc_rid, enter_event=enter_event)
            q.queue.append(entry)
            if len(q.queue) == 1:
                # 队头 → 立即放行
                enter_event.set()
        await enter_event.wait()

    def on_gc_finished(self, session_id: str, gc_rid: str) -> None:
        """GC 结束时调用，触发 GCQueue 推进到下一个。

        实现现状：线上 gc_scheduler.py::on_gc_finished **不用硬 assert**——head 与
        gc_rid 不匹配时（cancel / 异常退出可能跳过队头），按 gc_rid 从队列里删除该
        条目（remove-by-id）而非盲目 popleft，再推进剩余队头。下方按真实容错逻辑写。
        """
        async with self._lock:
            q = self.queues.get(session_id)
            if q is None or not q.queue:
                return
            was_head = q.queue[0].gc_rid == gc_rid
            # 容错删除：按 gc_rid 移除（不匹配队头也不报错，只 log warn）
            q.queue = deque(e for e in q.queue if e.gc_rid != gc_rid)
            if q.queue:
                # 队头被移除（正常 FIFO）→ 放行新队头；非队头被移除则新队头本就在跑，不重复放行
                if was_head:
                    q.queue[0].enter_event.set()  # 下一个 GC 放行
            else:
                del self.queues[session_id]
```

#### 死锁防御

GC1 永远不结束 → GC2 永远 await 阻塞？防御方式：

1. **graph_call_entry finally 强制调 on_gc_finished**：业务 forward 抛异常 / cancel / 协程退出，finally 块保证调到。
2. **超时兜底**（§10.3.10 不变量心跳）：ActivityTracker 检测 GC 长时间无进展 → log warn + 可选自动 cancel → cancel 走 graph_call_entry 的 finally → on_gc_finished 释放下一个 GC。

跨 GC 排队是 graph_call 调用入口的事，发生在桶 / 激活创建之前——这彻底切断了 `test_concurrent_gc_deadlock` 的死锁链（旧实现的死锁来自"sink role 内排队 + 迟到回调写回 active"，新实现根本不在 sink role 排队）。

### 6.7 SLB 多源入站（罕见，业务侧应避免）

```
SLB_A ─┐
       ├→ SLB_B（多源入站）
SLB_C ─┘
```

SLB_B 入站收到来自 SLB_A 和 SLB_C 的消息——两路独立计数（SLB_A 出站序与 SLB_C 出站序无对齐关系）。**框架按 inbound seq_id 第二段 int 排队**，但**不承诺**两路之间的"业务序"语义——业务侧应避免这种拓扑。

> 实际生产里串联 SLB 已经罕见，SLB 多源更罕见。框架不为这种边角场景投入复杂度。如果业务侧确有需求（如多个 KV cache 池协作的接口），可以在两个上游 SLB 中间加一个汇聚节点统一打 seq。

### 6.8 删除项：原 SequentialChain 概念

原文档 §6 中所有 SequentialChain / fast path / 字典序保序相关概念**整体删除**：

- 直连节点不再走 chain（§8.5 改写）
- 汇聚节点不再走 chain（§4.7 触发判据中删除"chain.head"条件）
- `expected_next_frame` / `pending[frame_id]` / `try_advance` 等 chain API 全部不存在
- "frame_id 是否为空运行时判定"（旧 §6.1）整体取消——非 SLB 节点本来就不排队，无需判定

新模型下保序代码量大幅下降，且业务零负担。

---

## 7. System Finish 监督器（Activity Tracker）

ActivityTracker 是全局唯一的"在飞节点单元"集合，监督 graph_call 何时可 finish。**对所有节点统一**——直连节点和汇聚节点都走相同的 register/unregister。

### 7.1 完整数据结构

```python
class ActivityKey(NamedTuple):
    gc_rid: str
    owner_node: NodeKey
    activation_id: str
    # 注：不含 frame_id —— 新设计里帧身份已被 activation_id 吸收（与 §A.1 / activity.py 一致，3 字段）

@dataclass
class ActivityInfo:
    activity_key: ActivityKey
    register_ts: float                 # 注册时间戳
    last_progress_ts: float            # 心跳：每次 yield 时更新
    cancelled: bool = False

@dataclass
class ActivityTracker:
    in_flight: Dict[ActivityKey, ActivityInfo]
    by_gc: Dict[str, Set[ActivityKey]]              # gc_rid → 该 GC 的所有 activity（O(1) 查空）
    gc_idle_events: Dict[str, asyncio.Event]        # gc_rid → 该 GC idle 时 set
    cancelled_gcs: Set[str]                         # 已 cancel 的 GC
    _lock: asyncio.Lock
```

### 7.2 完整 API

```python
class ActivityTracker:
    def bind_gc(self, gc_rid: str) -> None:
        """graph_call 启动时调用，初始化 by_gc / gc_idle_events 条目。"""
        async with self._lock:
            self.by_gc.setdefault(gc_rid, set())
            self.gc_idle_events.setdefault(gc_rid, asyncio.Event())

    def register(self, key: ActivityKey) -> None:
        """节点进入 FIRING 前调用。"""
        async with self._lock:
            now = time.monotonic()
            self.in_flight[key] = ActivityInfo(key, now, now)
            self.by_gc[key.gc_rid].add(key)
            # 有活跃 → 清 idle event
            self.gc_idle_events[key.gc_rid].clear()

    def unregister(self, key: ActivityKey) -> None:
        """forward + 所有 ctrl/数据帧入队完成后调用。注意：必须等 transport 层 flush 完才调，
        防止"in_flight 已空但数据帧还在路上"的 race（替代旧 pending_data 计数器）。"""
        async with self._lock:
            self.in_flight.pop(key, None)
            gc_set = self.by_gc.get(key.gc_rid)
            if gc_set is not None:
                gc_set.discard(key)
                if not gc_set:
                    # GC idle → set event 让 GCScheduler.on_gc_finished 触发
                    self.gc_idle_events[key.gc_rid].set()

    def heartbeat(self, key: ActivityKey) -> None:
        """节点每次 yield 时调用，更新 last_progress_ts（心跳超时检测用）。"""
        info = self.in_flight.get(key)
        if info is not None:
            info.last_progress_ts = time.monotonic()

    def is_gc_idle(self, gc_rid: str) -> bool:
        """GC 名下 in_flight 是否空。"""
        return not self.by_gc.get(gc_rid)

    async def wait_gc_idle(self, gc_rid: str) -> None:
        """等 GC 完全 idle（GCScheduler.on_gc_finished 在等这个）。

        实现现状：真实代码**不 await `gc_idle_events[gc_rid].wait()`**——为规避
        "Event 绑定到错误 event loop"的跨-loop bug，改为**轮询 `is_gc_idle`**
        （短间隔 sleep + 检查 by_gc 是否空）。`gc_idle_events` dict 仍保留但
        不作为唯一唤醒源。下方 Event 版仅为设计示意。
        """
        while not self.is_gc_idle(gc_rid):
            await asyncio.sleep(POLL_INTERVAL)

    def cleanup_gc(self, gc_rid: str) -> None:
        """graph_call 退出时清理本 GC 的所有跟踪结构。"""
        async with self._lock:
            self.by_gc.pop(gc_rid, None)
            self.gc_idle_events.pop(gc_rid, None)
            self.cancelled_gcs.discard(gc_rid)
            # in_flight 中残留的本 GC 条目（不应该有，防御性清理）
            stale = [k for k in self.in_flight if k.gc_rid == gc_rid]
            for k in stale: self.in_flight.pop(k, None)

    def cancel_gc(self, gc_rid: str) -> None:
        """cancel_graph_call 调用：标记本 GC cancel，触发 sweep。"""
        async with self._lock:
            self.cancelled_gcs.add(gc_rid)
            # 把所有 activity 标 cancelled，由 controller 协程感知后退出
            for key in self.by_gc.get(gc_rid, set()):
                if key in self.in_flight:
                    self.in_flight[key].cancelled = True

    def is_cancelled(self, gc_rid: str) -> bool:
        return gc_rid in self.cancelled_gcs
```

### 7.3 注册/注销时机（替换旧 `active_senders / pending_data`）

`active_senders / pending_data` 防的两个 race 在新模型里通过 register/unregister 时机统一处理：

| 旧字段 | 防的 race | 新模型对应 |
| --- | --- | --- |
| `pending_data` | data callback 已 ack 但还没 put 进 queue（同进程毫秒级）| `unregister` 必须**等 transport 层 flush 完所有数据帧 + ctrl** 才调 |
| `active_senders` | multi-yield 拓扑下，下游某帧的 sender 还没启动但本激活的 ActivityKey 已注销 | controller 在 forward generator 完全耗尽前不 unregister 自己的 ActivityKey；下游每收到一帧 ARRIVED+SLOT_EOS 三件套即注册自己的 ActivityKey |

```python
# 上游节点 controller 协程(基于 §5.3 + §8.5 的运行时行为)
async def forward_send_loop(node, inbound_msg, gen):
    cur_key = make_activity_key(node, inbound_msg.activation_id)
    tracker.register(cur_key)
    ever_arrived_edges = set()    # 本激活命中过(发过 ARRIVED)的边
    partial_edges = set()         # 发过 PARTIAL 的累积桶边
    deferred_eos = {}             # slot_id → 延后 SLOT_EOS 的发送上下文(仅累积桶+多yield)
    try:
        async for local_idx, output_frame in enumerate_async(gen):
            # 每帧 yield 完成:按 §9.1 字段全量命中(subset)分发,命中/不命中两支 —— 见 §4-alt.3.1
            for downstream_edge in static_plan.ctrl_edges(node):
                downstream_act_id = compute_activation_id_for(
                    upstream_msg=current_outbound,
                    downstream_node=downstream_edge.target,
                    downstream_or_group=downstream_edge.or_group,
                )
                # 是否"多 yield 且下游是累积桶"(diamond_root 继承自上游 ⇒ 多帧落同一桶)
                is_accum = multi_yield and is_accumulation_bucket_edge(downstream_edge)
                if downstream_edge.src_output_keys <= set(output_frame.keys()):  # subset：全量命中（§9.1）
                    await transport.send_frame(downstream_edge,
                        kind="ARRIVED", payload=...,
                        activation_id=downstream_act_id,
                        producer_yield_idx=current_yield_seq,
                        seq_id=outbound_seq_id, first_seq=first_seq_per_gc[gc_rid])
                    ever_arrived_edges.add(downstream_edge.slot_id)
                    if is_accum:
                        # 累积桶+多yield:SLOT_EOS 延后到耗尽,避免第一个命中帧就 fire 丢后续帧
                        deferred_eos[downstream_edge.slot_id] = (downstream_edge, downstream_act_id, ...)
                    else:
                        # 直连/分裂桶/单yield:命中即终态,同帧发 SLOT_EOS
                        await transport.send_frame(downstream_edge, kind="SLOT_EOS",
                            activation_id=downstream_act_id, producer_yield_idx=current_yield_seq, ...)
                else:
                    # 不命中:默认即时 UNREACHABLE(老语义);仅累积桶+多yield 改发 PARTIAL(下游忽略)
                    if is_accum:
                        partial_edges.add(downstream_edge.slot_id)
                        await transport.send_frame(downstream_edge, kind="PARTIAL",
                            activation_id=downstream_act_id, producer_yield_idx=current_yield_seq, ...)
                    else:
                        await transport.send_frame(downstream_edge, kind="UNREACHABLE", reason="empty",
                            activation_id=downstream_act_id, producer_yield_idx=current_yield_seq, ...)
            tracker.heartbeat(cur_key)

        # generator 耗尽
        if total_yields == 0:
            # 0 yield 场景:每条 ctrl_edges 发 UNREACHABLE(reason="empty")
            for downstream_edge in static_plan.ctrl_edges(node):
                await transport.send_frame(downstream_edge,
                    kind="UNREACHABLE", reason="empty",
                    activation_id=compute_activation_id_for(...),
                    producer_yield_idx=0, ...)
        else:
            # 1) 命中过的累积桶边:补发延后的 SLOT_EOS → 桶此刻才判 fire(已累积齐所有满足帧)
            for slot_id, (edge, act_id, *_) in deferred_eos.items():
                await transport.send_frame(edge, kind="SLOT_EOS",
                    activation_id=act_id, producer_yield_idx=last_yield_seq, ...)
            # 2) 全程只 PARTIAL、一帧没命中的累积桶边:补发 UNREACHABLE(empty) 让桶 DEAD,
            #    否则下游永远等不到该 slot 的结论而 hang(§4-alt.3.1 路径 1c)
            for downstream_edge in static_plan.ctrl_edges(node):
                if downstream_edge.slot_id not in (partial_edges - ever_arrived_edges):
                    continue   # 只补"发过 PARTIAL 但从没命中"的累积桶边;直连/分裂桶的没命中边已即时 UNREACHABLE
                await transport.send_frame(downstream_edge,
                    kind="UNREACHABLE", reason="empty",
                    activation_id=compute_activation_id_for(...),
                    producer_yield_idx=last_yield_seq, ...)
    except Exception as e:
        # 异常:每条 ctrl_edges 发 UNREACHABLE(reason="error")
        for downstream_edge in static_plan.ctrl_edges(node):
            await transport.send_frame(downstream_edge,
                kind="UNREACHABLE", reason="error",
                error_payload=traceback_payload(e), ...)
    finally:
        await flush_pending_sends()      # 确保所有数据/ctrl 帧都已 flush
        tracker.unregister(cur_key)      # 然后才注销
```

**关键设计点**：

- **每帧 yield 命中即发 ARRIVED + 数据**（共享当前 yield 的 activation_id / producer_yield_idx）。**SLOT_EOS 分两种**：分裂桶 / 直连 / 单 yield 同帧发（下游每帧桶各自收到自己的 EOS，不会有"末帧 EOS 误填错桶"的 race）；**累积桶 + 多 yield 延后到耗尽**发（否则第一个命中帧就让桶 fire、丢后续帧，§4-alt.3.1）。这两种是**互斥的拓扑**：分裂桶每帧落不同 activation_id 的独立桶（per-frame EOS 正确），累积桶多帧落同一桶（必须延后 EOS）——由 `is_accumulation_bucket_edge`（diamond_root 是否继承自上游）区分。
- **unregister 必须在 flush 之后**：保证 in_flight 集合空时数据帧不会还在路上
- **下游收到 ARRIVED 即注册自己的 ActivityKey**：避免上游已 unregister 但下游还没启动的 race（下游 IO loop 入站时 register）

### 7.4 system_finish 触发

GC idle（ActivityTracker in_flight 集合空）后，向业务侧 result queue 注入一条**兜底 finish**。实现见 `graph_call_api.py`：不是单独的 `system_finish_watcher` 协程，而是 graph_call 消费循环里的 idle 监测（`is_gc_idle` 轮询 + `finalize_status`，避免跨 loop `Event` 绑定 bug）。注入的对象是 `GraphCallResult`，**kind 仍是 `"finish"`**（GraphCallResult 只支持 `wait/finish/error`，没有 `"system_finish"` 这个 kind），用 data 里的 `__system_finish__` 标记区分"框架兜底 finish" vs "业务 finish"：

```python
# GC idle ⇒ 注入兜底 finish 到业务侧 graph_call yield 的 queue
queue.put_nowait(GraphCallResult(kind="finish",
                                 data={"__system_finish__": []}, rid=gc_rid))
```

业务侧 finish 优先级：

- 业务 sink 节点已发 finish 帧（`graph_call.finish_flags_or` 对应 slot 满足）→ 走业务 finish 路径，system_finish 是兜底
- 业务侧没产出任何 finish → 注入 empty system_finish（如 `diamond_empty_return_b.py` 场景）

### 7.5 心跳超时（防 hang）

> **实现现状（Phase 5 遗留，未接通）**：下方 `heartbeat_watcher` 后台协程**尚未启动**。
> 当前 `runtime/activity.py` 只实现了被动诊断 API `find_stuck_activities(timeout_sec)`
> （扫一次 in_flight、返回超时项），**没有任何地方周期性调它**，也**没有任何地方调
> `ActivityTracker.heartbeat()` 去刷新 `last_progress_ts`**——故 `last_progress_ts` 恒等于
> `register_ts`，从注册那刻起就"不再前进"。
>
> **接通前提（务必先做，否则全员误报）**：若将来要启用本机制，**必须先在节点 forward 的
> yield 循环里补 `activity_tracker.heartbeat(activity_key)` 调用**（每产出一帧刷一次进度，
> 对应 §7.3 的运行时行为），再启动 watcher。否则任何长跑的 multi-yield / diffusion 节点都会
> 因 `last_progress_ts` 冻结而被误判为 stuck，watcher 一开自动 cancel 就会错杀正常在飞的请求。
> 当前线上**不依赖**本机制收尾——GC 结束靠 ActivityTracker 集合空触发 `on_gc_idle`（§7.4），
> 不靠超时检测。

```python
async def heartbeat_watcher(check_interval=30, timeout_sec=300):
    """全局后台协程，定期扫 in_flight，超时报警。"""
    while True:
        await asyncio.sleep(check_interval)
        now = time.monotonic()
        for key, info in list(activity_tracker.in_flight.items()):
            if now - info.last_progress_ts > timeout_sec:
                logger.warning(
                    f"[hang detection] activity {key} stuck {now - info.last_progress_ts:.0f}s; "
                    f"dump bucket state if applicable"
                )
                # 可选：自动 cancel——根据配置开关
```

详见 §10.3.10 不变量 1。

### 7.6 嵌套 graph_call

父 GC 调用子 GC（嵌套）时，父侧 ActivityKey 占位"等子 GC"：

> **实现现状**：下方 `_waiting_child` 显式占位 key **未实现，也无需实现**。线上做法是
> 父节点（如 `generate`）的 forward **内联 await** 子 `graph_call`（见
> `runtime/test_nested_graph_call.py::test_parent_generate_calls_child_graph`）——父
> forward 在子 GC 跑完前不返回，其 ActivityKey 在 forward 期间本就保持 register（§7.3
> 注册/注销时机：forward 全发完才 unregister），父 GC 自然不会被误判 idle。子 GC 用
> 独立 `session_id` + 独立 transport，与父隔离（§8.4 约束）。下方伪代码仅作设计参考。

```python
# 父 GC controller 内
async def call_child_gc(parent_gc_rid, child_gc_rid):
    # 父 GC 的 ActivityKey 不能在等子 GC 期间 unregister，否则父 GC 会被误判 idle
    parent_waiting_key = ActivityKey(parent_gc_rid, ..., "_waiting_child")
    activity_tracker.register(parent_waiting_key)
    try:
        async for chunk in await graph_call_entry(child_gc_rid, ...):
            ...  # 处理子 GC 输出
    finally:
        activity_tracker.unregister(parent_waiting_key)
```

---

## 8. 并发模型与锁

### 8.1 整体方案：每 GC 单 Actor

- 每个 graph_call 的 controller 跑在一个独立的 asyncio task（不再共享 `graph_call_lock`）。
- Bucket / SequentialChain 等结构按 `gc_rid` 分桶，跨 GC 不共享 → 不需要全局锁。
- 仅 ActivityTracker 与 session-scoped GCQueue 是跨 GC 共享，使用各自独立的 `asyncio.Lock`，临界区只做"集合增删 + 队列 pop"。
- worker 节点（接受 forward 调用）按当前 actor 实现保留，但取消"全局 graph_call_lock + dependency_lock"，改为节点本地 `asyncio.Lock`（粒度小，避免跨节点死锁）。

### 8.2 IO loop / Worker loop 分离

保留现有"IO loop 接 HTTP，Worker loop 跑 forward"的双 loop 结构。重构后：

- IO loop 只做"反序列化 → 投递到对应 GC 的桶"。
- Worker loop 只做"桶 ready → forward → yield → 桶传播"。
- 之间通过 `asyncio.Queue` per-GC 通讯，不再用 `call_soon_threadsafe + 全局字典`。

### 8.3 取消传播

`cancel_graph_call(gc_rid, reason)` → ActivityTracker 标记 cancelled → 所有该 GC 的桶 sweep DEAD → 所有该 GC 的 worker forward 收到 interrupt event。注意：**取消是异步的，不要在锁内等 worker 退出**。等待退出由调用者通过 `await tracker.wait_until_idle(gc_rid)` 显式做。

### 8.4 死锁回归屏障

新增并保留以下用例必须永远绿（详见 §10）：

- 同 session 并发 2 个 GC，各自独立完成 → 现有 `test_concurrent_gc_deadlock` 的反向用例。
- 同 session 并发 N=10 个 GC，按入口顺序完成。
- 嵌套 graph_call：父 GC 等子 GC，子 GC 内部又并发多接口。**约束**：子 GC 必须用与父
  **不同的 `session_id`**——GCScheduler 同 session 严格 FIFO 串行（§6.6），父 GC 持有该
  session 的队头槽位、又 await 同 session 的子 GC `admit`，会自锁死。回归屏障
  `runtime/test_nested_graph_call.py` 即用 `parent_session` / `child_session` 两个独立
  session 验证嵌套隔离。
- cancel 中途打断：取消时 forward 卡在 `await`，应在 ≤ 1s 内被中断并放下一个 GC。

### 8.5 直连节点路径（无桶 + 无排队）

> **桶只存在于汇聚点（`has_bucket=True`，§3.3 静态算定）**——直连节点（线性链中间节点 + 源节点 + 菱形 pre-sink）不建桶。
>
> **新模型下直连节点不参与任何排队**：上游来一帧就 forward 一次。跨激活保序由 SLB 节点（§6）单独负责，直连节点对此无感。

直连节点 controller 行为：

```python
# IO loop 收到数据/ctrl 帧到直连节点 v
async def deliver_to_direct_node(node, data_frame, ctrl):
    """直连节点：来一帧 forward 一次,不排队不分桶"""
    await _run_forward(node, data_frame, ctrl)


async def _run_forward(node, data_frame, ctrl):
    activity_key = make_activity_key(node, data_frame.activation_id)
    tracker.register(activity_key)

    # 第 0 帧缓冲(§5.3 multi-yield 自动判定):
    # 看到第 1 帧时追溯打 SeqId,只有 1 帧时 SeqId 透传入站
    buffered_first = None

    try:
        async for yield_idx, output_frame in enumerate_async(node.forward(data_frame.payload)):
            outbound_seq_id, output_to_send = _resolve_seq_id_for_yield(
                yield_idx, output_frame, data_frame.seq_id, buffered_first, node
            )
            if outbound_seq_id is None and yield_idx == 0:
                # 暂存第 0 帧
                buffered_first = output_frame
                continue
            # 真正下发(可能一次下发缓冲的第 0 帧 + 当前帧)
            for one_frame, one_seq_id, one_yield_idx in output_to_send:
                _dispatch_to_downstream(
                    node, one_frame, one_seq_id, one_yield_idx, data_frame
                )
            buffered_first = None

        # generator 耗尽
        if buffered_first is not None:
            # 仅 1 帧 single-yield → SeqId 透传入站
            _dispatch_to_downstream(
                node, buffered_first, data_frame.seq_id, yield_idx=0, parent=data_frame
            )

    except Exception as e:
        # forward 抛异常:所有 ctrl_edges 发 UNREACHABLE 带 reason=error
        for downstream_edge in static_plan.ctrl_edges(node):
            send_to_downstream(
                downstream_edge,
                ctrl=UNREACHABLE(slot=downstream_edge.slot_id, reason="error",
                                 error_payload=traceback_payload(e)),
                activation_id=data_frame.activation_id,
                producer_yield_idx=0,
                seq_id=data_frame.seq_id,
            )
    finally:
        tracker.unregister(activity_key)


def _dispatch_to_downstream(node, output_frame, outbound_seq_id, yield_idx, parent):
    """按 src_output_keys 字段命中分发(§9.1)"""
    output_keys = set(output_frame.keys())
    for downstream_edge in static_plan.ctrl_edges(node):
        # 下游 activation_id 按 §4.1 公式算:
        # sha256(gc_rid + 上游 activation_id + 上游 node + producer_yield_idx + OR group + 下游 node)
        downstream_activation_id = compute_activation_id(
            gc_rid=parent.gc_rid,
            upstream_activation_id=parent.activation_id,
            upstream_node=node.node_key,
            producer_yield_idx=yield_idx,    # 关键:上游对该 slot 的第几次 yield
            or_group=downstream_edge.or_group,
            downstream_node=downstream_edge.target,
        )
        if downstream_edge.src_output_keys <= output_keys:   # subset：全量命中（§9.1）
            # 命中:发 ARRIVED + 数据。SLOT_EOS 视场景(累积桶+多yield 延后到耗尽,其余同帧)
            is_accum = multi_yield and is_accumulation_bucket_edge(downstream_edge)
            send_to_downstream(downstream_edge,
                payload={k: output_frame[k] for k in downstream_edge.src_output_keys},
                ctrl=ARRIVED(slot=downstream_edge.slot_id),
                activation_id=downstream_activation_id,
                producer_yield_idx=yield_idx,
                seq_id=outbound_seq_id)
            if is_accum:
                deferred_eos[downstream_edge.slot_id] = (downstream_edge, downstream_activation_id, ...)
            else:
                send_to_downstream(downstream_edge,
                    ctrl=SLOT_EOS(slot=downstream_edge.slot_id),
                    activation_id=downstream_activation_id,
                    producer_yield_idx=yield_idx,
                    seq_id=outbound_seq_id)
        else:
            # 不命中:默认即时 UNREACHABLE(empty)(直连/分裂桶/单yield);仅累积桶+多yield 发 PARTIAL
            if multi_yield and is_accumulation_bucket_edge(downstream_edge):
                send_to_downstream(downstream_edge,
                    ctrl=PARTIAL(slot=downstream_edge.slot_id),
                    activation_id=downstream_activation_id,
                    producer_yield_idx=yield_idx, seq_id=outbound_seq_id)
            else:
                send_to_downstream(downstream_edge,
                    ctrl=UNREACHABLE(slot=downstream_edge.slot_id, reason="empty"),
                    activation_id=downstream_activation_id,
                    producer_yield_idx=yield_idx, seq_id=outbound_seq_id)


# 直连节点收到 UNREACHABLE 时:往下游传播,不进 forward(§9.1)
async def deliver_unreachable_to_direct_node(node, slot_id, activation_id,
                                             producer_yield_idx, seq_id, reason):
    """直连节点收到上游 UNREACHABLE → 不激活 forward,按静态 ctrl_edges 把
    UNREACHABLE 透传给所有下游(reason=dead_propagate),让更下游汇聚桶能收齐状态。"""
    for downstream_edge in static_plan.ctrl_edges(node):
        downstream_activation_id = compute_activation_id(
            gc_rid=..., upstream_activation_id=activation_id,
            upstream_node=node.node_key,
            producer_yield_idx=producer_yield_idx,
            or_group=downstream_edge.or_group,
            downstream_node=downstream_edge.target,
        )
        send_to_downstream(downstream_edge,
            ctrl=UNREACHABLE(slot=downstream_edge.slot_id, reason="dead_propagate"),
            activation_id=downstream_activation_id,
            producer_yield_idx=producer_yield_idx,
            seq_id=seq_id)    # SeqId 透传(直连节点不消费)
```

直连节点性质：

- **不进 BucketRegistry**——不查找、不创建、不持有桶对象。
- **不参与任何排队**——来一帧 forward 一次。SequentialChain 概念已删除（§5.6 / §6.8）。
- **ActivityTracker 仍参与**——每次激活注册/注销，与汇聚节点统一。
- **SeqId 透传**：直连节点对 SeqId 完全无感（§5.3 透传规则）；上游传过来什么就原样传给下游。
- **下游分桶仍参与**：直连节点 multi-yield 时由 controller 自动给下游消息打 producer_yield_idx，下游按 activation_id 分桶。"自己无桶"和"对下游分桶有贡献"不矛盾（§5.4）。

性能侧附加优化（可选，看 profile 决定）：

1. **桶对象 `__slots__`**：汇聚点桶字段固定 slots，移除 `__dict__` 开销；`received_inputs / error_payloads` 懒分配。
2. **Bucket 池化**：DONE/DEAD 后归还池而非 GC。先实现基础设计，跑 §10.4 压测后再决定。

### 8.6 worker 端入站 handler 必须按 `(gc_rid, node)` 路由 + GC idle 清理（实现期 bug 修复点）

> **核心约束**：worker（非 entry/driver）进程的 transport 本地入站 handler 表**必须按 `(gc_rid, node)` 复合键索引**，不能只按 `node` 索引；且 worker 端懒建的 `GraphCallContext` **必须在 GC idle 后回收**（摘 handler + pop ctx）。否则「先完成的 GC 残留的 handler」会拦截「后到的、共用同名 node 的 GC 帧」，把后者的出站帧盖成前者的 `gc_rid`。

**真机症状（2026-06-07，HunyuanImage3 e2e）**：同一 server 进程先发 `t2t`(understand) 再发 `t2i`(generate)，**t2i 挂起、不返回**；各自单独起服务发都正常。entry 假报 `done task=generate`，但 diffusion backend 全程没收到帧、没出图。

**根因（实现期 bug，非本 prompt 设计缺陷）**：三张图（`graph_understand.py`/`graph_auto.py`/`graph_generate.py`）一起加载、**共用同名 interface**（`llm.parse_request` / `llm.get_embedding` 等）→ **node key 跨图碰撞**。早期实现把 `ZmqTransport._local_handlers` / `InMemoryTransport._handlers` **只按 `node` 索引、后注册覆盖**，`send`/`local_deliver` 纯按 `msg.to_node` 选 handler；且 worker 端按 `msg.gc_rid` 懒建的 `_gc_contexts` **从不清理**（`unregister_local_handlers` 只在 driver/entry 侧 GC 收尾被调，worker 懒建的 ctx 不在那条路径）。守卫 `if not transport.is_local(to_node)` 判的是「该 node 是否有**任意** handler」而非「该 **gc_rid** 的 ctx 是否已建」。

```text
① understand GC 到 LLM → 懒建 ctx_A(gc_rid=understand_<sessA>)，注册 _local_handlers["llm.parse_request"]=ctx_A。
   understand 完，ctx_A 的 handler 仍挂着（worker 侧无清理）。
② generate GC：entry 正确 mint generate_<sessB>，帧自带 gc_rid=generate_<sessB>,session=sessB。
   到 LLM 时 is_local("llm.parse_request")=True（ctx_A 残留）→ 跳过懒建 ctx_B → local_deliver 投给 ctx_A。
③ ctx_A 的 NodeController 出站帧用 self.ctx.gc_rid=understand_<sessA>（§A.2 actx 只带 session 不带 gc_rid，
   gc_rid 取自绑定的 ctx），session 却取自当前 msg=sessB → rid/session 劈叉。
```

两处崩坏（同一根因）：

- **出站帧 gc_rid 错** → 帧路由到错 gc_rid 的桶（§4.1 BucketId 含 gc_rid），diffusion fan-out（keyed on `generate_<sessB>`）永远收不齐 → 不出图。
- **活动登记在错 gc_rid** → `_run_forward` 把 ActivityKey 注册在 `understand_<sessA>` 名下（§7.1），新 GC `generate_<sessB>` 在 worker 侧无任何活动登记 → entry 的 `wait_gc_idle("generate_<sessB>")` 立刻判 idle → 提前 `done`、无图。

铁证（`omni_flow.log` 两条 `parse_request.enter`）：understand `session=…157381 rid=understand_…157381_6b9d330b1d`；t2i `session=…204209 rid=understand_…157381_6b9d330b1d`（session 新对、rid 整个是旧 understand 的）。

**为什么是「按 gc_rid 隔离 ctx」而非「让 gc_rid 随帧走」**：本 prompt 的既定设计就是「worker 一个 gc_rid 一份 `GraphCallContext`、状态隔离、GC 收尾摘 handler」——`_gc_contexts` 本就按 gc_rid 索引，transport 接口本就声明 `unregister_handler`「GC 清理时摘掉本地 handler，避免后续帧打到老 ctx」，nested graph_call 测试也期望「独立 gc_rid + 独立 ctx + 隔离状态」。ctx 持有**未按 gc_rid 二次索引**的 per-request 可变状态（`_node_seq_states` 按 node 索引、`slb_controllers` 按 node、`_unreachable_visited`、`_result_queue`、`bucket_registry` 单 gc_rid），所以「gc_rid 随帧走但仍共用一个 ctx」会让两请求污染彼此的 seq/SLB/环去重状态——**不安全**。正道是补齐 worker 侧 GC 生命周期，回到老控制流「帧身份随帧走（`rid=http_request.meta.rid`、每跳重生）+ gc-keyed 周期清扫（`_gc_cleaner_once`）」的不变量。

**修复（实现要求，落地必须满足）**：

1. **transport handler 表键 `node` → `(gc_rid, node)`**（`ZmqTransport` + `InMemoryTransport` 对称）：`register_handler(gc_rid, node, h)` / `unregister_handler(gc_rid, node)`；`send`/`local_deliver` 按 `(msg.gc_rid, msg.to_node)` 取 handler；`is_local(node)` → `has_local_ctx(gc_rid, node)`。远端地址表 `_remote_addrs` 维持按 node（地址与 gc_rid 无关）。`ZmqTransport` 给 `_local_handlers` 加 `threading.Lock`（清理线程与 IO loop 并发读写，仅 get/set/pop 持锁、**绝不跨 await 持锁**）。
2. **controller 注册/注销带 gc_rid**：`transport.register_handler(self.gc_rid, node, nc.on_inbound)`；`unregister_local_handlers` 用 `unreg(self.gc_rid, node)`。**其余出站/活动/SLB 的 `self.ctx.gc_rid` 全部保持不变**——按 (gc_rid,node) 隔离后 ctx 恒等于帧 gc_rid，`self.ctx.gc_rid` 即正确值；这是不触碰 forward/ActivityKey/SLB 热路径的关键。
3. **守卫改判 gc_rid**：worker 入站 `if not transport.has_local_ctx(msg.gc_rid, to_node)` 才懒建——别的 gc_rid 占着 node 时，本 gc_rid 没 ctx 仍会正确懒建 ctx_B 并注册 `(generate_<sessB>, llm.parse_request)`。
4. **worker 端 GC idle 清理（修内存泄漏）**：复用 `session_job_cleaner` 后台线程，周期扫 `_gc_contexts`，对 `activity_tracker.is_gc_idle(gc_rid)` 为真且**连续 idle 超过 TTL**（默认 30s，避免请求帧间隙瞬时 idle 误清）的 gc_rid 做 `unregister_local_handlers` + pop `_gc_contexts` + 跨 loop `run_coroutine_threadsafe(activity_tracker.cleanup_gc(gc_rid), loop)`（loop 在懒建 ctx 时捕获）。与老版 `_gc_cleaner_once` 同构。entry/driver 自建 ctx 走 graph_call_api 自行 unregister、不进 `_gc_contexts`，不受影响。
   - **注意正确性 vs 卫生分离**：(1)(2)(3) 的 `(gc_rid, node)` 路由已保证正确性（旧 ctx 不再拦截新请求），(4) 的清理纯为防 `_gc_contexts` / handler 表无限增长（内存卫生），故 TTL 可宽松、不在请求热路径。

**回归测试（必须新增）**：单进程 `InMemoryTransport` 下，**共享同一 transport** 串行跑两个**不同 gc_rid + 不同 graph_id + 共用 interface node key** 的 GC（模拟 understand→generate），GC1 跑完**故意不 unregister**（复刻 worker 懒建从不清理的现实），断言 GC2 触发后产生的**每一帧** `gc_rid` 恒为 GC2、能跑到 graph_call sink（wait_/finish_ 组 ARRIVED）、且 GC1 的 handler 仍在（证明走的是各自 (gc_rid,node) handler 而非覆盖）。用「node-only 键 BUG-SIM」反证：旧实现下该测试 FAIL、修复后 PASS。+ worker-ctx idle 清理（超 TTL 回收 / 非 idle 不回收）单测。现有 nested graph_call 测试因此可从「父子用不同 transport 实例」放宽为共用同一 transport。

---

## 9. 数据流与字段过滤

### 9.1 字段命中 dispatch（保留旧实现"按 yield 字段动态激活下游"的能力）

> 这是 slot 模型支持 hunyuan modality fanout 等"按输出动态选下游"场景的核心机制。**每条边带 `src_output_keys`（解析期算定），运行期 controller 按"边的 `src_output_keys` 是否被本帧 yield 字段**全量命中（subset）**"决定给该边发 ARRIVED 还是 UNREACHABLE**。命中语义的权威定义见 §9.1-bis（全量命中 + 同帧不变量）——**注意是 subset 不是交集**，交集会导致 deepseek 等多字段同源场景误激活。

#### 静态边表

每条 ctrl_edge 在解析期算定两个字段集合：

```python
edge.src_output_keys: Set[str]    # 上游 yield 时哪些字段算这条边有效（来自 graph 中该下游引用了上游哪些字段）
edge.dst_input_keys: Set[str]     # 下游收到时关心哪些字段（用于决定 OR group 命中）
```

举例 hunyuan：

```
edge[preprocess → embed].src_output_keys = {"text_tokens"}
edge[preprocess → vision].src_output_keys = {"image_pixels"}
```

#### 运行时 controller 行为（每帧 yield）

```python
async for output_frame in node.forward(...):
    output_keys = set(output_frame.keys())
    # 业务零负担:framework 在 controller 层自动维护 producer_yield_idx / activation_id /
    # diamond_roots / seq_id / first_seq

    for edge in static_plan.ctrl_edges(node):
        # 按 §4.1.2 二分公式算下游 activation_id
        downstream_act_id = compute_activation_id_for(
            upstream_msg=current_outbound_state,
            downstream_node=edge.target,
            downstream_or_group=edge.or_group,
        )

        # ── 命中判定：全量命中（subset），不是交集（intersection）──────────
        # edge.src_output_keys 是这条 slot/边声明的"该上游往本下游路径发的全部字段"。
        # 一条边的多字段必须**同帧到齐**才算这条 slot 真正到达（§9.1-bis 同帧不变量）。
        # 关键修正（原设计 bug）：曾用 `src_output_keys & output_keys`（交集非空即命中），
        # 会让"只含部分字段的帧"误触发该 slot。典型 deepseek：generate 的某 OR group
        # 依赖 prefix_matching 同帧给出的 {prefix_len, recompute_len}，若上游只 yield
        # {prefix_len} 就被交集命中误激活。改为 subset 后,部分字段帧发 UNREACHABLE,
        # 框架继续等带齐的帧 / 走其他 OR group。
        #
        # input_* / wait_* / finish_* 三类边**统一全量命中**——graph_call 的 wait/finish
        # 回调路径与数据流 OR group 判据一致（业务侧保证流式每帧带齐该组全部字段,
        # 见 §9.1-bis）。这与老控制流 `wait_path ⊆ active_path`（依赖全到齐才激活）哲学对齐。
        if edge.src_output_keys <= output_keys:   # subset：全量命中
            # 命中:发 ARRIVED + 数据。SLOT_EOS 视场景:累积桶+多yield 延后到耗尽,其余同帧发。
            is_accum = multi_yield and is_accumulation_bucket_edge(edge)
            send_to_downstream(edge,
                payload={k: output_frame[k] for k in edge.src_output_keys},
                ctrl=ARRIVED(slot=edge.slot_id),
                activation_id=downstream_act_id,
                producer_yield_idx=current_yield_seq,
                seq_id=outbound_seq_id,
                first_seq=first_seq_per_gc[gc_rid])
            ever_arrived_edges.add(edge.slot_id)
            if is_accum:
                deferred_eos[edge.slot_id] = (edge, downstream_act_id, ...)   # 耗尽时补发
            else:
                send_to_downstream(edge,
                    ctrl=SLOT_EOS(slot=edge.slot_id),
                    activation_id=downstream_act_id,
                    producer_yield_idx=current_yield_seq,
                    seq_id=outbound_seq_id,
                    first_seq=first_seq_per_gc[gc_rid])
        else:
            # 不命中（含"部分字段到、未到齐"）。默认即时 UNREACHABLE(empty)(=老语义);
            # **仅累积桶+多yield**改发 PARTIAL,告诉下游"本帧没带齐、后面可能有满足帧"。
            if multi_yield and is_accumulation_bucket_edge(edge):
                partial_edges.add(edge.slot_id)
                send_to_downstream(edge,
                    ctrl=PARTIAL(slot=edge.slot_id),
                    activation_id=downstream_act_id,
                    producer_yield_idx=current_yield_seq,
                    seq_id=outbound_seq_id,
                    first_seq=first_seq_per_gc[gc_rid])
            else:
                # 直连(如 modality fanout 的 embed/vision)/分裂桶/单yield:没命中即终态
                send_to_downstream(edge,
                    ctrl=UNREACHABLE(slot=edge.slot_id, reason="empty"),
                    activation_id=downstream_act_id,
                    producer_yield_idx=current_yield_seq, ...)
```

**关键理解**：

- **命中 = 全量命中（subset）不是交集**——一条边的多字段必须同帧到齐才算这条 slot 到达。部分字段帧不发 ARRIVED。这是 deepseek group 0 误激活的根因修复点（§9.1-bis）。
- **input_* 与 wait_*/finish_* 统一全量命中**——不再区分"数据流边 subset / 回调边 intersection"。回调路径靠业务侧保证流式每帧带齐该组全部字段。
- **本帧不命中的信号被收窄（§4-alt.3.1）**：默认发即时 **UNREACHABLE(empty)**（老语义，含直连节点如 modality fanout 的 embed/vision、per-seq 分裂桶、单 yield）；**仅当「多 yield 且下游是累积桶」**才改发 PARTIAL（让累积桶"等下一帧"、不打死）。早期把 PARTIAL 扩到所有不命中边曾打乱框架，已收回。
- **SLOT_EOS 时机也分两种**：分裂桶 / 直连 / 单 yield **每帧 yield 完成立即发**（ARRIVED + 数据 + SLOT_EOS 共享当前 yield 的 activation_id；下游每帧桶各自收到自己的 EOS。**绝不允许"末帧才发一次 SLOT_EOS"**——multi-yield K 帧产生 K 个不同 activation_id 的下游桶，末帧 EOS 只能落到第 K-1 帧那个桶上，前面 K-1 个桶永远等不到 → hang）；**累积桶 + 多 yield 例外**——命中帧只发 ARRIVED，SLOT_EOS 延后到 generator 耗尽统一补发（多帧落**同一个**桶，必须等齐所有满足帧再判 fire，§4-alt.3.1 "SLOT_EOS 延后"）。
- **PARTIAL / UNREACHABLE 也用同样的 activation_id**——路由到该次 yield 对应的下游桶

#### hunyuan modality fanout 完整时间轴

```
业务侧 preprocess.forward 直接 yield(零标注):
    yield {"text_tokens": ...}      # 第 0 次 yield
    yield {"image_pixels": ...}     # 第 1 次 yield
    yield {"text_tokens": ...}      # 第 2 次 yield

framework controller 自动给每次 yield 维护 activation_id / producer_yield_idx / seq_id。
注意：embed / vision 都是 **直连节点**（单前驱 preprocess，非累积桶）→ 没命中发**即时
UNREACHABLE**（不是 PARTIAL；PARTIAL 只服务"多 yield + 累积桶"，§4-alt.3.1）。
每帧命中即发 ARRIVED + 数据 + SLOT_EOS（分裂到各自 activation_id 的独立桶/激活）：

preprocess yield #0: producer_yield_idx=0, output_keys={"text_tokens"}
  → edge → embed:  src_output_keys={"text_tokens"} 命中
      → activation_id_embed_0 = compute_activation_id_for(..., yield_idx=0, ..., embed)
      → 发 ARRIVED + payload + SLOT_EOS (都用 activation_id_embed_0)
  → edge → vision: src_output_keys={"image_pixels"} 不命中（直连）
      → activation_id_vision_0 = compute_activation_id_for(..., yield_idx=0, ..., vision)
      → 发 UNREACHABLE(reason="empty") (用 activation_id_vision_0)

preprocess yield #1: producer_yield_idx=1, output_keys={"image_pixels"}
  → edge → embed:  不命中（直连）→ UNREACHABLE(empty)  (activation_id_embed_1)
  → edge → vision: 命中 → ARRIVED + SLOT_EOS  (activation_id_vision_1)

preprocess yield #2: producer_yield_idx=2, output_keys={"text_tokens"}
  → edge → embed:  命中 → ARRIVED + SLOT_EOS  (activation_id_embed_2)
  → edge → vision: 不命中（直连）→ UNREACHABLE(empty)  (activation_id_vision_2)

generator 耗尽:
  → embed / vision 的没命中帧都已逐帧即时 UNREACHABLE,无需耗尽补发
  → (若下游是累积桶而非直连,且该边全程只发过 PARTIAL,才在耗尽时补发 UNREACHABLE;
     命中过的累积桶边则补发延后的 SLOT_EOS——见 §4-alt.3.1 / 下方 deepseek 累积桶例)
```

**结果**：3 次 yield 产生 3 组独立的下游激活（每个 activation_id 一个）：

| producer_yield_idx | embed | vision |
| --- | --- | --- |
| 0 | ARRIVED + SLOT_EOS（embed forward 1 次）| PARTIAL（vision 本帧不激活，不建桶）|
| 1 | PARTIAL（embed 本帧不激活）| ARRIVED + SLOT_EOS |
| 2 | ARRIVED + SLOT_EOS | PARTIAL |

#### 下游汇聚点 merge_input 的处理

merge_input 收到 embed / vision 的 ARRIVED + SLOT_EOS / PARTIAL 后，按 **activation_id 路由到对应桶**（§4.1 规则 C：因为 merge_input 是汇聚点，所有路径用 preprocess 作为 diamond_root 算 activation_id；同 yield_idx 的两路 activation_id 相同 → 落同一桶）。**PARTIAL 不建桶、被忽略**——所以每帧只有"命中的那一路"会驱动 merge_input，**merge_input 每帧都会被激活一次**（用命中那一路的输入跑 forward）：

- preprocess yield #0：SLOT_via_embed 满足 → **merge_input 激活**（用 text_emb 那一路）；SLOT_via_vision 这帧只收到 PARTIAL，被忽略（既不算满足也不打死，桶里就当它不存在）
- preprocess yield #1：SLOT_via_vision 满足 → **merge_input 激活**（用 image_emb 那一路）；SLOT_via_embed 这帧只收到 PARTIAL，被忽略
- preprocess yield #2：SLOT_via_embed 满足 → **merge_input 激活**（用 text_emb 那一路）；SLOT_via_vision 这帧只收到 PARTIAL，被忽略

> 注意"被忽略"只针对那条没命中的 PARTIAL 信号，**不是说 merge_input 不激活**。每帧只要有一路命中（满足该帧所属 OR group），merge_input 就用那路输入激活一次 forward。这与"上游每次 yield 只激活两个下游中的一个"是对应的——下游 merge_input 在每帧仍然正常激活，只是输入来自当帧命中的那条路径。

**业务侧 graph 用多 OR group 表达"任一模态满足即可"**：

```python
extend_len = llm.merge_input(
    inputs_or=[
        [text_emb],     # group 0：纯 text 模式（仅需 SLOT_via_embed）
        [image_emb],    # group 1：纯 image 模式（仅需 SLOT_via_vision）
    ],
)
```

每次 yield 对应的 merge_input 在 group 0 / group 1 上各自有独立桶。**这里 embed / vision 是直连节点（单前驱），不命中发即时 UNREACHABLE**（PARTIAL 已收窄到"多 yield + 累积桶"，§4-alt.3.1）：

- yield #0：text 命中 → embed 激活 → group 0 桶满 → 触发；image 那路 preprocess→vision 不命中 → vision 收 UNREACHABLE → group 1（image via vision）桶创建后判 DEAD（§4.4.5 不影响兄弟 group 0）
- yield #1：image 命中 → group 1 触发；text 那路不命中 → group 0 桶 DEAD
- yield #2：text 命中 → group 0 触发；image 那路不命中 → group 1 桶 DEAD

> **为什么这里是 UNREACHABLE 而不是 PARTIAL**：PARTIAL 只服务"菱形 pre-sink 多 yield 进**累积桶**、靠多帧凑齐"的窄场景（`_is_accumulation_bucket_edge`）。modality fanout 里下游是**直连节点**（embed/vision 单前驱），不存在"多帧累积进同一桶、后帧救前帧"——每帧 modality 是独立请求单元，没命中即本帧终态，发 UNREACHABLE 让对应 group 桶 DEAD、兄弟 group 正常触发。早期把 PARTIAL 扩到这种直连边曾打乱框架，已收回。

**结果**：merge_input 在每帧分别用对应模态的输入触发一次 forward，等价于旧实现的"按 yield 字段动态激活下游"语义。

#### UNREACHABLE 跨节点传播（直连节点不命中即时发、并向下游传）

modality fanout 里 vision 是直连节点：某帧不命中 vision 这条边时，**上游直接发即时 UNREACHABLE**（不是 PARTIAL——PARTIAL 只发给累积桶，§4-alt.3.1）。vision 收到 UNREACHABLE 后本帧不激活 forward，而是把 UNREACHABLE 沿 ctrl_edges 往下游传，让更下游汇聚桶能收到 SLOT_via_vision 的结论而不 hang。

```python
# IO loop 收到 UNREACHABLE 给直连节点 vision 时
async def deliver_unreachable_to_direct_node(node, msg, reason):
    # vision 是直连节点,本次"激活"等价于"立即转发 UNREACHABLE 给所有下游"
    for downstream_edge in static_plan.ctrl_edges(node):
        downstream_act_id = compute_activation_id_for(
            upstream_msg=msg, downstream_node=downstream_edge.target,
            downstream_or_group=downstream_edge.or_group)
        send_to_downstream(downstream_edge,
            ctrl=UNREACHABLE(slot=downstream_edge.slot_id, reason="dead_propagate"),
            activation_id=downstream_act_id,
            producer_yield_idx=msg.producer_yield_idx,   # 透传上游 yield_idx
            seq_id=msg.seq_id,                            # SeqId 透传(直连节点不消费)
            first_seq=msg.first_seq,
            diamond_roots=msg.diamond_roots)              # diamond_roots 透传
```

> **PARTIAL 只发往累积桶**（§4-alt.3.1 收窄）：直连节点（含直连 SLB）**不再收 PARTIAL**——直连边的没命中帧发的是即时 UNREACHABLE，由上面这条路径传播。controller 里"直连收 PARTIAL"分支收窄后已不可达，保留为防御性 no-op（绝不在直连 SLB 上对 PARTIAL 做 `submit_group_dead`，那会误推进 seq）。

这样 merge_input 对应的桶（按 activation_id 索引）最终能收齐所有 slot 的状态（满足帧 ARRIVED，或上游结束后该边的 UNREACHABLE），按 §4.7 触发判据正确决策；中途的 PARTIAL 帧既不推进也不阻塞它。

#### 和旧实现的对应

| 旧实现 | slot 模型 |
| --- | --- |
| `DownstreamTarget.input_keys`（局部字段过滤） | `edge.src_output_keys <= output_keys` 全量命中判定 + dst_input_keys 字段过滤 |
| `diamond_partial_match=True` 的"局部匹配" | 静态 OR group 拆分 + 字段命中 dispatch |
| 不命中字段时不发数据（旧）| 不命中时**默认发 UNREACHABLE(empty)**（直连/分裂桶/单 yield，即时结论）；**仅"多 yield + 累积桶"边**发 PARTIAL（下游忽略，不打死），该累积桶边全程不命中时由 generator 耗尽补发 UNREACHABLE(empty) 收尾 |

> **这是旧实现行为不一致的地方——slot 模型把它显式化、规范化**：旧实现里"上游字段不全时是否给下游发"取决于多个分支的累积逻辑（M1~M4 + path_owner），新模型一律"命中发 ARRIVED（SLOT_EOS 同帧或延后，看是否累积桶），不命中默认发即时 UNREACHABLE(empty)、**仅累积桶+多 yield 发 PARTIAL（不打死下游、等后续帧）**；累积桶边全程不命中才耗尽补发 UNREACHABLE(empty)"，per frame 严格执行（§4-alt.3.1）。

### 9.1-bis 同帧不变量 与 全量命中（命中语义的权威定义）

> **核心约束**：一条 ctrl 边声明的 `src_output_keys`（= 该上游节点往该下游 (sink, OR group) 路径提供的全部字段）**必须由上游在同一帧 yield 里一次性产出**。命中判定用**全量命中（subset）**：`edge.src_output_keys ⊆ output_keys`，而非交集（intersection）`edge.src_output_keys ∩ output_keys ≠ ∅`。

**为什么必须 subset 不能 intersection（原设计 bug 修复点）**

原 §9.1 用交集命中（"边上任一字段被命中就发 ARRIVED"），在"同一上游节点给同一下游 OR group 提供多字段"的拓扑下会**误激活**。典型 deepseek：

```python
# example_deepseek.py
output_text, output_tokens, audio_tokens, step = llm.generate(
    inputs_or=[
        [prefix_len, recompute_len],                                      # group 0
        [prefix_len, extend_len, max_new_tokens, sampling_params, ...],   # group 1
    ],
    ...
)
```

- group 0 的 `{prefix_len, recompute_len}` 都来自上游 `prefix_matching`，是**同一条 slot/边**上的两个字段。
- 上游 `prefix_matching` 先 yield 一帧只含 `{prefix_len}`（汇总帧之一）。
- **交集命中**下：`{prefix_len, recompute_len} ∩ {prefix_len} = {prefix_len} ≠ ∅` → 误判命中 → 发 ARRIVED → group 0（直连节点）被误激活，带着残缺输入跑 forward。
- **全量命中**下：`{prefix_len, recompute_len} ⊆ {prefix_len}` 为 False → 不命中。`generate` group 0 这条边的下游不是"多 yield + 累积桶"（单 slot 来自 prefix_matching）→ 按收窄后的规则发**即时 UNREACHABLE(empty)**（group 0 不激活；若 group 0 整组 DEAD 不影响兄弟 group 1，§4.4.5）。框架走 group 1 / 等带齐 `{prefix_len, recompute_len}` 的后续帧（若该边后续命中则正常激活）。**关键是不被"只含 prefix_len 的残帧"误激活**——这是 subset（全量命中）替代交集的核心收益，与发 UNREACHABLE 还是 PARTIAL 无关。

**同帧不变量（业务侧契约）**

业务侧 forward 在为某条下游路径产出字段时，**必须把该路径声明的全部字段放在同一次 yield 的 dict 里**，不允许跨帧拆分（先 yield 一部分字段、后 yield 另一部分到同一下游 (sink, group)）。

- 这条契约让"全量命中"成立：同帧到齐 → subset 判定一次性通过。
- multi-yield 场景不受影响：每次 yield 产生不同 `producer_yield_idx` → 不同下游 activation_id → 分到**不同桶**，每个桶的该 slot 由对应那次 yield 的完整帧填充（§4.1 / §4.5）。所以"同帧"指"同一次 yield 内字段齐"，不是"整个激活只 yield 一次"。
- 违反症状：若业务跨帧拆字段，前一帧的部分字段会被 subset 判定挡为 UNREACHABLE → 该 slot 永远等不到 → 桶 hang 或走错 OR group。

**三类边统一全量命中**

`input_*`（数据流 OR group）、`wait_*` / `finish_*`（graph_call 回调路径）三类边**统一用全量命中**：

- 与老控制流 `wait_path ⊆ active_path`（声明的依赖路径全部到达才激活）的哲学一致——汇聚/激活必须等声明字段全到齐。
- graph_call 流式输出（如 `generate` 逐 token 推 `wait_outputs=[output_text, output_tokens, audio_tokens, step]`）由业务侧保证**每帧带齐该组全部字段**（值在变、字段恒在），所以全量命中不会挡掉流式帧。
- 这统一了原 §9.1 里"数据流边 subset / 回调边 intersection"的分裂语义（曾是为流式分帧临时放宽，现由业务侧同帧契约取代）。

**与桶判据的关系（§4.7）**

桶侧 `slot_satisfied` 的权威定义是**字段覆盖**（见 §4.7 修订）：slot 满足 ⇔ `slot ∈ slot_eos` 且该 slot 已收到的 payload 字段并集覆盖该 slot 声明的全部 `dst_fields`。在同帧不变量下，上游全量命中保证发出的 ARRIVED 一定带齐字段，因此桶侧字段覆盖判据与上游全量命中**双向一致**——任一侧都能挡住残缺帧，互为防线。

### 9.1-ter activate_by_count：按数量阈值触发（桶判据扩展）

> **设计目的**：让同一个汇聚节点按**运行期数量**决定"攒够几帧才触发一次 forward"。把老 control_flow 的 `ActivateByCountGate`（role 级独立累积桶）在 v2 桶模型上**原生重做为桶判据的一个扩展**——不新建并行累积桶，不引第二套 GC。

**真实场景**：HunyuanImage-3 文生图 / 图文生图（t2i / ti2i）用同一张图、同一个 `generate_image` 节点。难点是"等几个输入"是运行期才知道的：

- **cond image 数量动态**：t2i 0 张、ti2i N 张。`image_embeds` 由 `vision.encode` per-frame fan-out 一张一帧推上来，diffusion 要一次 batch 处理全部 N 张 → 必须"攒够 N 帧才触发"，N 由 `parse_request` 运行期算出的 `vit_count` 标量决定。
- **CFG 可选字段**：cfg=1 时 uncond 字段根本不会被推送；cfg=2 时才到。同一张图要同时支持 → uncond 字段阈值设 0（缺席不阻塞，到了就消费）。

**DSL**：

```python
diffusion.generate_image(
    inputs_or=[[full_text_ids, full_text_emb], [image_embeds], ...],
    activate_by_count={
        "full_text_ids":  1,          # 静态：每轮 1 个
        "full_text_uncond_ids": 0,    # 静态 0：可选，cfg=1 缺席不阻塞
        "image_embeds":   vit_count,  # 动态：阈值 = vit_count 运行期值（t2i=0 / ti2i=N）
    },
)
```

`activate_by_count: Dict[str, Placeholder | int]`：key 是触发字段名，value 是阈值。

#### 桶判据：数量判据取代默认判据

声明了阈值的字段对应的 slot 改用**数量判据**（`Bucket.slot_satisfied`，§4.7）：

- 阈值 **N ≥ 1**：`len(received_inputs[slot]) ≥ N` 即满足（per-frame fan-out 凑齐 N）。**不要求 `slot_eos`**——"攒够就走"，不等上游声明发完。
- 阈值 **0**：可选 slot，**立即满足**（无数据也放行，模态不需要时缺席不阻塞）。有数据则照常带进 fire（不丢弃）。
- **未声明阈值**的 slot：走默认判据（`slot_eos` + 字段覆盖，§9.1-bis）。

桶在每帧 ARRIVED 后尝试 fire（`BucketRegistry.on_arrived` 对含 count 阈值的桶调 `_maybe_fire`），因为数量判据不靠 EOS 推进。

#### 节点级单桶合并（abc-merge）+ 字段粒度闸门：跨-OR-group AND

> **核心**：声明了 `activate_by_count` 的节点 = **abc-merge 节点**。它的所有 inputs OR-group 在桶层归一到**一个**节点级合成桶（`or_group = ABC_MERGE_GROUP = "__abc__"`，`StaticPlan.is_abc_merge_node` / `slots(node, "__abc__")` 并所有真实组的 slot）。语义：**跨 OR-group 是 AND**（所有 activate_by_count trigger 字段都到齐才 fire 一次），取代 §4.4.4 默认的"跨 group 是 OR"。这是对老 control_flow"整节点一个累积桶"语义的还原。

**fire / 判死必须按"字段（activate_by_count trigger field）粒度"判，不能按上游 src 粒度判。** 这是踩过的坑：

- **缺陷**：`can_fire` 早期实现按**上游 src 粒度**聚合（`_src_status`：同一 src 任一 slot satisfied → 整个 src 判 `satisfied`）。当**同一个上游 src 喂多个不同 OR-group** 时（真机 `graph_generate.py`：`parse_request` 同时喂 group0 的 `full_text_ids` 与 group4 的 `diffusion_params`/`input_extra_infos`），src 因 group0 满足即被判 satisfied，桶在 `diffusion_params`（最后一帧才发）到达前就 fire——跨-group AND 被吞。真机表现：`generate_image` 提前 fire，diffusion 拿默认 `steps=50 / seed=0`、CFG uncond 丢失。
- **修复**：abc-merge 桶的 `can_fire` 走 `Bucket._field_status()`——**逐 trigger 字段**统计"能提供该字段的所有 slot（按 `slot_required_fields` 反查）上累计的到货帧数"，与阈值比：
  - 每个阈值 ≥ 1 的字段都 `satisfied`（count ≥ 阈值）才放行；
  - 阈值 0 字段可选、不卡门；动态阈值未解析视为 `pending`（阻塞）。
  - 这样天然同时满足：**组内 AND**（`[full_text_ids, full_text_emb]` 两字段都要）、**组内 OR**（`full_text_emb` 可来自上游多个 OR-group 任一，字段并集吃下）、**组间 AND**（各 required 字段独立判）。
- **判死按字段粒度，且只对硬不可达（ERROR / CANCEL）生效**（`on_unreachable` 的 abc 分支）：
  - **软不可达（EMPTY / DEAD_PROPAGATE）一律不判死**——只记录后 `maybe_fire` 继续。abc-merge 桶把上游**所有激活**归一到单桶（`ABC_MERGE_GROUP`），同一条 slot 会**先后**收到不同激活的信号：`generate` 的 recompute / only_prefill 激活耗尽时补发软 UNREACHABLE，decode 激活晚 ~42s 才带真数据 ARRIVED。软不可达语义是"该激活空手而归"，不代表字段彻底没了 → 留给晚到数据走 `on_arrived` 撤销 unreachable 自愈。
    - **踩过的坑（bcd5bc1 修复的原始场景）**：旧拓扑 `prefill_prefix_len` 只有**一条** critical provider slot。若软不可达也判死，`only_prefill` 激活补发的软 UNREACHABLE 会让该字段"所有 provider 全 unreachable"立刻成立 → `_mark_dead` + tombstone → 晚到的 decode 帧被 `_get_or_create` 因 tombstone 丢弃 → `generate_image` 永不 fire（"CoT 出文不生图"）。**字段粒度判死单独不足以防住此坑——必须叠加"软不可达不判死"**，否则单 provider slot 字段一触即死。
  - **硬不可达（ERROR / CANCEL）才按字段粒度判死**：仅当某 **required（阈值 ≥ 1）字段的所有 provider slot 全部 unreachable**、再也凑不齐时整桶才 DEAD（reason 透传原 reason）；阈值 0 字段不可达**不**杀桶（t2i 无 cond image 时 `image_embeds`/`vae_latents` 的 UNREACHABLE 不应误杀 → 否则 `generate_image` 永不 fire）。
  - **为何不会因"软不可达不判死"而泄漏挂死**：软不可达字段在 `_field_status` 记为 `unreachable` → `can_fire` 返回 False（不 fire），但晚到 ARRIVED 会救活；真出错走硬不可达正常判死；节点 cancel 走 CANCEL 判死。两条终止路径都在。
- **critical_slots 对 abc-merge 剔除阈值 0 slot**（`StaticPlan.critical_slots` 对 `ABC_MERGE_GROUP` 并所有真实组的 critical 后减去静态阈值 0 的 slot）。

> **对比普通 join 桶**：未声明 activate_by_count 的普通汇聚桶仍走 §4.7 的 src 粒度判据（`_src_status`：所有 src 非 pending + ≥1 satisfied + 无 critical src unreachable）。abc-merge 与普通 join 两条判据通过 `Bucket.is_abc_merge` 分流，互不影响。

> **回归屏障**：
> - `runtime/test_bucket.py::TestAbcMergeFieldGate`（直接构造 generate_image 形态的桶，断言"同 src 喂多组时 fire 必须等齐第二组字段"——关掉字段粒度分支即失败）。
> - **软不可达不判死**（bcd5bc1 卡死防护）：`TestAbcMergeSoftUnreachableSurvives`（多 provider slot：软不可达不杀桶、晚到数据 fire；硬不可达才杀）、`TestAbcMergeRealAutoDitTopology`（按真实 `graph_auto_dit.py` 拓扑——`prefill_prefix_len` 来自 `llm.generate` 三 OR-group、三条 provider slot——复刻 recompute/only_prefill 软不可达 + decode 晚到序列）、`TestAbcMergeSingleSlotSoftUnreachableFix`（**单** provider slot：软不可达后晚到数据仍救活，证明防护不依赖多 provider；硬不可达仍判死）。关掉"软不可达不判死"分支时，单 slot 用例即复现 tombstone 丢数据。
> - e2e 形态见 `test_activate_by_count_same_src_multi_group_e2e.py`（注：单进程 harness 串行执行无法复现并发竞态，确定性屏障在单测）。原 `test_activate_by_count_cross_group_e2e.py` 给每组各自独立 src，src 粒度恰好等价字段粒度，**放过了**字段粒度 bug。


#### 静态 vs 动态阈值

| | 静态 | 动态 |
| --- | --- | --- |
| value 形态 | `int` 常量 | `Placeholder`（指向上游标量字段） |
| 阈值确定 | 解析期 | 运行期 |
| 解析期产物 | `slot_count_thresholds[slot] = N`（field→slot 映射，§4.9 反查 `edge.dst_field`） | `slot_dynamic_count[slot] = count_field_name`；DSL 值解析为 `Dependency(local_name=count_field)` |
| 运行期 | 无 | count 字段到达 → controller `count_decode_fn` 解码标量为 int → `Bucket.resolve_count_threshold(slot, N)` 写阈值 → 再 fire |
| 未解析时 | —— | 该 slot 视为**不满足**（阈值未知） |

**动态契约**：count 字段（如 `vit_count`）必须**同时出现在 `inputs_or` 里**，成为桶的一条 slot，桶才会等它到达。`count_decode_fn(field, value)` 由 `RoleImpl` 注入（用 `memory_manager.get_real_tensor` 解码 TensorMeta）；默认解码处理 plain int / 单元素 list / `.item()` 对象（测试路径用）。

> **abc-merge 的字段粒度平行物**：上表是**按 slot** 的阈值（`slot_count_thresholds` / `slot_dynamic_count`），普通 count 判据用。abc-merge 的字段粒度闸门另需**按字段**的阈值：`StaticPlan.field_count_thresholds(node)`（静态 int）/ `field_dynamic_count(node)`（trigger 字段 → count 字段名）——两者是 `activate_by_count` 原始声明的"静态 int / 动态 Dependency"两半，`slot_count_thresholds`/`slot_dynamic_count` 内部也复用它们（单一来源，避免重复解析）。运行期动态阈值到达后由 controller `_resolve_dynamic_count` 同时写 slot 级（`resolve_count_threshold`）与字段级（`Bucket.resolve_field_threshold(field, N)`）。

#### 解析期校验（fail-fast）

静态 `int` 阈值 **< 0** 在 `validate_static_plan` 报错（与老版本一致，防图定义写错被静默）。动态阈值的负数由 controller 容错夹 0（v2 无"消耗错误 head 防死循环"概念）。

#### 与老 ActivateByCountGate 的功能对齐

核心语义一致：静态/动态触发、阈值 0 可选、阈值 0 带数据全量转发、未声明 passthrough、session 隔离、桶回收。**有意识的差异**：

1. **不做"重复轮次"**（老 gate 的 pop N 残余留、再凑 N 再走一轮）。v2 桶 fire-once 后 tombstone；hunyuan 生图是一次性 batch（一图一帧累成 List，diffusion 一次处理全部），不需要重复轮次。
2. **隔离 / 回收靠桶天然机制**：老 gate 是 role 级独立桶按 `(session, gc_rid, interface)` 隔离 + 自带空闲 TTL；v2 桶按 `BucketId`（含 gc_rid）天然隔离，随 GC 生命周期 tombstone 回收，无独立 gate 桶要清。
3. **无 `id()` 去重**：老 gate 因 dep manager 会重推已消费对象需去重；v2 桶按 activation_id 路由，每帧一个 payload，无重推。

### 9.2 字段名映射

`input_name_map / output_name_map / wait_output_name_map / finish_flag_name_map` 在新实现中作为边的属性，IO loop 在投递前一次性 rename，节点业务侧看到的是已 rename 的字段名。

### 9.2.5 业务字段透传 `passthrough_keys`（§1.4 新分支能力）

DSL `_interface(passthrough_keys={...})` 让框架在 forward 输出 dict 中自动注入 input 的对应字段——controller 在 `output_name_map` rename 之前执行注入：

```python
async def _run_forward_with_passthrough(node, input_params, ...):
    pk_spec = static_plan.passthrough_keys(node)   # 静态：{key: {"return_none_if_missing": bool}}
    async for output_frame in node.forward(input_params):
        # 注入 passthrough 字段
        for key, attrs in pk_spec.items():
            if key in input_params:
                if key in output_frame:
                    raise ValueError(f"passthrough key '{key}' conflict with forward output")
                output_frame[key] = input_params[key]
            elif attrs.get("return_none_if_missing", False):
                output_frame[key] = None
        # 此后才走 output_name_map rename + ctrl_edges 字段命中分发
        yield output_frame
```

注入后的字段与 forward 自己 yield 的字段同等待遇——按 §9.1 字段命中规则参与下游 ctrl_edges dispatch。

### 9.3 数据帧负载（与外部 transport 严格兼容）

> ⚠️ **本节是与外部模块（sglang fork、其他 worker 进程）的接口边界**，按 §0.3 的约束处理：
> 在 §13 第 1 个开放问题拍板"是否允许 schema 冷切换"之前，**所有新字段必须以"可选字段"形式加入**——不删除、不重命名、不改语义任何现有字段。

#### 现有字段（保持原样）

新模型发送的数据帧必须填这些字段，sglang fork 据此能正常解析：

| 字段 | 类型 | 现有语义 | 新模型用法 |
| --- | --- | --- | --- |
| `rid` | str | 请求自身唯一 ID | 保持，等于本次 forward 的 ActivityKey 路径 |
| `session_id` | str | 会话 ID | 保持 |
| `input_params` | Dict[str, List[TensorMeta]] | 上游送进来的输入字段 | 保持，等于 `DataFrame.payload` |
| `dependencies` | Dict[str, DependencyTargetInfo] | 旧实现的依赖链路（含 path 累积） | **保留为空 dict**（slot 模型不再用），仅作 sglang 兼容字段 |
| `router_callback_url` | str | graph_call 进度回调路径 | 保持 |
| `ipc_path` | str | 同机 IPC 快通道 | 保持 |
| `meta.user_meta` | dict | 业务侧自定义 meta | 保持 |
| `meta.meta` | dict | 框架级 meta（含 `graph_call` 嵌套信息） | 保持 |
| `parameters` | dict | 旧实现透传字段 | 保持为空 dict（新模型不再读 `_omni_flow_frame_idx`，业务零负担）|

#### 新增字段（命名空间 `_omni_flow_v2`）

```python
# 完整 schema（含所有 ctrl kind）
{
  "_omni_flow_v2": {
    # ─── 路由与身份（必填）─────────────────────────
    "gc_rid": str,                                  # 跨 GC 隔离
    "graph_id": str,                                # §1.4 多图：本帧属于哪张图（gid）
    "owner_node": str,                              # 下游接收节点 NodeKey
    "or_group": str,                                # 接收方 OR group（无则 "_default"）
    "activation_id": str,                           # 桶身份(§4.1 公式),进 BucketId 4 元组
    "from_node": str,                               # 发送方 NodeKey
    "slot_id": str,                                 # 静态命名 SLOT_xxx（对应静态 plan）
    "edge_kind": "DATA_FORWARD" | "GC_WAIT" | "GC_FINISH",

    # ─── 桶分桶 / 桶内排序辅助字段（必填）─────────
    "producer_yield_idx": int,                      # 上游对该 slot 的第几次 yield(§5.5)
                                                    # 同 slot 同激活内局部计数,从 0 开始
                                                    # 框架自动维护,业务侧不感知
                                                    # 用于:1) 算 activation_id  2) 桶内 payload 排序

    # ─── 分段保序标签(可选,框架自动维护)──────────
    "seq_id": Optional[Tuple[str, int]],            # (产生节点 key, 该节点下的序号)
                                                    # None 表示尚未进入任何分段
                                                    # 由 multi-yield / SLB 节点自动生成(§5.3)
                                                    # 仅 SLB 节点入站会消费此字段(§6.2)
    "first_seq": Optional[Tuple[str, int]],         # 产生节点在该 GC 内"第一次"产生的 seq_id
                                                    # 跨激活共享(§5.3 不变量)
                                                    # SLB 用此字段初始化 expected_next_seq(§6.2)
                                                    # 解决"网络乱序导致第一帧不是先到"的问题

    # ─── 菱形累积语义辅助字段(框架自动维护,§4.1 规则 C)─
    "diamond_roots": List[{                          # 沿路径继承的菱形源链(嵌套场景多个)
        "root_node": str,                            # 菱形源节点 key
        "root_activation_id": str,                   # 菱形源的 activation_id
        "root_producer_yield_idx": int,              # 菱形源产生本激活时的 yield idx
        "or_group_at_join": str,                     # 在哪个汇聚点 OR group 被使用
    }],
    # 计算 activation_id 给汇聚点 Z 时,从此列表挑出对应 Z.or_group 的 root,
    # 用 root_activation_id + root_producer_yield_idx 算 Z 的 activation_id(§4.1 规则 C)
    # 普通节点透传不动;菱形源节点产生新一项追加到列表;pre-sink 完全不动

    # ─── 控制信号（必填，区分三种）─────────────────
    "ctrl": {
      "kind": "ARRIVED" | "SLOT_EOS" | "UNREACHABLE",
      # 仅 UNREACHABLE 用：
      "reason": Optional[Literal["empty", "error", "cancel", "dead_propagate"]],
      "error_payload": Optional[Dict],              # reason=error 时含 {traceback: str, error_msg: str}
    }
  }
}
```

> **变更说明**（与旧 schema 对比）：
> - **删除**：`frame_id: List[Tuple[str, int]]` 字段——SeqId 机制取代（§5）
> - **新增**：`producer_yield_idx: int`（必填）——桶分桶 + 桶内排序用
> - **新增**：`seq_id: Optional[Tuple[str, int]]`（可选）——SLB 入站排队用
> - **新增**：`first_seq: Optional[Tuple[str, int]]`（可选）——SLB 用此字段初始化 expected_next_seq；与 seq_id 配对使用，跨激活共享
> - 业务侧契约**完全消失**：旧 schema 通过 `parameters._omni_flow_frame_idx` 读业务侧标注，新 schema 由框架自动管理四个字段

#### 三种 ctrl kind 的字段填充对照

| 字段 | ARRIVED | SLOT_EOS | UNREACHABLE |
| --- | --- | --- | --- |
| `gc_rid` / `graph_id` / `owner_node` / `or_group` / `activation_id` / `from_node` / `slot_id` / `edge_kind` | 必填 | 必填 | 必填 |
| `producer_yield_idx` | 必填 | 必填（与 ARRIVED 同帧的 idx）| 必填（异常时用入站 idx 或 0）|
| `seq_id` | 必填（含 None）| 必填（含 None）| 必填（含 None）|
| `first_seq` | 必填（含 None；与 seq_id 同源产生时配对）| 必填（含 None；同上）| 必填（含 None；同上）|
| 现有 `input_params` | **携带数据** | **空 dict** | **空 dict** |
| `ctrl.kind` | "ARRIVED" | "SLOT_EOS" | "UNREACHABLE" |
| `ctrl.reason` | None | None | 必填（4 选 1）|
| `ctrl.error_payload` | None | None | reason="error" 时必填 |

> 另有第 4 种 `ctrl.kind="PARTIAL"`（`input_params` 空、无 reason）：**仅"多 yield + 累积桶"边**在本帧未全量命中、上游未结束时发，下游忽略（§4-alt.3.1）。未单列入上表是因为它不参与"ARRIVED/SLOT_EOS/UNREACHABLE 三件套"语义。

**每次 yield 命中目标 ctrl_edge → 发 ARRIVED**（数据 + 到达通知），随后 SLOT_EOS 视场景：
- 帧 1：`input_params 非空 + ctrl.kind=ARRIVED`（数据 + 到达通知）
- 帧 2：`input_params 空 + ctrl.kind=SLOT_EOS`（本次 yield 对该 slot 完结）——**分裂桶 / 直连 / 单 yield 同帧发；累积桶 + 多 yield 延后到耗尽发**

> **SLOT_EOS 两种时机（§4-alt.3.1）**：
> - **分裂桶 / 直连 / 单 yield** → **per-yield** 同帧发：multi-yield K 帧产生 K 个不同 activation_id 的**独立**下游桶，每桶都需要自己的 SLOT_EOS，绝不能"末帧才发一次"（末帧 EOS 只落第 K-1 桶，前 K-1 桶 hang）。
> - **累积桶 + 多 yield** → 延后到 generator 耗尽统一补发：K 帧落**同一个**桶累积，per-frame EOS 会让桶在第一个命中帧就 fire 丢后续帧（早 fire race）。必须等齐所有帧再判 fire。

**不命中**：默认发即时 UNREACHABLE(empty)（直连 / 分裂桶 / 单 yield）；**仅"多 yield + 累积桶"边**改发 PARTIAL（`input_params 空 + ctrl.kind=PARTIAL`，无 reason，下游忽略、不打死、不算满足）。`ctrl.kind="PARTIAL"` 是 §9.3 schema 的合法取值，与 ARRIVED/SLOT_EOS/UNREACHABLE 并列。

**累积桶边收尾（generator 正常耗尽）**：命中过的边补发延后 SLOT_EOS（`_flush_deferred_eos`）→ 桶此刻判 fire；全程只 PARTIAL 没命中的边补发 `UNREACHABLE + reason="empty"`（`_send_eos_unreachable_for_unhit_edges`）→ 桶 DEAD（§4-alt.3.1 路径 0b / 1c）。

**0 yield / 异常 / cancel**：generator 直接结束未产出任何帧，或抛异常被取消 → 给所有 ctrl_edges 发 UNREACHABLE(producer_yield_idx=0, reason="empty"/"error"/"cancel"/"dead_propagate")。

#### 兼容性约定

- **新控制流发送**：`_omni_flow_v2` 必填；现有字段（`rid / dependencies / router_callback_url` 等）按原来填以兼容 sglang。
- **新控制流接收**：优先解析 `_omni_flow_v2`；若收到的是没有该字段的旧 schema 帧 → 按 §13 第 1 问题拍板决定是否兼容旧实现。
- **sglang fork 收到**：忽略 `_omni_flow_v2`，按现有字段处理——零改动。

### 9.4 SLOT_EOS / UNREACHABLE 帧示例

```python
# SLOT_EOS：B 第 2 次 yield 完成后立即发(同帧对应 ARRIVED 共享 activation_id),给 Z 发
{
  "rid": "B-act-uuid",
  "session_id": "s1",
  "input_params": {},                # 不带数据
  "dependencies": {},
  "router_callback_url": None,
  "_omni_flow_v2": {
    "gc_rid": "gc1",
    "graph_id": "main_graph",
    "owner_node": "llm.merge_input",
    "or_group": "input_0",
    "activation_id": "abc123def456",
    "from_node": "llm.branch_b",
    "slot_id": "SLOT_merge_input_input_0_via_branch_b",
    "edge_kind": "DATA_FORWARD",
    "producer_yield_idx": 2,                # B 对该 slot 的第 2 次 yield
    "seq_id": null,                          # B 不是 SLB,SeqId 透传(此例上游无 SLB,故为 null)
    "first_seq": null,                       # 同 seq_id,无分段点
    "ctrl": {"kind": "SLOT_EOS"}
  }
}

# PARTIAL：B(branch_b,多 yield) 某帧未带齐 Z(merge_input,累积桶) 这条边声明的字段
#          → 因 Z 是"多 yield + 累积桶"才发 PARTIAL(下游忽略,等后续帧;§4-alt.3.1)。
#          若 Z 是直连节点/分裂桶,这里应是即时 UNREACHABLE 而非 PARTIAL。
{
  "rid": "B-act-uuid",
  "session_id": "s1",
  "input_params": {},                # 不带数据
  "dependencies": {},
  "router_callback_url": None,
  "_omni_flow_v2": {
    "gc_rid": "gc1",
    "graph_id": "main_graph",
    "owner_node": "llm.merge_input",
    "or_group": "input_0",
    "activation_id": "abc123def456",
    "from_node": "llm.branch_b",
    "slot_id": "SLOT_merge_input_input_0_via_branch_b",
    "edge_kind": "DATA_FORWARD",
    "producer_yield_idx": 1,                # B 对该 slot 的第 1 次 yield(没带齐字段)
    "seq_id": null,
    "first_seq": null,
    "ctrl": {"kind": "PARTIAL"}             # 无 reason；下游 Z 收到忽略,不打死该桶
  }
}

# UNREACHABLE：B forward 抛异常
{
  ...
  "_omni_flow_v2": {
    "gc_rid": "gc1",
    "graph_id": "main_graph",
    "owner_node": "llm.merge_input",
    "or_group": "input_0",
    "activation_id": "abc123def456",
    "from_node": "llm.branch_b",
    "slot_id": "SLOT_merge_input_input_0_via_branch_b",
    "edge_kind": "DATA_FORWARD",
    "producer_yield_idx": 0,                # 异常时用入站 idx 或 0
    "seq_id": null,
    "first_seq": null,
    "ctrl": {
      "kind": "UNREACHABLE",
      "reason": "error",
      "error_payload": {
        "traceback": "Traceback (most recent call last):\n  ...",
        "error_msg": "RuntimeError: cuda out of memory"
      }
    }
  }
}

# ARRIVED + 数据：multi-yield 节点 preprocess 第 1 帧给 SLB 下游 generate 发
{
  "rid": "preprocess-frame1-uuid",
  "session_id": "s1",
  "input_params": {"text_tokens": [TensorMeta(...)]},
  "dependencies": {},
  "router_callback_url": "...",
  "_omni_flow_v2": {
    "gc_rid": "gc1",
    "graph_id": "main_graph",
    "owner_node": "llm.generate",
    "or_group": "input_0",
    "activation_id": "def456ghi789",
    "from_node": "llm.preprocess",
    "slot_id": "SLOT_generate_input_0_via_preprocess",
    "edge_kind": "DATA_FORWARD",
    "producer_yield_idx": 1,
    "seq_id": ["llm.preprocess", 1],         # multi-yield 节点 preprocess 自动打的 SeqId
    "first_seq": ["llm.preprocess", 0],      # GC 内 preprocess 第一次产生的 SeqId
                                             # 跨激活共享:即使 preprocess 后续多次激活,first_seq 不变
                                             # 下游 SLB 用此初始化 expected_next_seq
    "ctrl": {"kind": "ARRIVED"}
  }
}
```

---

## 10. 测试矩阵

新实现必须通过下列**全部**用例（包括既有的 6 个回归 graph 与新增）。每条用例须给出对应的 unit / integration test。

### 10.1 既有回归图（保留语义）

每个图标注涉及的核心机制——实现者按图查机制是否到位。

| 文件 | 验证点 | 涉及机制 |
| --- | --- | --- |
| `simple_llm.py` | 基本无菱形线性激活；source 单 yield；终端 finish | 直连节点全程不建桶 / ActivityTracker / GCQueue |
| `linear_chain_five.py` | 多跳线性传递；不产生菱形 | 全程直连节点（来一帧 forward 一次，无 BucketRegistry 操作）|
| `diamond_multi_indirect.py` | 多间接菱形；slot 数 = 直连 1 + 2 间接 = 3 | slot 集合判据 / critical_slot 判定 |
| `diamond_empty_return_b.py` | 空返回间接分支：B 零 yield → UNREACHABLE 给 D；D 数据不全应不激活；`graph_call` 仍能 finish | UNREACHABLE reason="empty" / critical_slot DEAD / system_finish 兜底 |
| `diamond_empty_return_deep_chain.py` | 同上但下游链更深，验证 UNREACHABLE 多层级联 | UNREACHABLE 递归传播（§4.4.3） |
| `diamond_nested_chain.py` | 串联嵌套：外层 sink = 内层 source；外层桶嵌内层桶 | slot 命名按直接前驱（§4.5）；嵌套消息流 |
| `diamond_nested_same_source.py` | 同源嵌套（全包含）：外层长路径覆盖内层；terminal pre-sink 过滤正确 | 同上 + 多间接路径 slot 计数 |
| `mutil_modal_loop.py` / `mutil_modal_loop_full.py` | 多 generate 互相调度；SLB 入站串行 + 多次 GC_WAIT 回调 | 多 OR group + multi-yield + SLB 排队 + GC_WAIT 多次回调 |

### 10.2 新增回归用例（必须新写）

> 旧版 §10.2 中所有依赖业务侧 `_omni_flow_frame_idx` 标注、SequentialChain 字典序保序、frame_id 列表的测试**整体删除**——新模型下这些机制不存在。新增用例覆盖 SeqId 机制 + SLB 排队 + activation_id 分桶。

#### A. 业务零负担守护（替代旧测试 14 / 17 / 19 / 20）

1. **业务零负担**：所有 §10.1 既有图，业务 forward **不写任何保序字段**（不写 `_omni_flow_frame_idx`、不读 `seq_id` / `producer_yield_idx`），全部跑通。守护新设计的核心承诺。
2. **菱形 pre-sink 多 yield 累积**：`A → {B (multi M), C (single)} → Z`，B 业务 forward 直接 `for k in range(M): yield {emb_b: ...}`，零标注。验证：
   - Z 桶按 activation_id 落同一桶（A 单激活产生的同 activation_id）
   - `received_inputs[SLOT_via_B]` 累积 M 个 payload，按 `producer_yield_idx` 自动排序后给 Z forward
   - Z 拿到 `emb_b: List[M]` 是有序的（不依赖业务标注）
3. **多帧 source 自动分桶**：`A (multi K) → Z`，A 业务 forward `for k in range(K): yield {a_out: ...}`，零标注。验证：
   - Z 创建 K 个独立桶（K 个不同 activation_id，源于 K 个不同 producer_yield_idx）
   - Z 激活 K 次
4. **同接口动态身份切换（hunyuan preprocess 文字 vs 图文）**：同一接口 A 在请求 1 yield 1 次（单帧模式）、请求 2 yield 3 次（多帧模式）。验证：
   - controller 运行时 yield 计数自动判定 multi-yield，无需任何静态/业务声明
   - 请求 1 走 single-yield 路径（SeqId 透传入站），请求 2 自动产生 SeqId
   - 两次请求都能正确 finish

#### B. activation_id 分桶（替代旧 frame_id 分桶）

5. **activation_id 4 元组唯一性**：构造 multi-yield K 帧场景，断言 registry 里有 K 个不同桶（不是 1 个）。验证 `producer_yield_idx` 进 sha256 公式后正确分桶。
6. **嵌套 activation_id 递归吸收**：A multi K 帧 → B multi M 帧 → Z，验证 Z 桶有 K×M 个不同 activation_id（任意嵌套层数自动支持）。
7. **跨请求隔离**：同一张图，请求 1 让 A yield 1 次、请求 2 yield 3 次、请求 3 yield 5 次。验证：
   - 桶按 `gc_rid` 隔离，不同请求互不串扰
   - 下游 lazy 创建的桶数 = 上游实际 yield 数（不预设上限）
   - 三次请求各自独立 finish

#### C. SLB 节点排队（新增核心场景）

8. **SLB 入站严格串行**：同 `(session_id, gc_rid, role.interface)` QueueKey 下 5 个请求几乎同时到达 SLB 节点，验证：
   - 任意时刻 in_flight 最多 1 个 forward 在跑
   - forward 严格按上游 seq_id 序串行执行
   - 无并发处理（用 `assert_max_concurrent(1)` 守护）
9. **SLB 计数器隔离**：跨 session / 跨 gc / 跨 interface 的请求各自独立计数。验证：
   - 不同 session 之间不阻塞
   - 不同 gc_rid 各自从 0 计数
   - QueueKey 元组任一字段不同即独立队列
10. **SLB 出站 seq 连续递增**：同 QueueKey 内 N 次 forward 调用，断言出站 seq_id 第二段是 0, 1, 2, ..., N-1（无跳号、无重复）。
11. **SLB 串联保序**：`SLB_A → 普通节点 X → SLB_B` 链路，验证：
    - SLB_A 出站打 seq_id = (SLB_A, 0/1/2/...)
    - 普通节点 X 透传 seq_id 不变（不生成、不消费）
    - SLB_B 入站按 seq_id 排队 → 同 session 内严格按 SLB_A 出站序处理
12. **multi-yield + SLB 链路**：multi-yield 节点 K 帧 → SLB → 下游，验证：
    - multi-yield 节点出站 seq_id = (node, k)
    - SLB 入站按 seq_id 第二段（即 k）排队
    - SLB 严格按 yield_idx 序串行处理 K 次

#### D. 不可达 / 错误 / 取消（保留旧用例语义）

13. **不可达组合**：菱形其中一条间接路径不可达 + 直连正常 → sink 正确不激活（critical_slot DEAD）
14. **不可达全空**：所有路径不可达 → sink 走 unreachable trigger 路径并向下传 UNREACHABLE
15. **OR group 兄弟隔离**（对应 §4.4.5）：节点 entry 的 `wait_outputs_or` 有 3 组，仅 group 0 路径不可达。验证：
    - group 0 桶 DEAD 但**不**向 group 1 / group 2 桶传 UNREACHABLE
    - group 1 / group 2 仍能正常等待数据并触发
    - graph_call 用 group 1 或 group 2 的输出 finish
16. **UNREACHABLE reason 透传**（对应 §4.4.6）：分别构造 4 种 reason 场景（empty / error / cancel / dead_propagate），验证：
    - 所有 reason 一路透传到 graph_call 出口
    - cancel 优先级最高（其他 reason 同时存在时 graph_call status=cancelled）
    - error reason 携带 error_payload 进入业务 error callback
    - empty / dead_propagate 走 system_finish 兜底而非 error 路径
17. **直连节点收到 UNREACHABLE 透传**（对应 §9.1 末尾）：构造 `A → B (直连) → Z` 链路，A 给 B 发 UNREACHABLE。验证：
    - B 不进入 forward
    - B 按 ctrl_edges 给 Z 发 UNREACHABLE(reason="dead_propagate") 透传 SeqId / activation_id
    - Z 桶正确收到不可达状态

#### E. 并发 / 嵌套 graph_call（保留旧语义）

18. **同 session 并发 N 个 graph_call**：N=2/4/10；验证按入口顺序完成、不死锁（直接覆盖 `test_concurrent_gc_deadlock`）
19. **嵌套 graph_call**：父 GC 内部再发起子 GC；父 ActivityTracker 等子 GC finish
20. **cancel 中途**：在桶 ready 前 cancel；在 forward 中 cancel；在多 yield 中途 cancel

#### F. 多图 / DSL 能力（§1.4）

21. **多图组装与 gid 路由**（对应 §1.4 多图）：构造 2 张 graph 文件（含 RoleRef 引用），driver 端组装 `Dict[gid, GraphParser]`。验证：
    - 启动期 `validate_graph_parsers` 校验通过
    - 运行期数据帧的 `_omni_flow_v2.graph_id` 字段正确填充
    - 跨图 graph_call 调用按 gid 路由到正确的 StaticPlan
22. **passthrough_keys 注入**（对应 §1.4 / §9.2.5）：构造 `_interface(passthrough_keys=...)` 节点。验证：
    - 业务 forward 不写 sampling_params / request_step → 框架自动从 input_params 注入到输出
    - input_params 缺 request_step 时仍以 None 注入；缺 sampling_params 时不注入
    - 业务 forward 输出已含同名 key → ValueError
23. **GlobalParameters.name 自动回填**（对应 §1.4）：构造 `history_info = GlobalParameters()`（不传 name）。验证 `history_info.name == "history_info"`

#### G. 字段命中 dispatch（§9.1）

24. **hunyuan modality fanout**（对应 §9.1）：构造 `preprocess (multi-yield) → {embed, vision} → merge_input` graph，preprocess 3 帧分别 yield text_tokens / image_pixels / text_tokens。embed/vision 是**直连节点**（单前驱），不命中发即时 UNREACHABLE（非 PARTIAL，§4-alt.3.1 收窄）。验证：
    - frame 0 时 embed 收到 ARRIVED + payload + SLOT_EOS（src_output_keys 命中），vision 收到 **UNREACHABLE(empty)**（不命中，直连即时发）
    - frame 1 时 vision 收到 ARRIVED + SLOT_EOS，embed 收到 **UNREACHABLE(empty)**
    - frame 2 时 embed 收到 ARRIVED + SLOT_EOS，vision 收到 **UNREACHABLE(empty)**
    - 没命中帧已逐帧即时 UNREACHABLE，generator 耗尽**不再补发**（直连边不进 partial_edges）
    - merge_input 在 3 个 frame 各自有独立桶（按 activation_id 隔离），每帧只有命中的那一路驱动它
    - **对照组（累积桶才发 PARTIAL）**：另构造 `preprocess(单yield) → branch(multi-yield, 部分帧带齐两字段) → merge(累积桶)`，验证 branch 没带齐的帧发 **PARTIAL**、带齐的帧发 ARRIVED、SLOT_EOS 延后到耗尽补发、桶累积全部满足帧后 fire 一次（见 `test_presink_accumulation.py`）
    - 业务侧 forward 的 yield 字段决定下游激活分布，**不命中字段时框架发即时 UNREACHABLE（直连下游）/ PARTIAL（累积桶下游）——见 §4-alt.3.1 收窄**
    - 实现见 `runtime/test_examples_e2e.py::TestHunyuanUndMultiYield.test_modality_fanout_multi_yield`

### 10.3 测试覆盖度与单测结构（防框架层 hang/bug）

> **本节是一等公民**：框架层 bug 一旦出现就是 hang 或静默错误，最难排查。重构每个模块**必须**有完备单测在合并前拦住框架 bug。下面按模块列出最低单测要求，**实施时必须达到这个覆盖度才允许合入主线**。

#### 10.3.1 静态分析层（`graph/static_plan.py` / `graph_parser.py`）

防的是 §1 风险类别"框架 bug——解析期 / 实现期出错"。单测**纯函数**测试，不依赖 runtime。

| 模块 | 单测必须覆盖 |
| --- | --- |
| `compute_slots` | 每个 §10.1 既有 graph + §10.2 新增 graph 都跑一遍，断言 slot 集合精确等于人工算出的集合 |
| `is_critical_slot` | 4 种场景：唯一字段提供者/有兄弟兜底/独立 OR group/多 slot 共享字段——预期关键性逐一断言 |
| `has_bucket(node, or_group)` | 每个节点 OR group 上是否有 ≥2 个直接前驱——预期布尔逐一断言 |
| `diamond_root_for(downstream_join, or_group)` | 每个汇聚点的"菱形源"反向 BFS 算定——预期源节点逐一断言（用于 §4.1 规则 C 算 activation_id） |
| `is_diamond_root_for(node, downstream_join)` | `diamond_root_for` 的反向索引——节点产生消息时按这个查"我对哪些下游汇聚点是 root" |
| `compute_activation_id_for` | 二分公式正确性（§4.1.2）：下游 has_bucket=True 走规则 C（用 diamond_root 字段算）；下游 has_bucket=False 走规则 A（吸收 producer_yield_idx）。每条边构造样例验证 |
| 桶 lazy 创建按 activation_id 隔离 | 同一 sink 不同 activation_id 的两条 ARRIVED 到达 → 创建两个独立桶；同 activation_id 的多帧累积到同桶 |
| 解析期 fail-fast 校验（§3.6） | 故意构造每条违规情况：未声明 role / 引用空字段 / OR group 字段无 slot 提供 / 循环依赖——逐一断言 raise 正确异常 |

**关键不变量测试**（属性测试 / property-based testing）：
- 任意合法 graph：`∀ OR group: 每个字段至少有 1 条 slot 提供`（防风险 2）
- 任意菱形：`diamond_root_for` 算出的 root 反向可达汇聚点的所有 OR group 直接前驱
- 任意桶：`required_inputs ∩ unreachable_inputs == ∅`（理论保证，但实测一遍）

#### 10.3.2 桶状态机（`runtime/bucket.py`）

防的是 §1 风险类别"框架 bug" + 桶生命周期错误。**纯单元测试，不起 IO loop**。

| 测试用例 | 覆盖点 |
| --- | --- |
| `test_bucket_can_fire_data_only` | required 非空，逐个 slot 填入，最后一个填入时 can_fire 才返回 True |
| `test_bucket_can_fire_with_slot_eos` | slot 填了一次但未 EOS → can_fire=False；EOS 到达 → True |
| `test_bucket_can_fire_with_unreachable_non_critical` | 非关键 slot 不可达 + 其他 slot 满足 → can_fire=True |
| `test_bucket_dead_on_critical_unreachable` | 关键 slot 不可达 → 桶立即 DEAD，propagate 被调用 |
| `test_bucket_idempotent_signal` | 同一 slot 重复 ARRIVED 不重复触发；同一 slot 先 received 后 unreachable 不影响（迟到 unreachable 静默丢弃） |
| `test_bucket_reorder_parked` | frame=2 先到 → parked；frame=0 到 → fire; frame=0 DONE → frame=1 fire ... |
| `test_bucket_reorder_eos_kills_future_frames` | EOS(last_frame=0) 到达后，frame=1 桶若已存在 → DEAD；未来不再创建 |
| `test_bucket_tombstone_blocks_recreate` | 桶 DONE 后 bucket_id 进 tombstone；同 ID 信号到达 → 静默丢弃，桶不重建 |
| `test_bucket_or_group_sibling_isolation`（§4-alt.3.5） | group 0 桶 DEAD → 不向 group 1 桶传 UNREACHABLE；group 1 仍能正常触发 |
| `test_bucket_unreachable_reason_propagation`（§4-alt.3.6） | 4 种 reason 各跑一遍，桶 DEAD 时下游收到的 reason 与上游一致；error reason 携带 error_payload 透传 |
| `TestAbcMergeFieldGate`（§9.1-ter，abc-merge 字段粒度闸门） | 同 src 喂多个 OR-group 时 fire 必须等齐每个 required 字段（关字段粒度即提前 fire）；阈值 0 字段缺席不卡门 / UNREACHABLE 不杀桶；required 字段 provider 全不可达 → 字段 unreachable；动态阈值未解析阻塞、解析为 0 可选 |
| `TestAbcMergeSoftUnreachableSurvives`（§9.1-ter，软不可达不判死） | 多 provider slot：一条软不可达不杀桶；软不可达后晚到 decode 帧仍 fire；**硬**不可达全候选才判死（CANCEL） |
| `TestAbcMergeRealAutoDitTopology`（§9.1-ter，真实拓扑回归） | 按 `graph_auto_dit.py` 实测拓扑（`prefill_prefix_len` ← `llm.generate` 三 OR-group / 三 provider slot）复刻 bcd5bc1 卡死序列：recompute+only_prefill 两条软 UNREACHABLE + decode 晚到 → 不判死、正常 fire |
| `TestAbcMergeSingleSlotSoftUnreachableFix`（§9.1-ter，单 provider 修复） | **单** critical provider slot：软 UNREACHABLE 不判死、晚到数据救活 fire（不依赖多 provider）；硬 UNREACHABLE（CANCEL）仍判死 |

**关键不变量测试**：
- INVARIANT 1~4（§4.3）：随机化 ARRIVED/UNREACHABLE 序列，断言每个时刻桶的状态满足 4 条不变量

#### 10.3.3 SLBController（`runtime/slb_controller.py`，§6 SLB 入站排队）

| 测试用例 | 覆盖点 |
| --- | --- |
| `test_slb_inbound_in_order` | seq 0,1,2 顺序到达且 first_seq=(node, 0) → 严格按 0,1,2 顺序 forward |
| `test_slb_inbound_out_of_order` | seq 2,0,1 乱序到达，first_seq=(node, 0) → 仍按 0,1,2 顺序 forward（验证 first_seq 钉死起点）|
| `test_slb_first_seq_initialization` | 第一个到达的消息 seq=5、first_seq=(node, 3) → expected_next_seq 初始化为 3，不是 5；后续 seq=3,4 到达后才推进 |
| `test_slb_strict_serial` | 5 个请求几乎同时到达 SLB → 任意时刻 in_flight 最多 1 个 forward 在跑（assert_max_concurrent(1)）|
| `test_slb_counter_isolation` | 跨 session / 跨 gc / 跨 interface QueueKey 各自独立计数；不同 QueueKey 间无阻塞 |
| `test_slb_outbound_seq_continuous` | 同 QueueKey 内 N 次 forward → 出站 seq_id 第二段是 0,1,2,...,N-1（无跳号、无重复），first_seq 跨激活共享同一值 |
| `test_slb_eos_skip_gap` | 上游 seq=0,1 到达后，3 永远不来，4,5 到达 + EOS → 跳号到 expected=4，正常处理后清理；不 hang |
| `test_slb_cross_activation_continuous` | 同 QueueKey 上游节点 2 次激活：激活 1 yield M1 帧、激活 2 yield M2 帧 → SLB 收到的 seq 在 [0, M1+M2) 内连续递增，first_seq 两次激活相同 |
| `test_slb_unreachable_propagates` | 上游中途 UNREACHABLE → SLB 跳过该 seq，后续 seq 仍能正常处理 |

#### 10.3.4 ActivityTracker（`runtime/activity.py`）

| 测试用例 | 覆盖点 |
| --- | --- |
| `test_activity_register_unregister_balance` | 注册 N 次 → 未注销前 in_flight 非空；注销完成后 in_flight 空 → system_finish 触发 |
| `test_activity_unregister_idempotent` | 同一 ActivityKey 注销两次不报错（防重复 unregister 导致负数） |
| `test_activity_tombstone_late_register` | graph_call 已 finish，迟到的 register 调用被静默拒绝 |
| `test_activity_cancel_sweeps_inflight` | cancel(gc_rid) → 该 gc_rid 名下所有 in_flight 强制 unregister |

#### 10.3.5 集成测试（covers §10.1 + §10.2）

每个 graph 都需要：

1. **Happy path**：所有节点正常 yield，graph_call finish_normal。
2. **Error path**：故意让某节点 forward 抛异常，graph_call finish=error 且 error_payload 透传到位。
3. **Empty path**：故意让某节点 0 yield，根据是否关键 slot 决定 graph_call finish=cancelled / finish_empty / finish_normal（视拓扑而定）。
4. **Cancel path**：在 forward 中途 cancel，所有桶 DEAD，graph_call finish=cancelled。
5. **重复跑 N 次**：跑 100 次连续请求，断言无内存泄漏（桶 / ActivityTracker / tombstone_keys 都清空）、无残留 in_flight。
6. **直连节点不建桶断言**（针对 `linear_chain_five.py` 等纯线性图）：跑完一次请求后断言 `BucketRegistry.live_buckets` / `tombstone_keys` 全程为空——线性链上节点全部走 §8.5 的直连节点路径，不触发任何 BucketRegistry 操作。这条测试同时覆盖菱形图：所有 `is_join=False` 的节点（含菱形 pre-sink）都不应建桶，只有 `is_join=True` 的汇聚点才建桶，按 §3.3 `has_bucket = is_join` 判据为准。

#### 10.3.6 并发与竞态测试（防风险 7）

| 测试用例 | 覆盖点 |
| --- | --- |
| `test_concurrent_or_group_race` | 故意构造两个 OR group 几乎同时 ready，验证只有一个 fire，另一个 cancel，无孤儿桶 |
| `test_concurrent_arrive_unreachable_race` | 同一 slot 同时收到 ARRIVED 和 UNREACHABLE（不同源）：以先到的为准，迟到的静默丢弃 |
| `test_concurrent_n_gc_same_session` | N=10 个 GC 同 session 并发，全部按入口顺序完成；任意一个挂起其他不受影响（直接覆盖 `test_concurrent_gc_deadlock`） |
| `test_concurrent_cancel_during_fire` | 一个桶刚进入 FIRING 就被 cancel：要么 forward 跑完发 SLOT_EOS、要么收到 cancel 后发 UNREACHABLE，**不允许又发 SLOT_EOS 又发 UNREACHABLE**（防双发） |

#### 10.3.7 模拟 transport 不可靠（防风险 5、6）

模拟控制信号丢失，验证兜底机制：

| 测试用例 | 覆盖点 |
| --- | --- |
| `test_transport_drop_eos` | 模拟 EOS 信号丢失，验证 ActivityTracker 心跳超时 / 状态轮询兜底（实施时若没有重试机制，本测试预期失败 → 提醒补防御） |
| `test_transport_drop_unreachable` | 同上，UNREACHABLE 丢失场景 |
| `test_transport_drop_arrive` | ARRIVED 丢失，桶应靠超时兜底（若实施时未加超时，本测试用作"必须补"的提醒） |

> 本组测试可能需要等防御机制（超时/心跳）实现后才能通过——**测试先写，防御后补**，作为"必须有"清单的钩子。

#### 10.3.8 死锁与 hang 检测测试（防风险 1、4）

| 测试用例 | 覆盖点 |
| --- | --- |
| `test_forward_hang_detection` | 故意写一个 forward 内 `await never_set_event()`：ActivityTracker 心跳 N 秒未推进 → log warn + 可选 cancel |
| `test_seq_chain_head_hang_unblocks_pending` | head 桶卡死，超时机制触发后强制 DEAD → pending 接班 |
| `test_nested_gc_callback_lost` | 模拟子 GC callback 丢失场景，父 GC 通过状态轮询兜底（沿用 `_gc_cleaner_loop` 思路） |

#### 10.3.9 测试基础设施要求

落地实施时**必须**有：

1. **`MockTransport`**：模拟 IO loop，可控乱序 / 丢失 / 延迟，所有 §10.3.6 / §10.3.7 测试用它。
2. **`BucketRegistryProbe`**：单测可读 registry 全状态（live_buckets / tombstone_keys / in_flight），不依赖框架日志。
3. **`ScheduledClock`**：替代真实时钟，让超时测试 deterministic（不依赖真实 sleep）。
4. **CI 跑全套覆盖度**：本节所有单测每次 PR 必跑；属性测试至少跑 100 轮 random seed。

##### MockTransport 最小可运行示例（实现者参考起点）

```python
import asyncio
import random
from collections import deque
from typing import Callable, List, Optional

class MockTransport:
    """
    可控乱序 / 丢失 / 延迟的 transport,单测用。

    用法(§10.2 SLB 入站乱序保序测试):
        transport = MockTransport()
        # 模拟上游 SLB_A 按序发 seq_id=("SLB_A",0), ("SLB_A",1), ("SLB_A",2),
        # first_seq 都=("SLB_A",0)
        # 但乱序到达 SLB_B
        transport.send(target="SLB_B", payload={
            "seq_id": ("SLB_A", 0), "first_seq": ("SLB_A", 0), ...})
        transport.send(target="SLB_B", payload={
            "seq_id": ("SLB_A", 2), "first_seq": ("SLB_A", 0), ...})  # 早到
        transport.send(target="SLB_B", payload={
            "seq_id": ("SLB_A", 1), "first_seq": ("SLB_A", 0), ...})

        # 乱序回放
        transport.shuffle_pending()
        await transport.flush()

        # 断言 SLB_B 实际 forward 顺序——first_seq 钉死起点,严格按 seq_id 0,1,2
        probe = SLBControllerProbe(slb_b)
        assert probe.forward_order_for(QueueKey(...)) == [
            ("SLB_A", 0), ("SLB_A", 1), ("SLB_A", 2),
        ]
    """

    def __init__(self):
        self.pending: deque = deque()              # 待 deliver 的 (target, payload) 队列
        self.delivered: List = []                  # 已 deliver 的历史（断言用）
        self.dropped: List = []                    # 故意丢失的消息（模拟网络丢包）
        self.deliver_handler: Optional[Callable] = None  # 接收方 IO loop 入口

    def bind_deliver(self, handler: Callable):
        """绑定接收侧 IO loop（runtime/transport.py::deliver_signal 等价物）"""
        self.deliver_handler = handler

    def send(self, target: str, payload: dict):
        """发送方调用——不立即触发，进 pending 队列"""
        self.pending.append((target, payload))

    def shuffle_pending(self, seed: int = 42):
        """按 seed 打乱 pending 顺序，模拟网络乱序"""
        items = list(self.pending)
        rng = random.Random(seed)
        rng.shuffle(items)
        self.pending = deque(items)

    def drop_one(self, predicate: Callable[[dict], bool]):
        """故意丢一条匹配 predicate 的消息（模拟网络丢包）"""
        new_pending = deque()
        for item in self.pending:
            if predicate(item[1]):
                self.dropped.append(item)
                # 只丢第一条匹配的
                new_pending.extend(list(self.pending)[len(new_pending) + 1:])
                self.pending = new_pending
                return True
            new_pending.append(item)
        return False

    async def flush(self):
        """把 pending 全部 deliver 给接收方，模拟 IO loop drain"""
        while self.pending:
            target, payload = self.pending.popleft()
            self.delivered.append((target, payload))
            if self.deliver_handler:
                await self.deliver_handler(target, payload)
```

`BucketRegistryProbe` 同理——单测里直接读 `registry.live_buckets / tombstone_keys / in_flight` 字段并 assert。
`ScheduledClock` 用 `monotonic` 函数注入替代真实 `time.monotonic`，使心跳超时测试 deterministic。

#### 10.3.10 落地实施关键不变量

> 落地实现时**有 5 个不变量绝对不能违反**——任何一条违反都会导致 hang 或乱串。本节列出每条不变量的责任方、实施位置和必有的单测守护。
>
> **取消**：旧文档"不变量 1（业务侧写 `_omni_flow_frame_idx` 契约）"和"不变量 3（frame_id 非空显式保序）"在新设计下不存在——业务零负担 + SequentialChain 整体取消。

##### 不变量 1：SLOT_EOS / UNREACHABLE 必须带完整 BucketId 4 元组（含 producer_yield_idx）

**约束**：SLOT_EOS / UNREACHABLE 信号载荷的 `gc_rid` / `owner_node` / `or_group` / `activation_id` 字段必填，且 `producer_yield_idx` 与对应 ARRIVED 一致——保证下游路由到正确的桶。

**责任方**：控制流框架（`runtime/transport.py` + `runtime/controller.py`）。

**违反症状**：multi-yield 场景下 SLOT_EOS / UNREACHABLE 串桶——第 i 帧的 EOS 错填到第 j 帧的桶（j ≠ i），导致：
- 错误桶提前 fire（slot_eos 误填）
- 正确桶永久等不到 EOS → hang

**防线**：

| 防线 | 落地实现位置 | 实施动作 |
| --- | --- | --- |
| 信号载荷 | `runtime/transport.py` 数据帧 schema | SLOT_EOS / UNREACHABLE / ARRIVED 共用同一帧 schema，所有 BucketId 字段 + `producer_yield_idx` 必填 |
| 发送端 | `runtime/controller.py::_run_forward` | 每帧 yield 完成后立即按当前 yield_idx 算 activation_id 并发 SLOT_EOS（不能用"最后一帧"的 activation_id）|
| 路由端 | `runtime/bucket.py::registry.deliver_signal` | 路由必须用完整 BucketId 4 元组，**禁止"全局 SLOT_EOS 广播"这条偷懒路径** |
| 单测守护 | §10.3.2 必有 `test_slot_eos_routes_by_activation_id`：构造 multi-yield 2 帧场景，验证第 0 帧 EOS 只填 `activation_id_0` 桶，不影响 `activation_id_1` 桶 |

##### 不变量 2：SeqId 分段点正确性（multi-yield + SLB）

**约束**：SeqId 由 multi-yield 节点和 SLB 节点这两类分段点产生（§5.3）。**绝不允许**：

- 普通单 yield 非 SLB 节点生成 SeqId（必须透传）
- multi-yield 节点不生成 SeqId（必须给每帧打 (node_key, yield_idx)）
- SLB 节点入站不消费 SeqId 直接透传（必须按 SeqId 排队后丢弃，重新生成）

**责任方**：控制流框架（`runtime/controller.py` + `runtime/slb_controller.py`）。

**违反症状**：
- 普通节点误生成 SeqId → 下游 SLB 把无关消息当作"自己的 seq_id 序列"排队 → 死锁
- multi-yield 节点漏生成 SeqId → 下游 SLB 多帧消息无序，串行处理时业务序错乱
- SLB 不消费上游 SeqId 直接透传 → 串联 SLB 时下游 SLB 收到的是更上游 SLB 的 seq，业务序错乱

**防线**：

| 防线 | 落地实现位置 | 实施动作 |
| --- | --- | --- |
| controller 主循环 | `runtime/controller.py::_run_forward` | enumerate yield 计数；第 0 帧缓冲、第 1 帧到才确认 multi-yield 并追溯打 SeqId（详见 §5.3）|
| SLB 节点入站 | `runtime/slb_controller.py::slb_inbound` | 入站 SeqId 用于排队 → 拉到 head 后立即丢弃（不参与下游传递）|
| SLB 节点出站 | `runtime/slb_controller.py::_run_forward` | 出站 SeqId 必须用本节点 counters[key]++ 算出，**不允许复用入站值** |
| 单测守护 | §10.2 必有 SLB 串联保序测试 + multi-yield 自动判定测试 + 业务零负担守护 |

##### 不变量 3：SLB 入站排队严格串行

**约束**（§6.1 / §6.2）：同 `(session_id, gc_rid, role_interface_name)` QueueKey 内 SLB 节点必须严格串行——前一个 forward 跑完才拉下一个。**不允许并发处理同 QueueKey 内的多个请求**。

**责任方**：控制流框架（`runtime/slb_controller.py`）。

**违反症状**：业务侧 forward 依赖 KV cache / session 状态机的连续性，并发处理破坏状态一致性 → 推理结果错乱、KV cache 写入冲突。

**防线**：

| 防线 | 落地实现位置 | 实施动作 |
| --- | --- | --- |
| 队列结构 | `runtime/slb_controller.py::SLBController` | `in_flight: Dict[QueueKey, bool]` 守护——head 在跑时不拉新任务 |
| 拉取逻辑 | `runtime/slb_controller.py::_try_advance` | head DONE/DEAD 后才推进；finally 块保证异常时也重置 in_flight 状态 |
| 单测守护 | §10.2 SLB 入站串行测试：5 个请求并发到达 SLB，断言 forward 严格按上游 seq_id 序串行执行（同时刻最多 1 个 in flight）|

##### 不变量 4：字段命中 dispatch 必须 per-yield 发信号（命中 ARRIVED；不命中按下游形态发 UNREACHABLE 或 PARTIAL；且全量命中）

**约束**（§9.1 / §9.1-bis / §4-alt.3.1）：节点每帧 yield 完成后，对所有 `ctrl_edges` 必须**必发一份**信号——`src_output_keys` 被本帧**全量命中（subset）**的发 ARRIVED + payload（并记 `ever_arrived_edges`）；SLOT_EOS 分两种时机（分裂桶/直连/单 yield 同帧发，累积桶+多 yield 延后到耗尽补发）。不命中按下游形态分两支：**默认即时 UNREACHABLE(empty)**（直连/分裂桶/单 yield），**仅"多 yield + 累积桶"边改发 PARTIAL**（下游忽略，不打死）。generator 耗尽时，命中过的累积桶边补发延后 SLOT_EOS、全程只 PARTIAL 没命中的累积桶边补发 UNREACHABLE(reason="empty")。**四条铁律**：(1)**绝不允许"不命中就什么都不发"**——直连/分裂桶/单 yield 发即时 UNREACHABLE，累积桶发 PARTIAL，否则下游对应桶/SLB 的 seq 永远落不定，hang；(2)**累积桶不命中绝不发 UNREACHABLE 打死下游**——发 PARTIAL，UNREACHABLE 只在该累积桶边全程不命中、耗尽时才补发，否则"前置残帧把累积桶打死、最后一帧救不回来"；(3)**命中判定必须 subset 不是交集**——交集会让"只含部分字段的帧"误触发该 slot；(4)**累积桶 + 多 yield 的命中帧必须延后 SLOT_EOS 到耗尽**——同帧发会让桶在第一个命中帧就 fire 丢后续帧（早 fire race，§4-alt.3.1）。**PARTIAL 范围收窄**：早期把 PARTIAL 扩到所有不命中边（含直连）曾打乱框架，现严格限定"多 yield + 累积桶"。

**责任方**：控制流框架（`runtime/controller.py::_run_forward` → `_dispatch_to_ctrl_edge`）。

**违反症状**：
- 用交集命中（intersection）：deepseek `generate` group 0 `[prefix_len, recompute_len]` 在上游只 yield `{prefix_len}` 时被误激活，带残缺输入跑 forward。
- 不命中不发信号：hunyuan modality fanout 场景下 merge_input 桶 SLOT_via_vision 在某帧永远等不到 → graph_call hang。

**防线**：

| 防线 | 落地实现位置 | 实施动作 |
| --- | --- | --- |
| controller 主循环 | `runtime/controller.py::_dispatch_to_ctrl_edge` | 每次 yield 完成后**必须**遍历 `ctrl_edges` 全部分发——**全量命中（`src_fields ⊆ output_keys`）**发 ARRIVED+EOS 并记 `ever_arrived_edges`，否则发 **PARTIAL**（不打死下游）。generator 耗尽对未命中边补发 UNREACHABLE(empty)。input_* / wait_* / finish_* 统一全量命中。代码 review 时这是必查项。|
| 单测守护 | §10.2 deepseek 部分字段帧测试必跑：断言上游只 yield 部分字段时下游 group 不被激活（发 UNREACHABLE）；hunyuan modality fanout 测试断言每次 yield 每条 ctrl_edge 都收到信号（要么 ARRIVED 要么 UNREACHABLE）|
| UNREACHABLE 跨节点透传 | `runtime/controller.py::_propagate_unreachable_to_downstream` | 直连节点收到 UNREACHABLE 不进 forward，按 ctrl_edges 透传 |

##### 不变量 5：BucketId 4 元组完整匹配

**约束**：所有"消息到达 → 找到对应桶"的路径必须用完整 4 元组 `(gc_rid, owner_node, or_group, activation_id)` 路由（§4.1）。例外：cancel sweep 是唯一允许按 gc_rid 前缀批量匹配的路径。

**责任方**：控制流框架（`runtime/bucket.py` + `runtime/transport.py`）。

**违反症状**：
- 漏 `gc_rid` → 跨请求串桶
- 漏 `activation_id` → 同节点多次激活互相串、multi-yield 多帧落同桶
- 漏 `or_group` → 不同 OR group 桶被合并

**防线**：

| 防线 | 落地实现位置 | 实施动作 |
| --- | --- | --- |
| 类型约束 | `runtime/bucket.py` | 用 `BucketId(NamedTuple)` 强制 4 字段；`registry.live_buckets: Dict[BucketId, Bucket]` 不接受其他 key 类型 |
| 路由统一 | `runtime/transport.py::deliver_signal` | 进入 registry 前先构造 BucketId 4 元组，不允许 3 元组或字符串拼接 |
| cancel 例外 | `runtime/controller.py::cancel_graph_call` | 唯一允许按 `gc_rid` 前缀 sweep 的位置；必须显式注释说明原因 |
| 单测守护 | §10.3.6 必有 `test_bucket_id_4_tuple_uniqueness`：构造两个 producer_yield_idx 不同的 ARRIVED 信号（同 OR group 同 gc_rid 同 owner），断言 registry 里有 2 个桶（不是 1 个）|
| 日志可观测 | `runtime/bucket.py` | 桶 lazy 创建 / DONE / DEAD 时 log BucketId 完整字段 |

##### 不变量 6：seq 计数器 per gc_rid 单调递增、跨激活不重置

**约束**（§5.3）：multi-yield 节点的 `yield_counter` / SLB 节点的 `counters` 按 `gc_rid` 维护，**GC 生命周期内单调递增**，每次激活时**不**归零。

**责任方**：控制流框架（`runtime/controller.py` + `runtime/slb_controller.py`）。

**违反症状**：multi-yield 节点在 GC 内被多次激活时，激活 1 yield M1 帧 + 激活 2 yield M2 帧——如果 yield_counter 在每次激活归零，激活 2 的 seq_id 与激活 1 完全重叠，下游 SLB 入站排队时按 seq 索引会冲突 → 消息覆盖 / 错乱。

**防线**：

| 防线 | 落地实现位置 | 实施动作 |
| --- | --- | --- |
| 状态结构 | `runtime/controller.py::NodeController` | `yield_counter: Dict[gc_rid, int]` —— 按 gc_rid 隔离，每个 GC 内单调递增；不在 `_run_forward` 入口归零 |
| SLB 同理 | `runtime/slb_controller.py::SLBController` | `counters: Dict[QueueKey, int]` —— QueueKey 含 gc_rid，跨激活共享 |
| 单测守护 | §10.2 必有：同 GC 内同节点 2 次激活，断言两次激活产生的 seq_id 不重叠且全序连续 |

##### 不变量 7：first_seq 跨激活共享、GC 内不变

**约束**（§5.3 / §6.2）：multi-yield 节点 / SLB 节点在 GC 内**第一次**产生消息时记录 `first_seq`，后续所有消息（含跨激活）都带同一个 first_seq。下游 SLB 用此字段初始化 `expected_next_seq` 起点。

**责任方**：控制流框架（`runtime/controller.py` + `runtime/slb_controller.py`）。

**违反症状**：

- first_seq 每次激活重置 → 下游 SLB 看到第二个"first_seq" 时不知道该不该重新初始化 expected → 排队混乱
- first_seq 误填为消息自己的 seq_id（不是 GC 内第一次的）→ 下游 SLB 用错误 expected → 永远等不到的 seq → hang

**防线**：

| 防线 | 落地实现位置 | 实施动作 |
| --- | --- | --- |
| 状态结构 | `runtime/controller.py::NodeController` | `first_seq_per_gc: Dict[gc_rid, Tuple[NodeKey, int]]` —— 按 gc_rid 隔离，第一次产生时记录后不再变 |
| SLB 同理 | `runtime/slb_controller.py::SLBController` | `first_seqs: Dict[QueueKey, Tuple[NodeKey, int]]` —— 第一次出站时记录 |
| 入站初始化 | `runtime/slb_controller.py::slb_inbound` | 第一次见 QueueKey 时用消息上的 `first_seq` 初始化 `expected_next_seq[key]`；后续不再修改 |
| 单测守护 | §10.2 必有：1) 网络乱序场景下下游 SLB 仍按上游业务序处理（first_seq 钉死起点）；2) 跨激活 first_seq 一致测试（同 GC 内 2 次激活，断言两次产生的消息带相同 first_seq）|

##### 七个不变量的快速落地指引

| Phase | 必做 |
| --- | --- |
| Phase 1 拓扑分析重写 | 定义 `BucketId(NamedTuple)` 4 字段（gc_rid / owner_node / or_group / activation_id）——后续所有代码的基础 |
| Phase 2 桶状态机 + SLBController | BucketRegistry 严格按 BucketId 路由；SLOT_EOS 必须带 producer_yield_idx；实现 SLBController（含 first_seq 初始化 + EOS 跳号兜底）+ NodeController SeqId 自动管理（含跨激活计数器 + first_seq 跨激活共享）；写 `test_slot_eos_routes_by_activation_id` + `test_bucket_id_4_tuple_uniqueness` + SLB 入站串行测试 + 网络乱序下 first_seq 钉死起点测试 + 跨激活 seq/first_seq 测试 |
| Phase 3 嵌套 + 多 yield | 跑嵌套 + 多帧场景的端到端验证；验证 producer_yield_idx 桶内排序 |
| Phase 5 取消 + 错误路径 | 实现 ActivityTracker 心跳超时——hang 检测兜底观测 |

### 10.4 边界与压力

- 1000 次 GC 顺序串行：验证无内存泄漏（桶 / ActivityTracker 均按结束清理）。
- 100 sessions × 10 GC 并发：验证 session 隔离。
- random fault injection：随机让某节点 forward 抛异常，验证 error callback + ActivityTracker 一致性。

---

## 11. 重构产物结构（建议目录）

```
omni_flow/control_flow/
├── graph/
│   ├── graph_define.py          # DSL（保留，无需扩展 multi_yield / sequential_key 等字段，业务零负担）
│   ├── graph_parser.py          # 重写：负责 DSL → Graph(InterfaceNode/GraphCallNode/Edge) 的反射建图
│   │                            # 输出：纯静态拓扑结构，不含运行期判据
│   ├── static_plan.py           # 新增：消费 graph_parser 的输出，计算运行期所需静态判据：
│   │                            #   - StaticPlan.has_bucket(node, group) → §3.3
│   │                            #   - StaticPlan.slots(sink, group) → §4.2 / §4.9
│   │                            #   - StaticPlan.critical_slots(sink, group) → §4.4.4
│   │                            #   - StaticPlan.ctrl_edges(node) → §3.4 节点 yield 完后该向哪些桶发 ctrl
│   │                            #   - StaticPlan.is_diamond_presink_for(node, downstream_join) → §4.1
│   │                            #   - StaticPlan.is_slb(node) → §6 SessionLoadBalance 节点判定
│   │                            #   - StaticPlan.dst_input_keys / src_output_keys → §9.1 字段命中
│   │                            #   - StaticPlan.passthrough_keys(node) → §1.4 业务字段透传
│   │                            # graph_parser → static_plan 是单向依赖；static_plan 是 runtime 的唯一静态信息源
│   └── test_graph/              # 现有 6 个 + §10.2 新增
├── runtime/                     # 新目录，取代原 dependence/ + roles/role.py 一部分
│   ├── bucket.py                # Bucket / BucketState / BucketRegistry(BucketId 4 元组)
│   ├── slb_controller.py        # SLBController（§6 SLB 入站排队 + 出站 seq 计数器）
│   ├── activity.py              # ActivityTracker / system finish 监督器
│   ├── controller.py            # 每 GC 一个 controller(主循环 + multi-yield 自动判定 + SeqId / producer_yield_idx 自动维护)
│   ├── transport.py             # IO loop / 数据帧序列化（取代现有 ProgressCallbackSender 的部分职责）
│   └── testing/                 # 测试基础设施（§10.3.9 要求）
│       ├── mock_transport.py    # 可控乱序/丢失/延迟的 transport
│       ├── registry_probe.py    # 单测可读 registry 全状态
│       └── scheduled_clock.py   # deterministic 超时测试用
├── roles/
│   ├── role.py                  # 极度精简：只剩 worker loop + forward 调度 + http server 注册
│   ├── session_lock.py          # 保留
│   └── batching_strategy/       # 保留
├── discovery/                   # 完全保留
└── REFACTOR_PROMPT.md           # 本文档
```

> 与旧设计区别:
> - 删除 `runtime/sequential.py`(SequentialChain 整体取消)
> - 新增 `runtime/slb_controller.py`(SLB 是新模型唯一保序锚点)
> - controller.py 新职责:multi-yield 自动判定(yield 计数 + 第 0 帧缓冲) + SeqId / producer_yield_idx 自动维护

预期代码量级（指导值）：

- `runtime/` 总和 ≤ 3000 行（替换现 `role.py` 核心 + `dependence_manager.py` + `dep_contribution.py` + `pending_rid_tracker.py` + 部分 `graph_parser.py` 的运行期逻辑，合计当前 > 12000 行）。
- `graph/graph_parser.py` ≤ 2000 行（当前 120KB ~3500 行）。
- `roles/role.py` ≤ 1000 行（当前 184KB ~5000 行）。

---

## 12. 实施步骤（建议）

> 每一步都要保证 §10.1 的现有 6 个回归图能跑通。
>
> **每个 Phase 合入主线前必须**：
> 1. 写足该 Phase 涉及模块的 §10.3 单测，CI 全绿；
> 2. 该 Phase 引入的功能在 §10.2 / §10.4 集成测试中至少有 1 条新用例覆盖；
> 3. **任何缺测的 PR 不允许合入**——框架层 bug 一旦埋下，运行时就是 hang 或静默错误，事后排查代价 100x 以上。

### Phase 1：拓扑分析重写

1. 实现 `static_plan.py`：从现有 `Graph` 推出 `slots / critical_slots / ctrl_edges / has_bucket / is_diamond_presink_for / is_slb`，并和现有 `analyze_downstream` + `dep_contribution.collect_contribs` 输出做 diff，确保静态分类等价。
2. 增加新校验（§3.6）。
3. 写单元测试覆盖所有 §10.1 图的静态分类。
4. **定义 `BucketId(NamedTuple)` 4 字段**——后续所有代码的基础（§10.3.10 不变量 5）。

### Phase 2：Bucket + activation_id 公式 + SLBController

1. 实现 `bucket.py`：`Bucket / BucketState / BucketRegistry`，BucketId 4 元组路由，`received_inputs[slot]` 是 `List[FramePayload]`（含 producer_yield_idx 排序）。
2. 实现 `controller.py`：multi-yield 自动判定（第 0 帧缓冲 + 第 1 帧追溯打 SeqId）+ activation_id 公式（§4.1，含 pre-sink 穿透规则）+ producer_yield_idx 自动维护。
3. 实现 `slb_controller.py`：SLB 入站 priority queue + 严格串行 + 出站 seq 计数器。
4. 端到端在一个最简菱形 graph 上跑通，再跑 `diamond_multi_indirect.py`、`diamond_empty_return_b.py`。
5. **§10.3.10 不变量 1 / 2 / 4 / 5 单测必有**：`test_slot_eos_routes_by_activation_id` + SLB 入站串行测试 + 字段命中 dispatch（hunyuan modality fanout 测试）+ `test_bucket_id_4_tuple_uniqueness`——这四组测试合入主线前必跑。

### Phase 3：嵌套桶 + multi-yield 累积

1. 嵌套桶覆盖 `diamond_nested_chain.py`、`diamond_nested_same_source.py`。
2. multi-yield + SLB 链路覆盖 `mutil_modal_loop.py / _full.py`（替代旧 SequentialBucketChain 用例）。
3. 跑 §10.2 测试 A 组（业务零负担守护）+ B 组（activation_id 分桶）+ C 组（SLB 排队）——核心场景的端到端验证。
4. 验证 pre-sink activation_id 穿透：菱形 pre-sink M 次 yield 必须落同一汇聚桶，按 producer_yield_idx 排序后给 forward。

### Phase 4：ActivityTracker + GCQueue

1. 实现 `activity.py`，替换 `pending_rid_tracker.py`。
2. 实现 session-scoped GCQueue，跑 §10.2 D 组同 session N=2/4/10 GC 用例，杜绝 `test_concurrent_gc_deadlock`。
3. 嵌套 graph_call。

### Phase 5：取消 + 错误路径

1. cancel / interrupt 沿新模型重做。
2. forward 异常 → ActivityTracker 一致性。
3. error callback 用现有 `ProgressCallbackSender.send_error` 的逻辑搬过来（这部分语义可保留）。
4. **实现 ActivityTracker 心跳超时**——hang 检测兜底观测（默认 5 min；桶在飞超过阈值 log warn + dump BucketId 完整字段 + `required - received - unreachable` 差集）。

### Phase 6：清理旧实现

1. 删除 `dependence/dep_contribution.py` 中的 M1~M4 collect/apply。
2. 删除 `dependence_manager.py` 中 `expend_path_list / wait_path / active_path / accumulated_dependencies / seq_active_units / seq_wait_queue / seq_next_expected_prefix / register_seq_unit / register_seq_unit_or_wait / enqueue_seq_pending` 等所有被替换的字段。
3. `role.py` 中的 `_parse_and_send_one_request / _process_dependency_and_forward / _handle_graph_call_callback / graph_call` 改为薄壳，主流程下沉到 `runtime/controller.py`。

---

### Phase 完成判据（每 Phase 合入主线前必须满足）

| Phase | 完成判据（缺一不可） |
| --- | --- |
| Phase 1 | ① 静态分析 §10.3.1 单测 100% 绿；② §10.1 所有图的 slot 集合 / has_bucket / ctrl_edges / is_diamond_presink 输出与人工预期完全一致；③ `BucketId(NamedTuple)` 4 字段类型定义合入；④ §3.6 fail-fast 校验跑通 |
| Phase 2 | ① §10.3.2 桶状态机单测全绿；② SLBController 单测全绿（入站串行 / 计数器隔离 / 出站 seq 连续）；③ `simple_llm.py` + `linear_chain_five.py` + `diamond_multi_indirect.py` + `diamond_empty_return_b.py` 端到端 happy + error + empty + cancel 四条路径全绿；④ `test_slot_eos_routes_by_activation_id` + `test_bucket_id_4_tuple_uniqueness` + SLB 入站串行 + hunyuan modality fanout 必跑必绿 |
| Phase 3 | ① `diamond_nested_chain.py` + `diamond_nested_same_source.py` + `mutil_modal_loop*.py` 全绿；② §10.2 A/B/C 组测试全绿（业务零负担 / activation_id 分桶 / SLB 排队 / 菱形 pre-sink 穿透）；③ §10.3.4 ActivityTracker 单测全绿 |
| Phase 4 | ① `test_concurrent_gc_deadlock` 反向用例（同 session N=2/4/10 GC）全绿；② 嵌套 graph_call 测试全绿；③ session-scoped GCQueue 在异常退出时 finally 正确释放下个 GC |
| Phase 5 | ① §10.2 D 组（reason 透传 / cancel 中途）测试全绿；② ActivityTracker 心跳超时机制实现 + §10.3.8 单测全绿；③ §10.3.7 transport 不可靠测试至少跑通 transport drop arrived 场景 |
| Phase 6 | ① 现有所有 `dep_contribution / dependence_manager / pending_rid_tracker` 中被替换的字段全删；② §10.4 边界压力测试（1000 GC 顺序 / 100 sessions × 10 GC 并发）全绿；③ 业务侧 hunyuan / deepseek 现有 graph 文件不需改一行就能跑通；④ sglang fork 不需要同步改动就能正常通信 |

业务侧 hunyuan / deepseek 等现有 graph 文件**全程不允许改动**（控制流重构边界 §0）。任一 Phase 检测到需要改业务文件 → 立即停止合入，回到设计阶段重新讨论。

---

### 业务侧适配指引

新模型业务侧**零负担**——业务 forward 函数：

- 不需要在 yield dict 写 `_omni_flow_frame_idx`（旧契约整体取消）
- 不需要读消息上的 SeqId / producer_yield_idx / activation_id（这些都是框架内部字段）
- multi-yield 节点直接 `for k in range(M): yield {...}` 即可，框架运行时自动判定 multi-yield 并打标
- 菱形 pre-sink 节点直接 multi-yield，框架自动累积进下游汇聚桶并按业务序排序
- SessionLoadBalance 节点的入站排队 / 出站 seq 由框架自动维护，业务 forward 不感知

旧分支业务侧文件中所有 `_omni_flow_frame_idx` 标注**保留无害**——新模型框架忽略此字段（见 §9.3 兼容性约定）。建议业务侧逐步清理这些过时标注，但不强制。

---

## 13. 待用户确认的开放问题（请你校对时一并答复）

剩余待拍板：

1. **跨进程数据帧 schema 改动**（§9.3）会影响在线兼容（生产 sglang fork 也要同步改）。重构期是否允许冷切换（一次性全量替换）而非灰度？
2. **是否保留按 `graph_call_rid == ""` 表示顶层无嵌套调用**的语义？新模型里所有桶都按 `gc_rid` 索引，建议为顶层分配真实 root_gc_rid，去掉空字符串特例。
3. **hang 防御机制是否第一版就实现**（§10.3.7 / §10.3.8 的兜底测试期待）：
   - ActivityTracker 心跳超时（防业务 forward 卡死）
   - 关键控制信号（UNREACHABLE / SLOT_EOS）的 transport 重试 / 心跳兜底（防消息丢失）
   - 嵌套子 GC 状态轮询兜底（沿用现有 `_gc_cleaner_loop` 思路）
   倾向 Phase 5 一并实现（与"取消 + 错误路径"同期），但需要你拍板。
---

## 14. 总结（一段话）

新控制流 = "**Bucket 只存在于汇聚点（OR group 直接前驱 ≥2，§3.3 `has_bucket = is_join`）；直连节点（线性链 / 源节点 / 菱形 pre-sink）无桶，上游来一帧就 forward 一次，状态全在协程栈帧里。汇聚桶的每条到达路径在解析期被命名为静态 slot（edge_id）；桶 ID 是 4 元组 `(gc_rid, owner_node, or_group, activation_id)`。activation_id 按下游属性二分计算——下游是汇聚点（is_join）时按"该汇聚点的菱形源 diamond_root"算（§4.1 规则 C），所有汇向同一汇聚点的路径共享同一 activation_id 自然累积；下游是普通单前驱节点时按"上游 activation_id + producer_yield_idx"递推（规则 A），multi-yield K 帧分 K 桶。触发判据 2 道门——tombstone 未死 + required ⊆ received_satisfied ∪ unreachable。桶间不持有引用，嵌套关系通过 slot 静态命名 + ctrl 消息流表达。**业务 forward 完全无感**：业务不写也不读任何保序字段；framework 在 controller 层自动维护四个字段——activation_id（桶分桶用，4 元组桶 ID 内）、producer_yield_idx（桶内 payload 排序用，同 slot 同激活内局部计数）、diamond_roots（沿路径继承的菱形源状态，算 activation_id 用）、SeqId（SLB 入站排队用，分段保序标签）。**保序只在 SLB 节点**：SessionLoadBalance 节点维护 `(session, gc, interface)` 粒度的入站排队 + 严格串行 + 出站重打 SeqId 给下游；其他节点（含直连、汇聚）不参与排队。SequentialChain 概念整体取消。**每次 yield 完成立即发 ARRIVED + 数据（同帧共享 activation_id）**，SLOT_EOS 默认同帧发、但"多 yield + 累积桶"边推迟到 generator 耗尽补发（`_flush_deferred_eos`，让累积桶等齐所有帧再判 fire）；不命中字段时默认发即时 UNREACHABLE(empty)，**仅"多 yield + 累积桶"边改发 PARTIAL**（下游忽略、不打死；上游真正结束且该边全程不命中才在耗尽补发 UNREACHABLE(empty)）；累积桶 fire 入 SLB 队列时按"菱形 root 请求序"排队（§6.5-bis，不用 pre-sink 帧序）；0 yield / 异常 / cancel 给所有 ctrl_edges 发 UNREACHABLE 带 reason 透传。全局只有一个 ActivityTracker 跟踪在飞节点单元集合（对所有节点统一，含直连），集合空 → system_finish；session-scoped GCQueue 决定多 GC 何时让位。**"

所有现有的 `expend_path_list / wait_path / active_path / path_owner / claim_owner / accumulated_dependencies / expected_ctrl_count(ECC) / propagated_other_dep_keys / chunk_intermediate_sinks / pre-pass / M1~M4 contribute_path / seq_unit / pending_rid_set / pre_list / pending_data / active_senders / triggered_keys / seq_next_expected_frame / SequentialChain / 业务 _omni_flow_frame_idx 标注 / fast path 分流` 全部消失，语义合并到 **Slot + Bucket(4 元组) + activation_id + producer_yield_idx + SeqId + SLBController + ActivityTracker** 七件套。其中前 5 件由 framework 在 controller 层自动维护，业务侧零负担。

---

## 15. 已知未完成项（实现现状清单）

> 本节集中记录"spec 理想态已描述、但运行时实现尚未落地"的项，便于后续接手者快速定位。
> 这些**不是 bug**——均为 spec 明确标注的延期功能（Phase 3/5）。
> 当前缺失均已实测/分析确认良性（不 hang、不影响结果）。各项标注了代码位置与文档主体的对应延期说明。
> 末尾 §15.4 记录已清理的历史死代码（供翻 git 史时对照）。

### 15.1 心跳超时自动 cancel 闭环未接通（Phase 5 遗留）

涉及两处，**缺一不可、要做须一起做**：

- **诊断 API 未接 watcher**：`runtime/activity.py:220` 的 `find_stuck_activities(timeout_sec)`
  已实现（扫 `in_flight` 找超时项），但**无后台 watcher 周期性调它**，故仅是可手动调的诊断接口，
  未接成"防 hang 自动 cancel"。
- **`heartbeat()` 无调用点**：`runtime/activity.py:125` 的 `heartbeat()` 方法已实现（且有单测），
  但 `runtime/controller.py` 的 `_run_forward` 多 yield 循环里**没有 `activity_tracker.heartbeat(ak)`
  调用**——故 `last_progress_ts` 恒等于 `register_ts`，即便 watcher 接上了，超时判据也判不准。

**后续做法**：在 `_run_forward` 的 yield 循环里补 `activity_tracker.heartbeat(ak)`（每产出一帧刷一次进度），
并启动一个 `heartbeat_watcher` 后台协程周期调 `find_stuck_activities`。详见 §7.5 与文档主体 line 1807-1814 的延期说明。

### 15.2 `cancel_sibling_or_groups` 未接入运行时 fire 路径（已实测良性）

`runtime/bucket.py:815` 的 `BucketRegistry.cancel_sibling_or_groups` 已定义，但 `controller.py` 的 fire
路径**未调用它**（仅 `test_bucket.py` 单测调）。

- **后果**：某 OR group fire 后，同帧落败的兄弟 group 桶不会被即时 cancel，而是 `WAITING` 滞留到
  GC teardown 才随 `live_buckets` 清理。
- **为何良性**：滞留桶不持有 `ActivityKey`（不阻塞 `is_gc_idle`）、不 hang、不影响结果，且只持小标量
  元数据（`request_step / prefix_len / max_new_tokens` 等），大张量（embedding / KV）在 fire 的 forward
  路径里、不在此桶。
- **未接入原因**：现有实现仅按 `(owner, or_group)` 匹配、不区分 activation_id/帧，multi-yield 下会
  **跨帧误 cancel**（race-drop 另一帧的输出）；正确实现需按 `inbound_diamond_roots`（帧身份）scoped +
  处理"晚到的落败桶"，复杂度/风险显著大于收益。详见文档主体 line 807 的延期说明。

### 15.3 `validate_static_plan` 缺循环依赖静态检测（Phase 3 遗留）

`graph/static_plan.py:1101` 处为 `pass  # 留作 TODO，本 Phase 不做循环依赖完整检测`。

- **未实现**：图的循环依赖（自环 / 多节点成环）静态检测；嵌套菱形外层 sink 覆盖内层 sink 校验。
- **已实现的相邻校验**（对照，避免误读）：activate_by_count 静态阈值非负校验、trigger keys 必须等于
  inputs_or 字段集合校验——这两项**是有的**。
- 详见 §3.6 line 466 的"留待 Phase 3"说明。

### 15.4 旧 `SLBController` 已删除（历史死代码，2026-06 清理）

`runtime/slb_controller.py` 里早期设计的**消息级排队** `SLBController`（`on_inbound` + 单 seq 单
forward + EOS 跳号兜底）连同其 `_QueueState` / `RunForwardFn` 及单测 `test_slb_controller.py` **已删除**。

- **为何过时**：旧版按**消息粒度**排队（一个 seq = 一条要 forward 的消息），且推进逻辑是"跑完一条
  消息 expected += 1"。重构后 SLB 节点上**一帧 yield 会在多个 OR group 上各激活一次**，消息粒度表达
  不了"一个 seq 对应 N 个 group 的 N 次落定"——旧逻辑会在第一个 group 跑完就把 seq 推走、跳过其余
  group，顺序错乱。此外"等齐 input"重构后归 Bucket 管，与旧 SLBController 的判齐职责重叠。
- **权威实现**：`ActivationSLBController`（同文件）——按**激活粒度**排队（入站 `ActivationReadyEvent`
  已由 Bucket 判完齐），含 **group 落定机制**（N 个 group 全 fire/DEAD 落定才推进 expected_next_seq）
  + `seq_range`（菱形累积桶一次 fire 覆盖多 seq）。出站 `allocate_outbound_seq` 与旧版同语义，已原样保留。
- 详见 §6.5-bis line 1306。

---

## 附录 A：核心数据结构速查（落地实施时翻这里）

> 实现层所有关键类型和字段集中列出，方便写代码时快速对照。每条都标了在文档主体哪一节展开。

### A.1 标识类型

```python
# 节点身份（解析期生成，运行期不变）
NodeKey = str                              # 形式："role.interface" 如 "llm.merge_input"
SlotId = str                               # 静态 slot 名，按"sink + edge"算定（§4.2）

# 分段保序标签（消息上的可选字段，§5）
SeqId = Optional[Tuple[NodeKey, int]]      # (产生节点 key, 该节点下的序号)
                                           # None 表示尚未进入任何分段

# 桶身份（运行期 lazy 创建，4 元组唯一）
class BucketId(NamedTuple):                # §4.1 / §4.7
    gc_rid: str                            # 跨 GC 隔离
    owner_node: NodeKey                    # 哪个节点的桶
    or_group: str                          # 哪个 OR group（无 OR 时固定 "_default"）
    activation_id: str                     # 同一上游激活的同一次 yield 到同 sink 共享（§4.1 公式）

# 节点激活身份（用于 ActivityTracker）
class ActivityKey(NamedTuple):             # §7.1
    gc_rid: str
    owner_node: NodeKey
    activation_id: str
```

### A.2 桶（仅汇聚节点 has_bucket=True）

```python
@dataclass
class FramePayload:                                # 桶 received_inputs 列表元素
    data: Dict[str, "TensorMeta"]                  # 业务数据
    producer_yield_idx: int                        # 上游对该 slot 的第几次 yield(§5.5)
                                                   # 用于桶内排序

@dataclass
class Bucket:
    bucket_id: BucketId

    # 静态字段（lazy 创建时从 static_plan 拷贝）
    required_inputs: FrozenSet[SlotId]
    slot_required_fields: Dict[SlotId, FrozenSet[str]]  # 每条 slot 声明的字段集
                                                        # slot 满足判据用它做字段覆盖（§9.1-bis）
    critical_slots: FrozenSet[SlotId]              # §4.4.4 不可达直接 DEAD 的 slot

    # 动态字段（运行期填）
    received_inputs: Dict[SlotId, List[FramePayload]]  # 同 slot 可多次填(pre-sink 累积)
                                                       # forward 时按 producer_yield_idx 排序
    slot_eos: Set[SlotId]                          # 上游已 EOS 该 slot
                                                   # slot 满足 = slot∈slot_eos 且 received 字段
                                                   #   并集 ⊇ slot_required_fields[slot]（§4.7）
    unreachable_inputs: Set[SlotId]                # 上游报 UNREACHABLE 该 slot
    error_payloads: Dict[SlotId, dict]             # reason=error 时附带的 payload（§4.4.6）

    state: BucketState                             # WAITING / FIRING / DONE / DEAD
```

### A.3 SLBController（每 SLB 节点一个，§6）

```python
@dataclass
class SLBController:
    node_key: NodeKey
    queues:             Dict[QueueKey, Dict[int, Message]]    # 入站排队(按 seq 索引)
    expected_next_seq:  Dict[QueueKey, int]                   # 期望下一个处理的 seq
                                                              # 用消息上 first_seq 初始化(§6.2)
    counters:           Dict[QueueKey, int]                   # 出站 seq 计数器(跨激活共享)
    first_seqs:         Dict[QueueKey, Tuple[NodeKey, int]]   # 出站 first_seq(GC 内第一次记录)
    in_flight:          Dict[QueueKey, bool]                  # head 是否在跑
    upstream_eos:       Dict[QueueKey, bool]                  # 上游 EOS 标志(跳号兜底用)

QueueKey = Tuple[str, str, str]  # (session_id, gc_rid, role_interface_name)

# API(§6.2 / §6.3):
# async def slb_inbound(self, msg)            # 入站(按 first_seq 初始化 + 按 seq 索引入队)
# async def _try_advance(self, key)           # 拉 expected_next_seq 对应消息 forward
# async def _run_forward(self, msg)           # 出站 seq_id=(node, counters++);记录 first_seqs
# async def slb_handle_upstream_eos(self, msg)  # 上游 EOS/UNREACHABLE 触发跳号兜底
```

**NodeController 配套字段**（一般节点 controller，§5.3）：

```python
@dataclass
class NodeController:
    node_key:          NodeKey
    yield_counter:     Dict[gc_rid, int]                    # GC 内单调递增,跨激活不重置
    first_seq_per_gc:  Dict[gc_rid, Tuple[NodeKey, int]]    # GC 内第一次出站记录,跨激活共享
```

### A.4 BucketRegistry（每 GC 一个）

```python
@dataclass
class BucketRegistry:
    gc_rid: str
    live_buckets: Dict[BucketId, Bucket]           # 活跃桶
    tombstone_keys: Set[BucketId]                  # 已 DONE/DEAD 的 bucket_id（§4.6）

    # API
    def get_or_create_bucket(self, bucket_id: BucketId) -> Optional[Bucket]: ...
    async def maybe_fire(self, bucket: Bucket) -> None: ...
```

### A.5 ActivityTracker（全局唯一，§7）

```python
@dataclass
class ActivityInfo:
    activity_key: ActivityKey
    register_ts: float                             # 注册时间戳
    last_progress_ts: float                        # 心跳超时检测用（§10.3.10 不变量 1）

@dataclass
class ActivityTracker:
    in_flight: Dict[ActivityKey, ActivityInfo]     # 全局活跃节点单元
    by_gc: Dict[str, Set[ActivityKey]]             # gc_rid → 该 GC 的所有 activity（O(1) 查空）

    # API
    def register(self, key: ActivityKey) -> None: ...
    def unregister(self, key: ActivityKey) -> None: ...
    def is_gc_idle(self, gc_rid: str) -> bool: ...
    def gc_finished_event(self, gc_rid: str) -> asyncio.Event: ...  # GCQueue 等这个
```

### A.6 GCQueue（每 session 一个，§6.6）

```python
@dataclass
class GCEntry:
    gc_rid: str
    enter_event: asyncio.Event                     # 入场许可：set 后 await 解除阻塞

@dataclass
class GCQueue:
    session_id: str
    queue: deque[GCEntry]                          # 排队中的 GC（含 head）

@dataclass
class GCScheduler:                                 # 全局，管所有 session
    queues: Dict[str, GCQueue]                     # session_id → GCQueue
    activity_tracker: ActivityTracker

    # API
    async def admit(self, session_id: str, gc_rid: str) -> None:
        """graph_call 入口调用——若前面 GC 没完成则 await 阻塞"""
    def on_gc_finished(self, gc_rid: str) -> None:
        """ActivityTracker 检测到 GC idle 时回调"""
```

### A.7 数据帧 schema（详见 §9.3）

```python
@dataclass
class CtrlFrame:
    kind: Literal["ARRIVED", "SLOT_EOS", "UNREACHABLE"]
    from_node: NodeKey
    slot_id: SlotId
    reason: Optional[str] = None                   # UNREACHABLE 时:empty/error/cancel/dead_propagate
    error_payload: Optional[dict] = None           # reason=error 时

@dataclass
class DataFrame:
    target_node: NodeKey
    target_or_group: str
    bucket_id: BucketId                            # 接收方据此 4 元组路由
    payload: Dict[str, "TensorMeta"]
    producer_yield_idx: int                        # 上游对该 slot 的第几次 yield(§5.5)
    seq_id: SeqId                                  # 分段保序标签(§5),仅 SLB 节点入站消费
    ctrl: CtrlFrame
```

### A.8 静态产物（解析期 → 运行期）

```python
@dataclass
class StaticPlan:                                  # §3 + §4.9
    nodes: Dict[NodeKey, "NodeMeta"]
    edges: List["Edge"]

    # 每节点查询（签名与 static_plan.py 实际一致）
    def has_bucket(self, node: NodeKey, or_group: str) -> bool: ...     # §3.3
    def slots(self, node: NodeKey, or_group: str) -> Dict[SlotId, NodeKey]: ...  # §4.2 / §4.9（返回 slot→src 映射）
    def critical_slots(self, node: NodeKey, or_group: str) -> FrozenSet[SlotId]: ...  # §4.4.4
    def ctrl_edges(self, producer: NodeKey, producer_group: Optional[str] = None) -> List["CtrlEdge"]: ...  # §3.4
    def dst_input_keys(self, node: NodeKey, or_group: str) -> FrozenSet[str]: ...   # §9.1（按 node+group，非 edge）
    def src_output_keys(self, edge: "Edge") -> FrozenSet[str]: ...      # §9.1 字段命中 dispatch（按 edge）
    def passthrough_keys(self, node: NodeKey) -> Dict[str, dict]: ...   # §1.4 业务字段透传
```

#### 多图扩展（§1.4 多图）

每张 graph 文件 parse 出独立的 `StaticPlan`；driver 端组装为 `MultiGraphPlan`：

```python
@dataclass
class MultiGraphPlan:
    plans: Dict[str, StaticPlan]                   # gid → 该图的 StaticPlan
    name_to_gid: Dict[str, str]                    # graph_call name → gid（跨图唯一）
    role_launch_orders: Dict[str, int]             # 跨图合并（已校验一致）
    role_needs_kv_pool_barrier: Dict[str, bool]    # 跨图合并（已校验一致）

    # 跨图查询
    def parser_for(self, gid: str) -> StaticPlan: ...
    def lookup_by_node(self, role: str, interface: str) -> Optional[StaticPlan]:
        """跨图查找承载 role.interface / role.graph_call 的 plan。前提：interface 名跨图唯一。"""
```

**RoleRef / GlobalParametersRef 解析**：组装时按变量名 join，定义图的真实节点替换 ref 节点；ref 节点本身不进 BucketRegistry，但在 graph_call 路由时按 name 命中后正常激活。

**运行期 graph_id 路由**：`http_request.meta.meta["graph_call"]["graph_id"]` 字段在请求链路中流动，所有路由方法（analyze_downstream / classify_graph_call_keys / get_reachable_nodes_for_graph_call / check_sequence_depency）按 gid 调 `parser_for(gid)`。元数据查询（name_map / passthrough / loadbalance）按 `role.interface` 跨图唯一性，调 `lookup_by_node` 命中即可。

### A.9 一图理清"谁拥有谁"（组件作用域）

```
全局（进程级，跨 GC）：
  ActivityTracker             ── in_flight 总集合
  GCScheduler                 ── 跨 session 的 GC 排队总管
  MultiGraphPlan              ── 多图组装产物(含每 gid 的 StaticPlan + 跨图路由表)
                                 单图场景退化为只有 1 个 gid
  SLBController(per SLB 节点) ── SLB 节点的入站排队 + 出站 seq 计数器(§6)
                                 跨 GC 共享(QueueKey 内含 gc_rid 实现 GC 隔离)

每 graph（gid 维度，进程级不变）：
  StaticPlan                  ── 单张图的解析产物：节点、边、slot 集合、ctrl_edges

每 GC（GC 启动时创建，结束时销毁）：
  BucketRegistry              ── live_buckets / tombstone_keys
                                 (所有桶按 gc_rid 隔离;无 SequentialChain)
  meta["graph_id"]            ── 本 GC 属于哪个 gid，决定查哪个 StaticPlan

每 session（GCQueue 一项）：
  GCQueue                     ── 该 session 排队中的 GC 列表（跨 gid 共享同一 session）

每节点激活（forward 调度时创建，forward 结束时清理）：
  Bucket(汇聚节点) / 无对象(直连节点)  ── 汇聚节点 lazy 创建桶;直连节点状态在协程栈帧
  ActivityKey                 ── 注册到 ActivityTracker

并发控制：
  - 每 GC 单 actor(asyncio task)跑 controller 主循环(§8.1)
  - BucketRegistry 单线程(GC actor 内)访问，无锁
  - SLBController 内部用 asyncio.Lock 保护 queues / counters / in_flight
  - ActivityTracker / GCScheduler 跨 GC 共享，用 asyncio.Lock 保护小临界区
```

---

## 附录 B：端到端时间轴示例（实现者拼接所有机制的对照）

> 本附录用一个具体的简化菱形 graph 走一遍完整执行——每一步标明哪个组件做了什么。实现者可以按这个时间轴对照测试自己的实现是否每一步都正确。

### B.1 例子 graph（hunyuan-style 简化版）

```python
# graph 定义（简化）
entry = Role()
llm = Role()

text = Placeholder()

# llm.preprocess 单 yield 出 multi-modal 字段
to_b, direct_rid = llm.preprocess(inputs=[text])

# llm.branch_b multi-yield 3 帧（图像 patch 多帧场景）
emb_b = llm.branch_b(inputs=[to_b])

# llm.merge_input 是菱形汇聚点：等 direct_rid + emb_b 的所有 yield
extend_len = llm.merge_input(inputs_or=[[direct_rid, emb_b]])

# 终端：llm.generate 单 yield 出 finish
output, finish = llm.generate(inputs_or=[[extend_len]])

entry._graph_call(
    name="send_request",
    inputs=[text],
    wait_outputs=[output],
    finish_flags_or=[[finish]],
)
```

拓扑：

```
entry.send_request (graph_call)
        │
        ▼
   llm.preprocess (single yield, 出 to_b + direct_rid)
       / \
      /   \   ← 菱形 source = preprocess
     ▼     ▼
  llm.branch_b   direct
  (multi 3 帧)    │
     │            │
     ▼            ▼
  llm.merge_input (菱形 sink，is_join=True)
         │
         ▼
   llm.generate
         │
         ▼
  entry.send_request 收 wait_output / finish
```

### B.2 静态分析产物（解析期算定）

```python
static_plan = StaticPlan(
    nodes={...},
    edges=[...],
)

# 关键产物（运行时查询用）：

static_plan.has_bucket(node="llm.merge_input", or_group="input_0") == True   # is_join=True
static_plan.has_bucket(node="llm.branch_b", or_group="_default") == False    # 直连节点

static_plan.slots(sink="llm.merge_input", or_group="input_0") == {
    "SLOT_merge_input_input_0_via_branch_b",
    "SLOT_merge_input_input_0_via_preprocess_direct",
}

static_plan.critical_slots(sink="llm.merge_input", or_group="input_0") == {
    "SLOT_merge_input_input_0_via_branch_b",       # 提供 emb_b 字段，唯一来源
    "SLOT_merge_input_input_0_via_preprocess_direct",  # 提供 direct_rid 字段，唯一来源
}

static_plan.ctrl_edges(node="llm.preprocess") == [
    Edge(target="llm.branch_b", slot="SLOT_branch_b_via_preprocess", out_keys={"to_b"}),
    Edge(target="llm.merge_input", slot="SLOT_merge_input_..._via_preprocess_direct", out_keys={"direct_rid"}),
]

static_plan.ctrl_edges(node="llm.branch_b") == [
    Edge(target="llm.merge_input", slot="SLOT_merge_input_..._via_branch_b", out_keys={"emb_b"}),
]

static_plan.ctrl_edges(node="llm.merge_input") == [
    Edge(target="llm.generate", slot="SLOT_generate_..._via_merge_input", out_keys={"extend_len"}),
]
```

### B.3 运行时时间轴（业务侧调 `await graph_call(session="s1", text="...")`）

> 本节展示新模型 + 业务零负担下的完整执行流。注意：业务 forward 函数全程不读不写任何保序字段，所有 activation_id / producer_yield_idx / SeqId 由 controller 自动维护。

#### 阶段 0：graph_call 入口阻塞检查

```
t0:   业务侧 await graph_call(session_id="s1", gc_rid="gc_uuid_1", text="...")
      → graph_call_entry(session_id="s1", gc_rid="gc_uuid_1") 启动
t0.1: gc_scheduler.admit("s1", "gc_uuid_1")
        - queue["s1"] 为空 → 入队头 → enter_event.set() → 立即返回
t0.2: registry = BucketRegistry(gc_rid="gc_uuid_1") 创建
t0.3: activity_tracker.bind_gc("gc_uuid_1")
t0.4: graph_call 消费循环开始 idle 监测（is_gc_idle 轮询，§7.4；非独立 watcher 协程）
```

#### 阶段 1：entry 节点（graph_call 入口）—— source

```
t1:   entry.send_request 框架 fake 一次激活:
      activity_key_entry = ActivityKey("gc_uuid_1", "entry.send_request", "act_root")
      tracker.register(activity_key_entry)

      entry 单帧 source(无 _omni_flow_frame_idx 概念,framework 自动判定):
      controller 给下游 llm.preprocess 算 activation_id:
        activation_id_p = sha256(gc_rid + "act_root" + "entry.send_request"
                                 + producer_yield_idx=0 + or_group + "llm.preprocess")[:16]

      send_to llm.preprocess:
          DataFrame(
              bucket_id=BucketId("gc_uuid_1", "llm.preprocess", "_default", activation_id_p),
              payload={"text": [TensorMeta(...)]},
              producer_yield_idx=0,
              seq_id=None,                    # entry 不是 multi-yield 也不是 SLB
              ctrl=ARRIVED(slot="SLOT_preprocess_via_entry")
          )

      generator 耗尽(单 yield) → 发 SLOT_EOS(activation_id 同上, producer_yield_idx=0)
      tracker.unregister(activity_key_entry)
```

#### 阶段 2：llm.preprocess —— 直连节点（has_bucket=False）

```
t2:   IO loop 收到 ARRIVED 帧到 llm.preprocess
      direct node → 不进 BucketRegistry, 不排队, 直接 forward

t2.1: tracker.register(activity_key_p1)
      调 llm.preprocess.forward(text=...)

t2.2: forward yield 1 次 {"to_b": ..., "direct_rid": ...}
      controller 缓冲第 0 帧,等待第 1 帧...
      generator 耗尽 → 确认是单 yield → 第 0 帧用入站 seq_id 透传(seq_id=None)

      controller 按 ctrl_edges 给两个下游分别发(每个下游算独立 activation_id):

      给 llm.branch_b:
          activation_id_b = sha256(... + "llm.preprocess" + 0 + ... + "llm.branch_b")[:16]
          DataFrame(bucket_id=("gc1","llm.branch_b","_default",activation_id_b),
                    payload={"to_b":...}, producer_yield_idx=0, seq_id=None,
                    ctrl=ARRIVED(slot="SLOT_branch_b_via_preprocess"))
          + SLOT_EOS

      给 llm.merge_input:
          activation_id_m = sha256(... + "llm.preprocess" + 0 + "input_0" + "llm.merge_input")[:16]
          DataFrame(bucket_id=("gc1","llm.merge_input","input_0",activation_id_m),
                    payload={"direct_rid":...}, producer_yield_idx=0, seq_id=None,
                    ctrl=ARRIVED(slot="SLOT_..._via_preprocess_direct"))
          + SLOT_EOS

t2.3: tracker.unregister(activity_key_p1)
```

#### 阶段 3：llm.merge_input —— 汇聚节点（has_bucket=True）

```
t3:   IO loop 收到 ARRIVED 帧到 llm.merge_input
      bucket_id = ("gc1","llm.merge_input","input_0",activation_id_m)
      direct 进 BucketRegistry(无 SequentialChain 排队)

t3.1: registry.get_or_create_bucket(bucket_id) → 第一次创建:
        Bucket(
          required_inputs={SLOT_..._via_branch_b, SLOT_..._via_preprocess_direct},
          critical_slots={同上两个},
          received_inputs={SLOT_..._via_preprocess_direct: [
              FramePayload(data={"direct_rid": ...}, producer_yield_idx=0)
          ]},
          slot_eos={SLOT_..._via_preprocess_direct},  # preprocess SLOT_EOS 同帧到达
          state=WAITING,
        )

t3.2: can_fire 检查:
      received_satisfied = {SLOT_..._via_preprocess_direct} (含 EOS 且非空)
      required ⊄ received_satisfied (缺 SLOT_..._via_branch_b)
      → 不触发,等
```

#### 阶段 4：llm.branch_b —— 直连节点 + multi-yield（菱形 pre-sink，业务零标注）

> 关键:branch_b 是 (preprocess→merge_input) 菱形的 pre-sink。下游 merge_input 是汇聚点(has_bucket=True),所以给 merge_input 发的 activation_id 走 §4.1 规则 C(用 diamond_root=preprocess 算)——M 次 yield 自然落同一汇聚桶。

```
t4:   IO loop 收到 ARRIVED 帧到 llm.branch_b (来自 preprocess)
      direct node → 直接 forward
      tracker.register(activity_key_b1)
      调 llm.branch_b.forward(to_b=...)
      ← 业务 forward 内部就是 for k in range(M): yield {"emb_b": patch_k}
        零标注、零保序字段。

t4.1: forward yield #0 {"emb_b": patch_0}
      controller 缓冲(等看第 1 帧)

t4.2: forward yield #1 {"emb_b": patch_1}
      → 确认 multi-yield → 追溯给前两帧打 SeqId
        seq_id #0 = ("llm.branch_b", 0)  first_seq=("llm.branch_b", 0)
        seq_id #1 = ("llm.branch_b", 1)  first_seq=("llm.branch_b", 0)

      → 给下游 merge_input 发 **ARRIVED + 数据**（每帧命中立即发）。
        **SLOT_EOS 不在此同帧发**——branch_b → merge_input 是"多 yield + 累积桶"
        （多帧落同一 aid_M 桶），命中帧的 SLOT_EOS 推迟到 generator 耗尽统一补发
        （§4-alt.3.1 "SLOT_EOS 延后"）。否则第一个命中帧的 SLOT_EOS 会让桶在另一关键
        slot（preprocess 直连）已就位时立刻 fire、tombstone，丢掉后续 patch。

      → activation_id 按 §4.1 规则 C 算(下游是汇聚点):
        downstream_root = static_plan.diamond_root_for("llm.merge_input", "input_0")
                        = "llm.preprocess"  (静态算定)

        # branch_b 入站 diamond_roots 中应已含 preprocess 的条目(由 preprocess 节点写入)
        # branch_b 自己不动 diamond_roots,直接透传给下游
        root_state = next(e for e in msg.diamond_roots
                          if e.root_node == "llm.preprocess")
                   = DiamondRootEntry(root_node="llm.preprocess", root_activation_id=aid_pre,
                                      root_producer_yield_idx=0, or_group_at_join="input_0")  # preprocess 单 yield → idx=0

        aid_M = sha256(gc_rid + aid_pre + "llm.preprocess" + 0
                       + "input_0" + "llm.merge_input")[:16]

      → 关键:branch_b 第 0 次 yield 和第 1 次 yield 算出的 aid_M 完全相同
        (公式输入只看 root,不看 branch_b 自己的 producer_yield_idx)
        → 落同一 merge_input 桶 ✓

      → 同时直连 preprocess→merge_input 那条边(由 preprocess 自己发)算的 aid_M:
        aid_M_via_direct = sha256(...同 root 输入...) = aid_M ✓
        → 也落同一桶,自然汇聚

t4.3..4.M: 后续 yield 用同样的 aid_M 给 merge_input,
           但 producer_yield_idx 自增(0,1,2,...,M-1) 用于桶内排序
           merge_input 桶 received_inputs[SLOT_..._via_branch_b] 累积 M 个 FramePayload
           **命中帧只发 ARRIVED,不发 SLOT_EOS**(延后到耗尽,见 t4.M+1)

         ⚠️ 累积桶必须延后 SLOT_EOS——曾经"每帧同帧发 SLOT_EOS"会触发**早 fire race**：
            SLOT_EOS 让桶判该 slot 结束 → 立刻 _maybe_fire。一旦另一关键 slot(preprocess
            直连)已就位,桶就在**第一个** patch 帧 fire 并 tombstone,丢掉 patch_1..M-1。
            且丢几帧取决于"直连 slot 与 branch_b 帧谁先到桶"的 dispatch 顺序(不确定)。
            正确做法:命中帧只 ARRIVED 累积(保序靠 producer_yield_idx),SLOT_EOS 推迟到
            generator 耗尽统一补发 → 桶等齐所有 patch 才判 fire(§4-alt.3.1)。

t4.M+1: forward generator 耗尽 → controller 先 _flush_deferred_eos:
        对 branch_b 边补发延后的 SLOT_EOS(同 aid_M,用末帧 producer_yield_idx) →
        桶 slot_eos 此刻才含 SLOT_..._via_branch_b → 现在才判 fire(已累积齐 M 个 patch)。
        然后 controller 调 unregister。

        can_fire 检查:
          received_satisfied = {两个 slot 都 ∈ slot_eos AND 非空} ✓
          required ⊆ received_satisfied ✓
          → 触发

t4.last: tracker.unregister(activity_key_b1)
```

#### 阶段 5：merge_input fire

```
t5:   merge_input 桶进 FIRING:
      tracker.register(activity_key_M)

      collect_inputs:
          SLOT_..._via_branch_b 的 list 按 producer_yield_idx 排序 → [patch_0, ..., patch_M-1]
          SLOT_..._via_preprocess_direct 的 list → [direct_rid]

      调 llm.merge_input.forward(direct_rid=..., emb_b=[patch_0,...,patch_M-1])
      ← 业务 forward 拿到的 emb_b list 是有序的(按 producer_yield_idx),
        但业务侧不需要知道这个机制。

t5.1: forward yield 1 次 {"extend_len": ...}
      → 给 llm.generate 发 ARRIVED + SLOT_EOS

t5.2: 桶 DONE,从 live_buckets 删除 + tombstone_keys 加 bucket_id
      tracker.unregister(activity_key_M)
```

#### 阶段 6/7：llm.generate + graph_call 出口（无变化）

generate 直连节点 → forward → 给 entry.send_request 发 ARRIVED(wait_outputs slot)
+ ARRIVED(finish_flags slot) + SLOT_EOS
→ entry.send_request 桶满足 → 业务侧 graph_call 协程 yield 出 chunk
→ ActivityTracker.in_flight 全空 → wait_gc_idle 满足 → idle 监测注入兜底 finish（GraphCallResult(kind="finish", data={"__system_finish__": []})，§7.4）
→ graph_call_entry finally:
    gc_scheduler.on_gc_finished("s1", "gc_uuid_1")
    registry.cleanup()
    activity_tracker.cleanup_gc("gc_uuid_1")

### B.4 时间轴关键点对照表

| 阶段 | 关键现象 | 对应文档章节 |
| --- | --- | --- |
| t0 入场 | GCScheduler.admit 队头不阻塞 | §6.6 / §7 |
| t2 直连节点直接 forward | 无 SequentialChain 排队 | §8.5 |
| t3 桶 lazy 创建 | bucket_id 4 元组首次出现时创建 | §4.1 / §4.6 / §4.7 |
| t4 multi-yield 自动判定 | controller 缓冲第 0 帧到第 1 帧才追溯打 SeqId | §5.3 |
| t4 SLOT_EOS 时机 | 分裂桶/直连/单 yield 每帧同帧发；累积桶+多 yield 延后到 generator 耗尽补发（避免早 fire 丢帧） | §9.1 / §9.3 / §4-alt.3.1 |
| t4 菱形 pre-sink 累积 | 下游汇聚点 activation_id 走规则 C(用 diamond_root=preprocess 算)→ 多 yield 共享同一 activation_id 落同桶 | §4.1.2 / §4.1.3 |
| t5 桶内排序 | received_inputs[slot] 按 producer_yield_idx 排序 | §5.5 |
| t5.2 桶清理 | 从 live_buckets 删 + 加 tombstone | §4.6 |
| t7 system_finish | in_flight 空 → 自动注入 | §7.4 |
| t7.3 GC 退出 | 释放 GCQueue 让下个 GC 进 | §6.6 / §7 |

### B.5 多帧场景对照（preprocess multi-yield K 帧）

如果 preprocess 改成 multi-yield K 帧（hunyuan modality fanout 真实场景）：

- preprocess 第 k 次 yield 完成立即发"ARRIVED + 数据 + SLOT_EOS"三件套(同帧共享 activation_id)
  - controller 自动给消息打 producer_yield_idx=k + seq_id=("llm.preprocess", k) + first_seq=("llm.preprocess", 0)
  - preprocess 在 yield 第 k 帧时往 diamond_roots 追加一条 DiamondRootEntry(root_node="llm.preprocess", root_activation_id=aid_pre_k, root_producer_yield_idx=k, or_group_at_join=...)——因为 preprocess 是下游 merge_input 的 diamond_root
- 下游 branch_b 是直连节点(单前驱),按规则 A 算 activation_id:
  - aid_branch_k = sha256(... + aid_pre_k + "preprocess" + k + ... + "branch_b")
  - K 个不同 k → K 个不同 aid_branch_k → branch_b 被激活 K 次(controller 自动调度)
  - branch_b 内部多 yield M 次,diamond_roots 透传不动
- 下游 merge_input 是汇聚点,按规则 C 算 activation_id(用 diamond_root=preprocess):
  - aid_M_k = sha256(... + aid_pre_k + "preprocess" + k + ... + "merge_input")
  - K 个不同 k → K 个独立 aid_M_k → merge_input 桶按 k 分 K 个独立桶
  - 每桶累积来自 branch_b 路径的 M 个 payload(branch_b 多 yield 落同 k 的桶,因为 diamond_root 相同)+ preprocess 直连的 1 个 payload
- merge_input 激活 K 次

**业务侧 forward 全程零标注**——所有分桶 / 排序 / 路径管理由 framework 自动完成。

