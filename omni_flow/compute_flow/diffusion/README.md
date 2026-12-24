# OmniFlow Diffusion V2

`diffusion_v2` 是 OmniFlow 下一代 diffusion 运行时的设计与实现目录。
当前已有 typed contracts、生产 orchestrator、GlobalParameter paged-KV、resident SGLang
external-forward，以及 Hunyuan/BAGEL/Lance/Cosmos3/SmolVLA 和 MiniMax-H3 的真实模型接入。
V2 不依赖 SGLang/vLLM-Omni diffusion runtime；旧 `compute_flow/diffusion` 不再是这些 example 的
生产入口。

当前 resident external-forward 仍会间接启动 SGLang SRT `Engine`；不依赖其
diffusion runtime 不等于已实现 Engine 解耦。后续迁移按
[独立后端实施计划](../../../.agents/plans/business-runtime.md)
推进：generate 进程隔离、Rust 生命周期、后端自动并行切分、共享权重，以及多 batch
CUDA Graph 与 Cache-DiT 组合。计划中的未完成项不能视为现有生产能力。

## Data Flow 与 LLM 共用的边界

Diffusion 不另建分配器或发布回执队列。`SglangPagedKVPlanner` 使用共享
`SequenceIO.match_alloc_many_async` 批量准备 CFG/分支页表，使用
`SequenceIO.publish_async` 提交内容发布，并在 `release_request_async` 中通过
`SequenceIO.drain_async` 统一确认全部回执，再通过 `close_prepared_async` 释放原 lease。
发布提交后可以继续当前请求的迭代计算；跨请求消费者仍须获取真实 Data Flow 依赖。
本地 materialization 的 `ready` 只表示当前 writer 已初始化，不表示 Redis 已完成发布。

Planner 的资源接口仅提供 `allocate_async`、`prepare_forward_async`、
`prepare_workspace_async`、`ensure_prefix_materialized_async`、`forward_async` 和
`release_request_async`。SmolVLA、Cosmos3、BAGEL、Lance、Hunyuan 的调用边界使用显式
async adapter，不再根据同步方法的配对身份决定是否回退。内部计算步骤复用共享
Compute Flow worker/CUDA 上下文桥接，资源等待直接 await 原生 Future。

Canonical KV 封装使用 `GlobalParamKVBinding.allocate_async` 与
`KVCommitTransaction.begin_canonical_forward_async/commit_async/rollback_async`；
`publish_sequence_async` 只提交，`commit_async` 是要求最终确认的边界。
清洁输入、全量计算、rank/component 覆盖和 padding 校验属于 compute 语义；
物理 slot、COW、producer、发布回执与取消排空始终属于原有 Rust MM owner。
事务中的 Python 状态仅用于 compute 调用顺序检查，不是物理完成证明；不持 Python 锁执行 IO。
静态 prefix 必须命中、私有 scratch 不发布、历史复用需要 timestep-invariant 能力等约束保留。

这次收敛不代表整个 diffusion runtime 已 Rust 化：planner 的布局/分支 DTO、canonical
compute 校验及现有 scheduler/solver/编排仍有 Python 实现。真实 native 回归覆盖 Host
上的 local/Redis、冷写入/热命中、取消前不发布、批量分支与最终资源回收；尚未替代真实
模型精度、CUDA/RDMA 多机与端到端性能 CI。

## 已确定的架构决策

- diffusion program、scheduler/admission、paged-KV 计划与事务、solver、Cache-DiT 协议和
  stream/chunk 状态机由 OmniFlow 完整实现。attention/DiT/MoE 等 leaf forward 不重复造轮子：
  优先通过版本锁定的 OmniFlow backend 复用兼容的 SGLang SRT 通用 model/layer/kernel 基建，
  缺失的 diffusion 专用能力再由 V2 native backend 补齐。
- 不导入 `sglang.multimodal_gen`、`vllm_omni` 或它们的 diffusion runtime
  类型，也不复制其 stage、scheduler、cache manager 或 solver 源码；外部项目只用于
  功能盘点和黑盒行为对照。唯一允许的 SGLang 依赖位于 leaf execution adapter，范围限于
  通用 module forward、启动期 process-group/parallel-state、TP/EP/MoE、loader、quant 和算子；
  SGLang `Req/Scheduler/ForwardBatch/RadixCache/ChunkCache/KV allocator` 不进入 V2 ABI。
- KV 的物理管理保持现状：唯一 owner 仍是 OmniFlow GlobalParameter/MemoryManager，
  使用现有 page allocation、COW、publish、history append 和 tmp-ref cleanup 协议。
  V2 不增加 allocator，也不修改 GlobalParameter wire/metadata/完成语义。
- resident paged-KV planner 支持 content-addressed cold causal prefix：分配时先查 GP，cold miss
  只 prefill 未命中的 page-chain 后缀并由公共方法发布，之后的 denoise step 以及后续请求
  自动读取命中页。该合同不允许用于“早期 token KV 会受后续 token 影响”的双向 prefix。
  Cosmos3 negative prefix 使用私有物化，不能据此声明为可共享的因果缓存。
- 保留 graph/Role 层的 diffusion 计算边界，删除 diffusion 内部共享
  `PipelineStage` 链；模型特有流程由不可变 `DiffusionProgram`、结构化
  Operation DAG 和 request-scoped program cursor 表达。顺序、并行、条件、
  chunk/step/refinement 循环及 inline/external component 使用同一套 typed contract。
- 与 LLM 复用 OmniFlow 公共资源协议和执行接口，但不要求同进程、同一 named KV
  layout、同一 process group 或同一个 scheduler。只有 layout/capability 验证通过时才
  共享具体 KV pages 或权重；所有 backend 仅消费 OmniFlow 自有 `BackboneForwardPlan`、
  `ExecutionDomainSpec` 和非 owning `PagedKVViewRef`。GP/MemoryManager 仍独占 page 的
  allocate/COW/publish/free 权限。
- request batch、step continuous batch、semantic chunk stream、request-scoped
  abort、TP/SP/CFG、Cache-DiT、共享权重都是 V2 的正式目标能力，不是互斥实验分支；
  里程碑按 correctness、单特性和组合验证拆分。
- SRT-backed component复用其 generic loader，native component调用 OmniFlow
  `utils.modeling.load_model`；两条路径最终进入同一 `load_model_shared`/MemoryManager
  owner/follower协议，V2不另建 weight registry。首期只承诺同 MM endpoint、同物理 GPU、
  exact-path/FQN/shard/profile静态共享；强 identity、跨路径 alias、故障恢复和
  offload/sleep/update/release组合分别依赖平台 manifest/fencing/lease扩展。
- batch packing 以本 tick 的 `max_total_tokens` 为主：只计算实际 query/extend，stream
  diffusion 只计 current chunk；cached history 另由 GP page 和 attention-work 预算控制。
- 后续模型已纳入 program 设计：Wan2.2 dual-DiT timestep route、S2V semantic clip loop，
  以及 MiniMax-H3 FL2VA/Ref2VA task route、packed joint video/audio denoise和双 VAE/mux。

这里的 `DiffusionRole` 是 graph/deployment 边界，不是旧式内部 `PipelineStage`。
默认路径按 model adapter 独立切换；一个 adapter 达到自己的兼容与资源门槛后即可启用，
不要求所有模型和所有高阶 feature 组合在同一天切换。

### Rust 资源声明扩展

`build_paged_sglang_runtime(..., resource_hook=...)` 和
`SglangPagedKVPlanner(..., resource_hook=...)` 接受启动时绑定的原生 service capsule。
默认路径直接调用 `compute_flow/diffusion/native/src/paged_resources.rs`，不经过 Python 策略回调。
扩展实现该模块的 `ResourceDeclaration<Input = serde_json::Value>`，用
`DeclarationService(Arc::new(hook))` 包装，再通过 `native_runtime` 现有版本化 service ABI
导出。跨动态库只传 ABI capsule，不传 Rust trait object。未验证为纯原生框架实现的
service 在绑定时拒绝；hook 调用使用共享 owned Future 和 CompletionPort。

hook 只返回 `Request { page_size, branches }` 声明，不分配页、不保存 lease，也不拥有
发布/回收状态。每个分支声明 `None`、`Resident`、`CausalCache` 或 `Private` 前缀和 suffix
长度。共享 Rust 层统一检查页数、溢出、唯一分支以及 MM 返回的匹配/可写 slot 数。
扩展可以改变前缀资源来源，但不得改变分支数量/顺序、page size、prefix/suffix token
长度；不满足契约时在分配前报错。模型计算保留自己的数值输入和 token layout。

不同 example 的申请语义继续保留：SmolVLA 使用上游 resident 页和私有 action suffix；
Hunyuan 支持已发布前缀与各 guidance 分支私有前缀；BAGEL 的部分无条件分支使用全私有行；
Lance 保留可变 guidance 分支和显式 forward layout；Cosmos 的 negative prefix 使用私有
materialization。通用 causal-cache 声明仍支持冷、部分和全命中，但只有满足因果内容
不变量的调用方可以使用，不能将双向前缀自动转为共享缓存。

请求级准入仍在资源分配之前，leaf/批次资源预算仍在计算调度之前，两者约束不同阶段。
当前 hook 接线并不表示 Python scheduler、orchestrator 和全部生命周期代码已迁移。

## 文档

- [docs/DESIGN.md](docs/DESIGN.md)：总体架构、核心协议、缓存/并行/流式语义及迁移方案。
- [docs/ACCELERATION.md](docs/ACCELERATION.md)：加速能力所有权边界（编译、图捕获、量化、offload、Cache-DiT）。
- [docs/FEATURE_COVERAGE.md](docs/FEATURE_COVERAGE.md)：现有 diffusion 公共行为、五个真实 example 与生产能力覆盖矩阵。
- [docs/GENERATE_IMAGE_INTERFACE.md](docs/GENERATE_IMAGE_INTERFACE.md)：图像生成输入、前缀与缓存接口设计。
- [docs/MODEL_ONBOARDING.md](docs/MODEL_ONBOARDING.md)：Wan2.2 与 MiniMax-H3 的 component、program、batch、parallel、cache、权重和验收设计。
- [docs/STATUS_AND_AUDITS.md](docs/STATUS_AND_AUDITS.md)：模型接入状态、能力事实表、SGLang 插件边界与后续 P0 门禁（整合自早期阶段审计记录）。

## 当前状态

状态：`production model integration, optimization incomplete`。真实模型、MM/GP、graph Role、TP、
prefix KV、Cosmos3 negative prefix 私有物化、abort 已接入；resident SP、跨请求单次 physical forward、五模型 Cache-DiT 和 external
CUDA Graph 仍是明确门禁，不能由合同/测试存在推断为已启用。

当前 package import 保持轻量；typed request/config/identity/artifact/capability/domain 从各自
显式子模块使用，避免 package root 形成过宽且难以版本化的运行时 API。

已落代码：

- `identity.py` / `artifacts.py`：稳定 identity、ownership/fence/lease、non-owning page-KV view；
- `contracts.py` / `config.py`：规范 request 与 strict runtime/parallel/KV/cache/stream/weight 配置；
- `capabilities.py` / `domains.py`：显式三态 capability 求交与 immutable execution domain；
- `program/ir.py` / `program/ops.py`：immutable structured region、typed operation/effect 合同和
  无 callback 的版本化 catalog；
- `program/validator.py` / `program/compiler.py`：SSA artifact、loop/transaction/collective/terminal
  静态验证，execution-domain readiness binding，以及 admission/abort/commit/cleanup/terminal guard 注入；
- `runtime/state.py` / `runtime/cursor.py`：request-local artifact/solver/cache/region state、可恢复
  named RNG counter 和 structured cursor snapshot；
- `program/interpreter.py`：无 tensor/backend 依赖的 correctness interpreter、versioned handler registry、
  suspend/resume 和 compiler-owned system guard 执行；
- `events.py` / `runtime/{abort,lifecycle,engine}.py`：request-scoped deadline/abort、collective
  safe point、commit CAS、completion-unknown quarantine、exactly-one terminal 和 drain；
- `runtime/{admission,batch,fairness,scheduler}.py`：按 expanded physical rows 统计 current
  Q/extend token，独立核算 page/attention/latent/cache/workspace/output，支持兼容 batch、有限
  HOL bypass、priority/deadline/session 保序、backpressure、distributed capacity envelope 和
  collective-safe compact；
- `solvers/{base,euler,flow_match,unipc}.py` / `guidance.py`：request-local FP32 reference
  solver、显式/shifted sigma schedule、phase slice、稳定 row/RNG、classical/distilled/N-branch
  guidance、CFG wave partial completion 与 request-scoped abort；
- `components.py` / `models/adapter.py` / `backbone/{protocol,executor}.py` / `registry.py`：
  opaque component load/ready/lease/fence handle、model/variant manifest、placement-neutral forward
  plan/result、跨请求物理 batch envelope、reference leaf executor、批内request-scoped abort 和无动态
  import 的 lazy registry；
- `backbone/groups.py` / `backends/sglang/{groups,capabilities,loader}.py`：唯一 immutable
  process-group startup plan、rank/device/order 精确绑定、只读 SGLang group bridge、显式 external-forward
  capability gate，以及通过现有 OmniFlow modeling facade + MemoryManager 的 audited loader frontend；
- `attention/layout.py` / `cache/{prefix,global_param,transaction}.py`：full/causal/block-causal segment
  visibility、semantic prefix 与 source/local layout 分层、复用现有 GP page intent 的 immutable
  prefix/residual COW/private scratch，以及 canonical clean-forward→publish→history→cleanup 事务；
- `attention/{reference,registry}.py`：lazy PyTorch dense numerical oracle、GP page gather，以及按
  layout/dtype/paged-KV/arbitrary-mask 显式选择的 backend capability registry；
- `parallel/{contracts,cfg,ep,runtime,tp,sp}.py` / `backends/sglang/collectives.py`：canonical
  DP/CFG/SP/TP rank坐标、shard/padding、fixed-width CFG wave、EP ownership、abort-safe ordered
  collective，以及只消费启动期 handle/callable 的 SGLang generic collective bridge；
- `runtime/output.py` / `transport.py`：frame+byte 双重有界队列、独立 terminal mailbox、preview
  coalesce、durable chunk 顺序、ACK/TTL/disconnect ownership，以及完整 row-step 对齐的 typed
  latent/noise/decoded/log-prob trajectory；
- `cache_acceleration/{base,decision,cache_dit}.py`：request/row/component/chunk 隔离的 feature state、
  hard byte/state LRU、strictest all-rank decision convergence、CFG decision-group 与 branch storage 分离，
  typed front/back/prediction feature ownership，以及 canonical commit 强制 full-compute并清理 noisy state
  的 Cache-DiT reference policy；`profiles.py` 提供 multi-transformer DBCache、SCM累计统计与非等间隔
  Taylor外推 numerical oracle；
- `loading/{manifest,shared_weights}.py`：exact resolved shared-load profile、完整 parameter/write-set/
  shard/quant/transform identity，以及复用现有 MemoryManager loader 时每次 READY 前的 producer fence；
- `loading/{checkpoint,frontends,loader}.py`：pinned local/HF checkpoint/shard/tensor/tied-alias manifest、
  component prefix selective load、shape/dtype/byte-range schema、execution-domain frontend dispatch，以及统一
  `ComponentHandle + exact write-set + ready-fence`回执；SGLang generic loader通过 resolved-plan adapter接入；
- `transforms/plan.py`：load/share→shard→quant→LoRA catalog→attention→cache instrumentation→compile→
  offload→warmup 固定顺序、frontend/common唯一 owner、单 forward override、pre/post hook unwind、
  shared-base只读与高风险组合显式验证 gate；
- `synthetic/runtime.py`：不依赖Torch/外部pipeline的V00 canonical request→compiled Program→多预算
  compatible batch→reference executor→request-local Euler→bounded preview/final闭环；仅用于正确性与
  后续adapter回归；其async `generate()`在yield前完成frame ACK/ownership transfer，并在iterator提前
  关闭时仅abort对应request，不是生产backend；
- `test_dependency_boundary.py`：生产源码 AST gate 和全模块轻量 import smoke。

S08 当前只标记 reference core complete。真实 MemoryManager/GlobalParameter integration、跨节点
reshard/transfer、rolling-window/sink 物理 eviction、模型级 KV 数值 parity 和 fragmentation/gather 性能仍是
显式未完成 gate；V2 不维护第二套 page allocator，也不从 mock ACK 推断 production readiness。
S09 同样只标记 reference core complete：真实 LLM+diffusion CUDA IPC alias、owner/follower 故障与 MM
restart、跨进程强 manifest、storage lease/refcount/release/eviction 仍需平台集成验收；当前不会开放
cross-path/FQN alias。

### Cache-DiT 代码归属

`backends/torch/cache_dit_state.py` 持有模型设备上的请求级特征、TP 统计和物理 batch 拆分；
`backends/torch/cache_dit.py` 仅负责配置到模型元数据的转换。实现不再放在
`utils/modeling` 中。共享模型定义通过显式元数据启用该能力。

请求状态按逻辑请求保留，batch 大小或顺序变化不会交换残差；同一物理 batch
若有任一请求需要刷新，则整个 batch 刷新，并分别更新统计。缓存判定和发布
位于 CUDA graph 之外，目前 graph 只捕获声明为纯计算的模型区域。
