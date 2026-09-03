# OmniFlow Diffusion V2

`diffusion_v2` 是 OmniFlow 下一代 diffusion 运行时的设计与实现目录。
当前已有 typed contracts、生产 orchestrator、GlobalParameter paged-KV、resident SGLang
external-forward，以及 Hunyuan/BAGEL/Lance/Cosmos3/SmolVLA 和 MiniMax-H3 的真实模型接入。
V2 不依赖 SGLang/vLLM-Omni diffusion runtime；旧 `compute_flow/diffusion` 不再是这些 example 的
生产入口。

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
  Cosmos3 negative UND 已使用该路径，不再每 step 重做 negative prefill。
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

## 文档

- [DESIGN.md](DESIGN.md)：总体架构、核心协议、缓存/并行/流式语义及迁移方案。
- [FEATURE_COVERAGE.md](FEATURE_COVERAGE.md)：现有 diffusion 文档、五个真实
  example 和生产能力的逐项覆盖矩阵。
- [ALIGNMENT_REVIEW.md](ALIGNMENT_REVIEW.md)：SGLang/SGLang-Omni/vLLM-Omni
  功能与性能对齐审计、不可继承限制和 benchmark/cutover 门槛。
- [MODEL_ONBOARDING.md](MODEL_ONBOARDING.md)：Wan2.2 与 MiniMax-H3 的 component、
  program、batch、parallel、cache、权重和验收设计。
- [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md)：可独立 review/测试的 core、平台、
  模型和性能编码切片及依赖关系。

## 当前状态

状态：`production model integration, optimization incomplete`。真实模型、MM/GP、graph Role、TP、
prefix KV、Cosmos3 negative UND 自动 GP 缓存、abort 已接入；resident SP、跨请求单次 physical forward、五模型 Cache-DiT 和 external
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
