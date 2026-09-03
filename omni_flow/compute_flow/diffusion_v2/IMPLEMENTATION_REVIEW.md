# Diffusion V2 实现审查

状态：公共 runtime、MiniMax-H3 graph-split 与五个 resident SGLang production Role 均已接入；
resident SP/Cache-DiT/CUDA Graph 及四模型跨请求单次 physical forward 尚未完成。

## 结论

当前实现已经形成可运行的最小闭环，不再只是设计文档：canonical request 经按请求选择的
`BoundProgram`、request-local cursor、current-Q/extend scheduler、多 execution-domain batch
dispatch、solver、bounded output 和 exactly-once terminal 完成执行。DiT 与 VAE reference domain
实际由不同 executor 承担，adapter fault、deadline、peer abort、output backpressure 和 ownership
cleanup 均走同一条生命周期路径。

后续新增抽象仍须由真实 adapter 的重复需求证明，不能因为“可能有某种 stage”继续
增加 IR node、状态机或 registry。synthetic runtime 证明了 Program/Operation DAG 的完整
orchestrator 闭环；H3 则是 graph-split Roles，它复用 V2 的 request/program validation、abort、
packing、TP/SP、Cache-DiT、CUDA Graph/quant/offload/semantic chunk 原语，但没有继承
`DiffusionV2RoleBase`。两种形态都不需要恢复 mutable `PipelineStage`。

本轮新增的性能执行器保持在公共 runtime：变长 packing/rendezvous、rank abort convergence、torch
process mesh、regional/CUDA Graph、quantization、offload 和 semantic chunk executor。H3 私有层只保留
checkpoint schema、packed modality layout、forward tensor adapter 与 clean-latent carry。公共模块在 import
时不加载 PyTorch，执行叶子才延迟导入。

## 本轮已简化或修正

- `DiffusionOrchestrator` 不再绑定 role-global 单一 program；adapter 按 request/variant 返回
  `BoundProgram`，避免 Wan/H3 被迫塞入一个巨型条件 program。
- execution binding 是可用 domain 集合，请求只验证实际使用的 domain；DiT/VAE 多域端到端已覆盖。
- scheduler 保留一个 packing 策略，同时分别执行 domain 的 request、physical-row 和 current-token
  hard cap；不再用一个 `max_batch_size` 混淆三种预算。
- 入队时生成的 immutable leaf plan 原样用于 dispatch，不再二次调用 adapter 规划。
- multi-row physical result 由 adapter 的 `consume_leaf_result` 显式归并，orchestrator 不猜 CFG/H3
  branch 语义。
- adapter/local/final/merge 异常只失败目标 request；peer request 继续。
- preview/chunk/final handle 在 producer 到 output queue 之间有显式 lifecycle handoff；backpressure、
  abort、drop、coalesce 和 role close 均不会留下未归属 handle。
- frame projector 异常路径现在回收已 ACK 但未交付 graph 的 handle；projector 必须保持
  failure-atomic，禁止报错前只转移部分 handle。
- GP KV allocation 在外部 MM 调用前预占确定性 identity，防止并发重复分配；任何
  manager reply/本地 view 构造失败都先释放 tmp owner，释放结果不明则 quarantine。
- SGLang loader 也在构建大模型前预占 component identity，不再允许两个启动线程
  同时加载同一份权重。
- 共卡 KV barrier 的启动元数据和 Redis arrival 写入改为 fail-closed，不再“记录失败
  后继续估算 HBM”。
- 未实现 cache backend 和 `pp_size>1` 现在配置期 fail-fast，不再把 future schema 当成运行能力；
  Cache-DiT 激活时必须同时提供 byte/state hard budget。
- Hunyuan/BAGEL/Lance/Cosmos/SmolVLA 的迁移 spec 已回到各 example；公共 migration 模块不再知道
  具体模型名和 branch 表。
- 通用 shared-load recipe 已支持量化/packing 的 final-schema follower bind；INT8/FP8 不需要关闭
  sharing，但 quantization identity、packed leaf schema 和 postprocess digest 必须完全一致。

## 保留的复杂度

以下边界不能合并，否则会重新引入 V1 的共享状态和 ownership 混乱：

- Program/compiler/interpreter：表达多阶段、双 DiT、joint A/V、nested chunk/step；不持有跨请求状态。
- Scheduler/admission：只决定兼容 leaf 和多资源装箱，不执行模型或分配 KV。
- Lifecycle/output：分别拥有 abort/cleanup 与 consumer ownership/backpressure。
- ExecutionDomain/executor：隔离 placement、TP/SP/CFG/EP、component handle 和 leaf backend。
- GP KV transaction 与 Cache-DiT：一个管理持久 page ownership，一个管理可丢弃 feature reuse，不能共用
  cache abstraction。

`ModelAdapter` 负责 manifest 与未绑定 program，`DiffusionRuntimeAdapter` 负责已经编译后的 request
执行 hook。首个真实 adapter 必须用一个对象组合这两层；在出现第二种独立编译/执行实现前，不再增加
第三个 adapter hierarchy。

## 冻结规则

- 不增加 mutable `PipelineStage`、stage-local interrupt、第二个 scheduler 或第二套 KV allocator。
- 不增加通用 op/region，除非现有 Sequence/Conditional/Map/Loop/Transaction 无法表达真实模型行为，
  并附最小反例测试。
- 不为字段序列化引入 metaclass/codegen；当前显式 schema 虽冗长，但 fail-closed 且便于兼容审查。
- 不从 package root 导出 runtime，直到第一个真实 adapter 完成数值、abort、memory 和 graph cutover gate。
- SRT external-forward、真实 GP/MM CUDA IPC、NCCL optimized collective 和 async D2H 属于已列明 platform
  seam；不得在 V2 内用私有 Engine/ForwardBatch 或临时 allocator 绕过。

## 模型接入前门禁

首个 adapter 只能消费现有合同，并至少证明：request-specific program selection、domain hard caps、
stable row/RNG、request-scoped fault/abort、output ownership，以及其适用的 KV/cache/parallel capability
fail-fast。若接入过程中需要大范围修改 core，先以缺失行为测试证明问题，而不是直接扩展框架。
