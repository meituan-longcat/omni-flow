# Diffusion V2 分段实现计划

状态：实施中；S00 至 S10 reference core、S11 parallel contracts/reference helpers、S12 output/transport
reference 已完成
（S07C external forward、S08/S09 真实 MM integration 与 rolling-window 物理 eviction 仍分别依赖
platform seam）；optimized operator/collective bridge 等待对应 platform ABI

当前落地进度：

| Slice | 状态 | 已落合同 |
|---|---|---|
| S00 | complete | 轻量 package、fail-closed dependency/provenance gate、隔离 import smoke |
| S01 | complete | request/config/identity/artifact/capability/execution-domain 与 strict round-trip/digest |
| S02 core | complete | structured Program IR、typed op/effect contracts、validator/compiler、system guards |
| S02 behavior corpus | in progress | 已有 linear、Wan dual-DiT、H3 joint A/V、chunk commit 合同；其余模型 golden 随 adapter 补齐 |
| S03 core | complete | reference interpreter、request-local state、structured cursor、named RNG counter |
| S04 core | complete | request lifecycle、deadline/abort safe point、commit CAS、quarantine、exact terminal、drain |
| S05 core | complete | current-Q/extend 与多资源 admission、stable rows、bounded HOL、公平/session queue、safe compact |
| S06 core | complete | Euler/FlowMatch/UniPC、显式 sigma/phase slice、N-branch guidance、CFG wave/abort |
| S07A core | complete | component/model manifest、per-request与batched forward plan/result、placement-neutral executor、批内request-scoped abort、lazy registry |
| S07B loader/capability | complete | generic modeling facade、MM shared load gate/fence、显式 forward unsupported |
| S07C external forward | V2 endpoint/executor complete; platform SRT-F0 pending | `omniflow.sglang.external_forward.v1` 已严格校验；不构造私有 ForwardBatch/ModelRunner；平台 endpoint 到位前 fail closed |
| S07D group bridge | complete | 唯一 startup plan、注入 handle、rank/device/order校验、幂等只读绑定 |
| S08 core | complete | segment attention、semantic/source/local prefix 分层、GP page intent/COW/scratch、clean-forward transaction |
| S08 integration | pending | 真实 MM/GP hit/miss/reshard、window/sink eviction、故障恢复与性能门禁 |
| S09 core | complete | exact resolved load profile、参数/write-set/layout/quant identity、MM READY producer fence、SGLang frontend统一接入 |
| S09 integration | pending | LLM+diffusion真实 CUDA IPC alias/failure、跨进程 manifest、lease/refcount/eviction |
| S10 reference | complete | lazy PyTorch dense oracle、segment visibility mask、GP page gather、显式 backend capability registry |
| S10 optimized | pending | SGLang fused operators/attention seam、packed varlen、kernel numerical/compile/performance gate |
| S11 contracts/reference | complete | canonical rank coordinates、TP/SP shard/pad、CFG waves、EP placement、ordered collective convergence、abort-safe batch fence |
| S11 distributed | pending | 真实 NCCL TP/SP/CFG/EP、SRT MoE layer numerical parity、多节点/性能/故障门禁 |
| S12 output/transport | complete | frame+byte 有界队列、独立 terminal mailbox、preview coalesce、durable chunk、ACK/TTL、typed row-step trajectory |
| S12 Role/integration | in progress | 通用 `DiffusionV2RoleBase` 的 submit/stream/abort/remove/shutdown 已落；五个 adapter 的请求、branch、schedule/admission 投影及 stage-free program 已落；模型 Role 绑定、真实 numerical lowering、async D2H/SHM overlap、consumer IPC 与 soak 待完成 |
| S13 protocol/reference | complete | stable state key、typed front/back feature、hard-budget LRU、strictest decision、DBCache/SCM/Taylor oracle、clean-commit cleanup |
| S13 device/integration | pending | device feature capture/reuse、真实 collective、TP/SP/CFG/stream 组合与模型质量/性能 gate |
| S14 transform contracts | complete | immutable transform plan、固定 phase 顺序、唯一 owner/override、hook unwind、shared-base与组合 gate |
| S14 loader control | complete | pinned manifest、selective plan、tensor/tied-alias/write-set schema、frontend dispatch、SGLang generic adapter |
| S14 tensor/integration | pending | 真实 native/SGLang shard I/O、quant/LoRA/offload/compile执行与 cold-load profile |
| V00 reference | complete | request-specific program→request/row/current-token hard caps→multi-domain batched executor→Euler→bounded preview/final；adapter fault/ownership cleanup 已闭环，不从 foundation root 导出 |
| V00 graph/GP/fault | in progress | 真实 OmniFlow Role wiring、可选 GP page transaction、active async leaf disconnect；通用 adapter fault isolation 已完成 |
| pre-model review | complete | 见 `IMPLEMENTATION_REVIEW.md`；冻结 core 抽象，后续缺口必须由真实 adapter 行为证明 |
| H00 | complete | H3 FL2VA/Ref2VA partition、T2VA/FL2VA/Ref2VA route、media limits、MM shared-load manifest 与单 request fail-closed gate |
| H01 | complete | 真实 checkpoint packed joint A/V DiT、Context-IR、RoPE、dual sigma、anchor reinject 与 49-forward quality gate |
| H02 | complete | 真实 video/audio VAE decode、A/V mux、artifact ownership、public abort 与结构/语义验证 |
| H03 | in progress | H3 native DiT真实 TP=2、rank-local MM共享页、collective-safe abort与质量/性能门禁已完成；SP=2、optimized attention、regional compile、request-local DBCache已实现，等待真实模型性能/质量门禁；quant/offload仍 fail-closed |
| H04 | in progress | identical-layout step continuous batch与 current-token/batch-row/wait预算已实现；variable-reference batch、distributed batch和partial completion仍待完成 |
| V01+ | pending | 按下述真实模型依赖顺序继续 |

目标是让每个变更都可独立 review、测试和回退。除明确标记为 Platform 的任务外，代码只写入
`omni_flow/compute_flow/diffusion_v2` 及对应 tests/examples；不修改现有 V1线上路径，不复制或
导入外部 diffusion runtime。

## 1. 实施原则

- 先合同和 reference correctness，再 scheduler/GP/parallel，最后 optimized kernels和模型性能；
- 每个切片保持一项主要责任，建议生产代码不超过约 1,500 行；超出即继续拆分；
- 新包在第一个真实 adapter达到 gate前不从公共 namespace导出可运行 backend；
- 所有 system invariant都有测试，不依赖 model adapter自觉调用 cleanup/abort/commit；
- 每个 feature同时交付 config、capability、fail-fast、metrics和 tests；
- 所有外部对照通过公开数学定义、checkpoint contract、行为 trace和黑盒输出完成；
- 性能优化不得改变 request identity、RNG、cache transaction、abort和output ownership。

## 2. 依赖总图

```text
S00 dependency/provenance gate
  -> S01 contracts/config
     -> S02 program IR/compiler
        -> S03 reference interpreter/state
           -> S04 lifecycle/abort/events
           -> S05 scheduler/admission
           -> S06 solver/guidance
           -> S07 component/executor protocol + isolated SRT bridges
              -> S08 GlobalParameter KV binding
              -> S09 MemoryManager shared weights
              -> S10 reference attention/operators
              -> S11 TP/SP/CFG runtime
           -> S12 stream/output transport
           -> S13 acceleration cache
           -> S14 loader/transform profiles
  -> V00 synthetic vertical slice
     -> V01 HunyuanImage3
     -> V02 BAGEL
     -> V03 Lance
     -> V04 Cosmos3
     -> V05 SmolVLA
     -> W00 Wan2.2
     -> H00 MiniMax-H3
  -> P00 optimized kernels/compile/output
  -> G00 parity/performance/cutover
```

可以在合同稳定后并行开发 scheduler、GP binding、shared loader、solver和output；模型 adapter只能
依赖已经冻结的合同版本。

## 3. Core 切片

### S00：package scaffold 与 dependency/provenance gate

范围：

- 创建最小 `diffusion_v2/__init__.py`，不导出可运行 backend；
- 建立 `tests/compute_flow/diffusion_v2`；
- AST/transitive import gate，拒绝 `sglang.multimodal_gen`、`vllm_omni`、外部 diffusion
  Pipeline/Engine，以及 SRT scheduler/request/radix-cache/server 私有类型；
- SRT 只允许出现在 `backends/sglang/` 的精确 leaf-symbol allowlist：通用 linear/norm/quant/kernel、
  readiness 时注入的 model-forward seam，以及读取既有 process-group handle 的 group bridge；
  禁止 `sglang.srt.entrypoints.engine`、scheduler、token request、token cache/allocator进入 V2；
- provenance allowlist记录允许的 module+symbol+用途，并做 transitive import和 `sys.modules` smoke；
  leaf adapter 不得反向 import V2 engine/scheduler，也不得复制 SRT 源文件；
- CI marker与 test naming约定。

验收：在屏蔽外部 diffusion package时 import所有 V2 module成功；未安装 SRT 时 native/reference
profile仍可 import和执行；allowlist 内 leaf adapter 可 lazy import，越界 symbol、SRT Engine/Scheduler
或任一外部 diffusion import 均使测试失败。

### S01：配置、identity 与 typed artifacts

目标文件：`config.py`、`contracts.py`、`capabilities.py`、`artifacts.py`、`identity.py`、
`domains.py`。

范围：

- `DiffusionRequest`、`BranchInput`、sampling/stream/session/control合同；
- `RequestKey`/`BatchRowKey`/component/profile/cache identities；
- immutable `ExecutionDomainSpec`：`domain_id`、component binding/placement、executor backend、
  device/group refs与完整 parallel topology、batch policy、dtype/quant、attention/kernel、compile、
  offload/residency、loader/shared-weight profile和 resource limits；operation只能引用已绑定 domain；
- component 可分别绑定 DiT high/low、FL2VA/Ref2VA、text/vision/audio encoder、video/audio VAE；
  全局 runtime config只能给默认值，不能覆盖 model manifest 的 component-specific hard gate；
- typed artifacts和 ownership/fence metadata；
- runtime/parallel/KV/cache/shared-weight/output/compile/offload config；
- `SUPPORTED/UNSUPPORTED/NOT_APPLICABLE` capability result；
- legacy字段冲突、未知字段和非法组合拒绝。

验收：schema round-trip、stable digest、alias冲突、JSON/tensor dtype normalization、组合 fail-fast；
同一 program 在不同合法 domain placement 下 artifact ABI一致；domain group/precision/residency 改变会
改变 execution/profile identity，不能误命中 batch/cache/compile/shared-weight key。

### S02：Program IR 与编译器

目标文件：`program/ir.py`、`program/ops.py`、`program/compiler.py`、`program/validator.py`。

范围：

- Sequence/Parallel/Join/Conditional/Map/Loop/Transaction regions；
- typed ports、effects、batch/parallel/cache/abort/RNG/resource/compile/output contracts；
- immutable digest/version；
- artifact producer、loop bound、effect order、collective symmetry、terminal path验证；
- compiler自动注入 admission、abort、GP transaction、terminal和cleanup guards；
- model namespaced op registry，禁止 opaque callback。

验收：合法 linear/nested/joint program可编译；missing producer、循环回边、双 terminal、未补偿
publish和非对称 collective均被拒绝。

并行建立 snapshot behavior corpus：LTX-2 joint AV/two-stage/LoRA switch、Helios
chunk×pyramid、MOVA dual tower、Hunyuan3D shape/paint/render/export、Qwen layered、Comfy
whole-program compatibility、Hunyuan/BAGEL hybrid prefix、world chunk、Wan2.2和 MiniMax-H3。
只保存规范 op/shape/decision/RNG/collective/effect/output trace和黑盒 golden，不复制 handler源码。

### S03：reference interpreter 与 request-local cursor

目标文件：`program/interpreter.py`、`runtime/state.py`、`runtime/cursor.py`。

范围：

- eager reference interpreter；
- structured stack与 `ProgramCursor` suspend/resume；
- `DiffusionRequestState`保存所有 request-local tensor/solver/RNG/cache/loop state；
- operation handler无 request字段检查；
- deterministic named RNG stream和 counter contract。

验收：sequence/parallel/join/conditional/nested loop/transaction trace golden；batch重排和恢复不改变
每 request RNG结果。

### S04：生命周期、abort 与错误

目标文件：`runtime/engine.py`、`runtime/lifecycle.py`、`runtime/abort.py`、`events.py`。

范围：

- queued/preparing/admitting/running/committing/materializing/terminal状态；
- request-scoped abort token、deadline、safe point和 collective convergence；
- commit CAS、pre-publish cleanup、completion-unknown quarantine；
- exactly-one terminal和 structured error；
- drain/shutdown、iterator close/disconnect abort。

验收：queued、step、collective、commit race、decode、blocked output的 abort；peer request继续；没有
tmp/cache/output泄漏。

### S05：operation/step/chunk scheduler 与 admission

目标文件：`runtime/scheduler.py`、`runtime/admission.py`、`runtime/batch.py`、`runtime/fairness.py`。

范围：

- compatible leaf invocation queue和有界 HOL bypass；
- `max_total_tokens=current Q/extend` 装箱；stream只计 current chunk；
- request/physical row/page/private-page/attention-work/latent/cache/workspace/output多预算；
- stable row、pack/split、partial completion、safe compact；
- priority/deadline/session order、burst coalescing和 backpressure-aware scheduling；
- estimator预测值与实际峰值误差 metric、超预算 poison/fail策略。

验收：不同 shape/timestep/profile隔离；self/external prefix与长 history token计算；CFG/N-output/SP
local row计费；max边界、排队、公平和 peer abort；随机 workload资源不超 hard cap。

### S06：solver 与 guidance

目标文件：`solvers/base.py`、`solvers/euler.py`、`solvers/flow_match.py`、
`solvers/unipc.py`、`guidance.py`。

范围：

- clean-room Euler、FlowMatch、UniPC数学实现；
- scheduler state、prediction type、sigma/timestep、FP32 accumulation；
- GS=1、classical/distilled、N-branch、interval、rescale/renorm；
- branch/output row identity和 named RNG；
- model-specific solver通过 typed extension，不覆写 engine loop。

验收：公开公式reference、固定 seed、batched/serial/CFG wave和 partial completion parity。

### S07：component、adapter、executor 与 `SglangExecutionBackend`

#### S07A：backend-neutral component/executor core

目标文件：`models/adapter.py`、`components.py`、`backbone/protocol.py`、
`backbone/executor.py`、`registry.py`。

范围：

- model/variant manifest和 lazy registry；
- `ComponentRef/Binding/Placement/LoadSpec/ExecutionDomainSpec`；
- `BackboneForwardPlan`，只使用 OmniFlow typed layout/page/group/artifact；
- inline、colocated executor、graph input/output和外部 component port；
- capability求交、health/readiness和 binding parity。

验收：同一 synthetic component在 inline/colocated/external binding下数值、abort、artifact ownership
和 trace一致；core tests的 module graph中不存在任何 SRT 类型。

#### S07B：SGLang generic leaf backend

目标文件：`backends/sglang/operators.py`、`backends/sglang/capabilities.py`、
`backends/sglang/loader.py`。

范围：

- 只适配 allowlist 中通用 SRT linear、RMSNorm、quant/fused MoE 和已验证 attention/kernel；
- 优先复用 `omni_flow.compute_flow.utils.modeling` 已有的稳定 facade，只有 facade未覆盖且有
  性能/量化必要性时增加窄 adapter；
- 输入输出为 Torch tensor与 V2 operator spec，SRT tuple/quant metadata在 leaf 内消化；
- 对 SRT-backed component，通过 audited/allowlisted SRT generic loader frontend复用 checkpoint
  remap、model construct、TP/EP shard、quant pack/postprocess；该 frontend必须经现有
  `omni_flow.compute_flow.utils.shared_weight_v2` 接入同一 MemoryManager，并补齐 MM-W0
  的 manifest/write-set/READY fence合同；
- native component走 OmniFlow loader frontend；两类 frontend都只能返回统一
  `ComponentHandle`，MemoryManager始终是唯一 storage owner，禁止再引入私有 SRT
  weight pool或第二套共享 registry；
- 每个 adapter声明 dtype/device/layout/mask/compile/parallel capability，不可用时 fail-fast；
- `SglangExecutionBackend` 是唯一对 core 注册的实现名；其 contract仍是 V2
  `BackboneExecutor`，不能把 SRT 类型写入 registry/capability/artifact。

#### S07C：SGLang external-forward seam

目标文件：`backends/sglang/executor.py`。

范围：

- `SglangExecutionBackend` 将 `BackboneForwardPlan` 映射到 vendored/pinned SRT common runtime
  提供的稳定 external-forward seam；若该 seam不存在，capability必须 UNSUPPORTED，禁止在 diffusion
  adapter内自行构造私有 `ForwardBatch` 或绕过 model runner ownership；
- seam 之外不暴露 `ForwardBatch`、forward mode或 runner对象，返回规范 `OperationResult`；
- 不创建/调用 SRT Engine、Scheduler、token request、radix cache或 token allocator；page table/slots
  只来自 `GlobalParamKVBinding`，不能沿用 V1 `llm_backbone.py/request_cache.py`；
- forward seam只负责一次 leaf model invocation，生命周期、batch、abort、KV commit仍由 V2 owner。

依赖：Platform `SRT-F0`。不能以“当前 seam不存在”为理由永久标记 UNSUPPORTED；SRT-F0完成前，
S07C只允许 native/reference backend，不得临时拼装私有 `ForwardBatch`。

#### S07D：SGLang group bridge

目标文件：`backends/sglang/groups.py`。

范围：

- colocated启动：由既有 SRT worker bootstrap初始化 TP/EP/MoE groups一次并注入 handles；
  bridge只验证 plan digest/member/rank order/device identity后绑定为 V2 `GroupSpec`/
  `TensorParallelContext`，不重复初始化；
- standalone SRT execution domain启动：OmniFlow worker launcher向所有 rank发布唯一、immutable
  `ProcessGroupPlan`，按全局确定顺序调用 SRT generic bootstrap一次初始化 TP/EP/MoE
  base groups；随后由 OmniFlow Platform bootstrap按同一 plan补齐 CFG/SP/VAE groups，再把全部
  handles注入 bridge；
- worker launcher/Platform bootstrap是唯一 group initializer；bridge是只读 binder，重复启动只能
  幂等绑定同一 plan digest，不同 plan或重复 bootstrap必须 fail-fast；
- 固化 group member/rank order/leader/device group identity；请求路径禁止 `init_process_group/new_group`；
- bridge与 standalone torch group provider实现同一 `OperationParallelContract`。

S07B-D 验收：SRT安装/未安装两套 import smoke；native与 SRT leaf numerical parity；typed plan中故意
夹带 SRT request/allocator对象会被拒绝；stub runner验证 forward seam不触发 scheduler；group rank-order
golden与 collective signature一致；colocated/standalone启动都验证每个 group只初始化一次，
plan digest分歧/启动顺序乱序 fail-fast，request path用 hook证明零 `init_process_group/new_group`。

### S08：GlobalParameter paged-KV binding

目标文件：`cache/global_param.py`、`cache/prefix.py`、`cache/transaction.py`、
`attention/layout.py`。

范围：

- 只调用现有 GP facade的 layout bind、history snapshot、allocation intent、COW、scratch、publish、
  append和 cleanup；
- semantic content ID、source LayoutMeta、local residency view分层；
- external/self prefix、CFG branch、partial page COW；
- full/block-causal/arbitrary segment layout；
- noisy step永不发布，canonical clean forward -> fence -> publish/history/cursor ACK；
- rolling window/sink和 session generation。

非范围：修改 GlobalParameter wire/allocator或新建 BlockPool。

验收：真实 MM/GP integration的 hit/miss/COW/reshard/cleanup；abort和 failure injection；clean commit与
full recompute KV parity；page fragmentation/gather overhead metrics。

当前 reference core 已落：它直接复用现有 GP 的 `PageAllocationIntent`、`PageSlotAssignment` 与
`plan_contiguous_pages`，只通过 facade 调用 allocate/publish/append/release；支持 immutable full-page
prefix、residual-page COW、branch-private scratch、typed page view、local/显式 reshard 校验、history
timestep-invariant gate，以及 canonical clean forward 后 publish/history 的 completion-unknown quarantine。
noisy-step KV 没有 publish 入口。真实 MemoryManager、多节点 transfer/reshard、session window/sink 物理
eviction 和 full model numerical parity 仍属于 S08 integration，不能用 mock/reference 测试宣称完成。

### S09：MemoryManager shared-weight binding

目标文件：`loading/shared_weights.py`、`loading/manifest.py`。

首期范围严格收缩为 **exact-same resolved load profile**：

- adapter统一调用 `omni_flow.compute_flow.utils.modeling.load_model`，显式
  `shared_weights.enabled`，不从 cache开关推断；
- M1只允许相同 resolved checkpoint realpath、相同 source/target FQN、parameter schema与 shard/layout、
  dtype/quant、constructor/load/postprocess profile共享；跨路径、rename/canonical source alias一律等待
  MM-W1 `SharedWeightManifest`，不能用字符串拼接或近似 FQN提前开放；
- `ResolvedSharedLoadProfile`包含构造参数的规范 digest、expected parameter schema、loader显式返回的
  write-set、TP/EP packed layout和 postprocess/packing version；checksum只能作为写入验证安全网，不能
  单独证明 identity或完整 write-set；
- owner/follower都走 ready-aware `alloc_shared_weight`仲裁；V2禁止直接调用当前
  `get_shared_weight`，因为该查询不证明对象已经 READY。owner的 CUDA load/copy stream必须完成 ready
  fence后才能 `mark_shared_weight_loaded`/发布 checkpoint sentinel，follower必须在 READY+fence后绑定；
- follower 的 meta constructor、bind、fallback load、postprocess和 backfill在 per-device load lock 内
  严格串行；禁止并行 follower build或让全局 Parameter/factory patch跨线程重叠；
- owner/follower readiness、all-rank barrier、storage alias和只读检查；当前 MM能力下拒绝
  shared×offload/sleep/update/release。

验收：exact-same profile owner只 load一次，follower不重复持有兼容 shard；constructor参数、write-set、
FQN、realpath、layout、dtype/quant或 postprocess任一不同都不共享；CUDA producer stream未完成时
follower不可 warmup/read；故意 direct-get、并行 follower build和加载失败均不能进入 ready；
LLM+diffusion跨路径 alias只在 MM-W1测试启用。

当前 reference core 已落：`ResolvedSharedLoadProfile` 固化 canonical realpath、revision/source partition、
source/target FQN、最终 parameter shape/dtype、TP/EP shard layout、quant/packing、constructor/loader/
postprocess digest 与 exact write-set；任一维度不一致即拒绝。通用 loader adapter只调用现有
`omni_flow.compute_flow.utils.modeling.load_model`，并在每个 MM READY transition 前执行注入的 producer
completion fence。SGLang loader frontend 已消费同一 profile，不再用松散布尔 audit 开关。当前协议仍只
允许 exact-path/FQN 共享；真实 LLM+diffusion CUDA IPC storage alias、owner crash、MM restart、跨进程强
manifest、lease/refcount/release/eviction 仍是 S09 integration/MM-W1+，不能由 process-local registry代替。

Platform并行任务见第 6 节，不在 V2 内私建 IPC registry。

### S10：reference attention 与基础 operators

目标文件：`attention/reference.py`、`attention/registry.py`、`kernels/reference/*`、
`backends/sglang/operators.py`。

范围：

- 始终保留 GP page gather + 原生 PyTorch SDPA/operator correctness backend，作为无 SRT、CPU、
  arbitrary mask和 numerical oracle；
- 生产路径优先复用 `omni_flow.compute_flow.utils.modeling` 已适配的 SRT fused RMSNorm/linear、
  packed Triton attention等兼容 leaf operators；缺口通过 S07B 的窄 adapter补齐，不复制 kernel；
- SRT operator只有在 layout/page ABI、mask、dtype、group、quant和 compile capability全部匹配时启用；
  SRT runtime/scheduler类型不得进入 attention registry，不能为复用 kernel接入其 KV allocator；
- full、causal、block-causal、piecewise/arbitrary mask、varlen document boundary；
- self/cross/joint attention、GQA/MQA、RoPE/mRoPE；
- norm/modulation、patch/unpatch、MLP/MoE接口和必要 VAE primitives；
- kernel capability/fallback必须显式，不能 silent fallback。

验收：dense mask oracle、chunk future isolation、H3 packed-document isolation、BAGEL/Hunyuan atomic span、
dtype/shape gradient-free numerical tests；native reference与每个启用的 SRT leaf在 capability覆盖域做
固定 seed parity，屏蔽 SRT后 reference suite仍完整通过。

当前 reference core 已落：`attention/reference.py` 以 `[B,H,T,D]` ABI 提供 dense FP32-softmax
numerical oracle，严格从 `AttentionLayout` 物化 full/causal/block-causal visibility，并能按 GP page order
gather logical KV tail；Torch 只在 kernel 调用时懒加载。`attention/registry.py` 以 layout、dtype、paged-KV、
arbitrary-mask 和 priority 显式选择 backend。optimized SGLang operator bridge、packed/varlen、KV quant、
compile/CUDA graph 与性能门禁仍未完成。

### S11：TP/SP/CFG/EP 分布式执行

目标文件：`parallel/groups.py`、`parallel/contracts.py`、`parallel/tp.py`、
`parallel/sp.py`、`parallel/cfg.py`、`parallel/ep.py`、`backends/sglang/groups.py`。

范围：

- 使用 graph/worker注入的 process groups，不在 request path `new_group`；
- TP weights/heads/output；Ulysses SP pad/shard/gather；CFG rank/wave；
- collective signature、BatchPlan digest和 event leader；
- partial completion/abort时 inactive padding与 safe compact；
- EP/dual-DiT概念分离；M1 经 `SglangExecutionBackend`复用/绑定 SRT generic EP/MoE group、
  routing和 layer correctness contract，不重建 expert group或复制 fused MoE；Hunyuan是首个 numerical/
  shard/routing parity adapter，不是一次性 model-private EP接口；
- M2扩展多模型 EP capability、性能、多节点和 fault/soak。

验收：TP、SP、CFG和 TP×SP×CFG；故意 rank plan分歧 fail-fast而非 hang；单卡数值容差、collective
bytes/time和 scaling记录；SRT generic EP group/routing/layer与 dense/reference oracle对齐，Hunyuan完成
首个 end-to-end parity，dual-DiT配置不得误进入 expert routing。

当前 contracts/reference 已落：canonical world order为 `(((dp,cfg),sp),tp)`，rank-local group必须绑定
同一 global rank和启动期 handle；TP/SP使用显式 padding shard range，CFG不足一 wave时保留 inactive rank，
EP只表达 balanced expert ownership并与 dual-DiT timestep routing分离。`CollectiveSchedule`固定每个
operation的 group/order/participants，`CollectiveExecutor`在序列开始后即使收到 abort也完成全部
collective，单 request仅转 inactive row；provider completion未知时 request token与 batch compaction fence
保持 active。`backends/sglang/collectives.py`只消费注入的 generic collective callables和 group handle，
不导入 SRT scheduler/allocator/lifecycle。真实 NCCL、Ulysses通信、MoE routing/layer数值、组合 deadlock/
scaling仍属于 S11 distributed。

### S12：stream、async output 与 Role

目标文件：`role.py`、`runtime/output.py`、`transport.py`、`compat.py`。

范围：

- graph-facing `DiffusionRole.generate`及 legacy `generate_image/generate` adapter；
- 两个 cancel alias均映射同一 engine abort；
- preview、chunk_committed、chunk_decoded/result_ready、final；
- frame+byte有界 data queue、terminal mailbox、preview coalesce；
- TensorMeta/device/shared handle、ready fence、ownership transfer、ACK/TTL；
- typed `TrajectoryOutput/LogProbOutput`：timesteps/sigmas、latents、noise predictions、decoded samples、
  可选 log-probs与 `BatchRowKey/step`一一对齐，显式 stride/dtype/materialize policy和 bytes hard cap；
- async materialization正确性，M2再做 overlap优化；
- ContinueBatching在 graph call配置的迁移检查。

验收：slow consumer、data queue满、disconnect、D2H side stream、consumer ACK/TTL、terminal exactly-once；
trajectory在 batch repack/partial completion/abort后仍保持 row-step对齐，无概率语义的模型明确 N/A，
超 output budget拒绝或按已声明 stride采样，不能无界保留所有 step tensor。

当前 reference output/transport 已落：data queue 同时限制 retained frame 和精确 tensor bytes，已投递未 ACK
的 frame 仍占预算；preview 只合并尚未投递的同 stream frame，durable frame 在满队列时 backpressure并可原样
重试；terminal event 使用独立 mailbox。chunk 必须先 canonical commit 后 decode且 index单调；ACK转移 handle
释放责任，TTL/disconnect负责回收未转移 ownership。trajectory 使用 `BatchRowKey × step` 的完整矩形 row set，
partial completion通过显式 inactive/terminal row表达，并区分 latent、noise prediction、decoded sample和
log-prob，强制 ready fence、精确 bytes、stride和 hard cap。graph Role/legacy adapter、真实异步 materialize/
D2H overlap 与跨进程 consumer仍属于 S12 integration，当前不宣称完成。

### S13：Cache-DiT 与 acceleration protocol

目标文件：`cache_acceleration/base.py`、`cache_acceleration/cache_dit.py`、
`cache_acceleration/decision.py`。

范围：

- request/chunk/branch stable identity；
- DBCache front/back blocks、TaylorSeer、SCM、Cache-CFG；
- per-row或兼容 bucket state，distributed statistic/decision broadcast；
- step batch、stream、TP/SP/CFG组合；
- lifecycle/budget/refresh/eviction；
- canonical clean commit强制 bypass所有 acceleration read/skip；
- TeaCache/MagCache/StepCache只先定义统一 protocol和 capability slot。

验收：no-cache parity、skip/refresh golden、repack/partial completion、branch isolation、abort、final-step
skip仍 clean commit、缓存额外内存和质量/speedup。

当前第一段 reference protocol 已落：feature state 的 identity 包含 request generation、稳定 row、component、
profile、phase及可选 chunk；cross-chunk 复用必须显式选择，CFG 可共享 decision-group但 cond/uncond storage
绝不 alias。state store 对 retained bytes/state 数做 hard-cap LRU并在 replace/evict/abort时释放 ownership。
每 rank 的 statistic/action 通过注入的 consensus provider收敛，任一 rank要求 refresh/full-compute即全组采用，
rank activation不一致 fail closed；peer提升 decision后会回写本地连续 skip计数。GPU feature ownership显式区分
front reference、back reuse与prediction，禁止靠 handle顺序推断。profile oracle覆盖多 transformer/block namespace、
保守 normalized-L1 DBCache probe、SCM累计变化和非等间隔 Lagrange/Taylor外推；policy覆盖 warmup、
force-refresh、threshold、max-continuous-skip、inactive row和 canonical clean re-forward bypass。canonical commit完成后
按 key释放所有 noisy feature并清空 profile/policy state。S13 reference合同已完成；真实 device block capture/reuse、
collective transport、CUDA graph skip lowering以及模型质量/性能仍属于 S13 integration，当前不宣称 production ready。

### S14：loader 与 ModuleTransformPlan

目标文件：`loading/loader.py`、`loading/frontends.py`、`loading/checkpoint.py`、
`backends/sglang/loader.py`、`transforms/*`。

范围：

- 根据 immutable `ExecutionDomainSpec`/loader capability把同一 `ResolvedLoadPlan`分发给
  native OmniFlow frontend或 audited SRT generic frontend；后者复用 SRT checkpoint remap、
  model construct、TP/EP shard和 quant pack/postprocess，不复用其 Engine/Scheduler/model-runner lifecycle；
- 共享开启时，两种 frontend均经 `shared_weight_v2`/MemoryManager的同一
  owner/follower交易加载，
  产出同一 typed `ComponentHandle + SharedWeightManifest + parameter write-set + ready fence`；
  frontend/backend不得拥有独立 storage、registry或 release lifecycle；
- local/HF pinned revision、safetensors index/bin/pt和 component selective load；
- missing/unexpected/duplicate/shape/dtype/tied alias校验；
- load/share -> shard -> quant -> LoRA catalog -> attention/cache instrumentation -> compile -> offload
  的固定 transform顺序；`ModuleTransformPlan`显式标记每个 phase由 frontend还是 common
  transform owner执行，禁止 SRT/native路径重复 shard、quant pack或 postprocess；
- multithread shard load和 startup profile；
- BF16/FP16首批，量化/LoRA/offload/compile只开放已验证 profile。

验收：cold/warm load、GB/s、peak host/HBM、owner/follower、rank failure、transform冲突和 rollback；
同一 synthetic checkpoint经 native/SRT frontend的 parameter name/shard/quant/write-set/handle identity对齐；
SRT frontend屏蔽时 native component可独立加载，故意启用第二 storage owner或重复 transform必须拒绝。

当前 transform contract 已落：`ModuleTransformPlan`是 strict、可 round-trip、可 digest 的 immutable ABI，
严格执行 load/share→shard→quant→LoRA catalog→attention→cache instrumentation→compile→offload→warmup；
每 component/phase只有一个 frontend或common owner，每 component最多一个 forward override，pre-hook按计划顺序、
post-hook逆序 unwind。shared base发布后拒绝 common/LoRA原地 weight write；quant×LoRA、LoRA×compile/cache、
cache×compile、compile×offload、shared×offload必须携带明确的 verified-combination证明。真实 checkpoint
tensor reader、并行 I/O和 transform执行仍属于 S14 tensor/integration。

loader control-plane现也已落：checkpoint manifest固定 resolved root、pinned revision、content/shard digest、
format、tensor shape/dtype/byte range与可选 pinned remote-code digest；同 shard tensor range重叠、越界、重复名、
错误 tied target均拒绝。`ResolvedLoadPlan`按 component prefix精确选择 tensors与 tied aliases，并绑定
execution-domain和 transform-plan digest。frontend registry按 format/shared-weight capability显式选择，回执必须
逐项匹配完整 tensor schema、write-set、tied aliases、component/load spec、backend和 ready fence。
`SglangResolvedLoaderFrontend`仅把该 plan翻译到已审计 generic loader/MemoryManager路径，不接入 SRT Engine、
Scheduler或私有 batch。真实并行 shard读取、native tensor materialize及 transform执行仍属于 integration。

## 4. Vertical slice 与现有模型

### V00：synthetic end-to-end

使用仓内 tiny synthetic DiT/solver/VAE，不依赖任何外部 pipeline。贯通 Role -> program -> scheduler ->
executor -> optional GP -> output，覆盖 batch、abort、stream和故障。它是后续优化的稳定 reference，
但不能替代真实模型 gate。

当前 reference core 已落在 `runtime/orchestrator.py` 与 `synthetic/runtime.py`：接收 canonical
`DiffusionRequest`，按请求选择编译后的 Program/cursor，以 scheduler 按 expanded current rows、current
tokens 和 Q×K预算融合 leaf；DiT与VAE使用两个 execution domain，
`BatchedBackboneForwardPlan`保留每个 request identity/abort token。multi-row归并由 adapter显式完成，
adapter fault只失败目标请求。输出经过frame/byte有界 transport、preview credit和producer→queue ownership
handoff；deadline、queued abort、批内peer存活、不同step compatibility、close cleanup与确定性数值已有测试。
尚未完成的是现有 graph `Role`注册、optional GP page事务、active async leaf断连注入和真实设备 fault；
因此它仍不从`diffusion_v2` package root导出。

### V01：HunyuanImage3

验证 LLM/diffusion共享 base weights、external/self paged prefix、mRoPE/joint span、TP/EP/CFG、edit和
Cache-DiT。该切片关闭 S08/S09/S11 的真实生产合同。

### V02：BAGEL

验证三 branch双 CFG、interval/renorm、atomic joint span、CFG waves和 batch state隔离。

### V03：Lance

先 whole-volume image/video parity，再启用 semantic video chunk、rolling history、incremental decode。

### V04：Cosmos3

验证多轮 external history、video/action/policy route、UniPC、typed control update和 session resume。

### V05：SmolVLA

modality-neutral 单 branch、Euler、action tensor输出。重点验证 causal action suffix、external prefix、
batch/abort/stream和“不自动写 conversation history”。Action Expert 当前 chunk 是 causal，不能复用
视频 diffusion 的双向 semantic-chunk profile。

每个 adapter均独立 shadow/canary；未迁移模型继续走 V1，不能在 V2内部 import V1做 fallback。

## 5. Wan2.2 与 MiniMax-H3 切片

### W00：Wan manifest、layout 与单 DiT golden

- T2V/TI2V model manifest、UMT5、patch geometry、request-local UniPC/FlowMatch Euler和 VAE；
- 固定 seed单卡 BF16 request-mode parity；
- admission estimator和 output合同。

依赖：S01-S07、S10、S14。

### W01：A14B dual-DiT + I2V

- `SelectByTimestepBoundary`；
- high/low独立 guidance/cache/LoRA/weight identities；
- vision/VAE condition、reinject；
- request/step batch和 abort。

依赖：W00、S05、S13。

### W02：Wan parallel/performance

- TP/Ulysses/CFG，随后 Ring/HSDP、A14B transformer PP和 VAE encode/decode parallel；
- optimized attention、compile、FP8/量化、LoRA/offload profile；
- 对齐 Wan性能锚点。

依赖：S11、P00-P03、W01。

### W03：S2V semantic stream

- audio/ref encode、outer clip loop、motion carry transaction；
- 规范 carry 为 committed tail pixel frames + audio/clip cursor；下一 clip重新 VAE encode为 derived
  motion latent，不双写两份 authoritative carry；覆盖 overlap/drop-first/last-trim；
- `pose_video` 在 `PoseDecode/Encode/SlicePose`与逐 clip时序对齐完成前显式 UNSUPPORTED，禁止像
  当前对照路径一样接受后静默使用 zero condition；
- incremental decode/mux、chunk emit、abort/resume；
- 明确 carry artifact与 GP KV的 N/A/适用边界。

依赖：S12、W00。

### W04：VACE/edit 与 distilled profiles

- typed control/VACE blocks、mask/condition reinject；
- DMD/distilled schedule、dual-DiT LoRA；
- Cache-DiT/TeaCache和质量矩阵。

### H00：H3 manifest、task route 与 input contract

- FL2VA/Ref2VA partition、T2VA/FL2VA/Ref2VA route；
- reference limits、durable media artifacts、component placements；
- FL2VA/Ref2VA DiT拥有独立 weight/cache/quant/compile identity；共享 tokenizer/processor、
  Qwen encoder和 video/audio VAE只在 manifest证明 canonical source/layout/dtype/profile等价时 alias；
- encoder/DiT/video VAE/audio VAE load和 shared manifest；跨 checkpoint path/FQN alias依赖 MM-W1。
- `semantic_chunk=false`保持不变；step execution与 identical-layout local batch已由H04开启，
  variable-layout/distributed batch继续独立 gate；同一 request 的 1-N outputs不受 request cap误伤。

依赖：S01、S07、S14、MM-W0；任何跨 checkpoint path/FQN 的 H3-LLM共享另依赖 MM-W1。

### H01：packed joint DiT correctness

- Qwen multimodal artifacts、packed text/video/audio layout；
- document boundary/position/RoPE；
- dual sigma、single distilled branch、anchor reinject；
- 固定 seed single-request BF16 parity。

依赖：H00、S06、S10。

### H02：双 decode、mux 与 stream ownership

- 先实现 video/audio VAE串行 correctness reference，再实现可选并行 lowering并证明数值/所有权等价；
- FPS/sample-rate/channel/timestamp和 A/V sync；
- async materialize、encoded artifact/mux、abort/error。
- 只输出 preview/result/final ownership事件；`semantic_chunk=false` 时不得发 `chunk_committed` 或
  可 resume history。

依赖：S12、H01。

### H03：H3 parallel、offload、cache与quant

- 已完成：native DiT TP=2（attention/MLP/AdaLN/output modulation）、rank-local
  MemoryManager加载、长驻NCCL worker、collective-safe abort、真实checkpoint数值/质量/性能验证；
- encoder TP、DiT Ulysses/HSDP、VAE tile PP；
- DLO/CPU offload；
- Cache-DiT quality profile、FL2VA TeaCache gate；
- eligible DiT与 Qwen3-VL text-decoder linear FP8；Qwen vision/embedding/norm/RoPE、双 VAE和
  指定 FP32 projection不量化；
- 对齐 T2VA/FL2VA/Ref2VA/DLO H100x4锚点。

依赖：S11、S13、S14、P00-P03。

### H04：H3 continuous batch

- 已完成 exact-layout operation/step batch、current-token/physical-row/wait预算、独立 RNG/solver、
  peer abort和 batch/serial tiny numerical parity；
- 待完成 variable reference packed batch、stable row/cu_seqlens隔离与 distributed collective batch；
- `semantic_chunk=false`保持不变，continuous step batch不等于 semantic media chunk/resume能力。

## 6. Platform 前置任务

这些任务属于 OmniFlow公共 SRT common/worker bootstrap 或 MemoryManager/loader，不在
diffusion_v2复制实现：

### SRT-F0：stable external-forward seam

若当前 vendored/pinned SRT没有稳定的通用 leaf-forward入口，在 SRT common/vendored 层实现一次，
而不是在 diffusion_v2 或每个 model adapter各写一份 scheduler bypass：

- 输入只包含 backend-neutral tensors、position/attention layout、非 owning `PagedKVViewRef`、group refs、
  component/quant profile和 output spec；不接收 V2 request state，也不要求调用方构造 SRT
  `Req/ForwardBatch`；
- SRT common内部可以把规范输入 lower成其私有 forward metadata并调用通用 model/module/layer，但不得
  创建 Scheduler/Engine、分配/发布/free token/KV page或修改 req-to-token table；
- API明确 version/schema、supported layout/quant/group capability、stream/fence和 error contract；
  `SglangExecutionBackend`只依赖该版本化 ABI；
- 提供 native tensor oracle、TP/EP/MoE collective parity、GP non-owning page-view越权拒绝、并发 leaf
  invocation和 SRT upgrade compatibility tests；锁定版本升级时 CI同时跑旧/新 ABI fixture，未知版本
  readiness fail-fast，不能 silent lower。

S07C以本任务为前置；seam可以由非 diffusion调用方复用，但不能引入 diffusion lifecycle/solver/cache
语义。

### MM-W0：现有共享接口集成验证

- 只验证 exact-same resolved checkpoint realpath、source/target FQN、constructor/load/postprocess profile、
  dtype/quant和 TP/EP shard/layout；不在 W0 声称支持跨路径或 rename alias；
- 使用现有 `acquire/release_device_load_lock` 与 ready-aware `alloc/mark`路径；V2禁用不检查 READY
  state 的 direct `get_shared_weight`绑定；
- loader显式产出 parameter write-set和 schema；owner逐 parameter CUDA copy完成并通过 ready fence后才
  mark，checkpoint sentinel最后发布；follower在同一 per-device lock下串行 meta build/bind/load/
  postprocess/backfill，READY前不得 warmup；
- 验证 LLM与 V2 loader在 exact-same profile下的命名、TP/EP packed shard、constructor参数、write-set、
  storage alias、只读语义，以及 owner/follower超时和 MM stop生命周期。

这是 S09 的 M1前置。其中 ready-aware `alloc/mark`和 device load lock沿用现有协议；现有接口没有
跨进程 CUDA device-ready fence，因此“copy完成后才 READY、follower等待 fence”是 MM-W0 必须交付的
小平台补丁（可先用 startup-only device synchronize，后续升级 typed event/fence），不能写成仅验证
既有能力。direct-get禁用、显式 write-set和串行 follower build同步修正在公共 loader路径。

### MM-W1：`SharedWeightManifest`

- key加入 resolved source、checkpoint revision/content digest、canonical source tensor、target FQN/
  component alias、constructor/load profile、write-set version、dtype/quant、TP/EP shard和
  postprocess/packing version；
- server cache hit校验完整 manifest、shape/dtype/layout；跨路径/rename共享只有 manifest提供可审计的
  source tensor等价证明时成立；
- handle携带 object generation/base-weight epoch和 READY fence；显式 state查询，ready-aware bind/get
  只返回 fence已满足的对象；
- 为 H3 Qwen encoder与 LLM跨路径 alias，以及同 checkpoint不同 adapter路径提供等价性证明。

### MM-W2：owner failure 与 poison/retry

- device lock TTL/liveness与单调 fencing token；每个 allocation/load transaction绑定 object
  generation/base-weight epoch，所有 mark/poison/release都校验 fence，旧 owner迟到 ACK不得把新对象
  标成 READY；
- loading owner死亡检测、poison和新 generation接管；retry必须分配/选择新 generation，旧 handle和
  CUDA ready fence永久失效；
- client检查 mark/release ACK，rank/load transaction失败原子 poison，不能留下永久等待对象或让
  部分 rank进入 readiness barrier。

### MM-W3：weight handle/lease/refcount/lifecycle

- typed weight handle包含 manifest digest、object generation/base epoch、fencing token、device/storage
  identity和 ready fence；
- executor read lease、refcount、release/evict、owner迁移和 quiescence；lease获取/释放均校验 generation，
  stale handle不得延长或释放新 generation；
- base weight epoch与 online update transaction；新 epoch publish前旧 lease继续可读，切换后 cache/
  compile identity统一失效，旧 storage仅在 quiescence后回收；
- 具备本任务后才允许 shared×offload/sleep/dynamic release/update。

跨节点不是 CUDA IPC共享；若需要，另立 remote weight distribution/copy任务，不能把单机 alias描述成
跨节点 zero-copy。

## 7. 性能切片

### P00：benchmark harness 与 baseline schema

- request corpus、hardware/runtime/checkpoint identity；
- E2E/TTFC/stage/step/chunk、throughput、HBM、scheduler、collective、cache、output指标；
- SGLang/vLLM-Omni/V1/V2同配置 runner和结果归档；
- per-adapter `PERF_BASELINE.yaml`及回归阈值。

### P01：optimized attention registry

- 先 FlashAttention/公开稳定 dense backend；
- varlen/piecewise/block-causal capability和 reference parity；
- 再按模型收益增加 Sage/Ring/sparse backend；
- 记录 kernel选择、fallback、workspace、numerical/quality结果。

### P02：regional compile 与 CUDA graph

- repeated block regional compile；
- bucket key、warmup/recompile/cache hit和 capture memory；
- Cache-DiT instrumentation/parallel/offload组合校验；
- CUDA graph只覆盖固定 step/chunk region。

### P03：async output、loader和 offload overlap

- D2H/decode/encode/mux与下一 tick overlap；
- multithread/stream load；
- layer/DLO prefetch与 compute overlap；
- side-stream fence、pinned bytes、stall和 abort cleanup。

### P04：稀疏/近似和低比特 profile

- TeaCache/MagCache/StepCache；
- sliding tile/VSA/SLA/SageSLA/SVG2/Rainfusion/skip-softmax等按模型适用性接入；
- FP8/INT8/MXFP8/MXFP4/AutoRound等 component profile；
- 每项都需要 quality policy，不能只测速度。

## 8. Merge 与发布门槛

每个切片 PR 必须包含：

- 设计/requirement ID链接；
- config/capability/fail-fast行为；
- unit/integration测试和至少一个 failure path；
- 新资源的 ownership/finally cleanup；
- metrics/tracing字段；
- 若改变数值或性能路径，提供固定 seed parity和 benchmark；
- `git diff --check`、forbidden-import gate和相关测试通过。

模型 cutover 还必须：

- 旧 V1与 V2黑盒 A/B；
- request、mask/layout、latent、output、abort和 error parity；
- 目标并行/cache/quant/offload组合真实硬件通过；
- 性能达到 `ALIGNMENT_REVIEW.md`门槛；
- 12h稳定性没有 page/tmp/cache/output/weight handle增长；
- rollback只切 graph配置，不要求卸载或覆盖用户数据。

## 9. 建议立即开始的前三段代码

1. **第一段：S00 + S01**。建立 package、forbidden-import gate、config/identity/artifact/request/
   capability合同；不启动 engine，也不触碰 V1。
2. **第二段：S02 + S03 的最小子集**。只实现 linear/conditional/loop/transaction reference
   interpreter和 synthetic trace，先冻结 program ABI。
3. **第三段：S04 + S05 的最小 scheduler**。实现 request-local abort、exact terminal和
   extend-token packing；先用 synthetic invocation证明 batch生命周期，再接 GPU/model。

完成这三段后再并行启动 S08（GP）、S09（共享权重）、S10（attention）和 S12（stream），可以
显著降低多人同时修改同一核心合同的冲突。
