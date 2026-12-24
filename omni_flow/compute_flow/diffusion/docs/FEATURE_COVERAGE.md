# Diffusion V2 功能覆盖矩阵

本文件是 V2 的需求账本。它覆盖：

1. `omni_flow/compute_flow/diffusion/docs/GENERATE_IMAGE_INTERFACE.md` 的全部规范；
2. 现有 diffusion 公共行为和五个真实 example；
3. 对同类系统进行功能审计后确认的生产能力。

审计只用于确认“需要什么”，不构成外部 diffusion 源码的依赖或迁移许可。V2 不导入、继承、
vendor 或复制 `sglang.multimodal_gen`、vLLM-Omni diffusion 实现。唯一例外是
`backends/sglang/` 叶子 adapter 可按版本 allowlist 复用 SGLang SRT 的通用 module forward、
启动期 process-group/parallel-state、TP/EP/MoE、loader、quant 和 operator；该例外不包含任何
diffusion pipeline，也不把 SRT request/scheduler/cache ownership 类型带入 V2 ABI。

## 1. 状态说明

| 标记 | 含义 |
|---|---|
| M0 | 合同、配置、dependency gate、golden 和 correctness specification |
| M1 | runtime GA 硬合同；每个 adapter 按其适用子集独立通过切换 gate |
| M2 | 生产性能与生态完整性 |
| M3 | 更大规模和扩展能力 |
| Platform | 已由 OmniFlow 公共层提供，V2 只集成，不重复实现 |
| Model | 由每个 model adapter 实现并声明 capability |

M2/M3 表示交付顺序，不表示可以永久遗漏。若某个模型不具备某项能力，必须在
capability/config validation 中明确拒绝，而不是静默失效。

### 当前实现快照

截至 2026-08-23，公共 runtime 已具备：current/extend-only admission、bounded
continuous rendezvous、padding-free 变长 layout packing、TP/SP/CFG/EP topology 与正交
torch process mesh、rank-convergent per-row abort、regional compile、bounded exact-shape
CUDA Graph、INT8/FP8 post-load quantization、module/layer CPU offload、以及双向 chunk +
causal history 的 semantic chunk transaction/executor。GlobalParameter/MemoryManager 仍是
权重与 page-KV 的唯一 owner；runtime 不新增 allocator。

MiniMax-H3 已接入其中适用的 TP、SP、TP×SP、local/distributed variable-layout step batch、
CUDA Graph、量化、offload、Cache-DiT、abort 和 semantic chunk graph stream。H3 checkpoint
是 CFG-distilled dense DiT，因此 CFG parallel 与 EP/MoE 对该模型为 N/A，而不是公共能力缺失。
全模型质量/吞吐门禁与“runtime 是否存在”分开记录；没有实测报告的 profile 不宣称加速。
shared-weight × offload 在 MemoryManager 提供 residency lease/refcount 之前继续 fail-fast，
防止 module rebinding 后 owner 仍占用 GPU storage。shared-weight × torchao quantization 已通过
公共 final-weight protocol 接入：外层 tensor-subclass 只提供布局，packed data/scale/zero-point
叶子由 MemoryManager shared-weight pool 发布，follower 在 meta 上恢复布局后直接绑定叶子，
不重复加载 dense checkpoint。量化 profile、packed schema 和 TP/EP shard identity 均进入共享
名称。Weight-only 与 dynamic-activation 的 INT8/FP8 wrapper 均通过相同递归协议；flatten
metadata 使用跨进程稳定编码，不能把函数地址或其它进程局部 identity 写入 MM key。

## 2. 硬性需求索引

| ID | 需求 | 里程碑 |
|---|---|---|
| DIF-ARCH-001 | V2 diffusion runtime 完全由 OmniFlow 实现 | M0/M1 |
| DIF-ARCH-002 | 保留外部 `DiffusionRole`，删除内部 `PipelineStage` 链 | M1 |
| DIF-ARCH-003 | 与 LLM 共用资源底座，使用独立 diffusion scheduler | M1 |
| DIF-EXEC-001 | 每个 leaf operation 绑定 immutable `ExecutionDomainSpec`，backend/version/capability 在 readiness 求交 | M0/M1 |
| DIF-EXEC-002 | SGLang SRT 只作为版本锁定 leaf backend；core 与 model adapter 不依赖其私有 runtime 类型 | M0/M1 |
| DIF-PROGRAM-001 | `DiffusionProgram` 完整表达 sequence/parallel/join/conditional/map/nested-loop/transaction | M0/M1 |
| DIF-PROGRAM-002 | typed operation 声明 artifact/effect/batch/parallel/cache/abort/stream 合同 | M0/M1 |
| DIF-PROGRAM-003 | inline/colocated/external component binding 语义等价，core 不依赖外部 stage runtime | M1 |
| DIF-KV-001 | GlobalParameter/MemoryManager 是 paged KV 唯一物理 owner | M1/Platform |
| DIF-KV-002 | external/self prefix、COW、branch scratch、pre-publish cleanup/commit/quarantine | M1 |
| DIF-KV-003 | causal history + model-declared current-chunk visibility | M1 |
| DIF-KV-004 | executor 只消费 GP 签发的 non-owning `PagedKVViewRef`；不得 allocate/COW/publish/free 或延长 lease | M1/Platform |
| DIF-BATCH-001 | 以 current query/extend `max_total_tokens` 为主 packing budget，并独立限制 running/rows/pages/workspace | M1 |
| DIF-BATCH-002 | request fused batch 与 step continuous batch | M1 |
| DIF-PAR-001 | TP、SP、CFG 及 TP x SP x CFG | M1 |
| DIF-ABORT-001 | request-scoped abort，所有状态和 rank 一致 cleanup | M1 |
| DIF-CACHE-001 | Cache-DiT 与 batch、step/chunk stream、TP/SP/CFG 可组合 | M1 |
| DIF-WEIGHT-001 | LLM/diffusion 权重物理共享；base epoch/adapter-set/quant identity 分层 | M1 |
| DIF-STREAM-001 | preview、durable chunk、final 的有界 async stream | M1 |
| DIF-MODEL-001 | 覆盖五个现有 example 的全部输入/采样/输出能力 | M1 |
| DIF-OPERABILITY-001 | metrics、trace、health、warmup、fault cleanup | M1/M2 |
| DIF-KERNEL-001 | reference operator 全覆盖，optimized backend capability/numerical gate | M1/M2 |
| DIF-OUTPUT-001 | latent/noise/trajectory/timestep/decoded/log-probs 使用 typed、budgeted output，不用无 schema dict | M1 contract/M2 runtime |

## 3. 现有 Generate Image 文档逐项覆盖

### 3.1 两类前缀执行方式

| 旧规范 | V2 归属 | 要求 | 里程碑 |
|---|---|---|---|
| DiT self-prefill | `BranchInput(prefix_mode=recompute_*)` | 第一次完整 forward，可选发布 branch-owned static prefix；后续只算 dynamic suffix | M1 |
| LLM prefill 后复用 cond KV | `BranchInput(prefix_mode=external_kv)` | 使用 typed `PrefixCacheRef`，验证 fingerprint 和完整 page residency | M1 |
| cond external + uncond recompute 安全基线 | model adapter + page plan | 作为所有 classical CFG 模型的 correctness fallback | M1 |
| diffusion-owned cond/uncond prefix | branch cache plan | 两条独立 identity/slots；不能将 uncond 指向 cond 可写页 | M1 |
| LLM 同时发布 cond/uncond | external prefix list | 仅在两条 ref 各自完整且兼容时启用 | M2 |

### 3.2 统一逻辑序列与 BranchInput

每个 branch 必须统一建模为：

```text
full sequence = static prefix + dynamic suffix
```

覆盖以下 prefix modes：

- `none`；
- `external_kv`；
- `recompute_ids`；
- `recompute_embeds`。

`full_input_embeds` 不能替代结构 IDs；若没有 IDs，adapter 必须提供等价、完整、可验证的
segment/scatter/layout metadata。cond/uncond/N-branch 都使用同一个数据结构。

### 3.3 旧字段到规范合同的映射

| 旧字段 | V2 字段 | 校验/行为 | 里程碑 |
|---|---|---|---|
| `dynamic_input_ids` | `branch.dynamic_input_ids` | rows 与 CFG branch、patch 数、输出 shape 一致 | M1 |
| `vae_latents` | `ConditionInput.tensors[vae_embeds]` + `media_shape`/metadata | 保留每图边界、hidden size、有效 token 数 | M1 |
| `vit_spatial_shapes` | `ConditionInput.tensors[vit_embeds]` + `media_shape`/metadata | 与 prompt image run 一一对应 | M1 |
| `vae_spatial_shapes` | `ConditionInput.tensors[vae_embeds]` + `media_shape`/metadata | 与 VAE run 和 latent token 数一致 | M1 |
| `image_embeds` | `ConditionInput.tensors[vit_embeds]` | 支持 padding，但有效 shape 不得猜测 | M1 |
| `full_text_ids` | `branch.full_input_ids` | 兼容别名只在 Role boundary 解析 | M1 |
| `full_text_emb` | `branch.full_input_embeds` | 可选 lookup 优化；必须绑定 base epoch/adapter-set/quant identity | M1 |
| `prompt_input_ids`/`prompt_embs` | cond branch IDs/embeds | 与 `full_text_*` 统一 canonicalize，冲突字段拒绝 | M1 |
| `prompt_uncond_input_ids` | `uncond.full_input_ids` | classical CFG 独立 branch | M1 |
| `prompt_uncond_embs` | `uncond.full_input_embeds` | 默认不传；仅 benchmark 证明收益后启用 | M1 contract/M2 optimization |
| `diffusion_params` | `DiffusionSamplingParams` | typed validation；未知字段按 model schema 处理 | M1 |
| `history_info` | `CacheContext.history` | logical history/snapshot，不作为 KV page identity | M1/Platform |
| `kv_cache` | `CacheContext.paged_kv` | GlobalParameter physical pages | M1/Platform |
| `prefix_len`/`session`/`rid` | request/cache identity | 校验 session/request generation，不参与伪 token hash | M1 |
| `prefill_kv_len`/`prefill_max_new_tokens`/`cond_input_ids` | legacy prefix plan aliases | 只在兼容 adapter 归一化，不能流入 model op | M1 |
| `publish_policy` | branch cache policy | `none | request | session`，默认不授予 history writer | M1 |

旧字段别名必须集中在一个兼容 adapter，不能散落到 model forward/solver/cache 层。兼容层还要
规范 JSON rows、list/tensor、int32/int64 IDs 和 JSON/dict sampling params；同一语义的多个字段
同时出现且不等价时 fail-fast。`history_info`/`kv_cache` 由 Role lifecycle 解析成 runtime binding，
不序列化进 `DiffusionRequest`。

### 3.4 场景矩阵

以下组合均为 M1 必测：

| 输入 | Guidance | Prefix owner | 条件媒体 |
|---|---|---|---|
| T2I | GS=1 | self-prefill | 无 |
| T2I | classical CFG | self-prefill cond + uncond | 无 |
| TI2I/edit | GS=1 | self-prefill | 单图/多图 VAE + ViT |
| TI2I/edit | classical CFG | self-prefill branches | 单图/多图 VAE + ViT |
| T2I | GS=1 | external cond KV | 无 |
| T2I | classical CFG | external cond + independent uncond | 无 |
| TI2I/edit | GS=1 | external cond KV | embedded-in-prefix 或显式 media |
| TI2I/edit | classical CFG | external cond + independent uncond | branch-specific layout |
| T2I/TI2I | distilled CFG | single/distilled branch | guidance 作为模型输入，不自动造 uncond |

### 3.5 多图合同

V2 不另建 `ConditionImage`。图片统一使用
`ConditionInput(modality="image")`，其中 `condition_profile_ref` 绑定 adapter 的严格
schema/validator，`NamedTensor` 承载 VAE/ViT embeds。合同保留：

- `condition_id`（兼容层从旧 `image_id` 归一化）；
- `prompt_run_index`；
- VAE embeds + shape；
- ViT embeds + shape；
- separator/layout metadata；
- 可选 flat offsets/lengths。

硬约束：

- 多个容器顺序与 prompt image runs 一致；
- VAE/ViT token 数、shape、placeholder 数精确匹配；
- separator 不得被 embedding scatter 覆盖；
- VAE/ViT 图片集合不一致时必须有显式 mapping；
- 禁止从 flat tensor 或方形假设恢复边界。

### 3.6 PrefixCacheRef、history 和 cache key

`PrefixCacheRef` 必须包含 owner/session/request/branch/prefix length、完整 content digest、独立的
prefix token-ID digest、layout/generation identity。external miss 只有显式声明 recompute 才能
携带 fallback；fallback 的完整 content digest 与 prefix token-ID digest 必须分别匹配引用，
embeddings 还必须通过 metadata 中的 token-ID digest 绑定对应 IDs。完整 fingerprint 见
[DESIGN.md](DESIGN.md#94-prefix-compatibility)。

覆盖的 history 信息：

- input hash rows；
- 可选 input IDs/embeddings；
- namespaced compact model metadata；
- block boundaries、media shapes、position/mask reconstruction data；
- session total length/commit generation。

读取顺序：strict plan -> exact snapshot -> plan revalidation -> semantic hash -> KV content IDs。

命中规则：

- hash 命中但 slot/provider 不在：miss/fail closed；
- slot 存活但 semantic layout/base/adapter/quant generation 不匹配：禁止复用；
- source/local topology 不同：禁止直接 local zero-copy；现有 `LayoutMeta` 支持时走 GP demand
  transfer/reshard，不支持时才 fail closed；
- external KV 不兼容时只允许显式 recompute fallback；
- cond/uncond cache ref 不得指向相同可写 slot；
- image content/shape/layout/mRoPE 都进入 key。

### 3.7 Compact metadata 与 atomic prefill ranges

- model adapter 生成 namespaced compact metadata；
- metadata 和 history 数据通过现有 append path 提交；
- `joint_full`/full-current ranges 编译为 typed attention atoms；
- execution prefill seam 只能在 atom 边界；
- 单个 atom 大于配置上限时 admission fail-fast，或使用专用正确算法；
- attention backend 只消费编译后的 layout，不二次解释 session metadata。

### 3.8 统一接口与边界校验

graph ABI 与 core ABI 分层：

```text
DiffusionRole.generate[_image](RequestMeta, input_params) -> legacy/projected async frames
DiffusionEngine.submit(DiffusionRequest) -> AsyncIterator[DiffusionEvent]
DiffusionEngine.abort(RequestKey, request_generation, reason) -> AbortResult
```

兼容入口：

- `generate_image` -> request adapter -> `generate`；
- `cancel_generate_image` 和 `cancel_generate` -> 同一个 abort token。

legacy output projector 只把兼容的 `result_ready/final` 投影成现有 tuple，例如 latent handle、
latent summary/tensor 和 decode metadata；`progress/preview/chunk_committed` 不得误送给旧 VAE
consumer。legacy abort 保持“不产出业务结果”，`aborted/error` 由 graph control/error path 消费，
不能伪装为普通数据 frame。

denoise 前一次性验证：prefix mode/字段唯一、prefix 完整、embeds/IDs 对齐、CFG rows、
multi-image shape、branch isolation、output geometry、model capabilities 和 feature combination。

### 3.9 Prefix 演进路线

文档中的重构顺序全部保留为测试场景：

1. cond external + uncond recompute；
2. diffusion-owned uncond prefix；
3. diffusion-owned cond self-prefill prefix；
4. 可选 LLM-owned cond + uncond；
5. embeddings 传输只有 profile 证明收益才启用。

每个阶段覆盖 T2I/TI2I、GS=1/classical/distilled CFG、单/多图、hit/miss/provider
释放/layout mismatch、diffusion restart 后 cache 存活/失效。

### 3.10 Stage/phase 行为到 Operation DAG 的覆盖

下表只记录同类系统和现有 example 暴露出的行为需求，不迁移其 stage 类或运行时结构：

| 被审计到的 stage/phase family | V2 表达 | Owner/边界 | 里程碑 |
|---|---|---|---|
| input validation、resize、normalize | `Validate`/`Normalize` operation | compiler 插入系统 gate；model 提供 schema | M0/M1 |
| text encoder、tokenizer、connector/projector | condition operations，可 `ParallelRegion -> JoinRegion` | Model；inline/colocated/graph binding | M1 |
| image/audio encoder、VAE encode | typed media-condition/latent-encode operations | Model；多个 encoder 可并行或 optional | M1 contract，模型按需 |
| latent/noise preparation | `LatentInit`，独立 output/branch RNG stream | Model + engine RNG | M1 |
| timestep/sigma/scheduler preparation | `SchedulePrepare`，state 存 request/chunk | Model/Solver | M1 |
| standard、DMD、causal denoise | `LoopRegion(step)` 内 cache-plan/forward/guidance/solver | Model + V2 Engine | M1 |
| semantic chunk、history、clean re-forward | `LoopRegion(chunk)` + `TransactionRegion` | V2 cache transaction；model 声明 visibility/commit | M1 |
| CFG replicated/main-rank/branch-parallel | `Map/ParallelRegion` + `OperationParallelContract` | V2 parallel runtime | M1 |
| optional img2img/edit/refinement path | validated `ConditionalRegion` | predicate 只能读规范 request/capability | M1 |
| two-stage、coarse-to-fine、upsample/re-noise | 多个 denoise regions 之间的 latent transform | Model；同一 request/program cursor | M1 structural，adapter 按需 |
| component/LoRA profile switch | `ExecutionProfileSelect`，不原地 merge shared base | loader/adapter handle + program | M1 contract/M2 LoRA |
| pyramid refinement | `LoopRegion(refinement_level)` 嵌套 `LoopRegion(step)` | Model + scheduler | M1 structural/M2 model |
| dual-transformer by timestep/task route | `SelectByTimestepBoundary`/`RouteByTask`，component state独立 | Wan/H3；不是 token-routing EP | M1 structural，模型按需 |
| true MoE/EP、multi-tower audio-video | expert forward或 parallel branches + typed bridge/join | Model；EP/TP/SP contract显式声明 | M1 structural，模型按需 |
| hybrid AR-prefix/understanding + diffusion | typed external-prefix bind/prefill/extend 或委托 LLM Role 的 operation/boundary | Model + existing LLM Role；不复用 token scheduler | M1 structural，adapter 按需 |
| heterogeneous task route/early return | `ConditionalRegion` + typed terminal path | image/video/audio/action/policy/latent bypass 均验证 exactly-one terminal | M1 |
| multiple outputs/layered result | `MapRegion(output/layer)` + stable output identity/RNG | serial/fused lowering 结果一致 | M1 |
| per-step control/condition reinject | typed control operation + interaction boundary | 只在声明的 step/chunk/phase safe point 应用 | M1 structural，adapter 按需 |
| VAE decode、chunk decode、codec/vocoder | decode operations，可 incremental/map/parallel | Model；inline 或 graph output binding | M1 VAE，M2 codec/vocoder |
| postprocess、mesh extract、paint、export/save | namespaced postprocess/export operation | Model；external I/O effect 必须声明 | M3，除非首批模型需要 |
| graph fan-out/fan-in、dynamic route、跨进程 stream | OmniFlow graph/Role；program 只声明 typed boundary | Platform，不复制进 V2 engine | Platform |
| abort、timeout、publish/pre-publish cleanup/quarantine、terminal | compiler 自动插入的 system operation/guard | V2 Engine；model 不能覆盖 | M1 |

覆盖标准不是“存在同名 operation”，而是 program validator、request-local cursor、batch scheduler、
parallel binding、abort/error path 和 numerical golden 全部可执行。模型特有多阶段不得退化为一个
不可中断的 monolithic handler，否则 step batch、stream 和 abort 能力视为未覆盖。

### 3.11 Execution domain、SRT 复用与 GP view 边界

每个 executable operation 在 readiness 前解析为 immutable `ExecutionDomainSpec`。它只描述
leaf execution，不拥有 algorithm route、request state、scheduler、solver 或 cache lifecycle。digest
至少覆盖：

- backend ref 与 pinned version、forward ABI/schema version、component/weight identity；
- `ProcessGroupPlan` 中的 TP/EP/MoE/SP/CFG/DP/PP/HSDP/VAE group refs；
- artifact、tensor/attention layout、dtype、weight/activation/KV/feature/collective quant domains；
- loader/shared-weight、operator/kernel、compile、offload、residency 和 Cache-DiT instrumentation
  capability；
- batch、workspace、output budget 与支持的 fallback policy。

请求只能携带 domain ref；不携带或动态创建 backend 私有对象。readiness 的结果必须是
`model manifest ∩ operation contract ∩ backend/version ∩ kernel ∩ topology ∩ platform ∩ profile`，
并固化到 domain digest。版本不在 allowlist、forward ABI digest变化或 capability求交失败时拒绝
readiness；只有配置显式选择并已预编译的 native fallback domain才可回退，不能在一次 forward
中途换 backend。

复用/自研矩阵：

| 能力 | 决策 | 强制边界 |
|---|---|---|
| SRT 通用 model/module forward、layer/operator | 复用 | 仅 `backends/sglang/` leaf adapter；输入输出是 V2 typed plan/artifact |
| SRT distributed bootstrap、parallel-state、process groups | 复用 | 只在 worker startup按唯一 `ProcessGroupPlan`创建/绑定并导出 `GroupSpec`；request path禁止 init/new group |
| SRT TP linear/embedding、EP/MoE routing/collective | 复用 | 只在 domain声明的 topology/dtype/layout/collective signature内调用；V2仍拥有 batch与 abort收敛 |
| SRT loader、checkpoint reader、quant、通用 fused operator | 复用 | 位于 OmniFlow load/MM transaction与 `ModuleTransformPlan`内；不得另建 weight registry、epoch或 lifecycle |
| native PyTorch correctness forward与 SRT缺失的 CFG/SP/typed-mask/cache/chunk special op | V2实现 | 与 SRT leaf做 numerical/collective parity；不通过私有 runner绕行 |
| `sglang.multimodal_gen` pipeline/stage/solver/cache/runtime | 禁止 | 不 import、不复制、不作为 fallback |
| SRT `Req`/`Scheduler`/`ForwardBatch`/私有 `ModelRunner` request seam | 禁止 | `BackboneExecutor`只接收 V2 `BackboneForwardPlan + ExecutionDomainSpec` |
| SRT `RadixCache`/`ChunkCache`/token-to-KV pool/page allocator | 禁止 | 不进入 request、prefix、page-table或释放路径 |
| program/compiler/cursor、scheduler/admission、CFG/solver、abort/stream/output、GP transaction、Cache-DiT | V2实现 | 生命周期和语义 owner 始终是 V2/OmniFlow |
| GlobalParameter allocation/COW/publish/history/free、MemoryManager shared storage | Platform复用 | GP/MM 是 page/weight物理 owner；V2只使用公共 transaction/lease接口 |

`GlobalParamKVBinding` 向 executor 签发 non-owning `PagedKVViewRef`。view 至少携带 GP tensor handle、
本 rank slot/page table、logical ranges、page size、layer/head/head-dim layout、storage dtype、KV quant
scheme/scale refs、access mode、provider/layout generation、lease token和 ready/completion fence。executor
只能在获批的 immutable-read或 scratch/commit-write spans上 gather/read/write；不得 allocate、COW、
publish、free、改 page table、延长 lease或把 view缓存在 invocation之外。SRT leaf kernel只有在能够直接
消费该 view 的稳定 external-forward ABI时才标记支持；禁止把它包装成第二套 Radix/Chunk cache或
req-to-token table。

## 4. 完整生产能力矩阵

### 4.1 API、modality 和模型集成

| 能力 | 目标 | Owner | 里程碑 |
|---|---|---|---|
| modality-neutral `generate` | image/video/audio latent/action/tensor | V2 Role/contracts | M1 |
| legacy `generate_image` | 无行为回归的兼容 adapter | V2 Role | M1 |
| T2I/I2I/TI2I/edit | 文本和多图条件 | Model | M1 |
| T2V/I2V/TI2V/video edit | 可变 `4k+1`/model-specific frame geometry | Model | M1 |
| policy/forward/inverse world model | action 输入/输出和 rolling history | Model | M1 |
| audio/joint audio-video diffusion | codec/vocoder、联合或独立 latent/schedule | Model | M2 |
| 3D/mesh/texture generation | shape/paint/export typed operations | Model | M3 |
| multiple outputs per request | 独立 seed/RNG/output identity | V2/Model | M1 |
| model capability manifest | 不靠方法存在性猜能力 | V2 | M0 |
| registry/out-of-tree plugin | lazy registration、明确 override | V2 | M1 |
| component bindings | inline/colocated/graph input-output/component port 规范 artifact 等价 | V2/Model/Platform | M1/M2 |
| pre/post processor registry | model-specific typed hooks | V2 | M1 |
| frame interpolation/upscale | postprocess extension | Model | M3 |

### 4.2 执行、batch 和 lifecycle

| 能力 | 要求 | 里程碑 |
|---|---|---|
| immutable `DiffusionProgram` | stable digest/version；readiness 前 compile/validate | M0/M1 |
| structured regions | sequence/parallel/join/conditional/map/nested-loop/transaction | M1 |
| typed operation/effects | artifact、batch、parallel、cache、abort、stream、resource 合同 | M0/M1 |
| immutable `ExecutionDomainSpec` | backend/version/component/group/layout/quant/cache/compile/offload capability digest | M0/M1 |
| backend version/capability gate | allowlist + forward ABI probe + capability求交；未知版本/组合 readiness fail-fast | M0/M1 |
| typed leaf forward | 仅 `BackboneForwardPlan + ExecutionDomainSpec + PagedKVViewRef`；禁止 backend Req/ForwardBatch | M1 |
| request-local program cursor | region/iteration/op 可恢复，不进入共享 adapter | M1 |
| system guard injection | model 不能删除 abort、GP transaction、terminal/cleanup | M1 |
| complete-request execution | 与 step primitives 共用实现 | M1 |
| request fused batch | 兼容请求一次完整 forward | M1 |
| single-request step execution | 每 step 可 abort/emit | M1 |
| step continuous batch | states 动态加入/完成/移除 | M1 |
| operation continuous batch | 不同请求仅在兼容 leaf op 合批；支持不同 program cursor | M1 |
| algorithm parallel/fan-in | 独立 condition/branch/decode operations 并行，typed join | M1 |
| semantic chunk execution | chunk 内 denoise、clean commit、跨 chunk causal | M1 |
| token-budget batching | `max_total_tokens` 只计当前 query/extend；stream 只计 current chunk | M1 |
| secondary admission | optional request/row cap + KV pages/attention-work/latent/cache/workspace/output bytes | M1 |
| burst coalescing | 有界 `batch_wait_ms` | M1 |
| fairness/priority/deadline | 有界兼容扫描、session 保序 | M1/M2 |
| deterministic RNG | 与 batch 重排、peer abort、rank 一致 | M1 |
| one lifecycle owner | engine 管理 admitted -> terminal | M1 |
| graceful shutdown/drain | 停 admission、清 running/output/resources | M1 |
| session reset/close/TTL/LRU | chunk/world sessions | M1/M2 |
| prompt/control update baseline | Cosmos/current adapter 所需 chunk-boundary apply、event ID 去重 | M1 |
| generalized interaction schema | 任意 model-specific typed control 与迁移/回放 | M2 |

### 4.3 Cache

| 能力 | 要求 | 里程碑 |
|---|---|---|
| attention paged KV | 现有 GlobalParameter owner，不另建 allocator | M1/Platform |
| non-owning `PagedKVViewRef` | GP lease下的 handle、pool capacity/layout、page table、per-range access、generation/fence；executor无 ownership 方法 | M1/Platform |
| immutable prefix | full-hit/fail-closed、fingerprint | M1 |
| residual-page COW | partial logical prefix 安全续写 | M1 |
| branch/current scratch | 独立 tmp owner，never publish noisy KV | M1 |
| clean chunk commit | bypass acceleration 的 canonical full forward -> fence -> KV ACK -> history ACK -> cursor | M1 |
| rolling window/sink | chunk-boundary eviction | M1/M2 |
| static cross-attention KV | named cache role和独立 invalidation | M2 |
| prompt embedding cache | encoder/weight-aware key、LRU | M2 |
| async cache prefetch | 仅性能优化，demand path 始终正确 | M2 |
| attention KV quant | storage dtype、scheme/scale/group/layout进入 view与fingerprint；writer/kernel/quality全通过才启用 | M1 contract/M2 runtime |
| Cache-DiT DBCache | block residual、warmup、threshold、forced compute | M1 |
| Cache-DiT TaylorSeer/SCM | 同一 request-local backend contract | M1/M2 |
| Cache-DiT x stream | request/chunk/branch state，不与 step 互斥 | M1 |
| Cache-DiT stable identity | output/branch `BatchRowKey`、step generation、backend/model/block topology version | M1 |
| Cache-DiT lifecycle/budget | repack、finish/end、refresh、evict、fenced release；默认 chunk-boundary reset | M1 |
| TeaCache/MagCache/StepCache | 同一 acceleration protocol | M2 |
| TeaCache calibrated profile | component/variant/schedule/steps/CFG-specific coefficient、threshold和skip window；缺 profile 时 enable必须 fail-fast | M2/Model |
| cross-request generated-chunk reuse | 仅 exact canonical content fingerprint | M3 |

### 4.4 Parallelism

| 能力 | 要求 | 里程碑 |
|---|---|---|
| TP | weights/heads/KV shard、rank-symmetric plan | M1 |
| SP Ulysses | pad/mask/position/atomic range 正确变换 | M1 |
| SP Ring | Wan等长序列性能 profile；mask/kernel/shape组合显式 gate | M2 |
| SP AllGather-KV/hybrid扩展 | backend capability和通信收益证明 | M3 |
| CFG serial/parallel/auto | degree 1/2/N、branch waves | M1 |
| TP x SP x CFG | all-rank abort/cache/commit 一致 | M1 |
| injected GroupSpec | graph 注入 handles；禁止 request path 二次 init/new_group | M1 |
| startup `ProcessGroupPlan` | SRT已有 world/TP/EP/MoE group按 handle复用；缺失 SP/CFG等由 Platform按同一顺序创建一次 | M1/Platform |
| generic SRT EP/MoE bridge correctness | 通用 expert placement/routing、EP/TP/DP subgroup与collective contract；Hunyuan是首个真实 parity gate，不是唯一目标 | M1 |
| EP/MoE multi-model production scale | 多模型 capability、性能、多节点、fault/soak | M2 |
| DP replicas | session affinity、load balance | Platform/M2 |
| PP | transformer layer partition | M3 |
| HSDP/FSDP2 | Wan/H3 weight-shard profile；与 TP/DP/PP/EP互斥或组合均显式 gate | M2/M3 |
| VAE patch/spatial parallel | encode/decode capability | M2 |
| multi-node | timeout、rank failure、transfer/fence | Platform/M2 |

### 4.5 权重、加载和扩展

| 能力 | 要求 | 里程碑 |
|---|---|---|
| shared base weights | owner/follower、只读 storage、显式配置 | M1/Platform |
| base weight epoch | base checkpoint/update 统一失效依赖 cache/compile | M1 |
| adapter-set identity | ordered ID/version/scale 定向隔离，不增加全局 base epoch | M1 contract/M2 runtime |
| quantization identity | weight/activation/KV/feature/collective domain 独立 | M1 contract/M2 runtime |
| shared-weight lifecycle extension | handle/refcount、failure recovery、release/offload/update transaction | Platform/M2/M3 |
| local/HF/revision | pinned revision 和 trust policy | M1 |
| safetensors/bin/pt | component-selective、sharded index | M1 |
| parallel loading | 多线程 shards、load barrier | M2 |
| SRT common loader/quant leaf | 只经 pinned adapter和 OmniFlow load/MM transaction；版本、format、shard、transform capability显式求交 | M1 contract/M2 profiles |
| BF16/FP16 | correctness baseline | M1 |
| per-component FP8/INT8 | quant identity 进入 batch/cache key | M2 |
| additional low-bit formats | NVFP4/MXFP4、INT4/W4A4/W4A8/W4A16等只作为候选 profile；model/hardware/kernel/quality逐项 gate | M3 |
| LoRA overlay | ordered multi-adapter、component target、非原地 identity/scale | M2 |
| LoRA add/remove/pin/LRU | all-rank atomic publish、in-flight lease/refcount | M2 |
| module/layer offload | 与 shared owner、compile/parallel 校验 | M2 |
| sleep/wakeup | owner-controlled storage lifecycle | M3 |
| online/distributed weight update | epoch、drain、transaction/rollback | M3 |

### 4.6 Kernel、compile 和 output

| 能力 | 要求 | 里程碑 |
|---|---|---|
| correctness attention | page gather + PyTorch SDPA + arbitrary typed mask | M1 |
| correctness operators | self/cross/joint attention、norm/modulation、RoPE、MLP/MoE、patch/CFG/solver/cache hook | M1 |
| optimized paged attention | 复用兼容 SRT/稳定公开 backend，缺失 layout由 V2 native extension补齐 | M2 |
| dense attention registry | SDPA/FlashAttention/Sage/AITER-family等公开稳定 backend；mask/varlen/dtype/hardware/parallel/compile capability和明确 fallback | M1/M2 |
| packed/piecewise attention | document-safe varlen、causal/full span和 role-aware layout | M2/Model |
| sparse/approximate attention | sliding tile、VSA/VMoBA/SLA/SageSLA/SVG2/Rainfusion/skip-softmax按模型质量 profile接入 | M2/M3 |
| eager | 所有正确性组合 | M1 |
| regional compile | repeated blocks、shape buckets | M2 |
| CUDA graph | step/chunk bucket，不捕获整个不可中断请求 | M2 |
| async output materialization correctness | compute/materializing/output-ready、fence/abort/ownership | M1 |
| async materialization overlap | compute/decode/D2H overlap optimization | M2 |
| device-resident output | TensorMeta/handle，避免默认 D2H->H2D | M1/Platform |
| VAE tiling/slicing | 高分辨率/视频 | Model/M1/M2 |
| incremental decoder | committed chunks 流消费 | Model/M1/M2 |
| synchronized audio/video mux | 双 decoder ready、timestamp/FPS/sample-rate/channel和 durable artifact | Model/M2 |
| typed prediction/trajectory output | `TrajectoryOutput`显式携带 BatchRowKey、step/timestep/sigma、latents/noise prediction/decoded、shape/dtype/handle/fence | M1 contract/M2 runtime |
| typed trajectory log-probs | `LogProbOutput`与 trajectory transition/row一一对齐并声明 normalization/units；模型不具备概率语义时显式 N/A | M1 contract/M2 model |
| debug output retention | trajectory采样/保留/物化策略、device/host bytes hard budget；不得默认保留全部 step tensor | M2 |
| 3D render/export | mesh/texture/render/file artifact typed postprocess | Model/M2/M3 |

### 4.7 Stream、abort 和错误

| 能力 | 要求 | 里程碑 |
|---|---|---|
| unified async stream | 非流式调用也 drain 同一 stream | M1 |
| preview | provisional、可 coalesce/drop、不 commit | M1 |
| committed chunk | durable、不可 drop、带 generation | M1 |
| final | exactly once terminal success | M1 |
| bounded backpressure | durable 队列满只暂停目标 request | M1 |
| terminal control mailbox | data queue 满或 disconnect 时 terminal/cleanup 不阻塞 | M1 |
| output handle lease | generation/lease/ready fence/ACK/TTL，已派发 handle 不被 abort 提前释放 | M1 |
| request abort | queued/preparing/running/commit/decode/output | M1 |
| rank-consistent abort | collective safe point、peer 不受影响 | M1 |
| disconnect abort | iterator close 自动触发 | M1 |
| cleanup/quarantine | completion unknown 不复用资源 | M1 |
| structured errors | 禁止 empty/zero fake success | M1 |
| retry/idempotence | 仅对证明幂等的操作重试 | M1 |

### 4.8 Observability 和运维

| 能力 | 要求 | 里程碑 |
|---|---|---|
| queue/admission metrics | running/waiting/budget/batch fill | M1 |
| per-step/chunk latency | prepare/compute/commit/decode/E2E | M1 |
| cache metrics | prefix/COW/pages/Cache-DiT refresh/skip | M1 |
| stream metrics | first preview/chunk、stall、drops | M1 |
| parallel metrics | collective latency/bytes/failure rank | M2 |
| request trace | phase、event、rank correlation | Platform/M1 |
| memory profiling | startup capacity/workspace/peak | M1 |
| loaded-weight identity/checksum | manifest/digest、per-rank component checksum和 readiness诊断；不能替代shared-storage alias证明 | M1/M2 |
| warmup | modality/shape/batch/parallel buckets | M1/M2 |
| liveness/readiness/draining | 明确状态 | Platform/M1 |
| fault injection | OOM、rank death、timeout、output disconnect | M1/M2 |
| leak/soak test | pages/tmp refs/cache states/output handles | M2 |

## 5. 五个现有 example 覆盖

### 5.1 HunyuanImage3

M1 必须覆盖：

- T2I、单/多图 TI2I/edit；
- DiT self-prefill 和 LLM external cond prefix；
- GS=1、classical CFG、distilled CFG；
- cond/uncond 独立 page rows；
- VAE + ViT conditions、真实 spatial shapes、separator；
- mRoPE、`joint_full` atomic ranges；
- FlowMatch；
- TP/EP；
- LLM/diffusion shared base weights 和 paged KV；
- step batch、abort、Cache-DiT、preview/final。

### 5.2 BAGEL

M1 必须覆盖：

- T2I/img2img；
- cond/text-uncond/image-uncond 三 branch；
- double CFG、interval、renorm；
- branch prefix 独立性和三路 CFG parallel/waves；
- joint/full attention atom；
- request/step batch、abort、Cache-DiT。

### 5.3 Lance

M1 必须覆盖：

- image generation/edit；
- text/image-to-video、video edit；
- cond/text-uncond/vision-uncond 和双 guidance scales；
- H/W/F/mRoPE geometry；
- whole-volume compatibility mode；
- semantic video chunk、clean commit、rolling history、incremental stream/decode；
- TP/SP/CFG、abort、Cache-DiT。

### 5.4 Cosmos3

M1 必须覆盖：

- video、action、policy、forward/inverse dynamics；
- external cond prefix + diffusion-owned causal negative UND；negative cold miss 只 prefill
  未命中的 page-chain 后缀并发布到 GP，后续 step/请求直接命中；
- UniPC；
- multi-round history 长于当前 request IDs 的正确 prefix identity；
- condition + causal history + full current block；
- session affinity、prompt/control update、rolling window；
- semantic chunk stream、abort/resume policy；
- TP/SP/CFG、Cache-DiT。

### 5.5 SmolVLA

M1 必须覆盖：

- modality-neutral tensor/action `generate`；
- single branch external prefix；
- Gaussian action latent 和 Euler；
- action suffix 当前是 causal 的模型声明，不能被全局改成 bidirectional；
- 默认不把 previous action chunk 自动并入 conversation history；
- `cancel_generate`、batch、stream action chunks、deterministic RNG。

### 5.6 Wan2.2

按 variant 分段交付，完整目标覆盖：

- A14B T2V/I2V high-noise DiT + low-noise DiT的 timestep boundary route；
- TI2V-5B单 DiT、高压缩 VAE；
- high/low phase独立 guidance、LoRA、quant和 acceleration state；
- UMT5、I2V vision/VAE condition、condition reinject；
- classical CFG、distilled guidance、GS=1和 DMD profile；
- S2V reference image+audio、多 clip semantic loop、motion carry、incremental decode/mux；
- S2V `pose_video`只有在 decode/encode/slice/time-alignment完成后才标记支持，此前 admission显式拒绝；
- VACE/edit typed control；
- TP、Ulysses/Ring SP、CFG、HSDP/FSDP2、VAE tile/patch parallel；
- Cache-DiT/TeaCache模型矩阵、compile、FP8/低比特、CPU/layer offload；
- request/step batch、abort、stream、固定 seed和性能基线。

Wan双 transformer是 timestep component switch，不得误标成 EP。S2V carry默认是 latent/frame/audio
artifact，不得为了使用 paged KV而伪造成 attention prefix。

### 5.7 MiniMax-H3

按 FL2VA/Ref2VA partition分段交付，完整目标覆盖：

- T2VA、first/last-frame FL2VA、image/audio/单多 video Ref2VA task route；
- tokenizer/processor、Qwen3-VL encoder、两个 DiT partition、video/audio VAE和 mux；
- document-safe packed text/video/audio rows、token tags、positions/RoPE和 varlen attention；
- CFG-distilled单 branch，禁止 runtime默认扩 cond/uncond；
- video/audio双 sigma和 solver update、fixed condition anchor每步重注入；
- encoder TP、DiT TP/Ulysses、HSDP、VAE tile/patch parallel及 component-specific groups；
- DLO/CPU/layer offload、regional compile、eligible DiT FP8；
- request quality profile、Cache-DiT和只对已校准 partition启用的 TeaCache；
- 双 VAE串行 correctness baseline、资源允许时的可选并行 lowering、FPS/采样率/声道/A-V sync、
  durable mux output；
- padding-free variable-layout continuous batch与 distributed rank-convergent dispatch已开放；
- semantic chunk graph stream按current extend admission，使用clean latent causal carry；
- H3 Qwen encoder与 LLM只通过 canonical source/shard manifest证明后共享权重。

当前没有独立 `H3-ZH` runtime ID；语言/checkpoint variant必须使用 pinned manifest和独立 identity。

## 6. Feature 组合矩阵

以下组合不是“各自支持即可”，必须做联合验证：

| 组合 | 要求 | 里程碑 |
|---|---|---|
| step batch x Cache-DiT | per-request state 或兼容分桶 | M1 |
| chunk stream x Cache-DiT | chunk-aware invalidation，preview 不污染 | M1 |
| TP/SP x Cache-DiT | local statistic all-reduce -> stable-row decision -> group broadcast | M1 |
| CFG x Cache-DiT | branch isolation、compute union/对称 collectives | M1 |
| token budget x CFG/output | 按 local physical extend rows 计 token，request count 不作为主 packing | M1 |
| token budget x paged KV | current extend 与 prefix shared/private/COW page admission 分开核算 | M1 |
| extend-token budget x long prefix | history 不计 token budget；另由 KV pages 与 Q×K/block-work 约束 | M1 |
| token estimator x actual allocation | 记录 padding/workspace/bytes预测误差；实际越过 hard cap时停止超售并 fail/poison profile | M1 |
| abort x batch | 只移除目标 request，peers 正常推进 | M1 |
| abort x commit | request CAS，commit 前后语义明确 | M1 |
| nested chunk/refinement/step x abort | `ProgramCursor` 精确停在安全点；仅回收未发布 scratch，已提交代际可恢复 | M1 |
| stream x backpressure x abort | blocked producer 可及时取消 | M1 |
| operation batch x program cursor | 只合并 op kind/profile/effect/collective signature 兼容的 invocation | M1 |
| algorithm parallel x TP/SP/CFG | DAG fan-out/fan-in 与 rank collective 是两层并行；各分支 collective 签名全 rank 对称 | M1 |
| external binding x abort/handle lifetime | cancel 跨 binding 传播；artifact owner、completion event、ACK 后释放明确 | M1 |
| transaction region x paged KV | canonical clean result 才可 publish；KV/history/cursor 需全 rank ACK | M1 |
| clean commit x Cache-DiT | commit forward 强制 full compute，禁止发布 skipped/stale K/V | M1 |
| dual-DiT x cache/LoRA/quant | timestep route仅使用 active component；high/low state和 identity完全隔离 | Model/M1/M2 |
| packed joint AV x batch | document boundary、双 schedule、anchor mask和 stable row均为 request-local | Model/M2 |
| semantic carry x cache type | latent/frame/audio carry按 typed artifact提交，不强制映射到 attention KV | M1 |
| shared weights x LoRA | read-only base + overlay，不 merge | M2 |
| shared weights x quant | final-weight profile递归发布packed叶子；meta follower按schema重建，profile/layout/shard进入identity | Platform/M2 |
| shared weights x cross-path alias | canonical source tensor、revision/digest、transform和 shard等价证明；禁止按 FQN猜测 | Platform/M1/M2 |
| profile switch x shared weights/cache | immutable handle 切换；profile identity 进入 batch/cache/compile key，禁止原地 merge | M2 |
| base weight update x all caches | base epoch 统一失效 | M1 contract/M3 update |
| adapter switch x caches | adapter set/version/scale 定向隔离，不增加 base epoch | M1 contract/M2 runtime |
| SP x chunk | page/atom alignment、future isolation | M1 |
| TP x SP x CFG x stream | rank-consistent progress/event | M1 |
| compile x Cache-DiT | instrumentation 顺序明确；仅显式 `fallback_policy=eager` 才回退 | M2 |
| offload x acceleration/compile | prefetch/evict不能破坏 cache hook或captured residency；未验证 profile fail-fast | M2 |
| offload x shared weights | owner residency lease/quiescence；平台无 handle/refcount 时 fail-fast | M2 |
| SRT leaf x GP paged KV | 只消费 non-owning `PagedKVViewRef`；prefix/COW/publish/free仍由 GP transaction完成 | M1 |
| SRT leaf x version/profile | pinned version、forward ABI、operator/topology/quant capability进入 domain digest；升级必须重新 gate | M0/M1 |
| KV quant x prefix/backend | storage/scale/layout fingerprint、读写 kernel和跨 Role兼容同时验证；禁止隐式 dequant-requant复用 | M1 contract/M2 runtime |
| trajectory/log-probs x batch/stream/abort | stable row/step对齐、预算/backpressure、partial completion和fenced cleanup | M1 contract/M2 runtime |
| dual decoder x output | video/audio分别 ready后同步 mux；abort/failure只有一个 terminal且 handle ownership明确 | Model/M2 |

所有未验证组合都必须由 config/capability fail-fast；不得接受配置后静默关闭用户请求的
特性。

## 7. 由 OmniFlow 公共层承接、V2 不重复实现

| 平台能力 | V2 集成点 |
|---|---|
| graph 编排、Role placement/routing | `DiffusionRole` |
| RequestKey/session/gc identity | request/state |
| ContinueBatching frame 透传 | `generate` async iterator |
| typed cancel hook | `cancel_generate* -> engine.abort` |
| GlobalParameter lifecycle lease | Role invocation lifecycle |
| page allocator/tiering/remote copy/reshard | `GlobalParamKVBinding` |
| existing `load_model_shared`、device lock、sentinel、per-weight owner/follower、IPC bind、ready polling | V2 loader只经公共 `load_model`接入；all-rank readiness和 alias验证 |
| shared-weight manifest、owner liveness/poison/retry、ACK/fencing | Platform extension；跨路径 alias和故障接管的前置 |
| future weight handle/refcount/epoch/release/offload transaction | Platform extension；未完成前 shared×offload/sleep/update/release fail-fast |
| startup process-group/parallel-state | 复用 SRT已有 world/TP/EP/MoE handles；Platform按同一 `ProcessGroupPlan`只补缺失 groups，并注入 `GroupSpec` |
| tensor transport/TensorMeta | stream events |
| Entry protocol | compatibility output adapter |
| timeline/trace | observability spans |
| deployment health/process lifecycle | Role/worker group |

V2 不增加第二个 coordinator、relay、HTTP server、GlobalParameter 或 physical KV owner。
SRT 是版本锁定的 leaf execution dependency，不是另一项 lifecycle Platform：其 module/group/loader/
quant/operator能力只能通过 `ExecutionDomainSpec` 和 `backends/sglang/` adapter进入。

## 8. 文件迁移账本

| 现有文件/类别 | 决策 | 原因 |
|---|---|---|
| `world_mrope.py` + tests | 已迁移到 `backends/torch/world_mrope.py` | 自包含、backend-neutral |
| `world_model.py` + tests | 已迁移到 `world_model.py` | 自包含 contract；Cosmos 已切换 V2 namespace |
| `tensor_generate.py` | 语义迁移，不原样复制 | 缺统一 abort/event，doc 与旧 backend 耦合 |
| `flow_unipc.py` | clean-room 重写 | 现文件自述 adapted external source |
| `GENERATE_IMAGE_INTERFACE.md` | 全量吸收到本矩阵 | 旧 flat API 只作为兼容合同 |
| `_common.py` | 禁止复制 | 外部 runtime/bootstrap/loader 耦合 |
| `sglang_backend.py` | 禁止复制 | 外部 engine/stage/private request 耦合 |
| 新 `backends/sglang/` leaf adapter | clean-room 小型桥接 | 只翻译 V2 plan/domain/view到 allowlisted SRT通用 external-forward seam；不迁移旧 backend |
| `llm_backbone.py` | 禁止复制 | 嵌套 engine/private batch types |
| `request_cache.py` | 仅迁移业务 invariants | 外部 scheduler hooks 耦合 |
| model `PipelineStage` files | 提取行为为 `DiffusionProgram` + typed operations | 不迁移类、共享状态或 lifecycle；仅保留 golden 行为 |
| slot/prefix tests | 迁移为 V2 GP plan/transaction tests | 保留 correctness 行为 |

## 9. 验收追踪

每项功能至少关联一种测试：

- contract/validator unit；
- program compiler/system-guard validator unit；
- sequence/parallel/join/conditional/nested-loop/transaction cursor unit；
- inline/colocated/external binding artifact 与 abort parity；
- model multi-stage、并行 condition join、chunk x refinement x step E2E；
- state-machine/failure unit；
- single-GPU numerical golden；
- batched deterministic parity；
- max-total-token accounting：self-prefill hit/miss、external prefix、stream current extend、
  N-output/CFG/SP local expansion、long-history attention-work/page gate；
- distributed TP/SP/CFG parity；
- GlobalParameter real allocation/publish/cleanup integration；
- `PagedKVViewRef` real-GP borrow测试：immutable/scratch/commit权限、generation/fence、KV quant metadata、
  COW和 lease过期；executor无法 allocate/publish/free且不创建 SRT KV pool；
- SRT import-boundary AST/transitive smoke：core/model不含 SRT类型，leaf allowlist不触达
  `multimodal_gen`、Req/Scheduler/ForwardBatch/RadixCache/ChunkCache/KV allocator；
- SRT version/ABI capability matrix：锁定版本通过、未知/变更版本 readiness拒绝、显式 native
  fallback在 admission前固定；升级运行 reference-vs-SRT forward numerical golden；
- startup `ProcessGroupPlan` integration：已有 TP/EP/MoE handle identity复用、缺失 SP/CFG按全 rank
  同序创建一次，request/adapter调用 `init_process_group/new_group` 立即失败；
- SRT leaf TP/EP/MoE/loader/quant/operator与 native reference的 shape/dtype/layout、collective、
  abort/error和 shared-weight identity parity；EP先跑 tiny generic MoE contract，再以 Hunyuan关闭首个
  真实模型 parity gate；
- Cache-DiT final-step skip 时仍执行 canonical full commit，与 no-cache history/KV 对齐；
- multi-output batch repack/partial completion 后 solver/RNG/feature cache 不串 row；
- durable queue 满时 disconnect/abort 仍 cleanup，并且 exactly-one terminal；
- typed trajectory/log-probs在 batch repack、partial completion、stream、abort下保持 row/step一一对齐；
  malformed/non-finite/无概率语义输出拒绝，device handle fence/ACK/TTL与 bytes hard cap无泄漏；
- in-flight ordered LoRA set 切换/删除不污染其它 request/cache；
- TP x SP x CFG partial completion 后 BatchPlan/decision mask/event leader 全 rank 一致；
- example E2E；
- abort/fault injection；
- performance/soak。

每个 adapter 可在其适用的 M1 子集和现有线上行为全部 parity 后独立 canary/cutover，不受其它
adapter 进度阻塞；V2 runtime GA 和旧 backend 删除则必须逐行关闭所有平台/全局 M1 要求。
用户明确要求的全局能力不能用 model capability 拒绝来冒充完成；只有模型结构本身不适用的
条目可附 capability 证据标记 N/A。只通过 mock shape test、只跑单请求、或只验证最终输出都
不算完成。
