# Diffusion V2 功能与性能对齐审计

状态：2026-08-24 代码与设计复审

本文回答三个问题：V2 要对齐哪些能力、哪些上游限制不能继承、以及怎样证明性能已经达到
可切换门槛。外部 diffusion/omni runtime只用于能力盘点、黑盒结果和性能基线，不进入依赖图，
也不是源码迁移清单。SGLang SRT 的通用执行基础设施是唯一受控例外：它只经 OmniFlow-owned、
版本锁定的 leaf adapter复用，不包含 SGLang diffusion实现或私有 request/cache ownership。

## 1. 审计快照与结论

本轮使用以下 workspace 快照：

| 工程 | 快照 | 审计用途 |
|---|---|---|
| SGLang diffusion fork | `9bbebbb73a701a89ec1c4a604e0941c8a65df7ff` | pipeline、模型覆盖、attention/cache/parallel/quant/offload、性能基线 |
| SGLang-Omni | `c6bbcc80163d912fcc9d1bff90003b5b21a66157` | graph stage、stream、abort、非 AR/AR scheduler 的系统能力 |
| vLLM-Omni | `273ffce130ec648fb0b600d7a6895cfb9c91bd52` | request/step batch、AR chunk、paged-KV、parallel、loader、output 和模型矩阵 |

审计结论：

1. 当前 `DESIGN.md` 的“外部 Role + typed program + request-local cursor + 无状态 executor”
   可以覆盖三套实现中观察到的 stage/phase 形态，不需要恢复有状态 `PipelineStage`。
2. V2 不能复制任何一套现有 scheduler。SGLang 路径偏 whole-request pipeline，vLLM-Omni
   的 request/step scheduler 主要按请求数和同质 compatibility key 调度；两者都没有 V2 所需的
   current-extend token、rows、pages、attention work、workspace 和 output backlog 联合装箱。
3. V2 必须完整拥有 request、operation、step 和 semantic chunk 的执行语义。上游已有的
   Cache-DiT、TeaCache、量化、parallel、compile、offload、VAE parallel 等能力需要进入
   capability/组合账本，但不继承其静默降级或互斥限制。
4. paged KV 的唯一物理 owner 仍是 OmniFlow GlobalParameter/MemoryManager。V2 不引入
   vLLM/SGLang allocator；外部 prefix、COW、scratch、clean commit、history 和 rolling window
   都通过 `GlobalParamKVBinding` 调用现有平台协议。
5. LLM/diffusion 共享权重必须走 OmniFlow MemoryManager 高层加载入口。vLLM-Omni 的
   memory-pool tag 和 SGLang 的模型加载机制都不能代替跨 Role 的物理 storage 注册表。
6. 不应重写 SRT已经稳定提供的通用 module forward、startup process groups、TP/EP/MoE、loader、
   quant和 operator；但这些能力只能落在 `ExecutionDomainSpec`约束的 leaf backend。V2不能导入
   `sglang.multimodal_gen`，也不能构造 SRT `Req/Scheduler/ForwardBatch/RadixCache/ChunkCache/
   KV allocator` 来换取表面复用。

## 2. 功能对齐矩阵

表中“V2 门槛”表示目标，不表示当前 `design-only` 目录已经实现。

### 2.1 当前实现与目标的差距（2026-08-23）

为避免把下表目标误读成现状，当前代码只可按以下口径声明：

- 已有公共实现：current/extend-token continuous admission、变长 row/layout、abort、bounded stream、
  GP paged-KV transaction、共享权重 MM loader、load 后 barrier/page consensus、TP/SP/CFG/EP 合同、
  Cache-DiT DBCache device lowering、regional/CUDA Graph、INT8/FP8/offload 原语；
- 已有真模型执行：H3 graph-split 路径覆盖 TP/SP、变长 packing、semantic chunk、Cache-DiT、
  compile/quant/offload 的显式 profile；Hunyuan/BAGEL/Lance/Cosmos/SmolVLA 已切 resident V2 Role，
  使用 LLM-compatible GP paged prefix KV、TP、CFG、abort 与 max-total-current-token admission；
- 只有合同/参考实现：EP/MoE 的 SRT leaf bridge、TaylorSeer/SCM host oracle、LoRA transform ordering；
  未经真实模型 golden/perf gate 不标记生产支持；
- 尚未实现：PP、HSDP/FSDP2、VAE parallel、TeaCache/MagCache/StepCache、prompt embedding cache、
  通用 async D2H/decode overlap、frame interpolation 和 diffusion plugin runtime。未实现 cache backend
  与 `pp_size>1` 已在配置期拒绝，不能 silent no-op；
- resident external-forward producer 和 page resolver 已落。当前 blocker 是把 SP、Cache-DiT、CUDA Graph
  接入该真实 forward，并让 Hunyuan/BAGEL/Lance/Cosmos 的 compatible request batch 变为一次物理
  forward；未接能力已 fail-fast 或明确关闭，不能按合同存在宣称生产支持。

对 Wan2.2，dual-DiT high/low route、component 独立 cache/weight identity 属于 Program/model adapter；
HSDP、PP、VAE parallel 是后续性能 profile，必须分别实现，不能用现有 TP/SP 字段冒充。对 MiniMax-H3，
semantic chunk 和 joint A/V 已有通用原语与模型 lowering；下一步重点是把性能 profile 纳入统一 benchmark，
而不是把 H3 codec/reference/mux 上收到公共 runtime。

| 能力 | SGLang / SGLang-Omni 观察 | vLLM-Omni 观察 | V2 门槛 |
|---|---|---|---|
| 部署边界 | pipeline/stage 与 worker/coordinator | stage process、inline/out-of-process engine | 保留 `DiffusionRole`，placement 不改变 engine ABI |
| leaf execution复用 | SRT通用 module/layer、startup parallel-state、TP/EP/MoE、loader/quant/operator与 diffusion runtime混合存在 | engine/model runner拥有自身 forward/cache types | 只经 pinned `SglangExecutionBackend`复用 SRT通用 leaf；algorithm/lifecycle仍由 V2实现 |
| leaf forward ABI | diffusion `ForwardBatch`/global args与 runner耦合 | pipeline/model-runner私有 batch/state | `BackboneForwardPlan + ExecutionDomainSpec + PagedKVViewRef`；backend私有 request类型不得进入 contract |
| 模型多阶段 | 线性 stage、并行 rank stage、two-stage、nested chunk/refine | pipeline 内条件分支、two-stage、joint AV、AR+diffusion | immutable `DiffusionProgram` structured DAG；不恢复共享 stage 对象 |
| whole request | 主要路径 | `REQUEST_BATCH` | M1，共用同一 operation/solver 实现 |
| request fused batch | 当前 scheduler一次只取一个 request，`batch_size`仅表示单请求内 rows | 显式 request batch；同质 key | M1，model `BatchContract` 决定跨请求 pack/split |
| step continuous batch | 非通用核心能力 | `STEP_BATCH`，每 tick 推进一步 | M1，支持动态 join/leave、stable row 和 peer abort |
| operation batch | 无通用跨 phase 装箱 | 无跨不同 cursor 的通用装箱 | M1，按 op/profile/effect/collective signature 合批 |
| batch 主预算 | 常见为 request 数/模型限制 | `max_num_seqs`；diffusion 装箱不使用 `max_num_batched_tokens` | `max_total_tokens=current Q/extend`，另设 rows/pages/work/bytes hard gate |
| semantic chunk | causal Wan/Helios 是模型内部 whole-request loop，不是通用 media stream | experimental AR-diffusion，单请求/单 replica | M1，chunk 内模型声明 mask、跨 chunk history/carry、事务 commit、并发 session |
| stream output | diffusion whole pipeline完成后返回；SGLang-Omni仅有通用 stage stream shell | step mode chunk output；统一 async stream | preview/committed/decoded/final 四类语义，有界 backpressure |
| abort | diffusion主要是 mutable interrupt在 step间检查；Omni shell可广播 request abort | request mode 最坏等待整次 pipeline，step mode约一个 step | queued 至 blocked-output 全路径，op/step/chunk safe point，rank 一致 |
| output queue | Omni通用 StreamQueue无界；relay credits只约束 transfer | per-request async queue无界 | frame+byte双界；terminal mailbox不被 durable queue阻塞 |
| paged attention KV | SRT page 原语不等于 diffusion prefix runtime | 普通 diffusion 仍偏 control-plane；AR 有独立 experimental data-plane | GP唯一owner；executor只借用 non-owning `PagedKVViewRef`，prefix/COW/scratch/commit/history全可验证 |
| cross-request prefix | 非通用 diffusion 能力 | 普通 diffusion 未完成发布/命中 | external prefix 已接；Cosmos3 causal negative UND 已接 cold-miss→publish→hit，双向 prefix 仍禁止套用；不把 noisy latent 发到共享 key 空间 |
| AR/chunk session | 模型私有状态 | identity、rolling window/sink、LRU/reset/close 已有 | 吸收其行为并补多 session、affinity、batch、typed events 和 GP ownership |
| Cache-DiT | DBCache/TaylorSeer/SCM/Cache-CFG | DBCache/TaylorSeer/SCM | M1 request/chunk/branch state；支持 step/chunk/parallel；clean commit 强制 full compute |
| 其它 denoiser cache | TeaCache有模型/CFG/steps/系数 gate；Wan2.2当前未校准时会接受配置但无收益 | TeaCache、MagCache、DreamZero StepCache | M2统一 `AccelerationBackend`；component/variant/schedule校准 profile，缺 profile时enable fail-fast而非 silent no-op |
| prompt embedding cache | 模型/encoder 路径 | LRU | M2，独立于 attention KV 和 feature cache |
| TP | 有 | 有 | M1，component/shard contract 与 MM weight identity 一致 |
| SP | Ulysses/Ring 与 sparse/dense backend组合 | Ulysses/Ring/hybrid/AllGather-KV | M1 Ulysses correctness；M2 Ring；其它 backend capability-driven |
| CFG parallel | 有 | 有 | M1 serial/parallel/auto、N branch waves、stable branch identity |
| EP/MoE | diffusion层无 generic EP，但可复用 SRT通用 EP/MoE leaf；Wan dual-DiT不是 EP | 有 | M1 generic SRT EP/MoE bridge contract/correctness，Hunyuan为首个 parity gate；M2多模型/性能/大规模；dual-DiT单独建模 |
| PP/HSDP/FSDP2/DP | DP被拒绝，未见 diffusion PP；HSDP/FSDP是 weight-shard profile | PP、DP、HSDP、FSDP2组合有硬限制 | 正式 capability；不适配组合 fail-fast，按模型里程碑交付 |
| VAE parallel | VAE tile/patch/model-specific | tile/patch/Wan spatial shard | Wan/H3 接入前必须有 VAE tiling；多 rank decode为 M2 性能门槛 |
| encoder 独立并行 | model-specific | text-encoder TP、可独立 stage | `ComponentBinding + ParallelContract`，inline/colocated/external 等价 |
| dense attention | SDPA、FlashAttention、Sage/AITER等 | SDPA、FA/FA3、FlashInfer、cuDNN、TRT-LLM、Sage | reference SDPA M1；optimized registry M2，显式 mask/varlen/compile capability |
| sparse attention | STA/VSA/VMoBA/SLA/SageSLA/SVG2 | Rainfusion、skip-softmax等 | M2/M3 typed approximation profile；质量和硬件 gate，不伪装 dense parity |
| KV quant | 非主要 diffusion cache合同 | diffusion KV FP8 及 backend限制 | quant domain 独立；只有 kernel/layout/quality全通过才开启 |
| regional compile | module `torch.compile`，默认 no-cudagraph profile | regional `torch.compile`，组合有互斥 | M2，transform ordering、bucket identity和 eager parity |
| CUDA graph | 未见通用 diffusion capture manager | model/profile-specific | M2，只 capture可中断的 step/chunk region，不捕获整请求 |
| LoRA | Wan/Qwen/Flux 等模型验证 | PEFT request-time LRU、distill LoRA | M2 ordered overlay；shared base只读，不做原地 merge |
| quantization | FP8、ModelOpt FP4/NVFP4、ModelSlim W4A4/W8A8、Nunchaku/SVDQuant INT4/NVFP4等模型/硬件矩阵 | FP8/INT8/GGUF/ModelOpt/MXFP8/MXFP4/AutoRound 等 | component-scoped candidate profile；复用SRT通用quant leaf但逐模型/硬件/kernel/quality gate，首批BF16 |
| CPU/layer offload | layerwise/model offload | CPU、layerwise、distributed layerwise offload | M2；当前 MM 无 weight lease 时禁止与 shared storage 混用 |
| async output | 支持文件路径绕过大 IPC及 encode/mux，但不与下一 diffusion tick overlap | request mode D2H/SHM overlap；step mode不支持 | M1 正确 fence/ownership，M2 final/chunk materialize与后续 tick overlap |
| prediction/trajectory output | noise prediction、latent/decoded trajectory | trajectory latents/timesteps/decoded/log-probs与SHM传输 | typed `TrajectoryOutput/LogProbOutput`、stable row/step、显式概率语义和bytes budget |
| postprocess | RIFE、RealESRGAN、3D export 等 | frame interpolation、media presentation | typed optional output ops；不阻塞 denoise scheduler |
| loader | component loader、sharded weight | component manifest、multithread safetensors | M1 正确加载；M2 parallel/stream load；共享路径统一走 MM |
| update/sleep | update-weights 与模型生命周期能力 | sleep、offload、部分 update能力 | 当前 shared storage 常驻；平台具备 epoch/lease/recovery 后再启用 |
| profiler/CI | stage、sampled step、NSight、性能 JSON | stage/step、nightly perf/stability/quality | 统一 benchmark schema、golden trace、性能回归和 12h soak |

## 3. 明确不继承的上游限制

以下是审计到的实现现状，不是 V2 的设计限制：

- 不用 request 数替代 token/activation/page 资源预算；
- 不允许队首 compatibility mismatch 永久阻塞后续可运行请求；
- 不把 request batch 与 step batch做成两份 pipeline 逻辑；
- 不因开启 stream 而自动禁用 Cache-DiT/TeaCache；
- 不把普通 diffusion paged-KV control-plane 当成已经完成的 prefix data-plane；
- 不为 AR chunk 单独创建 worker-local physical page allocator；
- 不把 GP page借用包装成 SRT RadixCache/ChunkCache或 req-to-token table；
- 不让 SRT `Req/Scheduler/ForwardBatch/ModelRunner` 私有调用约定进入 V2 program、request、cache
  或 batch ABI；
- 不把 semantic stream 限定成单 request、单 replica或 batch size 1；
- 不让 abort 等到完整 whole-request pipeline 返回；
- 不使用无界 output queue，也不让 terminal 与大 payload竞争同一个 queue slot；
- 不通过“存在某方法”推断 capability；所有能力来自显式 manifest 和编译期求交；
- 不让未锁定的 SRT版本、transitive import或 forward ABI变化绕过 readiness gate；
- 不在不兼容时静默关闭用户指定的 parallel/cache/quant/compile/offload 特性。

### 3.1 Stage/program 行为证明集

“DAG理论上能表达”不算覆盖完成。reference interpreter必须建立以下 snapshot behavior trace：

| corpus | 必须证明的 program/effect |
|---|---|
| standard image/video/edit | validate、condition、latent、step loop、decode、final |
| LTX-2 | joint audio/video、two-stage refine、upsample/re-noise、LoRA/profile switch |
| Helios | outer chunk、inner pyramid/refinement/step嵌套、history和逐 chunk decode |
| MOVA | coupled dual tower、typed bridge、video/audio join |
| Hunyuan3D | shape -> paint -> render/export、多 artifact output |
| Qwen layered | multi-layer/multi-image output、optional text、serial与map semantics |
| Comfy compatibility | whole-program fallback、weight remap和 capability降级边界 |
| Hunyuan/BAGEL | hybrid prefix、joint attention atom、N-branch guidance |
| LingBot/world stream | block-causal current chunk、rolling window/sink和 clean commit |
| Wan2.2 | dual-DiT timestep route、S2V clip carry、VACE control |
| MiniMax-H3 | partition route、packed joint AV、dual solver/decoder/mux |

trace至少记录 op/region路径、artifact schema/shape、branch/loop decision、RNG delta、collective
signature、cache effect和输出 hash；不记录或复制外部 handler源码。

### 3.2 SRT leaf reuse/build 边界

复用的是通用 execution primitive，不是第二个 engine。审计后的边界如下：

| 对象/能力 | 结论 | V2 gate |
|---|---|---|
| 通用 model/module forward、layer/operator | REUSE | 仅 leaf adapter，pinned version + external-forward ABI + numerical golden |
| distributed bootstrap、parallel-state、world/TP/EP/MoE groups | REUSE_AT_STARTUP | 唯一 `ProcessGroupPlan`；已有 handle复用，缺失 group由 Platform同序补齐；request path禁止 new group |
| TP layers、EP/MoE routing/collectives | REUSE | topology/layout/dtype/collective signature进入 domain；V2拥有 batch、abort与rank收敛 |
| loader/checkpoint reader、quant/fused operator | REUSE | OmniFlow load/MM transaction和 `ModuleTransformPlan`包裹；不得建立外部 weight lifecycle |
| `sglang.multimodal_gen`任何 pipeline/stage/solver/cache | FORBIDDEN | static/transitive import gate |
| SRT `Req/Scheduler/ForwardBatch`及私有 runner request seam | FORBIDDEN | V2只传 `BackboneForwardPlan`；若没有稳定 forward seam先补通用 seam，不在 diffusion侧伪造私有对象 |
| SRT Radix/Chunk cache、token/page pool和 allocator | FORBIDDEN | GP仍是唯一page owner |
| program/cursor、scheduler/admission、CFG/solver、abort/stream/output、GP transaction、Cache-DiT | BUILD_V2 | reference interpreter、failure/ownership和组合测试 |
| SRT缺失的 SP/CFG、typed attention layout、semantic chunk与模型special op | BUILD_OR_APPROVED_LEAF | native correctness baseline；优化实现也必须通过同一 domain gate |

每个 leaf operation绑定 immutable `ExecutionDomainSpec`：backend/version和 forward ABI、component/
weight identity、group refs、artifact/attention layout、weight/activation/KV/cache/collective quant、
loader/operator/compile/offload/cache instrumentation capability及资源预算都进入 digest。readiness求
`model ∩ operation ∩ backend/version ∩ kernel ∩ topology ∩ platform ∩ profile`；未知版本、ABI drift
或不支持组合直接失败。显式 native fallback必须在 admission前解析成另一个 domain，不能在 forward
中途静默切换。

GP向 leaf签发的 `PagedKVViewRef`是 non-owning borrow：只含 tensor handle、本 rank page table/range、
pool capacity/layout与KV quant metadata、per-range读写权限、generation、lease和fence。leaf可以按计划 gather/read/write，
不能 allocate、COW、publish、free、改 page table、延长 lease或跨 invocation持有。SRT kernel若只能
消费自己的 pool/`ForwardBatch`，该组合标记 unsupported，不能复制一份 page metadata来适配。

必须增加四类 gate test：

1. AST/transitive import allowlist，并在被禁模块不可导入时跑通 native V2；
2. pinned/unknown/ABI-drift版本矩阵以及每次 SRT升级的 native-vs-SRT leaf numerical golden；
3. real-GP `PagedKVViewRef`权限、COW、generation/fence、KV quant、lease expiry和 allocator非调用证明；
4. startup group handle identity/创建顺序与 TP/EP/MoE collective parity，request path `new_group`负例。

## 4. 性能基线与可比性

### 4.1 已审计的外部锚点

这些数字只用于建立 benchmark case，不可跨硬件、checkpoint、steps、分辨率或输出编码直接比较。

| case | 快照记录 | V2 要复现的 profile |
|---|---|---|
| SGLang Wan2.2 TI2V-5B Ring-SP | 1 GPU `90.63s`；2 GPU Ring-SP `63.74s`，约 `1.42x`，峰值显存约少 `7.33GB` | 相同模型/输入/seed/backend，记录 E2E、denoise、collective、peak HBM |
| SGLang Cache-DiT | 文档给出特定配置最高约 `1.69x` | 每模型分别记录 speedup、skip/refresh、质量差值，不能把宣传值作为统一 SLA |
| vLLM-Omni Wan2.2 I2V H100 | 832x480/81f/4 steps：1 GPU `27.6206s, 80.548GB`；2 GPU USP2+HSDP+VAE2 `18.9415s, 50.054GB` | 同 checkpoint 和完整 parallel/decoder设置，分别测 single/parallel |
| vLLM-Omni MiniMax-H3 T2VA H100x4 | 1344x768/209f/8 steps：`38.3252s, 54.220GB` | USP4+HSDP4+encoder TP4+VAE PP4 tile，视频和音频都做输出校验 |
| vLLM-Omni MiniMax-H3 Ref2VA H100x4 | 相同输出规格：`105.7508s, 55.181GB` | 单/多 reference 分开测 encoder、pack、denoise、双 VAE 和 mux |
| vLLM-Omni MiniMax-H3 DLO H100x4 | T2VA `38.2089s, 36.218GB` | DLO 的 HBM收益、pinned host bytes、H2D overlap和输出 parity |
| vLLM-Omni multithread load H800 | Qwen-Image 168s->27s；Wan2.2 I2V 283s->56s | loader wall time、peak host/GPU bytes、shard bandwidth、shared owner/follower startup |
| vLLM-Omni async diffusion output | 公开 Hunyuan request-mode profile约 `+0.60%` 至 `+1.95%` QPS | final/chunk D2H、decode和下一 tick overlap，必须同时测额外内存 |

### 4.2 V2 benchmark 维度

每个可发布 adapter 至少提供以下成组结果：

- workload identity：checkpoint digest、request corpus、H/W/F、steps、scheduler、seed、outputs；
- runtime identity：GPU/驱动/PyTorch/kernel、dtype/quant、compile、parallel topology，以及
  `ExecutionDomainSpec`/SRT pinned version/forward ABI/capability digest；
- latency：queue、prepare/encode、首 step、单步分布、commit、decode、TTFC、E2E p50/p95/p99；
- throughput：requests/s、images/s、frames/s、audio seconds/s，以及完成率；
- memory：shared/base/adapter weight bytes、paged KV、latent、feature cache、workspace、output、peak HBM；
- scheduler：extend-token/row/page/attention-work fill、batch wait、HOL skips、preemption/abort latency；
- communication：每个 group 的 collective bytes/time、overlap ratio、scaling efficiency；
- leaf bridge：plan/view translation、page gather/scatter、layout pack/unpack、quant/dequant和 backend
  fallback次数/耗时；防止“复用kernel”被桥接开销抵消；
- cache：hit/skip/refresh、speedup、额外 memory、强制 clean-commit forward次数；
- KV quant：storage/scale bytes、读写带宽、kernel latency、prefix hit兼容与 no-quant质量差；
- output：trajectory/log-probs保留与materialization bytes、额外HBM/host、stream stall和D2H时间；
- quality：固定 seed latent tolerance、输出 similarity，量化/近似 cache/稀疏 attention另做质量策略；
- reliability：OOM、rank failure、disconnect、owner failure、12h soak 的泄漏与性能漂移。

### 4.3 切换判定

性能验收不是“成功生成一次”：

1. correctness profile 先与模型 reference 和 V1 golden 对齐；
2. production profile 再与同机、同请求、同 checkpoint 的可复现实现在完全相同配置下比较；
3. 每个 adapter 在 `PERF_BASELINE.yaml` 声明自身阈值。默认建议是 E2E/p95 不回退超过 5%，
   吞吐不低于 95%，峰值 HBM不高于 105%；若因更强 correctness/abort/stream合同必须例外，需
   单独记录原因和后续优化任务；
4. parallel/cache/quant/offload 的“支持”必须同时满足数值/质量、资源收益和稳定性，只有能启动
   不算支持；
5. V2 新增的 continuous batch、semantic stream、共享权重没有等价外部基线时，使用
   single-request no-feature V2作为对照并公开绝对指标。
6. SRT leaf不是无条件性能捷径：每个 domain同时报告 native correctness backend、SRT leaf和
   bridge overhead；SRT升级必须重跑 capability/numerical/performance gate，不能只靠 import成功切换。

## 5. 权重共享的性能和正确性门槛

共享权重只通过 OmniFlow MemoryManager：

- SRT-backed component复用其 generic loader，native component调用公共 `load_model(...)`；两条
  frontend启用共享时最终进入同一 `load_model_shared(...)`/MemoryManager协议；
- owner/follower 使用现有 device load lock、checkpoint sentinel、逐参数
  `alloc_shared_weight`/`mark_shared_weight_loaded` 和 `get_shared_weight`；
- V2 不直接维护 CUDA IPC registry，也不调用外部 runtime 的 weight pool；
- 同一 base component 的每 rank 物理 storage bytes 应不超过单份 shard的 `1.05x`；
- MM-W0只开放同 endpoint/host/physical GPU、exact resolved path/FQN/shard/profile的静态共享；
  跨路径 alias、强 revision/quant/transform identity依赖 MM-W1；
- owner/follower 模块的共享参数必须验证 storage alias、shape、dtype、shard identity、constructor
  Parameter覆盖、loader/postprocess write-set和只读语义；
- owner load 峰值目标为单份最终 shard加单个最大 parameter和必要 allocator workspace，而不是
  LLM+diffusion 两份模型；
- owner CUDA producer fence完成后才可 mark ready；follower ready前不得 warmup，任一 rank加载失败
  不得把 Role标记为 ready，V2不得旁路高层 loader直接调用非 ready-gated get；
- 当前 MM storage 常驻，因此首期 `shared_weights.enabled=true` 必须同时拒绝 storage offload、
  sleep、online base update和动态 release。

当前平台还缺少 manifest强校验、revision/digest/quant identity、owner liveness/poison/retry、
lease/refcount/release 和跨节点共享。这些进入 Platform 前置任务，不由 diffusion_v2 私建旁路。

## 6. 对齐完成的定义

“与 SGLang/vLLM-Omni 对齐”按 capability family 和行为验收，不按类名或文件数验收：

- 所有矩阵项都有 `SUPPORTED | UNSUPPORTED(reason) | NOT_APPLICABLE(reason)` 的显式结果；
- 所有用户可配置组合在 readiness/admission 前求
  `model ∩ runtime ∩ platform ∩ kernel`，未知组合 fail-fast；
- SRT reuse逐 symbol/package在 allowlist内，`ExecutionDomainSpec`记录 pinned version/forward ABI；
  core contract中不存在 SRT request/cache owner类型，native backend在没有 SRT时仍可独立运行；
- real GP测试证明 `PagedKVViewRef`只借用 page，KV quant metadata与prefix fingerprint一致，leaf不能
  allocate/COW/publish/free或跨 lease持有；
- trajectory、timesteps、latent/noise prediction、decoded和log-probs均有typed schema、row/step
  alignment、budget/backpressure/abort测试；无概率语义的模型明确标记 log-probs N/A；
- Wan2.2 和 MiniMax-H3 的完整 program shape、组件、parallel、cache、quant/offload和输出合同
  进入模型接入文档与测试任务；
- 外部快照后续新增能力先进入本矩阵评审，再决定通用 runtime、typed plugin或 N/A，不以
  opaque callback/外部 pipeline依赖快速接入。
