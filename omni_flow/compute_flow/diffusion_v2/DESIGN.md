# OmniFlow Diffusion V2 总体设计

状态：设计基线

目标目录：`omni_flow/compute_flow/diffusion_v2`

兼容基线：`omni_flow/compute_flow/diffusion` 的现有公开接口、文档和五个真实 example

## 1. 结论

V2 采用“统一底座、独立执行语义”的架构：

```text
                         OmniFlow common runtime
     RequestKey / Role lifecycle / GlobalParameter / shared weights
     process groups / tensor transport / tracing / health / admission
                       /                         \
              LLM token scheduler          DiffusionEngine
              causal prefill/decode     request / step / chunk
                       \                         /
                         BackboneExecutor
                       /                  \
          SGLang SRT execution backend   V2 native extensions
          TP/EP/MoE/loader/operators     CFG/SP/cache/chunk/special ops
```

具体决策如下：

1. GlobalParameter/MemoryManager 继续是 paged KV 唯一物理 owner，不引入第二套
   BlockPool、RadixCache 或 cache allocator。
2. graph 中保留一个 `DiffusionRole`，负责接口、资源绑定、路由、流传输和生命周期；
   diffusion 内部不再使用 `PipelineStage` 对象。
3. diffusion 自己拥有长期运行的 engine、request state、batch scheduler、solver、
   CFG、Cache-DiT 和 stream/chunk lifecycle。
4. LLM 与 diffusion 可以在同设备上共享兼容的物理权重，并复用同一
   GlobalParameter/MemoryManager 服务、公共 executor/kernel 接口；不能共享
   autoregressive token scheduler。二者不要求使用同一个 named KV layout 或完全相同的
   process groups：只有 `KVLayoutSpec` 和 model capability 验证通过时才共享具体 pages，
   diffusion 的 SP/CFG groups 仍由自身 runtime 管理。
5. diffusion core只依赖 PyTorch与 OmniFlow稳定协议；可以通过 OmniFlow-owned、版本锁定的
   `SglangExecutionBackend`复用 SGLang SRT通用基础设施，包括 module forward、分布式
   parallel state、TP/EP、MoE、权重加载、量化和算子。禁止导入或复制 SGLang diffusion，
   也禁止复用其 request/scheduler/cache ownership。vLLM-Omni仍只作为功能审计对象。

## 2. 目标与非目标

### 2.1 目标

- 支持 image、video、audio、3D/mesh、world model、action/tensor 等 modality-neutral
  diffusion；首批兼容现有五个 example，新增 modality 按 capability/adapter gate 交付。
- 支持完整请求执行、request fused batch、step continuous batching、semantic
  chunk diffusion 和流式输出。
- 支持 external LLM prefix、自 prefill、cond/uncond/N-branch prefix、paged KV、
  partial-page COW、session history、rolling window 和 sink。
- 支持 TP、SP、CFG、EP/MoE parallel 及已验证组合；为 DP、PP、HSDP/FSDP 和 VAE
  parallel 保留正式 capability并按 adapter生产门槛交付。
- 支持 request-scoped abort、backpressure、错误传播、deterministic RNG、优雅停机。
- 支持 Cache-DiT，并允许它与 step/chunk stream、batch 和分布式并行组合。
- 支持 LLM/diffusion 权重物理共享；以 `base_weight_epoch`、adapter-set identity 和
  quantization identity 分层驱动 cache 失效。
- 完整覆盖 HunyuanImage3、BAGEL、Lance、Cosmos3、SmolVLA 的现有功能。
- program/capability 保留 Wan2.2 和 MiniMax-H3 的正式接入形态，包括 dual-DiT timestep
  route、semantic clip loop、task partition、packed joint audio/video denoise、双 VAE 和 mux。

### 2.2 非目标

- 不在 diffusion_v2 内重新实现 OmniFlow graph coordinator、Role transport、
  GlobalParameter、MemoryManager 或 Entry HTTP 服务。
- 不重复实现已经由 SGLang SRT通用执行层稳定提供、且 capability验证兼容的 TP/EP/MoE/
  quant/operator/loader；V2只补 LLM execution backend没有的 diffusion能力。
- 不把 diffusion 请求塞入 LLM 的 causal token scheduler。
- 不用全局 `causal=True/False` 代替 typed attention layout。
- 不把 Cache-DiT、TeaCache 或 prompt embedding cache 混入 attention paged KV。
- 不以默默降级或伪造成功掩盖 cache miss、OOM、collective failure 或模型不兼容。

## 3. “stage”是否保留

“stage”必须拆成两个概念：

| 概念 | 决策 | 原因 |
|---|---|---|
| graph/deployment 中的 diffusion 计算节点 | 保留，命名为 `DiffusionRole` | 需要资源放置、GlobalParameter lease、路由、取消、stream 和健康管理 |
| diffusion 内部 prepare/latent/denoise `PipelineStage` 链 | 删除 | 共享 stage 对象会产生全局 interrupt、状态串扰，并阻碍 operation/step/chunk 调度 |
| 模型特有多阶段算法 | 保留语义，改由 `DiffusionProgram`/Operation DAG 表达 | 两阶段生成、refinement、并行 condition、nested chunk/step loop 仍是完整 diffusion 能力，不能随 `PipelineStage` 一起删除 |
| trace 中的 phase 名称 | 保留 | 只用于观测，不拥有状态或控制流 |

因此，V2 中不存在模型继承的 `PipelineStage`。model adapter 构造不可变、可验证的
`DiffusionProgram`；engine 为每个请求创建 `ExecutionPlan` 和 request-local program cursor。
Operation handler 必须无 request-local 可变字段，所有 tensor、solver、RNG、循环位置和
control generation 都进入 `DiffusionRequestState`。VAE/text/vision encoder 若独立部署，
继续作为外部 OmniFlow Role；若模型要求 inline component，则由 model capability 和
program binding 显式声明。

文档和配置中的 `DiffusionRole` 只表示 graph/deployment 节点。实现、trace 和迁移说明
不再把 engine phase、model adapter 或 solver 称为可持有状态的 diffusion stage。

### 3.1 四层 taxonomy

| 层次 | 含义 | 是否拥有 request state | 是否是部署边界 |
|---|---|---:|---:|
| `DiffusionRole` | OmniFlow graph 节点；placement、route、transport、lease、cancel hook、health | 否 | 是 |
| `DiffusionProgram` | model adapter 声明的完整 diffusion 算法；由 typed regions/operations 构成 | 否，immutable | 否 |
| `OperationInvocation` | 某请求在某 region/iteration/op 上的一次执行，状态由 program cursor 定位 | 是，位于 `DiffusionRequestState` | 否 |
| `ExecutionDomainSpec` | leaf component 的 backend/version/topology/loader/KV-view/precision能力绑定 | 否，readiness 前冻结 | 否 |
| `ModuleTransformPlan` | load/share/parallel/quant/LoRA/cache instrumentation/compile/offload/warmup 顺序 | 否，readiness 前编译 | 否 |
| kernel/component executor | attention、DiT、VAE、solver 等 leaf implementation | 否；只能消费显式 context | 否；可由 binding 指向外部 Role |

同一语义 program 可以绑定为 inline component、同 worker 的共享 executor，或已存在的
外部 encoder/decoder Role。binding 改变 placement 和 transport，不改变 operation 的输入、
输出、cache、abort、determinism 和 commit 语义；因此外部 Role 不是 V2 core 的运行时依赖。

### 3.2 `DiffusionProgram` 是结构化 DAG，不是线性 stage list

top-level program 和每个 region body 都必须是 DAG。循环不能用任意 back-edge 表达，
而由带显式 iteration state 的 structured region 表达：

- `SequenceRegion`：prepare -> latent -> denoise -> decode 等有序依赖；
- `ParallelRegion`：text/image/audio encoder fan-out、双塔/多模态分支和异步 decode；
- `JoinRegion`：按 typed artifact 和显式 missing/optional policy 聚合；
- `ConditionalRegion`：按 capability 或规范 request field 选择 img2img、CFG、refinement 等路径；
- `MapRegion`：对 output、condition、CFG branch 或 modality stream 展开，保持独立 identity/RNG；
- `LoopRegion`：只允许 `semantic_chunk`、`denoise_step`、`refinement_level` 等有界 iteration space；
- `TransactionRegion`：canonical clean forward、KV/history commit、event 和
  pre-publish scratch cleanup/quarantine 的事务边界；publish ACK 后不得物理 rollback。

`ProgramCursor(region_path, iteration, op_id)` 是 scheduler 可恢复位置。request、step、chunk
三种 scheduler quantum 只是 cursor 的不同让出策略，不会产生三份 denoise 实现。并行 region
表示算法级 fan-out/fan-in；TP/SP/CFG/EP 表示一个 operation 内部的 rank execution contract，
二者不能混为“并行 stage”。

### 3.3 系统 operation 与模型 operation

model adapter 可以选择和组合语义 operation，但不能自行实现或删除以下系统控制：

- request validation、capability/config gate 和 resource admission；
- abort/timeout safe point、collective convergence 和 peer-row removal；
- GlobalParameter allocate/COW/scratch/fence/publish/history/pre-publish cleanup/quarantine；
- bounded output queue、durable/provisional event ordering 和 exactly-one terminal；
- request-local RNG stream、trace、resource accounting 和 finally cleanup。

这些 operation/guard 由 program compiler 根据 effect declaration 自动插入。模型侧只负责
condition transform、latent/schedule、forward、guidance、solver 所需 prediction scaling hook、
decode/postprocess 等算法，
不能通过一个任意 Python “custom stage”绕过系统 invariant。

### 3.4 必须覆盖的 operation family

| family | 典型 operation | 需要表达的组合 |
|---|---|---|
| contract/control | validate、normalize、apply-control、safe-point、emit、finalize | request/chunk boundary、abort、deadline、terminal |
| condition | tokenize、text/image/audio encode、VAE encode、connector/project、merge、prefix bind/prefill | 多 encoder 并行、optional branch、inline/external、embedding cache |
| latent/schedule | init noise/latent、prepare timestep/sigma、resize/upsample、re-noise、profile select | img2img strength、coarse-to-fine、两阶段 LoRA/component profile |
| denoise | cache plan、branch expand、backbone forward、guidance combine、solver update | classical/distilled/N-branch CFG、DMD、multi-transformer、Cache-DiT |
| chunk/history | build history、canonical clean forward、commit、rolling-window eviction | chunk 内 model-declared visibility、跨 chunk causal、atomic publish |
| decode/output | VAE/codec/vocoder decode、incremental decode、postprocess、export/materialize | tiling/slicing、audio/video parallel decode、preview/durable/final |

namespaced model-specific operation 允许注册，但必须提供完整 typed schema、effects 和 capability；
未注册 operation、运行时修改 program topology、在 handler 内启动嵌套 engine 都 fail-fast。

### 3.5 “完整覆盖 stage”的定义

V2 承诺覆盖所有已审计 stage 的行为语义，不承诺兼容其类名、继承树或 hook API：

- deployment/process/IPC/health stage -> `DiffusionRole` 与现有 OmniFlow graph；
- request algorithm stage -> `DiffusionProgram` regions/operations；
- request-local stage state -> `DiffusionRequestState + ProgramCursor`；
- load/quant/LoRA/cache/compile/offload lifecycle hook -> `ModuleTransformPlan`；
- TP/SP/CFG/EP rank stage -> `OperationParallelContract + GroupSpec + executor`；
- processor/encoder/decoder/custom component -> typed operation 与 component binding。

验收按 program shape 和行为 golden，而不是检查同名方法：standard image/video、edit、
semantic chunk、chunk x pyramid/refinement、two-stage coarse-to-fine、joint audio-video、action/
control、hybrid AR-prefix + diffusion、heterogeneous early terminal、layered/multi-output 都必须能由
reference interpreter 执行。未来模型可注册 versioned typed op/region；不能表达其 artifact、
effects、batch/parallel/cache/abort/RNG/resource/stream 合同的 opaque callback 不允许进入 core。
black-box whole-request adapter 可作为兼容兜底，但只声明 request mode，不能据此声称支持
step batching、及时 abort、Cache-DiT 或 semantic stream。

## 4. 自研与依赖边界

### 4.1 强制规则

V2 必须通过静态依赖测试保证：

- 不导入 `sglang.multimodal_gen.*`；
- 不导入 `vllm_omni.*`；
- `runtime/`、`program/`、`cache/`、`solvers/`、`models/` 等 core 包不导入任何 SGLang
  request、scheduler、engine、`ForwardBatch`、`ModelRunner` 或 cache ownership类型；
- 不使用 `sys.path` bootstrap 加载 bundled runtime；
- 不继承外部 `PipelineStage`；
- 不启动嵌套 LLM/diffusion engine；
- 不复制外部 diffusion scheduler、solver、cache manager 或 stage 源码。

唯一例外是 `diffusion_v2/backends/sglang/` 叶子集成包。它可以按版本 allowlist 导入
SGLang SRT 的通用 model/layer、distributed parallel-state、TP/EP/MoE、loader、quant 和 operator
模块，并实现 OmniFlow 自有 `BackboneExecutor`；不能导入 SGLang diffusion、Req/Scheduler、
Radix/Chunk cache、token/page allocator，不能把 SRT 私有对象写入任何 V2 contract。若已有通用
model 只能经私有 `ModelRunner.forward(ForwardBatch)` 调用，应在 vendored SRT/common runtime
增加一个稳定、通用的 external-forward seam，再由 adapter 消费；禁止像 V1 一样在 diffusion
侧拼装私有 `ForwardBatch`、直接改 req-to-token table 或绕过 allocator ownership。

dependency gate 覆盖 `diffusion_v2`、内置 adapters/solvers/kernels、SGLang integration allowlist
以及进入发布清单的 example adapters。CI 同时运行“无 SGLang native reference backend”和
“锁定 SRT 版本 integration backend”两套 import/capability 测试，防止 SRT 升级把私有 ABI
悄悄带入 core。

### 4.2 可使用的公开依赖

- PyTorch、`torch.distributed` 和稳定公开 kernel API；
- checkpoint 自带或 Transformers/Diffusers 公开的模型组件定义；
- safetensors/标准 checkpoint 读取库；
- 经明确批准的独立算法库公共 API。
- OmniFlow vendored、版本锁定的 SGLang SRT通用执行基础设施，但只能经上述 leaf adapter和
  `ExecutionDomainSpec` capability gate使用。

即便加载 diffusers-layout checkpoint，V2 也自己拥有请求生命周期和 denoise 循环，
不能把整个外部 DiffusionPipeline 当 runtime。

## 5. 模块边界

目标结构：

```text
diffusion_v2/
  README.md
  DESIGN.md
  FEATURE_COVERAGE.md
  ALIGNMENT_REVIEW.md
  MODEL_ONBOARDING.md
  IMPLEMENTATION_PLAN.md
  __init__.py                 # 有可运行基线后再导出
  role.py                     # graph-facing DiffusionRole
  config.py                   # 强类型配置及组合校验
  contracts.py                # request/event/cache/backbone contracts
  capabilities.py             # model/runtime capability manifest
  domains.py                  # immutable ExecutionDomainSpec/component profiles
  artifacts.py                # typed value/ref schemas and ownership
  program.py                  # immutable DiffusionProgram and structured regions
  operations.py               # OperationSpec/Context/Result and handler registry
  compiler.py                 # validate/bind/inject guards -> ExecutionPlan
  engine.py                   # lifecycle owner and async output streams
  scheduler.py                # request/step/chunk scheduling policies
  batch.py                    # compatibility, packing and split
  state.py                    # request/session state machine
  registry.py                 # model/solver/cache backend registration
  loading/                    # component load/transform/shared-weight manifests
  observability.py

  backends/
    base.py                   # BackendCapabilities + BackboneExecutor protocol
    native.py                 # PyTorch correctness/reference backend
    sglang/                   # only allowed SRT integration leaf; version/import allowlist
      executor.py             # BackboneForwardPlan -> stable SRT external-forward seam
      capabilities.py         # model/operator/parallel/quant/version gate
      loader.py               # SRT generic loader -> common MemoryManager protocol

  attention/
    layout.py                 # typed segment visibility and positions
    paged_view.py             # non-owning GP slot/table/tensor view
    paged.py                  # PagedAttentionPlan + correctness backend
    kernels.py                # optimized backend registry

  cache/
    global_param.py           # thin GP binding; no physical ownership
    plan.py                   # prefix/COW/private page plans
    transaction.py            # scratch/commit/quarantine sequencing
    acceleration.py           # denoiser cache protocol
    cache_dit.py              # OmniFlow Cache-DiT implementation

  parallel/
    topology.py
    group_plan.py             # startup ProcessGroupPlan/handle registry
    srt_bridge.py             # bind existing SRT TP/EP/MoE groups; never request-time init
    collectives.py
    tensor_parallel.py
    sequence_parallel.py
    cfg_parallel.py

  solvers/
    base.py
    euler.py
    flow_match.py
    unipc.py
```

模型特有逻辑默认留在各 example 的 adapter 中，通过 registry 注册。core 中不得出现
按模型名分支的 prompt、patchify、mRoPE、CFG 或 decoder 逻辑。

## 6. 核心协议

### 6.1 `DiffusionRequest`

规范请求至少包含：

- `RequestKey(session_id, gc_id)` 和稳定 request ID；
- modality、output type、prompt/condition bundle；
- cond/uncond/N-branch `BranchInput`；
- solver、step count、seed、generator、guidance 和 model-specific sampling 参数；
- output shape、image count、frame/chunk geometry；
- stream policy；
- prefix/cache context；
- 命名的 `execution_profile_ref` 和 cache profile；profile 在 admission 时解析为不可变的
  base weight、ordered adapter set、quant、compile、kernel/offload identity，request 不得任意
  切换部署量化或 compile 模式；
- deadline、priority 和 abort policy。

graph-facing ABI 与 engine ABI 必须分开：

```text
DiffusionRole.generate_image(meta, input_params)  # 保留现有 graph flat ABI
  -> LegacyGenerateImageAdapter.normalize(...)
  -> DiffusionEngine.submit(DiffusionRequest)

DiffusionRole.generate(meta, input_params)        # modality-neutral graph ABI
  -> RequestAdapter.normalize(...)
  -> DiffusionEngine.submit(DiffusionRequest)
```

与 graph 无关的核心入口固定为：

```text
DiffusionEngine.submit(DiffusionRequest) -> AsyncIterator[DiffusionEvent]
DiffusionEngine.abort(RequestKey, request_generation, reason) -> AbortResult
```

`AbortResult` 为 `accepted | already_terminal | not_found | generation_mismatch`，重复调用幂等。
standalone E2E 必须在不创建 Role、且环境中没有被禁止 diffusion runtime 的条件下通过，证明
`ContinueBatching`、typed cancel 和 graph transport 都只是集成 adapter，不是 core scheduler。

当前 graph runtime 传入的是 `Dict[str, List[AllocationInfo]]`，不会自动构造 dataclass。
旧扁平字段和 JSON/list/Tensor 兼容值只允许在 Role 边界转换一次；进入 engine 后不再
传播别名。`history_info`/`kv_cache` 是 graph 绑定并由 Role lifecycle lease 管理的运行时
资源，不作为可序列化 `DiffusionRequest` payload 传输。

### 6.2 `BranchInput`

每个 CFG branch 独立声明：

```text
prefix mode:
  none
  external_kv
  recompute_ids
  recompute_embeds

payload:
  full_input_ids
  full_input_embeds
  dynamic_input_ids
  condition images/media
  optional PrefixCacheRef
  cache publish policy: none | request | session
```

cond、uncond、image-uncond 等 branch 必须具有独立语义 identity。只读 prefix 只有在
完整 compatibility fingerprint 相同时才可共享；可写 scratch 永远不能 alias。

`publish_policy` 明确 self-prefill/static prefix 的生命周期：`none` 不发布，`request`
只活到请求 terminal cleanup，`session` 才可进入持久 history。external LLM condition
history 默认只读；diffusion 只有取得明确 writer policy 后才可向指定 namespace/range append。

### 6.3 `DiffusionCapabilities`

每个 model adapter 必须显式声明：

- 支持的 modality、输入模式和输出模式；
- request batch、step batch、semantic chunk、preview、incremental decode；
- attention topology：`causal`、`full`、`joint_full`、`block_causal` 或 custom；
- external/self prefix、static cross-attention KV、prompt cache；
- `historical_kv_timestep_invariant` 和 canonical commit 规则；
- CFG branch 数、distilled/classical CFG、CFG parallel 能力；
- TP/SP/CFG/EP/PP/HSDP/VAE parallel 及合法组合；
- Cache-DiT/其它 cache、LoRA、quant、offload、compile；
- loader、warmup bucket、shape 和 batch 限制；
- 支持的 program schema/version、structured region、operation kind 和 component binding；
- 可调度 operation 边界、最大不可中断 handler 时长，以及 nested loop/parallel join 上限。

未声明的能力 fail-fast，不能依据某个方法是否存在来猜测。

### 6.4 `OperationSpec`

`OperationSpec` 是不可变描述，不是带模型和 request 字段的对象。至少声明：

```text
op_id / namespaced kind / version
typed input ArtifactSpec[] / typed output ArtifactSpec[]
scope: request | output | chunk | refinement | step | branch
effects: pure | scratch-write | cache-read | cache-publish | history-append
         | external-io | provisional-emit | durable-emit
component binding and placement capability
batch contract and compatibility-key contribution
parallel contract and collective schedule signature
cache/fingerprint/invalidation contract
RNG stream and determinism contract
abort safe-point/yield/compensation contract
resource estimate and compile/kernel capability
```

`OperationContext` 只暴露当前 request/branch/iteration identity、typed artifacts、
显式 component handles、RNG、page/parallel plan 和 abort token。`OperationResult` 只能返回
声明过的 artifacts/effects；handler 不得读取 Role global、修改 program、持有下一请求可见状态，
也不得直接 publish history 或发送 terminal。

effect 决定 compiler 插入哪些系统 guard。例如 `cache-publish` 必须处于
`TransactionRegion`，其前方必须存在 bypass acceleration 的 canonical clean forward 和
all-rank fence；`durable-emit` 只能发生在相应 commit generation 已 ACK 之后。

### 6.5 Program build、compile 与 placement binding

model adapter 的执行入口不是 `forward_pipeline()`，而是：

```text
capabilities() -> DiffusionCapabilities
build_program(ModelConfig, DiffusionCapabilities) -> DiffusionProgram

ProgramCompiler.compile(
    program,
    deployment_bindings,
    runtime_capabilities,
) -> BoundProgram

BoundProgram.plan(request) -> ExecutionPlan + ProgramCursor
```

build/compile 在 readiness 前完成，program 具有稳定 digest/version。请求只能通过
`ConditionalRegion` 的规范 predicate 和 `LoopRegion` iteration 参数选择已验证路径，不能
动态插入 Python callable 或改变 topology。

每个 component binding 只能是：

- `INLINE`：当前 worker 内的 Torch/component executor；
- `COLOCATED_EXECUTOR`：同一物理 worker 中通过 OmniFlow 自有协议调用；
- `GRAPH_INPUT/GRAPH_OUTPUT`：由外部 OmniFlow Role 生产/消费 typed artifact；
- `COMPONENT_PORT`：standalone 模式注入的明确 RPC/local port。

V2 core 不 import graph coordinator 或外部 stage runtime。compiler 对 external binding 只生成
typed input/output boundary 和 ownership fence；placement、routing、retry 仍由 OmniFlow graph
层负责。

compile-time validator 至少证明：

- artifact producer 唯一、schema/shape/dtype/layout 可满足，optional join 无歧义；
- region body 无 back-edge，loop 有上限、cursor state 和 safe yield；
- operation effect 的 read/write/publish/emit 顺序合法；
- 每个可能路径都到达 exactly-one terminal，并具有 abort/error cleanup path；
- 同一 distributed operation 的 collective signature 在所有 rank/CFG wave 对称；
- inline/external 两种 binding 的规范 artifact ABI 等价；
- model capability、operation、kernel、parallel 和 cache 组合均已声明。

### 6.6 `ExecutionDomainSpec`

`ExecutionDomainSpec` 是 readiness 时生成的不可变 leaf-execution 描述，不是旧 `PipelineStage`
的替代品，也不持有 request state。每个可执行 operation 必须绑定一个 domain；同一 program
可以使用多个 domain：

```text
ExecutionDomainSpec:
  domain_id / schema_version
  backend_ref: native | sglang_srt@<pinned-version> | approved-plugin
  component_refs / canonical weight identities / component source partitions
  forward_abi_version / supported artifact and attention-layout kinds
  ProcessGroupPlan refs: TP / EP / MoE-routing / SP / CFG / DP / PP / HSDP / VAE
  KV access: NONE | GP_NON_OWNING_PAGED_VIEW
  dtype / activation and weight quant / KV quant / operator capabilities
  loader and shared-weight profile
  compile / offload / residency / Cache-DiT instrumentation compatibility
  batch, workspace, output and performance objectives
```

domain 只描述“哪个 component 在什么 topology/precision/backend 上可执行”。算法 route、step/chunk
循环、cache decision 和 solver state仍位于 Program/RequestState。Wan2.2 high-noise与 low-noise DiT、
H3 FL2VA与 Ref2VA DiT必须使用不同 component identity/domain；只有有完整 manifest等价证明的公共
encoder/VAE/LLM backbone才可指向同一 shared storage。一个 domain可以复用 SRT TP/EP/MoE，另一个
可以使用 V2 native CFG/SP/cache扩展，program只通过 typed artifacts连接二者。

readiness capability是以下集合的交集，任一项不满足即拒绝启动，而非运行时 silent fallback：

```text
model manifest
  ∩ operation contract
  ∩ execution backend/version
  ∩ operator/kernel
  ∩ topology/group plan
  ∩ platform/device
  ∩ loader/weight/cache/compile/offload profile
```

可构造的 `ExecutionDomainSpec` 即 ready binding，不兼作 draft：必须携带非空 backend capability
digest、非空求交 manifest和至少一个已满足的 required capability。`domain.digest`包含
`local_rank/handle_ref`，只作为 rank-local binding identity；跨 rank 的 collective key使用排除
这些本地字段、但保留 group rank order 的 `topology_digest`。
readiness 不信任调用方手写的 required 列表：它会从 dtype、每个 TP/SP/CFG/EP group、paged-KV、
weight/activation/KV quant、shared-weight mode、operator、Cache-DiT instrumentation、attention
layout、compile/offload/residency profile 自动求 capability closure。每个已列 process group必须绑定
启动期生成的 `local_rank`和 `handle_ref`，且所有 group 的 `ranks[local_rank]`必须指向同一
global rank；MoE operation没有 EP group、或任一派生 capability 为
UNSUPPORTED/N/A/缺失时，domain构造直接失败。

### 6.7 `BackboneExecutor`

协议只接收 OmniFlow 自有 `BackboneForwardPlan`，包括：

- request/branch identity；
- `ExecutionDomainSpec` digest和 component handle；
- input IDs/embeddings/latents/timestep/conditions；
- typed attention layout、position plan；
- GlobalParameter非 owning `PagedKVViewRef`；
- TP/SP/CFG/EP execution context与预编译 collective signature；
- output projection/spec。

`PagedKVViewRef`只包含已注册 KV tensor handle、本 rank slot/page table、logical ranges、每个
range 的最小读写权限、pool page size/capacity/layout digest、layout generation和完成 fence。
同一 logical page 的残页 prefix/scratch 可以共享 COW 后的 physical page，但不得映射到不同
physical pages；每个 view必须有 authoritative ready fence（可继承 handle fence），page ID 越界、
跨 logical page alias 或丢失 producer fence 均在合同层拒绝。
executor/attention kernel可以 gather/read/write计划内 slots，不能
allocate、COW、publish、free或延长 lease；这些操作仍只能由 GP transaction完成。

实现可以是 native PyTorch correctness module、SGLang SRT通用执行 backend、共享权重的
LLM-compatible module，或同一物理 worker托管的 executor。SRT backend负责把 plan翻译到稳定
external-forward seam并调用其通用 model/layer/operator/collective；它不创建 Req、不会进入 SRT
scheduler，也不拥有 token/page cache。V2 native backend负责 SRT/LLM不存在或 capability不匹配的
CFG/SP、block-causal/full/piecewise/packed attention、Cache-DiT instrumentation、semantic chunk
commit、VAE/audio/mux等能力。一个 operation只能选择已通过数值和collective gate的 backend，
不能在 forward 中途隐式换实现。

### 6.8 `DiffusionEvent`

统一事件类型：

```text
accepted
prepared
progress
preview
chunk_committed
chunk_decoded
result_ready
final
aborted
error
```

事件携带 request ID、step/chunk index、commit generation、applied control event IDs、
timing、可选 TensorMeta/device handle 和结构化错误。每个请求恰好一个 terminal event。

输出 artifact不是固定图像 tensor。`OutputSpec`可选择 final media/latent/action，以及有界的
`TrajectoryArtifact(timesteps, latents, noise_predictions, log_probs, decoded_samples)`；每项都声明
采样 stride、dtype、device/materialize policy、byte budget和 ownership fence。trajectory/调试输出
和普通 preview共用 backpressure/accounting合同，不能绕过 `max_output_bytes`或在 worker里无界累积。

## 7. 生命周期与执行模式

### 7.1 唯一状态机

```text
QUEUED
  -> PREPARING
  -> ADMITTING
  -> READY
  -> RUNNING(step, chunk)
       -> optional PREVIEW
       -> FINALIZING_CHUNK
       -> COMMITTING
       -> CHUNK_COMMITTED
       -> READY(next chunk) or DECODING
  -> FINISHED

任一安全点：
  -> ABORTING or FAILING
  -> ROLLBACK/QUARANTINE
  -> ABORTED or FAILED
```

所有 request-local artifact、program cursor、tensor、solver、RNG、Cache-DiT、branch/page
plan 和 progress 都在
`DiffusionRequestState`，不允许保存在共享 model adapter 或 Role 字段上。

`FINISHED/ABORTED/FAILED` 只有在 scheduler 不再访问 GlobalParameter、所有本请求
collective 已收敛、tmp refs/admission/cache 和 producer-owned output handles 已 cleanup 或明确
quarantine 后
才可对 Role generator 可见。这样 generator 结束触发的公共 Role lifecycle lease 释放不会与
后台 engine 的最后一次 MM/GP 访问竞态。若业务希望先展示结果，使用非 terminal 的
`result_ready`/durable data event；不能提前关闭 graph invocation。

已经转交 transport/consumer 的 output handle 不属于上述 cleanup 集合：engine 必须先把其
lease ownership 转给 framework resource-release callback，再允许 terminal；其回收由 consumer
ACK、TTL 和 ready fence 驱动，不能因 producer abort 提前释放。

### 7.2 三种 scheduler quantum

- `request`：一次调度可运行到最终结果，但 engine 仍在每个 denoise step 检查 abort。
- `step`：每个 tick 推进一个或若干兼容 denoise step，支持 continuous batching。
- `chunk`：以 semantic chunk commit 为持久边界；chunk 内仍可用 step batching。

三种模式共用同一 `BoundProgram`、operation handler 和输出流，不维护三份 denoise 实现。
scheduler 只在 compiler 标记的 yield/safe-point 处让出；跨请求 batching 的最小单位是
兼容的 leaf operation invocation，而不是整个 program 或历史上的 coarse stage。不同请求
可以处于 condition、不同 refinement region、denoise step 或 decode，但只有 op kind、
program/profile、artifact schema、effects、parallel/collective signature 和 batch contract
兼容的 invocation 才能合批。

## 8. Batch、admission 与公平性

batch packing 以本轮实际计算的 `max_total_tokens` 为主约束，request 数只作为可选保护上限。
资源 admission 仍拆成可观测的独立约束：

```yaml
runtime:
  max_running_requests: 8
  max_queue_size: 256
  max_total_tokens: 65536    # 本 tick 实际执行的 query/extend tokens；主 packing budget
  max_batch_size: 0          # 可选逻辑 request hard-cap；0 表示只由资源预算决定
  max_model_batch_rows: 0    # 可选 physical-row hard-cap
  max_attention_work: 0      # 可选 Q x visible-K/block-work 延迟预算
  max_batched_kv_pages: 0    # 0 表示启动 profile/GP hard-cap 决定
  max_private_pages_per_request: 0
  max_latent_bytes: 0
  max_cache_bytes: 0
  max_workspace_bytes: 0     # 0 表示启动 profile 决定
  max_output_bytes: 0
  max_inflight_materializations: 2
  batch_wait_ms: 5
```

`max_total_tokens` 的计数规则：

- 统计当前 leaf forward 真正产生 query activation 的 uncached/extend positions；
- 普通 diffusion 统计本轮 latent/query tokens；
- external prefix 只统计 dynamic suffix/target；
- self-prefill 首轮统计本轮尚未缓存的 prefix + target，后续只统计 dynamic target；
- semantic stream/chunk 只统计 current chunk extend，不重复统计 committed history；
- multiple outputs、CFG/N-branch 和 model expansion 按本轮实际执行的 physical rows 展开；
- padding 计入实际执行量。TP 通常复制同一 sequence；SP/CFG 会改变 local rows/tokens，最终
  以参与 rank 中最大的 `local_extend_tokens` 做 capacity gate，并同时记录 global logical total。

immutable prefix/history 不进入 `max_total_tokens`，避免 shared/cache hit 被重复计费；但它仍占
page residency，且 attention 读取成本随 visible K 增长，所以 admission 必须同时核算：

- immutable prefix shared pages；
- COW pages；
- 每 branch/current chunk private pages；
- latent、Cache-DiT、attention 和 collective workspace；
- output queue 中尚未消费的 durable frames。

`max_attention_work` 是可选的延迟/带宽保护预算，默认 estimator 可用
`sum(Q_i * visible_K_i)` 或 paged block-work；非标准 attention/model operation 由
`OperationSpec.resource_estimator` 给出等价 work units。它不能被混回 token budget，也不能
替代 `max_batched_kv_pages`。

每个 operation estimator 必须同时返回 estimate、估算依据和不确定性上界；executor回报真实
query rows、padding、workspace和峰值后，scheduler记录 predicted/actual误差。实际使用超过 hard
cap时停止接收新请求并 fail/poison当前不可信 profile，不能继续以错误 estimator超售显存。

真实 row 数按 `sum(num_outputs * cfg_or_guidance_branches * model_specific_expansion)` 计算，
不能只按 request 数或 CFG factor 估计。每个 row 使用稳定
`BatchRowKey(request_id, output_id, branch_id)`；batch repack、partial completion 和 peer abort
后，solver/RNG/Cache-DiT/KV scratch 只能按该 key gather/scatter，不能绑定瞬时 row index。

batch compatibility key 至少包括：

- program digest/version、当前 region/op kind、component/execution profile；
- model adapter、`base_weight_epoch`、ordered adapter-set fingerprint、quantization identity；
- latent H/W/F、chunk/window、patch/token layout；
- solver/order、当前 timestep 或 per-row timestep capability；
- CFG mode/branch count/parallel mapping；
- attention/position layout；
- TP/SP/CFG topology；
- Cache-DiT profile/current decision；
- compile/CUDA graph bucket；
- output/decoder contract。

调度器应在有界窗口中寻找兼容请求，避免一个不兼容队首长期阻塞后续请求；同一
session 的 semantic chunks 保序。随机数由 per-request generator 产生，batch 重排和其它请求
abort 不得改变结果。

每个 distributed tick 生成 `BatchPlan(generation, digest, ordered BatchRowKey[],
collective_signature)` 并广播校验。只允许在 collective safe boundary compact；in-flight
collective 中被 abort 的 row 先标记 inactive/padded，所有 rank 完成同一 collective schedule 后
再移除。每个 request 只有 topology 声明的 output leader 可以发出事件。

page admission 复用现有 `PageAdmissionDemand/PageAdmissionLease` 语义，但仍是每个
DiffusionEngine process-local 的 permit accounting。它不替代
`allocate_page_intent`，不是跨 actor 的 authoritative MM capacity service，也不修改
GlobalParameter allocator。shared content IDs、COW/private pages 和物理 page hard-cap 必须
分别核算；ownership/completion 不可证明时 poison 当前 admission controller 并停止接新请求。

平台/Role 的 ingress 限流只保护入口队列，不等价于 diffusion resource admission；rows、
tokens、GP pages、latent/cache/workspace 和 output backlog 的准入只能由 DiffusionEngine
根据上述预算完成，不能依赖 Role 并发上限实现 `max_batch`。

Role 的 `generate` 使用 `ContinueBatching`：Role 只透传每个 async frame，真正的长期
continuous scheduler 位于 `DiffusionEngine`，避免 graph 层和 engine 双重 batching。

`ContinueBatching` 是 graph call 的 `batching_strategy`，不是 Role 方法内部可自行设置的
属性。迁移每个 example 时必须在 `diffusion.generate*` 调用点显式配置
`BatchingStrategy.ContinueBatching`；legacy graph 未迁移前继续走兼容路径并做 A/B。

## 9. GlobalParameter paged KV

### 9.1 不变的物理合同

以下现有能力直接复用，不修改其 ownership：

- strict history plan/snapshot；
- `PageAllocationIntent -> allocate_page_intent -> PageSlotAssignment`；
- immutable read pages、residual COW、private pages；
- `publish_global_params`；
- `append_to_global_parameters`；
- `release_tmp_cache`；
- page-count/barrier、layout registration、tiering、remote copy 和 reshard。

V2 只新增 `GlobalParamKVBinding` 薄层，负责生成调用计划、记录 tmp owners、组织
publish/history/cursor 顺序；它不分配 tensor、slot 或另一套 cache。

Role 启动时由 model/executor 提供 OmniFlow 自有 `KVLayoutSpec`，再通过现有
`alloc_global_params(..., reuse=True)`、layout registration 和 barrier 校验或绑定 storage。
`GlobalParamKVBinding` 只解析 graph 的逻辑 binding alias 并调用既有 facade；不得直接访问
SlotsManager/Redis metadata，也不得重写 match、COW、transfer 或 allocation 算法。配置中的
page size 只能是 `expected_page_size` 校验值，不能让 V2 重建或 resize 已注册 GP。

复用同一个 GlobalParameter/MemoryManager 子系统不等于所有模型复用同一个 named
`kv_cache` layout。LLM 与 diffusion 的 `KVLayoutSpec` 不兼容时必须注册不同的 graph global
parameter binding；只有 schema 与 capability 等价时才允许解析同一组 pages。

### 9.2 身份不可混用

- history storage page ID：mutable session storage locator；
- KV content page ID：compute 从 canonical semantic hash 链派生的 immutable identity；
- local slot：某个 MM/layout/device 上的物理位置；
- `req_id`：一次临时 compute ref 的 cleanup owner；
- request/session ID：业务生命周期 identity。

history storage ID 绝不能直接作为 KV content ID。完整转换必须读取 history hash rows，
再由 model adapter 构造 KV content chain。

### 9.3 三类 cache

| Cache | Owner | 生命周期 |
|---|---|---|
| attention paged KV | GlobalParameter | immutable prefix、session committed chunks、current scratch |
| denoiser acceleration | DiffusionEngine | request/chunk/branch，例如 Cache-DiT、TeaCache |
| prompt/condition embedding cache | encoder/runtime | tokenizer/text-encoder/base epoch/adapter-set fingerprint |

三者不得共享 key 空间或释放逻辑。

### 9.4 Prefix compatibility

必须拆开三层身份，不能把 local topology 混入 immutable content ID：

1. semantic KV content identity：由 canonical input/hash chain、模型语义和逻辑 tensor
   schema 派生，不包含 tier、device、slot、provider、本地 TP/SP rank 或 raw pointer；
2. source `LayoutMeta`：描述 component semantic labels、dtype/shape、page size 和 source
   shard layout，供现有 GlobalParameter transfer/reshard 判断是否合法；
3. local residency view：本次 request 解析出的 provider generation、local slots 和 tmp owner。

`PrefixCacheRef`/semantic fingerprint 至少包含：

- checkpoint/revision/content digest、`base_weight_epoch`；
- component/backbone mode；
- dtype、KV dtype/quant、逻辑 layer/head/head-dim schema、page size；
- 独立的 adapter/LoRA identity、`adapter_version` 和 scale；
- tokenizer/chat template、token/media content digest，以及独立的 canonical prefix token-ID digest；
- RoPE/mRoPE/position、attention layout 和 mask version；
- branch semantic context、prefix length、canonical commit rule/version；
- condition image offsets/shapes/layout。

source TP degree/layout 与本地不同时，不得简单生成另一个 content ID 或一律判 miss：若
现有 GlobalParameter `LayoutMeta` 能合法 reshard，则沿 demand path 搬运/reshard；不支持时才
fail closed。任意 branch label、session/request ID 只属于引用/ownership；若两条 branch 的
完整 semantic content 确实相同，其 immutable read pages 可以共享，但 writable pages 永不共享。

即使 checkpoint 相同，LLM causal prefix 与 diffusion bidirectional prefix 的上层 K/V
也可能不同。只有 model capability 明确保证 hidden/KV 等价时，才允许 LLM -> diffusion
zero-copy page reuse；否则必须自 prefill。

external prefix miss 默认 fail closed。只有 request 在 admission 前选定 `recompute_ids` 或
`recompute_embeds` 才可 fallback；fallback 的完整 prefix content digest和实际 prefix IDs 的
canonical digest必须同时与 `PrefixCacheRef`一致，embedding handle还要携带匹配完整 IDs 的
`token_ids_digest`。因此 cache hit/miss不能静默切换到另一段文本或另一组 embeddings。

### 9.5 Commit 顺序

GlobalParameter 的成功边界保持：

```text
clean/canonical forward
  -> complete-page write fence
  -> KV provider metadata ACK
  -> history append ACK
  -> local cursor / commit_generation update
  -> chunk_committed event
```

KV publish 成功而 history append completion 未知时，相关 generation 必须
quarantine/poison，不能伪装成全部回滚，也不能盲目重试非幂等 append。

本文中的 rollback 仅表示“在 authoritative publish ACK 之前释放未提交 scratch”。一旦
immutable KV metadata 已 ACK，或调用 completion 未知，禁止物理 rollback：前者保留已提交
page，后者 quarantine/poison。history append 必须携带 exact `start_idx` 和完整 schema field
group；不能依赖 implicit tail append，也不能引入 GP 之外的 metadata setter。

## 10. Chunk diffusion 与 attention 语义

必须区分：

- execution/prefill chunk：显存执行切片；
- semantic diffusion chunk：跨 chunk 的状态与 KV commit 单位；
- stream frame：下游看到的输出单位。

典型 block-causal layout：

```text
[immutable condition | sealed clean chunks 0..k-1 | current noisy chunk k]
```

规则：

1. current chunk query 可以看到 condition、全部可见历史和 current chunk 的全部 K/V；
2. current chunk 看不到未来 chunk；
3. current chunk 内 visibility 由 model capability 声明，默认不能假定双向；
4. noisy step 的 current K/V 只在 private scratch page 中覆盖，永不 publish；
5. 每个将要提交的 final clean latent 都必须执行一次 canonical clean
   forward；该 forward 强制绕过 Cache-DiT/TeaCache/任何 block skip，不得依赖
   最后一个 noisy step 的 K/V；
6. canonical clean forward 的全部 branch K/V 完整 fence 后才可按 model
   capability 提交为下一 chunk 的 history；
7. model 若让 timestep modulation 改变 historical K/V，必须禁用历史 KV reuse；
8. `joint_full`/full-current block 是 attention atom，不能被通用 prefill chunk 从中间切开。

semantic chunk 应优先 page-aligned。无法对齐时，必须按注册的 `KVLayoutSpec` 对每个
component/location 做 canonical padding 和完整初始化，记录精确 logical length，并且只发布
complete physical pages；后续续写使用现有 residual COW。禁止发布任意 component 中的
半初始化 page，也禁止 V2 改变 GlobalParameter 的 page-size/partial-page 协议。

rolling window/sink 在 chunk commit 边界生效。已提交 chunk 默认由 session 保留；只有
明确的 reset/close/window eviction 才释放。

## 11. TP、SP、CFG 与其它并行

V2 自有 `ParallelTopology`/`GroupSpec` 合同，但不重复实现 SRT已经稳定提供的 distributed
bootstrap、parallel-state、TP/EP/MoE collectives，也不在已有 worker内创建第二套同语义 runtime。
部署编译器在 worker启动前生成唯一 `ProcessGroupPlan`，包含确定的 group创建顺序、成员和用途：

- 已有 LLM/SRT worker提供的 world、TP、EP、MoE-routing、DP handles由 `srt_bridge`绑定复用；
- diffusion需要而现有 backend没有的 CFG、Ulysses/Ring SP、VAE spatial/patch、特定 HSDP/PP
  groups，由 OmniFlow platform group registry按同一 plan在启动期创建一次；
- 两个 domain若 group membership/order完全一致则引用同一 handle，不按名称重复 `new_group`；
- standalone launcher可以用 `torch.distributed`执行同一 plan，再把 handles注入 engine。

禁止 engine、model adapter或 request handler调用 `init_process_group/new_group`。SRT global
parallel-state只能在 worker readiness阶段由 bridge绑定，request只携带不可变 group ref；backend
缺少某种 axis时由 V2 native extension实现，不能伪装成已有 TP/EP group。

M1 基础坐标为：

```text
base_world_size = dp * cfg * sp * tp
base_rank = (dp_rank, cfg_rank, sp_rank, tp_rank)
```

每个 `GroupSpec` 明确 axis/rank order、成员、leader/output rank、collective timeout、创建与销毁
顺序。EP 不是模糊的乘数：model capability 必须声明它复用 DP/TP 轴还是新增正交轴，并给出
expert owner/routing group 与完整 world-size；PP/HSDP 同理作为后续正式坐标扩展。未经验证的
TP x SP x CFG x EP 组合在 readiness 时 fail-fast。

### 11.1 TP

- 权重按 TP shard；KV tensor 按本地 KV heads/head dim 存储；
- 各 TP rank 使用相同逻辑 content page IDs，各自解析本地 slots；
- page plan、abort、step/chunk progress 必须一致；
- 任一 rank forward/publish 失败，整个 scratch generation 失败。

### 11.2 SP

- M1 实现 Ulysses-style sequence/head all-to-all；Ring/AllGather-KV 作为后续 backend；
- mask、positions、atomic ranges 和 padding mask 必须随 shard 变换；
- page/commit geometry 优先 page-aligned；若模型允许 partial page，所有 SP rank 必须使用
  相同 logical length、对本地注册 component 做完整页初始化，并 collective publish，任何单 rank
  不得提前使 partial page 可见；不具备该能力的 backend 在 admission 拒绝非对齐请求；
- commit 只有在所有 SP rank fence/ACK 后才由 leader 发布 generation event。

### 11.3 CFG parallel

- 支持 `serial | parallel | auto`；支持 1、2 和 N branch；
- branch 数大于 CFG degree 时分 wave；BAGEL 三分支是正式测试场景；
- 只有 fingerprint 完全一致的 immutable pages可只读共享；
- branch scratch、tmp owner、Cache-DiT state 必须独立；
- prediction 聚合后只更新一次 latent，再向相关 ranks 广播；
- clean KV commit 使用哪个 branch 或是否各 branch commit，由 model adapter 显式声明。

### 11.4 组合约束

- 所有 collectives 在同一 batch/rank 上必须对称；
- abort decision 由 leader 产生并广播；Cache-DiT 先对 TP/SP-local statistics 做规定的
  all-reduce，再由 request leader 生成稳定 row-key decision mask 并向相关 TP/SP/CFG groups
  广播；
- TP x SP x CFG 是 M1 验收组合；
- generic SRT EP/MoE bridge在 M1完成 contract/correctness；Hunyuan作为首个 parity gate，M2完成
  更多模型、性能和大规模生产验证；
- DP replicas/session affinity、PP、HSDP/FSDP2、VAE spatial/patch parallel 的接口
  首期定义，按里程碑实现。

### 11.5 SRT复用与 V2扩展边界

| 能力 | 默认实现 | V2责任 |
|---|---|---|
| world/TP/EP/MoE init与 rank mapping | 复用兼容 SRT/common runtime | 生成/验证 `ProcessGroupPlan`，绑定 handles，拒绝不对称 topology |
| TP linear/embedding/norm、MoE routing/expert算子 | 复用 SRT | 提供 typed component/domain/collective contract和数值 gate |
| CFG parallel | V2 | branch wave、stable identity、prediction join和 abort/cache一致性 |
| diffusion SP | 能复用的 kernel/collective复用；否则 V2 | layout/position/mask变换、Ulysses/Ring capability和 page/commit fence |
| HSDP/FSDP2、VAE/text-encoder并行 | platform/SRT能力加 V2 binding | component-specific domain、residency、artifact transport和组合 gate |
| dual-DiT timestep route | V2 Program | 不是 EP；分别管理 domain、cache、LoRA/quant和 residency |

因此“支持 EP”不意味着 V2 重写 expert layer；也不意味着任意 diffusion component自动支持
EP。adapter仍须声明 shard/routing/layout，SRT backend和checkpoint loader均通过后才能启用。

## 12. Abort

`DiffusionRole` 同时实现 `cancel_generate` 和 `cancel_generate_image`，两者都映射为：

```text
engine.abort(RequestKey, request_generation, reason) -> AbortResult
```

语义：

- queued：立即移出队列；
- prepare/admission：取消 waiter/lease；
- running：在 forward 前后、solver step 后、commit 前检查；
- 已发射 GPU kernel 不做不安全强杀，在下一个 collective-safe point 收敛；
- batch 内只删除目标 request，不影响 peers；
- TP/SP/CFG 所有 rank 同时观察同一 abort generation；
- collective-safe point 具有 watchdog/timeout；超时后整组 request generation 失败并隔离未知
  completion 的资源，不能让某个 rank 单独继续；
- 逆序释放 scratch tmp refs、page admission、Cache-DiT 和 producer-owned、尚未派发的输出
  handle；已派发 handle 按 transport lease/ACK/TTL 回收；
- cleanup completion 未知时 quarantine；
- commit 前 abort 获胜则不 publish；commit ACK 后 abort 则保留已提交 chunks；
- terminal event 恰好一次，terminal 后禁止继续 emit。

engine 是 diffusion scratch、acceleration state 和未派发 output 的唯一 cleanup owner；Role 与
MemoryManager lifecycle 只做幂等兜底。disconnect cleanup 不等待 terminal 被消费者读取；
terminal 同时写入不可阻塞的 state/mailbox wakeup，不能依赖 data queue 腾出容量。

async Role 不得同步执行完整 denoise；它只等待 engine output queue，因此取消请求可以
及时进入 engine。

## 13. Cache-DiT 与其它 denoiser cache

统一协议 `DenoiserAcceleration`：

```text
begin_request
begin_chunk
plan_step
before/after block
finish_step(outcome)
on_batch_repack(ordered BatchRowKey[])
force_refresh(reason)
memory_usage / evict
end_chunk(commit | abort)
invalidate
release(after_gpu_fence)
```

Cache-DiT 必须支持 DBCache、TaylorSeer 和 SCM profile，兼容 single/multi transformer、
single/multi block-list。实现不得按外部 pipeline class 名硬编码。

state/fingerprint 至少包括：

```text
BatchRowKey(request, output, CFG branch) + session_generation + chunk
step_index + step_generation
model/adapter implementation version + transformer/block-list topology
base_weight_epoch + ordered adapter-set fingerprint + quantization identity + condition digest
shape + dtype/quant + attention layout
solver/timestep schedule + cache backend/profile/version
```

组合规则：

- 每个 row 的 local statistic 先在其 TP/SP groups 做规定的 all-reduce，request leader 再按稳定
  `BatchRowKey` 生成 decision mask 并广播；禁止按 batch 中的瞬时 row index 绑定 state；
- CFG ranks 为保证 collective 对称，采用所有 branch decision 的 compute union，或由
  model capability 证明 branch-local schedule 安全；
- fused batch 只合并 cache profile/decision 兼容的 states，或使用逐 row cache state；
- CFG wave 固定 branch affinity；wave/rank 变化若没有显式 feature-state transfer，必须 invalidate；
- 默认在每个 semantic chunk 边界重置 acceleration state；只有 capability 证明安全且 fingerprint
  完整时才允许跨 chunk 继承；
- prompt/control、shape、adapter set、base epoch、quantization identity、scheduler 或不安全
  chunk 边界变化时失效；
- abort 只丢当前 scratch feature，不影响已提交 KV；
- canonical clean commit forward 必须使用 `force_full_compute=true` 和
  `acceleration_read=false`，对所有 denoiser acceleration backend 强制 bypass，并丢弃其
  当前 noisy-step 的中间结果；
- 无法证明安全时回退 full compute，而不是复用可疑特征；
- CUDA graph 不支持动态 skip pattern 时回退 eager。

TeaCache、MagCache、StepCache 等通过同一协议接入，不改变 attention KV。

## 14. 权重共享与模型生命周期

权重共享独立于 KV 和 Cache-DiT。必须区分现有平台能力和 V2/平台待补合同：

- 现有可直接复用：per-device load lock、checkpoint sentinel、per-weight owner/follower、
  MemoryManager IPC bind 和 ready polling；
- 待扩展后才能使用：显式 handle/refcount、`base_weight_epoch`、owner failure recovery、release、
  offload/residency lease 和 online-update transaction；
- 显式配置 `shared_weights.enabled`，不再从 request-cache 开关隐式推导；
- identity 包含 checkpoint/revision/digest、component/FQN、dtype/quant、TP/EP shard、
  transform version；
- shared base weights 只读；LoRA 使用非原地 overlay；
- owner 完成 load 后 readiness/barrier，followers 才进入 warmup；
- 只有 owner 能迁移、offload 或释放物理 storage；迁移前必须等待所有 executor read lease
  quiesce。平台 handle/refcount 未完成前，`shared_weights x offload/sleep/online-update` 必须
  fail-fast，不能假设已有 release/migrate 能力；
- base checkpoint/online base-weight 更新递增全局 `base_weight_epoch`，使依赖
  base hidden/KV 的 paged KV、Cache-DiT、prompt cache 和 compile buckets 失效；
- per-request LoRA 使用 `(adapter_id, adapter_version, scale)` identity，只失效匹配
  adapter 的 cache/bucket，不递增全局 base epoch；
- quantization 是 shared-weight identity 和 cache fingerprint 的一部分；重载 quantized base
  走新 `base_weight_epoch`，不把单请求 adapter 切换误当全局权重更新。

V2 只有一个共享 storage ownership协议（MemoryManager），允许两个经审计的 loader frontend：

```text
ExecutionDomain component loader
  -> SRT-backed component: vendored SRT generic loader
     native component: omni_flow.compute_flow.utils.modeling.load_model(...)
  -> 两条路径最终进入同一 load_model_shared/MemoryManager owner-follower 协议
       -> acquire_device_load_lock
       -> alloc checkpoint sentinel
       -> owner: real build/load/postprocess
                 -> per parameter alloc_shared_weight/copy/swap/mark-ready
                 -> sentinel mark-ready
       -> follower: wait sentinel ready -> meta build
                    -> get_shared_weight bind or local fallback
                    -> load/postprocess -> publish eligible fallback
       -> release_device_load_lock
  -> all-rank component readiness barrier
```

SRT-backed DiT/LLM/MoE优先复用其通用 checkpoint mapping、TP/EP shard、quant pack和 operator
postprocess；native VAE/codec/特殊 DiT使用 OmniFlow loader。二者都必须消费同一
`ComponentLoadSpec/SharedWeightManifest`。diffusion_v2不直接申请 CUDA IPC tensor、不维护
shared-weight dict，也不复制 `shared_weight_v2` 的 owner/follower逻辑。当前 LLM loader已经接入
相同 MemoryManager协议；只有 checkpoint source、canonical tensor key/FQN、dtype/quant/
postprocess和 TP/EP shard完全相同，LLM与 diffusion才允许解析同一物理 storage。

现有 MM key和生命周期还存在已知边界：storage由 MM强引用常驻到进程结束；没有 release/
refcount/lease；device lock没有 owner TTL；owner在 loading中失败会留下不可自动接管的 generation；
当前 key没有完整 revision/content digest/quant/transform manifest，cache hit也不能替 V2证明跨路径
tensor等价。因此：

- MM-W0/M1 只承诺同一 MM endpoint、同宿主/物理 GPU、exact same resolved checkpoint path与
  component subfolder、FQN、dtype、TP/EP shard和 postprocess profile的静态 owner/follower共享；
  不同 revision/quant/transform隔离与跨路径 alias依赖 `SharedWeightManifest`（MM-W1）；
- H3 Qwen encoder与 LLM等跨路径共享必须等待或同时交付 `SharedWeightManifest`和 canonical source
  alias证明，不能按相似 FQN猜测；
- Wan high/low DiT、H3 FL2VA/Ref2VA等 partition必须使用不同 resolved source/key；真正相同的
  encoder/VAE只有 digest/layout/transform证明一致时才 alias；
- follower构造仅对“所有 Parameter均被 checkpoint覆盖，或 local-only Parameter明确重建/改为
  buffer”的 adapter开放；否则关闭共享。follower model构造在当前全局 Parameter patch实现下串行；
- 当前 write-suppression不是内核级只读保护；每个 loader/postprocess必须审计并探测 write-set，
  shared base禁止 in-place merge/view-write。owner CUDA copy完成后必须有 producer fence/synchronize，
  sentinel ready与 all-rank warmup barrier不能代替 device completion；
- V2禁止旁路高层 loader直接 `get_shared_weight`；在 MM-W1 ready-only get交付前，只能走已先等待
  checkpoint sentinel的 owner/follower路径；
- owner failure recovery、poison/retry、ack校验和 lock fencing是 Platform前置任务；
- `shared_weights x offload/sleep/release/online-update` 在 handle/lease/refcount交付前保持 fail-fast；
- CUDA IPC只代表同机共享，跨节点仍是显式分发/复制，不宣称 zero-copy。

首期允许 LLM 与 diffusion 是两个逻辑 Role/进程；只有同设备且满足 IPC/布局条件时才绑定
同一物理 storage，跨 GPU TP/SP/CFG/EP ranks 仍各自持有对应 replica/shard。未来可由一个
fused physical worker 托管两个 scheduler 和一个 module object；即便融合物理 worker，两个
request state machine 仍保持独立，并通过 device arbiter 在 LLM token 与 diffusion step/chunk
safe point 间公平调度。

## 15. Stream diffusion

### 15.1 三类输出与两种完成边界

- `preview`：provisional denoise preview；允许合并/丢弃，不更新 KV/history；
- `chunk_committed`：latent/KV/history 已 durable commit；不等于 decode/materialization ready；
- `chunk_decoded`/`result_ready`：对应 committed generation 的用户可消费数据或 ready handle；
  不允许丢弃；
- `final`：最终聚合输出；不允许丢弃。

### 15.2 Backpressure

- 每请求使用同时按 frame 数和 bytes 限流的 async data queue，另有不受 data queue 占满
  影响的 control/terminal mailbox；
- preview 在 decode/D2H/materialize 前按 `drop_oldest/coalesce` 策略降载，避免先做昂贵输出
  再丢弃；
- durable queue 满时暂停该 request 的后续 step/chunk；
- `aborted/error/final` 终态事件不得等待已满 durable data queue；terminal mailbox 是不可阻塞
  state wakeup，不是 producer 可能等待的普通 queue slot；
- 其它请求仍可调度；
- iterator close/client disconnect 自动触发 abort；
- M1 明确 `COMPUTE_DONE -> MATERIALIZING -> OUTPUT_READY`、side-stream fence、abort cleanup
  和 handle ownership；M2 再优化 compute/decode/D2H overlap。

### 15.3 Tensor transport

大 latent/video/action 不默认 GPU -> CPU -> GPU。事件优先携带 OmniFlow TensorMeta、
shared output 或 device handle；handle 必须包含 request/commit generation、lease ID、device、
dtype/shape、ready fence、owner、ACK/TTL。独立 VAE/decoder Role 增量消费 committed handle。
abort 只释放未派发 producer handle；已派发 handle 等 consumer ACK/TTL 且 ready fence 完成后
回收。只有最终 API 明确需要 CPU/base64 时才 materialize。

### 15.4 Session control

semantic chunk session 支持：

- session affinity、monotonic chunk index 和 commit generation；
- reset、close、TTL/LRU 和 rolling window；
- prompt/control update 在 chunk boundary 原子应用，带 event ID 去重；
- abort 后默认保留已 commit chunks，回收 current scratch；
- resume 是引用已提交 generation 的一个新 request/request generation，不能复活已经 terminal
  的原 request；新请求必须验证 base weight、adapter set、quant/cache generation 和 capability
  fingerprint。

## 16. Model integration 与完整 diffusion 功能

`DiffusionModelAdapter` 负责声明 capability、构造 program 和注册无状态 operation
handlers，不负责 admission、batch、abort、cache transaction 或跨 Role 路由：

- `capabilities()` 和 `build_program(...)`；
- input normalization/validation；
- component load map；
- condition encode/embedding injection；
- latent/noise initialization；
- timestep/sigma preparation；
- patchify/unpatchify、mask、mRoPE/positions；
- branch construction、CFG combine/renorm/interval；
- model forward plan；
- solver selection、prediction/input scaling hook；solver update 和 request-local solver state
  归 V2 solver implementation/engine；
- canonical clean commit forward；
- output metadata/postprocess；
- capability-specific cache invalidation。

基础 solver 由 OmniFlow clean-room 实现并用数学/数值测试验证：Euler、FlowMatch、UniPC。
model-specific scheduler 可以注册，但必须为每个 request/branch/chunk 独立实例化或显式
clone state，不能把 cursor/history 放在共享 adapter 上。

component placement 通过同一 program binding 支持：

- `INLINE`：为 standalone/offline 在 DiffusionRole 内加载 component；
- `COLOCATED_EXECUTOR`：同 worker 共享 module/weight handle，但保留独立 request state；
- `GRAPH_INPUT/GRAPH_OUTPUT`：text/vision/VAE encoder/decoder 是现有 OmniFlow Roles；
- `COMPONENT_PORT`：显式注入的 local/RPC component port。

所有 binding 必须产生同一规范 artifact、`DiffusionRequest`/`DiffusionEvent` 和数值结果；
不得让 external binding 改变 CFG、cache commit、abort 或 stream 语义。

### 16.1 代表性 program 形态

```text
standard:
  validate -> parallel(condition encoders) -> join -> latent/schedule
           -> loop(step: branch -> forward -> guidance -> solver)
           -> decode -> final

stream/chunk:
  prepare -> loop(chunk:
      apply-control -> build-history -> init-latent
      -> loop(step: cache-plan -> forward -> guidance -> solver -> preview?)
      -> transaction(canonical-clean -> fence -> KV/history commit -> durable emit)
      -> incremental-decode?) -> final

coarse-to-fine / two-stage:
  condition -> profile-A -> loop(step) -> resize/re-noise
            -> profile-B -> loop(refinement-level -> loop(step)) -> decode

multi-tower / audio-video:
  parallel(video-condition, audio-condition) -> join
  -> loop(step: parallel/coupled video/audio forward -> bridge -> solver)
  -> parallel(video-decode, audio-codec/vocoder) -> synchronized final

dual-DiT by timestep (Wan2.2 A14B):
  condition -> latent/schedule
  -> loop(step: select(high-noise DiT | low-noise DiT)
                -> branch/guidance -> solver)
  -> video-decode/encode

semantic clip carry (Wan2.2 S2V):
  text/image/audio encode -> loop(clip:
      slice-audio -> condition(previous-motion-carry)
      -> loop(step) -> decode -> transaction(commit-carry -> emit)) -> mux

packed joint AV (MiniMax-H3):
  route(FL2VA | Ref2VA) -> parallel(multimodal-encoder, video/audio condition)
  -> packed-layout -> loop(step:
       joint-DiT -> parallel(video-solver, audio-solver) -> anchor-reinject)
  -> parallel(video-VAE, audio-VAE) -> synchronized mux
```

这些结构覆盖模型特有的 before-denoise、双 transformer/expert、DMD、pyramid refinement、
LoRA/profile switch、incremental decoder 和 postprocess/export；它们是 region/operation
组合，不恢复可持有全局状态的 `PipelineStage`。

## 17. Loader、扩展与性能能力

完整目标能力通过 `ExecutionDomainSpec`选择 SRT通用基础设施或 V2 native扩展；相同能力不得在
同一 domain里同时安装两套 owner/hook。目标包括：

- local/Hugging Face path、revision、trust-remote-code policy；
- diffusers-layout component manifest，但不用其 pipeline runtime；
- sharded safetensors/index、bin/pt，按 component 选择和多线程加载；
- model registry/out-of-tree plugin；
- per-component BF16/FP16/FP8/INT8 等量化；
- LoRA add/remove/activate/pin/LRU，batch 按 adapter 隔离；
- model-wise/layer-wise offload；
- eager、regional compile 和 CUDA graph bucket/fallback；
- prompt embedding/static cross-attention KV cache；
- VAE tiling/slicing/parallel、异步 encode/decode；
- startup profile、warmup、dummy mode、sleep/wakeup 和受控 weight update。

### 17.1 Component load transaction

`ComponentLoadSpec` 至少声明 source、pinned revision/digest、variant/subfolder、required/optional、
component FQN、prefix/remap、target dtype/quant 和 TP/EP shard rule。加载事务固定为：

```text
discover manifest/config
  -> select loader frontend (sglang_srt | omni_native)
  -> build/meta allocate under component-construction lock when required
  -> rank-aware shard load or leader broadcast
  -> verify keys/shapes/dtypes/tied aliases/quant metadata
  -> model postprocess
  -> all-rank ready barrier
  -> publish readiness/shared-weight binding
```

SRT frontend复用已验证的 generic checkpoint remap、TP/EP shard loader、quant pack和 MoE model
construction；native frontend覆盖没有 SRT实现的 VAE/codec/custom component。两者都返回相同
`ComponentHandle`与 manifest，不允许 model adapter根据 frontend读取 loader私有对象。

missing/unexpected/duplicate key、shape/dtype、shard mapping 或任一 rank 失败都不得进入 ready；
未发布对象回收，completion unknown 的 shared binding 隔离。`trust_remote_code` 默认关闭；开启
时必须 pin revision/content digest，并进入 weight identity。

### 17.2 `ModuleTransformPlan`

weight load/share、parallel shard、quant、LoRA catalog、attention replacement、Cache-DiT block
instrumentation、compile、offload/profile/warmup 是 module lifecycle transform，不是 request DAG
stage。adapter 输出显式、versioned `ModuleTransformPlan`，compiler 校验 transform 顺序、唯一
forward override、hook pre/post 顺序和互斥；禁止多个插件 monkey-patch 同一 module/forward。
Cache-DiT block instrumentation 必须在 regional compile 分区前可见，并通过 compile 后的 hook
ABI 测试。

### 17.3 LoRA

- request 选择 ordered multi-adapter set，而非单个隐式 LoRA；fingerprint 包含 adapter ID、
  version、顺序、canonical scale 和 component target；
- target 可为共享 LLM/DiT backbone、独立 DiT、text/vision encoder 等显式 component；
- load 时校验 rank/alpha、target FQN、TP shard、dtype/quant 和 per-component scale；
- catalog publish 在全部 rank 原子完成；in-flight read lease 存在时禁止 unload/LRU eviction；
- LoRA x quant/compile/CFG/Cache-DiT 未验证组合 fail-fast；shared base 永不原地 merge。

### 17.4 Quantization domains

必须区分 pre-quantized checkpoint 与 runtime quantization，并分别声明：weight/component、
activation、attention KV、Cache-DiT feature cache、collective communication 五个 domain。identity
包含 backend/format、scale/zero-point、group/block size、mixed-component precision 和 kernel ABI。
FP8/INT8 是 M2 生产目标，INT4/NVFP4 等低比特为 capability-driven M3；loader format、硬件、
kernel、shared-weight layout 和 prefix fingerprint 必须联合校验。request 只能选择已加载的
execution profile，不能现场改变 quant domain。

### 17.5 Offload/residency

offload 配置声明 pinned CPU budget、GPU resident budget/layers、prefetch depth、stream/event 和
overlap policy。每次 forward 持有 active-weight read lease；owner 迁移前等待 quiescence，TP/EP
ranks 对称 prefetch/evict，abort/error 取消尚未使用的 prefetch 并在 fence 后释放 staging。
shared weights、LoRA、quant、compile/CUDA graph、TP/SP/EP/HSDP 的组合必须明确支持或拒绝；
平台尚无 weight handle/refcount 时 fail-fast。

### 17.6 Compile/CUDA graph

compile/capture identity 至少包含 model/adapter implementation 和 program digest、base epoch、
ordered adapter set、quant/component placement、attention/kernel/layout/mask version、完整
TP/SP/CFG/EP topology、page-table ABI/page size/max context、output/expanded rows、solver order、
Cache-DiT skip strategy、offload/residency、batch rows、H/W/F、chunk/window 和 dtype。

CUDA graph 还必须验证固定 input/output/workspace、graph-safe page-table view、capture-pool 内存
预算和 concurrent capture single-flight。配置显式选择 `fallback_policy: error | eager`；只有选择
`eager` 才能记录 metric 后回退，不能静默关闭用户指定的 compile/capture。

### 17.7 Kernel/operator coverage

correctness backend 必须覆盖 self/cross/joint attention、full/block-causal/arbitrary typed mask、
GQA/MQA/varlen，以及 RMSNorm/LayerNorm/AdaNorm/timestep modulation、RoPE/mRoPE、MLP/MoE、
patchify/unpatchify、必要 conv/VAE、CFG combine/renorm、solver update 和 Cache-DiT block-hook ABI。
optimized registry优先注册兼容的 SRT generic attention、linear、norm、MoE、quant kernels；V2只为
block-causal/full-current/piecewise role layout、diffusion SP、cache hook等缺口补 native kernel。
每个 backend声明来源/version、dtype、shape、mask、TP/SP/CFG/EP、paged-view ABI与 compile
capability，并与 PyTorch reference、no-cache baseline和固定 RNG stream做数值对照。任何不支持的
组合在 readiness或 admission时 fail-fast；不能因为 SRT里存在同名 operator就自动判为兼容。

## 18. 配置草案

```yaml
diffusion:
  role_class: omni_flow.compute_flow.diffusion_v2.role.DiffusionRole
  backend_params:
    model_adapter: package.module.ModelAdapter
    model_path: /path/to/checkpoint
    revision: null
    dtype: bfloat16
    loader:
      load_format: auto
      trust_remote_code: false
      component_allowlist: []
      parallel_workers: 4

    execution_domains:
      - id: denoiser
        backend: sglang_srt       # sglang_srt | native | approved plugin
        backend_version: pinned
        components: [transformer]
        group_plan: main
        kv_access: gp_non_owning_paged_view
      - id: decoder
        backend: native
        components: [vae]
        group_plan: vae
        kv_access: none

    runtime:
      execution_mode: step       # request | step | chunk
      max_running_requests: 8
      max_queue_size: 256
      max_total_tokens: 65536    # 只计本 tick 的 query/extend；stream 只计 current chunk
      max_batch_size: 0          # optional request-count hard-cap
      max_model_batch_rows: 0
      max_attention_work: 0
      max_batched_kv_pages: 0
      max_private_pages_per_request: 0
      max_latent_bytes: 0
      max_cache_bytes: 0
      max_workspace_bytes: 0
      max_output_bytes: 0
      max_inflight_materializations: 2
      batch_wait_ms: 5

    program:
      profile: default
      component_bindings: {}     # INLINE/COLOCATED_EXECUTOR/GRAPH_INPUT/GRAPH_OUTPUT/COMPONENT_PORT

    parallel:
      group_provider: srt_bridge   # srt_bridge | injected | standalone_torch
      process_group_plan: main
      tp_size: 1
      sp_size: 1
      cfg_size: 1
      ep_size: 1

    kv:
      global_parameter_binding: kv_cache
      history_parameter_binding: history_info
      expected_page_size: null     # validation-only；真实值来自已注册 GP layout
      prefix_cache: true
      publish_policy: none         # none | request | session
      history_write_policy: read_only
      chunk_size: null
      window_chunks: null
      sink_chunks: 0

    stream:
      mode: final                # final | preview | chunk | preview_and_chunk
      queue_size: 2
      queue_bytes: 0
      terminal_mailbox: true
      preview_interval_steps: 0
      preview_backpressure: coalesce
      materialize_async: true
      handle_ttl_ms: 30000

    output:
      artifacts: [final]          # final | timesteps | latents | noise_predictions | log_probs | decoded
      trajectory_stride: 1
      max_trajectory_bytes: 0
      materialize_policy: device_handle

    cache_acceleration:
      backend: none              # none | cache_dit | teacache | ...
      feature_dtype: auto
      max_bytes: 0
      max_cached_states: 0
      cache_dit:                 # backend-specific typed schema；未知字段拒绝
        profile: dbcache         # dbcache | taylorseer | scm
        warmup_steps: 1
        front_blocks: []
        back_blocks: []
        threshold: null
        max_continuous_skips: 0
        force_refresh_steps: []
        cross_chunk_state: false

    shared_weights:
      enabled: false             # 必须显式开启
      group: llm_diffusion_backbone
      identity_mode: exact_path  # exact_path | manifest_v1；manifest_v1依赖 MM-W1
      canonical_source_aliases: {} # 仅 manifest_v1且 source tensor等价证明通过时填写
      owner_failure_policy: error  # 当前 MM无接管协议，不允许自动猜测重试

    adapters:
      enabled: false
      allowlist: []
      max_loaded: 0
      max_rank: 0

    quantization:
      weight: null
      activation: null
      kv_dtype: auto
      cache_feature_dtype: auto
      collective: null

    attention:
      backend: reference         # reference | optimized-name
      fallback_policy: error

    offload:
      mode: none                 # none | module | layer
      pinned_cpu_bytes: 0
      gpu_resident_bytes: 0
      resident_layers: []
      prefetch_depth: 0
      overlap: false

    compile:
      mode: eager                # eager | regional | cuda_graph
      fallback_policy: error     # error | eager
      max_capture_bytes: 0
      max_capture_buckets: 0
      single_flight: true
```

兼容 adapter 可读取旧 `llm_backbone_params`、`generate_image` 字段和 flat graph payload，
但内部 config/request 只保留一套规范结构。

## 19. Observability、health 与错误合同

至少记录：

- queue/running/batch fill、batch rows/tokens/pages；
- admission estimate/actual error、padding、attention-work、latent/cache/workspace/output bytes；
- program digest/version、region path、operation kind、cursor iteration 和 per-operation latency；
- execution-domain/backend/version、forward ABI、operator/kernel选择、native fallback/reject原因；
- prepare、queue、每 step、每 chunk、decode、E2E 延迟；
- time-to-first-preview、time-to-first-committed-chunk、stream stall；
- prefix hit/miss、shared/private/COW pages、window eviction；
- Cache-DiT compute/skip/refresh、fallback；
- TP/SP/CFG collective 时间与 failure rank；
- TP/SP/CFG/EP/HSDP/VAE group collective bytes、时间、overlap和 scaling efficiency；
- weight sharing owner/follower/hit/load/wait、physical bytes、storage alias、base epoch、
  adapter-set/quant profile、checksum/MM RPC/producer-fence耗时；
- abort request time、safe-point latency、cleanup/quarantine；
- GPU/host peak、offload H2D stall、compile/graph bucket hit/recompile、output materialization、
  encode/mux/upload和 transport bytes。

health 分为 liveness、readiness、draining；startup load/profile/warmup 任一步失败都不得
进入 ready。优雅 shutdown 停止 admission、abort/drain running requests、释放 output/tmp/cache
state，再释放 worker group和 V2-owned handles。当前 MemoryManager shared storage是服务进程常驻
对象，不由 DiffusionRole shutdown伪造 release。

性能对齐的 workload、外部锚点、默认回归阈值和切换规则见
[ALIGNMENT_REVIEW.md](ALIGNMENT_REVIEW.md)。模型接入不能只报告 E2E：至少同时记录 stage/step、
吞吐、TTFC、峰值显存、batch/admission、collective、cache、output和质量；用户指定的优化只有在
正确性、资源收益和稳定性都通过时才能标记 supported。

模型代码不得吞掉基类 `Exception` 并返回空 tensor/零 tensor；统一由 engine 生成结构化
`error` terminal event。stream 已发 header 后也必须用明确 error/terminal 语义结束。

## 20. 现有文件迁移边界

### 20.1 可直接复制后做 namespace 调整

- `world_mrope.py` 及其纯函数测试；
- `world_model.py` 及其纯 contract 测试。

复制前仍需运行 provenance/依赖检查和 V2 test；复制不代表绕过 review。

### 20.2 只迁移协议语义，不能原样复制

- `tensor_generate.py`：保留 modality-neutral `generate` 目标，但并入统一
  `DiffusionRole`/event/abort，不保留旧 backend 描述和独立 mixin lifecycle；
- `GENERATE_IMAGE_INTERFACE.md`：全部需求进入
  [FEATURE_COVERAGE.md](FEATURE_COVERAGE.md)，旧 flat API 只在兼容边界存在；
- 现有 slot planning tests：迁成 GlobalParameter binding/transaction tests。

### 20.3 必须 clean-room 重写

- `flow_unipc.py`：现文件声明来自外部实现；V2 从公开数学定义重写并做数值验证；
- paged attention/mask kernel；
- Cache-DiT；
- program/compiler/operation runtime；
- diffusion engine、scheduler、batch、stream 和 parallel runtime。

### 20.4 禁止复制

- `_common.py`；
- `sglang_backend.py`；
- `llm_backbone.py`；
- `request_cache.py` 中依赖外部 scheduler hook 的实现；
- example 中继承外部 `PipelineStage` 的 stage 文件。

这些文件的业务行为通过 `DiffusionProgram`、typed operation contract 和 golden tests 迁移，
其 class hierarchy、共享状态和 lifecycle 不迁移。

## 21. 里程碑与切换门槛

### M0：合同、依赖与 provenance gate

- 建立 config/request/event/capability/artifact/program/operation/compiler/adapter/solver、
  `ExecutionDomainSpec`与 `BackboneForwardPlan/PagedKVViewRef`协议；
- 固化 system operation、effect guard 和 program validator 规则；
- forbidden-import AST + transitive import smoke、SRT leaf allowlist/version/provenance review；默认
  native reference E2E在屏蔽 SGLang时仍可运行，SRT integration E2E只导入批准的通用模块；两条
  路径都不加载外部 DiffusionPipeline或 diffusion runtime；
- 将现有 generate-image 文档逐项映射到 coverage matrix；
- 固化五个 example 的 request、mask、latent 和 output golden。
- 固化 Wan2.2/MiniMax-H3 variant manifest、program trace和性能 workload，允许模型实现后置。

### M1：可替换基线

- DiffusionRole + long-lived engine + ContinueBatching；
- program compiler/validator、system guard 注入和 request-local cursor；
- request/operation/step scheduler、extend-token packing、多资源/page admission、request abort；
- `ExecutionDomain` compiler、SRT generic execution backend、稳定 external-forward seam和 native
  correctness backend；复用 SRT TP/EP/MoE/model-layer/operator/loader但不复用其 scheduler/cache；
- 启动期 `ProcessGroupPlan`，绑定已有 SRT TP/EP/MoE handles并创建缺失的 CFG/SP groups；
- GlobalParameter paged KV、external/self prefix、COW、scratch、pre-publish cleanup、commit/
  quarantine；
- correctness paged attention backend；
- Euler/FlowMatch/UniPC；
- SRT/native loader frontend统一进入 `load_model_shared -> MemoryManagerClient` 的 exact-path静态
  shared weights，并完成 CUDA ready fence和 adapter safety gate；强 identity/跨路径 alias依赖 MM-W1；
- TP/SP/CFG 及组合；
- generic SRT EP/MoE bridge correctness，Hunyuan首个 parity；
- Cache-DiT 与 step/chunk stream 组合；
- final/preview/committed chunk output、async materialization correctness、terminal mailbox 和
  bounded backpressure；
- 基础 metrics/health/fault cleanup；
- 五个 example 全部迁移并通过 parity。

每个 adapter 在其现有行为与适用的 M1 子集通过后可独立 shadow/canary/cutover，不受无关
adapter 阻塞；若 reference attention 无法承载该模型真实 shape，则 optimized backend 自动成为
该 adapter 的切换前置。所有全局 M1 和五个 adapter gate 关闭前，不删除旧 backend，也不宣布
V2 runtime GA。新旧实现只做黑盒 A/B，V2 不能 import 旧实现。

### M2：生产性能与生态能力

- 扩展 SRT/native optimized paged/piecewise attention registry、CUDA graph/regional compile；
- LoRA、FP8/INT8、module/layer offload；
- TeaCache/其它 acceleration backend；
- prompt/static cross-attention cache、async prefetch 和 materialization overlap 优化；
- Ring SP、DP/EP/HSDP性能/大规模生产验证、VAE parallel/tiling；
- Wan2.2和 MiniMax-H3按 [MODEL_ONBOARDING.md](MODEL_ONBOARDING.md) 分 variant接入；
- 完整 fault injection、性能指标和多节点 soak。

### M3：扩展规模

- AllGather-KV SP backend、PP和未纳入模型 M2 profile的 FSDP2组合；
- online weight update/sleep；
- frame interpolation、更多 modality/model；
- fused physical LLM/diffusion worker 与跨 scheduler device arbiter。

里程碑表示交付顺序，不改变目标功能合同；明确列入的能力都必须有 capability、配置和
fail-fast 行为。

## 22. 验收原则

最小验收矩阵：

- mode：request、step、semantic chunk；
- program：linear、parallel condition + join、conditional、nested chunk x refinement x step、transaction；
- operation：artifact/effect schema 拒绝、cursor suspend/resume、不同 cursor 的 batch 隔离；
- binding：inline/colocated/external artifact、abort、ownership 和 numerical parity；
- batch：1、max、超限排队、不同 step/shape、partial completion；
- token accounting：self-prefill hit/miss、external prefix、later denoise、semantic chunk、
  N-output/CFG expansion 和 SP/CFG local-token gate；committed history 不重复计入 extend；
- parallel：algorithm DAG fan-out/fan-in、TP、SP、CFG、TP x SP x CFG、BAGEL 三分支；
- KV：external/self prefix hit/miss、partial COW、slot freed、layout/epoch mismatch；
- chunk：chunk 0、history visibility、future isolation、window/sink、clean commit；
- cache：none、Cache-DiT、Cache-DiT x batch x stream x parallel；
- cache commit：final step 被 Cache-DiT skip 时仍强制 canonical full forward，K/V 与
  no-cache baseline 对齐；
- abort：queued、admission、step、commit race、decode、blocked output；
- weight：只加载一次、storage alias、owner failure、base epoch/adapter-set/quant invalidation；
- LoRA：in-flight ordered adapter set 切换/删除不污染其它 request/cache；
- stream：preview coalesce、durable no-drop、data queue 满时 terminal 不死锁、disconnect、
  handle ACK/TTL、exactly-one terminal；
- distributed repack：TP x SP x CFG partial completion 后 BatchPlan、Cache-DiT decision mask 和
  event leader 全 rank 一致；
- failure：rank OOM/exception、completion-unknown quarantine、restart；
- determinism：同 topology/kernel/config 下 batch 重排和 peer abort 不改变 RNG sample identity；
  跨 topology/kernel 以明确数值容差比较，不承诺 bitwise 相等；
- examples：HunyuanImage3、BAGEL、Lance image/video、Cosmos3、SmolVLA。

数值正确性先由 PyTorch correctness backend 建立，再优化 kernel；任何优化都必须与
correctness backend、单请求非 cache baseline 和固定 seed golden 对比。
