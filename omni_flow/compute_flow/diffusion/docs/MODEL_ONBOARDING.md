# Wan2.2 与 MiniMax-H3 接入设计

状态：需求预留与实现前设计，不表示模型已经接入

本文件把两个后续模型需求映射到 V2 通用合同。模型 adapter 只声明 component、program、
capability 和数值算法；request lifecycle、batch、abort、GlobalParameter transaction、stream和
resource admission 仍由 core 注入。

用户输入中的“minmax h3 zh”在当前审计仓库里对应 `MiniMaxAI/MiniMax-H3`；没有发现独立的
`H3-ZH` runtime/model ID。若 `ZH` 是后续中文 checkpoint、prompt template或部署 profile，使用
同一个 adapter family 加新的 pinned `ModelVariantManifest`，不能仅凭名字让不同权重共享 cache或
storage。

## 1. 通用接入原则

两个模型都验证了删除内部 `PipelineStage` 的合理性：它们需要的是嵌套 program 和 component
placement，不是可持有 request 状态的共享 stage 对象。

每个 adapter 必须提供：

- `ModelVariantManifest`：checkpoint/revision/digest、task variants、component graph、dtype/quant；
- `DiffusionCapabilities`：program modes、batch、parallel、attention、cache、output、abort safe point；
- `ExecutionDomainSpec`：逐 component 声明 executor/backend、placement、process group、batch policy、
  precision/quant、compile、offload/residency 和 resource profile；不能用一个全局 `tp_size` 或
  execution profile 代替；
- immutable `DiffusionProgram`：structured route/loop/fork/join/transaction；
- `ModuleTransformPlan`：load/share/shard/quant/cache instrumentation/compile/offload 顺序；
- `AdmissionEstimator`：extend tokens、physical rows、KV pages、latent/cache/workspace/output bytes；
- golden corpus：request normalization、packed/layout/mask、schedule/solver、fixed-seed latent和输出；
- performance profiles：硬件、并行组、attention、cache/quant/offload和验收阈值。

## 2. Wan2.2

### 2.1 必须覆盖的 variant

| variant | 任务 | 关键结构 | 目标阶段 |
|---|---|---|---|
| A14B T2V | text-to-video | high-noise DiT + low-noise `transformer_2` | 首个 Wan 垂直切片 |
| A14B I2V | image-to-video | 双 DiT + vision/VAE condition | 首个 Wan 垂直切片 |
| TI2V-5B | text/image-to-video | 单 DiT、高压缩 VAE | Wan 基线后 |
| S2V-14B | reference image + speech-to-video | 单 DiT、audio encoder、外层多 clip AR；pose 需独立 capability | semantic stream 切片 |
| VACE/edit | video control/edit | control latent、VACE blocks/skip feature | typed control 切片 |
| DMD/distilled | 少步 T2V/I2V | distilled schedule/LoRA、可无 classical CFG | acceleration profile |

不能把 A14B 的“双 transformer”称为 token-routing MoE/EP。它是 timestep boundary 上的
component switch；`transformer` 与 `transformer_2` 有独立 weight/cache/LoRA/quant identity。

### 2.2 Component graph

按 variant 选择以下 logical components：

- tokenizer + UMT5 text encoder；
- I2V/VACE 的 image processor、vision encoder和 video VAE encode；
- high-noise Wan DiT；
- A14B low-noise Wan DiT；
- S2V audio feature/audio encoder；
- video VAE decoder；
- UniPC 或 FlowMatch Euler，以及 distilled scheduler/profile；
- optional postprocess、video encoder和 mux。

component 可 inline、同 worker colocated或作为外部 Role 输入，但 artifact ABI 和结果必须一致。
text/vision/audio encode、DiT和VAE可使用不同 process group；不能用一个全局 `tp_size` 推断所有
component 的布局。

### 2.3 A14B program

逻辑 program：

```text
Validate/Normalize
  -> Parallel(TextEncode, optional VisionEncode, optional VAEEncodeCondition)
  -> JoinConditionBundle
  -> InitLatent + InitSchedule
  -> LoopSteps:
       SelectByTimestepBoundary(high_noise_dit | low_noise_dit)
       -> optional BranchExpand(cond, uncond)
       -> DenoiserForward
       -> GuidanceCombine(per-phase guidance)
       -> SolverStep
       -> optional PreviewEmit
  -> VAEDecode
  -> VideoPostprocess/Encode
  -> FinalEmit
```

硬合同：

- boundary 来自 model/request的规范参数，编译后只改变 component route，不改变 collective顺序；
- high/low 两段可使用不同 guidance scale、LoRA、quant和 cache profile；
- 同一 batch invocation只能包含 active component、shape、timestep region和 collective signature
  兼容的 rows；
- boundary 前后切换不得复用另一 DiT 的 Cache-DiT/TeaCache state；
- classical CFG、distilled guidance和 GS=1 是三种显式 branch policy，不能从 scale 猜模型类型；
- img2img/condition anchor 每步重注入时必须是 typed `ConditionReinject` effect。

### 2.4 S2V semantic stream program

S2V 的外层是 clip/chunk loop，carry 是 decoded tail motion frames、由其派生的下一 clip
motion condition和音频 cursor，不是天然的 attention page KV：

```text
EncodeText + EncodeReferenceImage + EncodeAudio
  -> LoopChunks:
       SliceAudio
       -> optional SliceAndEncodePose
       -> BuildCurrentClipCondition(previous motion carry)
       -> InitClipLatent
       -> LoopSteps(DiT -> CFG -> Solver -> Reinject)
       -> DecodeCommittedClip
       -> CommitCarry(tail decoded motion frames, audio/clip cursor)
       -> EmitChunk
  -> Mux/FinalEmit
```

S2V 的规范跨 clip carry 是末尾一段 **decoded pixel-space motion frames** 加 audio/clip cursor；
下一 clip 的 motion latent 由这些帧重新 VAE encode，是 request-local derived artifact，不应同时把
pixel frames 和派生 latent 当成两份 authoritative durable state。`CommitCarry` 使用 request/session
transaction 和 content generation；只有模型未来明确输出兼容的 causal KV 时才绑定 GP pages。
不能为了统一 stream 而伪造 KV prefix。chunk emit 必须处理重叠帧、首 clip 的 drop-motion 规则、
时间戳、音频同步、最后一段 trim和 abort后已 durable clip 的保留策略。

当前审计到的 vLLM-Omni S2V 路径虽然接受 `pose_video`，实际仍用全零 pose condition，读取和编码
pose 的路径尚未实现。V2 不能继承这种静默忽略：在 `PoseDecode/Encode/SlicePose`、shape/time
alignment 和 golden 完成前，manifest 必须声明 `pose_video=UNSUPPORTED` 并在 admission 前拒绝；
完成后 pose cursor 与 audio cursor 一样进入每个 chunk 的 typed condition 和资源预算。

### 2.5 Batch 与 admission

Wan adapter 的 current token estimator 至少纳入：

- `physical_rows = requests × outputs × CFG branches/waves`；
- DiT patch tokens由当前 latent的 `F/H/W` 和 patch geometry计算；
- joint/cross text tokens和 padding；
- SP 本 rank实际 extend rows，不能把 global tokens在每 rank重复计费；
- 双 DiT 每一步只计算 active component，不因模型有两份权重把 token数乘二；
- VAE condition、audio和control encode的独立 operation budget；
- latent、control、Cache-DiT/TeaCache feature、attention workspace、VAE tile和 encoded output bytes。

`max_total_tokens` 只约束本 tick实际执行的 query/extend；大视频仍必须同时通过
`max_workspace_bytes`、`max_latent_bytes`、`max_attention_work` 和 output/decoder admission。

### 2.6 Parallel 与性能能力

需要正式建账：

- DiT TP；
- Ulysses SP、Ring SP及模型/backend允许的 hybrid；
- CFG serial/parallel/waves；
- A14B 主路径的 transformer pipeline parallel；
- HSDP/FSDP2 weight sharding；
- VAE tiling/slicing/patch parallel；
- component/model/layerwise offload及 H2D overlap；
- dense FlashAttention/SDPA/Sage和已验证 sparse attention profile；
- regional compile，未来可选 step bucket CUDA graph；
- BF16 baseline、FP8/INT8/MXFP8/MXFP4/AutoRound等 checkpoint profile；
- high/low DiT 独立 LoRA和 distilled profile；
- Cache-DiT、TeaCache及它们对 CFG/dual-DiT/parallel 的模型矩阵。

首个性能对照采用 `ALIGNMENT_REVIEW.md` 中 Wan2.2 H100和 Ring-SP case。除 E2E/HBM 外，必须
分解 text/vision/VAE encode、每段 DiT step、boundary switch、collective、VAE decode、encode/mux。

### 2.7 权重与 KV

- 每个 component 都通过 OmniFlow `load_model` 接入 MemoryManager共享权重；
- high/low DiT使用不同 canonical component source，禁止仅因 FQN相同而 alias；
- 同 checkpoint 的副本/Role可共享兼容 shard；不同 quant、TP/EP shard或 postprocess profile不共享；
- Wan不是 LLM-backed就不强求与 LLM共享；只有明确重叠的 encoder/backbone参数才声明 alias；
- 普通 full-attention Wan不因 V2支持 page KV而强制生成 attention prefix；S2V carry也按模型语义
  选择 artifact/cache类型。

### 2.8 Wan 验收

- high/low boundary两侧固定 seed noise prediction和最终 latent parity；
- UniPC 与 FlowMatch Euler 的 request-local scheduler state、boundary 两侧 timestep/sigma parity；
- 两段 guidance、CFG branch、LoRA和 cache state不串；
- T2V/I2V/TI2V/S2V/VACE request contract和非法组合拒绝；
- request/step batch重排、partial completion、peer abort保持单请求结果；
- TP/SP/CFG与单卡容差对齐，collective signature全 rank一致；
- Cache-DiT/TeaCache分别与 no-cache做质量和 canonical final行为对照；
- S2V chunk overlap、pixel-frame carry -> motion-latent re-encode、timestamp/audio sync、resume/abort和
  长 session无泄漏；pose 未实现时显式拒绝，实现后验证逐 clip pose 对齐；
- VAE tile/parallel与普通 encode/decode的帧级 parity；
- shared owner/follower只保留一份兼容 physical shard。

## 3. MiniMax-H3

### 3.1 Task 与 partition

MiniMax-H3 是 CFG-distilled joint video/audio diffusion model：

| partition | 任务 | 输入条件 |
|---|---|---|
| FL2VA | T2VA | text |
| FL2VA | FL2VA | text + first/last-frame image条件 |
| Ref2VA | Ref2VA | image、audio、单/多 video reference |

FL2VA 和 Ref2VA 是独立 DiT partition。部署可以只加载一个、同时驻留，或由 resource profile在
请求之间切换；route必须在 admission前确定，不能在 denoise中临时替换共享 module。

当前审计实现的规范限制为：FL2VA 最多 first/last 两张图；Ref2VA 最多 9 张图、3 个视频、3 段
独立音频且总 reference 不超过 12，音频必须同时有 visual reference。图片/视频/音频各自还有格式、
bytes、时长、画布和宽高比限制。V2不把这些数字硬编码进 core，而由版本固定的
`ModelVariantManifest.input_limits` 声明，并在昂贵 decode/encode前拒绝超限输入。

### 3.2 Component graph

- shared tokenizer/processor；
- Qwen3-VL multimodal encoder的模型指定层范围；
- FL2VA DiT；
- Ref2VA DiT；
- video VAE encode/decode；
- audio VAE encode/decode；
- packed text/video/audio layout和 position/RoPE compiler；
- video/audio各自 sigma schedule与两路 Euler-eta0 update；
- video encoder、audio encoder和 synchronized container mux。

encoder、DiT、video VAE、audio VAE都是独立 `ComponentRef`，各自绑定
`ExecutionDomainSpec`。可以把 encoder拆成外部 Role并与下一请求 denoise overlap，但 media
handle必须跨 binding保持 lease；不能把临时本地路径当 durable artifact传输。

### 3.3 H3 program

```text
Validate/RouteByTask
  -> DecodeAndNormalizeReferences
  -> Parallel(QwenMultimodalEncode, VideoVAEConditionEncode,
              AudioVAEConditionEncode)
  -> BuildPackedMultimodalLayout
  -> InitVideoAndAudioLatents
  -> InitDualSigmaSchedule
  -> LoopSteps:
       BuildPerRowTimestepsAndAnchorMasks
       -> JointDiTForward(active partition, one distilled branch)
       -> Fork(VideoSolverStep, AudioSolverStep)
       -> ReinjectFixedVideoAndAudioAnchors
       -> JoinJointState
       -> optional Preview/QualityControl
  -> DecodeVideoAndAudio(serial reference; optional parallel lowering)
  -> SynchronizeAndMux
  -> FinalEmit
```

硬合同：

- H3 是 distilled single branch；不得因 runtime默认 CFG自动扩成 cond/uncond两行；
- 当前 H3 program 是整段 packed joint attention，manifest 必须声明 `semantic_chunk=false`；preview
  或多 output 事件不等于可 durable commit/resume 的 semantic chunk，不能发布 chunk KV/history；
- 当前 H3 lowering支持逐 step execution、safe-point abort和 identical-layout continuous batch；
  variable-layout/distributed batch仍保持关闭，这不改变 `semantic_chunk=false`；
- packed sequence保留 document boundary、token tags、video/audio positions、padding和 varlen metadata；
- video/audio有独立 sigma/timestep，但每 step是一次 joint DiT invocation和一致 program cursor；
- reference rows和 target rows使用显式 update mask，每次 solver后固定 anchor必须恢复；
- Video/Audio solver的 RNG、FP32 accumulation和输出 dtype分别声明；
- video/audio VAE 串行和并行 lowering 必须数值等价；双 decoder 并行只是 placement/performance
  优化，不是 H3 correctness 语义，terminal 都必须等 mux artifact ready或返回带 fence的 durable handle；
- FL2VA/Ref2VA **DiT** 的 cache、compile、quant和 weight identity完全隔离；tokenizer/processor、
  Qwen encoder、video/audio VAE 等共享 component 只有在 canonical source/layout/dtype/profile manifest
  证明等价后才可 alias，不能因 partition 不同而重复加载，也不能按近似 FQN 猜共享。

### 3.4 Batch 与 admission

`max_total_tokens` 对 H3 统计本 tick每个真实 packed document 的 current query rows，包括 text、
target video、target audio和需要参与 joint forward的 reference rows；alignment padding按 kernel真正
执行量计费。H3本地 lowering已允许多个 compatible generation request按 step合批，但一个 request
仍可有多个 outputs；逻辑 request cap不能误用 `max_model_batch_rows`，否则会错误拒绝同一 request
的 output rows。当前只对 exact-layout bucket完成了以下证明：

- 多请求 `cu_seqlens`/document boundary不会发生跨请求 attention；
- variable reference长度可 pack/split且输出行稳定映射回 `BatchRowKey`；
- video/audio sigma、anchor mask、quality/cache decision均为 per-row/request state；
- TP/SP collective metadata在 compact/partial completion后全 rank一致；
- VAE/audio decode和mux不会把不同 request混合。

variable-layout证明完成后也应按 packed extend token而非 request数装箱。reference较多时，encoder tokens、DiT packed
tokens、condition latent bytes和output bytes都需单独 admission，不能只看生成帧数。

### 3.5 Parallel、cache 与性能 profile

需要覆盖：

- Qwen encoder TP；
- DiT TP和 Ulysses SP；Ring/hybrid只在 H3 layout/backend验证通过时开启；
- HSDP/FSDP2或其它 weight shard profile；
- video VAE tile/patch parallel，audio VAE独立 placement；
- DLO/CPU/layerwise offload和 pinned host/H2D budget；
- dense SDPA/FlashAttention/cuDNN/TRT-LLM等 packed-varlen backend；
- regional compile；
- DiT 与 Qwen3-VL text decoder 的 eligible linear FP8；Qwen vision tower、embedding、norm、RoPE、
  双 VAE，以及模型指定的 FP32 patch/timestep/output projection 保持原精度；
- Cache-DiT request quality profile；
- TeaCache只在已校准 partition开启，首期与 Cache-DiT互斥且 Ref2VA fail-fast。

本轮参考 profile是 H100x4、1344x768、209 frames、8 steps：USP4+HSDP4、encoder TP4、VAE
PP4 tile。T2VA、FL2VA、Ref2VA和 DLO分别建基线，单/多 reference必须拆开。指标至少包括
reference decode、encoder、pack、joint denoise、video/audio decode、mux、host transfer和各组件峰值。

### 3.6 H3 共享权重

H3 的 Qwen encoder可能与 LLM有语义重叠，但不能按类名或近似 FQN猜 storage alias：

1. LLM和 H3 adapter都通过同一 `load_model_shared`/MemoryManager registry；
2. adapter提供 canonical source alias，包含 checkpoint digest、source tensor key、截取层范围、
   dtype/quant、TP shard、postprocess/tie/pack transform；
3. loader证明目标 Parameter是源 tensor的等价只读 view后才使用同一 share name；
4. 任一字段不同就分别加载，不能为了省显存做转换后伪共享；
5. FL2VA/Ref2VA DiT、video VAE和audio VAE按各自 component identity共享副本，不和 encoder混名。

当前 MemoryManager name规则还不能安全表达上述跨路径 alias，因此 H3-LLM共享依赖 Platform
`SharedWeightManifest`任务；H3自身多 Role/replica的同路径共享可先使用现有接口。

### 3.7 H3 验收

- T2VA/FL2VA/Ref2VA和多 reference route、input limit、error contract；
- packed layout/document isolation、position/RoPE、padding、SP shard/gather golden；
- video/audio双 schedule、fixed anchor重注入和固定 seed latent parity；
- distilled single branch不被 CFG runtime扩行；
- `semantic_chunk=false`，不得因开启 async output/preview而发出 `chunk_committed` 或可 resume history；
- task partition切换不污染 cache/compile/weight state；
- Cache-DiT quality profile与 no-cache对照；TeaCache只在声明 partition启用；
- TP/SP/HSDP/VAE parallel与单卡/参考容差对齐；
- DLO显存收益、H2D stall和 eager/compile互斥符合 manifest；
- 双 VAE serial reference 与 parallel optimization 数值等价；输出时长、FPS、采样率、声道、
  A/V sync和 container可播放；
- request abort、reference decode失败、rank failure和 mux失败均 exactly-one terminal且无资源泄漏；
- identical-layout并发请求按 current-token/row/wait预算合批；不兼容 layout排队且不得跨 document attention。

## 4. 对 V2 通用设计新增的约束

这两个模型使以下 operation/control节点成为正式需求：

- `RouteByTask`：H3 partition、Wan task variant；
- `SelectByTimestepBoundary`：Wan dual-DiT；
- `LoopSteps` 和嵌套 `LoopChunks`：Wan S2V；
- `Parallel/JoinModalities`：H3 encoder和双 VAE；
- `BuildPackedLayout`：H3 document-safe multimodal rows；
- `ConditionReinject`：I2V/VACE/H3 fixed anchors；
- `ComponentResidencyScope`：dual-DiT、partition和 offload profile；
- `CommitCarry`：S2V latent/frame/audio cursor，不强制等价成 KV；
- `SynchronizeAndMux`：video/audio durable output；
- `QualityProfileSelect`：H3 lossless/high及模型限定 cache backend。

这些都是 typed operations/structured regions，不是任意 Python stage callback。新 operation必须声明
artifact、effect、batch、parallel、cache、abort、RNG、resource、compile和output合同。
