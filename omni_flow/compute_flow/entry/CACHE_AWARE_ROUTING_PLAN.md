# Cache-aware 调度设计与实现参考

状态：已落地（原 2026-10-02 第一版设计已实现于 `entry/cache_route.py`、`control_flow/src/discovery/{policy,registry}.rs` 的 `requests_kv_cache_aware` 路由策略及各 EPD example 图）。下文的架构约束与权衡作为背景参考保留。

目标：按部署约定，在 Redis 位于 entry 所在主机时绕过新增策略，在 Redis 远端时，利用请求及历史对应的 KV 内容页分布选择执行副本。复用现有图、服务发现、MM 元数据和内容页算法，不新增一套缓存权威。

## 0. 本次复审结论与实施前置条件

保留统一的四个 graph 接口：`entry.parse_request → encoder.prepare_and_submit_encoding → entry.finalize_request_and_route → encoder.await_encoding_result`。媒体重处理在 encoder 进行，entry 使用返回的精确布局完成匹配。首版按以下修正实施，后文已同步更新：

| 复审发现 | 调整及验收前置条件 |
|---|---|
| 视觉已有 prepare/device/publish pipeline，音频已有 prepare executor；额外创建任务队列可能绕过 batching、缓存和设备事件 | 在现有执行 pipeline 上增加任务登记、阶段完成通知及结果保留；await 不进入设备 batch，也不能占用设备线程等待自己 |
| prepare 返回会结束一个 graph 接口，但后台任务仍使用输入及 MM 资源 | 发布 receipt 前取得请求资源 hold；取消/停机等待真实 CPU/GPU 工作完成，结果交接后再释放 |
| unknown 布局返回后再绕回 entry 会增加图分支并可能循环等待 | 首版成功 receipt 必须 exact；依赖 forward 的模型在第一次调用内部等待编码结果，再返回 exact receipt，第二次领取已就绪结果 |
| 相同 Role 的 session 路由默认跨 interface 共用；仅在 generate 前评分可能太晚 | 选路闸门置于目标 Role 首次路由/预加载/发送前，包括 merge_input 等前置接口；生成输入与控制帧使用同一分配结果 |
| 描述符的 token 数不一定等于纯视觉/音频 embedding 行数 | 分别定义 layout_token_count、embedding_row_count 和 embedding_positions，覆盖文本 wrapper、时间戳及模型特殊 token |
| 新任务路径可能先重跑 prepare 再查现有 embedding 缓存 | cache-hit-first，复用已验证 descriptor 和结果；请求位置绑定与跨请求内容缓存分离 |
| 旧文档混合了 entry 轻量推导、两阶段调用和 unknown 回环 | 首版统一 encoder 两阶段；entry 轻量推导仅保留为后续成本研究，首版无新增媒体 inspect 入口 |

这是代码与契约复审，不是性能验证；不得据此承诺两阶段一定降低 TTFT。先证明 graph 分配、生命周期和布局正确，再比较一阶段基线与两阶段的实际成本。

## 1. 范围与设计约束

- parse_request 保持在 entry 内执行，默认 `entry.preprocess.processes: 0`；本方案不调整解析进程数。
- 本地 Redis 绕过 cache-aware 查询与评分，保留现有负载均衡、session 亲和、保序和生命周期。
- 远端 Redis 启用策略；实际候选来自服务发现，只有一个候选时直接选择。
- 输入组装、encoder forward、history 写入、KV 获取/分配和生成继续由原执行路径负责。
- 路由匹配是只读提示，不是 Ready 证明、读租约、DMA 完成证明或资源分配。
- 必需 history 的缺失不能按可重算 KV 的方式静默忽略。
- 同一请求中的多 history/KV 按图中物理资源绑定分别处理，不合并不同模型的序列。
- 第一版以序列/page 身份正确为前提，先建立可验证的链路，再调整评分权重。

## 2. 当前实现与可复用部分

### 2.1 请求与实际序列之间的差异

[entry parser](graph_native/src/lib.rs) 输出模板 token、模态源位置、占位 token 和模态 hash seed。`modality_source_length` 是模板中的占位段长度，不保证等于 encoder 输出 token 数。

输入组装（`omni_flow/compute_flow/llm/request_preparation.py` 及原生 `entry/graph_native`）根据实际 embedding 长度替换占位段，并生成两条对齐序列：

- `input_ids`：文本 token 和模态占位 token；
- `hash_ids`：文本位置使用 token 身份，模态位置使用内容 seed 与位置盐。

模型的 `_finalize_join_sequence`、混合模态 wrapper、BOS 追加处理和原子模态范围也可能影响匹配输入。调度侧必须与真实组装共用这些布局规则，不能只提前计算一个总长度。

### 2.2 内容页算法

V2 `ContentPageChain / derive_page_ids`（`omni_flow/data_flow/src/global_param/sequence/` 及 `omni_flow/data_flow/client/sequence/identity.py`）从 canonical `hash_ids` 派生链式 content page IDs。算法及 native Python 入口直接复用。

完整 token 序列不足以独立区分不同媒体：相同占位 token 对不同内容可以完全相同。因此应同时构造 `input_ids` 和 `hash_ids`，用后者派生 KV 内容页身份，并保留资源 namespace、revision、schema、layout、rank 等绑定信息。

### 2.3 多资源绑定

[Qwen3-Omni graph](../../examples/qwen3_omni/graph.py) 已分别声明 Thinker、Talker 的 history/KV，session ID 保持一致，物理资源名隔离不同布局。

[图解析](../../control_flow/graph/graph_parser.py) 已能分析可达全局资源与消费者分组，但仍需补充面向每个生成节点的序列绑定。可达资源集合本身不能表达“哪条输入序列对应哪对 history/KV”。

现有 [Role 绑定解析](../../control_flow/roles/role.py) 不允许同一 Role 绑定两个相同 `equivalent` 的物理资源。第一版首先统一处理跨 Role、跨节点的多个绑定；同一节点多对 history/KV 需要新增显式配对契约，不能根据名称排序配对。

## 3. 本地 Dynamo 参考

参考本地源码：

- [TokensWithHashes 与多模态 block hash](../../../dynamo-main/lib/kv-router/src/protocols.rs)：内容身份参与 block hash，block/sequence hash 延迟计算并缓存；
- [副本选择](../../../dynamo-main/lib/kv-router/src/scheduling/selector.rs)：连续缓存命中与 worker 运行负载共同参与评分；
- [运行中的序列负载](../../../dynamo-main/lib/llm/src/kv_router/sequence.rs)：按 worker/DP slot 维护运行负载。

借鉴职责分离：请求身份构造、缓存索引查询、负载评分、执行资源获取相互独立。保留 OmniFlow 的内容页算法和 MM 权威，不直接采用 Dynamo 的 hash 编码或额外部署其目录服务。

## 4. 共享布局模块：不构建模型，不加载权重

建议新增轻量包 `omni_flow/compute_flow/request_layout/`，由 entry、encoder 和输入组装共同引用。该包的 `__init__` 不导入 encoder role、EncoderHookBase、模型实现或推理 backend。

不将共享函数直接放到现有 encoder hook 模块中。当前部分 hook 的构造同时初始化 processor、模型与权重；即使只调用静态 helper，导入父包或模型模块也可能带来启动副作用。

### 4.1 拟议数据契约

```text
ProcessorSpec
  model/config revision
  patch/merge 或音频下采样参数
  resize、裁剪、视频采样、重采样等有效选项
  preprocessing signature / layout scheme version

MediaDescriptor
  modality / immutable content identity
  source_offset / source_length
  layout_token_count / input_ids / hash_ids
  embedding_row_count / embedding_positions / auxiliary layout
  grid、有效音频长度、采样时间等必要布局信息
  exact / unknown_reason
  可选 PreparedMediaRef

SequenceLayout
  input_ids / hash_ids
  modality_ranges / atomic_groups
  total_length / exact_prefix_length
  layout scheme version
```

`PreparedMediaRef` 引用通过现有 Data Flow 发布或绑定的可复用准备结果及其生命周期，不能只是 entry 的 Python 对象指针；encoder 产生的 GPU 数据可以保留在执行侧，不要求复制回 entry。它与内容身份、有效 processor 配置对应，避免 encoder 再次下载、解码和预处理。

### 4.2 拟议接口

```python
describe_prepared_media(prepared_metadata, processor_spec) -> MediaDescriptor
build_sequence_layout(template_ids, descriptors, model_spec) -> SequenceLayout
```

以上为共享纯函数，describe_prepared_media 由 encoder 调用，entry 消费其返回结果。共享函数允许读取配置文件中的模型结构参数，禁止构建模型结构、创建 EncoderHook 或加载权重。长度计算函数接收整数、列表等元数据；processor 初始化必须独立于模型初始化。

| 能力 | 共享 CPU 模块 | encoder 执行侧 |
|---|---|---|
| 媒体身份及预处理签名 | 是 | 复用并校验 |
| 图像 grid、patch/merge 长度 | 是 | 复用并校验 |
| 视频采样后帧/grid/时间信息 | 是 | 复用并校验 |
| 音频有效特征长度及纯下采样公式 | 是 | 复用并校验 |
| token/hash 对齐及 wrapper 布局 | 是 | 输入组装共用 |
| 模型实例、权重、CUDA/TP 初始化 | 禁止 | 是 |
| embedding/deepstack/learned feature forward | 禁止 | 是 |

Qwen 的视觉长度可复用 [merged_token_lengths](../../examples/qwen3_vl/role_impl/vision_encoder.py) 和 [Omni 编码器](../../examples/qwen3_omni/role_impl/encoders.py) 中的纯数学逻辑，但 grid 必须遵循实际 resize 和采样规则。音频使用有效 mask 长度，不使用 batch padding 后的长度。

如果精确长度必须依赖 learned forward，encoder 内部可以保持 `exact=False`，但第一阶段成功返回前必须等待输出并完成精确布局。无法构造精确布局的 adapter 明确不支持新路径，不以估计长度生成 receipt；详见 4.7。

### 4.3 成本分析与统一 encoder 执行边界

第一版统一由 encoder 准备多模态输入并返回精确长度和占位布局，具体采用 4.7 的两阶段调用。下表保留轻量计算的成本分析，作为共享函数提取与后续优化参考，不作为第一版逐模态选择执行位置的策略。媒体解码、抽帧、重采样、完整 feature processor 等重处理默认在 encoder 执行一次。依赖 GPU 或模型 forward 的处理只在 encoder 执行。共享函数与执行位置是独立问题：共享纯逻辑，不要求将全部媒体处理迁入 entry。

以下是代码路径分析，不是延迟实测结果：

| 模态/步骤 | entry 轻量候选 | 重处理及默认位置 |
|---|---|---|
| 图像 | 固定内容版本的宽高、有效 resize/crop 规则、patch/merge grid 与长度公式 | 完整像素解码、resize/归一化、内容自适应切图在 encoder；必须解码才能确认尺寸/布局时也走 encoder |
| 视频 | 可靠总帧数/fps/尺寸下的采样索引、resize、temporal padding/grid/长度公式 | 下载、实际抽帧、逐帧处理在 encoder；帧数或时间线不可靠时不能用容器估计值构造精确布局 |
| 音频 | 已确定目标采样点数、有效 feature 长度后的纯长度公式 | 解码、重采样、特征提取在 encoder；时长不能替代精确采样点数和有效 mask |
| 占位 hash | 已知可信内容身份、有效配置和长度后，共用 seed/位置盐规则生成 | 如果内容身份需扫描全部媒体字节，在媒体发布或 encoder 处理时计算一次并携带；不在 entry 重复下载/扫描 |

当前 Qwen 视觉长度是 grid 的整数乘积除以空间 merge 因子；ASR 音频输出长度也是纯整数公式。这些公式不需要模型或 GPU。真正需要评估的是取得精确 grid/有效音频长度的前置工作，以及展开整个 token/hash 序列的 CPU/内存成本，不能把公式便宜等同于整个 inspect 路径便宜。

当前 [视频 helper](../encoder/vision_encoder/video_io.py) 在 CPU 解码后调用本地 [Qwen preprocess_video](../../../sglang/python/sglang/srt/multimodal/processors/qwen_vl.py) 进行采样、resize，再执行 HF processor。SGLang processor 顶层导入多个模型实现和调度模块，且 helper 包的父包导入 encoder hook/role；`preprocess_video` 还调用 `pin_memory()`。这些不是 entry 的轻量默认路径，应先提取纯采样/尺寸公式。Omni 现有默认 `video_fps=2`、`video_max_frames=20` 和请求/payload 覆盖规则保持一致，不改变输入语义。

当前 [Omni 音频 prepare](../../examples/qwen3_omni/role_impl/encoders.py) 执行 `load_audio` 和 feature extractor，实际长度来自 feature mask；[ASR](../../examples/qwen3_asr/role_impl/audio_encoder.py) 也基于有效特征长度计算输出长度。因此第一版不为计算 token 数而在 entry 再跑一遍完整音频 processor。只有纯元数据公式能够准确复现解码、重采样、窗口和边界规则，并通过对照验证后，才加入 entry 的轻量路径。

#### 调用及返回契约

首版公开调用统一由 encoder 准备并提供布局：

```text
encoder.prepare_and_submit_encoding(request_id, media_ref, processor_spec, source_span)
  -> task_id + MediaDescriptor + PreparedMediaRef + 可选 sampled_frames_ref

encoder.await_encoding_result(task_id)
  -> embedding_ref + auxiliary_refs + 最终布局校验信息
```

entry 不新增媒体 inspect 入口。通过 encoder 处理时，通过既有 Compute Flow 节点调用、发现和 Data Flow 传输机制调度 encoder，不直接导入 EncoderHook，不绕过图的执行和取消生命周期。第一版将既有 encoder 节点的一次执行拆成 prepare 返回与结果领取两个阶段；prepare 之后自动将后续编码入队，领取操作不重新触发编码。禁止保留旧完整编码调用再额外调用新 prepare 接口，造成重复执行。

encoder 返回实际 token 数、模态占位身份/布局信息、grid、时间信息，以及可复用 prepared 结果的引用。视频按需要返回抽帧图片集合的引用，包含实际帧索引、源 fps/时间戳及采样配置；音频返回已生成的有效 feature/mask 引用，图像返回对应 prepared pixels/grid 引用。大数组保留在 Data Flow，不作为 RPC 内联对象全部复制到 entry；entry 可以按需读取抽帧图片，调度本身仅消费小描述符。encoder 保留后续 forward 所需的本地/设备数据，禁止为返回描述符强制将 GPU prepared 数据拷回 CPU。引用带内容版本、配置签名、owner、可用性及生命周期，取消、重试、关闭都需释放或去重。

entry 得到 descriptor 后共用布局函数构造 input/hash/page IDs；encoder 和输入组装使用同一 descriptor 或同一纯函数校验。重路径等待 encoder 返回期间可以并行读取独立 history；LLM 副本选择发生在精确布局确定后。调用 encoder 自身按已有策略路由，不能依赖尚未计算出的 LLM cache-aware 结果造成循环依赖。

占位 hash 的两层成本分别记录：取得媒体内容身份可能涉及 O(媒体字节数) 扫描；从已有 seed 展开 canonical hash rows 是 O(输出 token 数)，无需 GPU，但大序列仍有内存和页链派生开销。保持现有 scheme，不能单方面将内容 hash 改成帧 hash 或省略位置盐。若 seed 已由可信媒体发布层提供，则复用其身份，不重新处理媒体。

实时视频只对已到达帧形成描述符，保持时间线和既有采样，不等待整段流或预测未来帧；Omni 同源音视频对齐信息随返回结果保留。已在执行的副本不随每帧返回而重选。

#### 成本测量与选择标准

先分项测量读取元信息、内容身份获取、长度/grid 计算、hash 展开、下载、解码/抽帧、processor、排队/RPC、结果发布和传输成本。覆盖图像尺寸/格式、短长视频与变帧率、音频时长/采样率及并发，记录冷/热路径 p50/p95、entry CPU/峰值内存、GPU 初始化与传输字节。

对照三个路径：entry 只算元数据、entry 重复完整准备、encoder 一次准备并返回。后续只有精确性通过且 entry 重算的 CPU/IO 和端到端延迟符合部署预算时，才单独评估轻量 shortcut；不预设未经实测的毫秒阈值。涉及 GPU、模型加载或随媒体时长显著增长的完整准备默认留在 encoder。encoder 返回也有排队和传输成本，不能仅比较本地函数耗时。

验收包括预测与实际 token/hash/page IDs 一致、轻路径无模型/权重/GPU 初始化、重路径仅准备一次、抽帧图片与时间元数据正确、prepared 数据没有无必要跨主机传输或设备回拷。所有尚未证明精确的元数据路径在 encoder 等待实际结果；仍不能证明精确时按 adapter 不支持处理，不使用估计值匹配完整页链。

### 4.4 hash 身份与兼容性

共享 hash 构造需要与实际组装、[aligned_sequence](../encoder/aligned_sequence.py) 完全一致。当前普通 parser 使用 `hash_to_int(str(payload))`，encoder 输出缓存则已有媒体内容身份归一化，两者不能假设天然等价。

第一步提取并保持当前 canonical hash 构造不变。后续统一媒体身份时，应同时纳入不可变内容、有效预处理选项和版本；随机媒体 URI 不应破坏相同内容的识别，改变采样/resize 的请求也不能误复用。

身份规则、hash 宽度或存储 schema 变化必须有独立版本迁移和旧缓存隔离。禁止仅修改调度侧 hash 或只升级一个 encoder 的身份规则。

### 4.5 无权重依赖的验收

在独立冷启动子进程验证 shared module 及 entry 的导入、构造和全部布局路径；encoder 自身仍按原配置加载模型与权重：

- 不实例化模型、EncoderHook、Engine 或 accelerator/TP runtime；
- 不调用权重加载函数，不读取 checkpoint 权重文件；
- 不通过 `from_pretrained` 创建模型；仅允许经过审计的 tokenizer/processor 资产加载；
- 禁止未经审计的 remote-code processor：其构造也可能隐式创建模型；
- 不初始化 CUDA，不创建 GPU tensor；
- 数学长度公式从模型方法中提取时，原模型路径也调用同一函数。

用权重加载调用拦截、文件访问审计、导入检查和 CUDA 初始化检查作为测试证据。仅发现“没有显式 torch.load”不足以证明没有权重依赖。

### 4.6 Dynamo 对照与当前 encoder 的推荐路径

本节是本地源码对照后的实现推荐，未包含性能实测，不把“支持 frontend 解码”解释为“所有模态都应该在 frontend 准备”。

Dynamo 的不同后端采用不同边界：

- [Rust frontend 媒体收集](../../../dynamo-main/lib/llm/src/preprocessor.rs) 在配置 media_loader 时 fetch/decode 并传输 Decoded 描述符，否则传 URL。这证明 frontend 解码是可选部署能力，不是统一前置步骤。
- [SGLang 分离式 encoder](../../../dynamo-main/components/src/dynamo/sglang/request_handlers/multimodal/encode_worker_handler.py) 当前实际路径处理 image_url：要求 URL，拒绝 frontend Decoded 输入，执行或复用编码结果，再从 embedding/grid 得到各图片 token 数并展开占位符，使用传输描述符传递 embedding。该实现下游调用使用 round_robin，不能作为已有完整多模态 cache-aware 选路的证据。
- [vLLM 分离式 encoder](../../../dynamo-main/components/src/dynamo/vllm/multimodal_handlers/encode_worker_handler.py) 在 encoder 下载图像、运行 image_processor/视觉模型，并复用 embedding/grid 缓存。[TRT-LLM processor](../../../dynamo-main/components/src/dynamo/trtllm/multimodal_processor.py) 可以直接复用 encoder 已处理的 prompt/token。
- [vLLM 媒体身份 helper](../../../dynamo-main/components/src/dynamo/vllm/multimodal_utils/hash_utils.py) 可以扫描已解码图像字节生成 BLAKE3 身份；不是所有 hash 获取都是固定小开销。KV router 使用模态身份参与 block hash，但不负责执行媒体预处理，也不能由其 hash 接口推断媒体布局已经确定。

对 OmniFlow 的具体选择如下。这里的“prepare 后”指同一次 encoder 执行的阶段返回，不表示 entry 再发起一次完整编码。

| 当前实现 | 精确长度依据 | 第一版推荐 |
|---|---|---|
| Qwen3-VL / Qwen3-Omni 图像 | processed grid / merge² | 由 encoder prepare 生成精确 descriptor；纯尺寸公式可提取共享，entry shortcut 留作后续优化 |
| Qwen3-VL / Qwen3-Omni 视频 | 实际采样、resize、temporal grid 与模型 wrapper | encoder 完成抽帧和布局准备后返回 grid/时间/按需图片引用，首版 entry 不自行预测 |
| Qwen3-ASR / Qwen3-Omni 音频 | 有效 feature mask 长度及下采样公式 | 解码、重采样、feature extractor 留在 encoder；prepare 后返回长度，entry 复用纯公式，不重复完整特征提取 |
| Whisper 音频 | 固定 padding/truncation 后 feature 长度 / 2 | 审计固定窗口配置后可提前用纯配置确定布局；音频有效性仍由 encoder 检查，不因提前匹配而跳过媒体校验 |
| MiniCPM-o 视觉 | processor slice 数 × query_num | encoder prepare 后返回 slice/长度；后续可拆尺寸驱动的切图规划，不为计数重跑完整 processor |
| MiniCPM-o 音频 | 分块有效 feature 长度、CNN 与 pooling 规则 | 第一版使用 encoder 实际返回；验证分块和长度纯公式后再提前到 prepare 阶段 |
| LongCat-Next 视觉/音频 | 图像 preprocess patch_count，音频 preprocess bridge_lengths | encoder prepare 后返回，后续提取纯 patch/bridge 长度规划 |
| Llama / Llama-MoE ASR | feature/adaptor 有效行数及 prompt/special token 拼接 | 使用 encoder 返回的完整布局；feature_device 可配置，重处理不能移入 entry；需区分 acoustic count 与最终 full_embedding 行数 |
| Cosmos3 视频 | temporal patch 的时间戳/wrapper 与实际 embedding 对齐 | 使用 encoder 最终 aligned input/hash/offset/source span；纯布局提取验证后才允许提前匹配，不能仅用视觉 grid 数 |
| OpenVLA / SmolVLA 视觉 | 当前结果使用实际 embedding 行数 | 第一版由 encoder 返回；固定视觉配置的精确计数公式需要单独验证，不套用 Qwen 规则 |

依据：[Qwen 视觉](../../examples/qwen3_vl/role_impl/vision_encoder.py)、[Omni](../../examples/qwen3_omni/role_impl/encoders.py)、[ASR](../../examples/qwen3_asr/role_impl/audio_encoder.py)、[Whisper](../../examples/whisper_asr/role_impl/audio_encoder.py)、[MiniCPM-o](../../examples/minicpmo_4_5/role_impl/encoders.py)、[LongCat-Next 视觉](../../examples/longcat_next/role_impl/vision_encoder.py)/[音频](../../examples/longcat_next/role_impl/audio_encoder.py)、[Llama-MoE ASR](../../examples/llama_moe_asr/role_impl/audio_encoder.py)、[Cosmos3](../../examples/cosmos3/role_impl/vision_encoder.py)、[OpenVLA](../../examples/openvla/role_impl/vision_encoder.py)、[SmolVLA](../../examples/smolvla/role_impl/vision_encoder.py)。以上仅覆盖所列路径；PersonaPlex 的流式 codec、其他专用 encoder 和 diffusion/VAE 不据此宣称已具备精确 LLM KV 布局支持。

第一版优先级：统一 encoder 描述符和两阶段任务契约 → 接入图像 → 接入视频/音频 → 验证各模型完整布局。所有表内模型均按 4.7 统一调用 encoder，长度公式是否便宜只决定 descriptor 的可用时点。对于反正需要执行 encoder 的请求，在 encoder 后、LLM 首次分配前完成匹配最容易保持正确性，也没有重复解码或额外准备 RPC。若目标还包括“KV 完全命中时跳过 encoder”，则需要独立的布局/encoder 结果缓存，命中时取已验证 descriptor 和数据引用；仅 token/page 命中不足以证明 embedding/deepstack 等模型必需数据可用。

### 4.7 确定方案：统一两阶段 encoder 调用

多模态默认统一由 encoder 处理。entry 不逐模型决定是否重跑媒体 processor；它负责 parse_request、接收 encoder 的布局结果、组合对应 history、派生 page IDs 和选择 LLM 副本。纯文本继续在 entry 直接处理。共享纯布局/长度/hash 函数仍供 encoder、entry 组装及校验复用，不意味着在 entry 再执行一遍媒体准备。

#### 第一阶段：prepare_and_submit_encoding

第一次调用先查有效缓存；未命中时完成确定布局所需的准备工作，并返回中间结果与任务句柄：

```text
PrepareReceipt
  task_id / owner / generation
  request_id / media_item_id / sequence_binding
  MediaDescriptor:
    exact / unknown_reason
    layout_token_count：最终替换范围的长度，包含必要文本和 wrapper
    embedding_row_count / embedding_positions：实际 embedding 行数及其在布局中的位置
    input_ids / hash_ids：对齐的占位及文本序列
    source_offset / source_length：原模板替换范围
    atomic_groups / modality_ranges / layout_version
    immutable content identity / processor signature
    grid / 时间信息 / 有效音频长度等
  prepared_ref
  sampled_frames_ref（视频按需返回）
```

第一阶段发布 receipt 前，未命中缓存的路径必须完成任务及 prepared 数据的登记和有界队列接纳；缓存命中路径登记已就绪结果及其引用，确保返回的句柄可查询。后续 encoder forward 自动排队执行，不能等第二次调用才启动。任务可以在第一次响应到达前完成，状态与结果应仍可正确领取。队列没有容量时明确背压或拒绝，不能先返回成功句柄再丢弃任务。

一般模型在 prepare 后返回精确布局。若长度或 wrapper 依赖 forward，第一阶段在 encoder 内部等待已提交任务完成，用实际结果构造 exact descriptor 后再返回；第二阶段直接领取已就绪结果。该退化路径仍只有两次公开调用，但没有布局/编码重叠收益。第一版不将 unknown descriptor 作为成功 receipt 暴露给 graph，不增加回环节点。无法得到精确布局的模型在 graph 编译/启动时拒绝启用新 adapter，保留其旧 graph。exact 只证明身份/序列构造已确定，不证明所有结果已可被目标副本访问。

#### 第二阶段：await_encoding_result

entry 拿到 exact descriptor 后，可以在 encoder 计算 embedding 期间并行进行 history 查询和 KV 选路；生成节点执行前异步等待对应结果。第二次调用仅等待/领取：

```text
EncoderResult
  task_id / generation
  embedding_ref / auxiliary_refs（例如 deepstack）
  最终 descriptor 或其版本/摘要
  Ready 状态或明确错误
```

结果通过既有 Data Flow 发布与获取契约传输，返回引用不替代 Ready、租约和可访问性校验。领取接口支持异步等待与取消，不采用高频轮询；调用超时不自动重启编码。图依赖表达 prepare、路由与 embedding Ready 三个时点，不能将中间响应当作整个 encoder 节点完成。

#### 视频、图片和音频的统一调用次数

| 输入 | 第一阶段准备 | entry 调用次数 |
|---|---|---|
| 图片 | 解码、必要 resize/切图/processor、精确占位布局，后续 forward 入队 | 一次 prepare_and_submit_encoding + 一次 await_encoding_result |
| 音频 | 解码、重采样、必要 feature/mask、精确布局，后续 forward 入队 | 一次 prepare_and_submit_encoding + 一次 await_encoding_result |
| 视频 | 抽帧、帧预处理、时序 grid/padding/wrapper 和精确布局，视频编码入队 | 一次 prepare_and_submit_encoding + 一次 await_encoding_result；不增加 entry 逐图片调用 |

视频第一阶段定义为确定布局所需的 prepare 完成，不是仅抽帧结束。仅拿到图片通常不足以确定最终 token 数；Qwen 完成采样、resize 和 temporal grid 后即可计算精确视觉长度，无需等待视觉 forward。最终占位序列还要包含该模型的时间戳/文本 wrapper。

视频帧或切片的并发、批处理与汇总由 encoder 内部组织：Qwen temporal patch 按视频语义处理，不能独立编码每帧后简单拼接；允许按帧处理的模型可内部派发图片子任务，父任务保持帧序、引用、错误和取消传播。entry 无需第三次抽帧调用或 N 次图片调用。多媒体输入可批量提交及领取，每个 item 保持独立句柄和 descriptor；不恢复 parse_request batching。

抽帧图片集合通过 `sampled_frames_ref` 返回，保留实际帧索引、源时间基准和有效采样配置。prepared 与 embedding 大数据不内联回传 entry，不要求设备数据回拷 CPU。实时视频以已到达的有界帧段为单位执行相同两阶段契约，避免等待无限流结束；段结果保持 session 保序及音视频时间对齐。

#### 队列、幂等与生命周期

- 幂等键覆盖请求、媒体 item、源内容版本、有效配置及布局版本；重复第一阶段调用返回同一有效任务，不重复准备或 forward。跨请求内容缓存与任务幂等分别管理。
- 任务经历 PREPARING → QUEUED → RUNNING → PUBLISHING → READY，另有 FAILED/CANCELLED；命中已有有效缓存可直接进入 READY。READY 以结果发布及实际生产完成为准，不以 host forward 返回为准。第一阶段是否可返回由独立的 descriptor_ready 状态决定；依赖 forward 的路径在 READY 后构造 exact descriptor。
- `task_id` 绑定 owner/generation；await 可定位原执行副本，不能由普通负载均衡随机选择其他 encoder。owner 退出或任务丢失时明确失败；有授权的重试创建新 generation，不使用过期句柄。
- 队列容量、prepared 字节、运行任务数和结果保留时间有界；取消、超时、重复领取、多 waiter、重试和 entry 退出遵循引用计数/租约释放契约，不因单个 waiter 超时误删其他消费者仍需的结果。
- encoder 配置的设备计算和模型加载继续在 encoder 内，entry 冷启动不得导入模型或初始化 GPU。

默认落实为两次调用。框架若支持同一次调用先返回 receipt 再返回结果，可以实现等价的分阶段响应优化，统一契约不变；第一版不把这种优化作为前置条件。后续只有性能证据支持时才增加 entry 轻量 shortcut，避免一开始引入多种入口路径。

### 4.8 Graph 显式拆分与第一轮结果复用

graph 显式声明以下过程（名称为拟议接口，不表示已实现）：

```text
entry.parse_request
  → encoder.prepare_and_submit_encoding
  → entry.finalize_request_and_route
  → encoder.await_encoding_result
  → 原 merge_input / generate 路径
```

公开 graph 接口与 4.7 的两阶段接口使用同一名称。`prepare_and_submit_encoding` 完成媒体准备并提交编码任务，`await_encoding_result` 定位任务、等待并领取 embedding 和辅助结果；底层 hook.forward 仍由 encoder 内部队列执行一次，不作为第二阶段公开调用接口。

函数命名直接反映职责，不使用阶段编号，也不将结果领取命名为 forward：

- `entry.parse_request`：解析原始请求，生成模板、媒体输入和解析上下文。
- `encoder.prepare_and_submit_encoding`：准备媒体、返回布局并提交后续编码。
- `entry.finalize_request_and_route`：完成请求布局与路由上下文，精确布局就绪时进行 cache-aware 选路。
- `encoder.await_encoding_result`：异步等待并领取同一任务的编码结果。

#### 节点职责及参数

| graph 节点 | 输入 | 输出及职责 |
|---|---|---|
| entry.parse_request | 原始请求、session/request 信息 | 一次性解析 messages、模板和采样参数，生成 RequestParseContext 与各媒体 PrepareInput；不假定最终模态长度 |
| encoder.prepare_and_submit_encoding | PrepareInput：media_ref、item_id、source span、有效 processor 配置、请求生命周期信息 | 一次媒体准备、构造 descriptor、登记任务并提交后续编码；返回 PrepareReceipt 与中间数据引用 |
| entry.finalize_request_and_route | RequestParseContext + 有序 PrepareReceipt 集合 | 按源位置替换/构造精确请求布局，生成路由上下文；读取绑定 history 并匹配 KV；输出最终解析帧和 EncodingResultRequest |
| encoder.await_encoding_result | EncodingResultRequest：task_id、owner、generation、预期 descriptor 版本/摘要及等待/取消上下文 | 定位原任务并领取 embedding/辅助结果；不重新解析媒体或提交编码 |
| 原 merge_input / generate | 最终解析帧 + encoder 结果 + 路由上下文 | 保留原输入组装、history 写入、KV admission 与生成职责；执行前校验布局和 history 版本 |

prepare_and_submit_encoding 与 await_encoding_result **不需要相同完整参数**。await_encoding_result 引用第一次任务句柄即可，不能再次传入原视频/音频触发处理；两次共有的 request/session/图调用上下文用于关联和取消，任务身份不能仅用 session_id，否则同一 session 的并发请求或多个媒体 item 会串结果。

拟议契约：

```text
RequestParseContext
  request_id / session_id / graph_invocation_id
  template_ids / source spans / media item order
  normalized request options / model template version
  SequenceBinding references / input mode

PrepareInput
  request_id / graph_invocation_id / media_item_id
  media_ref / source_offset / source_length
  effective ProcessorSpec / lifecycle context

EncodingResultRequest
  task_id / owner / generation
  expected descriptor version or digest
  lifecycle context / bounded wait options
```

`RequestParseContext` 使用框架元数据或 Data Flow 引用传递，避免第二次 entry 调用重新 tokenize、重新收集媒体或重跑模板。finalize_request_and_route 是完成布局和选路的阶段，不是把原 HTTP 请求从头解析一次。encoder 返回的模态内文本/wrapper 保留，source span 替换只执行一次；模型 finalizer、BOS 和历史 complete/append 规则共用纯函数，不在 entry 与 merge_input 重复应用。

#### 多媒体 fan-out / fan-in 与视频

第一阶段按独立媒体 item 并发调用 prepare，entry.finalize_request_and_route 通过显式预期 item 集合完成 fan-in，并按源位置组装。不能依赖完成顺序或“先到一个就开始生成”；零媒体输入直接走纯文本路径，不等待空的 fan-in。失败或取消传播到同一请求的其他在途任务。

视频作为一个媒体 item 执行一次 prepare。内部抽帧、切片和可并发的帧准备由 encoder 管理，父 receipt 返回整段视频布局及 sampled_frames_ref；entry 不展开成 N 个独立图片 encoder 调用。Qwen temporal patch 与时间 wrapper 保持原视频语义。第二阶段领取对应视频的完整 embedding；多个视频仍按独立 item 处理。

#### 图依赖与实际并发

上述箭头是公开接口的数据依赖，实际执行保留内部并发：

```text
encoder.prepare_and_submit_encoding 完成并接纳任务
  ├─ 返回 receipt → entry.finalize_request_and_route → history / cache-aware 选路
  └─ encoder 内部 QUEUED → RUNNING → READY

entry.finalize_request_and_route 输出 EncodingResultRequest
  → graph encoder.await_encoding_result 等待/领取同一任务结果
  → merge_input 在解析帧与全部必需结果就绪后执行
```

graph 两个 encoder 节点可能经发现落到不同副本，必须由 task_id/owner/generation 强制结果领取回原 owner，或通过已有可定位结果服务查询；普通轮询负载均衡不能满足复用。prepared 大数据默认由原 encoder 持有，若启用跨副本转移，需要显式传输、可用性及所有权交接，不能假设另一进程可访问原 Python 对象。

第一版成功 receipt 均具有 exact 布局，entry.finalize_request_and_route 使用固定图路径完成选路。依赖 forward 的模型在第一阶段内部等到结果和布局就绪；内部队列由提交动作驱动，不依赖下游 await 接口，所以不会形成循环等待。第一版不增加 unknown 布局的 graph 回环或二次 entry 完成节点。

#### 实施与兼容

先扩展 graph 的接口声明、节点依赖、item fan-in 和 owner 约束，再接入 encoder 队列及 entry 两个阶段。接口之间通过序列化契约传递，避免依赖 entry/encoder 同进程状态。已有单阶段 encoder 调用可保留兼容 adapter，内部走同一 prepare/await 实现，新的分阶段 graph 不同时调用旧节点。

parse_request 与 finalize_request_and_route 均由 entry 执行，默认仍为单进程、无 batching。merge_input 的执行位置和资源副作用继续保留原职责。验收 graph 编译及纯文本、单媒体、多媒体乱序完成、视频内部任务、第一阶段等待精确布局、重复调用、跨副本领取、取消和 owner 重启；检查媒体准备和底层 forward 在同一任务 generation 中各执行一次。

### 4.9 当前框架接入约束（复审后必做）

#### 复用现有 pipeline、batching 与缓存

[视觉 Role](../encoder/vision_encoder/role.py) 已通过 [VisionPipeline](../encoder/vision_encoder/pipeline.py) 分离 prepare、设备计算与发布，并使用准备容量许可和设备 ready event。[音频 Role](../encoder/audio_encoder/role.py) 通过 prepare executor 生成 `EncoderBatchMember.prepared`，公共 [encoder Role](../encoder/role.py) 可直接消费它。这些是两阶段任务的执行基础。

任务登记表只保存身份、状态、descriptor future、result future 和持有的资源，不另建一条无 batching 的模型执行队列。两个公开 graph 接口适配现有 prepare → 动态 batching → collate/forward/split → publish 流程。await 只等待 future，不进入 DynamicBatching，不占用 prepare/device executor，不持有 session 执行锁等待结果。CPU 准备可以并行，涉及 GPU 的 prepare 保留现有设备上下文及跨线程事件；不能因为公开方法改名就移动到任意线程。

保留现有 cache-hit-first：命中已验证 embedding/辅助输出与 descriptor 时，第一阶段返回绑定本请求位置的 receipt，第二阶段直接领取。内容缓存不保存另一请求的 source_offset、gc_id 或 owner generation；这些由本请求重新绑定。若老缓存没有足够布局信息，不得从 token_count 猜完整 wrapper/hash；为新布局缓存增加 schema/version，缺少字段时明确 miss 或使用可证明的重建路径。in-flight 去重与已完成缓存分开；共享计算不共享请求生命周期，取消一个请求不能取消仍有其他消费者的任务。

`sampled_frames_ref` 与 prepared 数据是按需输出能力，不保证每次 embedding 缓存命中都保留原抽帧图片。若图消费者声明需要帧图片，则检查相应缓存/产物，必要时执行一次媒体准备补齐；不能返回不可读取的引用或声称无需准备。默认调度只需 descriptor，不为调度额外长期保留全部原帧。

#### descriptor 必须表达实际组装语义

`layout_token_count == len(input_ids) == len(hash_ids)`；`embedding_row_count == embedding.shape[0]`。`embedding_positions` 把 embedding 行映射到替换后布局的位置；已对齐 encoder 可使用显式 identity mapping。纯模态占位、文本 wrapper、时间戳 token、deepstack 位置和原子范围分别表达，不能要求所有 encoder 都用同一个总长度代替两种数量。

source span 始终使用原模板坐标，验证非重叠、范围和覆盖；final layout 使用展开后坐标，不回写成 source_offset。hash 的 seed、位置盐及模型 finalizer 复用真实路径。跨请求缓存只复用模态内 descriptor，模板偏移、请求相关 wrapper、history/BOS 和模型上下文由本请求完成绑定。

当前 [join_input](../preprocess/preprocess.py) 根据实际 embedding 构造最终序列，不能直接把 entry 已展开的 ids 当作旧模板再次替换。提取一个纯 `build_sequence_layout`：entry 构造不可变 canonical layout，执行侧按同一 layout 填充实际 embedding，并验证 digest、位置及版本。若过渡期仍重新运行纯函数，应比较结果而非将展开后的输出作为下一轮输入。history 输入写入继续由原执行节点负责，entry 的匹配视图不作为“历史已提交”的证明。

#### 后台任务属于请求生命周期

当前 [资源释放](../../control_flow/roles/resources.py) 在 Role idle 时释放请求资源，并提供 `_acquire_request_resource_hold` / `_release_request_resource_hold`。prepare 发布 receipt 前必须获得覆盖输入、prepared 数据和后台生产的 hold，并登记到现有 [取消机制](../../control_flow/roles/request_lifecycle.py)；接口返回不能使请求在后台生产结束前被判定可物理回收。结果发布后通过现有 Data Flow 引用/租约向消费者交接，再释放生产侧 hold。

queued 取消可撤销尚未执行项；running 取消可能不能中止原生 CPU 操作或 GPU kernel，需等待真实完成事件再回收内存。waiter 取消只解除对应等待，graph 取消按消费者引用关系终止任务；stop 必须停止接纳、drain 任务和发布，再关闭 hook、线程池及 MM。重试仅保证同 owner generation 内去重，owner 崩溃后的新 generation 允许重新计算，不能承诺跨崩溃物理 exactly-once。

#### 选路闸门与跨接口归属

[服务发现](../../control_flow/discovery/register.py) 默认 `session_role_level_only=True`，同一 Role 的多个 interface 共用 session 亲和。新的 graph 要显式阻止任何文本控制帧、预加载或模态结果在 RouteDecision 就绪前触发目标 LLM Role 的首次分配；把 gate 放在首次实际分配前，并让该 Role 的 merge_input/generate 复用同一决策。entry.finalize_request_and_route 完成匹配并调用 Control Flow/discovery 的选择入口，得到带 binding/layout/history/topology 版本的 RouteDecision；entry 不直接写路由 Redis key。真实路由分配由该入口原子提交，所有后续 dispatch 使用已提交结果。

encoder 的 await 则按 receipt 的 owner + DP slot + worker incarnation 定向执行，而不是复用目标 LLM 的路由。第二次 entry 调用须返回原 graph 发起 entry 或完整传递可序列化上下文，不能依赖两个接口恰好选择同一进程。路由、owner 句柄和 RequestParseContext 使用框架字段/既有 Data Flow 机制传递，不序列化 Python Future、PIL 对象或裸设备指针到 graph 边。

现有 [KeyedLoadBalanceStrategy.balance](../../control_flow/discovery/load_balance_strategy.py) 使用 HMGET、Lua 选择、再 HSET/INCR 的多步路径，未提供针对同一新 session 的 compare-and-set 提交保证。首版启用新策略前必须补齐“已有决策优先、首次提交仅一个成功”的原子契约，回退策略也经同一提交入口；记录 TTL、release/count 和 topology 变更语义，多进程竞争测试不能省略。已在途 session 保持原 owner，TTL 过期不能单独证明允许迁移。

#### history 与配置边界

当前 [sequence provider](../../data_flow/client/protocol/sequence.py) 在 prepare 前 drain 先前 publication，说明“已提交前缀”不能只随手读取 Redis 长度。新只读查询复用 MM 的 committed generation/请求顺序，返回版本、有效边界及 canonical hash rows/tail；entry 不激活 session、不读取隐含尚未提交的输出。正式 history 读仍按租约执行；路由后版本变化只允许降低选路质量，不允许执行错误输入。

两阶段 graph 与 cache-aware 开关分别控制：迁入新 graph 后，即使 Redis 本地或策略 off，也仍统一调用 encoder，只绕过查询和评分。需要完整回退两阶段时使用旧 graph 版本。拟议配置拆为 `mode: auto|off|on` 与 `execution: shadow|active`；首次发布默认 shadow，记录建议但真实选路保持原策略，验证通过才切 active。auto 在 localhost/本机旁路；on 是显式覆盖。DNS 无法判断时记录原因并绕过新增策略，不能误报为本地或在请求路径循环解析。

## 5. 图编译与多 history/KV 契约

新增 `CacheRoutingPlan`，内含多个独立 `SequenceBinding`：

```text
node_key / role / sequence_key
history physical resource（可选）
KV physical resource（可选）及 required components/ranks
resource namespace / revision / schema / layout / page_size
input mode：complete 或 append
layout builder / truncation / BOS / atomic-prefix policy
```

同一 session 的不同绑定使用各自物理资源和历史版本；不派生模型专属 session ID。一个绑定可通过组件集合表示 TP/PP 覆盖，不把它们误当成独立序列。

| Qwen3-Omni 绑定 | 输入与前缀来源 | 精确调度时点（必须早于对应 Role 首次分配） |
|---|---|---|
| Thinker history + KV | Thinker history + parse_request 多模态布局 | 布局确定后、Thinker 首次路由前 |
| Talker history + KV | Talker history + Thinker bridge 序列 | bridge 确定后、Talker 首次路由前 |

不得用 Thinker 的模板 token 推测完整 Talker 输入，也不得将两者 history 顺序拼接。未知的未来节点可以保留历史位置提示，不能伪造其新增输入的精确匹配结果。

若以后同一节点声明多条序列，图必须显式声明输入与各 history/KV 的配对关系；编译器对歧义报错。

## 6. 历史前缀与只读路由查询

每个绑定执行以下步骤：

1. 读取已提交的 history 版本和有效长度，区分不存在的新 session 与读取失败。
2. 应用 request_step、截断、clip 等该模型已有边界规则。
3. 根据显式 input mode 决定完整输入或历史追加；完整 messages 不再重复追加 history。
4. 共用实际追加时的 BOS 和布局规则，拼接 canonical hash rows。
5. 复用完整历史页身份；未满一页的历史 hash_tail 与新增 rows 合并后重算该页。
6. 按目标 KV 的 page_size 派生页链，再查询候选的连续可用前缀。

不能将旧的部分页 ID 作为新增页的链式 parent。不同 page_size 不能直接复用同一组历史页 ID；应重新按目标 page_size 派生，第一版允许对这种情况读取必要 hash rows。

建议新增批量只读接口（拟议名）：

```text
read_routing_prefix(bindings, session_id, boundaries)
  -> history versions / lengths / verified complete identities / hash tails

probe_cache_routes(bindings, candidate_groups, page_chains)
  -> 每个候选的连续前缀、组件覆盖、数据层级、传输量和 freshness
```

跨绑定批量查询，不逐 token 或逐候选执行 Redis RPC。返回大小及查询时间有界。完整历史 prefix 的快速返回必须建立在 MM 验证的版本和身份之上。

不能直接调用具有获取资源、分配、ActivateSession 等副作用的 sequence prepare 来做调度。匹配目录只提供候选；真正执行仍由 MM 校验 Ready、generation、租约和完整布局。

调度后 history 版本发生变化，应在实际 prepare 处检测并重新获取正确输入；原选择最多成为次优位置，不能执行过期输入。session 服务身份和接管沿用现有权威契约，不由调度器提前写入主宿主。

## 7. 启用条件、选择时点及评分

### 7.1 Redis 本地判定

部署约定以 entry 所在主机的地址为“本地”。启动时解析 Redis endpoint，识别 loopback、IPv4/IPv6、本机网卡及 hostname 地址；解析失败不伪装成本地，给出明确诊断。网络 namespace、代理地址导致自动判断不可靠时，允许显式配置覆盖。

拟议配置：

```yaml
entry:
  cache_aware:
    mode: auto  # auto 根据 Redis 地址；off 禁用；on 显式启用
    execution: shadow  # 首次发布只计算建议；验证后显式切 active
```

本地绕过的边界是新增 cache-aware 工作，不是删除现有路由策略。Redis 远端只决定是否启用，实际执行位置与副本数量以服务拓扑为准。这是产品部署约定，并非 Redis 地址能证明所有 worker 都在本机；自动判定只解释为策略开关。结果缓存至配置或连接端点变化，不逐请求解析 DNS。

### 7.2 路由时点

entry 解析后为请求建立布局与路由上下文，但不提前固定全部下游节点。每个可调度目标 Role 在输入布局足够确定、首次分配执行副本时计算选择结果。该闸门必须早于该 Role 的 merge_input/generate 等任一接口的路由和副本相关预加载；不能等 merge_input 已固定副本后才给 generate 评分。

encoder 可以在必要时先运行。后续模态帧和流式 frame 复用选定路由，不逐帧重新评分。路由上下文通过框架元数据传递，不作为业务 tensor 字段进入模型输入。

已有在途 session 保留亲和与保序；新分配或允许安全接管时才选择新副本。跨 entry 并发首次分配需要通过原子 compare-and-set 确定一个共同结果，失败方使用已发布路由，不能各自认为自己选中了副本。

### 7.3 第一版评分

```text
cost(candidate) =
    queue_cost
  + compute_cost(unmatched_contiguous_prefix)
  + transfer_cost(required_history, remote_KV, encoder_results)
```

- 只计算从头连续命中的前缀；零散远处命中不累计成前缀。
- 对同一逻辑副本，校验所有必需 component/rank/layout 覆盖；不合并不同副本的零散组件。
- 区分本地 GPU、CPU、远端副本的获取成本，不将它们视为同样快。把 encoder embedding/deepstack 的 owner 和预计传输字节计入候选成本，避免 KV 命中收益被大模态结果搬运抵消。
- 不把多个模型不同单位的“命中页数”直接相加；按节点分别选择，必要的跨节点约束显式表达。
- 可重算 KV 查询超时、提示过期或不支持精确布局时，退回现有策略或仅使用确定前缀。
- 必需 history 不完整时保留执行失败语义，不通过路由回退吞掉错误。

## 8. 执行步骤与阶段验收

以下按依赖顺序执行。每一步保留独立代码变更与验证证据，未达到阶段验收不进入实际路由切换。

### 步骤 1：固定契约和基线

- [ ] 记录当前 graph、资源 revision、canonical hash/page ID golden vectors 和 session 路由行为。
- [ ] 定义 ProcessorSpec、MediaDescriptor、SequenceLayout、SequenceBinding、CacheRoutingPlan。
- [ ] 固定 4.8 的 graph 节点职责、RequestParseContext/PrepareInput/EncodingResultRequest 契约、item fan-in、owner 定位及 依赖 forward 才能确定布局的第一阶段等待路径。
- [ ] 定义完整输入/增量输入与 unknown layout 的表达，不靠字段存在或模型名称猜测。
- [ ] 明确 cache-aware 对已有 session 亲和、保序和原子首次分配的契约。

涉及：共享布局新包、graph 编译契约、discovery 路由契约、Data Flow 查询契约。

验收：DeepSeek、Qwen3-VL、Qwen3-Omni 的绑定样例无歧义；现有 page/hash golden vectors 固定；同节点多绑定歧义能明确报错。

### 步骤 2：实现本地判定与旁路

- [ ] 在 entry 启动/配置加载阶段解析 Redis 地址，生成稳定启用结果。
- [ ] 实现 mode auto/off/on 与 execution shadow/active 配置，处理 IPv4/IPv6、多网卡、hostname、DNS 失败和配置更新；解释及指标区分旁路原因。
- [ ] 本地及单候选路径直接复用原策略，不启动新增目录查询或评分任务。

涉及：entry 初始化、discovery 注册与配置传递。

验收：本地请求新增 cache-aware 查询数为零；现有 SessionLoadBalance 和保序测试继续通过；配置变更后判定更新正确。

### 步骤 3：建立只读查询与纯文本 shadow 路由

- [ ] 编译生成节点的物理 history/KV 绑定与实际候选 MM/DP/TP/PP 组映射。
- [ ] 在 Data Flow client/native/metadata 增加批量只读 prefix 与候选覆盖查询。
- [ ] 复用 derive_page_ids，支持无 history 的纯文本完整输入。
- [ ] 实现 shadow 模式：计算建议副本、记录原因，真实请求仍走原策略。
- [ ] 加入查询数量、命中长度、提示年龄、查询耗时和回退原因指标。

涉及：graph compiler/parser、discovery、Data Flow client/native 与元数据层。

验收：查询不分配、不激活 session、不修改主宿主、不触发数据迁移；模拟目录提示过期时仍不影响真实执行正确性。

### 步骤 4：共享纯布局和 hash 构造

- [ ] 从 join_input 提取源段排序、替换、hash 对齐和模型 finalizer 的纯序列逻辑。
- [ ] 让真实输入组装也调用同一实现，先保持现有 hash scheme。
- [ ] 增加不需要 embedding tensor 的布局输入契约。
- [ ] 冷启动检查共享包不导入或构造 encoder/model/backend。

涉及：request_layout 新包、PreprocessMixin、aligned_sequence、模型布局 helper。

验收：原组装 input_ids/hash_ids/modality_ranges/page IDs 逐项一致；模态边界、BOS、混合 wrapper、位置盐 golden tests 通过；无模型/权重/GPU 初始化。

### 步骤 5：统一两阶段 encoder 与模态准备

按 5.1 → 5.2 → 5.3 → 5.4 顺序推进，先跑策略 off；不能只添加 graph 方法名便进入分布式选路。

**5.1 执行与资源基础**

- [ ] 在现有 VisionPipeline/音频 executor 和 DynamicBatching 上增加任务登记、descriptor/result future，保留 prepare permit、batch_key、CUDA graph、device event 和 publish 流程。
- [ ] 定义并实现 task_id/owner/DP slot/incarnation、幂等提交、异步领取、截止时间和结果保留；await 不进入计算 batch。
- [ ] receipt 发布前取得 request resource hold，接入 idle/cancel/stop drain；入队前后响应丢失均可幂等重试，生产完成后正确交接消费者引用。
- [ ] 保留 cache-hit-first 和批内去重，验证跨请求共享计算的取消隔离；新 descriptor 缓存与旧 manifest 明确版本兼容。

验收：重复提交/领取不重复执行；queue full、prepare/forward/publish 失败、首响应丢失、等待超时、owner 重启和停机排空均不泄漏、不读取未完成设备数据。缓存命中不执行不必要的 prepare/forward。

**5.2 描述符与模态适配**

- [ ] 按 4.7–4.9 定义精确 descriptor，区分 layout_token_count、embedding_row_count、embedding_positions、模态内布局和请求坐标。
- [ ] 先适配 Qwen3-VL 图像，再接 Qwen3-Omni 图像、视频、音频；CPU/GPU prepare 继续在 encoder，entry/shared 导入链无模型依赖。
- [ ] 提取 grid/采样/有效音频长度及纯输出长度公式；依赖 forward 的模型首阶段等待 exact，未适配模型在编译/启动时禁用新 graph。
- [ ] 视频内部组织帧/切片处理，保留 temporal patch、时间戳、参数覆盖顺序、源时间基准和音视频对齐；按 graph 输出需求发布抽帧图片引用。
- [ ] descriptor 与结果绑定同一内容/配置版本；身份 scheme 变更另行版本化，不在本阶段单侧调整 hash。

验收：canonical ids/hash/page IDs 对齐原执行结果；有效 token 数、embedding 行数和映射各自正确；覆盖短视频、变帧率、padding、裁剪/采样变化、文本 wrapper 和混合模态。新版本媒体身份测试与旧 scheme 基线分别记录，不假定旧 hash 已实现跨 URI 内容等价。

**5.3 Graph 与 entry 接入**

- [ ] 声明四个接口：parse_request → prepare_and_submit_encoding → finalize_request_and_route → await_encoding_result；通过框架元数据/既有 Data Flow 传递可序列化契约。
- [ ] parse_request 只生成一次 RequestParseContext；验证现有 parser 初始化、source_role 配置和新完成接口的启动绑定。
- [ ] fan-in 按预期 item 集合去重并按源位置组装；零媒体不等待空集合，错误取消兄弟任务；实时输入使用有界 segment/epoch 防止后续帧混入本轮计数。
- [ ] await 按 receipt 原 owner 定向，entry 完成阶段保留原 graph 归属；源上下文、生命周期信息和 task_id 不变成业务 tensor。
- [ ] merge_input 按 canonical layout 组装与验证，不把已展开 ids 作为旧模板再次替换；保留原 history 写入及 MM 资源获取职责。
- [ ] 移除新 graph 中会重复执行旧 encode 的调用组合；旧单阶段接口适配同一内部流程。

验收：纯文本、单媒体、多媒体乱序/重复响应、视频父子任务、依赖 forward 的首阶段等待、不同 entry/encoder 副本及取消均通过；同一任务 generation 的重准备/重编码计数为零。

**5.4 基线回归与接入门槛**

- [ ] 策略 off 下对比旧 graph 与两阶段 graph 的模型输出、hash/page IDs、流式首输出及取消行为。
- [ ] 记录 prepare 返回、队列等待、forward、publish、结果领取、entry fan-in 和请求尾延迟，覆盖 encoder 缓存冷/热。
- [ ] 验证重路径只准备一次、结果无多余跨主机复制、prepared/结果保留受字节预算约束。

验收：正确性与资源生命周期通过后，再进入历史匹配和 active 选路；此阶段不以两阶段改造本身宣称性能提升。

### 步骤 6：接入 history 和多绑定

- [ ] 支持已提交版本、有效 prefix、request_step/truncate/clip 和未满页 hash_tail。
- [ ] complete/append 两种输入分别构造，防止完整 messages 重复拼接。
- [ ] 每个 binding 使用自身资源 revision、page_size、history 版本与 KV 组件覆盖。
- [ ] Thinker 在请求布局确定后匹配；Talker 在 bridge 确定后匹配。
- [ ] 增加执行期版本校验；处理路由后 history 更新和候选退出。

验收：无历史、新 session、截断、部分页追加、BOS、不同 page_size、两个独立 history/KV、TP/PP 组件缺失、并发 history 更新全部通过；history 必需字段缺失仍明确失败。

### 步骤 7：启用实际选择与回退

- [ ] 将 cache-aware 接入目标 Role 首次副本分配之前，gate 覆盖 merge_input/generate、文本控制帧及副本相关预加载，后续 frame 复用决策。
- [ ] 在统一提交入口实现原子首次分配和竞争失败后的决策复用，包含 cache-aware 回退路径；验证 TTL、计数、拓扑更新、已有 session 亲和与在途接管约束。
- [ ] 评分使用连续命中、排队量和传输代价，设置有界查询预算。
- [ ] 针对 KV 提示过期/超时和无可用匹配提供原策略回退；descriptor 不精确或版本不一致属于布局错误，不能通过选路回退掩盖。
- [ ] 不在全局路由锁中执行 Redis 网络查询，不阻塞事件循环。

验收：多 entry 同时分配同一 session 的路由一致；取消、超时、worker/MM 重启和主宿主退出不会串请求或泄漏；off 与本地 auto 的行为保持基线。

### 步骤 8：分布式验收与性能决策

- [ ] 运行完整链路采集验收，确认 entry、各计算角色与 MM 覆盖、隔离、排空及停止。
- [ ] 正式性能实验关闭 profiler，固定模型、请求、输出长度、缓存状态和并发。
- [ ] 分别比较旧 graph 与两阶段 graph（策略 off），再比较新 graph 的 off/shadow/active，分离拆图成本和调度收益；覆盖 encoder 缓存冷/热及首阶段等待 forward 的退化路径。
- [ ] 对照 mode off 与启用后的 execution shadow/active，覆盖纯文本、图像、视频、音频和 Thinker→Talker。
- [ ] 保存逐请求原始数据，记录布局/page ID 一致性、缓存命中、传输字节、错误/回退率。
- [ ] 比较 TTFT/TTFA、E2E、吞吐、输出 gap、尾延迟，以及 entry CPU/IO/内存开销；视频增加解码次数、prepared 数据传输字节、背压等待与峰值内存统计。

验收：正确性和生命周期先通过；不能仅凭 KV 命中率上升认定收益。若端到端回退或证据不足，保留 off/shadow 回退路径，继续作为显式可选策略，不宣称已经获得性能收益。

## 9. 回退与交付

- 策略关闭后仍使用原 SessionLoadBalance/默认策略，新增路由查询不进入请求路径。
- 共享布局提取保留正确性收益；身份 scheme 切换单独版本化，不靠回退开关混读不兼容缓存。
- 查询失败不伪造缓存命中；首版 encoder receipt 必须 exact，未适配模型使用旧 graph。
- 策略 off 只回退选路；两阶段任务回退须切换 graph 版本，先排空旧版本任务，不能跨版本复用过期 task_id。
- 每阶段交付契约、代码、测试、配置说明与证据；最终明确已实测模型和未覆盖路径。
- 本文不授权直接修改既有权重加载、session 权威、KV 发布协议或已在途请求的执行位置。
