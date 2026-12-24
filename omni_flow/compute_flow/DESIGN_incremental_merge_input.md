# merge_input / join_input 增量输入

## 输入约定

merge 与 join 共用 `joined_input_ids`、`joined_hash_ids`、`joined_emb` 和模型 aux 字段。
`prefill_len=N` 是逻辑终点，`input_start_len=S` 是当前张量的绝对起点；所有在场的逐 token 字段覆盖 `[S,N)`。
`kv_prefix_len` 是允许复用的上界，实际命中仍在 generate 内计算。完整输入采用 `S=0`。

preprocess 将规范化后的当前行写入 history，同时发布这些当前行，不再读取完整历史。
RequestCache 按 scheduler 实际需要的区间逐字段取数：当前范围直接复制，缺口用
`get_global_params` 指定字段及绝对起止位置补齐。跨界不会导致当前行也被重新读取。
CPU ids/hash 的完整序列构造、匹配和内容哈希处理保持原行为。

RequestCache 在接收请求时持有当前张量的独立副本，避免 graph 临时池复用影响分块 prefill、
retract 或相邻请求；不会为此复制历史前缀。Diffusion 确实需要完整条件时，在消费端用同一个
区间复制函数组装当前条件和缺失前缀。

## 历史接口

完整 page plan/snapshot 接口及对应值对象已删除。
`get_session_metadata` 只返回 exists、page_size、total_len 和模型 metadata，不返回页链或张量。
`match_session_prefix_strict` 保留截断和 provider 检查；`get_global_params` 保留指定字段、
指定范围的严格读取。请求/session 的既有顺序和生命周期仍负责避免同一历史并发覆盖。

## Talker 与残页

Qwen3 Omni 不再注册或保存 Thinker bridge history。Talker 在自身 history metadata 中记录每段
用户条件对应的 Thinker 终点、Talker 终点和位置终点。Thinker 直接读取 Talker 的紧凑 metadata，
并传当前条件；纯文本转音频或回滚导致条件缺失时，从最早缺失用户段重新计算所需 hidden。
Talker 每轮截断旧 assistant/codec 尾部，保留用户条件，再追加新用户段和当前 assistant 起点。
metadata 与新输入一起提交。

MiniCPM Talker 同样保留本次 join 输出。Moshi 以 COW 覆盖未 forward 的尾行并发布这一行，
进程内 pending 状态缺失时只恢复该行。截断、残页 COW、KV 内容匹配和 republish 继续走既有页管理流程；
不会把带旧 assistant/codec 的长页身份当作新短前缀复用。

## 独立 join 与 generate 接口

Qwen3 Omni Thinker/Talker 均使用显式 `join_input` → `generate`。此前试验的
`join_generate` 未证实独立端到端性能收益，按简洁原则移除，避免维护额外公共入口。
Talker 当前 joined embedding 在两个节点间继续使用 accelerator 传递。

公共 join 只输出整理后的输入与生成分支标志；未改写的 `sampling_params` 和
`input_extra_infos` 由 graph 的 `passthrough_keys` 透传。该机制浅拷贝字典并转交
已有值引用，没有额外的大张量 clone。Qwen/MiniCPM Talker 会改写模型条件，因此
在自身适配层明确输出改写后的控制参数，不使用原始控制值覆盖它们。
同步 join 的取消排空复用 Role 原有生命周期；Talker 显式关闭内部 segment，
残页边界由实际完成的上一段生成维护，join 可提前准备但不预测尚未提交的历史长度。

history 写入目前仍在 join 完成前提交。异步大张量写入须另行解决 ids/hash 提前可读、
RequestCache 缺页回读、残页续写与取消释放的依赖，不能只在 generate 最终返回时等待。
split 性能以固定输入和 GPU/音频配置的对照实测为准。

Qwen Thinker 的默认文本分段为8，匹配 Talker 原有启动阈值；之后每段仍走同一生成接口，
减少短分段反复准备和收尾的次数。常规音频输出保持25个codec帧一块，final继续使用实际
剩余预算排空到codec EOS。音频TTFT按首个非空PCM块到达统计，TPOT按相邻音频块统计，
并保留每块PCM时长；不能用文本首token或完整WAV耗时替代。性能与精度证据见CI Part A。

## 验证

2026-09-12 本地验证结果（CPU ids/hash 仍按完整序列处理）：

| 范围 | 结果 |
| --- | --- |
| 修改后的 graph | 30 个编译通过 |
| 受影响 examples 的测试 | 1002 通过；1 个 Hunyuan baseline 目录断言失败 |
| LLM / RequestCache / preprocess | 192 通过 |
| Diffusion | 62 通过 |
| MemoryManager / metadata | 325 通过 |
| GlobalParams pool / 残页 COW | 154 通过，包含只读旧引用在尾行覆盖后保持不变 |
| Qwen3 Omni 真模型 | 图像+音频+文本两轮通过；纯文本转音频、补缺及回滚到 0 通过 |
| MiniCPM-o 真模型 | 图文音频首轮与上下文续接第二轮通过，均生成有效 WAV |
| Moshi 真模型 | 186 个输入帧、187 个 graph 完成事件，输出 14.88 秒音频 |
| DeepSeek-V2-Lite 真模型 | history graph 的两轮 merge/generate 完成；未做语义质量基线对比 |

其余模型执行了 graph/测试回归，未逐个启动真模型。Hunyuan 的失败是既有测试要求
`ci/baselines/index.json.active == []`，而目录已含 11 条 active baseline；未为通过测试修改基线。

详细日志：`/tmp/incremental_all_examples_final.log`、`/tmp/incremental_llm_final_v2.log`、
`/tmp/incremental_pool_final.log`。真模型结果位于 `/tmp/incremental_qwen3_omni_results/`、
`/tmp/incremental_minicpm_round{1,2}.json`、`/tmp/incremental_moshi_result_v3.json`、
`/tmp/incremental_deepseek_result.json`。


重点覆盖当前范围、跨界缺口、完整输入、历史独立恢复、源内存复用、分块 prefill、回滚及残页。
examples 的 graph 同步传递起点和当前张量。测试和真模型重跑结果以本次实际执行日志为准。

单请求音频延迟的后续定位中，Qwen Talker 的分段生成统一使用 TTS backend 已有的
`_request_codec_chunk_frames` / `_request_initial_chunk_frames`，避免公共首块设置在
Qwen 路径失效。首块只作用于整轮一次，chunker 跨 bounded segment 保留，最终帧
仍只在整轮结束时发布。Thinker 支持可选 `talker_bridge_initial_chunk_tokens`，
默认等于已有 `talker_bridge_chunk_tokens`，用于提前发首段并保留后续较大段的能力；
首段仍携带当前 prompt，后续只发增量 token，未引入额外历史存储。

Talker 不再请求将 hidden states 返回给 backend：code predictor 在模型进程内直接
使用 `forward` 产生的 LAST state，外部没有该返回字段的消费者。保留 server 的
hidden-state graph capability 和模型内 LAST capture，避免 scheduler 额外执行逐步
D2H/CPU list 转换并在每次回调发送累积历史 hidden list。这与 CPU ids/hash 完整序列
处理无关；后者保持不变。延迟参数仍在 C1 实测候选阶段，不代表全 CI 已通过。


拷贝审计复用 `OMNI_FLOW_DATAFLOW_LEVEL=DEBUG`，不新增输入接口。
`input_copy.own_current` 记录 scheduler 为当前窗口持有的 clone；
`input_copy.current` 记录按当前窗口填充输入缓存的源/目标设备和字节数；
`input_copy.history` 只记录实际补缺字段与绝对范围。日志默认关闭，诊断运行单独计量。
GPU当前输入仍有所有权clone和模型输入缓存填充，CUDA Graph另有固定地址staging；
当前实现不是零拷贝。它避免的是在preprocess/generate前完整物化所有历史embedding。
