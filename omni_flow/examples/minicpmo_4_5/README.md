# MiniCPM-o 4.5 on Omni Flow

本目录是 MiniCPM-o 4.5 的第一版迁移：视觉塔、音频塔与 Thinker 解耦，Thinker 的
Thinker/Talker 各自的 `history_info` 和 `kv_cache` 显式进入 graph，为多轮历史和跨请求
prefix cache 建立稳定契约；
Thinker 生成的 token/hidden state 再交给原生 Talker，最后由请求私有的 StepAudio2
Token2Wav 状态流式生成 24 kHz 音频。

## 从现有 examples/graph*.py 得到的可复用能力

对仓库现有 graph 定义归纳后，本迁移实际复用了以下能力：

| 能力 | Omni Flow 构件 | 本例用途 |
|---|---|---|
| 多入口/多出口 OR 路由 | `inputs_or`、`wait_outputs_or`、`finish_flags_or` | image/video 共用视觉塔；文本和音频并行返回 |
| 外部模态塔 | 独立 Role + hook | Thinker 不再持有 VPM/APM |
| 跨请求动态批处理 | `BatchingStrategy.DynamicBatching` | 视觉和音频编码器各自组 batch |
| 会话亲和 | `SessionLoadBalance` | 同一 session 的多帧和流式 chunk 保序 |
| 多轮逻辑历史 | 两路 `GlobalParameters(*_history_info)` | 分别保存 Thinker/Talker 输入、hash 和生成历史 |
| 外部 KV 页池 | 两路 `GlobalParameters(*_kv_cache)` | 分模型按内容页匹配、发布和复用 KV |
| prefix-safe 多模态拼接 | `join_input` | 用内容 hash 替代相同的 `<unk>` 占位 hash |
| 模型间显式桥接 | graph 字段而非 opaque payload | `tts_token_ids` + `tts_hidden_states` |
| 流式生成与有序解码 | Role generator + `sequence_no` | codec token 分块、Token2Wav 状态隔离 |
| 播放感知打断回滚 | graph cancel + 双模型 playback checkpoint | 回滚到最后实际播放的 Thinker/Talker 边界 |

当前 realtime 链通过独立的 `deploy/realtime_media` 在 Entry 前处理麦克风连续上行、服务端 Silero VAD、
有序 graph call、epoch stale-output fence 和播放 checkpoint ACK。讲话期间按官方
`streaming_prefill` 语义周期性提交“从本轮起点到当前时刻”的累计音频快照；VAD 停止后
只执行一次正式生成，不会把每秒采集块错误地变成独立助手轮次。尚未完成的是
MiniCPM 原生 listen/speak unit 的全双工策略；当前链路明确是 VAD 分轮的半双工对话。

## V1 graph 定义

```text
input_request
      │
      ▼
Thinker.parse_request ── image/video ─► Vision(SigLIP+Resampler) ─┐
      │                                                           │
      └──────────────── audio ───► Audio(Whisper+Proj+Pool) ──────┤
                                                                  ▼
                   thinker_history_info ─► Thinker.join_input
                                                  │
                 thinker_history_info + thinker_kv_cache
                                                  ▼
                                          Thinker.generate
                                           │ text      │ ids+hidden
                                           ▼           ▼
                                         Entry       Talker
                                                       │ codec chunks
                                                       ▼
                                              StepAudio2 Token2Wav
                                                       │ PCM
                                                       ▼
                                                     Entry
```

graph 分别声明 `thinker_history_info`/`thinker_kv_cache` 和
`talker_history_info`/`talker_kv_cache`。Thinker 与 Talker 使用请求原始 session ID，
四个不同的物理参数名负责状态隔离。四个声明分别用 `GlobalParameters(equivalent="history_info")`
或 `equivalent="kv_cache"` 标注功能语义。Role 内部的 preprocess/SGLang 仍使用标准协议名
`history_info`/`kv_cache`，框架从 graph schema 建立映射并在 RPC 边界还原对应资源名，覆盖
`name`、`param_name` 和 `param_names` 三种接口字段。模型级 Redis/MM namespace 仍由
`global_params_model_path` 注册，不需要在图声明之外再造一套物理池名。Thinker 与 Talker
都走 Omni Flow RequestCache/paged-KV。正常完成时分别提交 Thinker 文本边界和 Talker
codec 边界；打断时只提交浏览器已播放 PCM 对应的双边界。两者使用不同物理 history/KV，
不会把 768 维 Talker KV 与 4096 维 Thinker KV 混用。

完整、可编译的定义见 [graph.py](graph.py)。一个关键约束是 MiniCPM-o 对 image、video、
audio 都可能使用相同 `<unk>` ID，因此请求层先插入唯一 sentinel，模板 tokenize 后再把每个
sentinel 变成一个 `<unk>` source row；`join_input` 用独立塔的变长 embedding 替换该行，
同时以 `BLAKE2(modality, payload)` 派生的 hash 构建最终内容 hash 链。这样相同文字但不同
媒体绝不会误命中 prefix。

## 角色与权重所有权

| Role | 只加载的 checkpoint 前缀 | 输出 |
|---|---|---|
| `vision_encoder` | `vpm.*`, `resampler.*` | `[visual_tokens, llm_hidden]` |
| `audio_encoder` | `apm.*`, `audio_projection_layer.*` | `[audio_tokens, llm_hidden]` |
| `thinker` | `llm.*` | text token、text delta、Talker hidden state |
| `talker` | `tts.*` | SGLang paged-KV 下的单 codebook codec token chunks |
| `audio_decoder` | 官方 `assets/token2wav` | 24 kHz normalized PCM chunks |

这项所有权划分是解耦的物理边界，不只是把同一个整模型包在三个 Role 外面。

LLM 主干也保持为纯文本实现：Thinker 只派生 SGLang 的 `Qwen3ForCausalLM`（兼容旧
checkpoint 时为 `Qwen2ForCausalLM`），Talker 只派生 `LlamaForCausalLM`。MiniCPM-o
的差异通过 hook 叠加：Thinker 的外部 embedding overlay/hidden capture、Talker 的
condition projection/单码本 feedback/sample，以及 decoder context。不会实例化或派生
MiniCPM/Qwen Omni 整体模型。

调度层由公共实现持有：视觉与音频分别复用 `VisionEncoderHook`、`AudioEncoderHook`，
Token2Wav 复用 `AudioDecoderHook`，Talker Role 复用 `TtsSglangBackend`。因此动态 batch、
SGLang paged KV、History/RequestCache、codec chunk 排序和 decoder transport 不在本例重复
实现；本目录只提供 MiniCPM-o 正确性所需的模型 hook。


### 采样复现边界

请求中的 `sampling_seed`（Talker 默认从 `tts_sampling_params.seed` 取值，缺省为 42）
不单独保证重复输出。本仓库使用的 SGLang 只有在
`backend_params.enable_deterministic_inference: true` 时才将请求 seed 放入采样批次；
默认关闭时使用引擎普通随机采样。做版本对照时，应在两版的 Thinker、Talker 上同时
启用该选项，并设置相同的 `backend_params.random_seed`，再核对实际启动参数。
该设置可能改变执行内核，不能将其性能结果与默认模式直接比较。

这只控制 LLM/codec 采样。Token2Wav 的 flow 在初始化时创建非持久随机噪声，HiFT
也会生成随机声源/噪声；相同 codec 序列不保证 PCM 字节相同。排查 history 回归时，
应先比较完整文本、codec 序列和 chunk 顺序，再使用原音频质量评测。不要通过调整
参考答案或评分门限消除差异。

## 启动与请求

建议使用五个 GPU 做首轮正确性验证，每个模型角色独占一个设备。模型路径应是本地目录；
Hub ID 仍可用于 SGLang Thinker，但拆塔权重读取需要本地 checkpoint 文件。

```bash
bash omni_flow/examples/minicpmo_4_5/install.sh
export OMNI_FLOW_MODEL_ROOT=/path/to/MiniCPM-o-4_5
export OMNI_FLOW_MODEL_HIDDEN_SIZE=4096  # 以 checkpoint config.hidden_size 为准
bash omni_flow/examples/minicpmo_4_5/start.sh
```

文本请求：

```bash
bash omni_flow/examples/minicpmo_4_5/request.sh --text-only --text '介绍一下你自己'
```

图像理解并输出语音：

```bash
bash omni_flow/examples/minicpmo_4_5/request.sh \
  --image /path/to/image.jpg \
  --reference-audio /path/to/reference.wav \
  --text '描述图片'
```

Gradio：

```bash
bash omni_flow/examples/minicpmo_4_5/run_gradio_demo.sh
```

浏览器远程使用麦克风时仍需要 HTTPS，可设置 `GRADIO_SSL_CERTFILE` 和
`GRADIO_SSL_KEYFILE`，以满足浏览器麦克风的安全上下文要求。

## 正式 CI

准备 `ci/ci.yaml` 声明的权重、数据和 judge 环境后，从仓库根目录运行：

```bash
python -m omni_flow.ci examples --model minicpmo_4_5 \
  --suite realtime_cancel_stability --suite multimodal_quality \
  --suite multimodal_perf --suite audio_ab_quality \
  --tier manual --workload-profile release --defer-judges
```

`multimodal_perf` 的图像+音频及视频请求在生成原有评审 WAV 的同时，记录实际非空
PCM 首出 `audio_ttft_ms`、请求内块间隔均值/分位数、每块 PCM 时长和无额外预缓冲的
模拟播放停顿。原始时间戳与样本数保存在每请求 `client.json` 的 `audio_timing.chunks`。
首音频计时从 HTTP 发送前开始，不含本地请求编码；原有文本 TTFT/TPOT 仍单独保留。
只有一块音频时 TPOT 为 `null`，CI 保留间隔样本覆盖率，不补零；请求内分位数不能
解释为全部音频块的合并分位数。

release 的 mixed 调度下，这些音频指标用于诊断，不是独立 blocking gate。既有 ASR
精度门槛保留；`--defer-judges` 先留存同批 WAV，完成标准 deferred judge 和 resume
finalize 后才有最终结论。2026-09-13 的正式复测已通过 128 次取消/恢复及两组性能请求，
同批 20 个 WAV 通过原 ASR 门槛；取消批次 baseline 已更新。同配置再次运行两组性能
请求及其 20 个 WAV 的正式 ASR/finalize 也已通过。C8 音频间隔仍存在尾部停顿，
不据此更新音频时延 baseline 或放宽门槛。完整测量、精度结果及限制见
[`INCREMENTAL_INPUTS_CI_PART_A.md`](../../ci/INCREMENTAL_INPUTS_CI_PART_A.md)。

## V1 与 realtime transport 边界

- 支持 text/image/video/audio 输入，text 或 text+audio 输出。
- 普通 `send_request` 输出文本随 Thinker 流式返回；Thinker 按官方十 token
  文本窗口将已对齐的 token/hidden 分段交给 Talker。每个 Talker chunk 是一次有界
  `generate` 激活，并通过 session-owned history/KV 延续；只有最后一段关闭同一条
  decoder stream，因此音频无需等待全文结束。
  `/v1/realtime` 持续接收 `pcm_s16le/16kHz`，Silero VAD 将任意网络分包合并成完整用户
  utterance。可配置 prefill 周期默认一秒，每次只预填充累计快照，speech stopped 后才调用
  唯一一次正式 `send_request`。摄像头在浏览器限频、缩放并压成 JPEG，媒体前置组件使用
  `config.yaml` 中 `entry.realtime.video.provider=sampled_frames` 在本轮时间窗内去重并均匀
  抽取至多八帧；WebUI 可选提交版本化 canvas 特征，未提交时沿用原可选签名路径，仍限频和限制帧数。
  canvas 特征不等同旧 OpenCV JPEG/AREA 数值；此候选尚未通过数值和集成验收，见
  [部署与验证](../../deploy/realtime_media/README.md)。`webui/model.yaml` 保留采集与编码参数。系统 prompt 和参考
  音频使用 OpenBMB 官方中文语音助手模板，执行策略不下放到 WebUI。
- 视觉/音频塔与 Talker condition projection 支持跨请求动态 batch；Talker 使用 Omni Flow
  RequestCache/paged-KV。Token2Wav 的公开实现仍是可变状态对象，本例在每次调用前后交换
  请求私有的 Flow/HiFT cache，并在同一 decoder actor 内串行执行。
- 模型类只从 OpenBMB checkpoint remote code、基础 SGLang 和 Omni Flow 加载；语音解码只使用
  `stepaudio2-minicpmo` 提供的 `stepaudio2.Token2wav` 公共接口，不依赖额外
  Omni 推理框架。安装脚本使用独立 `.venv`，并以 `--no-deps` 安装该包，
  避免降级 SGLang 所需的 Transformers/SoundFile/Librosa。
- graph 已具备 history/KV prefix contract，但部署环境仍需要充足的 HBM global page pool；
  冷/热 prefix 数值一致性和真实模型 E2E 是上线前必测项。
- graph-call cancel 会中止当前激活并清理等待下一 bridge chunk 的 Talker/Decoder 状态。
  WebUI 每播完一个 PCM chunk 回传 `playback_step`；Entry 将它解析为模型生成的
  `thinker_step`/`talker_step`，保证 `response.cancelled` 先于 `drained`，下一轮从最后已播放
  边界继续。若尚未播放任何音频，则保留本轮用户输入并删除未听到的助手输出。
