# SolarWM H3 实时相机与流式视频

独立的 SolarWM Stage2 SGF 接入。使用首帧、文本和可在线更新的相机条件，
每次提交 5 个 latent，经增量 VAE 解码后立即输出 H264 fragmented MP4。
它使用 SolarWM 的 Stage2 权重、相机 PRoPE 和 W6 raw KV；原
`minimax_h3_pipeline` 的联合音视频权重和大段续接模式仍使用原入口。
SolarWM 的固定 noised silence 仅作为模型条件，此入口输出**视频，无音轨**。

## 实时 graph 与角色

```mermaid
flowchart LR
  U[WebUI 首帧和文本] --> P[RequestParser]
  P --> E[Encoder: Qwen + 首帧 VAE]
  E --> D[Diffusion: SGF + W6 KV]
  D -->|5 latent / chunk| V[Decoder: 增量 VideoVAE]
  V -->|uint8 RGB / 时间戳| M[Muxer: H264 fMP4]
  M --> H[Entry: NDJSON]
  H --> B[WebUI: MSE 播放]
  M -.消费额度.-> A[Diffusion.acknowledge]
  A -.唤醒下一段.-> D
  B -->|键鼠状态 + 播放进度| C[独立 camera graph]
  C --> D
```

- `graph.py`：初始化只编码一次，后续保持 latent / RGB / 视频片段流动。
- `graph_camera.py`：直接调用 `Diffusion.update_camera`，与生成 graph 独立。
  控制与额度接口均设置 `keep_sequential_order=False`，避免等待生成结束。
- `roles.py`：五个独立推理 Role，加 Entry；Graph I/O／取消／准入复用
  `compute_flow/utils` 中的明确子模块，Muxer 和解码会话生命周期复用视频生成公共层。
- `conditions.py`：首帧、Qwen 条件、C2W 轨迹与预编码条件校验。
- `sampler.py`：项目内独立实现 SGF forward / schedule / raw KV，每段
  4 次去噪，再执行一次 clean KV commit；没有保留训练用 noisy exits 或整个输出历史。
- `camera.py`：线程安全的最新输入状态，单调控制序号、输入超时和播放进度限制。
- `decoder.py` / `pipeline.py`：请求级 VAE 重叠区与序号，保持官方 padding、
  blending 和尾帧裁剪；Decoder 不重新解码整个 latent 前缀。
- `media.py`：只做 H3 专属 RGB 后处理；通用 H264/fMP4 封装在
  `omni_flow/compute_flow/decoder/streaming_video/`，Muxer 无需保存整段视频。
- Compute Flow `utils.chunk_credits.ChunkCredits`：跨角色消费额度，最终由 Muxer 归还，包含尚未产出像素的
  VAE lookahead chunk。Diffusion 在额度耗尽时停止推进。
- `request.py`：仅解析 H3 请求字段；NDJSON 流顺序、终止／取消和本地片段保存
  复用 `compute_flow/entry/video_stream_client.py`。

SGF W6 causal KV、4-step/clean commit 和 H3 增量 VAE 仍保留在示例内：当前
`diffusion_v2` 的 rolling-window/sink 物理逐出与模型数值 parity，以及通用
`VaeDecoderRole` 对此类视频时间状态的接口尚未验证。不能把输出帧 buffer 的 ack
当作跨角色消费完成，也不能仅删除 Graph 中的 `Diffusion.acknowledge`。

默认资源配置使用两张 GPU：Encoder 与 Decoder 是**两个进程和模型 owner**，
共享 codec GPU；Diffusion 独占另一张 GPU，Muxer 使用 CPU。
BF16 首帧 VAE 与 FP32/FP16 autocast 解码 VAE 保留各自精度契约。
需要隔离编码与解码负载时，可以把 Encoder 放到独立 GPU。
当前配置只部署一组、每角色一个副本，DiT 为 SP=1；不要直接增加副本数，
多副本需要让控制 graph 和生成 graph 共用同一 generation 路由表。
Entry 最多准入 4 个视频会话，超额返回 HTTP 429；推理可以排队，但为相机控制
和消费确认保留通用 Role 执行容量，避免长请求占满所有槽位形成死锁。

## 启动

运行环境需要包含支持 MiniMax-H3 的 Diffusers、Transformers、FlashAttention、
PyTorch、safetensors，以及 OmniFlow 运行依赖和 PyAV/libx264。Stage2 LoRA
由本项目直接加载，不依赖 PEFT，也不会导入或执行 `SolarWM/` 仓库源码。

```bash
export SOLAR_H3_BASE=/path/to/MiniMax-H3
export SOLAR_H3_STAGE2=/path/to/SolarWM-h3-33B-sgf-stage2-158f
export SOLAR_H3_SILENCE=/path/to/h3_silence_153_158_170.safetensors
export OMNI_FLOW_PYTHON_BIN=/path/to/h3-environment/bin/python
bash omni_flow/examples/solar_h3_pipeline/start.sh
```

保持 Stage2 checkpoint 包完整；加载器核对 EMA、Stage2/W6 和 step=1200。
不同 checkpoint step 必须显式修改 `config.yaml` 的 `expected_step`。
SP=1 在 768p 下需要为约 33B 权重、LoRA 和 W6 KV 预留足够显存。
本实现没有宣称达到实时帧率，也没有把普通 H3 的 TP/量化配置套到 SGF 权重上。

## WebUI 交互

启动现有 `omni_flow/deploy/webui/start.sh`，连接该 Entry，打开
**Streaming Video** 页。输入提示词、上传首帧、勾选 Interactive camera 后生成。

- 聚焦播放器后，W/A/S/D 前后左右移动，Q/E 下降/上升；拖动调整 yaw/pitch。
- 新输入在下一个尚未开始的 SGF chunk 生效，已提交的 latent/KV/相机历史不可变。
  `earliest_chunk` 是从零开始的最早可能生效段，`progress.control_sequence`
  是该段实际使用的输入序号；VAE lookahead 还会增加可见画面的延迟。
- 每 100 ms 最多发送一次控制请求，不积压过期命令。松键、失焦或 750 ms 无
  新输入均停止移动。相机采用 OpenCV C2W 坐标：X 右、Y 下、Z 前。
- 浏览器播放进度限制模型最多提前约两段；暂停播放会在缓冲额度用完后暂停生成。
  未发送播放反馈的 CLI 客户端不启用播放节流。
- Stop 显式调用原生请求取消；WebUI 代理也在连接中断时请求取消。
  各 GPU worker 在安全点退出后才释放模型执行额度。
- 默认 158 帧，支持 22–9600 帧，1–60 FPS；输出几何遵循 checkpoint 的
  768×1344，结束时裁剪到精确请求帧数。这是有界会话，结束后可再启动。

取消 Interactive camera 后可以上传 `.npy` 固定轨迹，形状为
`[num_frames,4,4]` 的绝对 C2W 矩阵。在线控制与固定轨迹互斥。
WebUI 上传目录须对 Encoder 可见；默认部署使用当前共享文件系统。

## 原生客户端

```bash
"$OMNI_FLOW_PYTHON_BIN" \
  -m omni_flow.examples.solar_h3_pipeline.request \
  --prompt "Move through a sunlit room." --image first.png --camera camera.npy \
  --num-frames 158 --output-dir output/solar-h3

# 复用已保存的预编码条件，隔离编码与采样验证。
"$OMNI_FLOW_PYTHON_BIN" -m omni_flow.examples.solar_h3_pipeline.request \
  --condition-path /path/to/condition.safetensors --num-frames 158
```

客户端逐段保存无音轨 MP4 与 `events.jsonl`，不等待完整视频才返回。
请求 graph 名为 `generate_stream_video`，独立控制 graph 名为
`update_video_camera`。控制请求必须使用与生成不同的 `meta.session_id`，
并携带相同的 `generation_id`；Diffusion 通过 `generation_id` 查找活动生成。
复用生成 session 会触发框架默认的 `cancel_pre_call`，先取消正在生成的视频。
WebUI 自动创建独立控制 session；原生客户端也应为控制请求创建独立 session。
控制输入示例：

```json
{"name":"update_video_camera","meta":{"session_id":"your-control-session"},"input_params":{"camera_command":{"generation_id":"your-generation","sequence_no":12,"move":[0,0,1],"yaw":0.1,"pitch":0.0,"played_frames":34}}}
```

`yaw/pitch` 是绝对弧度，`move` 是按键方向的当前状态，不是增量位移。
过期/重复序号不更新相机；`played_frames` 是可选的已播放累计帧数。

## 视频协议与性能边界

WebUI 的 `POST /api/video/stream` 保留独立视频事件，不经过 Chat Completions
的文本/媒体聚合。内部复用 Entry 的图执行事件，OpenAI 适配层不暴露这些内部帧，
原生 finish 中重复保留的末条摘要，输出 `omni.video.stream.v1` NDJSON：

1. `started`：允许发送交互控制。
2. `progress`：已消费的 SGF chunk 和实际控制序号。
3. `segment`：base64 fMP4、真实 AVC MIME、单调 `sequence_no`、`frame_start`、
   `frame_count`、FPS。每片段都有初始化信息和关键帧，可单独解码。
4. `completed`：总帧数与片段数。
5. `finish`：原生 graph 确认结束；异常或缺失结束标记输出 `error`。

浏览器使用 MSE sequence 模式和连续时间戳追加片段，移除超过 10 秒的已播放
缓冲。首段延迟由浏览器单调时钟测量，包含上传、编码、去噪、传输与首次追加。
角色内部尚未给出跨机器时钟同步的延迟保证。

显存随 W6 KV 窗口而非已输出时长增长；初始噪声和相机元数据仍随请求长度增长，
这是保留 SolarWM 全量初始噪声 RNG 顺序的选择。每次只传输新 latent，RGB
转换成 uint8 后再经 MemoryManager 发送，像素传输字节数为 FP32 的 1/4。
CPU 分段编码复用不了上一段编码器的参考帧，因此比单个长 GOP 有额外码率/
初始化开销；这是可独立播放片段与低延迟之间的取舍。

## 验证

```bash
python -m pytest -q \
  omni_flow/examples/solar_h3_pipeline/tests \
  omni_flow/deploy/webui/test_video_api.py
```

覆盖：4-step RNG/KV commit 的确定性、27 种 VAE 长度/分块组合、
首段提前解码、有界队列、跨角色额度、在线相机序号、取消/闲置状态清理、
真实 PyAV H264 解码、graph 编译以及 WebUI 代理协议。
这些轻量测试使用替代模型/temporal kernel，不能替代真实 checkpoint 的画质验证。
`tests/browser_stream.mjs` 可用 Playwright 和 `VideoSegmentEncoder` 产出的 JSON
片段数组测试实际浏览器播放、键鼠和 Stop；通过环境变量
`PLAYWRIGHT_MODULE` / `CHROMIUM_EXECUTABLE` 指定已安装的浏览器环境。
