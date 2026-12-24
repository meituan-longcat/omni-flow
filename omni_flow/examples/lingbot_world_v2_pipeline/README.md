# LingBot World V2 14B 流式交互视频

这是 `lingbot-world-v2-14b-causal-fast` 的 OmniFlow 视频流式入口。首帧和文本只编码一次，
DiT 按 4 latent 一个 chunk 推进；每个 chunk 执行 4 次 distilled 去噪和一次 clean KV
commit，随后由有状态 Wan 2.1 VAE 只解码新增 latent，并立刻输出独立可播放的 H264 fMP4。
此入口只有视频，不生成音频，也不等待全片完成后合并 MP4。

运行时仅从模型目录读取权重、配置与 tokenizer；不会把仓库根目录的
`lingbot-world-v2/` 加入 `PYTHONPATH`，也不会 import 它。checkpoint 兼容模型定义放在本示例
的 `modeling/` 下，适配自公开 HF 参考实现，许可和归属见 `UPSTREAM_LICENSE.txt`。

## Graph

```mermaid
flowchart LR
  P[RequestParser] --> E[Encoder: UMT5 + anchor VAE]
  E --> D[Diffusion: 4-step causal-fast + KV]
  D -->|4 latent| V[Decoder: causal incremental VAE]
  V -->|RGB frames| M[Muxer: H264 fMP4]
  M --> H[Entry: NDJSON stream]
  M -.chunk credit.-> D
  B[WebUI keyboard/mouse] -->|independent control graph| D
```

默认两张 GPU：Encoder 与 Decoder 分时共享一张，14B DiT 独占一张。默认相机窗口是
18 latent、sink 是 6 latent，与官方 causal-fast 示例一致。交互控制在下一个尚未开始的
chunk 生效；播放器反馈会限制模型最多领先约两个 chunk，避免一次性生成完未来轨迹。

有界 worker、跨角色 credits、Graph I/O 和取消／admission 复用
`omni_flow/compute_flow/utils/` 的独立子模块；解码会话清理、通用视频 Muxer 和
H264/fMP4 封装复用 `omni_flow/compute_flow/decoder/streaming_video/`。`media.py` 仅保留 LingBot
专属像素归一化。4-step causal KV clean commit 和增量 Wan VAE 仍保留模型专属
路径；在 `diffusion_v2` rolling/sink 与通用 VAE 视频时序完成数值对照之前不替换。
Graph 的 `acknowledge` 是 Muxer 完成后的跨角色反馈，不等同于输出 frame ack。
`request.py` 只解析 LingBot 的输入字段，NDJSON 终止／取消和片段保存复用
`compute_flow/entry/video_stream_client.py`。

## 启动与请求

```bash
export LINGBOT_WORLD_V2_MODEL=/mnt/dolphinfs/ssd_pool/docker/user/hadoop-hldy-nlp/IA/xiaobin14/models/robbyant/lingbot-world-v2-14b-causal-fast
bash omni_flow/examples/lingbot_world_v2_pipeline/start.sh

python -m omni_flow.examples.lingbot_world_v2_pipeline.request \
  --prompt "A serene lakeside scene, camera moves forward." \
  --image lingbot-world-v2/examples/03/image.jpg \
  --action-path lingbot-world-v2/examples/03 --num-frames 81
```

使用在线控制时以 `--interactive` 替换 `--action-path`。生成客户端启动后会打印
`generation_id`，可在生成期间发送一次或连续发送相机输入：

```bash
python -m omni_flow.examples.lingbot_world_v2_pipeline.control \
  --generation-id <上一步打印的 ID> --sequence-no 1 \
  --move 0 0 1 --yaw 0.15 --pitch 0 --played-frames 0
```

控制 graph 名为 `update_lingbot_world_camera`，字段为 `generation_id`、单调
`sequence_no`、`move[3]`、绝对 `yaw/pitch`，以及可选 `played_frames`。控制 graph
必须使用与生成不同的 OmniFlow session；`control.py` 默认每次创建独立 session，模型内部以
`generation_id` 路由到活动生成。若复用生成 session，框架的 `cancel_pre_call` 语义会先终止生成。
生成 graph 名为 `generate_lingbot_world_stream`。

输出目录包含按到达顺序编号的无音轨 MP4 片段和 `events.jsonl`。模型的原生显示帧率为
16 FPS；任意请求帧数会向上补齐到 4-latent chunk，VAE 末尾严格裁剪回请求帧数。

## 验证

```bash
python -m pytest -q omni_flow/examples/lingbot_world_v2_pipeline/tests
```

真实权重测试会额外核对 8 个 transformer shard、首段时延、总吞吐和分段可解码性。
这是非商业、署名、相同方式共享模型代码的适配，使用与再分发须遵守附带许可。
