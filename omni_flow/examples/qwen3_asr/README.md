# Qwen3-ASR 0.6B / 1.7B

This graph separates the Qwen3-ASR audio tower from the causal decoder. The
audio role dynamically batches variable-duration clips; `join_input` replaces
the single `<|audio_pad|>` source span with the exact number of encoder tokens.
The SGLang model overlays those rows through RequestCache while native text and
decode rows use the decoder embedding table.

The Qwen3-specific audio tower hook and token-length calculation live in
`role_impl/audio_encoder.py`. The shared compute layer loads the adapter from
the `audio_encoder.backend_params.hook_class` configured in `config.yaml`.
The HTTP/NDJSON graph-call hooks are provided by
`omni_flow/compute_flow/entry/entry.py`; this example only declares its API
type and delays the terminal response until optional alignment finishes.

Start 0.6B:

```bash
OMNI_FLOW_MODEL_ROOT=/models/Qwen3-ASR-0.6B \
  omni_flow/examples/qwen3_asr/start.sh
```

Start 1.7B:

```bash
OMNI_FLOW_MODEL_ROOT=/models/Qwen3-ASR-1.7B \
  omni_flow/examples/qwen3_asr/start.sh
```

Send a smoke-test request using the Qwen3-ASR reference audio bundled with
`sglang-omni`:

```bash
bash omni_flow/examples/qwen3_asr/request.sh
```

An audio path or URL and language can be provided explicitly:

```bash
bash omni_flow/examples/qwen3_asr/request.sh /data/sample.wav zh
```

Run the shared batching/concurrency smoke test with a local path or URL:

```bash
python omni_flow/examples/tools/asr_request_concurrent.py \
  --audio /data/sample.wav --requests 32 --concurrency 8 --language en
```

The RequestCache embedding width is derived from the checkpoint's nested text
configuration, so no model-size-specific hidden-size environment variable is
required.

Prefix-cache identity is separated from model input. Audio `joined_hash_ids`
differ from the audio-pad IDs consumed by model forward, so the graph binds the
global `kv_cache`. RequestCache keeps the real IDs unchanged, while the global
pool matches pages by audio content. Consequently, two WAV files with the same
audio-pad layout do not alias unless their content hashes match.

The default is near-greedy temperature `0.01`, matching the Qwen3-ASR reference;
pure `0.0` can terminate after the language prefix on small checkpoints.

## Web UI

Start the shared Web UI after the ASR service is ready:

```bash
bash omni_flow/deploy/webui/start.sh
```

The example-owned `webui/model.yaml` exposes two configuration-driven tabs:

- **Chat** uploads or records one complete clip and streams decoder text.
- **Realtime (VAD)** continuously records the microphone, submits a WAV after
  a pause, and queues later utterances while earlier segments are transcribed.

The realtime tab is VAD-segmented rather than a stateful streaming encoder.
Its energy, silence, minimum-duration, and maximum-duration thresholds are
configured in `webui/model.yaml`.

## Forced alignment

See [FORCED_ALIGNMENT.md](FORCED_ALIGNMENT.md) for the independent SGLang aligner, configuration, timestamp request fields, and validation commands.

## 本地 ForcedAligner 与数据集请求

`start.sh` 默认加载
`/mnt/dolphinfs/ssd_pool/docker/user/hadoop-efficient-llm/wangxinyu102/downloads/models/Qwen3-ForcedAligner-0.6B`。
ASR 模型仍由 `OMNI_FLOW_MODEL_ROOT` 指定；对齐器路径可通过
`OMNI_FLOW_FORCED_ALIGNER_MODEL_ROOT` 覆盖。

```bash
# 只检查 ASR/aligner 配置、分词文件及权重分片，不启动服务
bash omni_flow/examples/qwen3_asr/start.sh --check
# 前台启动，日志默认写入 example 下的 omni_flow.log
bash omni_flow/examples/qwen3_asr/start.sh

# 在另一个终端请求，默认返回毫秒时间戳
bash omni_flow/examples/qwen3_asr/request.sh /data/sample.wav en
REQUESTS=20 CONCURRENCY=8 bash omni_flow/examples/qwen3_asr/request_seedtts.sh
LANGUAGE=zh REQUESTS=20 bash omni_flow/examples/qwen3_asr/request_seedtts.sh
REQUESTS=87 CONCURRENCY=8 bash omni_flow/examples/qwen3_asr/request_librispeech.sh
```

两个数据集入口参考 `llama_asr` 的脚本：默认分别使用
`${DATA_ROOT}/seedtts/${DATASET_SPLIT}/audio` 和
`${DATA_ROOT}/librispeech-concat/${DATASET_SPLIT}/audio`，`DATA_ROOT` 默认为
`/mnt/dolphinfs/ssd_pool/docker/user/hadoop-efficient-llm/wangxinyu102/downloads/datasets`。
SeedTTS 的 split 默认随 `LANGUAGE=en/zh`，LibriSpeech 默认 `test_clean`。
导出目录的上一级须有 `manifest.jsonl`，每行包含 `sample_id`、`audio_path`、
`text`，可选 `target_text`，与参考脚本一致。

```bash
# 自定义本地导出数据集，可使用相同 manifest 格式评测其他音频集合
AUDIO_DIR=/data/my-dataset/audio REQUESTS=10 CONCURRENCY=1,4 \
  bash omni_flow/examples/qwen3_asr/request_seedtts.sh
# 使用 SeedTTS meta.lst；空 AUDIO_DIR 关闭默认导出目录
AUDIO_DIR='' bash omni_flow/examples/qwen3_asr/request_seedtts.sh --meta /data/en/meta.lst
# 从已有 ModelScope Arrow 缓存读取 LibriSpeech（默认离线）
AUDIO_DIR='' bash omni_flow/examples/qwen3_asr/request_librispeech.sh
# 显式允许客户端从 hub 加载数据
AUDIO_DIR='' DATASET_OFFLINE=0 bash omni_flow/examples/qwen3_asr/request_librispeech.sh
# 远程服务无法访问客户端文件时，改用 base64 音频传输
HOST=server-address AUDIO_TRANSPORT=data-uri \
  bash omni_flow/examples/qwen3_asr/request_seedtts.sh
```

`REQUESTS=0` 表示全量；`CONCURRENCY=1,2,4,8` 支持并发扫描。
还支持 `REPEATS`、`WARMUP`、`MAX_NEW_TOKENS`、`TIMEOUT`、`OUTPUT`、
`HOST`、`PORT`、`PYTHON_BIN`，附加 CLI 参数可直接传给脚本，详见 `--help`。
评测需要 `aiohttp`、`jiwer`、`openai-whisper`、`zhon`；hub 数据源另外需要
`datasets`，LibriSpeech hub 适配还需要 `evalscope` 及对应 hub 客户端。
本地导出目录不需要加载 hub 数据集。

结果默认保存在仓库根目录 `qwen3-asr-seedtts.json` 或
`qwen3-asr-librispeech.json`，逐样本记录识别文字、WER、延迟、
`timestamps` 和 `timestamp_unit`；`--save-raw-dir /data/results` 可额外保存 JSONL。
时间戳是对 **ASR 识别结果** 的对齐，不是数据集参考文本的对齐；WER 仅评估识别文字。
E2E 延迟与客户端 TPOT 估计包含末尾对齐等待。

仅运行 ASR 时，启动设置 `OMNI_FLOW_FORCED_ALIGNER_ENABLED=0`，请求设置
`RETURN_TIMESTAMPS=0`（Python 客户端也支持 `--no-return-timestamps`）。
启动脚本生成临时 YAML，不改写基础 `config.yaml`；直接使用其他启动入口时仍须自行开启对齐。
可通过 `OMNI_FLOW_ASR_CONFIG_PATH` 指定基础配置、
`OMNI_FLOW_ASR_RESOURCE_CONFIG` 指定资源配置，`REDIS_HOST/REDIS_PORT` 指定 Redis。
对齐器沿用基础配置的显存和上下文限制：单段最多 300 秒，另受 8192 token 容量约束；
超长样本需先切段，同卡运行的显存预算请在基础配置中调整。
