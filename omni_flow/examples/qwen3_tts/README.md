# Qwen3-TTS

This example serves Qwen3-TTS 0.6B/1.7B with the shared native
`SglangBackend` TTS flow.

The graph runs directly without an external `embedding_lookup` / `prepare_conditioning` RPC:
`parse_request -> generate -> decoder`.

Native Rust `entry.parse_request` tokenizes the text and builds reversible
packed `(text_id, codec_id)` prompt tokens (including the CustomVoice speaker
codec token). Talker prefill `forward` composes all text, codec, and speaker
embeddings directly on GPU with zero D2H/H2D roundtrips.
There is no session history or external KV pool.

`role_impl/modeling.py` supplies SGLang's native model hooks. Prompt
preprocessing retains the official layout but exports only speaker/reference
rows; `model.sample()` samples the semantic token, runs the subtalker predictor, writes
`audio_codes`, and returns the feedback embedding for the next AR step.
The official speech tokenizer remains in the batched audio decoder role.

## Decode performance defaults

The CUDA deployment example targets concurrency 16. Talker and audio decoder
capture every batch size from 1 through 16. The predictor prewarms its default
sampled signature before outer graph capture and pads eligible live batches to
the smallest configured bucket. Mixed sampled/greedy batches, overlap scheduling,
and tensor parallel predictor execution retain the eager fallback. Startup fails
explicitly if required predictor prewarming fails.

The default Talker settings are `stream_interval: 24` and
`mem_fraction_static: 0.6`.
The decoder uses batch size 16, 16 frames of left context, and graph windows
of 25 and 41 frames. Repetition penalty is still applied exactly once.

These are throughput-oriented defaults, not a guarantee for every GPU: dense
graphs increase startup time and retained GPU memory, a larger stream interval
can increase first-chunk latency, and shorter decoder context can change chunk
boundary audio. Validate streaming latency and audio quality for your checkpoint;
reduce graph buckets/batch size or restore longer context when appropriate.
Changing context also requires updating the decoder graph windows; unmatched
windows use eager execution. L2/L3 tiering settings are unchanged.

`spawn_compat/sitecustomize.py` applies the Transformers 5.x shim and registers
`Qwen3TTSConfig` during Python startup. This is required because each SGLang
scheduler is a fresh interpreter: it unpickles `qwen_tts` classes and reads the
checkpoint through `AutoConfig` before normal model initialization runs. The
compatibility path is scoped to this example by `start.sh`.

Run:

```bash
bash omni_flow/examples/qwen3_tts/install.sh
bash omni_flow/examples/qwen3_tts/start.sh
```

The example installer installs a rootless SoX binary when the system command
is unavailable. Core Omni-Flow installation does not require this optional
audio tool.

Send a smoke-test request from another terminal:

```bash
bash omni_flow/examples/qwen3_tts/request.sh \
  "你好，欢迎使用 OmniFlow。" /tmp/qwen3_tts.wav
```

The endpoint defaults to `127.0.0.1:8182`. Override it with
`OMNI_FLOW_TTS_HOST` / `OMNI_FLOW_TTS_PORT`; voice, seed and generation
controls use the corresponding `OMNI_FLOW_TTS_*` environment variables.
Ordinary requests reserve up to 512 codec tokens (about 42 seconds at 12 Hz)
so concurrent synthesis does not over-reserve the talker KV cache. Set
`OMNI_FLOW_TTS_MAX_NEW_TOKENS` explicitly for longer uninterrupted speech;
`long_request.sh` keeps the 2048-token long-form budget.

For a long, continuous codec-token raw PCM stream:

```bash
bash omni_flow/examples/qwen3_tts/long_request.sh /tmp/qwen3_tts.pcm
ffplay -f s16le -ar 24000 -ac 1 /tmp/qwen3_tts.pcm
```

`initial_codec_chunk_frames` controls the first decoder chunk. Qwen enables
`align_initial_codec_chunk_to_grid`: an 8-frame first chunk is followed by
17 frames, then 25-frame chunks, preserving the original decoder window boundaries
and bounded left context. The default first chunk is 8 frames. To use a full
25-frame first chunk, set `OMNI_FLOW_TTS_INITIAL_CODEC_CHUNK_FRAMES=25` with
`request.sh`. A request value of `0` follows the backend default. Validate full
audio quality and latency with the selected
decoder graph windows before changing CI defaults. `long_request.sh`, the WebUI,
and CI keep punctuation within one talker generation and decoder stream.
Sentence/clause splitting remains an explicit fallback for prompts that cannot fit
the model context; each segment is a new generation and may introduce a
voice/prosody boundary. `/webui/config` exposes
built-in speaker, language, task-template, long-text and sampling controls.
The loaded Qwen checkpoint must support the selected `CustomVoice` or
`VoiceDesign` task.

### 可复现的 release CI 预热

默认开启 `enable_deterministic_inference`，并显式将 talker 的 `cuda_graph_bs` 设为 1～16，覆盖当前最大并发。码本预测器要求精确批大小，主干图的 padding 不会替它覆盖 3、5、6、7 等批大小；缺失时会回退逐层执行。修改最大并发时需同步检查这份有限的图列表。确定性设置不能替代完整音频质量检查，CI 仍执行短句转写和长文本 A/B 门禁。

质量和性能任务按顺序执行。性能测量前固定运行 16 次预热，以 C8 分两批完成；两批全部结束且成功后，才启动 N16/C8 的计时请求。预热使用固定 prompt 目录的前 16 条，显式测量已预热输入的延迟，不能与冷输入或历史 mixed 调度的 baseline 直接比较。`performance.json` 保留每次预热结果、并发数和排除计时的声明，CI 要求恰好 16 次成功、并发为 8。

历史 codec KV 可重算，默认不保留 CPU 后备层，以免连续运行将换页成本混入测量。修改预热规则后需先完整执行并通过质量裁判，再对齐带有 `warmup_policy` 的性能 baseline，并使用新的服务进程完整复跑验证；不能只挑选单次较快结果更新 baseline。
