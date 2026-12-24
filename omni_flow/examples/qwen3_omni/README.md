# Qwen3-Omni on Omni Flow

This example migrates `Qwen/Qwen3-Omni-30B-A3B-Instruct` as an explicit
multistage graph. Omni Flow owns its external encoders, global history/KV
pages, Talker execution, dynamic batching and streaming audio decoder.

## Capability analysis

The existing `examples/**/graph*.py` definitions collectively provide the
building blocks needed by Qwen3-Omni:

| Graph capability | Qwen3-Omni use |
|---|---|
| `inputs_or` + `activate_by_count` multimodal join | Interleave text, image, video and audio in original prompt order |
| Dynamic-batched encoder roles | Batch heterogeneous image/video tower work and variable-length audio tower work |
| `GlobalParameters` history + KV | Session history, content-page prefix matching, KV reuse and copy-on-write decode seam |
| Multi-output generation | Stream text and the minimal request-varying Talker bridge |
| Multiple decoder branches | Thinker text branch and Talker/Code2Wav audio branch |
| Streaming audio decoder state | Retain 25 codec frames of causal context and emit only new PCM |
| Framework stream completion | Text-only and text+audio streams close without a model-specific finish expression |
| Session load balance | Keep request history and request-local streaming state consistently routed |

The runtime uses the checkpoint's Transformers-native vision, audio, Talker
and Code2Wav modules. The Thinker is derived only from the generic pure-text
Qwen3 MoE class; the example layer adds external embedding, mRoPE and
deepstack inputs without embedding multimodal towers inside the LLM role.

## Graph definition

```text
OpenAI request
  -> Thinker.parse_request
       -> VisionEncoder(image/video, dynamic batch) --+
       -> AudioEncoder(audio, dynamic batch) ---------+-> Thinker.generate
       -> final text facet ---------------------------+   assemble + decode
                                                        thinker_history_info
                                                        thinker_kv_cache
                                                        /             \
                                               text deltas       explicit bridge
                                                                       |
                                                                       v
                                                        Talker.generate
                                                        -> assemble bridge frame
                                                        -> model.forward
                                                        -> hidden projection
                                                                       |
                                                   talker_history_info / talker_kv_cache
                                                                       |
                                                               16 RVQ codebooks
                                                                       |
                                                                       v
                                                             Code2Wav.decode
                                                                       |
                                                                    PCM deltas
```

The graph deliberately has no opaque `TalkerBridge`. The following fields are
visible on the edge:

- prompt IDs, complete prompt embeddings, and packed mRoPE;
- generated Thinker token IDs;
- sequence number, final marker and generation ID;
- Talker sampling limits/options and request metadata.

Generated-token embeddings and fixed TTS BOS/EOS/PAD embeddings do not cross
the role boundary. Talker loads them from the checkpoint and caches them on its
own device. Bridge phase is derived from sequence/final metadata. Prompt state
is carried only by sequence zero; later frames contain only ordered token
deltas and the final marker.

## Prefix-cache contract

Thinker and Talker are different autoregressive models and declare independent
physical resources. `equivalent` maps those resources to the canonical
compute-flow capabilities expected by each backend:

```python
thinker_history_info = GlobalParameters(equivalent="history_info")
thinker_kv_cache = GlobalParameters(equivalent="kv_cache")
talker_history_info = GlobalParameters(name=TALKER_HISTORY_INFO, equivalent="history_info")
talker_kv_cache = GlobalParameters(equivalent="kv_cache")

thinker.generate(
    ..., global_parameters=[thinker_history_info, thinker_kv_cache],
    config={"assemble_input": True},
)
talker.generate(
    ..., global_parameters=[talker_history_info, talker_kv_cache],
    config={"assemble_input": True},
)
```

Both roles use the common public `generate` interface. Session admission covers
input assembly, history/KV preparation, model execution and finalization.
Thinker stages logical history and content-matches `kv_cache` inside that call.
RequestCache additionally preserves
dense multimodal embeddings, packed three-axis mRoPE and deepstack rows, so a
warm prefix is numerically equivalent to a cold prefill. HTTP callers reuse a
prefix by sending the same `session_id`.

For an external session `S`, every role retains `S`. Talker bridge chunks use
`SessionLoadBalance`: each chunk is a bounded activation, and same-session
ordering makes the committed Talker history/KV the handoff to the next chunk.
Storage and lifecycle
identity use the model-owned physical parameter names, so the two cache layouts
cannot alias. Subscriber discovery groups parameters by their actual consumer
role set; Thinker pages are therefore preloaded only to Thinker and Talker pages
only to Talker without manufacturing derived session IDs.

Talker `generate` validates and accumulates bridge frames, then assembles the
first ready chunk with the common input assembler. Typed Thinker token IDs,
raw Thinker hidden states, codec conditions, input modes and mRoPE rows remain
available to history/KV preparation and recomputation. The same activation
invokes SGLang through the common generation lifecycle. Later activations
resolve their actual history boundary after the preceding segment completes.
The Talker model's `forward`
projects raw Thinker hidden states and combines text/codec embeddings according
to those input modes. A later chunk or turn resumes from the same paged history
and `talker_kv_cache`; no separate merge node, live-input RPC, or graph-wide
activation mode is required.

## Runtime behavior

1. The parser normalizes OpenAI messages and output `modalities` (`text`,
   `audio`, or both).
2. Encoder hooks run list-batched forwards and publish exact grid/audio length
   metadata for Qwen3-Omni mRoPE.
3. The Thinker uses external tower embeddings, deepstack rows and
   content-addressed history/KV, then emits generated token IDs for Talker.
4. Talker `generate` accepts incremental bridge frames and assembles the first
   ready chunk with the common input assembler inside its session lease.
   That same activation runs the semantic autoregressive loop; model `forward`
   performs the HF-parity Thinker-hidden projection. The main Talker KV is
   paged and published through `talker_kv_cache`; the short residual-code
   predictor remains request-local. Generation starts after the configurable
   initial token threshold. Each later Thinker chunk activates one bounded
   Talker decode, which resumes from the session's Talker history/KV at its
   `H=K+1` autoregressive seam. No first-frame owner, live-input RPC, or
   model-specific graph finish edge is needed.
5. Code2Wav batches equal-shaped windows, retains 25 left-context codec frames
   per request and returns 24 kHz float PCM chunks.
6. `/v1/chat/completions` returns ordinary text plus WAV base64 for a
   non-stream request. Streaming uses SSE; text is in `delta.content`, audio is
   incremental PCM16 in `delta.audio`.

Audio latency is measured from HTTP dispatch to the first nonempty PCM event;
audio TPOT is the interval between subsequent nonempty PCM events. The benchmark
client supports `--stream` and writes `reply.timing.json` beside `reply.wav`,
including individual chunk sizes, arrival times and simulated playback stalls
with no extra prebuffer. Text arrival is recorded separately.

Per-request `input_extra_infos` can set `codec_chunk_frames`,
`talker_bridge_chunk_tokens`, `talker_bridge_initial_chunk_tokens`, and
`talker_sampling_params.stream_interval`. The initial bridge defaults to the
ordinary bridge size and applies only once. The existing
`tts_request.initial_codec_chunk_frames` override likewise applies once across
all bounded Talker activations. Preserve enough startup audio to cover the next
activation: smaller first chunks can improve TTFT while causing playback stalls.
Decoder CUDA Graph windows must include the startup windows as retained codec
context grows, as well as the steady `25 + codec_chunk_frames` window.

The measured C1 streaming candidate uses these request overrides:

```json
{
  "talker_bridge_initial_chunk_tokens": 8,
  "talker_bridge_chunk_tokens": 32,
  "codec_chunk_frames": 2,
  "talker_sampling_params": {
    "temperature": 0.9,
    "top_p": 1.0,
    "top_k": 50,
    "repetition_penalty": 1.05,
    "stream_interval": 1
  }
}
```

Pass this object as `input_extra_infos` with `stream: true`. Two codec frames
contain about 160 ms of PCM (the first chunk is 136.875 ms). The H20-3e
measurements also used native FA3 for Thinker/Talker, OMP/MKL threads set to 1,
and decoder graph coverage for the growing two-frame windows through 26 plus
the steady 27-frame window. Request overrides alone do not reproduce those
deployment settings. The default config now includes FA3 and the verified decoder
windows. The `streaming_audio` CI suite owns the C1 overrides and OMP/MKL1;
ordinary requests retain their existing chunk defaults. See the C1 evidence in
[`INCREMENTAL_INPUTS_CI_PART_A.md`](../../ci/INCREMENTAL_INPUTS_CI_PART_A.md).

Talker captures LAST hidden states locally for its residual-code predictor.
It does not request those states in the SGLang response, which would copy and
repeatedly transmit an unused cumulative CPU list. The server's hidden-state
graph capability remains enabled. CPU ID/hash sequence processing is unchanged.

## Realtime modes

Realtime transport capabilities are advertised by `webui/model.yaml`; model
behavior and backend policy are owned by `entry.realtime` in `config.yaml`:

- `segmented_http`: a browser VAD provider records an utterance and submits a
  normal chat turn. `browser_rms_vad` remains available for existing models.
- `websocket_turns`: the browser continuously sends PCM16 to the deployment
  media preprocessor. It selects the registered native VAD from `config.yaml`;
  Qwen3-Omni defaults to `auto` (TEN when available, otherwise Silero). The
  preprocessor submits complete segments and selected frames to Entry. Entry
  owns turn/graph/playback policy and preserves one graph `session_id` across
  turns. Thinker and Talker retain separate history/KV namespaces.
- `full_duplex`: continuous frames bypass turn segmentation and go directly to
  a frame-clocked graph such as PersonaPlex. This is a transport capability,
  not a special VAD value.

The deployment media preprocessor applies VAD segmentation and the shared Rust
Sampler before Entry. WebUI optionally supplies versioned canvas luma features
for near-duplicate detection; raw clients without features retain the original
optional-signature path with fps, capacity and per-turn frame limits. Canvas
features differ numerically from the former OpenCV JPEG/AREA features; no equality
is claimed. See [media deployment and validation](../../deploy/realtime_media/README.md).

The native VAD-only component requires an explicit hashed deployment manifest
(`OMNI_FLOW_REALTIME_MEDIA_MANIFEST` or `vad.native_assets`). It uses the original
Silero/TEN numerical assets and shared native executor, with no OpenCV build or
Python request callback. Custom runtime providers require verified native
bindings. The new composition is a static candidate pending native inference,
video-selection comparison and integration CI; previous provider evidence does
not validate it.

The realtime WebSocket emits `session.created`,
`input_audio_buffer.speech_started/stopped`, `response.text.delta`,
`response.audio.delta` (PCM16), `response.done` and cancellation/error events.
`input_audio_buffer.committed` acknowledges capture, while
`input_audio_buffer.drained` guarantees the queued final response has finished
before WebUI closes the socket. New speech can cancel an active graph call for
barge-in while capture continues.

While a VAD utterance is active, the optional `entry.realtime.prefill` policy sends
replaceable `only_prefill` graph calls from Entry. `interval_ms`, audio growth,
sampled-image count/growth and the per-turn cap are configured in
`config.yaml`. Every provisional request starts at the last committed
conversation `step`; VAD stop cancels any in-flight provisional call and the
final decode replaces the same suffix, reusing content-addressed KV pages
without appending duplicate user turns. Output PCM chunks carry a generation,
sequence and cumulative sample cursor. WebUI acknowledges a chunk only after
Web Audio finishes it. Talker also attaches its native text-feedback position;
Entry maps that position to an absolute Thinker token step and accepts only
server-published audio-sequence checkpoints. Barge-in therefore fences stale
output and rolls history back to the last fully played safe token (or to the
completed user-prefill boundary if no audio played). This is conditioning
alignment rather than phoneme forced alignment, so
`playback_alignment_lag_tokens` keeps a configurable conservative tail.
`playback_codec_chunk_frames` controls the acknowledgement/decoder-call
trade-off for realtime only; ordinary TTS retains its normal chunk size.

For responsive barge-in, `realtime.vad.client_barge_in` in `webui/model.yaml`
controls the browser-side fast stop gate. The default `client_energy` policy
requires playback-reference-aware browser RMS confirmation after the media preprocessor VAD
nominates speech, preventing speaker echo and phone noise from cancelling a
response. The gate is active only while PCM is
queued, immediately stops Web Audio and sends a generation-scoped
cancellation. It does not create or commit turns; the TEN/Silero server VAD
configured under `entry.realtime.vad` remains authoritative for speech
segmentation, pre-roll and the audio ultimately sent to the model.

The official Qwen voice-interaction system prompt is also under
`entry.realtime.instructions`. It is applied by Entry to every graph turn and
is not returned by `/webui/config` or replaceable by a normal browser
`session.update`.

## Start

The default resource layout uses two GPUs: Thinker and Talker each own a base
bundle, while the external towers and Code2Wav are co-located in later resource
layers.

```bash
export OMNI_FLOW_MODEL_ROOT=/path/to/Qwen3-Omni-30B-A3B-Instruct
bash omni_flow/examples/qwen3_omni/start.sh
```

Text + audio request:

```bash
bash omni_flow/examples/qwen3_omni/request.sh
```

The script sends two text+audio turns with one `session_id`, saves and
validates both WAV responses, and therefore also exercises multi-turn prefix
cache reuse. Its URL, prompts, session, voice, token limit and output directory
can be overridden with `OMNI_FLOW_QWEN3_OMNI_*` environment variables.

Equivalent single request:

```bash
curl http://127.0.0.1:8181/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen/Qwen3-Omni-30B-A3B-Instruct",
    "session_id": "demo-session",
    "messages": [{"role": "user", "content": "请简单介绍你自己"}],
    "modalities": ["text", "audio"],
    "voice": "Ethan",
    "stream": false
  }'
```

Multimodal content uses the standard OpenAI content-part forms supported by
the checkpoint processor (`text`, `image_url`, `video_url`, and audio input
parts). Set `modalities: ["text"]` to bypass Talker and Code2Wav.

## Verification

CPU-only contract tests do not load checkpoint weights:

```bash
pytest -q omni_flow/examples/qwen3_omni/tests
```

GPU end-to-end validation requires the Omni Flow environment, its base SGLang
dependency, a compatible Transformers build and the Qwen3-Omni checkpoint.


The standard streaming flow runs real image and audio together, excludes a warmup,
retains every WAV and its generated text for ASR alignment, and measures audio
TTFT, mean chunk interval, per-request tail intervals and simulated playback
stalls. It uses a separate deployment group so other suites cannot change its
single-request workload:

```bash
bash omni_flow/ci/run_ci.sh release --model qwen3_omni --suite streaming_audio
```

`quick` runs the same flow with four measured requests; `release` uses sixteen.
Labeled multimedia accuracy and multi-turn checks remain in `combined_quality`.
Baseline updates use the shared `--update-baselines` transaction after all
selected checks and deferred judges pass. Audio alignment alone does not replace
semantic accuracy or naturalness evaluation.

## History capacity for retained sessions

History remains available across requests; request completion does not expire it.
`recomputable=false` means a required missing page is an error, not that the
allocator forbids eviction. Active readers and session references still protect
pages. Retention must fit the configured physical capacity.

Use `QWEN3_OMNI_CONFIG_PATH=/absolute/path/config.yaml` to run a copy of the
example configuration with `thinker.backend_params.history_info_page_count`
set explicitly. This example sets Thinker to 8,192 pages (524,288 tokens)
and Talker to 16,384 pages (1,048,576 tokens), matching the master history
capacities. These Host retention budgets do not cap the automatically sized
GPU KV pools. Size them for retained sessions and schema bytes; increasing
GPU memory must not implicitly multiply the Host allocation. Other callers
that omit this option still use the backend default of 16 times KV pages.
Count each independent retained session, warmup, and active-request headroom.
For the measured image/audio/video fixture, Thinker used about 52 history pages
per request; 1,000 retained requests therefore need more than 52,000 pages.
The 1K validation configuration uses 57,344 Thinker pages with unchanged model,
input, output and concurrency settings. This is a workload capacity budget,
not a promise of unbounded retention or restart recovery.

With page size 64, hidden size 2,048 and three deepstack outputs, the declared
Thinker fields consume about 1 MiB per history page across all field pools
(roughly 56 GiB at 57,344 pages). Model weights, Talker history, temporary
buffers and metadata require additional host memory. The validation report
records actual peaks and results; capacity configuration alone is not a pass.

## OmniBench

The shared OmniBench plugin evaluates raw images and complete audio with text
questions and four choices. It never supplies the annotated transcripts or
captions. The default `speech` subset selects human speech (771 local samples).
`speech-image` and `speech-audio` run those same questions with one modality omitted.
The upstream Parquet split is named train; this is a source filename, not the
evaluation selection. Full-dataset `train` modes remain available explicitly.
Each question uses an independent request/session, not cumulative conversation.

Start this example with `bash omni_flow/examples/qwen3_omni/start.sh`, then run:

```bash
bash omni_flow/ci/benchmark/omnibench/run.sh \
  --backend openai --split speech \
  --url http://127.0.0.1:8181/v1/chat/completions \
  --served-model Qwen/Qwen3-Omni-30B-A3B-Instruct \
  --graph-name chat --output-modality text \
  --concurrency 8 --prewarmup 8 --warmup-concurrency 8 \
  --result-dir /tmp/qwen3-omni-omnibench
```

Use `--limit 8` for a smoke run; omit it for the full speech subset. Set
`--data-root` or `OMNI_FLOW_BENCHMARK_DATA_ROOT` to the parent of `OmniBench/`.
Repeat with `--split speech-image` and `--split speech-audio`, using separate result
directories. JSONL records retain predictions and correctness; summary JSON
reports rule accuracy and latency. This is a local deterministic scoring
protocol, not a claim of an official leaderboard result.

The `omnibench` CI suite runs all three settings sequentially, each at concurrency
8 with eight warmup requests excluded from measurement. Release runs all speech
samples. This suite tests performance, with no accuracy evaluator:

```bash
bash omni_flow/ci/run_ci.sh release --model qwen3_omni --suite omnibench
```

CI gates request throughput, E2E latency (p50/p95/p99), TTFT, request success and
completion rates. Choice-answer scores in the runner artifacts are diagnostic
only and do not affect CI. TPOT remains diagnostic because single-letter answers
may have fewer than two generated tokens. Missing performance baselines are
recorded on the first run; regression comparison starts after a baseline is
reviewed and promoted through the existing CI baseline workflow. No baseline
was created or changed by this integration. The source registry retains its
pending license review status.

The adapter is adapted from reference branch
`develop/improve_Qwen3_omni_demo_develop` at `24e851bc`; its speech-only default is preserved.
Legacy audio-output overrides and audio-truncating multiturn harness are not used.

DeepSeek and Qwen3-VL; Qwen3-Omni is outside that delivery scope.
