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
       -> AudioEncoder(audio, dynamic batch) ---------+-> Thinker.join_input
       -> final text facet ---------------------------+      |
                                                             | thinker_history_info
                                                             | thinker_kv_cache
                                                             v
                                                        Thinker.generate
                                                        /             \
                                               text deltas       explicit bridge
                                                                       |
                                                                       v
                                                     Talker.generate
                                                     +-----------------------+
                                                     | first bridge chunk:   |
                                                     | process.join_input    |
                                                     | -> typed history_info |
                                                     |                       |
                                                     | every ready chunk:    |
                                                     | SGLang generate       |
                                                     | -> model.forward      |
                                                     | -> hidden projection  |
                                                     +-----------------------+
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
talker_history_info = GlobalParameters(equivalent="history_info")
talker_kv_cache = GlobalParameters(equivalent="kv_cache")

thinker.join_input(..., global_parameters=[thinker_history_info])
thinker.generate(
    ..., global_parameters=[thinker_history_info, thinker_kv_cache]
)
talker.generate(
    ..., global_parameters=[talker_history_info, talker_kv_cache]
)
```

Thinker `join_input` appends logical history to `history_info`; Thinker
`generate` content-matches `kv_cache`. RequestCache additionally preserves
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

Talker `generate` is the model-local adapter for the expanded graph edge. On
the first ready bridge chunk it invokes the shared `process.join_input`; that
common implementation performs rollback/content matching and atomically
persists typed Thinker token IDs, raw Thinker hidden states, codec conditions,
input modes and mRoPE rows in `talker_history_info`. Every ready chunk then
invokes the common SGLang generation path. The Talker model's `forward`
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
4. Talker `generate` validates and aggregates bridge frames. Its first ready
   chunk delegates history assembly to the common `process.join_input`; model
   `forward` performs the HF-parity Thinker-hidden projection. Each ready chunk
   delegates its semantic autoregressive loop to the common SGLang backend. The main Talker KV is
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

## Realtime modes

Realtime transport capabilities are advertised by `webui/model.yaml`; model
behavior and backend policy are owned by `entry.realtime` in `config.yaml`:

- `segmented_http`: a browser VAD provider records an utterance and submits a
  normal chat turn. `browser_rms_vad` remains available for existing models.
- `websocket_turns`: the browser continuously sends PCM16. The Entry selects a
  registered server VAD provider from `config.yaml`; Qwen3-Omni defaults to
  `auto` (TEN VAD when
  its native runtime can load, otherwise Silero v6) and preserves
  one graph `session_id` across all detected turns. Thinker and Talker retain
  separate history/KV namespaces and reuse every complete matching cache page.
- `full_duplex`: continuous frames bypass turn segmentation and go directly to
  a frame-clocked graph such as PersonaPlex. This is a transport capability,
  not a special VAD value.

The selected server VAD is the first realtime layer (speech start/stop,
pre-roll, silence and duration bounds). `VideoFrameSampler` is an independent second layer: it
rate-limits JPEG frames, removes near-duplicates and uniformly caps the frames
attached to each detected utterance. Both layers are configured separately,
so another VAD or sampling provider can be registered through
`register_vad_provider` / `register_video_sampler_provider` without changing
the WebSocket protocol or graph.

Both Python packages are declared in the project's `setup.py`. On Linux x64,
TEN VAD's prebuilt library additionally requires the OS package that provides
`libc++.so.1` (for example `libc++1` on Debian/Ubuntu). If that native runtime
is absent, `auto` falls back to Silero without changing the session protocol.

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
requires playback-reference-aware browser RMS confirmation after Entry VAD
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
curl http://127.0.0.1:8184/v1/chat/completions \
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
