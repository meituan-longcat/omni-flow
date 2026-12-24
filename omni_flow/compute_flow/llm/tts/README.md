# TTS compute flow

Qwen3-TTS and Fish Speech S2-Pro use OmniFlow's existing
`compute_flow.llm.SglangBackend`. This directory contains only model-independent
TTS contracts and output adapters; it does not maintain a scheduler, model
runner, CUDA graph runtime, or ServerArgs compatibility layer.

## Pipeline

```text
HTTP request
  -> parse_request
  -> prepare_conditioning (native Rust ConditioningFactory)
  -> join_input
  -> SglangBackend.generate
  -> audio_codes
  -> audio_decoder.decode
```

## Ownership boundary

`SglangBackend` owns engine lifecycle, batching, RequestCache transport,
external KV allocation/publication, CUDA Graph, cancellation and generic
generation-frame extension hooks. It has no TTS field or codec knowledge.
The public `register_request_cache_param()` helper is the stable schema API for
all model backends.

`TtsSglangBackend` owns the model-independent audio-token data plane: common
request parsing hooks, sparse conditioning transport, audio-code RequestCache
lanes, codec chunking, shared-memory frames and decoder metadata hooks.

An example owns everything that changes with a checkpoint: family aliases,
task/mode validation, voices and reference rules, prompt construction,
sampling defaults/algorithms, codebook width, model registration and decoder
policy. The common package therefore contains no model-family enum.

TTS is single-round, so the graph does not bind `history_info`. Both TTS graphs
bind the external `kv_cache`, because their content-aware `joined_hash_ids`
differ from the real prompt IDs consumed by model forward. SGLang's native
radix cache is reserved for requests whose hash IDs equal their input IDs.

Qwen subtalker prediction and Fish dual-AR codebook prediction run through
SGLang's native `model.sample()` extension. Every step returns:

- `audio_codes`, exposed by RequestCache as a server output;
- `history_input_ids`, the just-sampled semantic token used by overlap decode;
- `history_input_hash_ids`, a content hash over the semantic and every audio
  codebook row, used when external KV pages are published;
- `history_input_embs`, consumed as the next AR step's feedback embedding.

The model and cache lanes must stay distinct for dual-vocabulary models:

- model-forward IDs may encode an aligned text/codec pair;
- hash IDs identify the complete prompt or generated feedback content.

Qwen sends its reversible composite prompt IDs unchanged to SGLang for internal
text/codec lookup. The independent `joined_hash_ids` are used only by the
external KV pool; RequestCache no longer swaps hash IDs into the scheduler and
then restores model IDs during forward.

For overlap scheduling, `req.output_ids` is intentionally one scheduler turn
behind the GPU forward. RequestCache therefore passes the authoritative
`generation_step` to `fill_input_buffer_decode()` and restores the sampled
`history_input_ids`/`history_input_embs` pair before the next forward. Model
hooks must not derive the current step from `req.output_ids`.

This keeps continuous batching, cancellation, streaming, RequestCache, and
CUDA graph lifecycle in `SglangBackend`. Hidden states remain internal to the
model step; the decoder receives only discrete codec codes.

`streaming.CodecFrameChunker` converts arbitrary SGLang output batches into a
small optional first chunk followed by fixed-size codec chunks. A request-level
`initial_codec_chunk_frames` overrides the configured first chunk; `0` follows
the configured value (which defaults to the steady chunk size). The optional
backend setting `align_initial_codec_chunk_to_grid` preserves the original
decoder boundaries: a first chunk of 8 with a steady size of 25 emits
8/17/25/... instead of 8/25/25/.... It defaults to false in the shared backend
and is enabled in the Qwen configuration. Decoder hooks own their model-specific left
context/cache policy. Fish defaults to a 40-frame first chunk and 45-frame
follow-up chunks with 20 frames of retained context.

Cross-role TTS frames are deliberately flat: codec/PCM tensors are allocated
from the MemoryManager shared CPU pool, scalar control fields remain scalars,
and model-specific decoder context or diagnostic metadata is encoded as JSON
text. Nested dictionaries and tensor lists must not cross a Role boundary.

## Request-level streaming

For Qwen3-TTS and Fish Speech S2-Pro, the normalized request's `stream`
controls progressive codec decoding, not only the HTTP response format:

| Request | Codec delivery to the decoder |
| --- | --- |
| `stream: true` | Incremental chunks using the existing first/steady chunk sizes |
| `stream: false` | Accumulate codec rows and emit one final frame when generation finishes |
| Public API omits `stream` | The request parser defaults to `false`: final-only |
| Legacy internal call omits TTS metadata or its `stream` field | Preserve the backend's `stream_audio_codes` setting |

The backend's `stream_audio_codes: false` remains an upper-level disable:
a request cannot enable codec chunking on that backend. Explicit `stream`
values must be booleans; strings, numbers and null are rejected. Metadata can
arrive as mappings or JSON strings. Missing, non-object or undecodable legacy
metadata retains the backend default, as it did before this request override.
The emitted `decoder_context.stream` always uses the same effective mode as
the chunker. Mode is request-local; concurrent requests do not change backend
configuration. Existing API validation (`stream=true` requires PCM) is unchanged.

Final-only does not change Talker sampling or token limits. It changes when
the decoder is called and retains codec rows until completion. It can reduce
decoder work but delays audio availability; decoded waveforms need not be
identical to chunked decoding because model-specific context boundaries differ.
One final codec frame is emitted per generation, not necessarily per whole
HTTP response when explicit sentence/clause splitting is used.

Report streaming and final-only performance separately. For each model/mode,
record concurrency, sample count, seed, token limits, chunk/context settings,
wall time, request throughput, decoder calls, and latency. Include first-audio
latency and chunk gaps for streaming. Do not present a mode switch as a pure
compute speedup or combine the two modes into one throughput number. This PR
adds behavior tests, not a full-model performance or audio-quality benchmark.

## Files

- `backend.py`: TTS request parsing and codec-frame mapping on top of
  `SglangBackend`.
- `../sglang_layers.py`: the narrow installed-SGLang layer boundary used by
  model integrations.
- `modeling.py` / `sampling.py`: shared decode-feedback and sampling helpers.
- `request.py` / `types.py`: model-independent request parsing and contracts.
- `streaming.py`: first/steady codec chunk boundaries.
- `segmentation.py`: sentence/clause splitting and long-segment size limits.
- `compute_flow.entry.entry.TtsEntry`: `/v1/audio/speech`, segmentation and
  graph routing integrated into the common Entry implementation.
- `compute_flow.llm.tts.spawn_compat`: idempotent process-spawn environment
  setup; each model keeps its own `sitecustomize.py` and registrations.

`prepare_conditioning()` emits real prompt IDs and only the sparse
speaker/reference-VQ embedding spans. Text and ordinary codec embeddings are
looked up inside model `forward()`; RequestCache overlays special rows with a
fixed-shape mask, including CUDA Graph replay. The low-level model
`embedding_lookup()` method is an engine transport detail and is not exposed as
an OmniFlow graph interface.

Model-specific request modes and validation, family aliases, prompt planning,
sampling defaults/algorithms, `sample()`, and decoder hooks live in the
corresponding example directory. Launch and request scripts also stay there.

## Serving

`POST /v1/audio/speech` returns one mono WAV for offline requests.
`stream=true` requires `response_format=pcm` and returns raw signed 16-bit mono
PCM (`audio/pcm`) with sample-rate/channel/bit-depth headers. Set
`stream_format=json` only when base64 NDJSON compatibility records are needed.

Streaming keeps one AR generation per request id: codec rows are incrementally chunked, and decoder overlap state lives until the final chunk. Text segmentation is a separate, optional application-level fallback.

`split_granularity=sentence|clause` and `max_segment_chars` run sequential graph calls. The HTTP `session_id` identifies the complete response, but every segment has a distinct `generation_id`; SGLang KV and decoder state are deliberately not shared across independently prefetched prompts. Voice/reference conditioning and sampling settings are copied to each segment. Prefer `none` whenever the prompt fits the model context, especially for unconditioned Fish Speech. Each call still participates in normal cross-request batching. Example-local entries publish WebUI model metadata;
the WebUI maps user text and voice/sampling controls to this endpoint and
returns one directly playable WAV media part.
