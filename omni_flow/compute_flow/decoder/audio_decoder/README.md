# Audio decoder compute flow

This directory contains model-independent audio decoder lifecycles. Streaming model implementations (Qwen3-TTS Code2Wav, Fish Speech DAC, and future codecs) register an `AudioDecoderHook`; they do not add model branches to the scheduler. Full-sequence codecs specialize `OfflineAudioDecoderRole`, which owns actor/device setup, managed model loading, background execution, WAV persistence, and graph-visible path publication.

## Contracts

- `StreamKey` is `(session_id, request_id, generation_id, decoder_name,
  replica_epoch)`. Do not key state only by session or request id.
- `CodecChunk.sequence_no` starts at zero and is contiguous for one stream.
- Hook state is opaque. The common store owns lifetime and order; the hook owns
  its reference-code context, codec cache, overlap window, and PCM tail.
- `batch_key()` must include every property that makes samples incompatible,
  such as model family/revision, dtype, codebook count, decode mode, and static
  frame bucket. It must not include request identity.
- `graph_key()` may return `None`. CUDA/NPU Graph capture failures and
  unsupported buckets automatically use eager execution.

## Lifecycle

```text
begin(StreamKey, context)
  -> submit CodecChunk(0..N)
       -> fair queue (one chunk per stream per round)
       -> collate/decode/split/apply_result
  -> final chunk -> hook.finalize -> remove state
  -> cancellation/TTL -> hook.abort -> remove state
```

`StreamStateStore.reserve/commit/release` is a transaction around a device
batch. A failed batch releases its sequence lease without advancing it. A late,
duplicate, or skipped chunk fails before model execution.

## Batching and serving integration

The framework-neutral `StreamingAudioDecoderEngine.submit()` returns a
`concurrent.futures.Future[DecodeResponse]`; an async Role or HTTP adapter can
use `asyncio.wrap_future`. This is intentionally separate from OmniFlow's
one-shot DynamicBatching role because PCM chunks must be yielded before an
utterance ends. Route all chunks for a `StreamKey` to the same decoder replica
and preserve sequential dispatch order.

`omni_role.py` is the generic OmniFlow transport adapter. A deployment selects
its concrete hook with `backend_params.hook` and lazily imports its registration
module through `backend_params.hook_module`; Qwen/Fish dependencies therefore
remain outside this common package.

The split is intentional: `role.py`, `scheduler.py`, `state_store.py`, the
shared `decoder/graph.py`; device graph runners never import Qwen or
Fish. Only example-local hooks load codec weights and own model-specific
reference/overlap state.

The adapter reconstructs decoder context from JSON at ingress. At egress it
concatenates ordered PCM parts into one shared-pool tensor and serializes hook
metadata as JSON. This keeps the Role transport schema flat and avoids inline
Python-list copies for codec tokens or audio samples.

The queue waits until `max_batch_size` compatible streams are ready or the
oldest item reaches `max_wait_ms`. A single long stream cannot fill a batch by
itself. Streaming and offline requests should use different `batch_key` modes
or separate engine instances when strict TTFA isolation is required.

`OfflineAudioDecoderRole` uses the same queueing rule. Its serving path invokes
`_decode_batch_to_outputs(metas, inputs)` once for the whole ready group; there
is intentionally no default loop over a one-request decoder. Offline model
implementations must flatten/pad their inputs, execute one forward per model
stage, and split results in request order. WAV persistence happens after the
device batch and may run concurrently with the next forward.

## Checked-in model batching guarantees

- Qwen3-Omni, Qwen3-TTS, and Fish Speech collate compatible streaming chunks,
  execute one codec forward, then split PCM by row.
- LongCat-Next flattens all request segments into one tokenizer batch and one
  vocoder batch; segment concatenation and WAV publication happen after split.
- MiniCPM-o groups requests by window plan and exact cache shape. Prompt,
  Conformer/DiT CFG, and HiFT caches are merged on their real batch axes and
  split back into request-owned tensors after each forward.
- PersonaPlex groups streams at the same frame position. Mimi convolution and
  ring-KV state are packed into `[B, ...]`, decoded by one `decode_frame`
  invocation, and copied back to private B=1 bundles. Streams at different
  positions are deliberately separate batches because Mimi uses one shared
  absolute transformer offset per device batch.

These guarantees exclude replica-level parallelism and Python loops around a
model call: `max_batch_size > 1` means a model tensor batch. Tests assert both
the number of model forwards and per-request state/output isolation.

The graph must route every chunk of a stream through the same
`SessionLoadBalance` decoder node. OmniFlow's control-flow sequence is the only
ordering authority: physical transport arrival may be out of order, but the
decoder interface is invoked strictly in producer-yield order. The adapter does
not buffer or reorder business `sequence_no` values. Chunk zero creates decoder
state and every later chunk is submitted immediately; the common state store
fails a missing, duplicate, or skipped sequence before model execution. This
keeps ordering out of model code and makes a control-flow regression visible
instead of hiding it behind a second queue.

The talker sends only new codec frames. Qwen and Fish hooks prepend a bounded
left context, decode that window, and trim the context samples before
publishing PCM. Fish DAC declares its stable exact-length shapes (40-frame
initial, 45-frame no-initial override, and 65-frame steady windows) and the common
engine warms and captures them before the serving scheduler starts. Runtime
shapes outside that captured set use eager execution and never trigger lazy
capture. Exact lengths are required because zero-padding a non-causal decoder
can change boundary samples. Qwen keeps the official tokenizer's list-batched
eager path because that wrapper is not a tensor-only capture boundary.

Hooks opt in through `graph_capture_specs(max_batch_size)`; the legacy
`cuda_graph_capture_specs` override remains supported. Every declared key is
captured synchronously inside the engine's single accelerator batch worker
before it accepts requests. `graph_key()` selects a captured graph at runtime; a key miss,
shape mismatch, capture failure, or unsupported device falls back to eager.
Capture, replay, and eager fallback therefore use the same device-owning thread;
capture is never performed from a live request.

`backend_params.enable_graph: true` selects the runner registered for the actor
device. CUDA uses `CUDAGraph`; Ascend uses `torch_npu`'s `NPUGraph`. If the
installed NPU runtime lacks graph APIs, or a model operator cannot be captured,
that bucket remains eager. `enable_cuda_graph` is retained as a configuration
alias for existing deployments.

## Implementing a model hook

1. `create_state` installs reference context and model-specific caches.
2. `batch_key` selects compatible requests.
3. `collate` right-pads codec frames and records real lengths in metadata.
4. `decode_batch` and `split` run eager batched decoding.
5. `apply_result` advances private caches/overlap state only after success.
6. `finalize` flushes buffered PCM; `abort` releases all private resources.
7. Optionally implement `graph_key` and tensor-only `graph_forward`.

Use `trim_left_context`, `crossfade`, and `StreamingOverlapBuffer` for common
chunk boundary handling. Device graph keys should normally include model family,
batch size, frame bucket, codebook count, dtype, device, and decode mode.

## Model-specific state and cache keys

The common engine never assumes that decoder streams have interchangeable
state. In particular:

- A Qwen3-TTS Code2Wav state normally owns the Base-model reference codec
  context, reference frame count, next codec sequence, and emitted frame/sample
  offsets. CustomVoice and VoiceDesign may have no reference codec context but
  still use a distinct decode-mode key. Its reusable reference cache key should
  hash audio bytes, reference text, tokenizer/encoder configuration, and model
  revision.
- A Fish Speech DAC state normally owns retained codec overlap frames, absolute
  code/output offsets, the next decode threshold, and the pending PCM crossfade
  tail. Those values are stream state and must never be put in a process-global
  cache or shared between requests. Fish text-only and voice-clone modes need
  distinct batch keys when their static context differs.

Neither model should use `StreamKey` as a device Graph key: doing that prevents
replay reuse. Qwen graph keys should describe Code2Wav static shapes, for
example `(family, revision, B, frame_bucket, Q, dtype, device, mode)`. Fish DAC
should return `None` until its padded masks/output length are capture-safe; once
validated it should use the same shape-only scheme. Talker KV/prefix cache keys
are outside this directory and must hash semantic tokens together with all
codebook feedback ids, voice/reference identity, and model revision.
