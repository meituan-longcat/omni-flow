# PersonaPlex / Moshi full duplex

This example implements the frame-level PersonaPlex data plane using native
OmniFlow roles and graph calls. It does not import another serving framework's
Omni implementation.

## Execution model

The client calls `duplex_step` once per 80 ms, always with the same
`session_id`, a new `gc_id`, and `cancel_pre_call=False`. One call is a finite
DAG:

```text
parse_request -> Mimi encode -> Moshi generate -> Mimi decode
                         |             |
                         +---- text ---+---- PCM
```

The graph has no internal loop, `run_session`, `join_step`, or finish OR. The
framework emits `SYSTEM_FINISH` after the bounded call becomes idle. Entry
serializes calls only within one session; different sessions remain concurrent.
Mimi captures independent streaming state per routed session and restores it
inside the decoder's device lock for each scheduled frame.
Calling `cancel_graph_call` aborts the active SGLang request and invalidates the
stateful codec clock. Continuation is rejected until `operation=reset`, which
truncates history and resets encoder/decoder state.

## One-position history layout

Each live position has `history_input_ids` plus `moshi_user_codes` and
`moshi_model_codes`. Sample first publishes raw codes in the pending tail row.
When the next user frame arrives, join overwrites that same offset with the
complete delayed input: previous sampled text/model codes, the new user cb0,
and the previous user cb1..7. The first pending row uses initial tokens in the
delayed codebooks. The tail cannot be reused as a KV prefix before this update.

Normal model forward reconstructs embeddings from these aligned IDs, identically
for live input and historical replay. Sample no longer emits embeddings and live
join does not issue an embedding lookup RPC. Continuous voice/persona prompt
rows retain `history_input_embs`; their code fields use -1 as the prompt sentinel.
The shared page layout still reserves all declared fields; this change removes
redundant generated embedding computation, not that physical reservation.

Agent audio has the inverse one-frame dependency. Receiving raw `A[n+1]`
releases `[A[n].cb0, A[n+1].cb1..7]`, so the first call is text-only warm-up.
End a stream with `operation=flush`: it supplies a real silence successor frame
and marks the released previous frame final.

## Request

The audio array below is abbreviated; the real array has 1920 values.

```json
{
  "sequence_no": 0,
  "operation": "open",
  "prefill": true,
  "audio": [0.0, 0.0],
  "persona": "You are a concise assistant.",
  "generation_id": "conversation-1"
}
```

`audio` must contain exactly 1920 float PCM samples at 24 kHz. Later calls use
`operation=frame`, increasing `sequence_no`. A flush may omit `audio`, in which
case the parser supplies 1920 zeros.

## Voice, pitch and language continuity

For a PersonaPlex checkpoint containing `voices/` or `voices.tgz`, the first
frame loads the requested bundled voice (`NATF2.pt` by default) and its
precomputed embeddings, then appends the SentencePiece persona between six
leading and trailing silence frames. Voice and persona are fingerprinted and
cannot change while the session is live. Timbre/pitch continuity then comes
from the same voice embeddings plus continuous temporal KV and streaming Mimi
state; language consistency comes from the same persona prefill, text/audio
history and KV cache. Reset is the explicit boundary for changing either.

The legacy Kyutai Moshiko checkpoint has no voice-prompt assets or conditioner.
For that checkpoint the stream starts with the checkpoint's exact single
all-initial-token frame: `voice` and `persona` remain accepted control fields,
but do not alter generation. Its timbre/pitch and English language behavior are
fixed by the checkpoint, while continuity across frames still comes from the
same temporal KV, aligned text/audio history, and streaming Mimi state.

## Realtime WebSocket

`GET /v1/realtime?session_id=...` accepts `session.update`,
`input_audio_buffer.append`, `input_audio_buffer.commit`, `response.cancel`, and
`session.reset` events. Audio append payloads are base64 `pcm_f32le`, 24 kHz.
The socket reader keeps buffering input while a separate worker executes finite
graph calls. Entry preserves each frame as compact base64 PCM across the graph
boundary; Mimi expands it only at the encoder preparation boundary, avoiding a
1,920-element float JSON array on every 80 ms tick. Output events are
`response.text.delta`, `response.audio.delta`
(also base64 `pcm_f32le`) and `response.frame.done`. The queue is bounded to 16
frames to provide backpressure instead of unbounded latency growth.
`session.created.input_frame_window` advertises the maximum number of audio
frames a client should keep in flight (currently 16). The request client waits
for a non-flush `response.frame.done` before reusing a slot. Custom clients
should follow the same window, including when sending without realtime pacing:
filling the pending queue can block the socket reader from answering heartbeats
while the first graph frame is still warming up. Commit does not consume an
audio-frame slot, so it can flush a final partial PCM frame.

## Runtime configuration

Start Redis, then launch the graph with the default Moshi checkpoint:

```bash
bash omni_flow/deploy/start_redis.sh
bash omni_flow/examples/personaplex/start.sh
```

The default checkpoint is
`/mnt/dolphinfs/ssd_pool/docker/user/hadoop-hldy-nlp/IA/xiaobin14/models/kyutai/moshiko-pytorch-bf16`.
Pass a checkpoint directory as the first argument or set `OMNI_FLOW_MODEL_ROOT`
to override it; the first argument takes precedence.

The repository-local external model package is selected automatically by
`resource.yaml`. It uses native SGLang Llama paged-attention layers for the
Helium temporal transformer and local eager code for the per-frame depformer.
Its sample hook publishes `moshi_user_codes`, `moshi_model_codes`,
`audio_codes` and `history_input_hash_ids`.

Stream a PCM WAV while receiving model text/audio concurrently:

```bash
bash omni_flow/examples/personaplex/request.sh user.wav \
  --output personaplex_reply.wav \
  --voice NATF2.pt \
  --persona "You are a concise spoken-dialogue assistant."
```

The client converts integer PCM WAV input to mono float32 and resamples it to
24 kHz. It sends one 1920-sample frame every 80 ms by default. A configurable
silence tail (`--tail-seconds`, default 5) keeps the shared duplex clock moving
while the agent finishes its reply. Use `--no-pace` only for throughput/debug
tests, since it is not representative of a live microphone.

The CI `realtime_quality/full_duplex_bench_v1` case replays a deterministic,
category-balanced 16-sample FullDuplexBench v1.0 slice with 8 independent
sessions. It uses the upstream casual prompt for pause/backchannel/smooth-turn
samples and the wise-teacher prompt for interruption samples. Outputs preserve
the input clock for timing metrics and are retained under the case artifact;
all output WAVs receive a separate C8 ASR completeness check. The local
`fdb-v1-audio-timing-v1` score is a reproducible regression profile, not a
replacement for upstream word-level alignment or its optional GPT rating.

The Entry loads `webui/model.yaml` like the other OmniFlow examples. Connect
the common WebUI to `http://127.0.0.1:8181` to discover the model and its native
realtime-only contract. PersonaPlex does not expose Chat Completions or
uploaded-audio turn serving. The full-duplex transport opens `/v1/realtime`
directly and captures and plays audio concurrently. PersonaPlex keeps browser
VAD disabled and does not expose a VAD control because the model consumes a
continuous full-duplex audio clock. Microphone frames (including silence)
continue to be sent, so browser speech detection cannot turn native full duplex
into utterance-at-a-time serving.

## Formal CI

Prepare the weights, datasets and judge environment declared in `ci/ci.yaml`,
then run from the repository root:

```bash
python -m omni_flow.ci examples --model personaplex \
  --suite realtime_quality --suite realtime_perf --suite audio_ab_quality \
  --tier manual --workload-profile release --defer-judges
```

The existing `realtime_perf` requests record actual nonempty PCM arrival times
while producing the same WAVs used for ASR evaluation. Per-request `metrics.json`
retains `audio_timing.chunks`, including arrivals, sample counts and PCM durations,
plus audio TTFT, request-level gap means/quantiles and simulated playback stalls
with no extra prebuffer. A single audio chunk has `null` TPOT; CI records interval
coverage without inventing zero samples. Request-level quantiles are not pooled
chunk quantiles. Existing text metrics and `observed_frame_period_ms` remain;
the latter measures `response.frame.done`, not audio arrival intervals.

Audio TTFT includes WebSocket setup and input delivery; the default 80 ms input
pacing is unchanged. These audio metrics are diagnostic under release's mixed
schedule, not independent blocking gates. Existing ASR quality thresholds remain.
With `--defer-judges`, retain the WAVs and finish the standard deferred judge and
resume-finalize steps before interpreting the final verdict. The final
2026-09-13 flow passed all four generation cases and the original ASR gates for
64 retained WAVs. FDB v1 timing score was 0.816667; an intermediate run scored
0.950 but failed an ASR gate, so it was not selected for promotion. C8 roundtrip
audio TTFT P95 was 1.73 s and pooled PCM interval P95 was 660 ms; all 16 requests
still had simulated playback stalls. No Moshi baseline was updated, and these
results do not establish realtime playback capacity or semantic quality parity.
See [`INCREMENTAL_INPUTS_CI_PART_A.md`](../../ci/INCREMENTAL_INPUTS_CI_PART_A.md)
for earlier runs and the retained measurement records.

FDB CI also emits `event_timing_v2` with profile `fdb-v1-event-timing-v2`.
It retains the original v1 score and gates. Pause observations use `pause.json`
and the final word in `transcription.json`: a long turn must overlap an internal
pause and last more than three seconds **before** the user finishes. A normal
long answer after that point is excluded. This remains an acoustic proxy.
For each interruption/turn-taking event, v2 separately records ongoing speech
stopping, speech overlapping the event, speech continuing across its end, and
new onsets during/after it. Missing onsets have null latency, not zero.
VAD cannot establish topic change or answer correctness, so v2 does not produce
a composite accuracy score or an automatic baseline promotion.

Retained WAVs can be re-evaluated without starting a model service:

```bash
python omni_flow/examples/personaplex/full_duplex_bench.py \
  --dataset-root /path/to/FullDuplexBench \
  --rescore /path/to/original/full_duplex_bench_v1_summary.json \
  --summary /path/to/new-comparison.json
```

The output includes both versions, coverage counts, annotation/WAV hashes and
the source summary hash. Its destination must be new; existing reports are never
overwritten. Stored throughput and elapsed time describe the original generation,
not the offline scoring runtime. Missing/malformed annotations and output shorter
than their covered interval fail validation instead of being counted as success.

## Implementation boundary

Streaming Mimi, voice/persona prefill, temporal/depformer inference, acoustic
delay, realtime ingress, session ordering and cancellation/reset are present.
The supplied config intentionally allows one in-flight model frame per replica;
Mimi weights stay single-copy while its convolution/transformer state is
multiplexed per session, and horizontal replicas add throughput. CUDA/weight
parity and sustained realtime factor still need to be qualified on the actual
PersonaPlex checkpoint and target GPU before production rollout. Cancellation
is fail-closed (reset required), not a costly snapshot-and-rollback of several
gigabytes of temporal KV state.
