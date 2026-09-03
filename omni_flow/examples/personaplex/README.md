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

Each live position has two independent RequestCache fields:

- `moshi_user_codes`: raw user row `U[n]` (kept separate from model output);
- `moshi_model_codes`: the eight raw model acoustic codes at that position.

The sampled text token remains `history_input_ids`, and `history_input_embs`
contains the exact next temporal input: sampled text + raw agent codes + delayed
user row `[U[n].cb0, U[n-1].cb1..7]`. These values share one temporal/KV
position; user and model data are not appended as two tokens. The prior raw user
row is compact per-session state, so the two logical streams never overwrite
one another.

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

## Runtime configuration

Start Redis, then launch the graph with the checkpoint directory:

```bash
bash omni_flow/deploy/start_redis.sh
bash omni_flow/examples/personaplex/start.sh /path/to/personaplex-7b-v1
```

The repository-local external model package is selected automatically by
`resource.yaml`. It uses native SGLang Llama paged-attention layers for the
Helium temporal transformer and local eager code for the per-frame depformer.
Its sample hook publishes `moshi_user_codes`, `moshi_model_codes`,
`audio_codes`, `history_input_embs`, and `history_input_hash_ids`.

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
