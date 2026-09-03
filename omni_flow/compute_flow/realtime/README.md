# Realtime compute flow

This package contains model-neutral realtime ingress and ordered finite graph
execution. Realtime state belongs to Entry, while model history, KV and codec
state remain owned by their compute roles.

## Shared contracts

- `PcmFrameBuffer` validates arbitrary PCM packets and emits exact model-clock
  frames. Padding is applied only by an explicit flush.
- `OrderedRealtimeGraphQueue` bounds pending work, serializes graph calls within
  one session, assigns monotonic work sequence numbers and fences stale callbacks
  with an epoch advanced by reset/cancel.
- `RealtimeSessionRegistry` allows one live WebSocket attachment per local
  session, preventing two actors from writing the same history/KV resources.
- `RealtimeJsonWriter` is the single ordered WebSocket output owner.
- VAD and video providers are registries independent of transport and graph.

## Policy isolation

Realtime media policy has one backend home:

- `vad.py` owns detector providers plus provider-neutral hysteresis, pre-roll,
  silence, maximum-duration, flush and reset behavior. `auto` prefers TEN VAD
  when its native binding is installed and otherwise uses the declared Silero
  v6 dependency.
- `video.py` owns strict bounded JPEG decoding and fixed turn sampling.
  `sampled_frames` retains a scene-deduplicated turn window for realtime
  multimodal examples.
- `prefill.py` owns the model-neutral admission gate for speculative input
  prefill. Its period, minimum accumulated/growing audio, minimum accumulated/
  growing sampled-image counts and per-turn cap are configuration, while the
  model Entry owns construction of a safe replaceable prefill request.
- Model Entries own WebSocket event adaptation, model-clock selection,
  graph-request assembly and model-specific playback-to-history rollback.
  They must not duplicate VAD or frame-selection state machines.

The browser's `static/realtime_media.js` performs transport shaping only
(resize and JPEG quality). Legacy `segmented_http` RMS detection is isolated
in `static/realtime_vad.js`; it does not participate in Qwen's server-VAD or
native full-duplex paths. Entry remains authoritative for which received
frames reach the model.

## Supported clocks

| Example | Ingress work item | Graph call |
|---|---|---|
| Qwen3 Omni | one server-VAD utterance | `chat` |
| MiniCPM-o 4.5 | one server-VAD utterance plus bounded sampled JPEGs | `send_request` |
| PersonaPlex | 1,920 float samples, 80 ms | `duplex_step` |

Network packet boundaries are not model boundaries. In particular, the common
WebUI currently produces AudioContext callbacks of roughly 2,048 samples, so
entries must not assume an exact 200 ms transport packet.

PersonaPlex currently invokes one finite graph call per 80 ms frame. Moving it
to a session-scoped persistent activation remains a model-specific follow-up;
that change can replace its request adapter without changing this package's
framing or session-ownership contracts.
