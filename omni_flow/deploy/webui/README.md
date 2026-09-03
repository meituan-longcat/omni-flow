# omni-flow webui

A single-page UI that connects to one OmniFlow Entry. The Entry URL defaults
to `http://127.0.0.1:8181` and can be changed from the page.

```
browser ──▶ WebUI GET /api/entry?entry_url=…
              │
              ├── poll Entry /health
              ├── load Entry /webui/config after it starts
              └── proxy requests to that Entry
```

Realtime WebSockets also use the WebUI as a same-origin bridge at
`/api/realtime`. The browser never connects directly to a catalog address such
as server-side `127.0.0.1`, a container hostname, or insecure `ws://` from an
HTTPS page. The bridge resolves the selected model through the trusted catalog
and forwards only session/generation identifiers; clients cannot supply a
backend URL.

The WebUI no longer scans the repository for model files. Every `EntryImpl`
loads the `webui/model.yaml` next to its concrete `entry.py` once during
startup and exposes the validated configuration at `GET /webui/config`.
An Entry without that file still starts normally; its config endpoint returns
404 and the WebUI reports that no UI configuration is available.

## Configuration contract

`model.yaml` contains UI, public capture/wire contracts, and model capabilities
only. It does not contain `launch`, `base_url`, `health_url`, model system
prompts, backend providers, inference sampling, prefill, or playback rollback
policy. Those values belong to the concrete example's `config.yaml` and are
consumed by its Entry/roles.
The selected Entry URL supplies the address, `/health` is fixed, and the
Entry implementation publishes its transport adapter in the HTTP response.

The ownership rule is:

| Configuration | Owner | Browser-visible |
| --- | --- | --- |
| Model IDs, capabilities, UI parameters and attachment limits | `webui/model.yaml` | yes |
| WebSocket mode/endpoint and PCM format/rate/frame size | `webui/model.yaml` | yes |
| Camera enablement, preview mirroring, capture FPS/JPEG size/quality | `webui/model.yaml` | yes |
| Browser VAD and client barge-in gate | `webui/model.yaml` | yes |
| Fixed system prompt and prompt-override policy | example `config.yaml` under `entry.realtime` | no |
| Server VAD/video provider and buffering/selection options | example `config.yaml` under `entry.realtime` | no |
| Prefill, model sampling and playback/KV rollback policy | example `config.yaml` under `entry.realtime` | no |

An explicit user-facing persona or voice remains a WebUI parameter, as in
PersonaPlex. The browser sends instructions only when the selected model
declares such a persona parameter; it never sends a catalog-owned fallback
prompt. Entry validation rejects known server-only realtime fields in a WebUI
catalog, including server VAD/video provider selection.

Every model must explicitly declare:

```yaml
service:
  id: demo-local
  name: Demo

models:
  - id: demo-chat
    family: demo
    task: dialog
    mode: chat
    capabilities:
      input_modalities: [text]
      output_modalities: [text]
      streaming: true
      interrupt: true
      multi_turn: true
    realtime:
      enabled: false
      vad: {enabled: false}
      video: {enabled: false}
    constraints:
      attachments:
        image: {min: 0, max: 0}
        audio: {min: 0, max: 0}
        video: {min: 0, max: 0}
        file: {min: 0, max: 0}
```

Input modalities and attachment limits are enforced by the browser. A
realtime model must explicitly declare whether VAD and realtime video are
enabled. Browser RMS VAD owns its thresholds under `realtime.vad`. For
server-located VAD, the catalog declares only location/capability and optional
client barge-in behavior; provider thresholds remain Entry configuration.
`client_barge_in.confirmation` selects `server_vad` for headset/echo-cancelled
capture or `client_energy` when speaker playback needs a second browser RMS
confirmation before cancellation.

Entries may additionally advertise `realtime.transport:
websocket_pcm_f32le`. The browser then connects to the configured Entry
WebSocket endpoint and continuously streams float32 microphone PCM while
playing returned audio. If `realtime.vad.selectable` is true, the UI shows a
VAD indicator switch. This switch affects speaking/listening visualization
only; it never pauses the continuous stream or commits an utterance.

## Run

```bash
sh omni_flow/deploy/start_redis.sh
sh omni_flow/examples/qwen3_asr/start.sh
sh omni_flow/deploy/webui/start.sh
```

Open <http://localhost:7860/>. Enter the Entry origin in the top bar and click
**Connect**. The WebUI polls every three seconds, so it may be opened before
the Entry starts.

The start script runs in the background, writes
`omni_flow/deploy/webui/omni_flow_webui.log`, and automatically stops an
existing WebUI process on the same configured port before starting the new
one. It also supports `--status`, `--stop`, and `--foreground`.

## Entry responsibilities

`EntryImpl` provides:

- `GET /health`
- `GET /webui/config`
- `GET /v1/models` when the Entry does not provide a specialized version
- optional `webui/model.yaml` loading and strict schema validation
- `mount_webui_http()` for Entries that create their HTTP server manually

The default Entry API is OpenAI Chat Completions. ASR examples inherit the same `EntryImpl`, select the default graph NDJSON hooks,
and declare `asr_ndjson` to the WebUI at runtime. This transport detail is not
stored in `model.yaml`.

## WebUI API

- `GET /api/entry?entry_url=...` — read/change the active Entry URL (POST/PUT remain compatible)
- `GET /api/catalog` — cached config obtained from the Entry
- `GET /api/catalog/status` — current Entry health
- `GET /api/models`, `GET /v1/models` — active Entry model list
- `POST /api/chat`, `POST /v1/chat/completions` — request proxy
- `WS /api/realtime` — same-origin bridge to the selected model's catalog-owned realtime endpoint
- `POST /api/interrupt` — interrupt the current session/model
- `POST /api/upload` — upload media for multimodal requests
- `GET /api/artifacts/{token}/{filename}` — range-capable access to a graph-produced image/video
- `GET /api/health` — WebUI and active Entry health
- `GET /gradio` — optional text-only fallback; disabled by default to keep the
  main WebUI independent of Gradio/Hugging Face imports. Set
  `OMNI_WEBUI_ENABLE_GRADIO=1` before startup to mount it.
- `GET /api/timeline` — proxy the connected Entry's `/timeline` report
- `GET /api/timeline/request` — list/load retained request timelines
- `POST /api/timeline/profile` — start/stop timeline profiling
- `GET /api/function-traces` — list local per-process Chrome Trace files
- `GET /api/function-traces/{trace_id}` — merge/view/download a function trace
- `GET|POST /api/function-traces/capture` — inspect/arm the next-request capture

Graph media paths are never exposed directly to the browser. The graph adapter
accepts a decoder output only when it resolves beneath an allowed artifact
root, then returns an opaque, expiring bearer URL. Example `*/output`
directories are allowed automatically. For a decoder writing elsewhere, start
the WebUI with a path-separator-delimited `OMNI_WEBUI_ARTIFACT_ROOTS` value.
Artifact responses support HTTP byte ranges for video playback. Possession of
the unguessable URL grants read access until the WebUI restarts or its token
expires; deployments requiring per-user authorization should put the WebUI
behind their normal authenticated gateway.

## ASR modes

The UI has separate Chat, Realtime, and Timeline pages. Chat accepts only
explicit user submissions and never starts VAD. Realtime behavior follows the
model transport: legacy segmented HTTP uses browser VAD, while WebSocket turns
stream PCM to Entry and use server VAD. Audio output chunks are queued for
immediate playback. In server-VAD mode, a small configurable browser fast gate
may stop queued playback and request generation-scoped cancellation as soon as
the user speaks; it never segments or commits the user's turn. Availability,
VAD parameters, input/output modalities, and video support all come from the
active Entry configuration.

## Timeline and function trace

The Timeline, Request Timeline, and Function Trace tabs retain the existing
top-bar layout. Remote observability routes always use the URL entered in
**Connect** as their base and append fixed paths:

- `/timeline`
- `/timeline/request`
- `/function-trace/capture`

No separate full URL is required in these tabs. Function trace files are read
from `OMNI_WEBUI_FUNCTION_TRACE_DIR`, falling back to
`OMNI_FLOW_FUNCTION_TRACE_DIR` and then `<repo>/function_traces`. `start.sh`
exports both directory variables to the same path. The trace API accepts trace
IDs rather than arbitrary filesystem paths.

Function tracing changes Python execution timing. Use it for call relationships
and relative waits, not production TTFT, TPOT, latency, or throughput metrics.
