# omni-flow webui

A single-page UI that connects to one OmniFlow Entry. The Entry URL defaults
to `http://127.0.0.1:8181` and can be changed from the page.

```
browser ──▶ WebUI POST /api/entry {"entry_url": "…"}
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

`EntryImpl` resolves its UI config in order: `WEBUI_CONFIG_PATH` class attribute → `OMNI_FLOW_WEBUI_CONFIG` env var → `<concrete entry.py dir>/webui/model.yaml`. Malformed files fail Entry startup; missing files are optional (returning 404 on `/webui/config`). After a successful fetch, WebUI caches the catalog and polls only `/health` (retrying `/webui/config` while Entry is absent); switching the Entry URL clears cached catalog and session bindings.

The default Entry API is OpenAI Chat Completions. ASR examples inherit the same
`EntryImpl` and declare `openai_audio_transcriptions` to the WebUI at runtime.
Model capabilities remain stored in `model.yaml`.

## WebUI API

- `GET /api/entry` — read-only discovery of the active Entry URL and runtime policy (`GET /api/entry?entry_url=...` returns `405`)
- `POST /api/entry`, `PUT /api/entry` — validate and switch the active Entry URL within the startup allowlist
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
- `GET /api/resources` — proxy Entry `/resources/snapshot` (`resources/v1` topology, load, KV utilization, capabilities)
- `POST /api/resources/convert` — submit dynamic role conversion plan to Entry `/resources/convert`
- `GET /api/resources/operations`, `POST /api/resources/operations/control` — inspect and control (`force_teardown` / `abort`) active conversions
- `GET|POST /api/resources/scheduling` — read/update live cluster scheduling & cache-affinity balance settings
- `GET|POST /api/resources/cluster-policy` — read/update cluster allocation mode (`manual` / `ratio_auto`), grace window, and group quotas

All proxy routes strictly validate origins (`http`/`https`, canonical host, valid port, no path/query/fragment/credentials), constrain timeline/resource/profiler proxies to their fixed Entry paths, disable redirects by default, and enforce the startup-configured allowlist (`OMNI_WEBUI_PROXY_ALLOWED_HOSTS`, never dynamically widened by runtime Entry switches).

## Security & developer configuration

- `OMNI_WEBUI_PROXY_ALLOWED_HOSTS`: comma-separated startup allowlist (defaults to `127.0.0.1,localhost,::1` plus the `OMNI_BACKEND_URL` host). Supports exact hosts/IPs, `host:port`, `[ipv6]:port`, CIDR ranges (e.g. `10.20.0.0/16`), wildcard domain suffixes (`*.dev.internal`), and `*` (which still blocks cloud metadata / link-local ranges).
- `OMNI_WEBUI_ENTRY_ALLOWED_HOSTS`: optional narrower allowlist applied to `POST`/`PUT /api/entry` (intersected with `OMNI_WEBUI_PROXY_ALLOWED_HOSTS`).
- `OMNI_WEBUI_ALLOW_ENTRY_SWITCH`: defaults to `1` for local development convenience; set to `0` to prevent switching away from the startup `OMNI_BACKEND_URL` at runtime (idempotent reconnect to the same URL remains allowed).
- `OMNI_WEBUI_AUTH_TOKEN`: optional shared secret (unset by default for local dev). When set, API routes require `Authorization: Bearer <token>` or `X-Omni-WebUI-Token: <token>` (and `GET /api/entry` without query params + `GET /api/health` remain available for readiness probes).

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

## Timeline

The **Timeline** tab uses the Entry URL entered in **Connect**. Its scope
selector defaults to **All requests** (aggregate statistics from `/timeline`).
Select a retained `session_id:gc_id` to load that request's independent report
and raw spans from `/timeline/request`. Search accepts session, graph call and
business request IDs; it filters the list, not what is captured.

Both scopes share capture controls and table rendering. **Retain request details**
controls bounded raw-span retention during capture. Without retained spans,
request statistics cannot be reconstructed from the aggregate report. Shared
batch entries remain separate, with links to their parent requests; their full
duration is not added to each request's report. Request details load only on
selection, and raw events render only when expanded.

The **Profiler** tab captures `CPU`, `GPU` (CUDA), and `NPU` (Ascend) activities across all registered
Role processes (including diffusion v2, encoders and decoders), Memory Manager,
and engine subprocesses. It opens Timeline / Request Timeline in the
same session. Capture lasts for the selected duration (at most 120 seconds), or
until **stop / export**. Stack, shape and memory-history recording are disabled by default.
Unavailable accelerators are reported through each process's effective activities.

Every Entry mounts observability once via
`self.mount_observability_http(self.outer_http_server)`; additional observability
routes belong in this method, not in individual examples. `POST /profiler`
accepts `action: start|stop|status`, a session ID, `duration_s`, and `activities`.
A partial cluster start triggers a rollback; stale stops cannot stop newer
sessions.

Native capture requires PyTorch's `profile_all_threads` support. Unsupported
versions return an explicit error; they do not silently capture only the HTTP
thread. Importing the profiler module or opening the UI does not start a
profiler, create worker threads, import torch, or add hooks to normal requests.

Set `OMNI_WEBUI_PROFILER_DIR` (default `/tmp/omni_flow_profiler`) to a directory
shared with backend hosts. View/download `.json` and `.json.gz` artifacts or
import local files, and use **open in Perfetto** to inspect them. Files are per
process; clocks across hosts are not automatically synchronized or merged.

WebUI API: `POST /api/profiler/control`, `GET /api/profiler/traces`, and
`GET /api/profiler/traces/{id}`.
