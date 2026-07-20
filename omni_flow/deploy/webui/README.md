# omni-flow webui

A single-page browser UI that talks to one or more omni_flow backends through
a standard **OpenAI Chat Completions** proxy, with multimodal input (text /
image / audio / video / mic / camera) and streaming text + streaming audio
replies.

```
browser  ──/v1/chat/completions──▶  FastAPI (this dir)  ──resolve model──▶  catalog (model.yaml)
   ▲                                        │                                      │
   │                                        └──POST /v1/chat/completions──▶  omni_flow backend service
   └───────────── SSE stream  ◀─────────────────────────┴──── pass-through aiohttp ◀┘
```

Every example declares a `webui/model.yaml` file describing its model name,
service address, task & mode, input/output modalities, attachment limits,
tunable parameters and request defaults. The WebUI automatically scans these
files (under `omni_flow/examples/**`) to build the model catalog and render
the mode selector / parameter panel / attachment constraints — no manual UI
wiring is needed when you add a new example. The proxy then resolves `model`
in each request to its bound service and forwards accordingly. See
[`WEBUI_DESIGN.md`](WEBUI_DESIGN.md) for the full schema and routing design.

## Features

- Model picker (top bar) backed by the catalog, with per-model task/mode
  selection (e.g. Understanding / Generation / Automatic) and parameter panel
- Text / image / audio / video upload, mic recording, camera frame capture (1 fps)
- Streaming text via SSE (`/v1/chat/completions`), audio via base64 chunks decoded directly in the browser
- **Realtime mode**: in-browser RMS VAD auto-segments your speech, fires a
  request when you stop speaking, and triggers an interrupt on the backend if
  you start speaking again while the model is talking (barge-in)
- Audio chunk format selector (auto / pcm16 24k / pcm16 16k / wav / mp3) — the
  backend's `audio_decoder` output format depends on the deployed model;
  default `auto` sniffs RIFF/ID3 headers and falls back to 24 kHz PCM

## Run

```bash
# (1) start one or more omni_flow example services (each exposes its own port,
#     declared together with its model(s) in that example's webui/model.yaml)
sh omni_flow/deploy/start_redis.sh
sh omni_flow/examples/deepseek_v2_llm_only/start.sh

# (2) start the webui
sh omni_flow/deploy/webui/start.sh
# or with a custom catalog root / port:
OMNI_WEBUI_CATALOG_ROOTS=/path/to/examples OMNI_WEBUI_PORT=8000 \
    sh omni_flow/deploy/webui/start.sh
```

Open <http://localhost:7860/>, pick a model in the top-right selector, choose
a mode if the model exposes one, then chat.

A minimal Gradio fallback (text-only) is mounted at `/gradio` for sanity
checks without leaving the browser audio stack.

## Dependencies

```bash
pip install fastapi uvicorn aiohttp python-multipart gradio pyyaml
```

## API surface

- `GET /` — the browser UI
- `GET /api/models`, `GET /v1/models` — catalog-backed model list
- `POST /api/chat`, `POST /v1/chat/completions` — OpenAI Chat Completions proxy, routed by `model`
- `POST /api/interrupt` — interrupt the service bound to the current `session_id`/`model`
- `POST /api/upload` — save an uploaded file under `uploads/`, return its path/URL
- `GET /api/health` — backend + catalog reachability
- `GET /api/catalog`, `GET /api/catalog/status`, `POST /api/catalog/refresh` — catalog inspection/reload
- `GET /gradio` — optional Gradio fallback UI (text-only)

## Backend protocol used by the proxy

The browser sends a standard OpenAI Chat Completions request to `/v1/chat/completions`
(built by `buildRequestPayload` in `app.js`); the proxy resolves `model` to its
service via the catalog, merges in `request_defaults`, and forwards to that
service's `/v1/chat/completions` — streaming the SSE response straight back.

Send (browser → proxy):
```json
{
  "model": "<model id from catalog>",
  "messages": [
    {"role": "user", "content": [
      {"type": "text",      "text":      "describe this picture"},
      {"type": "image_url", "image_url": {"url": "file:///abs/path.png"}}
    ]}
  ],
  "stream": true,
  "metadata": {"session_id": "<uuid>"}
}
```

Interrupt (browser → proxy → backend):
```json
{
  "session_id": "<same uuid>",
  "model": "<model id>"
}
```
The proxy looks up the service bound to that `session_id`/`model` and issues
an `interrupt_or_abort` graph_call against it.

## Open / future

- `audio_base64` encoding: some examples do not yet ship a concrete
  `audio_decoder` implementation, so the on-the-wire format is not pinned.
  Pick the right entry from the **audio format selector** in the top bar once
  the deployment is known. When it stabilizes, hard-code the default in
  `app.js` (`state.audioFormat`).
- A more robust VAD: the current `RmsVad` is an energy threshold + hangover
  timer. Drop in [silero-vad-web](https://github.com/snakers4/silero-vad)
  when noise robustness becomes an issue.
- Multi-turn history: each turn currently sends only the new user message
  (the backend handles history server-side via `session_id`). If you need
  cross-session export, add a "history → JSON" button.
