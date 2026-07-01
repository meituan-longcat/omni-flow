# omni-flow webui

A single-page browser UI that bridges multimodal input (text / image / audio /
video / mic / camera) to the omni_flow streaming backend, and renders streaming
text + streaming audio replies in real time.

```
browser  ──fetch /api/chat──▶  FastAPI (this dir)  ──POST /request──▶  omni_flow backend (8181)
   ▲                                  │                                       │
   └────── NDJSON stream  ◀───────────┴──── pass-through aiohttp ◀────────────┘
```

## Features

- Text / image / audio / video upload, mic recording, camera frame capture (1 fps)
- Streaming text via NDJSON, audio via base64 chunks decoded directly in the browser
- **Realtime mode**: in-browser RMS VAD auto-segments your speech, fires a
  request when you stop speaking, and triggers `interrupt_or_abort` on the
  backend if you start speaking again while the model is talking (barge-in).
- Audio chunk format selector (auto / pcm16 24k / pcm16 16k / wav / mp3) — the
  backend's `audio_decoder` output format depends on the deployed model;
  default `auto` sniffs RIFF/ID3 headers and falls back to 24 kHz PCM.

## Run

```bash
# (1) start the backend (any omni_flow example that exposes /request on 8181)
sh omni_flow/deploy/start_redis.sh
sh omni_flow/examples/deepseek_v2_llm_only/start.sh

# (2) start the webui
sh omni_flow/deploy/webui/start.sh
# or with custom backend / port:
OMNI_BACKEND_URL=http://10.0.0.5:8181 OMNI_WEBUI_PORT=8000 \
    sh omni_flow/deploy/webui/start.sh
```

Open <http://localhost:7860/>.

A minimal Gradio fallback (text-only) is mounted at `/gradio` for sanity
checks without leaving the browser audio stack.

## Dependencies

```bash
pip install fastapi uvicorn aiohttp python-multipart gradio
```

## Backend protocol used by the proxy

The browser POSTs a lightweight body to `/api/chat`; the proxy wraps it into
the full omni_flow envelope and pipes the NDJSON stream straight back.

Send (browser → proxy):
```json
{
  "session_id": "<uuid>",
  "messages": [
    {"role": "user", "content": [
      {"type": "text",      "text":      "describe this picture"},
      {"type": "image_url", "image_url": {"url": "file:///abs/path.png"}}
    ]}
  ],
  "sampling_params": {"max_new_tokens": 512, "temperature": 0.7}
}
```

Wrapped (proxy → backend, see `omni_flow/examples/deepseek_v2_llm_only/entry.py`):
```json
{
  "name": "send_request",
  "meta": {"session_id": "<same uuid>"},
  "input_params": {"input_request": { ...messages + sampling_params... }}
}
```

Interrupt (browser → proxy → backend, same `/request` route, different `name`):
```json
{
  "name": "interrupt_or_abort",
  "meta": {"session_id": "<same uuid>"},
  "input_params": {"interrupt": true}
}
```

The `interrupt_or_abort` graph_call is wired in
`omni_flow/examples/longcat_omni/graph.py:96-134` and broadcasts through
preprocess / image_encoder / audio_encoder / llm_prefill / llm / audio_decoder.

## Open / future

- `audio_base64` encoding: the longcat_omni example does not yet ship a
  concrete `audio_decoder` implementation, so the on-the-wire format is not
  pinned. Pick the right entry from the **audio format selector** in the top
  bar once the deployment is known. When it stabilizes, hard-code the default
  in `app.js` (`state.audioFormat`).
- A more robust VAD: the current `RmsVad` is an energy threshold + hangover
  timer. Drop in [silero-vad-web](https://github.com/snakers4/silero-vad)
  when noise robustness becomes an issue.
- Multi-turn history: each turn currently sends only the new user message
  (the backend handles `history_info` server-side via `session_id`). If you
  need cross-session export, add a "history → JSON" button.
