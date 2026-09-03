# OmniFlow WebUI discovery design

## Discovery flow

The browser owns one editable Entry origin. Its default is
`http://127.0.0.1:8181`.

```text
browser
  └─ GET WebUI /api/entry?entry_url=...
       ├─ WebUI polls Entry GET /health every 3 seconds
       └─ after Entry is reachable, WebUI loads GET /webui/config once
            └─ renders models, modes, modalities, parameters, and constraints
```

The WebUI never reads a remote work directory and never scans local example
directories. This works when Entry and WebUI do not share a filesystem.

## Entry contract

`EntryImpl` resolves its configuration in this order:

1. `WEBUI_CONFIG_PATH` class attribute
2. `OMNI_FLOW_WEBUI_CONFIG`
3. `<directory containing concrete entry.py>/webui/model.yaml`

The file is read and validated once during Entry construction. Missing files
are optional: Entry startup continues and `GET /webui/config` returns 404.
Malformed files fail Entry startup because advertising an invalid UI contract
is unsafe.

`EntryImpl.mount_webui_http()` exposes:

- `GET /webui/config`
- optionally `GET /v1/models`

Entries that manually create their outer HTTP server call
`mount_webui_http(server, mount_models=False)` when they already provide a
specialized model-list endpoint.

The HTTP response adds runtime-only metadata:

```json
{"_entry": {"api": "openai_chat"}}
```

ASR examples set `Entry.WEBUI_API = "asr_ndjson"`. This replaces the old YAML
`protocol` field: transport behavior belongs to executable Entry code, while
the YAML file describes UI/model capabilities.

## model.yaml schema

The address and process lifecycle are intentionally absent. Do not configure
`base_url`, `health_url`, `launch`, or `protocol`.

```yaml
service:
  id: qwen3-asr-local
  name: Qwen3-ASR

models:
  - id: qwen3-asr-realtime
    family: qwen3-asr
    task: speech_recognition
    mode: realtime

    capabilities:
      input_modalities: [audio]
      output_modalities: [text]
      streaming: true
      interrupt: true
      multi_turn: true

    realtime:
      enabled: true
      vad:
        enabled: true
        strategy: browser_rms_vad
        sample_rate_hz: 16000
        energy_threshold: 0.025
        min_speech_ms: 64
        silence_ms: 800
        min_segment_ms: 250
        max_segment_ms: 15000
        interrupt_on_speech: false
      video:
        enabled: false

    constraints:
      attachments:
        image: {min: 0, max: 0}
        audio: {min: 0, max: 1}
        video: {min: 0, max: 0}
        file: {min: 0, max: 0}
```

Every model must explicitly provide non-empty `input_modalities` and
`output_modalities`. It must also provide boolean `realtime.enabled`,
`realtime.vad.enabled`, and `realtime.video.enabled`. Enabled VAD requires
a strategy. The browser treats missing modalities as unsupported and enforces
attachment min/max values.

## Status and caching

The Entry config is cached after a successful fetch. Normal polling calls only
`/health`. While Entry is absent or no config has been loaded, each polling
cycle retries `/webui/config`; therefore WebUI may start before Entry.

Changing Entry URL clears the cached catalog and session routing state. The
catalog fingerprint contains both Entry origin and canonical config content.

## Routing

The WebUI proxy routes only to the selected Entry origin.

- `openai_chat`: forwards to `/v1/chat/completions`
- `asr_ndjson`: wraps the request for `/request` and converts NDJSON text
  chunks to OpenAI-compatible SSE

The browser never supplies `base_url` or `service_id` in inference
requests.
