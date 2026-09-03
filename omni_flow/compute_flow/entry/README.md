# Entry compute node

`EntryImpl` is the reusable external HTTP boundary for OmniFlow graphs. It
owns Entry startup, optional `webui/model.yaml` publication, model discovery,
timeline routes, and the default streaming graph-call NDJSON adapter.

Examples normally inherit `EntryImpl` and customize class attributes or
hooks:

- `WEBUI_API`
- `GRAPH_HTTP_SESSION_PAGE_NAMES`
- `graph_http_output_text()`
- `graph_http_finish_payload()`

## Streaming audio responses

`EntryImpl.graph_audio_response()` is the common graph-to-HTTP audio boundary.
It is intentionally owned by the generic Entry compute flow rather than TTS,
so speech-to-speech and future multimodal graphs can reuse the same output
path. A caller supplies one or more graph calls whose results contain ordered
normalized PCM frames and a sample rate.

- Offline responses concatenate all graph calls and return one mono 16-bit WAV.
- Streaming responses write mono signed 16-bit PCM as soon as each graph result
  arrives, or base64 NDJSON when compatibility framing is requested.
- Sequential graph calls support long-text or other segmented generation while
  every individual call remains eligible for normal cross-request batching.
- Sample-rate consistency, client cancellation, PCM conversion, and stream
  finalization are handled once in `EntryImpl`.

## Session lifetime

An HTTP response ending is not a session-lifetime signal. Entry therefore does
not purge global-parameter pages or expose a per-example cleanup-page list.
Session lifetime is owned by an explicit external lifecycle controller; request
admission limits protect capacity independently of HTTP connection lifetime.
