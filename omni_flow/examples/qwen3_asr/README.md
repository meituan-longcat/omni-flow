# Qwen3-ASR 0.6B / 1.7B

This graph separates the Qwen3-ASR audio tower from the causal decoder. The
audio role dynamically batches variable-duration clips; `join_input` replaces
the single `<|audio_pad|>` source span with the exact number of encoder tokens.
The SGLang model overlays those rows through RequestCache while native text and
decode rows use the decoder embedding table.

The Qwen3-specific audio tower hook and token-length calculation live in
`role_impl/audio_encoder.py`. The shared compute layer loads the adapter from
the `audio_encoder.backend_params.hook_class` configured in `config.yaml`.
The HTTP/NDJSON graph-call hooks are provided by
`omni_flow/compute_flow/entry/entry.py`; this example only declares its API
type and session-page cleanup policy.

Start 0.6B:

```bash
OMNI_FLOW_MODEL_ROOT=/models/Qwen3-ASR-0.6B \
  omni_flow/examples/qwen3_asr/start.sh
```

Start 1.7B:

```bash
OMNI_FLOW_MODEL_ROOT=/models/Qwen3-ASR-1.7B \
  omni_flow/examples/qwen3_asr/start.sh
```

Send a smoke-test request using the Qwen3-ASR reference audio bundled with
`sglang-omni`:

```bash
bash omni_flow/examples/qwen3_asr/request.sh
```

An audio path or URL and language can be provided explicitly:

```bash
bash omni_flow/examples/qwen3_asr/request.sh /data/sample.wav zh
```

Run the shared batching/concurrency smoke test with a local path or URL:

```bash
python omni_flow/examples/tools/asr_request_concurrent.py \
  --audio /data/sample.wav --requests 32 --concurrency 8 --language en
```

The RequestCache embedding width is derived from the checkpoint's nested text
configuration, so no model-size-specific hidden-size environment variable is
required.

Prefix-cache identity is separated from model input. Audio `joined_hash_ids`
differ from the audio-pad IDs consumed by model forward, so the graph binds the
global `kv_cache`. RequestCache keeps the real IDs unchanged, while the global
pool matches pages by audio content. Consequently, two WAV files with the same
audio-pad layout do not alias unless their content hashes match.

The default is near-greedy temperature `0.01`, matching the Qwen3-ASR reference;
pure `0.0` can terminate after the language prefix on small checkpoints.

## Web UI

Start the shared Web UI after the ASR service is ready:

```bash
bash omni_flow/deploy/webui/start.sh
```

The example-owned `webui/model.yaml` exposes two configuration-driven tabs:

- **Chat** uploads or records one complete clip and streams decoder text.
- **Realtime (VAD)** continuously records the microphone, submits a WAV after
  a pause, and queues later utterances while earlier segments are transcribed.

The realtime tab is VAD-segmented rather than a stateful streaming encoder.
Its energy, silence, minimum-duration, and maximum-duration thresholds are
configured in `webui/model.yaml`.
