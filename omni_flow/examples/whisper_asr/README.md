# Whisper large-v3 / large-v3-turbo

This example uses two compute roles on separate execution layers:

1. `audio_encoder` runs the common
   `omni_flow.compute_flow.encoder.audio_encoder.role.BatchedAudioEncoderRole`; the
   Whisper specialization only implements `AudioEncoderHook`. It performs one
   real batched encoder forward and publishes `[1500, d_model]` hidden states
   per request through MemoryManager.
2. `decoder` uses the normal `SglangBackend.generate` path. When the common
   backend sees the optional `encoder_hidden_states` input, it attaches that
   tensor to the same SGLang engine request. Decoder prefill
   uses causal self-attention and full cross-attention, creating decoder self
   K/V and fixed encoder cross K/V in SGLang's native KV pool. Subsequent decode
   steps reuse both caches and are continuously batched by SGLang.

The decoder actor does not load or execute the Whisper encoder. It registers a
model-owned external SGLang implementation and multimodal processor from
`role_impl/modeling`; no files under `sglang/` are modified. Its runtime config
sets `encoder_layers: 0`, so SGLang allocates KV layers only for decoder self
attention and decoder cross attention rather than reserving unused encoder
attention slots.

Install/update the project dependencies before launching. In particular,
Whisper requires `librosa>=0.11.0`; an older partial librosa installation can
make Transformers fail while importing `AutoProcessor`.

Both stages support batching. The audio encoder uses OmniFlow dynamic batching
with batch buckets 1/2/4/8/16 and optional CUDA Graph replay. The decoder uses
SGLang continuous batching and its native Whisper cross-attention CUDA Graph
path. `stream_interval=1` makes `output_tokens` token-incremental; decoded text
can occasionally have an empty delta while a tokenizer waits for a complete
UTF-8 sequence.

```bash
OMNI_FLOW_MODEL_ROOT=/models/whisper-large-v3-turbo \
  bash omni_flow/examples/whisper_asr/start.sh
```

Use `/models/whisper-large-v3` for large-v3. By default both execution layers
share one GPU bundle; increase or split resource groups if encoder/decoder need
dedicated devices.

Send a request using the bundled reference audio:

```bash
bash omni_flow/examples/whisper_asr/request.sh
```

Or provide an audio path/URL and language:

```bash
bash omni_flow/examples/whisper_asr/request.sh /data/sample.wav zh
```

Concurrency smoke test:

```bash
python omni_flow/examples/tools/asr_request_concurrent.py \
  --audio file:///data/sample.wav --requests 32 --concurrency 8 --language en
```

Targeted unit tests (the repository SGLang checkout must be first on
`PYTHONPATH`):

```bash
PYTHONPATH="$PWD/sglang/python:$PYTHONPATH" \
  pytest -q omni_flow/examples/whisper_asr/tests/test_asr_backend.py
```

## Web UI

After starting Whisper, launch the shared Web UI:

```bash
bash omni_flow/deploy/webui/start.sh
```

`webui/model.yaml` declares both the **Chat** and **Realtime (VAD)** tabs. Chat
transcribes a complete upload or recording. Realtime records continuously and
queues complete VAD utterances; Whisper still receives one complete segment per
encoder call. The VAD maximum segment is kept below Whisper's 30-second input
window and can be adjusted in the example-owned configuration.
