# Fish Speech S2-Pro

This example serves Fish Speech S2-Pro with the shared native
`SglangBackend` TTS flow.

The graph runs directly without an external `embedding_lookup` / `prepare_conditioning` RPC:
`parse_request -> generate -> decoder`.

Native Rust `entry.parse_request` tokenizes the prompt and marks reference VQ
positions directly in `full_text_ids`. Talker prefill computes reference VQ
embeddings on GPU in `fill_input_buffer_prefill` and overlays them in
`forward` with zero D2H/H2D roundtrips.
It has no session history or external KV pool.

`role_impl/modeling.py` exposes Fish dual-AR through SGLang native model
hooks. Per-request sampling controls and repetition history are staged in
RequestCache model-input buffers, so continuous batches and CUDA Graph replay
do not depend on Python request objects. `model.sample()` exports codec rows as
`audio_codes` and returns their combined embedding for the next AR step.

Text-only requests are handled directly. Voice-clone references must arrive
with `vq_codes`; raw reference audio should be routed through the common audio
encoder once that hook is connected. Decoder stream state is isolated by
generation/request identity.

Run:

```bash
bash omni_flow/examples/fish_speech_s2_pro/install.sh
export OMNI_FLOW_MODEL_ROOT=/path/to/fish-speech-s2-pro
bash omni_flow/examples/fish_speech_s2_pro/start.sh
```

Send a text-only smoke-test request from another terminal:

```bash
bash omni_flow/examples/fish_speech_s2_pro/request.sh \
  "Hello from Fish Speech." /tmp/fish_speech.wav
```

The endpoint defaults to `127.0.0.1:8182`. Override it with
`OMNI_FLOW_TTS_HOST` / `OMNI_FLOW_TTS_PORT`; seed and generation controls use
the corresponding `OMNI_FLOW_TTS_*` environment variables.

For a long, single-generation raw PCM stream:

```bash
bash omni_flow/examples/fish_speech_s2_pro/long_request.sh /tmp/fish.pcm
ffplay -f s16le -ar 44100 -ac 1 /tmp/fish.pcm
```

The default keeps the full text in one AR generation, matching SGLang-Omni and vLLM-Omni streaming. Codec rows are chunked on the fly; the Fish decoder retains bounded codec context, crops it from each output, crossfades PCM chunk boundaries, and keeps CUDA Graph frame buckets enabled. Explicit sentence/clause splitting is accepted only when reference VQ conditioning is present; unconditioned Fish requests are forced into one generation to avoid speaker restarts.
`/webui/config` exposes sampling and initial-chunk controls. Raw
reference-audio voice cloning is not advertised until the audio-encoder graph
edge is connected.
