# Qwen3-TTS

This example serves Qwen3-TTS 0.6B/1.7B with the shared native
`SglangBackend` TTS flow.

The graph follows the join-input pattern used by `llama_moe_asr`:
`parse_request -> prepare_conditioning -> join_input -> generate -> decoder`.

`prepare_conditioning` only builds speaker/reference conditioning. Qwen text
and ordinary codec embeddings are composed inside talker `forward`; sparse
conditioning rows are then overlaid by the RequestCache mask.
There is no session history or external KV pool.

`role_impl/modeling.py` supplies SGLang's native model hooks. Prompt
preprocessing retains the official layout but exports only speaker/reference
rows; `model.sample()` samples the semantic token, runs the subtalker predictor, writes
`audio_codes`, and returns the feedback embedding for the next AR step.
The official speech tokenizer remains in the batched audio decoder role.

`spawn_compat/sitecustomize.py` applies the Transformers 5.x shim and registers
`Qwen3TTSConfig` during Python startup. This is required because each SGLang
scheduler is a fresh interpreter: it unpickles `qwen_tts` classes and reads the
checkpoint through `AutoConfig` before normal model initialization runs. The
compatibility path is scoped to this example by `start.sh`.

Run:

```bash
bash omni_flow/examples/qwen3_tts/install.sh
bash omni_flow/examples/qwen3_tts/start.sh
```

Send a smoke-test request from another terminal:

```bash
bash omni_flow/examples/qwen3_tts/request.sh \
  "你好，欢迎使用 OmniFlow。" /tmp/qwen3_tts.wav
```

The endpoint defaults to `127.0.0.1:8182`. Override it with
`OMNI_FLOW_TTS_HOST` / `OMNI_FLOW_TTS_PORT`; voice, seed and generation
controls use the corresponding `OMNI_FLOW_TTS_*` environment variables.
Ordinary requests reserve up to 512 codec tokens (about 42 seconds at 12 Hz)
so concurrent synthesis does not over-reserve the talker KV cache. Set
`OMNI_FLOW_TTS_MAX_NEW_TOKENS` explicitly for longer uninterrupted speech;
`long_request.sh` keeps the 2048-token long-form budget.

For a long, continuous codec-token raw PCM stream:

```bash
bash omni_flow/examples/qwen3_tts/long_request.sh /tmp/qwen3_tts.pcm
ffplay -f s16le -ar 24000 -ac 1 /tmp/qwen3_tts.pcm
```

`initial_codec_chunk_frames` controls the first decoder chunk; later chunks use
25 frames and bounded Qwen decoder left context. `long_request.sh`, the WebUI,
and CI keep punctuation within one talker generation and decoder stream.
Sentence/clause splitting remains an explicit fallback for prompts that cannot fit
the model context; each segment is a new generation and may introduce a
voice/prosody boundary. `/webui/config` exposes
built-in speaker, language, task-template, long-text and sampling controls.
The loaded Qwen checkpoint must support the selected `CustomVoice` or
`VoiceDesign` task.
