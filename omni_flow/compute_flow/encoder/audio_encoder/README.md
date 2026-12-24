# Batched audio encoders

This package is the model-independent audio-tower boundary for OmniFlow. A
model hook owns payload decoding, feature extraction, padding, one device
forward, and output splitting. `BatchedAudioEncoderRole` owns DynamicBatching
and MemoryManager I/O. Concrete adapters live with their model integrations
under `omni_flow/examples` and are loaded through `backend_params.hook_class`.

The graph must opt in explicitly:

```python
audio_emb = audio_encoder.encode(
    inputs=[audio],
    batching_strategy=BatchingStrategy.DynamicBatching,
)
```

and the role config controls admission:

```yaml
audio_encoder:
  dynamic_batching:
    encode: {max_batch_size: 16, max_wait_ms: 10, max_concurrent_batches: 1}
  backend_params:
    model_family: qwen3-asr
    hook_class: omni_flow.examples.qwen3_asr.role_impl.audio_encoder.Qwen3ASRAudioEncoderHook
```

Whisper features have fixed shapes, so its hook supports one CUDA Graph per
configured batch-size bucket. Qwen3-ASR removes padding and packs valid mel
frames; its audio-tower shape is data dependent and therefore runs eagerly.
The Qwen3 causal decoder remains on SGLang's normal CUDA Graph path.

Cross-request encode caching is enabled by default. A hit is completed before
dynamic-batch admission and skips payload preparation and model forward. The
cache key covers the payload, preprocessing options, hook class/config, model
path, dtype, and output name; inputs that cannot be represented safely in the
deterministic key bypass caching. Embeddings and any reference-artifact tensors
are packed into one atomic shared-memory cache entry. Set
`OMNI_FLOW_AUDIO_ENCODE_CACHE=0` to disable the cache.

Whisper is encoder-decoder and must not be treated as a causal LM with audio
embeddings inserted into token positions. Its example-owned end-to-end role
preserves cross-attention and batches `generate()` by compatible language,
task, and max-token controls. With `enable_cuda_graph: true`, fixed Whisper
encoder shapes use `torch.compile(mode="reduce-overhead")` and a static decoder
cache.

CPU contract tests:

```bash
pytest -q omni_flow/compute_flow/encoder/audio_encoder/tests/test_audio_encoder_contracts.py \
  omni_flow/compute_flow/encoder/audio_encoder/tests/test_role_cache.py \
  omni_flow/compute_flow/encoder/audio_encoder/tests/test_audio_encoder.py \
  omni_flow/examples/qwen3_asr/tests/test_audio_encoder.py \
  omni_flow/examples/whisper_asr/tests/test_asr_backend.py
```

The tests do not download checkpoints. A GPU checkpoint smoke test is expected
in the deployment environment because model weights are not part of this repo.
