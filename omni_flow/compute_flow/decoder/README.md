# Decoder compute flow

`decoder/` contains model-independent output-side runtimes:

- `audio_decoder/` owns stream state, fair micro-batching, overlap and optional
  accelerator graph replay. Model codec/vocoder implementations remain hooks
  under their examples.
- `vae_decoder/` contains the common `ImageDecoderRole` actor shell and its
  `VaeDecoderRole` latent-protocol specialization. HunyuanImage-3 and LongCat
  Next keep checkpoint loaders and model semantics under `examples/`.
- `action_decoder/` owns one-shot action-chunk batching, hook selection,
  optional shape-bucketed accelerator graph capture, tensor-preserving
  normalization and response publication. VLA examples keep learned heads
  plus model/embodiment policy (including epsilon choices) in their hooks.

Encoder and decoder device operations share `compute_flow/utils/device.py`.
Roles and hooks use a device-bound `DeviceAdapter`; CUDA and Ascend NPU behavior
is supplied by the common `DeviceBackend` registry. Another accelerator can
register one backend without changing either runtime. Graph capture uses the separate `decoder/graph.py`
factory. CUDA and NPU audio graph runners are provided, with eager fallback if
capture is disabled or unsupported for a model/operator.

## Shared depth-transformer graph runtime

`depth_transformer.py` provides the common capture/replay lifecycle for short
autoregressive multi-codebook heads. Model families retain their own tensor
forward implementation and identify a static bucket by family, task, and batch
size. The shared runner owns fixed graph inputs, warmup, per-bucket failure
isolation, replay, and eager fallback through the device graph registry.

LongCat-Next uses it for audio and image depth-transformer heads. PersonaPlex
uses the same runner for its eight-step Moshi Depformer. Pure tensor inputs are
required: request objects, Python-list-to-device conversion, state machines,
and dynamic-shape post-processing remain outside the captured function.
