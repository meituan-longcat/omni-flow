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

### Pure tensor region CUDA graphs (experimental)

Audio encoder and decoder compile specs share an optional `tensor_graph` policy:

```yaml
compile:
  enabled: true
  tensor_graph:
    mode: cuda_graph
    max_capture_buckets: 8
    max_capture_bytes: 0
    fallback_policy: eager
    single_flight: true
```

A spec must declare `tensor_graph_safe=True`: inputs are read-only tensors and
immutable scalar/tuple/dict layout, weights remain frozen, and the target has no
hidden mutable state, RNG ownership, IO, or data-dependent Python branches.
`mutable_module_state` and an outer device graph are rejected. CPU/NPU and
cross-device inputs are currently rejected. Existing compile behavior is
unchanged when `tensor_graph` is absent.

`install_tensor_graph` optionally installs the region directly when the ordinary
compiler installer guards one startup specialization. Every tensor shape,
stride, dtype, device and non-tensor layout value is part of the graph bucket.
The existing bounded graph owner supplies capture, replay, output copies and
physical drain. Regions execute only with gradients disabled. The caller must
invoke compile runner `clear()` after its original physical compute drain and
before releasing model resources; the shared encoder shutdown does this.
Decoder adapters must establish that lifecycle before enabling the policy.

A successful capture is not numerical acceptance. Compare changing real inputs
against eager with the original precision requirement for every target/backend.
Stateful codec steps are not eligible merely because another audio model passed.

Capture budgets include startup probes and all runtime layouts. An `eager`
fallback preserves ordinary calculation when capacity is exhausted; `error`
rejects an unavailable bucket. Callables use logical tensor values, not storage
pointer/alias identity. Clearing compile regions drains all graphs before
restoring their original installers and dropping region bindings.

Cross-rank collectives require coordinated capture, fallback and retirement;
that contract has not been established for these regions. Adapters whose
numerical regions issue such collectives do not declare capture safety.
