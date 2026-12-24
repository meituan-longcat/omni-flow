# Vision encoder abstraction

`vision_encoder` only owns the path from an image/video payload to tokens
consumed by an LLM. Image generation, VAE, and diffusion remain outside this
package.

The reusable layers are:

1. `image_io.py`: image payload decoding.
2. `video_io.py`: shared video payload decoding plus model-family adapters.
3. `base.py`: prepare/collate/forward/split hook contract.
4. `batching.py`: the Vision prepared-ready queue and bounded multi-batch
   pipeline scheduling.
5. `pipeline.py`: bounded preparation, cross-thread device-event ownership,
   and the single-owner forward and publish executors.
6. `role.py`: hook execution, cache I/O, shared-memory output, and dispatch.
7. `cuda_graph.py`: optional static-shape graph cache for hooks without a
   native runner.
8. `registry.py`: registered-family selection and dotted `hook_class` loading.

Model hooks own processor semantics, packed metadata, the actual tower,
checkpoint loading, and output splitting. Application/model-family hooks live
outside this package and are selected with `backend_params.hook_class`; see
`omni_flow/examples/qwen3_vl/role_impl/vision_encoder.py` for a packed ViT,
and `omni_flow/examples/hunyuan_image3_pipeline/role_impl/hunyuan_image3_vision.py`
for a padded SigLIP2 batch.

The removed single-frame `VisionRole` has been superseded by
`VisionEncoderHook` plus `BatchedVisionEncoderRole`. Model tower
implementations, including Hunyuan SigLIP2 and Qwen3-VL, live in their example
packages.

Hooks should keep data-dependent Python shape work (for example spatial
position interpolation) in `collate` and expose only stable tensor inputs through
`graph_forward`. A graph key must describe every static tensor shape/dtype and
any non-tensor value captured by kernels.

`prepare` is request-local work and may run concurrently. It must not mutate
processor/model state shared with another request. `processor_device: cpu`
is the compatibility default. Hooks list additional verified accelerator types
in `supported_processor_accelerators`; a matching actor may select
`processor_device: accelerator`, and its prepared tensors remain on that device
while they wait in the bounded queue.
The prepare worker records a device event after producing the item, and the
single forward owner waits for that event on its own stream before collation.
This transfers stream ownership without a host-wide synchronize or a
device-to-host round trip.

Cache misses are prepared immediately and enter
`VisionPipelineBatchingManager` only when their prepared value is ready. A slow
decoder therefore cannot hold a faster request in the same pre-device cohort.
The manager batches the prepared-ready queue, while preparation for later
requests overlaps the current device forward. `collate`, `forward`, and
`split` remain serialized by a single device executor. Shared-memory
publication uses a separate single-worker executor; with
`max_inflight_batches: 2`, publication for one batch can overlap device work
for the next without permitting concurrent forward owners. `prepare_capacity`
bounds both CPU- and accelerator-resident prepared items. `prepare_workers`
controls the whole request-local prepare call: source loading and decoding,
processor execution, and submission of accelerator work. Hooks that cannot
yet satisfy concurrent preparation may set `vision_encoder.prepare_workers: 1`;
the default is at most four workers.

CPU preprocessing has an independent process-wide intra-op budget. Set
`vision_encoder.prepare_intraop_threads` to bound PyTorch operations used by
fast image processors; this is process-wide and should account for
`prepare_workers` and the actor CPU affinity. CPU preprocessing defaults to
eight intra-op threads. With `processor_device: accelerator`, the default
preserves the actor's host thread setting, but an explicit budget is supported:
video decoding and Qwen frame resizing still execute on the CPU before the HF
processor moves tensors to the accelerator. The setting is applied once during
actor initialization, not temporarily changed by concurrent prepare workers.

CUDA Graph capture is bounded by `cuda_graph_max_entries` (default 8), because
arbitrary image resolutions otherwise retain an unbounded graph/workspace
cache. `cuda_graph_verify_replay` optionally compares the first replay of each
captured key with eager execution and disables that key on a mismatch.
