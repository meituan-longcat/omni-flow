# VAE decoder

The package separates decoder infrastructure from model semantics.

`ImageDecoderRole` owns actor lifecycle, actor-local device selection,
shared-memory input materialization, contract-aware dynamic batching, optional
device-graph replay, output naming and PNG persistence. `VaeDecoderRole` is its
thin specialization for the `latent + decode_metadata_json` ABI; latent
decoders implement `_decode_batch` without reimplementing the actor shell.
`DiffusionVaeDecoderRole` adds the RequestCache-to-latent bridge, SGLang
pipeline-stage lifecycle, and the default diffusers-layout VAE stage used by
split diffusion graphs.

Model-specific code remains in examples:

- HunyuanImage-3 subclasses `DiffusionVaeDecoderRole` and supplies its sharded
  checkpoint loader plus Conv3D decode stage.
- LongCat Next subclasses `ImageDecoderRole` with a discrete `[N, codebooks]`
  VQ-token ABI, then performs batched codebook lookup, transformer coarse
  decoding and refiner/VAE execution. Its LLM output is not mislabeled as a
  VAE latent.
- BAGEL and Lance subclass `VaeDecoderRole` and use the common latent + JSON
  metadata protocol. Their graphs opt into `BatchingStrategy.DynamicBatching`;
  mixed resolutions are grouped into exact-shape buckets rather than padded
  before convolutional decode.

Both roles use the shared `utils.device.DeviceAdapter`, exactly like encoder
roles. CUDA and Ascend NPU activation/autocast/cache operations are available today. The diffusion
stack must also support the selected accelerator; device resolution alone does
not make a CUDA-only model operator portable.

`video_io.write_rgb_video` lives in this package because it is an output
adapter for VAE-decoded RGB frame batches. Model implementations may reuse it
without moving codec-specific behavior into the repository-wide utility layer.

Complete videos, streaming H.264 fragments and joint audio/video muxers share
`compute_flow.decoder.video_encoding.configure_canonical_h264`. It selects
x264 CPU-independent algorithms before encoding, retaining caller CRF, preset,
thread count and latency policy. This avoids CPU-dependent pixel variability
without disabling SIMD; it does not promise identical output across codec
versions, thread configurations or compression settings.
