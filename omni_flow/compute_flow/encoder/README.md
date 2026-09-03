# Encoder ownership and example inventory

`compute_flow.encoder.BatchedEncoderRoleBase` owns behavior that is identical
for audio, vision, text and VAE encoder actors:

- actor device/dtype lifecycle and one serialized forward executor;
- framework dynamic-batch admission and cache-hit short circuiting;
- per-member cache lookup, mixed hit/miss execution and cold-miss deduplication;
- hook `prepare -> collate -> forward/graph_forward -> split` execution;
- request-order restoration, cache publication and batch diagnostics.

The modality packages own their transport contracts:

- `audio_encoder`: audio payload extraction, `AudioEncoderResult` and optional
  `AudioReferenceArtifact` outputs;
- `vision_encoder`: image/video payload extraction, `VisionEncoderResult`,
  auxiliary tensors and cache manifest reconstruction.
- `text_encoder`: prompt extraction, multi-encoder tensor bundles, original
  shape manifests and the SGLang `TextEncodingStage` implementation;
- `vae_encoder`: image payload extraction, projected VAE latents/spatial-grid
  outputs, resolution-aware batching and cache manifest reconstruction.

Every model implementation owns its processor, weight layout, model forward,
output-length rules and any model-specific auxiliary tensors. Those details
must live in a modality hook, never in the common roles. VAE encode and decode
are separate deployments: decode stays in
`compute_flow/decoder/vae_decoder/`, while image-to-latent processing lives
behind a model hook in `encoder/vae_encoder`.

`utils.device.DeviceAdapter` is the accelerator boundary shared by encoder and
decoder roles. CUDA supports optional graph capture; Ascend NPU activates `torch_npu`, uses its
autocast implementation and deliberately runs eager forwards while retaining
the same dynamic batching and cache behavior. Additional accelerators can
register a `DeviceBackend` without changing modality roles.

## Current examples

| Example | Audio | Vision | Text / VAE | Integration |
| --- | --- | --- | --- | --- |
| `qwen3_asr` | yes | no | no | common role + example hook |
| `whisper_asr` | yes | no | no | common role + example hook |
| `llama_moe_asr` | yes | no | no | common role + example hook; CUDA/NPU configs |
| `qwen3_vl` | no | yes | no | common role + example hook |
| `hunyuan_image3_pipeline/e2e` | no | yes | VAE | common vision/VAE roles + example hooks; decoder remains separate |
| `qwen3_omni` | yes | yes | no | two common roles + example hooks |
| `minicpmo_4_5` | yes | yes | no | two common roles + example hooks |
| `longcat_next` | yes | yes | no | two common roles + LongcatNext hooks |
| `personaplex` | stateful Mimi | no | no | thin cancellation subclass of common audio role + example hook |
| `fish_speech_s2_pro` | reference codec hook | no | no | hook contract is tested; production graph currently conditions inside `talker` |
| diffusion split (`example_flux`) | no | no | text | common text role + SGLang hook; CUDA/NPU entries |

`longcat_lion` intentionally remains outside these common role interfaces. Its
chunk graph has separate vision and audio roles backed by the checkpoint's
native preprocessing runtime; both return `ext_emb` plus the full
`ext_input_ids` sequence needed to retain video timestamp tokens. Its
standalone `vit_encoder` consumes Triton's packed byte/size/config protocol
rather than a single graph image/video payload. Their scheduling and public
interfaces are different from the hook-backed modality roles; model utilities
remain local to that example instead of leaking into `compute_flow`.

## Extension rule

New examples should configure `BatchedAudioEncoderRole` or
`BatchedVisionEncoderRole`/`BatchedTextEncoderRole`/`BatchedVaeEncoderRole`,
mark graph calls as `DynamicBatching`, and provide
only a model hook in `examples/<model>/role_impl`. A custom role is justified
only when the public graph contract or actor lifecycle cannot be represented by
the modality hook contract (for example a composite TP worker or a stateful
cancel method); such a role should still subclass the common role when that is
possible, as PersonaPlex does.
