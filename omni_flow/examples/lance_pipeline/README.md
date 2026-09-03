# Lance native Omni Flow pipeline

Lance is deployed separately from BAGEL. Image and video tasks use different
official checkpoints. The default entry therefore loads `Lance_3B` and serves
the image generation/editing and understanding graphs:

The Lance tokenizer, media preprocessing, vision encoder, and Wan VAE model
definitions are maintained as compact modules under `role_impl/`. No separate
Lance source checkout or `OMNI_FLOW_LANCE_SOURCE` setting is required. Model,
ViT, and VAE checkpoint paths remain external and configurable.

```bash
bash omni_flow/examples/lance_pipeline/start.sh
```

Select the matching mode explicitly when serving video tasks:

```bash
OMNI_FLOW_MODEL_ROOT=/models/Lance/Lance_3B \
  bash omni_flow/examples/lance_pipeline/start.sh --mode image

OMNI_FLOW_MODEL_ROOT=/models/Lance/Lance_3B_Video \
  bash omni_flow/examples/lance_pipeline/start.sh --mode video
```

Video mode also loads the image owner graph so all shared roles and global
pools have one definition, but its public WebUI manifest remains video-only.
Do not use `Lance_3B_Video` for image-quality evaluation: upstream Lance routes
image tasks to `Lance_3B` and video tasks to `Lance_3B_Video`. A single static
Compute Flow deployment intentionally hosts one of those checkpoints at a time.

OmniFlow's aggregate image-and-video WebUI is retained in `webui/model.yaml`
and can be selected with `--mode all`. This compatibility mode uses the video
checkpoint for its single shared backbone; use the default image mode for
official image quality.

Graphs:

- `graph_image.py`: `text2img` and `image_edit`.
- `graph_video.py`: `text2video`, `image2video`, and `video_edit`.
- `graph_understand.py`: image/video to text.

All generation graphs follow the Hunyuan abstraction: the LLM publishes only
the complete conditional prefix into the global `kv_cache`, graph edges carry
only its length and branch metadata, and diffusion locally prefills guidance
baselines before denoising. Native Lance code owns
the sensitive details: edit noise queries reuse the reference VAE mRoPE
coordinates, cond/CFG reuse one stochastic VAE sample, and I2V fixes the first
latent-frame indexes throughout denoising.

Stage contract:

- encoder: Qwen2.5-VL consumes packed visual patches and returns merged 2048-D
  tokens; Wan2.2 VAE consumes edit/reference media and returns `[N,T,H,W,48]`
  condition latents plus grids.
- LLM: rebuilds the upstream packed text/visual/latent sequence, runs the
  common `generate` interface in conditional-prefill mode and publishes one
  immutable conditional KV prefix.
- diffusion: reads that global conditional KV, constructs text-unconditional
  locally and optionally constructs Lance's hierarchical text+ViT-unconditional
  baseline, then runs `generate_image`, returning `[T,H,W,48]`.
- decoder: Wan2.2 converts the latent to a PNG or MP4 path.

All four stages are Compute Flow roles. The repository-local Lance PyTorch
implementation supplies model math and data transforms; no external serving
runtime is imported.

WebUI manifests are checkpoint-specific:

- `webui/model_image.yaml`
- `webui/model_video.yaml`

Each manifest selects its graph explicitly: image generation/edit uses
`generate_image`, video generation/edit uses `generate_video`, and visual
understanding uses `understand`.  Decoder PNG/MP4 files are streamed as small
opaque artifact URLs rather than embedding media bytes in SSE.  Multi-turn
editing is reference-media chaining: an explicit upload takes priority;
otherwise the latest assistant image/video from the same locked model and
session is selected as the next reference. Old diffusion KV is not retained.
This matches Lance's advertised multi-turn consistency-editing capability.
Accordingly only `image_edit` and `video_edit` are marked multi-turn;
text/image/video generation and visual understanding remain single-turn.

Cache-DiT is enabled for every diffusion request. Requests remain concurrently
admitted, while the diffusion scheduler dispatches singleton physical forwards
so request-local cache state is never bypassed by cross-request fusion. The accepted TP2/H20
30-step image profile (`threshold: 0.05`) skipped 9 suffix executions and
reduced measured request latency from 15.536 s to 12.583 s (19.0%). With a
fixed seed, cache-on versus cache-off measured 31.35 dB image PSNR and 0.9941
global SSIM. The nightly `cache_dit_image_perf` suite keeps this single-request
comparison separate from the dynamic C4 throughput suite.

After starting either checkpoint service, start the shared UI with:

```bash
OMNI_BACKEND_URL=http://127.0.0.1:8181 \
  bash omni_flow/deploy/webui/start.sh
```

The native request tool uses the same graph mapping, for example:

```bash
python omni_flow/examples/lance_pipeline/request.py \
  --task text2video --prompt "paper boats drifting downstream" --num-frames 61
```
