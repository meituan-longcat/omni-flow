# BAGEL native Omni Flow pipeline

This directory is independent from Lance.  It contains a native SGLang MoT
model, concrete LLM/diffusion roles, Compute Flow VAE/ViT encoders and a
batched VAE decoder.  It does not import vLLM or vllm-omni.

The BAGEL preprocessing, vision encoder, VAE, and embedding definitions are
maintained as compact modules under `role_impl/`, matching the Lance pipeline
layout. No separate repository-root `Bagel` checkout or
`OMNI_FLOW_BAGEL_SOURCE` setting is required. The code was reduced from
ByteDance-Seed/Bagel commit `a2fa77dd8caeefc41e6607ae0ec17408d3f4ee9f`;
the upstream file-level license notices are retained in the vendored modules.

Current verified boundary:

- both graph files parse and compile;
- SGLang's external registry resolves
  `OmniFlowBagelForConditionalGeneration` from this package;
- `llm_config.json` plus BAGEL overrides resolves the real 3584-wide model;
- the checkpoint loader maps both `und` and `moe_gen` transformer routes;
- OpenAI Chat Completions is the single HTTP inference interface.

Release CI validates fixed RealWorldQA/MMMU understanding subsets and four
distinct 768x768 text-to-image requests with 30 denoising steps, including
actual image-quality and paired-reference judges. Image-editing and other
generation settings require their own validation.

The catalog dispatches generation (`text2img`, `img2img`) to `send_request`
and language output (`img2text`, `text2text`) to `understand`.  The common
WebUI adapter forwards only declared sampling/diffusion controls.  A decoder
PNG is exposed to the browser through an opaque, short-lived artifact URL;
the filesystem path is never copied into SSE.  In the `img2img` mode, an
explicit upload wins, otherwise the most recent BAGEL image from the same
model and session is reused as the next edit reference.

The upstream Gradio demo creates a fresh inference context for every click; it
does not persist a chat session. OmniFlow exposes multi-turn only where the
serving path forms a complete context loop:

- `text2text`: multi-turn; generated text and KV/history stay session-scoped.
- `img2img`: multi-turn; the latest output is supplied as the next reference,
  while prompt/input history stays session-scoped.
- `text2img`: single-turn; a generated image is not silently inserted back as
  a model input.
- `img2text`: single-turn; every request requires its own image and the mode is
  not presented as follow-up text chat.

Starting a new WebUI conversation creates a fresh session, so those retained
pages never cross conversation IDs.

Image generation uses compact history metadata and joint-full masks for VAE
and ViT blocks. Diffusion consumes independent immutable `cond`,
`text_uncond`, and `image_uncond` KV prefixes and runs BAGEL's flow-matching
denoise stage with two-scale CFG, timestep shift/interval, and edit-latent
initialization.

```bash
bash omni_flow/examples/bagel_pipeline/start.sh
OMNI_BACKEND_URL=http://127.0.0.1:8181 \
  bash omni_flow/deploy/webui/start.sh

python omni_flow/examples/bagel_pipeline/request.py \
  --task img2text \
  --image omni_flow/examples/qwen3_vl/demo.jpeg \
  --prompt "Describe this image briefly."
```

The start script defaults to the local BAGEL checkpoint path and can be
overridden with `OMNI_FLOW_MODEL_ROOT`.

The two-GPU profile admits eight graph requests at the entry and CI queue,
while the LLM and diffusion backends each retain a four-request execution
limit. This leaves capacity for understanding while long diffusion requests
occupy the other GPU. Keep the entry and CI admission limits aligned. Release
uses two excluded warmup requests per understanding workload and one excluded
two-step generation warmup; the measured batch remains 12 + 12 + 4 requests.

The request helper and WebUI use BAGEL's official image-quality defaults:
1024x1024, 50 timesteps, text CFG 4.0, CFG interval `[0.4, 1.0]`, and
timestep shift 3.0. Very short runs such as `--steps 2` are useful only as a
connectivity smoke test; their images are not representative of model quality.
