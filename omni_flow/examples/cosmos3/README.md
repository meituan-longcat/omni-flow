# Cosmos3 Edge/Nano on Omni Flow

This directory serves the local `Cosmos3-Edge` and `Cosmos3-Nano` full
checkpoints through explicit generation and multimodal-reasoning graphs.
Its model code uses the local Compute Flow and SGLang runtime only; it does not
import model implementations from Transformers, Diffusers, vLLM-Omni, or the
Cosmos reference repository.

## Execution graph

1. `llm.parse_request` applies the checkpoint tokenizer/chat template.
2. `llm.generate` is prefill-only: the UND route writes K/V directly to the
   shared `kv_cache` global parameter.
3. `diffusion.generate` runs the GEN route and UniPC scheduler. Video patches
   use 3-D mRoPE; action tokens use the same sequence and domain-aware heads.
4. The common batched VAE decoder returns an MP4, or the common batched action
   decoder returns a structured `[horizon, dimension]` array.

Generator requests are stateless. The complete positive prompt is prefetched
for each HTTP invocation, and its request-scoped K/V is handed from the `llm`
actor to the separate diffusion Transformer without a Python copy.

The `reason` graph is separate and contains no diffusion step:

1. `reasoner_llm.parse_request` renders the multimodal chat turn.
2. The dynamically batched `vision_encoder.encode` runs the checkpoint ViT.
3. The vision encoder expands sampled video frames into token-aligned timestamp
   spans and pads the main/deepstack embeddings onto the visual-token rows.
   `reasoner_llm.join_input` only replaces the original source span and builds
   the exact three-axis positions; it has no Cosmos video-processing branch.
4. `reasoner_llm.reason` performs ordinary causal AR decoding using
   request-scoped `history_info` and `kv_cache` pages.

The two image paths are intentionally different: image-to-video passes a VAE
latent to diffusion, while image/video reasoning passes ViT features to the AR
decoder. Generator images are never converted into ViT prompt tokens.
Nano and Edge use separate internal Reasoner graph definitions because only
Nano owns deepstack rows; both expose the same external `reason` graph name.

`kv_cache` is never copied into a Python cache object or serialized. HTTP page
state is released when each response finishes, including Reasoner pages. A
Reasoner client implements multiple turns by sending the complete `messages`
history on every request; generator media/action state is likewise explicit.
Do not reuse one `session_id` for concurrent in-flight calls.

## Modes

- `generate_video`: `text_to_video` or `image_to_video`
- `predict_action`: `policy` or `inverse_dynamics`; returns the predicted action
  chunk only (the upstream combined video-plus-action payload is intentionally
  narrowed by this API)
- `forward_dynamics`: condition image/video plus a JSON `[T,D]` action chunk
- `reason`: image/video plus text to streamed text; supports client-supplied
  multi-turn `messages`

The browser exposes these as model-mode buttons. Actions remain structured
JSON; they are not converted to special text tokens. Cosmos generation is
long-running batch inference, not a realtime WebSocket model, so the catalog
does not falsely advertise realtime video even though final artifacts stream
through graph NDJSON.

Video lengths must be `4k+1` because the Wan VAE compresses time by four. This
example uses a compact 480x832, 121-frame video preset for both variants; the
upstream Nano quality default is larger. Action modes follow the upstream
defaults: 16 actions/17 frames, 30 solver steps, CFG 1.0, and flow shift 5.0.
One-step, one-frame requests are useful only as graph smoke tests and are not
meaningful quality samples.

## Start

```bash
bash omni_flow/examples/cosmos3/start.sh edge
bash omni_flow/examples/cosmos3/start.sh nano
```

The default checkpoint root is
`/mnt/dolphinfs/ssd_pool/docker/user/hadoop-hldy-nlp/IA/xiaobin14/models/nvidia`.
Only complete checkpoints are accepted; no LoRA/PEFT discovery or merge path
exists.
