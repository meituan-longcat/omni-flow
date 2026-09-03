# HunyuanImage-3 e2e

Unified understanding + image generation inference with LLM + Diffusion + Vision Encoder + VAE (5 roles), backed by 4 graphs sharing one set of Roles.

**Recommended GPUs:** 2 × H20

## Prerequisites

Complete steps 1–3 of the [top-level Quick Start](../../../../README.md#quick-start) (Docker image, base installation, Redis) before proceeding.

## 1. Launch

Set the model root directory and start the service:

```bash
export OMNI_FLOW_HUNYUAN3_MODEL_ROOT=/path/to/HunyuanImage-3-Instruct
bash omni_flow/examples/hunyuan_image3_pipeline/e2e/start.sh
```

## 2. Send Requests

```bash
bash omni_flow/examples/hunyuan_image3_pipeline/e2e/request.sh t2t           # text → text (understand)
bash omni_flow/examples/hunyuan_image3_pipeline/e2e/request.sh ti2t          # image + text → text (understand)
bash omni_flow/examples/hunyuan_image3_pipeline/e2e/request.sh t2i           # text → image (direct, bot_task=image)
bash omni_flow/examples/hunyuan_image3_pipeline/e2e/request.sh t2i_distill   # text → image (think_recaption split path)
bash omni_flow/examples/hunyuan_image3_pipeline/e2e/request.sh ti2i          # image + text → image (single image edit)
bash omni_flow/examples/hunyuan_image3_pipeline/e2e/request.sh ti2i_fridge   # 2 images + text → image (fridge magnet fusion)
bash omni_flow/examples/hunyuan_image3_pipeline/e2e/request.sh ti2i_pets     # 3 images + text → image (pets selfie fusion)
```

Generated images are written to `e2e/output/` (override with `OMNI_FLOW_DIFFUSION_OUTPUT_DIR`).
