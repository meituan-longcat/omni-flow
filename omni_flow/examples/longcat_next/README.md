# LongCat-Next

Full-modality conversational inference with LLM + Vision Encoder + Audio Encoder + Image Decoder + Audio Decoder (5 roles).

**Recommended GPUs:** 4 × H800

## Prerequisites

Complete steps 1–3 of the [top-level Quick Start](../../../../README.md#quick-start) (Docker image, base installation, Redis) before proceeding.

## 1. Install Multimodal Dependencies

LongCat-Next requires additional packages on top of the base installation. Run:

```bash
bash omni_flow/examples/longcat_next/create_env_longcat.sh
```

This creates a dedicated virtual environment (`.venv-longcat`) and installs multimodal packages such as `diffusers`, `transformers`, `flash_attn`, `decord`, `librosa`, and others.

## 2. Launch

Set the model root directory and start the service:

```bash
export OMNI_FLOW_LONGCATNEXT_MODEL_ROOT=/path/to/longcat_next
bash omni_flow/examples/longcat_next/start.sh
```

## 3. Send Requests

```bash
bash omni_flow/examples/longcat_next/request/request.sh         # text → text
bash omni_flow/examples/longcat_next/request/request_img.sh     # image + text → text
bash omni_flow/examples/longcat_next/request/request_aud.sh     # audio → text
bash omni_flow/examples/longcat_next/request/request_aud_tts.sh # audio + text → audio
bash omni_flow/examples/longcat_next/request/request_img_gen.sh # text → image
```
