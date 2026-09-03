# LongCat-Next

Full-modality conversational inference with LLM + Vision Encoder + Audio Encoder + Image Decoder + Audio Decoder (5 roles).

**Recommended GPUs:** 4 × H800

## Prerequisites

Complete steps 1–3 of the [top-level Quick Start](../../../../README.md#quick-start) (Docker image, base installation, Redis) before proceeding.

## 1. Launch

LongCat-Next uses the same Python environment as OmniFlow. The encoder and decoder actors reuse the common `compute_flow` runtimes and backend-neutral modeling utilities; no dedicated virtual environment is created.

Set the model root directory and start the service:

```bash
export OMNI_FLOW_LONGCATNEXT_MODEL_ROOT=/path/to/longcat_next
bash omni_flow/examples/longcat_next/start.sh
```

The launchers keep remote decoder graph contexts alive for up to 1800 seconds
while the LLM produces image or audio tokens. This prevents a valid long
generation from crossing the control-flow default 30-second idle-retirement
window. Deployments with a stricter request deadline can override the value
with `OMNI_FLOW_LONGCAT_REMOTE_CONTEXT_IDLE_TTL_SEC`; temporary decoder buffers
are still released at genuine idle boundaries.

## 2. Send Requests

```bash
bash omni_flow/examples/longcat_next/request/request.sh         # text → text
bash omni_flow/examples/longcat_next/request/request_img.sh     # image + text → text
bash omni_flow/examples/longcat_next/request/request_aud.sh     # audio → text
bash omni_flow/examples/longcat_next/request/request_aud_tts.sh # audio + text → audio
bash omni_flow/examples/longcat_next/request/request_img_gen.sh # text → image
```
