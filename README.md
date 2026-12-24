![Omni-Flow Logo](assets/omni_flow.png)


A Rust-native workflow orchestration and distributed KV cache sharing framework for multimodal inference.

## About

Multimodal inference pipelines span vision and audio encoders, disaggregated Prefill/Decode LLMs, Diffusion, and realtime media frontends. Omni-Flow unifies them through three clean layers backed by built-in service discovery and a self-forming Redis metadata service:

- **Control Flow** — Rust-native declarative graph engine (`y = a(x); z = b(y)`) isolating role interfaces to enable affinity routing, live role conversion, and unified graph-call fault cleanup.
- **Data Flow** — Disaggregated Rust data plane managing globally pooled L1/L2/L3 KV cache (`global_param`), sharded transient tensor LRU pools (`tmp_param`), and zero-copy shared weights (`weight_share`) across HBM, host RAM, local NVMe SSD, and shared cold storage over NVLink and RDMA.
- **Compute Flow** — Building-block multimodal components covering encoders, decoders, [SGLang](https://github.com/sgl-project/sglang) LLMs, Diffusion, tokenizers, realtime media frontends, and unified NVIDIA GPU / Ascend NPU adapters.

> 📄 See the technical report: [arxiv](https://arxiv.org/pdf/2606.31093)

## What's New in v0.4.0

> 📖 Detailed Technical Report ([English](docs/TECHNICAL_REPORT_v0.4.0.md) | [中文](docs/TECHNICAL_REPORT_v0.4.0_zh.md)) · Release Notes ([English](docs/RELEASE_NOTES_v0.4.0.md) | [中文](docs/RELEASE_NOTES_v0.4.0_zh.md))

**Omni-Flow v0.4.0** is a full production overhaul — **zero external centralized services required**, deploying as simply as a stateless service:

- **Full-Stack Rust Rewrite**: 500K+ lines of native Rust across orchestration, data plane, HTTP entry, and preprocessing deliver microsecond dispatch, zero overhead vs. standalone SGLang, and faster cross-node disaggregated PD.
- **Control Flow · Live Role Conversion, Affinity Routing & Fault Cleanup**: Zero-downtime role switching with strict KV/weight reuse, Short/Long Prefill TTFT protection, free multi-topology mixing, 4D affinity routing, and unified `graph call` resource release on any role failure.
- **Data Flow · Global KV Pooling, Fine/Macro Pages & Multi-Way Loading**: Logical macro-page management over physical fine-page storage shrinks global metadata by `64×–256×`, accelerates both global and local prefix matching, natively attaches SWA/Linear checkpoints, and unifies Prefill→Decode preloading, Decode→Prefill writeback, and Long→Short Prefill relay.
- **Session Hold & Peer Subscription**: Long-lived KV residency eliminates repeated KV allocation churn on full-duplex streaming short Prefills while shielding active sessions from LRU eviction, paired with symmetric P/D peer sync over NVLink and RDMA.
- **Building-Block Ecosystem & Hardware**: Reusable multimodal components with unified Diffusion, native Rust Realtime VAD, NVIDIA GPU + Ascend 910B NPU support, and WebUI operations console across 22 open-source examples.

## Release History

| Version | Date | Highlights |
| --- | --- | --- |
| **v0.4.0** | **2026-12-23** | Full-stack **Rust** rewrite with near-zero overhead, live role conversion with max KV/weight reuse, macro/fine-page Data Flow, and long-lived Session Hold. |
| **v0.3.0** | 2026-09-03 | Expanded open-source multimodal model support across LLM, VL, ASR, TTS, Diffusion, World Models, and VLA, validating generality of the framework. |
| **v0.2.0** | 2026-07-20 | Stability improvements and functional bug fixes across serving and distributed cache paths. |
| **v0.1.0** | 2026-07-01 | Initial open-source release delivering core inference orchestration and defining the three-layer abstraction (**Control Flow / Data Flow / Compute Flow**). |

## Supported Models

Each example README provides model-specific prerequisites, launch commands, and request formats.

| Category | Supported Models |
| --- | --- |
| **LLM** | [DeepSeek-V2](omni_flow/examples/deepseek_v2_llm_only/README.md), [Unified LLM-Only (Gemma-4 / Qwen3.6 / Qwen3 / DeepSeek-V2)](omni_flow/examples/llm_only/README.md) |
| **VL / EPD** | [Qwen3-VL](omni_flow/examples/qwen3_vl/README.md), [Qwen4 (Disaggregated EPD)](omni_flow/examples/qwen4/README.md), [DeepSeek-V4.1-Flash (EPD)](omni_flow/examples/deepseek_v41_flash/README.md) |
| **ASR** | [Qwen3-ASR](omni_flow/examples/qwen3_asr/README.md), [Whisper large-v3 / large-v3-turbo](omni_flow/examples/whisper_asr/README.md) |
| **TTS** | [Qwen3-TTS](omni_flow/examples/qwen3_tts/README.md), [Fish Speech S2-Pro](omni_flow/examples/fish_speech_s2_pro/README.md) |
| **Multimodal (Omni)** | [LongCat-Next](omni_flow/examples/longcat_next/README.md), [Qwen3-Omni](omni_flow/examples/qwen3_omni/README.md) |
| **Realtime Interactive** | [MiniCPM-o 4.5](omni_flow/examples/minicpmo_4_5/README.md), [PersonaPlex / Moshi](omni_flow/examples/personaplex/README.md) |
| **Image / Video MoT** | [HunyuanImage-3](omni_flow/examples/hunyuan_image3_pipeline/README.md), [BAGEL](omni_flow/examples/bagel_pipeline/README.md), [Lance](omni_flow/examples/lance_pipeline/README.md) |
| **Video / World Generation** | [MiniMax H3](omni_flow/examples/minimax_h3_pipeline/README.md), [LingBot World V2 14B](omni_flow/examples/lingbot_world_v2_pipeline/README.md), [SolarWM H3](omni_flow/examples/solar_h3_pipeline/README.md), [Cosmos3 Edge/Nano](omni_flow/examples/cosmos3/README.md) |
| **VLA (Robotics)** | [OpenVLA family](omni_flow/examples/openvla/README.md), [SmolVLA](omni_flow/examples/smolvla/README.md) |

## Quick Start

### 1. Initialize the Pinned SGLang Submodule

SGLang is pinned as a Git submodule ([`omni-flow-sglang`](https://github.com/meituan-longcat/omni-flow-sglang), SGLang 1.0.0). Initialize the recorded commit before building:

```bash
git submodule sync --recursive
git submodule update --init --recursive
```

### 2. Build the Docker Image (Recommended)

`docker/Dockerfile` packages CUDA 12.9, Torch 2.14.1, SGLang 1.0.0, `sglang-kernel 0.4.11`, FlashInfer 0.7.4, Mooncake 0.3.14, `tokenizers 0.23.2`, and all Omni-Flow Rust native extensions. For Ascend 910B NPU or custom base images, see `docker/Dockerfile.npu` and [docker/README.md](docker/README.md).

```bash
docker build -f docker/Dockerfile -t omni-flow:sglang100-cu129 .
docker run -it --gpus all omni-flow:sglang100-cu129 bash
```

### 3. Install on Host (Optional)

On a host that already provides a compatible SGLang 1.0.0 / Torch 2.14.1 / CUDA 12.9 stack:

```bash
bash docker/install.sh                # full runtime + example dependencies
# bash docker/install.sh --no-examples # shared runtime only
```

Override the PyPI mirror via `OMNI_FLOW_PYPI_INDEX_URL` if needed.

### 4. Launch & Test a Service

Omni-Flow **manages its built-in Redis metadata service automatically** — local launches start Redis out of the box, and multi-node clusters form a self-contained HA Redis cluster via `--redis-mode resource`. Set `REDIS_HOST` and `REDIS_PORT` only when connecting to an external Redis cluster.

```bash
# Launch DeepSeek-V2 example (also supports --stop / --status)
export OMNI_FLOW_MODEL_ROOT=/path/to/DeepSeek-V2-Lite
bash omni_flow/examples/deepseek_v2_llm_only/start.sh --foreground

# Send a request from another terminal
bash omni_flow/examples/deepseek_v2_llm_only/request.sh
```

### 5. Try the WebUI (Optional)

```bash
bash omni_flow/deploy/webui/start.sh
```

Open <http://localhost:7860/> on desktop or mobile (connects to `http://127.0.0.1:8181` by default). Beyond multimodal chat and realtime audio/video testing, WebUI serves as a live operations console for **cluster topology & KV monitoring, online dynamic role conversion (`/resources/convert`), and scheduling / `ratio_auto` policy control**. See [`deploy/webui/README.md`](omni_flow/deploy/webui/README.md) for details.

## Continuous Integration

Run model-agnostic regression and unit suites through the unified CI launcher:

```bash
bash omni_flow/ci/run_ci.sh release examples-release-001
bash omni_flow/ci/run_ci.sh tests --run-id tests-001
```

Shared CI configs and fixtures live in `omni_flow/ci/`, with per-example manifests under `omni_flow/examples/<model>/ci/ci.yaml`. See the [CI guide](omni_flow/ci/README.md) for details.

## Deployment

Omni-Flow deploys natively on single- and multi-node clusters via `NodeAgent` and its built-in self-forming Redis cluster — no external scheduler required. `resource.yaml` declares role replicas, device co-location (`layer`), and GPU/NPU budgets; the launcher handles placement, Memory Managers, online dynamic role conversion, and failure recovery:

```bash
omni-flow serve --graph-config graph.py --resource-config resource.yaml   # add --no-daemon for foreground
omni-flow status
omni-flow shutdown
```

For multi-node HA clusters, pass `--redis-mode resource --redis-service <name>`. See the [launch guide](omni_flow/deploy/launch/README.md), [resource schema](omni_flow/deploy/launch/SCHEMA_V2.md), and [Kubernetes scale-in guide](omni_flow/deploy/k8s/README.md).

## Contact

For collaboration or hiring inquiries, please contact: **xiaobin14@meituan.com**.

## Citation

```bibtex
@misc{omni-flow2026,
  title  = {Omni-Flow: A Unified Workflow Orchestration and Distributed KV Cache Sharing Framework for Multimodal Inference},
  author = {Bin Xiao and Jingfu Dong and Changran Wang and Yitian Chen and Xiaoyu Zhao and Yuqi Peng and Jianping Lin and Yuchen Xie},
  year   = {2026},
  eprint = {2606.31093},
  archivePrefix = {arXiv},
  primaryClass  = {cs.DC}
}
```
