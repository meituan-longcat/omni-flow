![Omni-Flow Logo](assets/omni_flow.png)


A unified workflow orchestration and distributed KV cache sharing framework for multimodal inference.

## About

As multimodal models rapidly evolve from text-only to image, audio, and video, inference systems face three core challenges: flexible workflow orchestration across heterogeneous components, low-latency data transfer between roles, and safe KV cache & weight sharing among multiple consumers. Omni-Flow addresses these through a three-layer abstraction:

- **Control Flow** — Exposes a Python DSL for composing heterogeneous computing units into a unified dataflow graph. It supports both static DAGs and dynamic conditional routing, and ships with built-in service discovery and a suite of load-balancing strategies, making it straightforward to wire up arbitrarily complex multimodal pipelines.
- **Data Flow** — Provides a distributed KV cache abstraction that transcends the conventional prefill/decode boundary. It unifies cache allocation across roles, delivers direct cross-role transmission over a three-tier paged storage hierarchy (GPU → CPU → SSD), and employs zero-copy channels to minimise end-to-end transfer latency.
- **Compute Flow** — Implements sophisticated multimodal prefix matching for KV reuse across multi-turn dialogues, and assumes full control of KV cache management and sampling logic through a unified [SGLang](https://github.com/sgl-project/sglang) interface. This lets diffusion models share the same LLM forward path and operate under identical parallel semantics without any bespoke adaptation.

> 📄 See the technical report: [arxiv](https://arxiv.org/pdf/2606.31093)

## Supported Models

Each model example README contains its prerequisites, launch command, request
format, and model-specific configuration. The table below tracks integration,
accuracy alignment, and performance optimization progress by model category.

<table>
  <thead>
    <tr>
      <th>Category</th>
      <th>Model</th>
      <th>Integration</th>
      <th>Accuracy Alignment</th>
      <th>Performance Optimization</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>LLM</td>
      <td><a href="omni_flow/examples/deepseek_v2_llm_only/README.md">DeepSeek-V2</a></td>
      <td>✅ Completed</td>
      <td>✅ Completed</td>
      <td>✅ Completed</td>
    </tr>
    <tr>
      <td rowspan="3">ASR</td>
      <td><a href="omni_flow/examples/llama_moe_asr/README.md">LlamaMoE-ASR</a></td>
      <td>✅ Completed</td>
      <td>🚧 In Progress</td>
      <td>🚧 In Progress</td>
    </tr>
    <tr>
      <td><a href="omni_flow/examples/qwen3_asr/README.md">Qwen3-ASR</a></td>
      <td>✅ Completed</td>
      <td>🚧 In Progress</td>
      <td>🚧 In Progress</td>
    </tr>
    <tr>
      <td><a href="omni_flow/examples/whisper_asr/README.md">Whisper large-v3 / large-v3-turbo</a></td>
      <td>✅ Completed</td>
      <td>🚧 In Progress</td>
      <td>🚧 In Progress</td>
    </tr>
    <tr>
      <td rowspan="2">TTS</td>
      <td><a href="omni_flow/examples/qwen3_tts/README.md">Qwen3-TTS</a></td>
      <td>✅ Completed</td>
      <td>🚧 In Progress</td>
      <td>🚧 In Progress</td>
    </tr>
    <tr>
      <td><a href="omni_flow/examples/fish_speech_s2_pro/README.md">Fish Speech S2-Pro</a></td>
      <td>✅ Completed</td>
      <td>🚧 In Progress</td>
      <td>🚧 In Progress</td>
    </tr>
    <tr>
      <td>VL</td>
      <td><a href="omni_flow/examples/qwen3_vl/README.md">Qwen3-VL</a></td>
      <td>✅ Completed</td>
      <td>✅ Completed</td>
      <td>✅ Completed</td>
    </tr>
    <tr>
      <td rowspan="3">Complex Multimodal (Omni)</td>
      <td><a href="omni_flow/examples/longcat_next/README.md">LongCat-Next</a></td>
      <td>✅ Completed</td>
      <td>✅ Completed</td>
      <td>✅ Completed</td>
    </tr>
    <tr>
      <td><a href="omni_flow/examples/longcat_lion/README.md">LongCat-Lion</a></td>
      <td>✅ Completed</td>
      <td>🚧 In Progress</td>
      <td>🚧 In Progress</td>
    </tr>
    <tr>
      <td><a href="omni_flow/examples/qwen3_omni/README.md">Qwen3-Omni</a></td>
      <td>✅ Completed</td>
      <td>🚧 In Progress</td>
      <td>🚧 In Progress</td>
    </tr>
    <tr>
      <td rowspan="2">Realtime Interactive</td>
      <td><a href="omni_flow/examples/minicpmo_4_5/README.md">MiniCPM-o 4.5</a></td>
      <td>✅ Completed</td>
      <td>🚧 In Progress</td>
      <td>🚧 In Progress</td>
    </tr>
    <tr>
      <td><a href="omni_flow/examples/personaplex/README.md">PersonaPlex / Moshi</a></td>
      <td>✅ Completed</td>
      <td>🚧 In Progress</td>
      <td>🚧 In Progress</td>
    </tr>
    <tr>
      <td rowspan="3">Image / Video Generation (MoT)</td>
      <td><a href="omni_flow/examples/hunyuan_image3_pipeline/README.md">HunyuanImage-3</a></td>
      <td>✅ Completed</td>
      <td>✅ Completed</td>
      <td>🚧 In Progress</td>
    </tr>
    <tr>
      <td><a href="omni_flow/examples/bagel_pipeline/README.md">BAGEL</a></td>
      <td>✅ Completed</td>
      <td>🚧 In Progress</td>
      <td>🚧 In Progress</td>
    </tr>
    <tr>
      <td><a href="omni_flow/examples/lance_pipeline/README.md">Lance</a></td>
      <td>✅ Completed</td>
      <td>🚧 In Progress</td>
      <td>🚧 In Progress</td>
    </tr>
    <tr>
      <td>Image / Video Generation</td>
      <td><a href="omni_flow/examples/minimax_h3_pipeline/">MiniMax H3 (joint audio-video)</a></td>
      <td>✅ Completed</td>
      <td>🚧 In Progress</td>
      <td>🚧 In Progress</td>
    </tr>
    <tr>
      <td rowspan="2">VLA</td>
      <td><a href="omni_flow/examples/openvla/README.md">OpenVLA family</a></td>
      <td>✅ Completed</td>
      <td>🚧 In Progress</td>
      <td>🚧 In Progress</td>
    </tr>
    <tr>
      <td><a href="omni_flow/examples/smolvla/README.md">SmolVLA</a></td>
      <td>✅ Completed</td>
      <td>🚧 In Progress</td>
      <td>🚧 In Progress</td>
    </tr>
    <tr>
      <td>World Model</td>
      <td><a href="omni_flow/examples/cosmos3/README.md">Cosmos3 Edge/Nano</a></td>
      <td>✅ Completed</td>
      <td>🚧 In Progress</td>
      <td>🚧 In Progress</td>
    </tr>
  </tbody>
</table>

## Quick Start

### 1. Pull the Base Docker Image

Omni-Flow builds on top of the official [SGLang](https://github.com/sgl-project/sglang) image. Pull the recommended version before proceeding:

```bash
docker pull lmsysorg/sglang:v0.5.10.post1-cu130
```

> **Note:** Use `v0.5.10.post1` (without `-cu130`) if your NVIDIA driver is older than 570 (CUDA < 13.0).

Start a container (adjust volume mounts and GPU flags as needed):

```bash
docker run -it --gpus all \
  -v /path/to/omni-flow:/workspace/omni-flow \
  lmsysorg/sglang:v0.5.10.post1-cu130 bash
```

### 2. Install Dependencies

Inside the container (or directly on the host if not using Docker), run:

```bash
cd /workspace/omni-flow
git submodule update --init
bash install.sh
```

This will install the project in editable mode along with all required dependencies (including `sglang-kernel`).

### 3. Redis Setup (Optional)

Redis is used for distributed coordination. Choose **one** of the following options:

**Option A — Local Redis (for development / single-node testing):**

```bash
bash omni_flow/deploy/start_redis.sh
```

**Option B — External Redis cluster (recommended for production):**

If you already have a Redis cluster, set the connection info via environment variables before launching any service:

```bash
export REDIS_HOST=<your-redis-host>
export REDIS_PORT=<your-redis-port>
# export REDIS_PASSWORD=<your-redis-password>  # if auth is enabled
```

### 4. Launch a Service (DeepSeek-V2 example)

```bash
bash omni_flow/examples/deepseek_v2_llm_only/start.sh --foreground
```

Other launch options:

```bash
bash omni_flow/examples/deepseek_v2_llm_only/start.sh              # daemon mode
bash omni_flow/examples/deepseek_v2_llm_only/start.sh --foreground # foreground debug
bash omni_flow/examples/deepseek_v2_llm_only/start.sh --stop       # stop
bash omni_flow/examples/deepseek_v2_llm_only/start.sh --status     # check status
```

### 5. Send a Request

```bash
bash omni_flow/examples/deepseek_v2_llm_only/request.sh
```

### 6. Try the WebUI (Optional)

Start the WebUI:

```bash
bash omni_flow/deploy/webui/start.sh
```

The WebUI supports both desktop and mobile browsers. Mobile access is
especially convenient for real-time interaction testing, so give it a try.

Open <http://localhost:7860/>. The Entry URL defaults to
`http://127.0.0.1:8181`; to use another Entry, enter its origin in the top bar
and click **Connect**. Once connected, select a model and a supported mode, then
send text or attach the media required by that mode. The WebUI may be started
before the Entry because it polls the service until it becomes available.

See [`deploy/webui/README.md`](omni_flow/deploy/webui/README.md) for connection,
runtime, and optional port configuration details.

## Continuous Integration

Repository CI uses one model-agnostic launcher. Quick and release execute the
same example task set; quick only reduces example-owned workload parameters:

```bash
bash omni_flow/ci/run_ci.sh quick examples-quick-001
bash omni_flow/ci/run_ci.sh release examples-release-001
bash omni_flow/ci/run_ci.sh tests --run-id tests-001
```

Shared configuration, resource inventories, and reviewed fixtures live under
`omni_flow/ci/`. Each example owns one `examples/<example>/ci/ci.yaml` and
stable checked-in baseline paths. Benchmark payloads and model weights may be
external; other CI dependencies are repository-relative. See the
[CI guide](omni_flow/ci/README.md) for ownership and profile conventions.

## Deployment

Omni-Flow uses Ray for single- and multi-node deployment. The v2
`resource.yaml` describes role replicas and resource requirements, while the
launcher handles device placement, role co-location, capacity checks, Memory
Managers, and failure recovery.

By default, the CLI starts a background daemon:

```bash
omni-flow serve \
  --graph-config graph.py \
  --resource-config resource.yaml

omni-flow status
omni-flow shutdown
```

Use `--no-daemon` for foreground debugging or `--ray-address HOST:PORT` to
connect to an existing Ray cluster.

See the [launch guide](omni_flow/deploy/launch/README.md) for CLI, daemon, and
operational details, and the [resource schema](omni_flow/deploy/launch/SCHEMA_V2.md)
for all v2 fields, placement rules, and migration guidance.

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
