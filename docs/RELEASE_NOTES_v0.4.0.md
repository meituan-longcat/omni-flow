# Omni-Flow v0.4.0 Release Notes

> **English** | [中文](RELEASE_NOTES_v0.4.0_zh.md)  
> **Release Date**: 2026-12-23 · **Previous Public Release**: v0.3.0 ([GitHub](https://github.com/meituan-longcat/omni-flow))  
> **Paper**: [arXiv:2606.31093](https://arxiv.org/pdf/2606.31093)  
> **Technical Report**: [English](TECHNICAL_REPORT_v0.4.0.md) | [中文](TECHNICAL_REPORT_v0.4.0_zh.md)

**Omni-Flow v0.4.0** is a ground-up production overhaul. Rewritten end-to-end on a **Rust-native runtime** across four cohesive layers — declarative Control Flow, disaggregated Data Flow, building-block Compute Flow, and cohesive service discovery with a self-forming Redis cluster — it makes **onboarding new models feel like snapping building blocks together** while deploying **as simply as a stateless service with zero external centralized dependencies**.

---

## Key Highlights

### 1. Full-Stack Rust Rewrite: Lower Latency, Higher Throughput

- Replaced the legacy Python control plane and preprocessing workers with over 500K lines of native Rust across control flow, data flow, HTTP entry, tokenization, and async I/O — eliminating high-concurrency GIL contention and leaving Python strictly for model forward logic.
- Near-zero end-to-end overhead: Control Flow delivers general multimodal DAG orchestration in microseconds, while Data Flow matches standalone SGLang with zero overhead and outperforms native SGLang PD on cross-node layer-wise transfers.

### 2. Control Flow: Role Conversion, Affinity Routing & Unified Fault Cleanup

- **Zero model code changes for elastic orchestration**: Pipelines are declared as dataflow graphs without hardcoding cluster size or peer addresses, so scaling, live Prefill/Decode switching, and affinity routing happen cleanly in the control plane.
- **Zero-downtime role conversion & max KV/weight reuse**: Live switching and crash recovery share one strict validation path without restarting local memory daemons, Entry, or Encoders. Matching topologies reuse KV pools and all weights directly; topology changes reclaim orphaned KV pools in-place and reuse matching parameter shards zero-copy while keeping live co-located readers pinned by refcount. Includes built-in leader election, atomic multi-node allocation, ratio balancing, Sentinel failover, peer-list scale-out, and cold-cache-first Kubernetes scale-in.
- **Short/Long Prefill split, free multi-topology mixing & 4D affinity**: Combines content affinity, session affinity with overload migration, system-prompt affinity, and Cache-Aware **Short/Long Prefill splitting** to protect short-request TTFT. Global KV pooling lets one cluster freely mix Prefill and Decode roles with different parallel strategies.
- **Unified Graph-Call exception handling**: Every multi-role request runs under one Rust `graph call` owner; any role error, timeout, or client disconnect automatically cancels the entire request graph, drains physical I/O, and releases all KV Cache and Tmp Buffer resources uniformly — eliminating complex cross-engine failure detection.

### 3. Data Flow Unified Data Plane: Fine/Macro Pages, Multi-Way Loading & Cache-Aware

- **Logical macro-page management over physical fine pages, with native hybrid-state attachment**: Bridging the two extremes of pure session routing and pure fine-page global matching without external etcd or standalone KV-Routers, Omni-Flow manages global routing, metadata, and eviction on 8K/16K/32K logical macro pages while also using macro-first strides to **accelerate both global and local prefix matching** — cutting directory size by **64×–256×** (only **`8–21 GB`** for a 1,000-node DeepSeek-V4.1-Flash cluster at the recommended 16K macro size). Macro boundaries natively attach SWA and linear-attention checkpoints with actual state positions for unified prefix alignment, atomic co-eviction, and interval-bounded storage with single-tail convergence, while sub-macro prompts and tails land on a target DP via built-in affinity and drop seamlessly to 64/128-token physical fine pages.
- **Global pooling & multi-direction subscription loading**:
  - **Forward layer-wise preloading · Prefill → Decode**: Prefill streams KV every few layers as soon as kernels complete so Decode overlaps compute and RDMA with zero misses;
  - **Reverse cold-tier writeback · Decode → Prefill**: Newly generated Decode KV writes back asynchronously to Prefill's host RAM or SSD cold tier, accelerating future turns without competing for active VRAM;
  - **Long-to-Short Prefill relay · Long Prefill → Short Prefill**: Long Prefill pushes long-context KV asynchronously into Short Prefill's cold tier to slash next-turn TTFT for short follow-ups;
  - **4-tier storage & automatic cost routing**: Unifies **HBM → Host RAM → Local NVMe SSD → Shared Cold Storage** with startup RAM pre-pinning, packed NVMe volumes collapsing 64-layer models to **2 file descriptors** with multi-disk striping and optional CUDA GDS, and automatic zero-copy or reshuffled transfers across TP/PP/DP/DCP topologies.
- **Built-in Cache-Aware**: Queries top-K cached replicas straight from the global macro-page directory with no separate KV-Router service to run.

### 4. Session Hold & Peer Subscription: Long-Lived KV Residency for Full-Duplex Streaming

- **Session Hold · Long-Lived KV Residency**: Built for full-duplex realtime audio/video and multi-turn agents. Pins active session KV across turns — **eliminating repeated KV allocation and release overhead on rapid streaming short Prefills while shielding session KV from LRU eviction** — with background async publishing, zero current-turn wait, safe barge-in rollback, and clean drain on close or idle timeout.
- **Symmetric Peer Subscription**: Paired Prefill and Decode nodes sync new KV pages and sequence progress incrementally over NVLink or RDMA with automatic heterogeneous-TP reshuffling, tearing down cleanly on disconnect or cancel.

---

## Ecosystem & Platform Additions

- **Building-Block Compute Flow**: Standardizes encoders, decoders, LLMs, Diffusion, tokenizers, and realtime media frontends so onboarding a new model is as simple as assembling reusable blocks and plugging in model forward logic.
- **Zero extra centralized services**: Cohesive discovery and self-forming Redis HA — no etcd, NATS, standalone KV-Router, or external cache cluster required.
- **Unified Diffusion & Native Realtime Media**: Dedicated Diffusion runtime sharing weights and multi-tier caches with LLMs plus streaming video support, alongside a native Rust realtime media and VAD frontend with instant barge-in rollback.
- **Unified GPU + Ascend NPU Stack**: One codebase running on NVIDIA GPUs and Huawei Ascend 910B NPUs with 3-tier caching and RoCE RDMA.
- **WebUI & 22 Open-Source Model Examples**: Desktop and mobile operations console with live topology/KV monitoring and online role-conversion controls across LLM, VL/EPD, ASR, TTS, Omni, Realtime, Image/Video Generation, World Models, and Robotics VLA — see [README.md](../README.md#supported-models).

---

## Upgrading from v0.3.0

1. **Native Rust runtime required**: Build native extensions and the memory-manager daemon via `docker/install.sh` or `docker/build_native.sh`, and ensure `gperftools` is installed for `tcmalloc`; the legacy Python control plane has been removed.
2. **Resource Schema v2**: `resource.yaml` uses the simplified declarative v2 format (`roles[].resource.{replicas,accelerator,nodes,cpu,layer}`); see [SCHEMA_V2.md](../omni_flow/deploy/launch/SCHEMA_V2.md).
3. **Redis recommendations**: Set `maxmemory-policy noeviction` for multi-node deployments and enable logical macro-page indexing for large-scale clusters.
