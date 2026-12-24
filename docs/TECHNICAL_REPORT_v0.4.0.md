# Omni-Flow v0.4.0 Technical Report

> **English** | [中文](TECHNICAL_REPORT_v0.4.0_zh.md)  
> **Version**: v0.4.0 · **Date**: 2026-12-23  
> **Paper**: [arXiv:2606.31093](https://arxiv.org/pdf/2606.31093)  
> **Release Notes**: [English](RELEASE_NOTES_v0.4.0.md) | [中文](RELEASE_NOTES_v0.4.0_zh.md)

---

## Architecture Overview: Omni-Flow's Four Cohesive Layers

Multimodal inference pipelines routinely combine vision and audio encoders, disaggregated Prefill/Decode LLMs, Diffusion, and full-duplex realtime media. As introduced in [arXiv:2606.31093](https://arxiv.org/pdf/2606.31093), Omni-Flow structures the stack into four clean, tightly cooperating layers:

1. **Control Flow · Declarative Graph Orchestration**: Express pipelines like ordinary function calls — `y = a(x); z = b(y)` — or static computation graphs, declaring data dependencies without hardcoding host addresses or replica counts. Isolating role interfaces at this layer turns affinity routing, live role conversion, and unified `graph call` exception cleanup into native control-plane operations.
2. **Data Flow · Disaggregated Unified Data Plane**: Separates all three runtime data classes from compute workers and manages them inside one lightweight Rust daemon per host with independent budgets:
   - **Global Pooled KV Cache**: Unifies GPU HBM, host RAM, and local NVMe SSD into a shared L1/L2/L3 pool accessible to every role across the cluster — LLM Prefill, Decode, Diffusion, and even heterogeneous Prefill pools with different parallel strategies to balance cold-start latency against throughput. Because KV is globally pooled, Cache-Aware routing lives naturally inside the data plane with no standalone router required.
   - **Tmp Buffer**: Manages zero-copy transfer, multi-GPU sharding, and LRU reuse of transient feature tensors such as vision and audio embeddings across roles.
   - **Independent Shared Model Weights**: Decouples read-only weights from worker lifecycles for zero-copy cross-process sharing, letting crashed or converted workers come back in seconds without re-reading disk.
3. **Compute Flow · Building-Block Multimodal Execution**: Abstracts vision/audio encoders, decoders, LLM engines, Diffusion, tokenizers, and realtime media frontends into reusable building blocks while pushing networking, caching, cancellation, and hardware portability into the runtime. **Onboarding a new model feels like snapping building blocks together** — reuse proven components and plug in only the model's forward logic.
4. **Cohesive Service Discovery & Extensible Meta Server**: Bundles service discovery, node agents, leader election, and a self-forming Redis HA cluster as a unified Meta Server. Beyond zero external dependencies and **stateless-like single-command deployment**, owning the Meta Server natively lets Omni-Flow attach custom metadata cleanly for diverse engines and hybrid model architectures.

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│  Control Flow · Graph y=a(x); z=b(y) · Routing · Role Switch · Fault Drain   │
├──────────────────────────────────────────────────────────────────────────────┤
│  Cohesive Discovery & KV Meta Server · Self-Forming Redis HA, Zero Ext Deps  │
└────────────────────┬────────────────────────────────────┬────────────────────┘
                     ▼                                    ▼
┌─────────────────────────────────────┐ ┌──────────────────────────────────────┐
│     Data Flow Unified Data Plane    │ │   Compute Flow Building-Block Layer  │
│ • Global Pooled L1/L2/L3 KV Cache   │ │ • Encoders / Decoders / Tokenizers   │
│ • Sharded Tmp Buffer LRU Pool       │ │ • LLM / Diffusion / Realtime Media   │
│ • Independent Shared Model Weights  │ │ • Session Hold & Peer Subscription   │
│ • Fine+Macro Pages · Multi-Way Push │ │ • Unified NVIDIA GPU & Ascend NPU    │
└─────────────────────────────────────┘ └──────────────────────────────────────┘
```

Built on these four layers, **Omni-Flow v0.4.0** delivers four major advancements:

---

## 1. Full-Stack Rust Rewrite: Near-Zero Framework Overhead

Earlier versions ran orchestration and preprocessing in Python, hitting GIL contention and allocator jitter under high-concurrency streaming. v0.4.0 rewrites Control Flow, Data Flow, HTTP entry, template/tokenizer workers, and the client end-to-end in Rust — over 500K lines of native code — keeping Python strictly for model forward compute and thin adapters:

- **Near-zero end-to-end overhead**: HTTP parsing, chat templates, tokenization, routing, memory allocation, cache I/O, and cancellation drains run directly on Rust async paths with zero GIL contention.
- **General yet lightweight Control Flow**: One declarative graph runtime handles arbitrary multimodal DAGs while keeping orchestration and dispatch overhead in the microsecond range.
- **Zero overhead vs. native SGLang, faster on disaggregated PD**: Running over Omni-Flow Data Flow adds no overhead over standalone SGLang, and outperforms native SGLang PD on cross-node layer-wise transfers through native async zero-copy pipelines and pooled memory.

---

## 2. Control Flow: Role Conversion, Affinity Routing & Unified Fault Cleanup

Because Control Flow isolates role interfaces and Data Flow decouples state from compute, clusters can reshape role ratios and mix topologies live without external orchestration stacks.

### 2.1 Zero-Downtime Role Conversion & Maximum KV / Weight Reuse

- **Smooth live role switching**: Declare per-role replicas, GPUs, and co-location layers in `resource.yaml`, with automatic free-VRAM coordination preventing co-location OOM. When traffic shifts between Prefill-heavy and Decode-heavy hours, Omni-Flow drains in-flight work, retires old workers, boots replacements on the same GPUs, and shifts traffic live with WebUI controls.
- **Unified strict KV & weight reuse for conversion and recovery**: Live role switches and crash restarts share the exact same validation path inside Data Flow, keeping the local memory daemon, Entry, and Encoders online throughout:
  - **KV Cache**: Existing GPU/CPU/SSD pools are reused only when the parallel topology and hybrid-attention sharding layout match strictly; whenever parallelism changes, orphaned old pools are reclaimed in-place and recreated cleanly rather than risking silent mismatch.
  - **Model Weights**: Matched per parameter across its actual sharding axes and quantization layout for second-level zero-copy reuse. Unreferenced mismatched shards are freed immediately, while shards still used by live co-located roles on the same host stay safely pinned by reference count.
- **Built-in HA autoscaling**: Node agents and self-forming Redis leader election provide atomic multi-node allocation, automatic ratio balancing, Sentinel failover, peer-list scale-out, and Kubernetes graceful drain with cold-cache-first scale-in.

### 2.2 Short/Long Prefill Splitting, Free Multi-Topology Mixing & Affinity Routing

- **TTFT-protecting Short/Long Prefill split**: Entry inspects image dimensions directly in Rust to compute token layout so encoding and routing proceed in parallel. Requests favor the hottest KV replica while cold long prompts peel off to a dedicated Long-Prefill pool, keeping short and warm-hit requests fast on the Short-Prefill pool.
- **Free mixing of heterogeneous parallel strategies**: Global KV pooling and automatic cross-topology reshuffling let one cluster freely mix different parallel setups — low-TP Short Prefill for snappy cold starts, high-parallel Long Prefill for long contexts, and wide-EP Decode for peak throughput.
- **Four lightweight Rust affinity policies** guided by live concurrency, queue depth, and KV headroom:
  - **Content Affinity**: Sends identical image/audio URLs or content hashes to the same encoder to maximize encoder cache hits.
  - **Session Affinity with Overload Migration**: Pins multi-turn sessions for ordering and locality, migrating new arrivals smoothly if a replica saturates.
  - **System-Prompt Affinity**: Steers requests sharing long system prompts to warm replicas while preserving load balance.
  - **Cache-Aware with Short/Long Split**: Queries the built-in macro-page directory for top-K prefix hits and balances cache warmth, queue load, and uncached prompt length.

### 2.3 Unified Graph-Call Exception Management & Full-Graph Resource Release

Multimodal and disaggregated PD pipelines span multiple independent engines such as encoders, Prefill, Decode, and Diffusion. Letting individual engines monitor one another's failures and clean up distributed state creates brittle cross-engine protocols and invites leaked KV slots or zombie tasks.

Omni-Flow tracks every multi-role request under one Rust `graph call` owner so Control Flow handles failure cleanup end-to-end:

- **Single-point fault propagation**: Whenever any role in the graph fails, times out, or loses its client connection, Control Flow captures the error once and broadcasts cancellation across every active sibling and downstream role on that graph call.
- **Coordinated drain and complete resource release**: Control Flow coordinates with Data Flow to drain in-flight async transfers and physical I/O fences, then releases every KV Cache lease, Tmp Buffer allocation, and request-scoped reservation atomically — preventing orphaned work and memory leaks.
- **Zero cross-engine failure coupling**: Compute engines do not implement peer heartbeats, cross-engine fault awareness, or ad-hoc cleanup hooks; each engine simply reports its local error and honors the uniform cancellation contract.

---

## 3. Data Flow Unified Data Plane: Fine/Macro Pages, Bidirectional Loading & Cache-Aware

### 3.1 Fine Physical Storage + Logical Macro Indexing

Cache-affinity routing in distributed inference typically falls into **two extremes**:

- **Extreme 1 — Pure Session Routing**: Sticky forwarding by session ID keeps metadata near zero, but misses cross-session shared prefixes (system prompts, RAG documents, agent tool contexts) and stays blind to background KV eviction or migration, capping cache hit rates.
- **Extreme 2 — Pure Fine-Page Global Matching**: Indexing every 64- or 128-token physical page cluster-wide offers maximum granularity, but causes metadata capacity explosion, write/eviction churn, and expensive page-by-page prefix scans — often forcing an external router cluster and etcd stack.

Because Omni-Flow keeps Cache-Aware routing built directly into the engine **with no external etcd, message brokers, or standalone router services**, it adopts a practical middle ground — **logical macro-page management + physical fine-page storage** — delivering space savings, faster matching, and strong affinity together:

- **Compact global metadata & eviction**: Only when a continuous prefix completes a full 8K, 16K, or 32K token logical macro page does Omni-Flow write **one** ~22-byte binary record to the built-in Redis directory, shrinking global index size and write overhead by **64×–256×**.
- **Faster global AND local prefix matching**: Macro pages accelerate not only cluster-wide directory lookups, but also **local prefix matching inside each node** across HBM, host RAM, and NVMe SSD — advancing in 8K–32K token strides and dropping down to 64/128-token fine pages only at a sub-macro tail or storage-tier boundary, cutting lookup steps and lock contention by orders of magnitude.
- **Effective cache affinity with zero internal fragmentation**: Physical HBM, RAM, and SSD still allocate in engine-native 64/128-token fine pages with zero internal waste so overlapping prefixes share slots cleanly. Cross-session long prefixes route straight to high-hit nodes via global macro matching, while sub-macro prompts and tails land consistently on a target DP via built-in affinity and seamlessly hit local fine pages.
- **Macro-page SWA / Linear state attachment without redundant storage**: Because Omni-Flow owns an extensible Meta Server, logical macro pages natively attach sliding-window and linear-attention state checkpoints along with their actual state positions and replica locations. Prefix matching aligns full-attention KV and recurrent/window states uniformly through one metadata view, avoiding per-fine-page state duplication while jointly protecting and co-evicting checkpoints with their parent macro blocks.
- **Interval anchoring with single-tail convergence**: SWA and linear states persist permanent anchors at configured intervals while replacing intermediate sub-interval tails within a session so only the latest tail is kept — preserving fast multi-turn and PD handoff alongside automatic zero-copy RDMA or cross-topology reshuffling across Full, MLA, SWA, and linear attention.

Take an ultra-compact model like **DeepSeek-V4.1-Flash** across 1,000 nodes: persistent KV takes just `890 B/tok` in FP4 or `1,650 B/tok` in FP8. With `8×141 GB` HBM, `4 TB` RAM, and `10 TB` SSD per node — about `13.5 TB` usable KV per host, or **`13.5 PB`** cluster-wide, holding ~**16.7 trillion FP4 tokens**:

| Macro Index Granularity | FP4 Global Index: Unique / 2× Shared | FP8 Global Index: Unique / 2× Shared | Takeaway |
|---|---:|---:|---|
| `128` fine | `2,675 GB` / `1,824 GB` (130.5B entries) | `1,443 GB` / `984 GB` (70.4B entries) | Impractical |
| **`8K` macro** | **`41.8 GB`** / `28.5 GB` | **`22.5 GB`** / `15.4 GB` | 64× smaller, easy to host |
| **`16K` macro (Recommended)** | **`20.9 GB`** / `14.2 GB` | **`11.3 GB`** / `7.7 GB` | Single-primary Redis sweet spot |
| **`32K` macro** | **`10.4 GB`** / `7.1 GB` | **`5.6 GB`** / `3.8 GB` | Ultra-lightweight |

- **No double memory mirroring**: Each host indexes only its own local slots plus a small bounded hot cache without ever mirroring the cluster directory; Redis replicas live on separate hosts for failover. Combined with compact cold-tier packing, per-node local index RAM stays **`< 2 GB`**.

### 3.2 Multi-Direction Subscription Loading & 4-Tier Storage Scheduling

Rather than ad-hoc glue code per model, Data Flow unifies every cross-role KV movement as a **graph subscription direction**:

- **Forward layer-wise preloading · Prefill → Decode**: Prefill streams KV to Decode every few layers as soon as kernels finish; Decode pre-reserves aligned slots and takes over landed layers seamlessly, overlapping compute with RDMA and dropping Prefill's pin immediately after consumption.
- **Reverse cold-tier writeback · Decode → Prefill**: Filters known prefixes automatically and pushes newly generated Decode KV asynchronously into Prefill's host RAM or local SSD cold tier, accelerating next-turn Prefill without stealing Prefill's active VRAM.
- **Long-to-Short Prefill relay · Long Prefill → Short Prefill**: After Long Prefill computes a long prompt, it can asynchronously push the KV into Short Prefill's cold tier so later short follow-up turns hit warm local prefixes and slash TTFT.
- **4-tier storage & live cost routing**: Unifies **HBM → Host RAM → Local NVMe SSD → Shared Cold Storage**. Host RAM is pre-pinned at startup to prevent first-offload stalls; local NVMe uses packed direct-I/O volumes with `io_uring`, multi-disk striping, and optional CUDA GDS, collapsing a 64-layer model to just 2 file descriptors; an online cost tracker dynamically chooses the fastest option among local cold reads, remote RDMA, and recomputation.

---

## 4. Session Hold & Peer Subscription: Long-Lived KV Residency for Full-Duplex Streaming

In full-duplex realtime audio/video and multi-turn agents, short incremental chunks arrive every few hundred milliseconds and trigger rapid short Prefills. Releasing KV after each chunk and re-allocating on the next creates heavy allocation churn and leaves hot sessions vulnerable to eviction under load. Omni-Flow addresses this with two native session primitives:

- **Session Hold · Long-Lived KV Residency**
  - Configurable per role, per graph, or per request.
  - **Continuous cross-turn KV retention**: Active sessions hold their physical KV slots across turns, eliminating repeated allocation, release, and cold-reload churn on rapid streaming short Prefills.
  - **Eviction protection under load**: Held session KV stays shielded from LRU eviction throughout the session lifetime, releasing and physically draining only on explicit close, reset, or idle timeout.
  - **Zero publish stall & safe barge-in**: Complete pages publish asynchronously in the background without blocking the current turn; concurrent arrivals or barge-in retries on the same `session_id` serialize and roll back cleanly without deadlocks.
- **Symmetric Peer Subscription · Disaggregated PD Sync**
  - Paired Prefill and Decode workers maintain a live per-session peer channel that pushes newly computed KV pages and sequence progress over NVLink or RDMA, automatically reshuffling across mismatched parallel topologies and tearing down cleanly on disconnect, cancel, or timeout.

---

## 5. Additional Capabilities & Comparison with Open-Source Frameworks

### 5.1 Additional Capabilities

On the same unified foundation, v0.4.0 also includes:
- **Unified Diffusion Runtime**: Shares weight sharing, multi-tier caching, and async scheduling with LLMs across image/video generation & editing, heterogeneous multi-task batching, and realtime streaming video.
- **Native Rust Realtime Audio/Video Frontend**: Built-in full-duplex streaming, VAD segmentation, concurrent fan-out, and instant barge-in rollback.
- **Heterogeneous Attention & Cross-Topology PD**: Unified support for full, MLA, sliding-window, and linear hybrid attention, plus zero-copy or automatic reshuffling across mismatched TP, PP, DP, and DCP layouts.
- **Unified NVIDIA GPU + Huawei Ascend NPU Abstraction**: Shared Rust control plane, 3-tier Data Flow, RoCE RDMA, and deployment tooling across GPU and NPU clusters.
- **WebUI & 22 Open-Source Model Examples**: Desktop and mobile multimodal realtime UI with live topology/KV monitoring and online role-conversion controls; see root `README.md` for the full model list.

### 5.2 Comparison with Mainstream Open-Source Systems

| Dimension | **Omni-Flow v0.4.0** | **vLLM-Omni** | **SGLang Omni** | **NVIDIA Dynamo** | **LMCache** |
|---|---|---|---|---|---|
| **Primary Focus** | Full-stack multimodal graph orchestration + disaggregated data plane + elastic scheduling | Multimodal / Diffusion / VLA pipeline extension on vLLM | Multimodal / Omni multi-stage serving framework in the SGLang ecosystem | Datacenter-scale LLM/multimodal orchestration & routing layer | LLM KV offload & cross-node cache sharing plugin |
| **Deployment Simplicity** | **Stateless-like deployment**; cohesive discovery + self-forming Redis HA, zero extra centralized services | vLLM ecosystem; multi-node sharing often pairs with external orchestration or connectors | SGLang ecosystem; multi-node orchestration and cross-node cache rely on external routers or storage backends | Production requires **NATS + etcd + standalone Router/Planner** | Requires external controller or storage backend services |
| **Orchestration & Model Extensibility** | **Declarative graph DAG + building-block components** across EPD, Diffusion & Realtime | Stage pipeline + point-to-point Connectors | Multi-stage pipeline for multimodal understanding and generation | Component Worker graph focused on LLM PD and multimodal extensions | No workflow orchestration |
| **KV Pooling & Loading** | **Global L1/L2/L3 pooling + Fine/Macro**; forward preload + Decode writeback + Long→Short Prefill relay | Engine KV + Connector transfer between stages | Engine-level Radix / HiCache prefix caching + inter-stage transfer | KVBM tiered blocks + NIXL transfer | Chunk-level RAM, disk & remote offload sharing |
| **Stateful Multi-Turn & Realtime** | **Native Session Hold long-lived residency + symmetric Peer sync** | Experimental full-duplex realtime stage | Engine prefix caching & stage streaming; no cross-role Peer sync | No cross-role symmetric Peer sync primitive | Primarily stateless prefix chunk sharing |
| **Role Conversion & Routing** | **Live role switching + max KV/weight reuse**; free multi-topology mixing, 4D affinity & Short/Long split | Multi-stage resource allocation; no cross-topology KV/weight reuse switching | Static stage placement paired with external router | Strong standalone KV-Router + SLA autoscaling Planner | Cache layer only; relies on external router |

**How they compare at a glance**:
- **vs. vLLM-Omni & SGLang Omni**: Both chain multimodal stages around their respective inference engines. Omni-Flow reuses SGLang's high-performance kernels with zero Data Flow overhead and faster disaggregated PD, while unifying the control plane, disaggregated data plane, and self-forming metadata layer — making **building-block model onboarding, global KV pooling, free multi-topology mixing, bidirectional & Long→Short writeback, Session Hold, and live role switching** built-in capabilities.
- **vs. NVIDIA Dynamo**: Both build on a Rust orchestration foundation. Dynamo requires operating NATS, etcd, and standalone Router/Planner services; Omni-Flow stays completely self-contained with stateless-like deployment, drives Cache-Aware routing directly off its macro-page directory, and adds native **Session Hold, Peer sync, multi-way cold writeback, and max KV/weight-reuse role switching**.
- **vs. LMCache**: LMCache is a focused LLM KV offload and sharing plugin; Omni-Flow integrates Data Flow directly with the control and compute planes to unify globally pooled KV, sharded multimodal temporary tensor LRU pools, independent shared weights, and cache-aware scheduling.
