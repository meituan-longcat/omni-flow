# Diffusion V2 acceleration ownership

This matrix records the local SGLang and vLLM-Omni audit used by Compute Flow.
It distinguishes an implemented execution path from a configuration field.

| Capability | SGLang / vLLM-Omni reference | Diffusion V2 ownership | Status |
|---|---|---|---|
| Tensor parallel | SRT model executor / vLLM distributed model runner | resident backend or H3 torch mesh | implemented |
| Expert parallel | SRT/vLLM fused MoE expert placement | resident MoE backend | Hunyuan Image 3 uses EP2; dense DiTs and SmolVLA's non-routed action expert are ineligible |
| Ulysses SP | `sglang.multimodal_gen.runtime.layers.usp`, vLLM-Omni Ulysses | `parallel/sp.py` | implemented; default H3 SP |
| Ring SP | SGLang templated ring, vLLM-Omni ring backends | `parallel/sp.py` | implemented; opt-in H3 SP |
| K/V all-gather SP | vLLM-Omni all-gather degree | `parallel/sp.py` | retained as exact reference |
| Orthogonal TP x SP | vLLM-Omni SP plan; H3 torch mesh | topology + H3 worker runtime | implemented; requires `tp_size * sp_size` devices |
| Compact masks | SRT Triton extend attention | common `CompactAttentionMask`; model emits O(E) metadata | implemented for Hunyuan, Lance, Cosmos3, BAGEL and SmolVLA |
| Cache-DiT | SGLang/vLLM-Omni Cache-DiT | common torch registry and model-loop probe/reuse | implemented for eligible models |
| Continuous mixed-step batching | vLLM-Omni diffusion scheduler | common scheduler; numerical adapter packs per-row timestep | implemented for all Diffusion V2 users |
| TeaCache / StepCache / MagCache | SGLang TeaCache; vLLM-Omni cache methods | future cache policy plug-ins | audited, not enabled without model-specific quality baselines |
| CUDA graph / compile | both runtimes | backend-specific | H3 supports both; SRT external-forward graph capture is rejected because it bypasses the scheduler capture path |
| Quantization / offload | FP8/modelopt/modelslim, layer offload | backend-specific | H3 supports weight-only quantization and layer offload; external SRT consumes SRT options |
| Attention kernels | FlashAttention, FlashInfer, SageAttention, cuDNN/TRT | backend-specific | selectable where the model mask ABI is supported |
| VAE parallel/cache | vLLM-Omni spatial/patch parallel and Wan feature cache | decoder/encoder roles | audited; not a DiT Compute Flow concern |

## Code placement rule

Performance work is split by ownership, not by the model that exposed the
bottleneck.  A change belongs in Compute/Data Flow when its correctness can be
stated without naming a checkpoint.  A change stays in an example when it
changes model mathematics, token layout, sampling policy, or a quality-tuned
default.

| Shared framework (`compute_flow` / `data_flow`) | Model example |
|---|---|
| request admission, mixed-step scheduling, cancellation and output lifetime | CFG branch count and reduction formula |
| whole-graph HTTP admission for shared multi-role resources | the safe per-example active graph-call limit |
| TP/SP/EP topology contracts, rank rendezvous and shared-weight barriers | checkpoint component names and partition routing |
| paged-KV publication, external-forward transport and opaque tensor extras | prompt/history projection, mRoPE positions and attention-mask semantics |
| equivalent tensor replica transport and receiver-side same-device selection | whether a model publishes its final latent on one device or every local TP device |
| batched output allocation and replica identity/lifetime | output names, shapes and which tensors require equivalent accelerator replicas |
| CUDA IPC publication fence shared by graph outputs and TP fan-out | no model-specific stream synchronization |
| CUDA-event profiling and common attention/MLP/MoE execution helpers | Cache-DiT thresholds, refresh schedules and quality-qualified defaults |
| model-neutral resident flow-Euler loop and batched numerical update | the model input field name, schedule construction and quality policy |
| generic VAE allocation, memory format, tiling hooks and media serialization | latent geometry, model-specific VAE loading and codec/mux semantics |

The replica transport is intentionally model-agnostic.  A producer may create
one logical output on several accelerator devices; `data_flow` records them as
one replica group.  `copy_output_to_input` then chooses an exact target-device
copy first, a same-host accelerator copy second, and a remote copy last.  The
graph and decoder do not name a TP rank, so changing TP placement does not
require editing a model graph.

Ordinary multi-output roles use the shared batched allocator, which prefers one
Memory Manager round trip and preserves a per-output fallback for rolling
upgrades. Replicated outputs deliberately remain on the richer single-output
contract. Each publication receives an opaque unique replica-group identity,
so previews, final outputs, sessions and multiple producers cannot alias merely
because their logical parameter names match.

The resident flow-Euler fast path is split along the same boundary. Compute
Flow owns the transport keys, arbitrary-rank `[batch, ...]` state update and
validation; an example supplies only the model input field and its explicit
per-request sigma/delta schedule. This keeps action, image and video diffusion
on one worker protocol without importing model names into the common runtime.

Ulysses is admitted only when the TP-local attention-head count is divisible by
the SP world size. The shared operator fails closed on an incompatible layout;
it never silently changes the requested SP algorithm.

The resident SRT external-forward endpoint currently has no orthogonal SP
worker axis. SRT `attn_cp_size` is folded into its TP world and its generic CP
preparation is scheduler/model specific; the external endpoint deliberately
does not advertise that as TP x SP. H3 is the current physical SP consumer of
the shared implementations. Migrating the other resident SRT models to SP
requires an external-forward CP preparation ABI or a replicated-weight SP
worker axis in SRT itself.

## Two-device topology

Both audited upstream runtimes form independent TP and context-parallel axes:

```
world_size = tp_size * sequence_parallel_size * other_parallel_sizes
```

Consequently, an orthogonal TP2 + Ulysses-SP2 DiT needs four devices. Folding
both coordinates onto the same two ranks would retain only the diagonal tiles
of the two-dimensional shard and is not the same algorithm. Two devices can
instead host an LLM at TP2 and a DiT at TP1/SP2, or use TP2 with TP-group
sequence-parallel reduce-scatter for non-attention activations. The latter is
Megatron-style sequence parallel, not Ulysses context parallel.

## Cache-DiT acceptance

An enabled policy is not evidence of acceleration. Acceptance must report the
number of refreshes and skipped back-block executions and compare wall time
against an otherwise identical cache-off run. The current resident adapters
attach request-local DBCache metadata only to singleton model forwards;
physically fused multi-request forwards deliberately bypass it until cached
state can be represented per packed row. Therefore Cache-DiT may have no
effect on a concurrent C4 workload even when it is enabled in deployment
configuration.

Thresholds, force-refresh schedules, numerical tolerances, and benchmark
results are model policy. They belong in each example and its CI suite rather
than in the shared runtime. Compute Flow owns policy validation, bounded state,
telemetry, and exact cache-off behavior; an example owns the decision to enable
an approximate profile.

## MiniMax-H3 parity record (2026-08-28)

The previous optimization summary omitted H3 because only an OmniFlow
SDPA/Triton A/B had been run.  The following run closes that gap with the same
BF16 topology and request on both runtimes: two H20 GPUs, DiT TP2, text encoder
TP1, VAE TP1, Torch SDPA, eager execution, T2VA 256x448, four seconds, 50 sigma
points, seed 42.  vLLM-Omni DLO, text-encoder TP2 and VAE patch parallelism were
disabled because they do not match the OmniFlow placement under test.

| Runtime | Client E2E | Denoise | VAE decode | Mux | Output contract |
|---|---:|---:|---:|---:|---|
| OmniFlow | 40.74 s | 38.69 s | 1.30 s | 0.50 s | 107-frame H.264 + 32 kHz stereo AAC |
| vLLM-Omni 0.28 environment | 42.55 s | 41.97 s engine | included | 0.31 s encoding | 107-frame H.264 + 32 kHz stereo AAC |

OmniFlow is 4.3% faster in this matched run.  Its denoiser accounts for about
95% of client E2E, so future H3 work should remain focused on generic MoT/DiT
execution rather than transport, VAE, or mux micro-optimizations.
