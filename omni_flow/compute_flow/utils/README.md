# Compute Flow utilities

Alongside shared device, modeling and request-input helpers, this package owns
model-independent Graph/MemoryManager I/O, request-keyed
component cancellation, bounded worker handoff, model admission, and ordered
cross-role credits. It does not prescribe a modality, codec, solver, or model
state. A credit is released by a downstream completion signal chosen by the
owning Graph; a producer `yield` alone is not completion.

These are optional support modules, not a mandatory base for every
Compute Flow module. ASR, TTS and realtime ingress keep their own modality
contracts; use one of these helpers only when its ownership/ordering contract
matches the target Role. Import the needed submodule directly so Graph I/O
does not transitively load worker threads or RoleImpl.

All repository consumers import Graph I/O directly from this package; there is
no legacy Graph I/O module under `diffusion/runtime`. That runtime retains
its generation, deadline, unsafe-section
and collective convergence token, while reusing this package's component
registry ownership semantics. Do not move collective safety into this package.


## Numerical compile and prepared outputs

`compile_config.py` owns framework-free compile policy. `compile.py` owns the
bounded exact-layout CUDA Graph runner and regional compilation wrapper; SRT
providers and model adapters import them directly. `torch_compile.py` and
`tensor_region.py` own the shared startup `torch.compile` and pure-tensor CUDA
graph lifecycle reused by encoder and decoder runtimes. Diffusion's config envelope
retains its own digest and error contract. A graph region must not include
Cache-DiT decisions, RNG ownership, MM IO or request-state mutation.

`device.py` (`DeviceBackend` / `DeviceAdapter` / `DeviceBoundMixin`, including
lazy-safe `is_initialized()` and `iter_initialized_accelerator_backends()`) and
`cuda_graph.py` (`capture_device_graph`, `BucketedSequenceCUDAGraphRunner`) provide
the shared CUDA/NPU accelerator abstraction reused across `compute_flow` and
`examples/` without hardcoding `torch.cuda` stream/graph boilerplate.

Encoder and decoder graph policies are not yet merged into `compile.py`:
pre-capture, OOM recovery, replay verification and NPU behavior need explicit
adapters and cross-stream tests before replacing those implementations.


## Ownership and scope

Shared does not mean engine-free: these utilities can be reused across compute
components while retaining a declared numerical dependency. Selecting the LLM
engine does not switch encoder, decoder or diffusion implementations.

| Responsibility | Modules retained here | Boundary / callers |
|---|---|---|
| Device and numerical execution | `device`, `cuda_graph`, `compile`, `compile_config`, `torch_compile`, `tensor_region` | Encoder, decoder and numerical model execution; no request resource authority |
| Compute/IO bridging | `resource_program`, `graph_io`, `stream_worker`, `streaming_role`, `request_cancellation`, `chunk_credits` | Shared role execution, native IO and physical completion; graph-specific collective safety stays with its owner |
| Input/output and content layouts | `request_inputs`, `compute_executor`, `hook_registry` | Input adapters, compute workers and encoder/decoder hook registries; no independent MM lifecycle |
| KV/weight adapters | `shared_weight`, `kv_pool_barrier`, `kv_resource_projection`, `paged_kv_slots` | LLM and diffusion/shared model loading; MM owns allocations and lifetime |
| Numerical forward contracts | `attention_masks`, `flow_match`, `async_workspace_contract` | Mask semantics, Euler update and async workspace validation shared across execution paths; not a serving engine |
| Component startup | `sglang_multimodal` | SGLang multimodal component loading shared by text encoder and VAE decoder |
| Model definitions | `modeling/` | Shared numerical interfaces and reusable components; see its README |

`modeling/` includes both generic contracts (`backend`, `module`, `parallel`,
`loader`, `weights`, `checkpoint`, `storage_policy`, `regions`, `layers`,
`attention`) and reusable cross-example components (`mot`). Single-model
components (`vision_transformer`, `sentencepiece_tokenizer` for OpenVLA;
`wan_vae` for Lance; `wan_autoencoder` for Cosmos3; `gpt2_tokenizer` for
SmolVLA) and single-owner helpers (`shared_kv_and_weight`, `resident_forward_spec`,
`dtypes` and `tts/spawn_compat` for LLM; `tensor_outputs` and `native_values` for
diffusion_v2; `video_encoding` for decoder; `health` for Control Flow SDK;
`audio_metadata` and `startup` for top-level `omni_flow/utils`) live with their
owning modules.

SGLang-specific resident execution (`resident_runtime`, `resident_forward`,
`resident_worker`) lives under `llm/backends/sglang`, alongside its layer provider
and bootstrap; its shared forward schema lives in `llm/resident_forward_spec.py`.
Worker launch paths point directly to the owning backend.

Pure forwarding modules are removed: import content-page identity directly from
`omni_flow.data_flow.client.sequence.identity`, and mask registration/dispatch
from `attention_masks`. No compatibility module or second registry is retained.
Tests for these shared utilities live in `tests/`; resident backend tests live
with the SGLang backend tests. These moves do not claim that all existing Python
runtime mechanisms have been migrated to Rust.
