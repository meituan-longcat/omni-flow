# Shared model definition and execution adapters

Diffusion, encoder and decoder reuse model definitions through `backend.py`:
model construction, deployment-owned parallel binding, and numerical forward.
Shared numerical layers use SGLang. Selecting the LLM engine does not change
encoder, decoder or diffusion numerical definitions. Each
engine retains its own model registry, attention implementation, runner and
scheduler. Unknown backends or unsupported operations fail explicitly.

For serving LLMs, selecting an engine selects its native model implementation.
The shared Compute Flow boundary covers requests, outputs, weight ownership,
resource declarations and completion/cancellation. Engine adapters translate
their actual KV and attention-state layouts into the shared native resource
contracts; the two engines need not have identical tensor layouts or model
outside the current migration acceptance scope.

## Boundaries

- `sglang.py` provides shared model construction with explicit
  construction, shared weights and outputs; it does not replace these layers.
- `layers.py` adapts parameter construction and SGLang numerical kernels to
  tensor-returning APIs. Explicit TP collectives preserve packed QKV order and
  add row-linear bias after reduction; TP=1 preserves the fused bias epilogue.
  Parameter names stay `weight`/`bias`, without a nested implementation prefix.
- `parallel.py` binds a deployment-owned torch process group, including an
  SGLang coordinator's device group. Standalone towers do not require the SRT
  global TP singleton. Group creation, request fanout and cancellation belong
  to the deployment/runtime, not the model definition.
- `loader.py` binds the model's final parallel layout **before** local loading
  or shared-weight owner/follower construction. MM remains the sole authority
  for weight storage and lifetime. No post-bind structural conversion occurs.
- `attention.py` preserves packed attention numerical/layout contracts and
  existing kernel choices; special RMS epsilon/cast variants remain numerical
  adapters. Standard tensor operations and convolution implementations are not
  a separately maintained basic-layer backend.
- `weights.py` and `checkpoint.py` retain checkpoint mapping, packed shard
  extraction, selective loading and the existing shared-weight identities.

## Encoder/decoder group adaptation

A component can pass `tp_group=group` to `initialize_model_loader`, or use an
explicit `ModelParallelBinding`. Both torch ProcessGroup and SGLang
GroupCoordinator handles are accepted. Hook configuration may select an already
initialized group explicitly:

```yaml
model_parallel:
  group: world  # or sglang when the deployment owns an SRT TP group
  size: 2
```

Without a binding the default is TP=1, even when an unrelated WORLD exists.
Requested size and actual membership are validated at startup. The adapter does
not automatically create missing workers or broadcast independent requests:
all participating ranks must receive the same physical batch in collective
order through their deployment. Different encoder/decoder groups stay separate.

Model definitions use public components without specifying rank or strategy.
Hooks retain modality-specific preparation, forward and output splitting. Shared
component forward boundaries call the actual override through `model_forward`,
including graph callbacks. Pure numerical calls stay on the existing compute
owner; this abstraction adds no IO, scheduler or resource-lifetime authority.

Additional SP/CFG/EP/DP handles require a concrete lowering rule and are currently
rejected by the generic model binding. This is not a claim of completed
multi-strategy support or whole-repository async migration.

## Load contract

Models may derive from `ParallelModule` and implement model-specific mapping
around `load_weights`. Construct and load them through `load_model`:

```python
model = load_model(
    build_model=lambda: MyEncoder(),
    parallel_binding=resolve_parallel_binding(tp_group=deployment_tp_group),
    load_weights=lambda model: model.load_weights(checkpoint_items),
    weight_root=model_path,
    target_device=device,
    manager=memory_manager,
    shared_weights=None,
)
```

When sharing is enabled, `manager` is mandatory. TP parameters carry their own
rank/world-size metadata, so shared global-parameter names remain correct even
when no SGLang process-global TP state exists.

Hooks may set `backend_params.shared_weights: true|false` for a role-local
override. If it is absent, the process-level `OMNI_FLOW_SHARED_WEIGHT` policy
remains authoritative. Llama-MoE ASR, Qwen3-ASR, Whisper ASR and Qwen3-VL now
construct their standalone towers through this managed lifecycle instead of
calling global-parameter RPCs directly.

Plain PyTorch components can use `load_module_from_safetensors`; custom TP
models can stream `iter_safetensor_weights` into `ParallelModule.load_weights`.
Both APIs resolve prefixes through the shard index before opening files, which
is important when one repository interleaves VAE, LLM and encoder weights.
Legacy `.pt`/`.pth` state dictionaries can use
`load_module_from_torch_checkpoint`; unlike safetensors, that format cannot
avoid mapping the complete checkpoint before selecting a component.

The migrated ASR/vision towers accept `backend_params.attention_backend` with
`sdpa` (compatibility default), `triton`, `flashinfer`, or `auto`. Their
Transformer attention, FFN and output projectors use the common parallel
modules. Qwen3-ASR and Whisper checkpoints store Q/K/V separately; the loader
writes each tensor directly into its fused rank-local QKV partition. SigLIP2
still uses its padded-mask attention contract; it should move only after the
common attention facade grows an explicit mask contract rather than converting
padding into an ambiguous packed layout.

HunyuanImage-3's VAE decoder and LongCat Next's image/audio decoder components
also use the managed lifecycle and selective checkpoint API. LongCat Next's
image/audio generation heads use the generic TP context, parallel projections,
packed attention and shard-aware loader; their SGLang integration is limited to
adapting the runtime process group in `compute_flow/utils/modeling/sglang.py`.

Fish Speech S2-Pro and Qwen3-TTS define decoder-only codec models in their
example packages. Fish selects only DAC quantizer/decoder parameters from its
legacy `.pth` checkpoint; Qwen selects only `decoder.*` from the speech
tokenizer safetensors instead of loading the unused tokenizer encoder.

FlashInfer workspaces are shared per device and execution stream, not allocated
per transformer layer. This keeps CUDA-graph streams isolated without paying a
128 MiB workspace cost for every attention block.

## Framework isolation inside utils

Public callers use `layers`, `attention`, `mot`, and the model-construction
contract in this package. SGLang dependency resolution, TP partition lowering
and packed-prefill kernel ABI are local to `sglang.py`; the concrete dual-route
implementation is in `sglang_mot.py`, behind the public `mot` interface.
There is no runtime dependency from shared modeling to `compute_flow.llm`.
LLM backends may consume these utilities, not the reverse.

The existing layer adapters preserve public class paths, weight names, explicit
parallel groups and numerical semantics. Selecting `OMNI_FLOW_LLM_ENGINE` never
changes these shared numerical layers. This isolates framework upgrade changes;
it does not claim an alternative numerical implementation is already available.
