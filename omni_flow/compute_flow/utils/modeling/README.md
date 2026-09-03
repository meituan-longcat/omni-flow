# Model definition foundation

This package is the shared, backend-neutral foundation for encoder and decoder
model definitions. It deliberately does not replace the optimized SGLang LLM
runtime.

## Boundaries

- `parallel.py` describes a TP rank and provides split/all-reduce/all-gather
  through `torch.distributed`. The process group selects NCCL, HCCL or Gloo;
  model code is device independent.
- `layers.py` provides inference-oriented column/row parallel linear and vocab
  embedding/LM-head modules. Their forward API returns a tensor, unlike SGLang's
  quantization-aware tuple API.
- `attention.py` defines one packed QKV contract and selectable `sdpa`,
  `triton`, and `flashinfer` implementations. Explicit unavailable backends
  fail fast; `auto` prefers Triton, then FlashInfer, then SDPA.
- `weights.py` maps full checkpoint tensors to local shards, including packed
  QKV or gate/up partitions. Architecture-specific renames and transforms stay
  in each model implementation.
- `checkpoint.py` selects component namespaces from standalone or Hugging Face
  sharded safetensors checkpoints. Indexed loading opens only shards containing
  the requested encoder/decoder component.
- `loader.py` is the model lifecycle entry point. `shared_weights=None` follows
  `OMNI_FLOW_SHARED_WEIGHT`; an explicit boolean overrides it. The enabled path
  uses the existing global-parameter owner/follower implementation in
  `shared_weight_v2`.
- `sglang.py` is the only optional SGLang bridge and imports SGLang lazily.

Use the generic layers for modality towers, projections and codecs where plain
PyTorch TP is sufficient. Keep SGLang layers for LLM attention, fused MoE,
quantization and other runtime-coupled kernels. This separation makes it
possible to replace the serving backend without rewriting encoder/decoder
models.

## Current model ownership

- LLM/AR/talker structures live under each example's `role_impl/modeling/`
  (for example HunyuanImage-3, Qwen3-Omni, Whisper and Longcat Next). They use
  SGLang layers where fused attention, quantization or MoE requires the serving
  runtime.
- Standalone modality structures stay with their example: Qwen3-VL's ViT is in
  `examples/qwen3_vl/role_impl/qwen3_vl_vision.py`; HunyuanImage-3 vision/VAE
  modules are in its `role_impl/`; Longcat Next encoder/decoder modules are in
  its example package; audio towers and codecs follow the same rule.
- Common actor behavior belongs to `compute_flow/encoder/` and
  `compute_flow/decoder/`; these directories must not own checkpoint-specific
  architecture or preprocessing.
- Longcat Lion remains intentionally unchanged because its composite TP worker
  and packed transport contract do not match the common hook lifecycle.

## Load contract

Models may derive from `ParallelModule` and implement model-specific mapping
around `load_weights`. Construct and load them through `load_model`:

```python
model = load_model(
    build_model=lambda: MyEncoder(context=tp_context),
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
adapting the runtime process group in `modeling.sglang`.

Fish Speech S2-Pro and Qwen3-TTS define decoder-only codec models in their
example packages. Fish selects only DAC quantizer/decoder parameters from its
legacy `.pth` checkpoint; Qwen selects only `decoder.*` from the speech
tokenizer safetensors instead of loading the unused tokenizer encoder.

FlashInfer workspaces are shared per device and execution stream, not allocated
per transformer layer. This keeps CUDA-graph streams isolated without paying a
128 MiB workspace cost for every attention block.
