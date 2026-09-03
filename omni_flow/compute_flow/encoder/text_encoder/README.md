# Text encoder

`BatchedTextEncoderRole` moves diffusion prompt encoding into the common
encoder runtime. It batches prompt strings before tokenization/model forward,
deduplicates equal cold misses, caches all embedding tensors as one atomic CPU
bundle, and preserves each tensor's original shape in `prompt_handle` while
keeping the existing flattened cross-role tensor contract.

The default `SglangTextEncoderHook` loads the tokenizer/text-encoder modules
listed in `role_io.required_modules` and executes SGLang's
`TextEncodingStage`. A model with different preprocessing or output semantics
can provide a dotted `hook_class` implementing `TextEncoderHook`.

## CUDA configuration

```yaml
role_class: omni_flow.compute_flow.encoder.text_encoder.role.BatchedTextEncoderRole
backend_params:
  model_path: /models/FLUX.1-dev
  model_family: sglang
  dtype: bfloat16
  enable_cuda_graph: false
  role_io:
    required_modules: [text_encoder, text_encoder_2, tokenizer, tokenizer_2]
```

The default text hook returns no graph key because tokenization is Python-side;
batching and cache are enabled independently of CUDA Graph.

## Ascend NPU configuration

```yaml
role_class: omni_flow.compute_flow.encoder.text_encoder.role.BatchedTextEncoderRole
backend_params:
  model_path: /models/FLUX.1-dev
  model_family: sglang
  device: npu
  dtype: bfloat16
  enable_cuda_graph: false
  role_io:
    required_modules: [text_encoder, text_encoder_2, tokenizer, tokenizer_2]
```

No NPU-specific text role is needed. The common device adapter requires
`torch_npu`, activates the actor-local Ascend device before SGLang imports its
platform implementation, and the ordinary text role retains dynamic batching
and `OMNI_FLOW_TEXT_ENCODE_CACHE`. CUDA Graph is explicitly disabled because
the current text hook has no tensor-only graph key.
