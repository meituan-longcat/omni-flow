# Qwen3-VL split vision encoder

This example separates Qwen3-VL into a dynamically batched vision actor and a
SGLang language actor. Image and video patches are packed across concurrent
requests, so one batch issues one ViT forward. The vision actor returns the
main embeddings, deepstack embeddings, and `grid_thw`; `join_input` builds the
dense deepstack and 3D mRoPE axes consumed by the text-only Qwen3-VL model.

The vision actor uses the local PyTorch Qwen3-VL ViT implementation and streams
only `model.visual.*` tensors from the checkpoint; it does not import or
initialize SGLang. The shared vision CUDA Graph runner captures one graph per
pixel shape and exact packed sequence layout, with eager warmup before capture.
The cache is bounded by `cuda_graph_max_entries`; during bring-up, the first
replay for each key is compared with eager execution and a mismatching key is
disabled automatically.
The language actor still uses SGLang for decoder inference. Set
`enable_cuda_graph: false` under `vision_encoder.backend_params` to disable only
the ViT graphs.

All Qwen3-VL-specific code lives under `role_impl/`: `vision_encoder.py` owns
the packed ViT hook, `sglang_backend.py` owns deepstack/mRoPE assembly, and
`modeling/qwen3_vl.py` owns the split language model. The shared
`compute_flow/encoder/vision_encoder` package contains no Qwen imports.

Start from the repository root:

```bash
OMNI_FLOW_MODEL_ROOT=/models/Qwen3-VL-8B-Instruct \
  bash omni_flow/examples/qwen3_vl/start.sh
```

`start.sh` derives the language hidden size and deepstack width from the
checkpoint config. They can also be supplied explicitly with
`OMNI_FLOW_MODEL_HIDDEN_SIZE` and `OMNI_FLOW_QWEN3_VL_DEEPSTACK_SIZE`.
The graph accepts OpenAI message content containing either `image_url` or
`video_url` items and serves streaming NDJSON on port 8181 by default.

Send an image URL:

```bash
python3 omni_flow/examples/qwen3_vl/request.py \
  --image https://example.com/image.jpg \
  --prompt "请描述图片中的内容。"
```

Local image paths are also supported and are converted to absolute `file://`
URIs automatically:

```bash
python3 omni_flow/examples/qwen3_vl/request.py --image ./demo.jpg
```

Use `--raw` to print each NDJSON event instead of concatenated output text.

After the service is ready, run the end-to-end smoke request:

```bash
bash omni_flow/examples/qwen3_vl/request.sh
```

The default fixture is a repository-local image, so the smoke test does not
depend on outbound network access. Pass an image URL/path as the first argument
to override it:

```bash
bash omni_flow/examples/qwen3_vl/request.sh \
  https://example.com/image.jpg
```

The smoke test exits non-zero if HTTP fails, the graph reports an error, or the
request finishes without generated text.

## Web UI

The Entry exposes its Qwen3-VL catalog at `/webui/config`. Start the shared UI
in another shell and point it at this Entry:

```bash
OMNI_BACKEND_URL=http://127.0.0.1:8181 \
  bash omni_flow/deploy/webui/start.sh
```

Open port 7860, select **Qwen3-VL / Understanding / Vision Chat**, attach an
image, and send a prompt. The Web UI translates the native graph NDJSON stream
to OpenAI-compatible SSE without buffering the generated text.
