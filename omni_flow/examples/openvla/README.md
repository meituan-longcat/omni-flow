# OpenVLA family on Omni Flow

This directory serves both vanilla OpenVLA and OpenVLA-OFT through independent
graphs and launch configurations while sharing the Prismatic runtime.

All non-SGLang components load checkpoint tensors through
`omni_flow.compute_flow.utils.modeling`: the vision actor selects only
`vision_backbone.` and `projector.`, while the OFT action head and proprio
projector select their PyTorch checkpoint namespaces. The VLM itself is an
SGLang-native Llama definition and uses SGLang's weight loader. Service code
does not import Hugging Face, OpenVLA, timm, vLLM Omni, or checkpoint-provided
Python. Configuration is parsed as local JSON and the tokenizer is read from
the local SentencePiece model.

Vanilla `graph.py` performs projected vision encoding, one Llama prefill plus
seven greedy action-token decode steps, and deterministic token/action
decoding. Launch it with `start.sh` and call it with `request.py`.

The default LIBERO Goal OFT checkpoint is a one-forward L1 model, not a
diffusion model. `graph_oft.py` expands it into these Compute Flow stages:

1. `vision_encoder.encode`: run each of the primary/wrist images through the
   fused DINOv2/SigLIP tower and multimodal projector.
2. `llm.join_input`: assemble token IDs plus the two 256-patch sequences and
   publish per-token overlay metadata. SGLang performs token embedding,
   normalized-proprio projection and zero action-placeholder overlay inside
   its normal model forward.
3. `llm.generate`: perform exactly one fully bidirectional Llama forward and select the 56 final
   hidden-state positions consumed by the OFT L1 head.
4. `action_decoder.decode`: apply the learned BF16 MLP action head and q01/q99
   inverse normalization, returning an `8x7` physical action chunk.

The OFT runtime loads the checkpoint's complete `model*.safetensors` weights
directly. It does not discover, load, merge, or serve LoRA/PEFT adapters. This
matches the official full-checkpoint inference path; adapter-only checkpoints
must be merged before they are supplied to Omni Flow.

There is no autoregressive decode, diffusion loop, prefix KV transport, or
conversation history. Each control tick supplies a complete current
observation. The controller may execute all eight actions, or execute a prefix
and replan from a new primary/wrist/state observation.

Launch after all four model shards and the proprio projector have downloaded:

```bash
bash omni_flow/examples/openvla/start_oft.sh
```

Send a request:

```bash
python omni_flow/examples/openvla/request_oft.py \
  --image /tmp/primary.png --image /tmp/wrist.png \
  --state 0 0 1 3 0 0 0.02 -0.02 \
  --task "pick up the bowl and place it in the basket"
```

The precision gate is boundary-by-boundary, using the checkpoint's official
Prismatic math: projected vision tensors, initial/follow-up LLM outputs,
selected OFT hidden states, normalized actions, then physical actions. A
service smoke test alone is not considered precision validation.

The two checkpoint families intentionally keep separate DINO normalization
profiles. Vanilla consumes the BF16-rounded constants serialized by its
processor; OFT reconstructs the transform from the original FP32
`means/stds`. Sharing one profile changes the continuous OFT action chunk.
