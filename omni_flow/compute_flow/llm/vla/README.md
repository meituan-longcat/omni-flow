# VLA LLM compute flow

This package contains the VLA request/response contract and checkpoint
metadata rules used by the LLM-centered VLA flow.  Iterative generation and
action decoding deliberately stay in their own Compute Flow layers.  The two
independent model packages are:

- `omni_flow/examples/smolvla`
- `omni_flow/examples/openvla`（同时包含 vanilla 与 OFT graph）

Runtime code must not import the sibling `lerobot/`, `openvla/` or
`vllm-omni/` trees.  Those trees are reference material for migration and
parity testing only.

## Compute Flow ABI

The graphs use the same public interfaces as the Hunyuan and Bagel examples:

```text
llm.parse_request
vision_encoder.encode
llm.join_input
llm.generate
diffusion.generate       # only for an iterative action head
action_decoder.decode
```

There is deliberately no `processor.prepare`, `policy.predict`,
`llm.prefill`, `llm.extract_action_features` or
`diffusion.generate_actions` graph interface.  Model-specific behavior is
implemented by hooks behind the common interfaces:

- preprocess hooks make VLA frames and validate checkpoint-dependent fields;
- `join_input` hooks project state/proprio and assemble the multimodal prefix;
- LLM generation hooks request/publish hidden states when OFT needs them;
- diffusion generation hooks implement the action scheduler and output ABI;
- action decoder hooks load the optional learned head and finalize actions.

## Expanded SmolVLA graph

```text
input_request
    │
    ▼
llm.parse_request ───────────── state / noise params / decode context
    │ image frames                         │
    ▼                                      │
vision_encoder.encode                      │
    │ image embeddings                     │
    ├──────────────┐                       │
    └─────────────────────► llm.join_input ◄┘
                                │ prefix-only request
                                ▼
                         llm.generate
                         (only_prefill=True)
                                │ fixed prefix KV
                                ▼
                       diffusion.generate
                    Action Expert + Euler loop
                                │ normalized [B,H,Dmax]
                                ▼
                     action_decoder.decode
                                │ [H,D] physical actions
                                ▼
                             entry
```

LLM-owned computation is image encoding, task/state embedding, prefix
assembly and one VLM prefix forward.  Diffusion-owned computation starts at
Gaussian noise and, for every flow-matching timestep, embeds noisy actions,
runs the Action Expert against the fixed prefix KV, projects velocity and
performs the Euler update.  The decoder crops `max_action_dim` to the physical
dimension, applies an optional ALOHA transform, unnormalizes and packages the
chunk.

The upstream defaults are a 50-step action chunk and 10 Euler integration
steps.  RTC is an alternative trajectory update inside the diffusion hook;
it may consume the previous action chunk and execution delay, but it is not a
postprocessing interpolation.

## Expanded OpenVLA-OFT graph

Default L1 checkpoint:

```text
parse_request -> vision_encoder.encode ─┐
       └───────────────────────────────┼-> join_input
                                      │       │
                         proprio/action placeholders
                                               │
                                               ▼
                                         llm.generate
                                      one forward, hidden states
                                               │ action-token features
                                               ▼
                                      action_decoder.decode
                                  learned L1 MLP + unnormalize
```

Token embedding, image overlay, proprio projection and zero action placeholders
are SGLang model work triggered by `join_input` metadata; there is no separate
embedding lookup graph node. The L1 path has no diffusion role and no
autoregressive action-token loop.
Its complete action chunk is predicted in parallel from final-layer hidden
states at action-placeholder positions.  Only this launcher-backed OFT graph
is part of the current runtime contract; checkpoint variants need their own
resource roles, hooks and launcher selection before a graph is added.

## Action decoder boundary

`processor.finalize` is modeled as the special Compute Flow
`action_decoder.decode` role.  The common role owns device activation,
dynamic batching, checkpoint hook selection, request ordering and the
one-request/one-action-chunk response.  Its shared normalization helper owns
device/dtype-preserving `mean/std`, `min/max` and `q01/q99` tensor math plus
statistic/mask validation. Hooks own:

- action dimension crop and shape validation;
- checkpoint normalization mode/default selection and OFT's reference span
  epsilon;
- embodiment transforms such as ALOHA;
- the OpenVLA-OFT L1 MLP, when the selected checkpoint uses it.

The SmolVLA velocity head is not finalize work; it remains in the iterative
generation role because moving it would split learned model computation at
the wrong boundary.

## `history_info` and multi-round semantics

Robot control ticks are not conversational turns.  Every tick supplies a new
image/state observation, so the multimodal prefix changes and cross-tick KV
reuse is unsafe by default.

The graphs do not bind `history_info`: a control tick is a single-round call
and must not append its result to semantic chat history.  SmolVLA publishes
its request-local fixed prefix K/V into the framework `kv_cache` global
parameter; the graph edge carries only a `prefix_len` completion fence.  This
cache is consumed inside the same graph call and is not a cross-turn cache.
OFT L1 needs only one LLM forward and therefore does not publish KV.

There are two optional forms of state, neither of which is LLM conversation
history:

- RTC state: previous action chunk, execution horizon and measured inference
  delay, keyed by robot session and cleared on `reset=true`;
- client action cursor: which row of the returned chunk has been executed.
  This stays on the robot client so a fresh observation cannot accidentally
  consume a stale server-side queue.

Conversation `history_info` should be introduced only if a future model truly
defines a multi-turn language protocol, not as storage for control-loop state.

## External contract

The graph call is `predict_action` and accepts:

```json
{
  "model": "smolvla",
  "observation": {
    "images": {"top": "image payload"},
    "state": [0.0],
    "task": "pick up the cube"
  },
  "seed": 7,
  "unnorm_key": "optional checkpoint statistics key",
  "inference": {"num_steps": 10}
}
```

One request represents one robot control tick. The conventional input is the
current language task, the checkpoint-defined camera views, and the current
raw proprioceptive state in the checkpoint feature order. It is not a chat
history and the client must not feed a previously predicted action back as
`state`.

The bundled WebUI exposes `state` under **Parameters** as a JSON array (a
comma/space-separated list is accepted too), while the composer text is
`observation.task` and uploaded images are assigned to cameras in upload
order:

| model | image order | state entered in WebUI |
| --- | --- | --- |
| SmolVLA | `camera1`, `camera2`, `camera3` | 6 values in the checkpoint's `observation.state` order; normalized internally from checkpoint statistics |
| vanilla OpenVLA | `camera1` | `[0]` compatibility placeholder; this model does not condition on proprio |
| OpenVLA-OFT LIBERO | `camera1`, `wrist` | 8 raw values: end-effector position (3), axis-angle orientation (3), gripper joint positions (2); q01/q99-normalized internally |

The result is semantic structured data, not an action encoded into LLM text.
The graph's `action_response` field may cross the current NDJSON ABI as JSON,
but the WebUI adapter immediately validates and decodes it into an OpenAI
content part shaped as `{"type":"action","action":{...}}`. The browser keeps
that object structured and renders the `[horizon, action_dim]` matrix.

The terminal result always contains one complete chunk:

```json
{
  "actions": [[0.0]],
  "model": "smolvla",
  "action_horizon": 50,
  "action_dim": 6,
  "normalized": false,
  "metadata": {}
}
```

## Migration status and parity gate

SmolVLA, vanilla OpenVLA and OpenVLA-OFT have checkpoint-backed split
kernels. Encoder, LLM component, learned proprio projector and learned action
decoder weights enter through `compute_flow.utils.modeling`; deterministic
decoders use the same common decoder execution role but have no weights to
load. The local vanilla `openvla-7b` checkpoint is never treated as an OFT
checkpoint.

Parity tests must use identical image tensors, normalized state, prompt token
IDs and initial noise.  Compare prefix layout/KV length first, then every
diffusion step (where applicable), normalized chunks and finally unnormalized
physical actions.  CUDA graph and tensor-parallel optimization come only after
these checks pass.

For OpenVLA, reference loading must use the checkpoint's supported
Transformers 4.40.1 stack or an explicit modeling-based tensor loader.
Transformers 5's generic remote `from_pretrained` path is not a valid baseline
for this checkpoint: it can leave a subset of tensors initialized even though
the progress display reaches 100 percent.
