# SmolVLA on Omni Flow

The graph is intentionally split at model-compute boundaries:

1. `vision_encoder.encode`: SigLIP vision tower plus connector.
2. `llm.join_input`: assemble image/language/state prefix IDs and per-token
   overlay metadata. SGLang performs token embedding and state projection in
   the model forward; the graph has no separate embedding lookup node.
3. `llm.generate`: one prefix-only 16-layer VLM forward. It commits prefix K/V directly to the `kv_cache` global parameter and emits only `prefix_len`; there is no autoregressive token decode.
4. `diffusion.generate`: the Action Expert reads the fixed prefix KV for every Euler step and returns a normalized `[B, 50, 32]` chunk.
5. `action_decoder.decode`: crop to six physical axes, optional ALOHA conversion, mean/std inverse normalization, JSON response packing.

The policy in the vision, LLM and diffusion actors is constructed locally and
loaded through `omni_flow.compute_flow.utils.modeling`; weight loading no
longer calls LeRobot's policy loader. The runtime imports neither LeRobot,
Hugging Face nor vLLM Omni: checkpoint JSON, safetensors and the local GPT-2
BPE assets are read by the in-tree implementation. This keeps direct and
global parameter sharing on the same lifecycle. Graph scheduling, transport
and finalization are owned by Omni Flow.

No conversation history is reused between control ticks, so this graph does
not bind `history_info`.  It does bind the framework `kv_cache` global
parameter: the LLM role writes token-major prefix K/V directly into the shared
MemoryManager pool and the diffusion role reads it after the `prefix_len`
commit fence.  KV is not published as a graph tensor.  RTC's previous action
chunk is a separate future extension and must not be stored as LLM chat
history.

This checkpoint has `n_obs_steps=1`: every `predict_action` consumes only the
latest image from each camera and the latest state.  It returns a 50-step
action chunk.  A controller may execute the whole chunk or execute only the
first K steps and replan from a fresh observation; unexecuted rows from the
old chunk must not be silently mixed into the next request unless an explicit
RTC policy owns that state.

The HTTP service does not execute robot actions and does not keep a server-side
action deque.  To reproduce LeRobot's `select_action` behavior, the robot
controller keeps the returned chunk locally, pops one row per control period,
and sends the next complete observation when that deque is empty.  For
receding-horizon control it instead executes the first K rows, discards the
remaining rows, and immediately replans from a new observation.  Reuse a
stable `session_id` across those requests for scheduling and request-local
global KV ownership; this does not turn the requests into LLM chat history.

The `lerobot/smolvla_base` checkpoint contains policy weights and policy
normalization configuration. It does not include the SmolVLM2 tokenizer/BPE
and processor configuration required by this implementation. Store those
assets next to the policy weights in a checkpoint subdirectory:

```text
smolvla_base/
├── config.json
├── model.safetensors
└── smolvlm2_500m/
    ├── config.json
    ├── tokenizer.json
    ├── tokenizer_config.json
    ├── vocab.json
    ├── merges.txt
    ├── added_tokens.json
    ├── preprocessor_config.json
    └── ...
```

Download only the configuration and tokenizer files from the pinned upstream
snapshot; the separate SmolVLM2 model weights are not needed:

```bash
export OMNI_FLOW_MODEL_ROOT=/path/to/models/lerobot/smolvla_base
python3 - <<'PY_ASSETS'
import os
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
    revision="7b375e1b73b11138ff12fe22c8f2822d8fe03467",
    local_dir=os.path.join(os.environ["OMNI_FLOW_MODEL_ROOT"], "smolvlm2_500m"),
    allow_patterns=["*.json", "merges.txt", "LICENSE"],
)
PY_ASSETS
```

`start.sh` defaults `OMNI_FLOW_SMOLVLM_ROOT` to
`$OMNI_FLOW_MODEL_ROOT/smolvlm2_500m`. Override it to use another local snapshot.
For CI using a custom checkpoint path, set both component roots:

```bash
export SMOLVLA_CI_MODEL_ROOT="$OMNI_FLOW_MODEL_ROOT"
export SMOLVLA_CI_VLM_ROOT="$SMOLVLA_CI_MODEL_ROOT/smolvlm2_500m"
```

CI defaults both roots to the local `models/lerobot/smolvla_base` layout above
and checks the external processor files as deployment identity inputs. No
runtime download or `/tmp` asset directory is required. The upstream snapshot
is Apache-2.0 licensed.

Requests use the graph HTTP adapter and must select one of the checkpoint's action-stat keys (`so100`, `so100-blue`, or `so100-red`):

```json
{
  "graph_call": "predict_action",
  "model": "smolvla",
  "unnorm_key": "so100",
  "observation": {
    "state": [0, 0, 0, 0, 0, 0],
    "task": "pick up the object",
    "images": {
      "camera1": "file:///tmp/camera1.png",
      "camera2": "file:///tmp/camera2.png",
      "camera3": "file:///tmp/camera3.png"
    }
  },
  "seed": 7,
  "inference": {"num_steps": 10}
}
```

The bundled client accepts `--session-id robot-1` so a control loop can reuse
one session across replanning ticks.  Each invocation still sends a complete
observation; there is no implicit observation-window mutation in the server.

The real-checkpoint precision gate fixes the image tensor, normalized state
and initial Gaussian noise, then compares LeRobot's monolithic
`sample_actions` with the split prefix/KV and Euler path. The expected gate is
bitwise equality of the full normalized chunk before decoder validation.
