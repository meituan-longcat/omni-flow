# Shared PD CI contracts

These tools observe the existing runtime. They do not allocate KV/history,
decide cache ownership, or manufacture transfer/publication completion.

- `readiness.py`: fresh owned Ray actor state, launcher completion, Entry health,
  registry membership and direct native role status. Callers declare role names
  and counts with `--expected-role`; none are selected by model identity. A single
  HTTP actor can be resolved from fresh owned placement with `--entry-role`;
  replicated frontends require an explicit public/LB address via `--entry-host`.
  The port remains an explicit deployment declaration; Ray head is not a proxy.
- `actors.py`: strict native ownership/drain counters, phase activity and physical
  device placement. Callers supply `PhasePlacement` dimensions and excluded
  downstream roles when testing cancellation during prefill.
- `layout_evidence.py`: collect sealed native manifests from every owned MM and
  validate complete component/participant coverage. Exact-copy compatibility
  still requires real transfer receipts; incompatible layouts require native
  transformation evidence. Collection currently maps a local host and one SSH
  host explicitly; placement validation and inventory comparison accept larger
  declared groups.
- `tiered_stress.py` & `run_dist_tiered_stress.sh`: model-agnostic 3-tier
  (GPU/NPU → Host CPU → Local SSD) offload/upload, layerwise staged preload,
  mid-stream cancellation, deterministic canary, and post-upload greedy
  accuracy probe stress harness with Redis zero-raw-`EVAL`, MM quarantine,
  SSD activity, and log anomaly gates. Invoked directly by nightly stability
  suites in `llm_only` and `qwen4` manifests or standalone across 2-node
  distributed topologies (`pp2_to_tp2`, `dpa2_to_cp2`, `cp2_to_dpa2`,
  ).
- `../runtime_probe.py`, `../ray_probe.py`: isolate diagnostic SDKs and separate
  process/import bootstrap from the actual query deadline. Unknown, malformed
  or timed-out observations cannot qualify readiness.

An example owns model/checkpoint assets, topology and capacity declarations,
HTTP payloads, numerical checks, quality datasets and workload sizes. It imports
these shared contracts instead of copying RPC observation, placement or physical
drain loops. Shared helpers do not import examples or inspect model names.

The current DeepSeek PD harness is the first integrated caller. Another backend
must supply the same native snapshot, registry and sealed-layout contracts;
backend/model GPU qualification remains separate from helper unit tests.
