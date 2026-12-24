# DeepSeek PD stress and correctness runbook

This directory is the reproducible two-host harness for the global-parameter
transfer refactor. It drives a real prefill/decode graph, fails closed on the
first request error, records client/timeline/Ray logs, and checks strict
offload metadata plus TP-reshard evidence.

The production default is **DeepSeek-V2-Lite**. Same-host and cross-host PD use
the single canonical `../graph_pd_simple.py`; this harness contains only
topology, lifecycle, benchmark, and validation code.

## Fixed test environment

| Item | Prefill/head | Decode/worker |
|---|---|---|
| login | local | `hadoop-friday-llm@33.29.17.149` |
| data-plane IP | `10.245.0.216` | `33.29.16.119` |
| Ray label | `omni_flow.role=prefill` | `omni_flow.role=decode` |
| GPU count | 2 × H20 | 2 × H20 |
| RDMA device | `mlx5_5` | `mlx5_1` |
| Mooncake GID index | `7` | `11` |
| Python overlay | `/tmp/omni_pd_py_overlay_20260816_v2` | same path |

The application connects to the two-node Ray head at `10.245.0.216:6380` and
to the isolated metadata Redis at `10.245.0.216:17379`. Entry listens on
`10.245.0.216:8181`. Rust IPC ZMQ is forced off on both sides for this test by
setting its client and server flags to `0`. Whether Ray is reused or created by
the harness, both daemons inherit the repository root, the same Python overlay,
and the same two Rust-ZMQ flags; setting these only in the later role resource
environment is too late for runtime preflight and Memory Manager actor creation.
The harness protects this cross-host Redis with a per-run random password. Set
`OMNI_FLOW_PD_REDIS_PASSWORD` before `start` only when a fixed secret is needed;
the secret is persisted only in the mode-0600 run state and passed to all clients.

When the harness owns Ray (`OMNI_FLOW_PD_USE_EXISTING_RAY=0`), its object store
is capped on both hosts by `OMNI_FLOW_PD_OBJECT_STORE_MEMORY_BYTES` (2 GiB by
default). Ray's automatic host-memory fraction is not an acceptable default on
these nodes because plasma, the 4 GiB registration probe, and Memory Manager's
L2 mappings all consume `/dev/shm`.

The current matrix keeps every model replica at TP1:

| topology | prefill replicas × TP | decode replicas × TP | expected transform |
|---|---:|---:|---|
| `p1d1` | 1 × 1 | 1 × 1 | equal-shard remote copy |
| `p1d2` | 1 × 1 | 2 × 1 | decode replica fan-out |
| `p2d1` | 2 × 1 | 1 × 1 | prefill replica fan-in |

The historical 2026-08-17 artifacts used the older TP-only meaning of the
P1D2/P2D1 labels; they are retained as historical evidence, not as baselines
for this replica-aware matrix. Their runtime preflights verified the same source digest
on both hosts:
`f2ba39a3c86c8197813fddcfbfc034a52745c9bb634b5d490caa79c635146c9a`.

This DeepSeek graph is a real-GPU qualification of the common Global
Parameters transport and the LLM SGLang adapter. It does **not** instantiate a
Diffusion role, so it is not evidence for a real Diffusion GPU PD path.
Diffusion reuse of the same page/history contracts is covered by its focused
backend tests and the stateful cross-adapter contract listed below.

The compute adapters share a deliberately small data-plane surface. The
authoritative signatures, legacy mappings, identity rules, adapter matrix,
append ordering, and failure/cleanup boundaries are in
[the global-pool design, sections 8.5–8.6](../../DESIGN.md); this table is only
the benchmark-facing summary:

| common module/API | responsibility | compute policy kept outside |
|---|---|---|
| `page_allocation.py`: `PageAllocationIntent`, `PageSlotAssignment`, `plan_contiguous_pages` | ordered immutable reads, optional COW source, independent private pages, exact slot binding | token seams, CFG branches, and which pages are reusable |
| `history_schema.py`: `PersistedHistorySchema` | RequestCache writers use the canonical `inputs ∪ (outputs - server_outputs)` selection and dtype/shape/default completion; Diffusion uses `from_specs` for its local storage declaration and field-map validation | model field meaning and cross-actor schema compatibility |
| `history_snapshot.py`: `HistoryPrefixMatch`, `HistorySessionPlan`, `HistorySnapshot` | typed provider coverage, storage-relative offsets, exact field/row validation and post-read plan recheck | model field mapping and content-hash derivation |
| `upload_presence.py`: `UploadPresenceRegistry` | MM/SlotsManager typed per-page single-flight for an existing page's L2/L3/remote upload | transfer admission, priority donation, deadline, and rollback; it does not coalesce cold engine compute |
| `capacity_admission.py`: `KeyedPageAdmission`, `PageAdmissionLease` | LLM/LongCat process-local keyed FIFO shared/private/COW permit accounting, move/release, oversize exclusivity, poison; it does not own MM slots | per-request demand construction; Diffusion currently uses an aggregate hard-cap instead |
| `MemoryManagerClient` facade | strict allocation/readiness/history match+metadata+range read; LLM/Diffusion use `allocate_pages`, history consumers use explicit `get_global_params` ranges, and Preprocess does not allocate KV slots | LLM/Diffusion/Preprocess model semantics |
| `append_to_global_parameters` | unchanged history mutation signature/wire; callers complete the schema first, and success follows metadata ACK before notify | KV+history cross-object ordering and poison policy |

The LLM compute-side `PageFillRegistry` has been removed. Cold duplicate
requests independently reserve private capacity and may repeat forward work so
they can enter the same SGLang dynamic batch. Concurrent publication of an
identical immutable page converges through the MM's locked canonical
`page_id -> slot` mapping; a later private slot remains unbound and is recycled
with its request. This is separate from `UploadPresenceRegistry`, which remains
responsible for deduplicating physical upload of pages that already exist.

`HistorySessionPlan.storage_page_ids` are mutable history-storage locators.
They must first be used to read history rows; they must never be passed to the
KV matcher as immutable content page IDs. LLM and Diffusion derive those
content IDs from the returned rows in their own adapters.

The harness enables watermark offload with strict provider metadata, but does
not require an alternate provider. Both prefill and decode run a complete
model and retain the prompt/history needed to recompute an idle evicted page,
so forcing two L1 copies would waste capacity. Active-session and provider-lock
protection still applies, and the strict post-copy gate must remove this
endpoint from Redis before its L1 slot is reused. Set
`OMNI_FLOW_WATERMARK_ENABLED=false` only to reproduce the historical
real6-real10 baseline.

Remote-copy queue items remain logical page requests. Physical destination
slots are resolved only when the operation is admitted, so queued work does
not pin GPU slots early. Both mismatch paths use the fixed 256 MiB per-device
staging arena in `resource_pd.yaml`, split into 4 MiB chunks.

All blocking multi-page upload owners are split into fixed-staging waves
derived from the complete physical L1 page footprint and arena chunk count;
this is enforced in the common upload admission path, not only by the preload
dispatcher. Each physical wave has an independent future/journal, while the
original request still crosses one final all-page residency/schema barrier.
Large preload notifications are additionally split before admission so a
failed wave cannot suppress later pages and concurrent demand can join at each
boundary. A wave releases its permutation leases before the next lane task
executes. Within one descriptor
batch, only the first staging reservation may wait for unrelated work; after
the batch owns a lease, later reservations are try-once to prevent an
`N * remote_staging_timeout_s` self-wait. The blocking
`wait_kv_pages_ready` RPC likewise gives IPC the requested server timeout plus
a fixed 1-second transport grace, rather than truncating the default
10-second server wait at the generic 5-second client deadline.

Placement follows semantic atom coverage, not TP numbers. DeepSeek-V2-Lite's
TP1 -> TP2 target shards are complete MLA semantic replicas
(`source_max_atoms == target_max_atoms == 1`), so the measured production path
sends one copy and fans out at the receiver. Forcing sender-side expansion
would approximately double wire bytes.

## Files

- `graph_pd_simple.py`: canonical KV-only DeepSeek prefill/decode graph used
  by both same-host and cross-host PD, including separate `prefill_len` and
  `kv_prefix_len` boundaries.
- `config_pd.yaml`: TP values selected by topology and timeline enabled
  through environment variables.
- `resource_pd.yaml`: host labels, distinct NIC/GID settings, fixed
  staging buffers, the three 2 ms scheduling windows, and strict metadata on
  both resource groups.
- `run_pd.sh`: preflight/start/status/benchmark/analyze/stop orchestration.
- `pd_preflight.py`, `pd_mr_probe.py`: static/runtime gates plus the isolated,
  production-shaped full-footprint Mooncake registration probe.
- [`omni_flow/ci/pd`](../../ci/pd/README.md): shared readiness, native ownership
  drain, physical placement and sealed layout evidence. The example supplies
  its role names, topology, model inputs and numerical/quality workloads.
- `pd_ipc_path_guard.py`: startup-time validation of the exact derived Memory
  Manager AF_UNIX socket paths.
- `benchmark_pd.py`: concurrent NDJSON client with lazy request claiming.
- `analyze_pd_logs.py`: fatal-pattern and transfer-evidence gate.
- `pd_owned_processes.py`, `pd_ray_owned_cleanup.py`: run-scoped cleanup helpers.
- `pd.env.example`: exact environment template.
- [PD_RESULTS.md](PD_RESULTS.md): consolidated 2026-08-16 / 2026-08-17 strict-mode
  two-node P1D2/P2D1 qualification history, cold/warm metrics, safety gates, and
  watermark evidence boundaries.

## Preflight

From the repository root:

```bash
source omni_flow/examples/deepseek_v2_llm_only/pd.env.example
bash omni_flow/examples/deepseek_v2_llm_only/run_pd.sh preflight p1d2
bash omni_flow/examples/deepseek_v2_llm_only/run_pd.sh preflight p2d1
bash omni_flow/examples/deepseek_v2_llm_only/run_pd.sh preflight p1d1
```

The static part of preflight is read-only. It checks the exact SSH account,
exact distributed-runtime package versions through the
Python overlay (with supported redis-py client releases allowed to differ), free GPUs,
host-local NIC names, checkpoint readability on both hosts, isolated Redis
reachability, entry/Ray ports, and both strict metadata blocks. When reusing
the labelled Ray cluster, preflight then performs a temporary MR allocation
gate before any Memory Manager is allowed to start.

The MR gate is intentionally stronger than the standalone 64 MiB bytearray
smoke test. On **each** actual Ray role node it starts a scoped child process
with the production preload/NIC/GID environment, constructs a 4 GiB CPU
`TmpBufferMemoryPool` as 64 independent 64 MiB `/dev/shm` mappings, and
registers all 64 mappings through Mooncake. Passing only the first mapping is
not sufficient. Defaults are explicit and configurable for diagnosis:

```bash
export OMNI_FLOW_PD_MR_PROBE_CAPACITY_GIB=4
export OMNI_FLOW_PD_MR_PROBE_CHUNK_MIB=64
export OMNI_FLOW_PD_MR_PROBE_SHM_MARGIN_MIB=512
export OMNI_FLOW_PD_MR_PROBE_TIMEOUT_S=60
```

The configured capacity and chunk size must still exactly match both Memory
Manager blocks in `resource_pd.yaml`; changing only the probe is a
preflight failure. Before allocation, every node must have at least 4 GiB plus
512 MiB free in `/dev/shm`. Preflight refuses to run when any `mm_actor_*` or
local `python -m omni_flow.data_flow.memory_manager` process is present. This
prevents a probe pool from competing with a live service pool.

Each child uses a unique direct child of `/dev/shm`. Normal, registration-error,
native-crash, and 60-second timeout paths all wait for process exit, release
the engine, clean the pool, and perform a parent-side residual-directory
cleanup. `full_footprint_mr_probe` passes only when both roles register all
4 GiB and both cleanup layers report no residual. Run it after the previous
application MM has stopped and before launching the next one. With an external
Ray cluster, `run_pd.sh start` performs the gate before service launch. When the
harness creates Ray, the initial static preflight cannot run work on a decode
node that has not joined yet; `start` therefore repeats the full-footprint
probe on the actual labelled prefill/decode nodes after both Ray daemons join
and before either Memory Manager starts. A preflight invoked while another PD
application is active must fail.

The two runtime probes require all of the following:

- a child process on each actual Ray node imports `mooncake.engine` with the
  same native preload contract used by Memory Manager;
- those child processes receive `MC_GID_INDEX=7/11` respectively;
- both Rust ZMQ flags are `0`;
- the overlay is present in worker `sys.path`.
- full registration succeeds on `mlx5_5/GID7` and `mlx5_1/GID11` respectively;
- each result reports 64 registered chunks and exactly 4 GiB;
- the requested 512 MiB `/dev/shm` reserve and zero-residual cleanup hold.

Do not bypass this native-runtime probe. On 2026-08-16, run
`deepseek-p1d2-real3` passed metadata/package checks but the remote Memory
Manager failed immediately because `/lib64/libstdc++.so.6` lacked
`GLIBCXX_3.4.29`. The Ray worker must inherit a compatible libstdc++, currently
provided by:

```bash
export LD_PRELOAD=/usr/local/cuda-12.8/nsight-compute-2025.1.0/host/linux-desktop-glibc_2_11_3-x64/libstdc++.so.6
```

`run_pd.sh` exports this path through the dedicated
`OMNI_FLOW_MM_NATIVE_LIBSTDCXX_PRELOAD` variable. The launcher injects it only
into each Memory Manager subprocess, and `disaggregation_gid_index` sets the
node-specific GID immediately before TransferEngine construction. The parent
Ray workers do not need a global GID or global preload; preflight mirrors the
same scoped child-process environment to avoid a false result.

On 2026-08-16, `deepseek-p1d2-real4` reached the remote Mooncake engine but its
first 1 GiB production mmap failed `ibv_reg_mr` with `EFAULT` (`ret=-202`).
`deepseek-p1d2-real5` subsequently registered all 64 × 64 MiB chunks on both
hosts. Therefore 64 MiB is the only verified MR size for this host pair; do
not infer that 128 or 256 MiB is safe without a separate discovery run.
The integrated gate was then run against the idle labelled cluster: prefill
completed the full footprint in 4.787 s and decode in 4.712 s, both returned
64/64 chunks and restored exactly their pre-probe free-shm value.

Capacity and MR-size safety are separate. `global_params_cpu_radio: 2` can
allocate lower-tier PagedMemory in addition to `cpu_capacity_gb`; DeepSeek's
current 49,152-token configuration is about 2.85 GiB for the 27-layer CPU L2.
Ray object-store growth also consumes `/dev/shm`. The 512 MiB probe reserve is
only a startup floor, so record and monitor actual free space during stress.
For harness-owned Ray, set the same explicit object-store limit on both hosts:

```bash
export OMNI_FLOW_PD_OBJECT_STORE_MEMORY_BYTES=2147483648
```

If tmp + L2 + plasma still exceeds the safe budget, reduce the object-store
limit or the tmp pool and revalidate concurrency; do not rely on sparse
allocation or on Ray's automatically selected plasma size.

## Raw RDMA gate

The standalone pair CLI is executable again (pytest skips it only when it is
imported as a test module). Run CPU first, then CUDA. Start the server locally:

```bash
MC_GID_INDEX=7 python -m omni_flow.data_flow.test_transfer_engine_pair server \
  --bind-host 10.245.0.216 --ctrl-port 18888 \
  --ib-device mlx5_5 --device cpu --buffer-mb 64
```

While it waits, run the client remotely:

```bash
ssh hadoop-friday-llm@33.29.17.149 \
  'cd /mnt/dolphinfs/ssd_pool/docker/user/hadoop-hldy-nlp/IA/xiaobin14/omni-flow3 && \
   MC_GID_INDEX=11 python3 -m omni_flow.data_flow.test_transfer_engine_pair client \
     --bind-host 33.29.16.119 --server-host 10.245.0.216 \
     --ctrl-port 18888 --ib-device mlx5_1 --device cpu --buffer-mb 64'
```

Repeat both commands with `--device cuda`. Exit `0` plus the magic-buffer
verification is required. This environment has completed both CPU and GPU
magic checks; a later service failure must therefore be separated from raw
fabric/GPUDirect reachability.

## Real service and workload

Only one harness-owned application run is active at a time:

```bash
# P1D1: prefill TP1 -> decode TP1
bash omni_flow/examples/deepseek_v2_llm_only/run_pd.sh \
  start p1d1 deepseek-p1d1-real

bash omni_flow/examples/deepseek_v2_llm_only/run_pd.sh stop

# P1D2: prefill TP1 -> two decode TP1 replicas
bash omni_flow/examples/deepseek_v2_llm_only/run_pd.sh \
  start p1d2 deepseek-p1d2-real

bash omni_flow/examples/deepseek_v2_llm_only/run_pd.sh status

# Defaults: 65 requests, concurrency 8, one correctness request in the middle.
# Cold/feature runs require remote-copy plus TP-placement evidence by default.
OMNI_FLOW_PD_REQUIRE_REMOTE_COPY_EVIDENCE=1 \
bash omni_flow/examples/deepseek_v2_llm_only/run_pd.sh benchmark

# Optional immediate replay on the same service: cache/terminal stability only.
OMNI_FLOW_PD_REQUIRE_REMOTE_COPY_EVIDENCE=0 \
bash omni_flow/examples/deepseek_v2_llm_only/run_pd.sh benchmark

bash omni_flow/examples/deepseek_v2_llm_only/run_pd.sh stop

# P2D1: two prefill TP1 replicas -> decode TP1, only after the first run stopped.
bash omni_flow/examples/deepseek_v2_llm_only/run_pd.sh \
  start p2d1 deepseek-p2d1-real
OMNI_FLOW_PD_REQUIRE_REMOTE_COPY_EVIDENCE=1 \
bash omni_flow/examples/deepseek_v2_llm_only/run_pd.sh benchmark
OMNI_FLOW_PD_REQUIRE_REMOTE_COPY_EVIDENCE=0 \
bash omni_flow/examples/deepseek_v2_llm_only/run_pd.sh benchmark
bash omni_flow/examples/deepseek_v2_llm_only/run_pd.sh stop
```

Before creating `runs/<run-id>`, probing MR, or starting any run-owned service,
Ray, or Memory Manager process, `start` derives both Memory Manager socket names
exactly as the launcher and ZMQ server do and rejects any pathname above
Linux's 107-byte AF_UNIX limit. The check uses the widest 32-bit decimal UID
component, matching the current 10-digit local and remote account UIDs. It
reports every offending full path and asks for a shorter run ID; it never
truncates or hashes the resource-group namespace. Consequently `hkv1a` and
`hkv2a` remain valid (78/77 bytes for prefill/decode), while
`align-history-kv-final-p1d2-20260817` fails before any run-owned tmp chunk can
be created (109/108 bytes).

The final unified history/KV snapshot was accepted with immutable run IDs
`hkv1a` and `hkv2a`. Both services used strict metadata and explicitly enabled
safe-only watermark on both Memory Managers. The frozen workload summaries
from `benchmark_{cold,warm}.json` and `analysis_{cold,warm}.json` are:

| artifact / topology / window | result | RPS | TTFT p50/p95 (ms) | TPOT p50/p95 (ms) | E2E p50/p95 (ms) | fresh-window analyzer rows |
|---|---:|---:|---:|---:|---:|---|
| `hkv1a` / P1D2 / cold | 65/65, `real_correct=true` | 4.810961 | 432.054356 / 1763.020241 | 11.002938 / 45.546433 | 1167.618282 / 4665.391055 | remote 148, receiver 148 |
| `hkv1a` / P1D2 / warm | 65/65, `real_correct=true` | 6.954431 | 382.849872 / 671.512796 | 10.648411 / 11.812385 | 1093.726456 / 1411.926286 | remote 0, expected resident hit |
| `hkv2a` / P2D1 / cold | 65/65, `real_correct=true` | 4.704337 | 421.495505 / 1596.365973 | 13.516558 / 34.905514 | 1332.946435 / 3831.212845 | remote 134, receiver 134 |
| `hkv2a` / P2D1 / warm | 65/65, `real_correct=true` | 5.900850 | 426.917985 / 557.511714 | 12.709440 / 14.789835 | 1286.190353 / 1388.029754 | remote 0, expected resident hit |

The cold analyzers required and passed remote-copy plus receiver-placement
gates. The warm analyzers used
`OMNI_FLOW_PD_REQUIRE_REMOTE_COPY_EVIDENCE=0`; their zero transfer count is
window-scoped cache evidence, not a missing cold-path test. Across all four
analyses, `fatal_count=0`, including zero staging quarantine, transfer,
subscription, strict-ACK, offload-timeout, and unknown-completion matches.
The cold values 148/134 are structured requester/provider evidence rows, not
physical-copy counts: they represent 74/67 unique logical batches.

Watermark was enabled, but `watermark_offload.count=0` in every window. The
analyzer's broader offload-pattern counts (842/650/796/650) are activity
matches, not victim or withdraw counts. These runs therefore do not prove a
real watermark victim, lower-tier copy, fence, or strict withdraw ACK. See the
result record for the exact performance values and this evidence boundary.

Run IDs are immutable: `start` refuses an existing artifact directory instead
of overwriting prior evidence. The prefill and decode SSH accounts have
different numeric UIDs on the shared NFS, so `start` grants mode `0777` only to
the freshly created `runs/<run-id>/logs/roles` subtree (including its
`prefill`/`decode` children). This lets remote Role and Memory Manager actors
create their own logs while leaving configs, results, parent directories, and
all earlier runs at their normal permissions.

`start` does not accept a listening Entry port as proof that the deployment is
ready. Entry starts its public HTTP server in the actor constructor, while the
launcher may still be waiting for a compute actor. The start command returns
success only after all of the following hold in the same run:

- the service log reports one ready actor for both `llm` and `llm_prefill`,
  followed by `Launch complete` and `Omni-flow is running!`;
- Entry's HTTP `/health` response is healthy;
- Redis discovery exposes exactly one live, routable instance of each compute
  role, and a direct ZMQ `/_role_status_` call confirms its role, instance,
  boot ID, protocol capability, and `status=ready`;
- no Ray `Exception raised in creation task`, `ActorDiedError`, or
  `RayActorError` occurs during startup.

A definitive actor-creation error stops startup immediately. Every probe
writes its latest evidence to `runs/<run-id>/service_readiness.json`, including
pending endpoints or the first fatal log line. This prevents the early Entry
health observed in `deepseek-p1d2-real5` from admitting benchmark traffic after
the decode actor had already died.

One ready sample is necessary but is not a liveness proof. After role-level
readiness, `start` runs a 90-second stability window by default
(`OMNI_FLOW_PD_STABILITY_WINDOW_S`, sampled every
`OMNI_FLOW_PD_STABILITY_INTERVAL_S=10`). It rechecks service and direct role
readiness, plus both run-owned Ray process sets when the harness created the
cluster, and archives `service_stability.json` / `service_stability.log`.
Every `benchmark` invocation then performs a fresh readiness check and writes
`benchmark_readiness.json` before admitting its first request.

Useful workload overrides:

```bash
OMNI_FLOW_PD_REQUESTS=257 \
OMNI_FLOW_PD_CONCURRENCY=16 \
OMNI_FLOW_PD_SYNTHETIC_REPETITIONS=256 \
OMNI_FLOW_PD_MAX_NEW_TOKENS=128 \
bash omni_flow/examples/deepseek_v2_llm_only/run_pd.sh benchmark
```

Synthetic requests share a long prefix but execute through the real model and
Memory Manager; they are not Python `tensor.tolist()` copies masquerading as
transport throughput. Exactly one request in the middle asks a real semantic
question (China's capital) and must contain `北京`. Workers claim work lazily.
The first HTTP, NDJSON, backend, timeout, or correctness error closes dispatch;
the benchmark also tails only the bytes appended to `logs/service.log` after
workload admission. A real `[ERROR]` log level, Memory Manager handle error,
control-flow request failure, or Ray actor death closes dispatch immediately.
An INFO record whose message happens to begin with `ERROR` is not a failure
level and does not trip this gate.

Already in-flight requests get a bounded drain window (10 seconds by default),
after which completed results and the still-running request indexes are
snapshotted and log collection/analysis proceeds. Override the controls with
`OMNI_FLOW_PD_FAILURE_DRAIN_GRACE_S` and
`OMNI_FLOW_PD_SERVICE_LOG_POLL_INTERVAL_S`. The final `benchmark.json` always
contains the snapshot; `benchmark_failure.json` is atomically written at the
first stop signal so diagnostics survive a wedged stream or a subsequent hard
interrupt.

## Strict metadata and success gates

Both memory managers explicitly set `offload_metadata_strict: true`. Physical
copy completion is not treated as a successful offload until ordered provider
metadata reconciliation completes. Timeout/failure paths must retract stale
L1 provider metadata and may not let a recycled slot remain discoverable.

`benchmark` starts and stops a timeline profile around the request window. Its
JSON contains TTFT, E2E, TPOT, approximate output-token throughput, all request
results, the first failure, and the real correctness result. Log analysis then
requires:

- no traceback, backend/MM/transfer/subscription/strict-ACK/slot-page failure;
- exactly two strict metadata blocks;
- observed remote-copy activity;
- observed sender transform or receiver permutation for TP mismatch.

The remote-copy/permutation requirements are enabled by default through
`OMNI_FLOW_PD_REQUIRE_REMOTE_COPY_EVIDENCE=1`. Set it to `0` only for an
immediate warm replay after that same service has already passed a feature
run. Warm long-prefix pages can be fully resident, so a legitimate replay may
have zero new remote copies; disabling this one evidence gate does not disable
fatal-log, request-correctness, or strict-configuration checks. Never use the
override for a cold, standalone, or first-pass acceptance run.

The analyzer captures the `service.log` byte offset before each workload and
only counts successful structured transfer records in that window. Placement
is counted from the selected side or a positive phase duration, not merely
from the presence of zero-valued sender/receiver fields. The permutation gate
intentionally fails if production has no success-side
logging. That result means observability is insufficient, not proof that a
permutation failed; add a bounded success event before using latency numbers
as a correctness claim.

For bottleneck attribution, compare the following phases rather than only E2E:

1. request admission and decode KV-ready wait;
2. page publish/flush and subscription snapshot/notification;
3. remote-copy queue wait and staging admission;
4. sender transform, RDMA completion, and receiver permutation;
5. strict metadata reconciliation/Redis ACK;
6. SGLang prefill TTFT and decode TPOT.

The harness enables `OMNI_FLOW_TRANSFER_DIAGNOSTICS=1` by default and forwards
it explicitly to both role actors and the otherwise isolated Memory Manager
actors/subprocesses. Search the collected role/service logs for
`[TRANSFER-DIAG]`; each bounded JSON event reports the operation, side,
batch/page/byte shape, placement, status, and available planner/admission/
prepare/RDMA/permute/fence/strict-ACK/total stage timings. Set the variable to
`0` only for a deliberate observability-off control run. `run_pd.sh` also adds
this prefix to Ray's deduplication allow-list; otherwise Ray may replace
hundreds of distinct batch JSON records with one `repeated Nx` line and make
percentile analysis invalid.

Likely regressions are synchronous per-page MM/Redis calls, a single transfer
lane, TP reshard CUDA synchronization, staging scarcity, or strict ACK
serialization. The strict test does not weaken correctness to improve latency;
optimizations should batch/deduplicate reconciliation and keep ACK off the
token callback's critical path while retaining the terminal barrier.

Artifacts are written beneath `runs/<run-id>/`: preflight JSON, frozen graph /
resource/config templates, service and Ray logs, benchmark JSON, the optional
first-failure checkpoint, timeline response, analysis JSON, and final state.
Runtime preflight writes its evidence to a host-local temporary file first and
then retries the small copy into the run directory. A shared-filesystem write
failure is still a failed preflight, but it cannot corrupt or hide a successful
native cleanup result while the 4 GiB probe is being released.
`analyze` can be rerun independently:

```bash
bash omni_flow/examples/deepseek_v2_llm_only/run_pd.sh analyze
```

## Ownership and cleanup safety

With the production default `OMNI_FLOW_PD_USE_EXISTING_RAY=1`, the harness
never terminates Ray. Stop first validates the service PID/PGID marker, asks
only the two unique resource groups to shut down, and removes only their exact
actors/placement groups. It does not use process-name-wide termination or
clear shared Redis. If the harness itself creates Ray, it records the PIDs
whose command lines contain its unique temp-directory marker and signals only
that recorded, revalidated set.

When an existing cluster means there are no run-owned remote Ray PIDs, stop
does not send an empty `--expected-pids` value through SSH. It writes an
explicit `skipped: no run-owned Ray processes` JSON cleanup artifact. This
keeps a no-op distinguishable from both a successful termination and an
argparse/reporting failure.

For harness-owned clusters, both Ray start commands run in independent
`setsid` sessions, so their lifetime does not depend on the caller shell that
ran `start`. Actor/placement-group cleanup is bounded by a 15-second timeout;
if GCS is unavailable, stop records the timeout and proceeds to the recorded,
marker-validated PID cleanup instead of hanging in Ray connection retries.
The short hashed `/tmp/ofpd_<12>_{p,d}` markers also keep Ray's AF_UNIX socket
paths below the Linux 107-byte limit.

Static coverage:

```bash
python3 -m pytest -q \
  omni_flow/examples/deepseek_v2_llm_only/test_pd_runtime.py
```

Current result: `46 passed`.

The common-interface and adapter contract paths are:

```text
omni_flow/data_flow/global_params_memory_pool/test_page_allocation.py
omni_flow/data_flow/global_params_memory_pool/test_history_schema.py
omni_flow/data_flow/global_params_memory_pool/test_history_snapshot.py
omni_flow/data_flow/global_params_memory_pool/test_capacity_admission.py
omni_flow/data_flow/global_params_memory_pool/test_history_adapter_contract.py
omni_flow/data_flow/test_memory_manager.py
omni_flow/compute_flow/preprocess/test_join_mode.py
omni_flow/compute_flow/llm/backends/tests/sglang_backend_test.py
omni_flow/compute_flow/llm/backends/tests/test_kv_bookkeeper_residual_batch.py
omni_flow/compute_flow/llm/backends/tests/test_sglang_generate_concurrency.py
omni_flow/compute_flow/llm/backends/tests/test_sglang_prefix_admission.py
omni_flow/compute_flow/diffusion/sglang_backend_test.py
omni_flow/examples/longcat_next/tests/test_cfg_sibling_lifecycle.py
```

`test_sglang_generate_concurrency.py` asserts that aligned cold duplicates
enter the engine concurrently; it does not test a compute-side flight.

`test_history_adapter_contract.py` places a stateful fake below the real
`MemoryManagerClient` facade: Preprocess truncates/appends one session, LLM
reads that snapshot and derives KV content IDs, and Diffusion reads the same
history while allocating a read-only prefix plus independent private branch
scratch. The fake fails immediately if an opaque history storage ID reaches
KV allocation.
