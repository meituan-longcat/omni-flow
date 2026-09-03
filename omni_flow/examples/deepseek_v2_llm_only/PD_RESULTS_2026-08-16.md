# 2026-08-16 two-node PD strict-mode results

This record freezes the historical evidence from `deepseek-p1d2-real6`
through `deepseek-p1d2-real10` and the later post-refactor qualifications
`perf-v3-p1d2-after8`, `perf-v3-p2d1-after1`, and
`perf-v3-p2d1-after3`, then the final common-interface reruns
`refactor-common-p1d2-20260816-a` and
`refactor-common-p2d1-20260816-a`. It intentionally preserves failed attempts
as well as their fixed-code reruns. The evidence boundary is:

> **Superseded design note (2026-08-17):** every compute prefix-flight,
> owner/follower, and `page_materialization.py` reference below describes the
> frozen implementation used by these historical runs. The current LLM backend
> removed `PageFillRegistry` after it serialized the DeepSeek C16 workload;
> cold duplicates now use independent private admission and converge through
> MM canonical publish, while MM `UploadPresenceRegistry` still deduplicates
> physical L2/L3/remote uploads. The historical measurements and wording below
> are intentionally preserved unchanged.

| run | topology | result | meaning |
|---|---:|---|---|
| `deepseek-p1d2-real6` | prefill TP1 -> decode TP2 | **FAIL / diagnosis** | exposed a free-slot waiter bug and a recursive cancellation path |
| `deepseek-p1d2-real7` | prefill TP1 -> decode TP2 | **PASS (historical)** | 65/65 requests, semantic probe, strict metadata, and remote copy passed; its old placement counters are not used for final acceptance |
| `deepseek-p2d1-real8` cold workload | prefill TP2 -> decode TP1 | **PASS (cold only)** | 65/65 requests and receiver-permutation evidence passed |
| `deepseek-p2d1-real8` immediate warm replay | prefill TP2 -> decode TP1 | **FAIL** | fail-fast stopped on a concurrent SGLang terminal-barrier assertion after 11 successes and one failed stream |
| `deepseek-p2d1-real9` | prefill TP2 -> decode TP1 | **PASS** | semantic request plus pass1 65/65 and immediate warm 65/65; terminal-barrier fix validated |
| `deepseek-p1d2-real10` | prefill TP1 -> decode TP2 | **PASS** | semantic request plus pass1 65/65 and immediate warm 65/65; replica-aware receiver fan-out validated |
| `perf-v3-p1d2-after8` | prefill TP1 -> decode TP2 | **PASS / qualification** | current batch-publish/single-flight/admission/cache code passed 65/65 with strict metadata and safe watermark enabled |
| `perf-v3-p2d1-after1` | prefill TP2 -> decode TP1 | **FAIL / diagnosis** | a 107-page preload exposed whole-batch fixed-staging self-wait and a separate 5-second IPC timeout truncation |
| `perf-v3-p2d1-after3` | prefill TP2 -> decode TP1 | **PASS / post-refactor qualification** | capacity-derived preload waves and aligned IPC deadline passed correctness, cold, warm, and 65-request stress with strict metadata and safe watermark enabled |
| `refactor-common-p1d2-20260816-a` | prefill TP1 -> decode TP2 | **PASS / final common-interface qualification** | fresh service; cold 65/65 plus immediate warm 65/65, both semantically correct; strict metadata and safe watermark enabled; cold remote/fan-out gate passed |
| `refactor-common-p2d1-20260816-a` | prefill TP2 -> decode TP1 | **PASS / final common-interface qualification** | fresh service; cold 65/65 plus immediate warm 65/65, both semantically correct; strict metadata and safe watermark enabled; cold remote/gather gate passed |

Therefore both TP1 -> TP2 and TP2 -> TP1 are accepted in strict mode. real8's
failure remains part of the causal history; real9 is its fixed-code acceptance
rerun. real10 repeats the opposite direction on the same final code instead
of relying only on the earlier real7 pass. after8 and after3 exercise the later
publish/single-flight/capacity/cache implementation. Their workload order and
cache temperature differ from the historical runs, so they are qualification
evidence rather than an apples-to-apples topology or before/after benchmark.
The two `refactor-common-*` runs are the acceptance evidence for the final
small page-allocation/history facade and the LLM adapter that consumes it.

## Scope and evidence boundary

The requests use 64 synthetic long-prefix prompts plus one real semantic
question at index 32. They execute the real DeepSeek-V2-Lite model, real
prefill/decode actors, real Memory Managers, and the two-host Mooncake data
path. The synthetic part describes the prompt content; it is not a Python
mock-copy benchmark.

Conversely, request throughput is not raw RDMA bandwidth. Local three-lane
unit/stress tests are not evidence of cross-host RDMA either. Cross-host
evidence in this record comes only from the real service logs that pair the
requester/provider batch ID and report `rdma_scope=sync_backend` on the
provider. The separate CPU/CUDA magic-buffer pair probe recorded in the
runbook establishes reachability and correctness, not bandwidth.

Percentiles in the client tables are copied from `benchmark*.json`. Where a
phase percentile is calculated below, it uses the same linear interpolation
as `benchmark.py`. Provider and requester rows describe the two sides of the
same remote batches, so their byte totals must not be added together.

## Fixed environment and transfer policy

| item | prefill/head | decode/worker |
|---|---|---|
| host/data IP | `10.245.0.216` | `33.29.16.119` |
| login | local | `hadoop-friday-llm@33.29.17.149` |
| GPU | 2 x H20 | 2 x H20 |
| RDMA NIC/GID | `mlx5_5` / `7` | `mlx5_1` / `11` |
| Ray label | `omni_flow.role=prefill` | `omni_flow.role=decode` |

- Ray: `10.245.0.216:6380`, version 2.55.1 on both nodes.
- Isolated metadata Redis: `10.245.0.216:17379`; shared Redis 6379 was not
  used or cleared.
- Model: `/path/to/DeepSeek-V2-Lite`.
- Runtime overlay: `/tmp/omni_pd_py_overlay_20260816_v2`.
- Native Mooncake import: version 0.3.5, scoped compatible `libstdc++.so.6`,
  Rust IPC ZMQ client/server disabled.
- L2 temporary pool: 4 GiB per Memory Manager, registered as 64 independent
  64 MiB chunks. Every real6-real10 preflight registered 64/64 chunks on both
  nodes and restored `/dev/shm` to its exact pre-probe value.
- Remote staging: fixed 256 MiB per device, 4 MiB chunks, 10 s reserve timeout.
- Fixed wave windows: offload/upload/remote-copy all 2 ms.
- Timeouts: offload 30 s, upload 60 s, remote copy 60 s, strict reconcile 10 s.
- `offload_metadata_strict: true` in both resource groups.
- Watermark offload was disabled for historical real6-real10; it was enabled
  in safe-only mode for after8/after3 and both final `refactor-common-*` runs.
  Pressure-driven active offload remained enabled in every profile.
- Transfer diagnostics enabled on role actors and Memory Manager subprocesses.

The frozen runtime-source digest changed after the real6 fixes:

| run | local/remote source digest | full-footprint MR elapsed (prefill/decode) |
|---|---|---:|
| real6 | `872042f347042eeba0c824e33284e867e30dfb10c2a00c672dcde73c8a2717a4` | 4.780 s / 4.581 s |
| real7 | `4b3ba74202b023eacf57d09d59f287ea650faf8154b4d2349c6ffe2b19a111fe` | 4.728 s / 4.607 s |
| real8 | `4b3ba74202b023eacf57d09d59f287ea650faf8154b4d2349c6ffe2b19a111fe` | 4.746 s / 4.610 s |
| real9 | `4b3ba74202b023eacf57d09d59f287ea650faf8154b4d2349c6ffe2b19a111fe` | 4.807 s / 4.723 s |
| real10 | `4b3ba74202b023eacf57d09d59f287ea650faf8154b4d2349c6ffe2b19a111fe` | 5.301 s / 4.662 s |
| `refactor-common-p1d2-20260816-a` | `848e6988c1b6d3d397d314d8a7d957fbbe7667b0865803bc2cc69b32b5673d40` | 4.754 s / 4.659 s |
| `refactor-common-p2d1-20260816-a` | `848e6988c1b6d3d397d314d8a7d957fbbe7667b0865803bc2cc69b32b5673d40` | 4.737 s / 4.636 s |

The local and remote content digests matched in every row. They are the
authoritative runtime identity because the working tree contained uncommitted
changes and the remote Git identity probe could not safely resolve a commit.

## Reproduction commands

Run from the repository root. These commands spell out every workload value
present in the frozen JSON rather than relying on benchmark defaults. On the
current harness, correctness/pass1 explicitly keeps the default feature gate
(`OMNI_FLOW_PD_REQUIRE_REMOTE_COPY_EVIDENCE=1`). An immediate warm replay is
expected to hit already-resident pages, so it sets that variable to `0` and is
judged on request correctness, fatal-free execution, strict configuration,
and terminal stability. The warm setting is valid only after the same service
has passed a feature-gated workload; it must not be used for a cold or
standalone acceptance run.

```bash
source omni_flow/examples/deepseek_v2_llm_only/pd.env.example
export OMNI_FLOW_TRANSFER_DIAGNOSTICS=1
export OMNI_FLOW_WATERMARK_ENABLED=false
```

TP1 -> TP2 (`deepseek-p1d2-real7`):

```bash
bash omni_flow/examples/deepseek_v2_llm_only/run_pd.sh \
  start p1d2 deepseek-p1d2-real7

OMNI_FLOW_PD_REQUESTS=1 \
OMNI_FLOW_PD_CONCURRENCY=1 \
OMNI_FLOW_PD_SYNTHETIC_REPETITIONS=8 \
OMNI_FLOW_PD_MAX_NEW_TOKENS=16 \
OMNI_FLOW_PD_REQUEST_TIMEOUT_S=120 \
OMNI_FLOW_PD_REQUIRE_REMOTE_COPY_EVIDENCE=1 \
bash omni_flow/examples/deepseek_v2_llm_only/run_pd.sh benchmark

cp omni_flow/examples/deepseek_v2_llm_only/runs/deepseek-p1d2-real7/benchmark.json \
  omni_flow/examples/deepseek_v2_llm_only/runs/deepseek-p1d2-real7/correctness.json

OMNI_FLOW_PD_REQUESTS=65 \
OMNI_FLOW_PD_CONCURRENCY=8 \
OMNI_FLOW_PD_SYNTHETIC_REPETITIONS=128 \
OMNI_FLOW_PD_MAX_NEW_TOKENS=64 \
OMNI_FLOW_PD_REQUEST_TIMEOUT_S=180 \
OMNI_FLOW_PD_REQUIRE_REMOTE_COPY_EVIDENCE=1 \
bash omni_flow/examples/deepseek_v2_llm_only/run_pd.sh benchmark

bash omni_flow/examples/deepseek_v2_llm_only/run_pd.sh stop
```

TP2 -> TP1 (`deepseek-p2d1-real8`), including the immediate replay that found
the terminal-barrier race:

```bash
bash omni_flow/examples/deepseek_v2_llm_only/run_pd.sh \
  start p2d1 deepseek-p2d1-real8

OMNI_FLOW_PD_REQUESTS=1 \
OMNI_FLOW_PD_CONCURRENCY=1 \
OMNI_FLOW_PD_SYNTHETIC_REPETITIONS=8 \
OMNI_FLOW_PD_MAX_NEW_TOKENS=16 \
OMNI_FLOW_PD_REQUEST_TIMEOUT_S=120 \
OMNI_FLOW_PD_REQUIRE_REMOTE_COPY_EVIDENCE=1 \
bash omni_flow/examples/deepseek_v2_llm_only/run_pd.sh benchmark

cp omni_flow/examples/deepseek_v2_llm_only/runs/deepseek-p2d1-real8/benchmark.json \
  omni_flow/examples/deepseek_v2_llm_only/runs/deepseek-p2d1-real8/correctness.json

OMNI_FLOW_PD_REQUESTS=65 \
OMNI_FLOW_PD_CONCURRENCY=8 \
OMNI_FLOW_PD_SYNTHETIC_REPETITIONS=128 \
OMNI_FLOW_PD_MAX_NEW_TOKENS=64 \
OMNI_FLOW_PD_REQUEST_TIMEOUT_S=180 \
OMNI_FLOW_PD_REQUIRE_REMOTE_COPY_EVIDENCE=1 \
bash omni_flow/examples/deepseek_v2_llm_only/run_pd.sh benchmark

cp omni_flow/examples/deepseek_v2_llm_only/runs/deepseek-p2d1-real8/benchmark.json \
  omni_flow/examples/deepseek_v2_llm_only/runs/deepseek-p2d1-real8/benchmark_cold.json
cp omni_flow/examples/deepseek_v2_llm_only/runs/deepseek-p2d1-real8/analysis.json \
  omni_flow/examples/deepseek_v2_llm_only/runs/deepseek-p2d1-real8/analysis_cold.json

set +e
OMNI_FLOW_PD_REQUESTS=65 \
OMNI_FLOW_PD_CONCURRENCY=8 \
OMNI_FLOW_PD_SYNTHETIC_REPETITIONS=128 \
OMNI_FLOW_PD_MAX_NEW_TOKENS=64 \
OMNI_FLOW_PD_REQUEST_TIMEOUT_S=180 \
OMNI_FLOW_PD_REQUIRE_REMOTE_COPY_EVIDENCE=0 \
bash omni_flow/examples/deepseek_v2_llm_only/run_pd.sh benchmark
warm_rc=$?
set -e

cp omni_flow/examples/deepseek_v2_llm_only/runs/deepseek-p2d1-real8/benchmark.json \
  omni_flow/examples/deepseek_v2_llm_only/runs/deepseek-p2d1-real8/benchmark_warm.json
cp omni_flow/examples/deepseek_v2_llm_only/runs/deepseek-p2d1-real8/analysis.json \
  omni_flow/examples/deepseek_v2_llm_only/runs/deepseek-p2d1-real8/analysis_warm.json
test "${warm_rc}" -ne 0

bash omni_flow/examples/deepseek_v2_llm_only/run_pd.sh stop
```

The final-code real9/real10 sequence is below. The frozen runs predate the
windowed analyzer switch, but these are the equivalent replay commands with
the exact client workload knobs plus the corrected per-workload evidence
policy. Use new immutable run IDs when replaying them.

TP2 -> TP1 (`deepseek-p2d1-real9` workload):

```bash
bash omni_flow/examples/deepseek_v2_llm_only/run_pd.sh \
  start p2d1 deepseek-p2d1-real9-replay

OMNI_FLOW_PD_REQUESTS=1 \
OMNI_FLOW_PD_CONCURRENCY=1 \
OMNI_FLOW_PD_SYNTHETIC_REPETITIONS=1 \
OMNI_FLOW_PD_MAX_NEW_TOKENS=16 \
OMNI_FLOW_PD_REQUEST_TIMEOUT_S=300 \
OMNI_FLOW_PD_REQUIRE_REMOTE_COPY_EVIDENCE=1 \
bash omni_flow/examples/deepseek_v2_llm_only/run_pd.sh benchmark

cp omni_flow/examples/deepseek_v2_llm_only/runs/deepseek-p2d1-real9-replay/benchmark.json \
  omni_flow/examples/deepseek_v2_llm_only/runs/deepseek-p2d1-real9-replay/correctness.json
cp omni_flow/examples/deepseek_v2_llm_only/runs/deepseek-p2d1-real9-replay/analysis.json \
  omni_flow/examples/deepseek_v2_llm_only/runs/deepseek-p2d1-real9-replay/analysis_correctness.json

OMNI_FLOW_PD_REQUESTS=65 \
OMNI_FLOW_PD_CONCURRENCY=8 \
OMNI_FLOW_PD_SYNTHETIC_REPETITIONS=128 \
OMNI_FLOW_PD_MAX_NEW_TOKENS=64 \
OMNI_FLOW_PD_REQUEST_TIMEOUT_S=300 \
OMNI_FLOW_PD_REQUIRE_REMOTE_COPY_EVIDENCE=1 \
bash omni_flow/examples/deepseek_v2_llm_only/run_pd.sh benchmark

cp omni_flow/examples/deepseek_v2_llm_only/runs/deepseek-p2d1-real9-replay/benchmark.json \
  omni_flow/examples/deepseek_v2_llm_only/runs/deepseek-p2d1-real9-replay/benchmark_pass1.json
cp omni_flow/examples/deepseek_v2_llm_only/runs/deepseek-p2d1-real9-replay/analysis.json \
  omni_flow/examples/deepseek_v2_llm_only/runs/deepseek-p2d1-real9-replay/analysis_pass1.json

OMNI_FLOW_PD_REQUESTS=65 \
OMNI_FLOW_PD_CONCURRENCY=8 \
OMNI_FLOW_PD_SYNTHETIC_REPETITIONS=128 \
OMNI_FLOW_PD_MAX_NEW_TOKENS=64 \
OMNI_FLOW_PD_REQUEST_TIMEOUT_S=300 \
OMNI_FLOW_PD_REQUIRE_REMOTE_COPY_EVIDENCE=0 \
bash omni_flow/examples/deepseek_v2_llm_only/run_pd.sh benchmark

cp omni_flow/examples/deepseek_v2_llm_only/runs/deepseek-p2d1-real9-replay/benchmark.json \
  omni_flow/examples/deepseek_v2_llm_only/runs/deepseek-p2d1-real9-replay/benchmark_warm.json
cp omni_flow/examples/deepseek_v2_llm_only/runs/deepseek-p2d1-real9-replay/analysis.json \
  omni_flow/examples/deepseek_v2_llm_only/runs/deepseek-p2d1-real9-replay/analysis_warm.json

bash omni_flow/examples/deepseek_v2_llm_only/run_pd.sh stop
```

TP1 -> TP2 (`deepseek-p1d2-real10` workload):

```bash
bash omni_flow/examples/deepseek_v2_llm_only/run_pd.sh \
  start p1d2 deepseek-p1d2-real10-replay

OMNI_FLOW_PD_REQUESTS=1 \
OMNI_FLOW_PD_CONCURRENCY=1 \
OMNI_FLOW_PD_SYNTHETIC_REPETITIONS=1 \
OMNI_FLOW_PD_MAX_NEW_TOKENS=16 \
OMNI_FLOW_PD_REQUEST_TIMEOUT_S=300 \
OMNI_FLOW_PD_REQUIRE_REMOTE_COPY_EVIDENCE=1 \
bash omni_flow/examples/deepseek_v2_llm_only/run_pd.sh benchmark

cp omni_flow/examples/deepseek_v2_llm_only/runs/deepseek-p1d2-real10-replay/benchmark.json \
  omni_flow/examples/deepseek_v2_llm_only/runs/deepseek-p1d2-real10-replay/correctness.json
cp omni_flow/examples/deepseek_v2_llm_only/runs/deepseek-p1d2-real10-replay/analysis.json \
  omni_flow/examples/deepseek_v2_llm_only/runs/deepseek-p1d2-real10-replay/analysis_correctness.json

OMNI_FLOW_PD_REQUESTS=65 \
OMNI_FLOW_PD_CONCURRENCY=8 \
OMNI_FLOW_PD_SYNTHETIC_REPETITIONS=128 \
OMNI_FLOW_PD_MAX_NEW_TOKENS=64 \
OMNI_FLOW_PD_REQUEST_TIMEOUT_S=300 \
OMNI_FLOW_PD_REQUIRE_REMOTE_COPY_EVIDENCE=1 \
bash omni_flow/examples/deepseek_v2_llm_only/run_pd.sh benchmark

cp omni_flow/examples/deepseek_v2_llm_only/runs/deepseek-p1d2-real10-replay/benchmark.json \
  omni_flow/examples/deepseek_v2_llm_only/runs/deepseek-p1d2-real10-replay/benchmark_pass1.json
cp omni_flow/examples/deepseek_v2_llm_only/runs/deepseek-p1d2-real10-replay/analysis.json \
  omni_flow/examples/deepseek_v2_llm_only/runs/deepseek-p1d2-real10-replay/analysis_pass1.json

OMNI_FLOW_PD_REQUESTS=65 \
OMNI_FLOW_PD_CONCURRENCY=8 \
OMNI_FLOW_PD_SYNTHETIC_REPETITIONS=128 \
OMNI_FLOW_PD_MAX_NEW_TOKENS=64 \
OMNI_FLOW_PD_REQUEST_TIMEOUT_S=300 \
OMNI_FLOW_PD_REQUIRE_REMOTE_COPY_EVIDENCE=0 \
bash omni_flow/examples/deepseek_v2_llm_only/run_pd.sh benchmark

cp omni_flow/examples/deepseek_v2_llm_only/runs/deepseek-p1d2-real10-replay/benchmark.json \
  omni_flow/examples/deepseek_v2_llm_only/runs/deepseek-p1d2-real10-replay/benchmark_warm.json
cp omni_flow/examples/deepseek_v2_llm_only/runs/deepseek-p1d2-real10-replay/analysis.json \
  omni_flow/examples/deepseek_v2_llm_only/runs/deepseek-p1d2-real10-replay/analysis_warm.json

bash omni_flow/examples/deepseek_v2_llm_only/run_pd.sh stop
```

The real6 stress settings were also 65 requests, concurrency 8, 128 prefix
repetitions, 64 output tokens, and a 300 s request timeout. It is retained as
a failed diagnostic run and should not be used as a performance baseline.

## real6: diagnostic failure

The one-request semantic check completed and contained `北京`, but the stress
run is a failure. Timeline data shows that 64 requests traversed the graph;
the failure/cancellation path then aborted client aggregation, so
`benchmark.json` correctly has `ok=false`, zero snapshotted results, and no
summary.

The first causal Memory Manager evidence was:

```text
requested=107 free=0 mapped=111 evictable=18 ... offloading=1
requested=107 free=212 mapped=116 evictable=224 ... offloading=10
...
Timeout waiting for kv_cache offload admission/completion (30006.2 ms)
```

Free slots had returned and the condition was notified, but `_evict_and_wait`
continued scanning only the LRU candidates instead of claiming newly returned
`free_slots`. It waited through the 30 s active-offload deadline despite 212
free slots. Failure propagation then entered a child/fence/ancestor cancel
cycle and hit `RecursionError: maximum recursion depth exceeded`.

The fixes between real6 and real7 made the waiter atomically consume returned
free slots on every wake-up and limited failure-fence cancellation to
independent sibling roots. real7 is the acceptance rerun for both fixes.

## real7: TP1 -> TP2 pass

Preflight, full MR registration, launcher readiness, Entry health, and direct
role readiness all passed. The standalone semantic request returned `北京` in
1.231 s (TTFT 327.39 ms). The mixed stress result was:

| metric | avg | p50 | p95 | p99 | max |
|---|---:|---:|---:|---:|---:|
| TTFT ms | 1472.77 | 410.63 | 6045.88 | 10256.12 | 11173.87 |
| TPOT ms | 12.65 | 11.18 | 14.12 | 51.09 | 60.97 |
| E2E ms | 2313.49 | 1146.61 | 6871.93 | 10912.32 | 11989.66 |

| result | value |
|---|---:|
| requested / claimed / completed / successful / failed | 65 / 65 / 65 / 65 / 0 |
| successful requests/s | 3.4559 |
| approximate output tokens/s | 221.18 |
| wall time | 18.808 s |
| real request, index 32 | `北京`; TTFT 360.56 ms, TPOT 10.54 ms, E2E 1050.66 ms |

Selected phase timings from the timeline show fast medians with isolated
capacity/prefill tails:

| phase | samples | p50 | max |
|---|---:|---:|---:|
| prefill MM allocate total | 65 | 3.692 ms | 5057.387 ms |
| decode MM allocate total | 65 | 4.708 ms | 96.014 ms |
| decode wait-KV-ready total | 63 | 2.715 ms | 3178.570 ms |
| remote prepare RPC total | 170 | 1.892 ms | 4.860 ms |
| remote batch-copy RPC total | 170 | 1.111 ms | 47.949 ms |
| prefill publish RPC total | 1019 | 0.487 ms | 64.223 ms |
| prefill SGLang generation TTFT | 65 | 113.239 ms | 7520.049 ms |
| decode SGLang generation TTFT | 65 | 91.984 ms | 394.405 ms |
| decode SGLang token interval | 4030 | 7.896 ms | 131.546 ms |

`analysis.json` reports zero fatal matches, strict true count 2/2, and
remote-copy evidence. Its historical `sender=11`, `receiver=17` counters are
not valid placement populations: the old regex matched both diagnostic field
names even when their values were zero. Ray log deduplication was also active
for part of this run. Final TP1 -> TP2 placement acceptance therefore comes
from real10's corrected structured-record analysis, not these old counters.

Overall result: **PASS**.

## real8 cold: TP2 -> TP1 pass

The standalone semantic request returned `北京` in 2.124 s. The immediately
following cold mixed workload passed every request and required receiver-side
TP permutation:

| metric | avg | p50 | p95 | p99 | max |
|---|---:|---:|---:|---:|---:|
| TTFT ms | 1138.37 | 429.91 | 5757.54 | 7817.71 | 9559.98 |
| TPOT ms | 16.93 | 13.25 | 49.21 | 72.41 | 79.46 |
| E2E ms | 2252.31 | 1290.77 | 8537.02 | 9249.03 | 10508.09 |

| result | value |
|---|---:|
| requested / claimed / completed / successful / failed | 65 / 65 / 65 / 65 / 0 |
| successful requests/s | 3.4565 |
| approximate output tokens/s | 221.21 |
| wall time | 18.805 s |
| real request, index 32 | `北京`; TTFT 346.87 ms, TPOT 11.94 ms, E2E 1119.16 ms |

Selected timeline phases:

| phase | samples | p50 | max |
|---|---:|---:|---:|
| prefill MM allocate total | 65 | 4.192 ms | 8205.515 ms |
| decode MM allocate total | 65 | 4.818 ms | 16.852 ms |
| decode wait-KV-ready total | 64 | 2.414 ms | 2907.125 ms |
| remote prepare RPC total | 170 | 2.321 ms | 75.750 ms |
| remote batch-copy RPC total | 170 | 1.199 ms | 1057.275 ms |
| prefill publish RPC total | 913 | 0.514 ms | 5.801 ms |
| prefill SGLang generation TTFT | 65 | 119.232 ms | 6315.110 ms |
| decode SGLang generation TTFT | 65 | 106.880 ms | 1430.940 ms |
| decode SGLang token interval | 4030 | 9.651 ms | 172.267 ms |

Ray's transfer-diagnostic allow-list preserved 1,521 structured records through
the correctness plus cold workload. Their exact population is:

| operation/side | batches | pages | bytes | placement |
|---|---:|---:|---:|---|
| offload, actual copy | 1 | 1 | 3,981,312 | L1 -> L2 |
| offload, no copy needed | 1178 | 0 | 0 | already satisfied / reclaimed |
| remote copy, provider | 171 | 171 | 340,402,176 | receiver permutation |
| remote copy, requester | 171 | 171 | 340,402,176 | receiver permutation |

The one real L1 -> L2 offload breaks down as follows:

| phase | latency |
|---|---:|
| admission queue | 1.949 ms |
| planning / waiting for a safe source page | 8146.416 ms |
| local copy | 54.014 ms |
| CUDA fence | 0.058 ms |
| strict metadata ACK/reconcile | 0.720 ms |
| topology commit | 0.060 ms |
| total | 8204.357 ms |

The strict ACK is therefore not the cause of this 8.2 s tail. Planning under
the cold long-prefix capacity stampede accounts for more than 99% of it. The
1,178 no-copy offloads had total p50/p95/p99/max of
1.545/3.163/7.906/292.664 ms, mostly admission queue time.

Remote copy is also separated by side:

| stage | p50 | p95 | p99 | max |
|---|---:|---:|---:|---:|
| provider total | 4.371 ms | 8.083 ms | 54.673 ms | 1069.443 ms |
| provider RDMA/completion | 0.358 ms | 0.589 ms | 20.396 ms | 1055.549 ms |
| requester total | 23.215 ms | 67.350 ms | 99.577 ms | 1095.070 ms |
| requester planner | 14.270 ms | 23.023 ms | 71.927 ms | 73.635 ms |
| requester remote RPC | 2.425 ms | 4.921 ms | 27.099 ms | 1063.982 ms |
| requester receiver permutation | 1.666 ms | 7.105 ms | 12.557 ms | 19.953 ms |

`analysis_cold.json` reports zero fatal matches, strict true count 2/2, and
remote-copy matches. Its old report that both placement sides occurred is the
same zero-valued-field counting bug described below; direct parsing of the
1,521 structured records shows receiver placement. This is a real two-host
service pass, but the figures remain service-batch latency rather than a
raw-RDMA bandwidth result.

Cold result: **PASS**.

## real8 warm replay: terminal-barrier failure

The same 65-request/concurrency-8 command was issued again without restarting
the service. Fail-fast stopped new claims after the first server-side error:

| field | value |
|---|---|
| claimed / completed | 12 / 12 |
| successful / failed | 11 / 1 |
| real semantic request | not claimed; it would have been index 32 |
| stop source | post-admission `service.log` tail |
| first failing request | index 5, stream ended without a terminal finish |
| bounded-drain wall time | 2.381 s |

The first causal stack is outside the global-parameter transfer path:

```text
SglangBackend._post_sglang_terminal_barrier
  -> tokenizer_communicator.get_loads(...)
  -> tokenizer_communicator_mixin.queueing_call
  -> assert self._result_event is None
AssertionError
_SglangTerminalUnconfirmed: post-terminal scheduler barrier failed
```

Concurrent request finalizers entered the shared SGLang `get_loads`
communicator while another result event was outstanding. The exception was
converted to `SglangBackendException`, propagated through control flow, and
captured in `benchmark_failure.json`. The new fail-fast and cancellation
changes worked here: dispatch stopped promptly and the real6 recursive
`Task.cancel()` failure did not recur.

`analysis_warm.json` is expectedly false because it scans the preserved fatal
stack. Its historical permutation count was inherited from the earlier cold
window and is not warm evidence; in any case, no earlier evidence can override
a request failure.

Warm result: **FAIL**. This is a terminal-barrier serialization bug, not
evidence of an offload ACK, RDMA, or TP-permutation failure.

## real9: final TP2 -> TP1 acceptance

real9 uses the terminal-barrier lock fix. Preflight, 64/64-chunk MR
registration on both hosts, launcher/readiness, and strict true count 2/2 all
passed. The one-request correctness workload used one prefix repetition and
16 output tokens; it returned `北京` with TTFT 803.25 ms and E2E 1306.73 ms.

Both concurrency-8 workloads then completed 65/65 requests with no failure:

| workload | requests | RPS | output tok/s | wall time |
|---|---:|---:|---:|---:|
| pass1 | 65/65 | 3.8977 | 249.45 | 16.677 s |
| immediate warm | 65/65 | 5.9334 | 379.74 | 10.955 s |

| workload/metric | avg | p50 | p95 | p99 | max |
|---|---:|---:|---:|---:|---:|
| pass1 TTFT ms | 1021.73 | 418.19 | 3369.93 | 4815.81 | 5798.06 |
| pass1 TPOT ms | 14.90 | 13.27 | 29.88 | 50.59 | 53.25 |
| pass1 E2E ms | 2012.53 | 1296.85 | 4713.37 | 5659.81 | 6367.52 |
| warm TTFT ms | 418.70 | 431.34 | 476.17 | 488.96 | 489.71 |
| warm TPOT ms | 12.67 | 13.03 | 14.15 | 14.71 | 14.78 |
| warm E2E ms | 1281.80 | 1322.52 | 1451.11 | 1498.90 | 1511.79 |

The real request at index 32 returned `北京` in both passes. Its pass1
TTFT/TPOT/E2E was 323.37/11.46/1074.33 ms; warm was
347.01/12.22/1135.58 ms.

The pass1 structured window contains 170 provider/requester remote-copy pairs,
all with `placement=receiver_permute`, zero positive sender-permute time, and
338,411,520 wire bytes (170 pages x 1,990,656 bytes). The two sides are the
same batches and must not be summed.

| real9 pass1 remote stage | p50 | p95 | p99 | max |
|---|---:|---:|---:|---:|
| provider total | 4.441 ms | 8.231 ms | 22.258 ms | 55.589 ms |
| provider RDMA/completion | 0.361 ms | 0.630 ms | 0.836 ms | 1.113 ms |
| requester total | 24.425 ms | 41.026 ms | 87.206 ms | 116.417 ms |
| requester planner | 14.427 ms | 21.721 ms | 75.637 ms | 99.721 ms |
| requester remote RPC | 2.531 ms | 4.659 ms | 15.832 ms | 45.144 ms |
| requester receiver permutation | 1.717 ms | 6.157 ms | 8.109 ms | 13.597 ms |

One pressure offload moved 89 pages and 354,336,768 bytes from L1 to L2:

| real9 offload stage | latency |
|---|---:|
| admission queue | 0.772 ms |
| planning / safe-source wait | 4342.607 ms |
| copy | 253.212 ms |
| fence | 0.681 ms |
| strict metadata ACK/reconcile | 1.371 ms |
| topology commit | 0.386 ms |
| total | 4602.580 ms |

The warm window contains 650 successful no-copy offload decisions and no new
remote copy: the long-prefix pages were already resident. No-copy total
p50/p95/p99/max was 1.595/2.777/3.801/9.770 ms. Warm therefore validates
cache-hit stability and concurrent terminal cleanup; remote-copy and receiver
permutation coverage comes from correctness plus pass1.

Overall result: **PASS**.

## real10: final TP1 -> TP2 acceptance

real10 repeats the opposite topology using the same final implementation.
Preflight and strict gates passed. The standalone 16-token semantic request
returned `北京` with TTFT 483.30 ms and E2E 1438.29 ms.

| workload | requests | RPS | output tok/s | wall time |
|---|---:|---:|---:|---:|
| pass1 | 65/65 | 3.4202 | 218.89 | 19.005 s |
| immediate warm | 65/65 | 6.9474 | 444.63 | 9.356 s |

| workload/metric | avg | p50 | p95 | p99 | max |
|---|---:|---:|---:|---:|---:|
| pass1 TTFT ms | 1431.55 | 399.50 | 5512.51 | 10709.52 | 10822.21 |
| pass1 TPOT ms | 12.73 | 11.32 | 13.43 | 54.87 | 64.76 |
| pass1 E2E ms | 2275.64 | 1134.00 | 6322.67 | 11442.87 | 11481.78 |
| warm TTFT ms | 403.05 | 425.19 | 457.87 | 461.48 | 461.65 |
| warm TPOT ms | 10.16 | 10.26 | 11.66 | 13.79 | 15.25 |
| warm E2E ms | 1079.46 | 1085.69 | 1145.74 | 1161.54 | 1171.09 |

The index-32 real request returned `北京` in both passes. Its pass1
TTFT/TPOT/E2E was 427.00/10.50/1108.38 ms; warm was
110.08/15.25/1091.14 ms.

The structured pass1 window again contains 170 matched provider/requester
remote batches and 338,411,520 wire bytes. Every successful record uses
receiver placement; positive sender-permute count is zero.

| real10 pass1 remote stage | p50 | p95 | p99 | max |
|---|---:|---:|---:|---:|
| provider total | 3.934 ms | 7.260 ms | 29.392 ms | 69.515 ms |
| provider RDMA/completion | 0.322 ms | 0.505 ms | 0.726 ms | 14.609 ms |
| requester total | 30.780 ms | 90.545 ms | 121.861 ms | 163.124 ms |
| requester planner | 16.002 ms | 24.625 ms | 79.344 ms | 89.606 ms |
| requester remote RPC | 2.305 ms | 5.019 ms | 10.680 ms | 47.341 ms |
| requester receiver permutation | 3.386 ms | 67.216 ms | 69.247 ms | 72.279 ms |

This receiver placement is intentional. DeepSeek TP2 does not split the MLA
KV semantic state here: its two target shards are complete replicas, so
`source_max_atoms == target_max_atoms == 1`. The provider sends one
1,990,656-byte page image and the requester fans it out to both target ranks.
Forcing the sender to materialize both target-native replicas would roughly
double wire bytes. TP count alone must therefore not select permutation side.

One L1 -> L2 pressure offload was observed:

| real10 offload stage | latency |
|---|---:|
| pages / bytes | 1 / 1,990,656 |
| admission queue | 0.224 ms |
| planning / safe-source wait | 4838.744 ms |
| copy | 7.561 ms |
| fence | 0.041 ms |
| strict metadata ACK/reconcile | 0.954 ms |
| topology commit | 0.047 ms |
| total | 4848.110 ms |

The immediate warm window has 650 no-copy offload decisions, no new remote
copy, and total p50/p95/p99/max of 1.474/2.886/4.073/10.534 ms.

Overall result: **PASS**.

## Fix and evidence validation

### SGLang terminal barrier

real8 showed that SGLang's shared `get_loads` communicator is single-flight.
The fix adds one per-backend `asyncio.Lock` and executes
`get_loads(include=["core"])` inside it. Cancellation removes a waiting task
without disturbing the active probe; unit coverage also verifies that a
cancelled or failed waiter does not poison the next probe.

Across real9 and real10, four concurrency-8 workloads (260 requests total)
plus both semantic checks completed without `_result_event` assertion,
`_SglangTerminalUnconfirmed`, recursive cancellation, or missing finish
events. This is the real-service validation of the lock, not only a unit-test
claim.

### Analyzer placement and workload windows

The frozen real9/real10 `analysis_*.json` files were generated before two
analyzer corrections. Their fatal-free and strict-config results remain
useful, but their old sender/receiver integer counts must not be used:

1. every structured JSON record contains both `sender_permute_ms` and
   `receiver_permute_ms`; the old regex counted the field names even when the
   value was zero;
2. the old analyzer rescanned all of `service.log`, so warm analysis inherited
   pass1 transfer evidence.

The corrected analyzer parses successful `omni_flow.transfer_batch` JSON and
counts a side only when placement names it or its duration is positive.
`run.sh` now passes the byte offset captured immediately before each workload.
The window boundaries used for the tables above are:

| run/workload | service-log byte window | corrected placement result |
|---|---:|---|
| real9 correctness | 245,627-256,003 | 1 provider + 1 requester, receiver |
| real9 pass1 | 256,003-1,679,142 | remote 340; receiver 340; sender 0 (170 matched pairs) |
| real9 warm | 1,679,142-EOF | no remote copy; 650 no-copy offloads |
| real10 correctness | 246,140-256,524 | 1 provider + 1 requester, receiver |
| real10 pass1 | 256,524-1,607,892 | remote 340; receiver 340; sender 0 (170 matched pairs) |
| real10 warm | 1,607,892-EOF | no remote copy; 650 no-copy offloads |

Final feature coverage is evaluated across correctness/pass1, while the
immediate warm workload is a cache-hit and terminal-concurrency gate. The
corrected analyzer reports `fatal=0`, remote/permutation `0/0`, and 650
no-copy offloads in each warm window. It is not legitimate to reuse earlier
remote-copy evidence and claim the warm window itself transferred pages.

### Run-owned process-group cleanup

The service launcher now waits for `setsid` to finish and persists a PGID only
after the uniquely marked child is its own process-group leader. Stop
revalidates the marker and live `PGID == PID` before signalling the group;
otherwise it falls back to the exact validated PID instead of risking an
unrelated process group.

real9 recorded `SERVICE_PID=SERVICE_PGID=2732866`; real10 recorded
`SERVICE_PID=SERVICE_PGID=2754378`. Both `state.final.env` files are
`RUN_STATUS=stopped`; object cleanup found no remaining run actors or
placement groups. This validates the PGID fix that was needed after real8
stop left a service able to recreate actors.

There is one frozen-artifact caveat. Both runs reused the task's persistent
Ray cluster, so `DECODE_RAY_PIDS` was empty. The then-current SSH command lost
the empty value after `--expected-pids`, and each frozen
`ray_decode_stop.json` contains an argparse error rather than a successful
JSON report. This was a reporting false positive, not evidence of a leaked
run-owned PID: both saved expected-PID lists are empty, and the independent
actor/placement-group cleanup is empty. Current `run.sh` skips that remote
helper call when the list is empty and writes an explicit `skipped: no
run-owned Ray processes` JSON artifact instead.

At per-run stop time the deliberately reused Ray service on port 6380 and the
isolated task Redis on port 17379 remained alive; they were outside the run's
ownership boundary. After final acceptance, the exact task supervisor was
cleaned separately. A final host check found no listener on ports 6380,
17379, or 8181 and no task process on either host. Thus the run-owned cleanup
claim and the later whole-task environment cleanup are distinct and both
verified.

## Bottleneck conclusions and optimization compass

1. The real8 correctness blocker is resolved. A per-backend lock is sufficient
   for the shared terminal probe under these two concurrency-8 topology runs;
   do not remove it based on steady-state throughput alone.
2. The dominant cold tail remains allocation/offload planning. real9 spent
   4342.607 of 4602.580 ms planning an 89-page offload; real10 spent
   4838.744 of 4848.110 ms planning one page. The respective copies took
   253.212 and 7.561 ms.
3. Strict metadata ACK is not the measured bottleneck: the final physical
   offloads reconciled in 1.371 and 0.954 ms. Keep strict mode and its stale
   provider protection while optimizing the planner.
4. Normal provider RDMA/completion is sub-millisecond at p50/p95 in both final
   passes. Requester planning is roughly 14-16 ms p50. real10's receiver
   fan-out/permutation p95 of 67.216 ms is the clearest steady-path GPU target;
   moving it to the sender would save GPU work on decode but double wire bytes.
5. Immediate warm throughput improved from 3.8977 to 5.9334 RPS in real9 and
   3.4202 to 6.9474 RPS in real10. Keep cold and warm distributions separate;
   these are one-run observations, not a statistically stable topology ranking.
6. Continue coalescing identical prefix planning, reducing synchronous MM work,
   and resolving staging/physical slots only at admission. A logical queued
   remote-copy page must not pin a GPU slot.

## Post-refactor TP1 -> TP2 qualification (`perf-v3-p1d2-after8`)

This later run validates the publish/single-flight/admission/cache revision
with strict metadata and safe watermark enabled. It does not replace the
real9/real10 cold/warm acceptance above: the 65-request workload was executed
after a semantic probe and two 17-request waves on the same service. It is
nevertheless real two-host evidence, not a loopback benchmark.

The owned-cluster bring-up exposed three orchestration failures before after8:

1. a fresh remote Ray worker did not inherit the repository root, so the
   Memory Manager subprocess failed `ModuleNotFoundError: omni_flow`;
2. Ray's automatic head object store selected 22,239,117,320 bytes on
   `/dev/shm`; later attempts cap both hosts at 2,147,483,648 bytes;
3. a previously ready owned GCS disappeared after the caller shell released
   its process group. after8 deliberately kept that supervisor alive while
   measuring stability, so the run itself is not daemon-detach evidence.

Current `run.sh` addresses those harness failures: both Ray daemons use
independent `setsid` sessions; both inherit the same overlay, repository
`PYTHONPATH`, disabled Rust-ZMQ client/server flags, and 2 GiB object-store
limit; `start` runs a default 90-second stability gate; each `benchmark`
performs fresh role-level readiness; and Ray object cleanup has a 15-second
deadline. The next fresh topology run must validate those new lifecycle gates
without an external keepalive shell.

After both nodes joined, after8's integrated runtime preflight registered all
64 × 64 MiB chunks: 4 GiB in 4.747 s on `mlx5_5/GID7` and 4 GiB in 4.614 s on
`mlx5_1/GID11`, with zero-residual cleanup. Both Memory Managers then reported
`offload_metadata_strict=true` and `watermark_offload_enabled=true`.

Entry, service PID, head GCS, and remote raylet passed 42 consecutive
approximately 10-second probes before the 65-request workload and more than 55
across bring-up and all workload windows. The workload results were:

| workload | result | RPS | TTFT p50/p95 | E2E p50/p95 |
|---|---:|---:|---:|---:|
| semantic correctness, 1 request | 1/1, contains `北京` | 0.586 | 605.912/605.912 ms | 1649.253/1649.253 ms |
| prefix wave, 17 requests, concurrency 4 | 17/17 | 4.241 | 275.582/560.591 ms | 701.113/1434.420 ms |
| immediate 17-request replay | 17/17 | 6.000 | 247.704/381.008 ms | 651.128/810.556 ms |
| main wave, 65 requests, concurrency 8 | 65/65 | 5.303 | 475.491/1196.689 ms | 1339.121/2456.823 ms |

All four client results were semantically correct and fatal-free. The feature
gates observed real remote copy and receiver-side TP1 -> TP2 fan-out under
strict mode. In the main wave, the prefill Memory Manager timeline recorded
exactly 65 `publish_global_params` calls for 65 requests; the comparable old
real10 pass recorded 913 prefill publish calls. This confirms the intended
call-count collapse in the real service. It does **not** isolate the E2E gain:
after8 was already partially warm, enabled safe watermark, and included the
other admission/planner changes in the same source snapshot.

The 65-request prefill timeline contained one 3,417-token extend, 63 extends
of only 25-26 tokens, and one zero-token hit. That shape is consistent with one
long-prefix owner followed by authoritative prefix hits instead of 65 duplicate
full-prefix forwards. On the remote path, requester planner p50/p95 was
10.172/14.381 ms, while the single 54-page cold build reached 464.729 ms;
provider synchronous RDMA p50/p95 was 0.343/0.400 ms. Receiver fan-out was now
the larger repeated transport-side cost at 63.953/68.722 ms p50/p95. The cache
therefore removes repeated cold planning from the steady distribution but does
not erase the first large-plan build, and the next GPU optimization target
remains receiver permutation rather than strict ACK or provider RDMA.

after3 below supplies that fresh lifecycle and capacity evidence for P2D1.
after8 predates the detached-daemon hardening, so a future P1D2 run is still
needed if the same new lifecycle gate must be qualified independently in that
direction.

## Post-refactor TP2 -> TP1 staging-capacity qualification

### `perf-v3-p2d1-after1`: fail and root cause

The fresh harness-owned P2D1 service passed full-footprint MR preflight, the
automatic 90-second stability gate, and its single semantic request. That
request was 1/1 and the fresh analysis window contained two remote-copy and
two nonzero receiver-permutation records. The following 17-request,
concurrency-4 cold wave failed with `KVPagesReadyTimeoutError` for the
107-page long prefix.

This was not a lost publish notification, prefix single-flight failure, or
Redis strict-ACK delay. The prefill owner published the batch and followers
re-resolved the authoritative cached prefix. The failure was in requester
staging admission:

1. the receiver-side P2D1 reshard planning loop bound all 107 descriptors
   before starting any DMA;
2. each page reserved both its source-native wire image and canonical
   permutation workspace in the fixed arena, and retained those leases until
   the later batch DMA/fence callback;
3. after the arena filled, each later reservation used the configured 10 s
   wait, but no earlier lease could be released from inside that planning
   loop. The log consequently repeated `remote staging capacity unavailable`
   at 10-second intervals: an `N * timeout` self-wait rather than useful
   backpressure.

There was also an independent deadline bug. `wait_kv_pages_ready` requested a
10-second server-side typed readiness wait, while `MemoryManagerClient` kept
the generic 5-second IPC default. The client therefore abandoned the RPC at
about 5.006 seconds before the server could return its authoritative
ready/timeout partition. This did not create the staging exhaustion, but it
converted it into an earlier stream failure and hid the intended service
timeout semantics.

The fixes preserve the fixed-buffer and late-slot-binding invariants:

- preload page lists are split into conservative waves derived from the real
  complete physical L1 page footprint and the arena chunk capacity. The bound
  budgets two complete images per page; each wave has its own typed presence
  and slot journal, releases staging before the next wave, and rechecks L1
  residency to join a concurrent demand upload;
- the first staging reservation in a descriptor batch may wait for an
  unrelated prior wave. Once that batch owns any staging lease, every later
  reserve is `timeout=0` try-once, because waiting cannot release the batch's
  own lease;
- the readiness IPC deadline is now exactly the finite, non-negative server
  timeout plus a fixed 1-second transport grace. The grace is bounded and no
  longer truncates the server's typed result.

### `perf-v3-p2d1-after3`: fixed-code pass

after3 started a new P2D1 service from the fixed source and kept both
`offload_metadata_strict=true` and `watermark_offload_enabled=true`. The first
107-page notification recorded
`wave_pages=64`, `l1_page_bytes=1990656`, and
`staging_bytes=268435456`; it therefore executed as capacity-derived waves
instead of a whole-batch pre-reservation.

| workload | result | fresh-window transfer evidence | performance |
|---|---:|---:|---|
| semantic correctness | 1/1 | remote=2, receiver=2 | real answer correct |
| cold prefix wave, concurrency 4 | 17/17 | remote=36, receiver=36 | pass |
| immediate warm replay, concurrency 4 | 17/17 | remote=0 | expected resident-page hit |
| long-prefix stress, concurrency 8 | 65/65 | remote=132, receiver=132 | 3.128326685 RPS; real request correct |

For the 65-request stress wave, TTFT p50/p95 was
794.167/1820.393 ms and E2E p50/p95 was 2291.145/4045.367 ms. No request or
semantic gate failed. The remote/receiver values are analyzer evidence counts
from the bytes appended to `service.log` during each workload window; they are
not page counts or a raw RDMA-bandwidth measurement.

The frozen stress window also identifies the remaining critical path:

- prefill final publish was 65 calls for 171 pages; client p95 was 7.593 ms
  and server p95 was 3.264 ms;
- the seven cold-prefix followers waited p95 1235.443 ms, while prefill
  capacity admission p95 was 104.325 ms;
- decode `wait_kv_pages_ready` p95/max was 801.160/1080.089 ms;
- the 64/42-page bulk waves spent 478.290/276.699 ms in requester planning,
  114.566/64.067 ms in receiver permutation, and only 16.374/10.654 ms in
  provider RDMA;
- the 64 steady single-page copies had planner p50/p95 9.195/15.882 ms and
  provider RDMA p50/p95 0.341/0.394 ms.

The resulting order is `prefix owner + bulk planner/KV-ready barrier` first,
then capacity admission and steady planner/RPC/permutation, then publish RPC,
with steady provider RDMA last. Both MMs had strict safe-watermark enabled,
but all 791 stress-window offload diagnostics were zero-page `no_copy` work;
there was no destructive demotion or physical strict-ACK sample in this run.
Those no-progress records are a secondary control-plane/logging optimization
opportunity, not evidence that strict ACK caused the request tail.

P2D1 placement is intentionally receiver-side gather/permutation. The TP2
providers send their source-native semantic shards into the TP1 requester's
fixed staging arena; the requester owns the largest target sub-slice and
gathers it into final L1. Moving this transform to one sender would not make a
multi-provider source a single complete target shard and would violate the
whole-page placement contract.

These values must not be compared directly with real9, real10, or after8 as a
topology ranking. after3 used the later single-flight, keyed capacity,
multi-page prefill publish, planner/schema cache, safe watermark, staging-wave,
and IPC-deadline code in one snapshot; it also ran correctness and 17-request
cold/warm waves before the 65-request stress. It proves current-code
correctness and bounded progress under a real P2D1 receiver gather, not an
isolated speedup attributable to one change.

## Final common-interface P1D2/P2D1 acceptance

The last two fresh services qualify the small common facade after the LLM,
Diffusion, and Preprocess adapters were separated from SGLang-specific state.
The shared contracts are:

| path | contract |
|---|---|
| `global_params_memory_pool/page_allocation.py` | ordered immutable read pages, one optional COW source, independent private pages, and exact slot-cardinality binding |
| `global_params_memory_pool/history_snapshot.py` | typed session plan, selected-page-relative read offsets, read-only exact-field snapshot, and distinct missing/transport/protocol failures |
| `global_params_memory_pool/page_materialization.py` | process-local logical-page owner/follower flight without slots, tensors, or pointers |
| `global_params_memory_pool/capacity_admission.py` | keyed FIFO shared/private/COW accounting, oversize exclusivity, lease move/release, and poison |
| `data_flow/memory_manager_client.py` | `allocate_page_intent`, `wait_pages_ready_strict`, `get_history_plan_strict`, and `read_history_snapshot` |

Preprocess owns history match/truncate/append and model metadata. LLM owns the
token/hash/content chain, decode seam/COW, prefix materialization, publish, and
terminal ordering. Diffusion owns condition-field interpretation, continuous
COW choice, and N-branch policy: the canonical prefix is read-only and every
branch gets private scratch. In all three cases,
`HistorySessionPlan.storage_page_ids` are mutable storage locators, **not** KV
content IDs. An adapter must read the history rows first and derive immutable
content IDs from them.

The focused contract paths are:

```text
omni_flow/data_flow/global_params_memory_pool/test_page_allocation.py
omni_flow/data_flow/global_params_memory_pool/test_history_snapshot.py
omni_flow/data_flow/global_params_memory_pool/test_page_materialization.py
omni_flow/data_flow/global_params_memory_pool/test_capacity_admission.py
omni_flow/data_flow/global_params_memory_pool/test_history_adapter_contract.py
omni_flow/data_flow/test_memory_manager.py
omni_flow/compute_flow/preprocess/test_join_mode.py
omni_flow/compute_flow/llm/sglang_backend_test.py
omni_flow/compute_flow/llm/test_sglang_generate_singleflight.py
omni_flow/compute_flow/llm/test_sglang_prefix_admission.py
omni_flow/compute_flow/diffusion/sglang_backend_test.py
```

The stateful cross-adapter test places its fake below the real client facade:
Preprocess truncates/appends one session, LLM reads it and derives content KV
IDs, and Diffusion reads the same history while allocating a read-only prefix
plus independent branch scratch. The fake rejects any history storage ID used
for KV allocation. The combined common/Preprocess/LLM/Diffusion regression run
completed with 358 tests passing.

Both topology services used the same runtime-source digest
`848e6988c1b6d3d397d314d8a7d957fbbe7667b0865803bc2cc69b32b5673d40`
on both hosts. Runtime preflight registered and cleaned the complete 4 GiB MR
footprint on each node: P1D2 took 4.754/4.659 seconds on prefill/decode, and
P2D1 took 4.737/4.636 seconds. Both passed the 90-second role-level stability
gate and fresh pre-benchmark readiness checks; their final state files record
`RUN_STATUS=stopped`.

Both Memory Managers in both services logged
`offload_metadata_strict=true` and `watermark_offload_enabled=true`. The client
results are copied directly from the frozen JSON:

| topology/window | result | RPS | TTFT p50/p95/max (ms) | TPOT p50/p95/max (ms) | E2E p50/p95/max (ms) |
|---|---:|---:|---:|---:|---:|
| P1D2 cold | 65/65; real correct | 4.895 | 445.897 / 1560.225 / 1564.650 | 11.363 / 46.001 / 50.567 | 1228.459 / 4491.164 / 4501.135 |
| P1D2 warm | 65/65; real correct | 6.722 | 420.611 / 559.555 / 565.484 | 10.074 / 13.096 / 15.336 | 1141.621 / 1222.296 / 1250.001 |
| P2D1 cold | 65/65; real correct | 4.929 | 439.535 / 1683.541 / 1707.606 | 13.254 / 34.445 / 38.319 | 1330.467 / 3885.098 / 3890.787 |
| P2D1 warm | 65/65; real correct | 5.705 | 443.003 / 827.265 / 838.868 | 13.653 / 17.837 / 20.285 | 1353.363 / 1742.511 / 1818.126 |

Cold evidence is counted from each workload's `service.log` byte window. The
P1D2 analyzer reports 148 structured rows, representing 74 unique logical
batches because requester and provider each emit a row; those batches moved
171 pages and 340,402,176 bytes (324.633 MiB). P2D1 similarly reports 134 rows,
67 unique batches, 171 pages, and the same byte total. Every unique batch used
receiver placement; sender transform remained zero. Therefore 148 and 134
must not be called physical-copy counts.

The immediate warm windows contain zero remote-copy/placement rows on both
topologies. This is the expected resident-prefix hit after the cold pass. The
warm commands disabled only the required-transfer evidence gate; correctness,
strict configuration, fatal scanning, and terminal checks remained required.
It is not permissible to use that override for a cold or standalone run.

The fixed-staging declarations and physical waves also match each topology's
footprint:

- P1D2 declared a 107-page preload with a 32-page wave cap and 3,981,312-byte
  complete target page; the cold path contained four multi-page waves and 70
  single-page batches.
- P2D1 declared the same 107-page preload with a 64-page cap and
  1,990,656-byte target page; the remote portion used 64- and 42-page bulk
  waves followed by 65 single-page batches.

All four analyzers report `fatal_count=0`. Their fatal scope includes the
workload service window and every non-service log in the run directory, so the
historical portion of each artifact is not silently excluded. Specifically,
staging quarantine, unknown completion, transfer/semantic-reshard failure,
subscription failure, remote-page unavailability, slot/page mismatch,
strict-ACK failure, metadata-compensation failure, and offload timeout are all
zero. This does not mean the log has no text containing the word `ERROR`:
both cold paths contain INFO-level `kv_cache ... not find` cache-miss messages
that successfully fall through to remote copy. They are control-plane noise
and should become a typed miss, but they are not analyzer-fatal records.

Strict and watermark scope must be stated precisely. P1D2's 846 and P2D1's
798 cold offload diagnostics are all successful `no_copy`, zero-page,
zero-byte records with `strict_ack_ms=0`; neither run contains a successful
destructive watermark demotion or a nonzero physical withdraw ACK. Thus these
runs prove that strict and safe-watermark configuration coexists with both
request paths and produces no metadata failure. They do **not** benchmark the
real withdraw/ACK/republish path. Analyzer `strict_ack` field-match counts are
not ACK counts because every diagnostic schema contains that field.

The measured critical path is still above RDMA and publish:

- P1D2 cold decode ready-barrier blocked samples had p50/p95 about
  755/1755 ms, and the seven prefix followers waited up to about 1116 ms.
  Requester planner p50/p95/max was 12.137/61.336/272.758 ms;
  receiver permutation plus fence was 62.322/72.277/90.278 ms, while provider
  RDMA was only 0.350/1.526/24.349 ms. The four bulk waves spent roughly
  245-273 ms planning; 70 single-page batches still paid a typical 62 ms
  receiver/fence cost.
- P2D1's seven cold followers waited p50/p95/max
  1083.206/1222.971/1289.912 ms, and client KV-ready p95 was about
  1033.860 ms. Planner p50/p95/max was 10.501/33.141/454.370 ms,
  receiver permutation 3.323/17.589/96.088 ms, and provider RDMA only
  0.336/0.462/32.394 ms. Its two bulk requester waves, rather than steady
  single-page RDMA, dominate the transport tail.
- Each topology recorded 195 publish and 195 preload calls: decode publish
  130/prefill publish 65, with the inverse split for preload. P2D1 server
  publish p95 was below 3.7 ms on both roles. P1D2 server publish p95 was
  3.920 ms on decode and 7.102 ms on prefill; its prefill caller path had a
  separate roughly 59 ms p95 ingress/response tail. Publish is observable and
  worth keeping batched, but it is not the 1-1.8 second cold readiness tail.

The optimization order from these final runs is therefore: reduce cold
prefix-owner/follower and KV-ready fan-in first; shrink bulk placement-plan
construction and receiver GPU permutation/fence next; remove repeated
single-page planner/control work and no-progress watermark/cache-miss logging;
then investigate the P1D2 prefill ingress/response tail. Do not trade away
strict metadata, late slot binding, fixed staging, or the final readiness
barrier for the sub-millisecond steady provider RDMA path.

This is real DeepSeek GPU PD evidence for the common Global Parameters layer
and its LLM adapter only. The graph has no Diffusion actor, so this record does
not claim a real Diffusion GPU PD E2E. Diffusion is covered here only by its
focused backend tests and the stateful cross-adapter contract described above.

## Historical real9/real10 acceptance matrix

| gate | TP2 -> TP1 real9 | TP1 -> TP2 real10 |
|---|---|---|
| preflight and 4 GiB MR footprint | PASS | PASS |
| 16-token semantic response contains `北京` | PASS | PASS |
| pass1, 65 requests at concurrency 8 | 65/65 PASS | 65/65 PASS |
| immediate warm, 65 requests at concurrency 8 | 65/65 PASS | 65/65 PASS |
| strict metadata config | 2/2 true | 2/2 true |
| physical strict ACK failure/timeout | none | none |
| real two-host remote copy | 170 pass1 pairs | 170 pass1 pairs |
| actual TP placement | receiver; sender 0 | receiver fan-out; sender 0 |
| terminal-barrier/cancel failure | none | none |
| final state / run actors or placement groups | stopped / none remain | stopped / none remain |
| frozen empty-PID cleanup report | argparse reporting warning; no owned PID expected | argparse reporting warning; no owned PID expected |
| later whole-task supervisor cleanup | ports 6380/17379/8181 closed; no task process on either host | same shared final check |

Final result: **PASS for both TP2 -> TP1 and TP1 -> TP2 in strict offload
metadata mode**. The later after3 qualification additionally passes the
current fixed-staging-wave implementation for TP2 -> TP1 with strict metadata
and safe watermark enabled.

## Frozen artifact inventory

- `runs/deepseek-p1d2-real6/`: diagnostic `benchmark.json`, `analysis.json`,
  timeline, service/role logs, preflight/readiness, and stopped state.
- `runs/deepseek-p1d2-real7/`: `correctness.json`, passing `benchmark.json`,
  passing `analysis.json`, timeline, service/role logs, preflight/readiness,
  frozen configs, and stopped state.
- `runs/deepseek-p2d1-real8/`: `correctness.json`,
  `benchmark_cold.json`/`analysis_cold.json`,
  `benchmark_warm.json`/`analysis_warm.json`, first-failure checkpoint,
  service/role logs, preflight/readiness, frozen configs, and stopped state.
- `runs/deepseek-p2d1-real9/`: `correctness.json`,
  `benchmark_pass1.json`, `benchmark_warm.json`, their frozen analyses,
  structured service log, preflight/readiness, stopped state, actor/group
  cleanup reports, and the documented empty-PID remote-report warning.
- `runs/deepseek-p1d2-real10/`: `correctness.json`,
  `benchmark_pass1.json`, `benchmark_warm.json`, their frozen analyses,
  structured service log, preflight/readiness, stopped state, actor/group
  cleanup reports, and the documented empty-PID remote-report warning.
- `/path/to/perf-v3-p2d1-after1/`:
  passing correctness evidence plus the failed cold benchmark, first-failure
  snapshot, analysis, service log, preflight/stability records, and stopped
  state used for the staging/IPC diagnosis.
- `/path/to/perf-v3-p2d1-after3/`:
  `benchmark_correctness.json`, `benchmark_cold.json`,
  `benchmark_warm.json`, `benchmark_stress65.json`, their fresh-window
  analyses, preflight/stability records, service log, and final state.
- `runs/refactor-common-p1d2-20260816-a/` and
  `runs/refactor-common-p2d1-20260816-a/`: frozen
  `benchmark_cold.json`/`analysis_cold.json` and
  `benchmark_warm.json`/`analysis_warm.json`, readiness before both windows,
  runtime preflight/source digest, 90-second stability records, structured
  service/role logs, frozen source/config templates, and stopped final state.

Run directories are intentionally Git-ignored because they contain large raw
logs; the two `perf-v3` directories are also deliberately kept in the external
run root shown above. This checked-in record is the portable result summary;
the raw directories are local-only frozen evidence for detailed auditing and
are not expected in a fresh checkout. As explained above, placement must be recomputed from the
structured records and workload offsets rather than copied from the pre-fix
analyzer counters.
