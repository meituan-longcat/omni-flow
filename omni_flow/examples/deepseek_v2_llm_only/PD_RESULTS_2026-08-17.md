# Unified history/KV contract — two-node PD qualification (2026-08-17)

This qualification freezes the common Global Parameters transport and LLM
SGLang-adapter contracts in both asymmetric TP directions. The real
DeepSeek-V2-Lite graph instantiates only the LLM adapter. Diffusion shares the
typed page/history primitives and has focused plus stateful cross-adapter test
coverage, but these runs are **not** a real Diffusion GPU PD qualification.

## Frozen environment

- source digest: `f2ba39a3c86c8197813fddcfbfc034a52745c9bb634b5d490caa79c635146c9a`
  on both hosts; the digest includes `history_schema.py`,
  `history_snapshot.py`, both compute backends, Preprocess, MemoryManagerClient,
  and the transfer primitives;
- local prefill/head: `10.245.0.216`, `mlx5_5`, GID index 7;
- remote decode: `hadoop-friday-llm@33.29.17.149`, data address
  `33.29.16.119`, `mlx5_1`, GID index 11;
- two H20 GPUs per host; Ray 2.55.1, Torch 2.9.1,
  Mooncake transfer engine 0.3.5;
- isolated Redis `10.245.0.216:17379`; it was created for this run, cleared
  between topologies, and shut down after the last run. Shared Redis 6379 was
  not modified;
- both Memory Managers used `offload_metadata_strict=true` and safe-only
  watermark enabled;
- on every service start, both nodes registered and then cleaned 64 × 64 MiB
  Mooncake MR chunks (4 GiB total), with no probe residue;
- every service passed direct Entry/role routing and a continuous 90-second
  stability gate before requests were submitted.

## Commands

From the repository root, after starting the isolated Redis described in the
runbook:

```bash
source omni_flow/examples/deepseek_v2_llm_only/pd.env.example
export OMNI_FLOW_PD_USE_EXISTING_RAY=0
export OMNI_FLOW_WATERMARK_ENABLED=true

bash omni_flow/examples/deepseek_v2_llm_only/run_pd.sh start p1d2 hkv1a
OMNI_FLOW_PD_REQUIRE_REMOTE_COPY_EVIDENCE=1 \
OMNI_FLOW_PD_REQUESTS=65 OMNI_FLOW_PD_CONCURRENCY=8 \
OMNI_FLOW_PD_SYNTHETIC_REPETITIONS=128 OMNI_FLOW_PD_MAX_NEW_TOKENS=64 \
bash omni_flow/examples/deepseek_v2_llm_only/run_pd.sh benchmark
cp omni_flow/examples/deepseek_v2_llm_only/runs/hkv1a/benchmark.json \
   omni_flow/examples/deepseek_v2_llm_only/runs/hkv1a/benchmark_cold.json
cp omni_flow/examples/deepseek_v2_llm_only/runs/hkv1a/analysis.json \
   omni_flow/examples/deepseek_v2_llm_only/runs/hkv1a/analysis_cold.json
OMNI_FLOW_PD_REQUIRE_REMOTE_COPY_EVIDENCE=0 \
OMNI_FLOW_PD_REQUESTS=65 OMNI_FLOW_PD_CONCURRENCY=8 \
OMNI_FLOW_PD_SYNTHETIC_REPETITIONS=128 OMNI_FLOW_PD_MAX_NEW_TOKENS=64 \
bash omni_flow/examples/deepseek_v2_llm_only/run_pd.sh benchmark
cp omni_flow/examples/deepseek_v2_llm_only/runs/hkv1a/benchmark.json \
   omni_flow/examples/deepseek_v2_llm_only/runs/hkv1a/benchmark_warm.json
cp omni_flow/examples/deepseek_v2_llm_only/runs/hkv1a/analysis.json \
   omni_flow/examples/deepseek_v2_llm_only/runs/hkv1a/analysis_warm.json
bash omni_flow/examples/deepseek_v2_llm_only/run_pd.sh stop

# Clear only the isolated test Redis before changing topology.
bash omni_flow/examples/deepseek_v2_llm_only/run_pd.sh start p2d1 hkv2a
OMNI_FLOW_PD_REQUIRE_REMOTE_COPY_EVIDENCE=1 \
OMNI_FLOW_PD_REQUESTS=65 OMNI_FLOW_PD_CONCURRENCY=8 \
OMNI_FLOW_PD_SYNTHETIC_REPETITIONS=128 OMNI_FLOW_PD_MAX_NEW_TOKENS=64 \
bash omni_flow/examples/deepseek_v2_llm_only/run_pd.sh benchmark
cp omni_flow/examples/deepseek_v2_llm_only/runs/hkv2a/benchmark.json \
   omni_flow/examples/deepseek_v2_llm_only/runs/hkv2a/benchmark_cold.json
cp omni_flow/examples/deepseek_v2_llm_only/runs/hkv2a/analysis.json \
   omni_flow/examples/deepseek_v2_llm_only/runs/hkv2a/analysis_cold.json
OMNI_FLOW_PD_REQUIRE_REMOTE_COPY_EVIDENCE=0 \
OMNI_FLOW_PD_REQUESTS=65 OMNI_FLOW_PD_CONCURRENCY=8 \
OMNI_FLOW_PD_SYNTHETIC_REPETITIONS=128 OMNI_FLOW_PD_MAX_NEW_TOKENS=64 \
bash omni_flow/examples/deepseek_v2_llm_only/run_pd.sh benchmark
cp omni_flow/examples/deepseek_v2_llm_only/runs/hkv2a/benchmark.json \
   omni_flow/examples/deepseek_v2_llm_only/runs/hkv2a/benchmark_warm.json
cp omni_flow/examples/deepseek_v2_llm_only/runs/hkv2a/analysis.json \
   omni_flow/examples/deepseek_v2_llm_only/runs/hkv2a/analysis_warm.json
bash omni_flow/examples/deepseek_v2_llm_only/run_pd.sh stop
```

## Results

| artifact / topology / window | result | req/s | wall s / approx tok/s | TTFT p50/p95 ms | TPOT p50/p95 ms | E2E p50/p95 ms | remote / receiver rows |
|---|---:|---:|---:|---:|---:|---:|---:|
| `hkv1a` / P1D2 / cold | 65/65, `real_correct=true` | 4.810961 | 13.510813 / 307.901520 | 432.054356 / 1763.020241 | 11.002938 / 45.546433 | 1167.618282 / 4665.391055 | 148 / 148 |
| `hkv1a` / P1D2 / warm | 65/65, `real_correct=true` | 6.954431 | 9.346560 / 445.083555 | 382.849872 / 671.512796 | 10.648411 / 11.812385 | 1093.726456 / 1411.926286 | 0 / 0 |
| `hkv2a` / P2D1 / cold | 65/65, `real_correct=true` | 4.704337 | 13.817039 / 301.077539 | 421.495505 / 1596.365973 | 13.516558 / 34.905514 | 1332.946435 / 3831.212845 | 134 / 134 |
| `hkv2a` / P2D1 / warm | 65/65, `real_correct=true` | 5.900850 | 11.015363 / 377.654388 | 426.917985 / 557.511714 | 12.709440 / 14.789835 | 1286.190353 / 1388.029754 | 0 / 0 |

Every window completed all 4,160 approximate output tokens, claimed and
completed all 65 requests, left zero in-flight requests, did not stop early or
time out while draining, and exercised the single real semantic request
successfully. The cold structured rows contain one provider and one requester
record per logical transfer batch: 148 rows are 74 P1D2 batches, and 134 rows
are 67 P2D1 batches. They are not physical-copy counts. Warm zero is scoped
resident-prefix evidence; the warm runs intentionally made the remote-copy
gate optional only after the corresponding cold gate passed.

## Safety evidence

| artifact/window | fatal | scan errors | strict config | remote / receiver | offload-pattern rows | watermark-specific rows |
|---|---:|---:|---:|---:|---:|---:|
| `hkv1a` cold | 0 | 0 | 2 true / 0 false | 148 / 148 | 842 | 0 |
| `hkv1a` warm | 0 | 0 | 2 true / 0 false | 0 / 0 | 650 | 0 |
| `hkv2a` cold | 0 | 0 | 2 true / 0 false | 134 / 134 | 796 | 0 |
| `hkv2a` warm | 0 | 0 | 2 true / 0 false | 0 / 0 | 650 | 0 |

All four windows had `fatal_count=0`, `strict_config=true`, zero staging
quarantine, unknown completion, strict-ACK failure, offload timeout, transfer
failure, remote-page unavailability, subscription failure, slot/page mismatch,
backend exception, worker/GPU failure, or unhandled traceback. All six analyzer
gates passed when required; the cold remote-copy and receiver-placement gates
were required, while their warm counterparts were explicitly optional.

Both Memory Managers started with `watermark_offload_enabled=true`, but every
analysis reports `watermark_offload.count=0`. The broader 842/650/796/650
offload-pattern counts are analyzer activity matches; they must not be read as
watermark victims or strict withdraws. No window proves that a real victim
executed copy → fence → strict withdraw ACK. These artifacts prove only that
the enabled safe-only controller coexisted with strict request traffic without
the listed safety failures.

## Unit and adapter qualification

The final combined suite ran under `source omni_flow/deploy/create_env.sh`:

- 489 passed across common history/page contracts, strict client APIs,
  Preprocess, LLM, Diffusion, LongCat, Hunyuan Image3, BAGEL, and Lance;
- 46 passed for the relocated PD harness;
- public history/client/Preprocess subset: 123 passed;
- no `py_compile`, staged diff-check, or whitespace failure.

The common contract is intentionally stricter than the legacy dictionary/
`None` API: only an authoritative missing session is treated as a new-session
condition. Transport, remote, protocol, provider-availability, short-read,
schema, and plan-change failures propagate as typed fail-closed outcomes.
